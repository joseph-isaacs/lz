// SPDX-License-Identifier: Apache-2.0

//! Top-level `PVLZ` general-purpose byte stream codec, entropy substreams, and `ColLZ-Batch16` / `V7` block execution.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::inline_always,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use pivco::ByteDecoder;
use pivco::ByteEncoder;
use pivco::ByteOptions;
use pivco::JointEffort;
use pivco::MAX_BYTE_BLOCK_SIZE;
use pivco::PivcoTree;
use pivco::PivcoTreeMode;
use pivco::histogram;

use crate::WILDCOPY_SLACK;
use crate::error::Result;
use crate::error::lz_ensure;
use crate::error::lz_ensure_eq;
use crate::error::lz_err;
use crate::matchfinder::PVLZ_MIN_MATCH;
use crate::matchfinder::PVLZ_OFF_TAB;
use crate::matchfinder::PVLZ_TOK_TAB;
use crate::matchfinder::decode_pvlz_off;
use crate::matchfinder::encode_pvlz_block_l1;
use crate::matchfinder::encode_pvlz_block_l3;
use crate::matchfinder::encode_pvlz_block_l6_lazy2;
use crate::matchfinder::encode_pvlz_block_l9;
use crate::matchfinder::promote_rep4;
use crate::matchfinder::read_col_varbyte_checked;
use crate::matchfinder::read_col_varbyte_ptr;
use crate::pak::MAX_OFF_TURBO;
use crate::pak::MIN_MATCH_TURBO;
use crate::pak::cwire_b;
use crate::pak::decode_pvlz_pak_block;
use crate::pak::decode_pvlz_turbo_block;
use crate::pak::decode_pvlz_turbo_pivco_block;
use crate::pak::encode_pvlz_hyper_block;
use crate::pak::encode_pvlz_turbo_pak5_block;
use crate::prefilter::apply_pvlz_block_filter;
use crate::prefilter::decode_pvlz_stride_split_block;
use crate::prefilter::detect_pvlz_block_filter;
use crate::prefilter::estimate_lit_quarter_bits;
use crate::prefilter::try_encode_pvlz_stride_split;
use crate::prefilter::undo_e8e9_in_place;
use crate::prefilter::undo_pvlz_block_filter;
use crate::rapid::decode_pvlz_rapid_block;
use crate::rapid::encode_pvlz_rapid_block;
use crate::rapid::encode_pvlz_sprint_block;
use crate::simd::copy_litsub_checked;
use crate::simd::copy_litsub_fast;
use crate::simd::copy_padded_to_out;
use crate::simd::copy_pak_overlap_cold;
use crate::simd::copy_window_match;
use crate::simd::copy16_neon;
use crate::simd::copy32_neon;
use crate::simd::max_u8_slice;
use crate::simd::prefetch_l1;
use crate::simd::read_u64_le_ptr;
use crate::simd::wildcopy_step16;
use crate::simd::wildcopy_step32_cold;
use crate::stage_prof::sp_add;
use crate::stage_prof::sp_now;
use crate::workspace::Decoder;
use crate::workspace::Encoder;
use crate::workspace::Level;
use crate::workspace::PVLZ_BLOCK_SIZE;
use crate::workspace::PVLZ_MAGIC;
use crate::workspace::PVLZ_MAX_EPOCH_SPAN;
use crate::workspace::PVLZ_MAX_OF_CODE;
use crate::workspace::PVLZ_VERSION;
use crate::workspace::PVLZ_WIN_FAST;
use crate::workspace::PVLZ_WIN_OPT;
use crate::workspace::PvlzCachedTree;
use crate::workspace::approx_entropy_bytes;

/// Maximum uncompressed byte length of any single `PVLZ` block (`512 KiB`, used by `Hyper..RapidOpt`).
const PVLZ_MAX_BLOCK_SIZE: usize = 524_288;

/// Frame flag bit 0: multi-block table present.
const PVLZ_FLAG_MULTI: u8 = 0x01;
/// Frame flag bit 1: trailing 8-byte little-endian content checksum present.
const PVLZ_FLAG_CHECKSUM: u8 = 0x02;
const PVLZ_KNOWN_FLAGS: u8 = PVLZ_FLAG_MULTI | PVLZ_FLAG_CHECKSUM;

// ============================================================================
// General-Purpose Serialized Stream Codec (`PVLZ` Wire Format)
// ============================================================================

/// Fast, portable, 4-lane unrolled 64-bit content checksum (~20 GB/s on ARM64).
#[inline]
pub(crate) fn pvlz_content_checksum(data: &[u8]) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    let mut acc0 = P1.wrapping_add(data.len() as u64);
    let mut acc1 = P2;
    let mut acc2 = P3;
    let mut acc3 = P4;
    let (chunks, rem32) = data.as_chunks::<32>();
    for ch in chunks {
        let w0 = u64::from_le_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]);
        let w1 = u64::from_le_bytes([ch[8], ch[9], ch[10], ch[11], ch[12], ch[13], ch[14], ch[15]]);
        let w2 = u64::from_le_bytes([
            ch[16], ch[17], ch[18], ch[19], ch[20], ch[21], ch[22], ch[23],
        ]);
        let w3 = u64::from_le_bytes([
            ch[24], ch[25], ch[26], ch[27], ch[28], ch[29], ch[30], ch[31],
        ]);
        acc0 = acc0
            .wrapping_add(w0.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1);
        acc1 = acc1
            .wrapping_add(w1.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1);
        acc2 = acc2
            .wrapping_add(w2.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1);
        acc3 = acc3
            .wrapping_add(w3.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1);
    }
    let mut hash = acc0
        .rotate_left(1)
        .wrapping_add(acc1.rotate_left(7))
        .wrapping_add(acc2.rotate_left(12))
        .wrapping_add(acc3.rotate_left(18));
    let (tail_chunks, rem8) = rem32.as_chunks::<8>();
    for ch in tail_chunks {
        let word = u64::from_le_bytes(*ch);
        hash ^= word.wrapping_mul(P2).rotate_left(31).wrapping_mul(P1);
        hash = hash.rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
    }
    for &byte in rem8 {
        hash ^= u64::from(byte).wrapping_mul(P3);
        hash = hash.rotate_left(11).wrapping_mul(P1);
    }
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(P2);
    hash ^= hash >> 29;
    hash = hash.wrapping_mul(P3);
    hash ^ (hash >> 32)
}

/// Fast `< 8 µs` incompressible block screen for `Optimal` (`lit_qbits >= 30` and `< 0.5%` 4B hash hits).
fn is_block_incompressible_fast(block: &[u8]) -> bool {
    if block.len() < 8_192 {
        return false;
    }
    let mut seen = [u32::MAX; 4096];
    let step = (block.len() / 2048).next_power_of_two().max(1);
    let mut hits = 0usize;
    let mut pos = 0usize;
    let limit = block.len() - 4;
    while pos <= limit {
        let v = u32::from_le_bytes([block[pos], block[pos + 1], block[pos + 2], block[pos + 3]]);
        let h = (v.wrapping_mul(0x9E37_79B1) >> 20) as usize;
        if seen[h] == v {
            hits += 1;
            if hits >= 10 {
                return false;
            }
        } else {
            seen[h] = v;
        }
        pos += step;
    }
    true
}

/// Returns and validates the uncompressed byte length recorded in a `PVLZ` frame header.
///
/// Validates the frame header, flags, block table bounds, per-block raw length caps
/// (`<= 512 KiB`), and total raw length consistency before callers allocate output buffers.
pub fn decompressed_len(wire: &[u8]) -> Result<usize> {
    lz_ensure!(wire.len() >= 16, "Truncated PVLZ frame header");
    lz_ensure!(wire[..4] == PVLZ_MAGIC, "Invalid PVLZ magic bytes");
    lz_ensure_eq!(wire[4], PVLZ_VERSION, "Unsupported PVLZ version");
    let flags = wire[5];
    lz_ensure!(
        (flags & !PVLZ_KNOWN_FLAGS) == 0,
        "Unsupported PVLZ frame flags: {flags:#04x}"
    );
    lz_ensure!(
        wire[6] == 0 && wire[7] == 0,
        "Non-zero reserved bytes in PVLZ frame header"
    );
    let multi = (flags & PVLZ_FLAG_MULTI) != 0;
    let has_checksum = (flags & PVLZ_FLAG_CHECKSUM) != 0;
    let payload = if has_checksum {
        lz_ensure!(wire.len() >= 24, "Truncated PVLZ checksum trailer");
        &wire[..wire.len() - 8]
    } else {
        wire
    };
    let raw_len = u64::from_le_bytes([
        wire[8], wire[9], wire[10], wire[11], wire[12], wire[13], wire[14], wire[15],
    ]);
    let raw_len =
        usize::try_from(raw_len).map_err(|_| lz_err!("PVLZ decompressed length exceeds usize"))?;

    if raw_len == 0 {
        lz_ensure!(
            !multi && payload.len() == 16,
            "Invalid empty PVLZ frame payload"
        );
        return Ok(0);
    }

    if multi {
        lz_ensure!(payload.len() >= 20, "Truncated PVLZ multi-block header");
        let num_blocks =
            u32::from_le_bytes([payload[16], payload[17], payload[18], payload[19]]) as usize;
        lz_ensure!(num_blocks > 0, "Empty PVLZ multi-block frame");
        let table_bytes = num_blocks
            .checked_mul(4)
            .ok_or_else(|| lz_err!("PVLZ block table overflow"))?;
        let table_end = 20usize
            .checked_add(table_bytes)
            .ok_or_else(|| lz_err!("PVLZ block table offset overflow"))?;
        lz_ensure!(table_end <= payload.len(), "Truncated PVLZ block table");

        let mut w_cursor = table_end;
        let mut sum_raw = 0usize;
        for b_idx in 0..num_blocks {
            let t = 20 + b_idx * 4;
            let b_len =
                u32::from_le_bytes([payload[t], payload[t + 1], payload[t + 2], payload[t + 3]])
                    as usize;
            let next_cursor = w_cursor
                .checked_add(b_len)
                .ok_or_else(|| lz_err!("PVLZ block offset overflow"))?;
            lz_ensure!(
                b_len >= 5 && next_cursor <= payload.len(),
                "Truncated PVLZ block {b_idx}"
            );
            let block_raw_len = u32::from_le_bytes([
                payload[w_cursor + 1],
                payload[w_cursor + 2],
                payload[w_cursor + 3],
                payload[w_cursor + 4],
            ]) as usize;
            lz_ensure!(
                block_raw_len <= PVLZ_MAX_BLOCK_SIZE,
                "PVLZ block raw length exceeds maximum"
            );
            sum_raw = sum_raw
                .checked_add(block_raw_len)
                .ok_or_else(|| lz_err!("PVLZ total raw length overflow"))?;
            w_cursor = next_cursor;
        }
        lz_ensure_eq!(
            w_cursor,
            payload.len(),
            "Unexpected trailing bytes in PVLZ multi-block frame"
        );
        lz_ensure_eq!(sum_raw, raw_len, "PVLZ multi-block raw length sum mismatch");
    } else {
        lz_ensure!(payload.len() >= 21, "Truncated PVLZ single-block header");
        let block_raw_len =
            u32::from_le_bytes([payload[17], payload[18], payload[19], payload[20]]) as usize;
        lz_ensure!(
            block_raw_len <= PVLZ_MAX_BLOCK_SIZE,
            "PVLZ single-block raw length exceeds maximum"
        );
        lz_ensure_eq!(
            block_raw_len,
            raw_len,
            "PVLZ single-block raw length mismatch"
        );
    }

    Ok(raw_len)
}

/// Compresses an arbitrary general-purpose byte buffer into a self-contained `PVLZ` binary frame.
pub fn compress_bytes(input: &[u8], level: Level) -> Result<Vec<u8>> {
    let mut enc = Encoder::new();
    let mut out = Vec::with_capacity(input.len() / 2 + 64);
    compress_bytes_with(input, level, &mut enc, &mut out)?;
    Ok(out)
}

/// Compresses `input` into a `PVLZ` frame with an opt-in trailing 64-bit content checksum
/// verified automatically by [`decompress_bytes`] / [`decompress_bytes_into`].
pub fn compress_bytes_with_checksum(
    input: &[u8],
    level: Level,
    enc: &mut Encoder,
    out: &mut Vec<u8>,
) -> Result<()> {
    compress_bytes_with(input, level, enc, out)?;
    out[5] |= PVLZ_FLAG_CHECKSUM;
    let cksum = pvlz_content_checksum(input);
    out.extend_from_slice(&cksum.to_le_bytes());
    Ok(())
}

/// Compresses `input` into `out` reusing `enc`'s pre-allocated scratch buffers.
pub fn compress_bytes_with(
    input: &[u8],
    level: Level,
    enc: &mut Encoder,
    out: &mut Vec<u8>,
) -> Result<()> {
    out.clear();
    *enc.pvlz_prev_trees = [None, None, None];
    *enc.pvlz_prev_nib_trees = [None, None];
    enc.pvlz_prev_was_litsub = false;
    let block_size = match level {
        Level::Warp | Level::Ultra => 262_144,
        Level::Hyper | Level::Turbo | Level::Sprint | Level::Rapid | Level::RapidOpt => 524_288,
        _ => PVLZ_BLOCK_SIZE,
    };
    let multi = input.len() > block_size;
    let flags: u8 = if multi { PVLZ_FLAG_MULTI } else { 0 };
    out.extend_from_slice(&PVLZ_MAGIC);
    out.push(PVLZ_VERSION);
    out.push(flags);
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(input.len() as u64).to_le_bytes());

    if input.is_empty() {
        return Ok(());
    }

    if level == Level::Ultra {
        let state = enc.ultra_state_mut();
        return crate::ultra::compress_pvlz_ultra_blocks(input, multi, state, out);
    }

    let max_win = match level {
        Level::Warp | Level::Hyper | Level::Turbo => MAX_OFF_TURBO,
        Level::Sprint | Level::Rapid | Level::RapidOpt => 65_536,
        Level::High | Level::Optimal | Level::Ultra => PVLZ_WIN_OPT,
        Level::Fast | Level::Balanced => PVLZ_WIN_FAST,
    };

    if multi {
        let num_blocks = input.len().div_ceil(block_size);
        out.extend_from_slice(&(num_blocks as u32).to_le_bytes());
        let table_pos = out.len();
        out.resize(table_pos + num_blocks * 4, 0);

        let mut rep = [1usize, 4, 8, 16];
        let mut epoch_base = 0usize;
        let mut ht_base = enc.bump_pvlz_ht_base(input.len().min(PVLZ_MAX_EPOCH_SPAN), level);

        for b_idx in 0..num_blocks {
            let abs_start = b_idx * block_size;
            let abs_end = (abs_start + block_size).min(input.len());
            if abs_end - epoch_base > PVLZ_MAX_EPOCH_SPAN {
                epoch_base = abs_start.saturating_sub(max_win);
                let rem_span = (input.len() - epoch_base).min(PVLZ_MAX_EPOCH_SPAN);
                ht_base = enc.bump_pvlz_ht_base(rem_span, level);
            }
            let slice_end = (epoch_base + PVLZ_MAX_EPOCH_SPAN).min(input.len());
            let slice = &input[epoch_base..slice_end];
            let c_start = out.len();
            encode_pvlz_v7_block_maybe_filtered(
                slice,
                abs_start - epoch_base,
                abs_end - epoch_base,
                abs_start,
                level,
                &mut rep,
                ht_base,
                enc,
                out,
            )?;
            let c_len = u32::try_from(out.len() - c_start)
                .map_err(|_| lz_err!("PVLZ block exceeds 4 GiB"))?;
            let slot = table_pos + b_idx * 4;
            out[slot..slot + 4].copy_from_slice(&c_len.to_le_bytes());
        }
        Ok(())
    } else {
        let mut rep = [1usize, 4, 8, 16];
        let ht_base = enc.bump_pvlz_ht_base(input.len(), level);
        encode_pvlz_v7_block_maybe_filtered(
            input,
            0,
            input.len(),
            0,
            level,
            &mut rep,
            ht_base,
            enc,
            out,
        )
    }
}

#[inline]
pub(crate) fn high_entropy_skip_pivco(data: &[u8], max_qbits: isize) -> bool {
    if data.len() < 256 {
        return false;
    }
    let qbits = estimate_lit_quarter_bits(data);
    qbits >= max_qbits
}

/// Fast `1/16`-bit mantissa-interpolated Shannon entropy lower bound (in bits) for `counts`.
#[inline]
pub(crate) fn shannon_lower_bound_bits(counts: &[u64; 256], total: usize) -> u64 {
    static MANT_LG16: [u32; 16] = [0, 1, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 13, 14, 15, 16];
    #[inline(always)]
    fn lg2_x16(v: u64) -> u64 {
        let e = v.ilog2();
        let m = if e >= 4 {
            ((v >> (e - 4)) & 0xF) as usize
        } else {
            ((v << (4 - e)) & 0xF) as usize
        };
        u64::from(e) * 16 + u64::from(MANT_LG16[m])
    }

    if total <= 1 {
        return 0;
    }
    let tot_lg16 = lg2_x16(total as u64);
    let mut acc16 = 0u64;
    for &c in counts {
        if c > 0 {
            let c_lg16 = lg2_x16(c);
            let sym_b16 = tot_lg16.saturating_sub(c_lg16).clamp(16, 176);
            acc16 += c * sym_b16;
        }
    }
    acc16 >> 4
}

pub(crate) fn encode_chunks_with_tree(
    tree: &PivcoTree,
    data: &[u8],
    pha_enabled: bool,
    byte_enc: &mut ByteEncoder,
    out: &mut Vec<u8>,
) -> Result<()> {
    for chunk in data.chunks(MAX_BYTE_BLOCK_SIZE) {
        let len_pos = out.len();
        out.extend_from_slice(&0u32.to_le_bytes());
        byte_enc.encode_block(tree, chunk, pha_enabled, out)?;
        let c_len = u32::try_from(out.len() - (len_pos + 4))
            .map_err(|_| lz_err!("PVLZ substream chunk exceeds 4 GiB"))?;
        out[len_pos..len_pos + 4].copy_from_slice(&c_len.to_le_bytes());
    }
    Ok(())
}

pub(crate) fn decode_chunks_with_tree(
    tree: &PivcoTree,
    wire: &[u8],
    cursor: &mut usize,
    raw_len: usize,
    dec: &mut ByteDecoder,
    dst_padded: &mut [u8],
) -> Result<()> {
    let mut out_off = 0usize;
    while out_off < raw_len {
        let c_raw = (raw_len - out_off).min(MAX_BYTE_BLOCK_SIZE);
        lz_ensure!(*cursor + 4 <= wire.len(), "Truncated PVLZ chunk length");
        let p = *cursor;
        let c_comp = u32::from_le_bytes([wire[p], wire[p + 1], wire[p + 2], wire[p + 3]]) as usize;
        *cursor = p + 4;
        lz_ensure!(
            *cursor + c_comp <= wire.len(),
            "Truncated PVLZ chunk payload"
        );
        dec.decode_block(
            tree,
            &wire[*cursor..*cursor + c_comp],
            c_raw,
            &mut dst_padded[out_off..out_off + c_raw],
        )?;
        *cursor += c_comp;
        out_off += c_raw;
    }
    Ok(())
}

pub(crate) fn write_pvlz_substream(
    slot: usize,
    data: &[u8],
    bopts: ByteOptions,
    level: Level,
    allow_split: bool,
    min_save_num: usize,
    skip_high_entropy: bool,
    enc: &mut Encoder,
    dst: &mut Vec<u8>,
) -> Result<()> {
    dst.extend_from_slice(&(data.len() as u32).to_le_bytes());
    if data.is_empty() {
        dst.push(0);
        return Ok(());
    }
    if data.len() < 48 || (skip_high_entropy && high_entropy_skip_pivco(data, 30)) {
        dst.push(0);
        dst.extend_from_slice(data);
        return Ok(());
    }

    let counts = histogram(data);
    let mut active_syms = 0usize;
    let mut max_cnt = 0u64;
    let mut top_sym = 0u8;
    for (s, &c) in counts.iter().enumerate() {
        if c > 0 {
            active_syms += 1;
            if c > max_cnt {
                max_cnt = c;
                top_sym = s as u8;
            }
        }
    }

    let max_depth = if bopts.max_depth == 0 {
        11
    } else {
        bopts.max_depth
    };
    // Smart `PH`/`PHA` gate on `Balanced (L3)`: enable 32-lane rANS bitmaps strictly when a
    // skewed dominant symbol (`>= 16.7%`, e.g. `litsub` `0x00`, `T2d`, `rep0` in `of_vec`) exists!
    let pha_enabled = match level {
        Level::Warp
        | Level::Hyper
        | Level::Turbo
        | Level::Sprint
        | Level::Rapid
        | Level::RapidOpt
        | Level::Fast => false,
        Level::Balanced => {
            bopts.pha_enabled && data.len() >= 1_152 && max_cnt * 6 >= (data.len() as u64)
        }
        Level::High | Level::Optimal | Level::Ultra => bopts.pha_enabled,
    };

    let min_save = ((data.len() * min_save_num) >> 8) + 12;
    let num_chunks = data.len().div_ceil(MAX_BYTE_BLOCK_SIZE);

    if active_syms == 1 {
        let can_repeat_single = enc.pvlz_prev_trees[slot]
            .as_ref()
            .is_some_and(|p| p.tree.rank_to_sym().len() == 1 && p.tree.rank_to_sym()[0] == top_sym);
        if can_repeat_single {
            let mode_pos = dst.len();
            dst.push(3);
            let prev_t = enc.pvlz_prev_trees[slot].take();
            if let Some(pt) = prev_t {
                let res =
                    encode_chunks_with_tree(&pt.tree, data, pha_enabled, &mut enc.byte_enc, dst);
                enc.pvlz_prev_trees[slot] = Some(pt);
                res?;
                if (dst.len() - (mode_pos + 1)) + min_save < data.len() {
                    return Ok(());
                }
                dst.truncate(mode_pos);
            }
        }
        let stree = PivcoTree::single_symbol(top_sym);
        let tbytes = stree.to_bytes();
        let mode_pos = dst.len();
        dst.push(1);
        dst.extend_from_slice(&(tbytes.len() as u16).to_le_bytes());
        dst.extend_from_slice(&tbytes);
        encode_chunks_with_tree(&stree, data, pha_enabled, &mut enc.byte_enc, dst)?;
        if (dst.len() - (mode_pos + 1)) + min_save < data.len() {
            let lens = stree.code_lens();
            enc.pvlz_prev_trees[slot] = Some(PvlzCachedTree {
                tree: stree,
                lens,
                wire_len: tbytes.len(),
            });
        } else {
            dst.truncate(mode_pos);
            dst.push(0);
            dst.extend_from_slice(data);
        }
        return Ok(());
    }

    let lb_bits = shannon_lower_bound_bits(&counts, data.len());
    // Early Shannon impossibility gate: if even the theoretical lower bound cannot beat `min_save`,
    // emit `mode = 0` RAW immediately without building a tree or running wavelet partitioning!
    if num_chunks * 4 + (lb_bits as usize).div_ceil(8) + min_save >= data.len() {
        dst.push(0);
        dst.extend_from_slice(data);
        return Ok(());
    }

    // Check if cross-block `prev_tree` (`mode = 3`) covers every active symbol in `counts`.
    let mut prev_bits = u64::MAX;
    let mut prev_wire_len = 0usize;
    if let Some(prev) = enc.pvlz_prev_trees[slot].as_ref()
        && prev.tree.rank_to_sym().len() >= 2
        && !(pha_enabled
            && max_cnt * 4 >= (data.len() as u64)
            && prev.lens[usize::from(top_sym)] != 1)
    {
        let mut ok = true;
        let mut b_acc = 0u64;
        for (s, &c) in counts.iter().enumerate() {
            if c > 0 {
                let l = prev.lens[s];
                if l == 0 {
                    ok = false;
                    break;
                }
                b_acc += c * u64::from(l);
            }
        }
        if ok {
            prev_bits = b_acc;
            prev_wire_len = prev.wire_len;
        }
    }

    // Fast Repeat-Tree short-circuit: skip building a new tree when `prev_tree` is provably close
    // to the Shannon bound (`<= 1x` header on `L1`, `<= 3/4` on `L3`, `<= 5/8` on `L9`)!
    let rep_margin_bits = match level {
        Level::High | Level::Optimal => (prev_wire_len as u64) * 5,
        Level::Balanced => (prev_wire_len as u64) * 6,
        _ => (prev_wire_len as u64) * 8,
    };
    if prev_bits != u64::MAX && prev_bits <= lb_bits + rep_margin_bits {
        if !pha_enabled
            && num_chunks * 4 + (prev_bits as usize).div_ceil(8) + min_save >= data.len()
        {
            dst.push(0);
            dst.extend_from_slice(data);
            return Ok(());
        }
        let mode_pos = dst.len();
        dst.push(3);
        let prev_taken = enc.pvlz_prev_trees[slot].take();
        if let Some(pt) = prev_taken {
            let res = encode_chunks_with_tree(&pt.tree, data, pha_enabled, &mut enc.byte_enc, dst);
            enc.pvlz_prev_trees[slot] = Some(pt);
            res?;
            if (dst.len() - (mode_pos + 1)) + min_save < data.len() {
                return Ok(());
            }
            dst.truncate(mode_pos);
            dst.push(0);
            dst.extend_from_slice(data);
            return Ok(());
        }
        dst.truncate(mode_pos);
    }

    let new_tree = PivcoTree::from_histogram_with_options(
        &counts,
        PivcoTreeMode::Huffman,
        bopts.allow_flat,
        max_depth,
        bopts.joint_effort,
        pha_enabled,
        MAX_BYTE_BLOCK_SIZE,
    )?;
    let new_lens = new_tree.code_lens();
    let new_tbytes = new_tree.to_bytes();
    let mut new_bits = 0u64;
    for (s, &c) in counts.iter().enumerate() {
        new_bits += c * u64::from(new_lens[s]);
    }

    let use_repeat =
        prev_bits != u64::MAX && prev_bits + 24 <= new_bits + (new_tbytes.len() as u64) * 8;
    let chosen_bits = if use_repeat { prev_bits } else { new_bits };
    let chosen_hdr = if use_repeat { 0 } else { 2 + new_tbytes.len() };
    // Exact `PH` bit-budget gate BEFORE running multi-level wavelet partitioning!
    if !pha_enabled
        && chosen_hdr + num_chunks * 4 + (chosen_bits as usize).div_ceil(8) + min_save >= data.len()
    {
        dst.push(0);
        dst.extend_from_slice(data);
        return Ok(());
    }

    // Zero-copy direct-to-`dst` fast path whenever `Optimal` 2-half split is not active!
    let try_split = allow_split && level == Level::Optimal && data.len() >= 4_096;
    if !try_split {
        let mode_pos = dst.len();
        if use_repeat {
            dst.push(3);
            let prev_taken = enc.pvlz_prev_trees[slot].take();
            if let Some(pt) = prev_taken {
                let res =
                    encode_chunks_with_tree(&pt.tree, data, pha_enabled, &mut enc.byte_enc, dst);
                enc.pvlz_prev_trees[slot] = Some(pt);
                res?;
            }
        } else {
            dst.push(1);
            dst.extend_from_slice(&(new_tbytes.len() as u16).to_le_bytes());
            dst.extend_from_slice(&new_tbytes);
            encode_chunks_with_tree(&new_tree, data, pha_enabled, &mut enc.byte_enc, dst)?;
        }
        if (dst.len() - (mode_pos + 1)) + min_save < data.len() {
            if !use_repeat {
                enc.pvlz_prev_trees[slot] = Some(PvlzCachedTree {
                    tree: new_tree,
                    lens: new_lens,
                    wire_len: new_tbytes.len(),
                });
            }
        } else {
            dst.truncate(mode_pos);
            dst.push(0);
            dst.extend_from_slice(data);
        }
        return Ok(());
    }

    enc.stream_tmp.clear();
    if use_repeat {
        let prev_taken = enc.pvlz_prev_trees[slot].take();
        if let Some(pt) = prev_taken {
            let res = encode_chunks_with_tree(
                &pt.tree,
                data,
                pha_enabled,
                &mut enc.byte_enc,
                &mut enc.stream_tmp,
            );
            enc.pvlz_prev_trees[slot] = Some(pt);
            res?;
        }
    } else {
        enc.stream_tmp
            .extend_from_slice(&(new_tbytes.len() as u16).to_le_bytes());
        enc.stream_tmp.extend_from_slice(&new_tbytes);
        encode_chunks_with_tree(
            &new_tree,
            data,
            pha_enabled,
            &mut enc.byte_enc,
            &mut enc.stream_tmp,
        )?;
    }

    // Optional `Optimal (L9)` 2-Half Split-Regime Literal Substream (`mode = 2`) when a block
    // straddles a sharp regime boundary (e.g. text/XML -> binary inside `mozilla` / `ooffice` / `osdb`)!
    if allow_split && level == Level::Optimal && data.len() >= 4_096 {
        let mid = (data.len() / 2) & !63;
        let h0 = histogram(&data[..mid]);
        let mut h1 = [0u64; 256];
        for s in 0..256 {
            h1[s] = counts[s] - h0[s];
        }
        let lb0 = shannon_lower_bound_bits(&h0, mid);
        let lb1 = shannon_lower_bound_bits(&h1, data.len() - mid);
        if lb0 + lb1 + 960 < lb_bits {
            let t0 = PivcoTree::from_histogram_with_options(
                &h0,
                PivcoTreeMode::Huffman,
                bopts.allow_flat,
                max_depth,
                bopts.joint_effort,
                pha_enabled,
                MAX_BYTE_BLOCK_SIZE,
            )?;
            let t1 = PivcoTree::from_histogram_with_options(
                &h1,
                PivcoTreeMode::Huffman,
                bopts.allow_flat,
                max_depth,
                bopts.joint_effort,
                pha_enabled,
                MAX_BYTE_BLOCK_SIZE,
            )?;
            let tb0 = t0.to_bytes();
            let tb1 = t1.to_bytes();
            enc.split_tmp.clear();
            enc.split_tmp.extend_from_slice(&(mid as u32).to_le_bytes());
            enc.split_tmp
                .extend_from_slice(&(tb0.len() as u16).to_le_bytes());
            enc.split_tmp.extend_from_slice(&tb0);
            encode_chunks_with_tree(
                &t0,
                &data[..mid],
                pha_enabled,
                &mut enc.byte_enc,
                &mut enc.split_tmp,
            )?;
            enc.split_tmp
                .extend_from_slice(&(tb1.len() as u16).to_le_bytes());
            enc.split_tmp.extend_from_slice(&tb1);
            encode_chunks_with_tree(
                &t1,
                &data[mid..],
                pha_enabled,
                &mut enc.byte_enc,
                &mut enc.split_tmp,
            )?;
            if enc.split_tmp.len() + 16 < enc.stream_tmp.len()
                && enc.split_tmp.len() + min_save < data.len()
            {
                dst.push(2);
                dst.extend_from_slice(&enc.split_tmp);
                let l1_lens = t1.code_lens();
                enc.pvlz_prev_trees[slot] = Some(PvlzCachedTree {
                    tree: t1,
                    lens: l1_lens,
                    wire_len: tb1.len(),
                });
                return Ok(());
            }
        }
    }

    if enc.stream_tmp.len() + min_save < data.len() {
        dst.push(if use_repeat { 3 } else { 1 });
        dst.extend_from_slice(&enc.stream_tmp);
        if !use_repeat {
            enc.pvlz_prev_trees[slot] = Some(PvlzCachedTree {
                tree: new_tree,
                lens: new_lens,
                wire_len: new_tbytes.len(),
            });
        }
    } else {
        dst.push(0);
        dst.extend_from_slice(data);
    }
    Ok(())
}

pub(crate) fn encode_nibble_channel(
    nib_slot: usize,
    data: &[u8],
    counts: &[u64; 256],
    pha_enabled: bool,
    joint_effort: JointEffort,
    enc: &mut Encoder,
    out: &mut Vec<u8>,
) -> Result<u8> {
    let mut active = 0usize;
    let mut max_cnt = 0u64;
    let mut top_sym = 0u8;
    for (s, &c) in counts.iter().enumerate().take(16) {
        if c > 0 {
            active += 1;
            if c > max_cnt {
                max_cnt = c;
                top_sym = s as u8;
            }
        }
    }
    let eff_pha = pha_enabled && max_cnt * 5 >= (data.len() as u64);

    if active == 1 {
        let can_repeat = enc.pvlz_prev_nib_trees[nib_slot]
            .as_ref()
            .is_some_and(|p| p.tree.rank_to_sym().len() == 1 && p.tree.rank_to_sym()[0] == top_sym);
        if can_repeat {
            let prev_taken = enc.pvlz_prev_nib_trees[nib_slot].take();
            if let Some(pt) = prev_taken {
                let res = encode_chunks_with_tree(&pt.tree, data, eff_pha, &mut enc.byte_enc, out);
                enc.pvlz_prev_nib_trees[nib_slot] = Some(pt);
                res?;
                return Ok(3);
            }
        }
        let stree = PivcoTree::single_symbol(top_sym);
        let tbytes = stree.to_bytes();
        out.extend_from_slice(&(tbytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&tbytes);
        encode_chunks_with_tree(&stree, data, eff_pha, &mut enc.byte_enc, out)?;
        let lens = stree.code_lens();
        enc.pvlz_prev_nib_trees[nib_slot] = Some(PvlzCachedTree {
            tree: stree,
            lens,
            wire_len: tbytes.len(),
        });
        return Ok(1);
    }

    let mut prev_bits = u64::MAX;
    if let Some(prev) = enc.pvlz_prev_nib_trees[nib_slot].as_ref()
        && prev.tree.rank_to_sym().len() >= 2
        && !(eff_pha && max_cnt * 4 >= (data.len() as u64) && prev.lens[usize::from(top_sym)] != 1)
    {
        let mut ok = true;
        let mut b_acc = 0u64;
        for (s, &c) in counts.iter().enumerate().take(16) {
            if c > 0 {
                let l = prev.lens[s];
                if l == 0 {
                    ok = false;
                    break;
                }
                b_acc += c * u64::from(l);
            }
        }
        if ok {
            prev_bits = b_acc;
        }
    }

    let new_tree = PivcoTree::from_histogram_with_options(
        counts,
        PivcoTreeMode::Huffman,
        true,
        7,
        joint_effort,
        eff_pha,
        MAX_BYTE_BLOCK_SIZE,
    )?;
    let new_lens = new_tree.code_lens();
    let new_tbytes = new_tree.to_bytes();
    let mut new_bits = 0u64;
    for (s, &c) in counts.iter().enumerate().take(16) {
        new_bits += c * u64::from(new_lens[s]);
    }

    if prev_bits != u64::MAX && prev_bits + 16 <= new_bits + (new_tbytes.len() as u64) * 8 {
        let prev_taken = enc.pvlz_prev_nib_trees[nib_slot].take();
        if let Some(pt) = prev_taken {
            let res = encode_chunks_with_tree(&pt.tree, data, eff_pha, &mut enc.byte_enc, out);
            enc.pvlz_prev_nib_trees[nib_slot] = Some(pt);
            res?;
            return Ok(3);
        }
    }

    out.extend_from_slice(&(new_tbytes.len() as u16).to_le_bytes());
    out.extend_from_slice(&new_tbytes);
    encode_chunks_with_tree(&new_tree, data, eff_pha, &mut enc.byte_enc, out)?;
    enc.pvlz_prev_nib_trees[nib_slot] = Some(PvlzCachedTree {
        tree: new_tree,
        lens: new_lens,
        wire_len: new_tbytes.len(),
    });
    Ok(1)
}

pub(crate) fn split_tok_nibbles(data: &[u8], ll_out: &mut Vec<u8>, ml_out: &mut Vec<u8>) {
    let n = data.len();
    ll_out.resize(n, 0);
    ml_out.resize(n, 0);
    let mut k = 0usize;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::vandq_u8;
        use core::arch::aarch64::vdupq_n_u8;
        use core::arch::aarch64::vld1q_u8;
        use core::arch::aarch64::vshrq_n_u8;
        use core::arch::aarch64::vst1q_u8;
        let sp = data.as_ptr();
        let lp = ll_out.as_mut_ptr();
        let mp = ml_out.as_mut_ptr();
        let m0f = unsafe { vdupq_n_u8(0x0F) };
        while k + 16 <= n {
            unsafe {
                let v = vld1q_u8(sp.add(k));
                vst1q_u8(lp.add(k), vshrq_n_u8::<4>(v));
                vst1q_u8(mp.add(k), vandq_u8(v, m0f));
            }
            k += 16;
        }
    }
    while k < n {
        let t = data[k];
        ll_out[k] = t >> 4;
        ml_out[k] = t & 0x0F;
        k += 1;
    }
}

/// Adaptive `(ll_c, ml_c)` Token Substream writer (`slot = 1`):
/// - `Fast (L1)`: always uses `mode = 4` Nibble-Split (`<= 16` symbols per channel, `max_depth = 7`
///   — `2x` faster wavelet encode/decode and `~160 B` smaller tree headers!).
/// - `Balanced (L3)` & `Optimal (L9)`: marginalizes `counts[256]` into `counts_ll[16]` +
///   `counts_ml[16]` in `256` integer adds and selects `mode = 4` Nibble-Split vs Fused `mode = 1/3`
///   based on exact bit-cost + tree-header bytes!
pub(crate) fn write_pvlz_tok_substream(
    data: &[u8],
    bopts: ByteOptions,
    level: Level,
    min_save_num: usize,
    enc: &mut Encoder,
    dst: &mut Vec<u8>,
) -> Result<()> {
    let n = data.len();
    if n < 32 {
        dst.extend_from_slice(&(n as u32).to_le_bytes());
        dst.push(0);
        dst.extend_from_slice(data);
        return Ok(());
    }
    // For larger sequence blocks (`n >= 1_536`), single-pass Fused `tok` (`mode = 1/3`) amortizes
    // its tree header (`0 B` on repeat!) AND preserves `(ll_c, ml_c)` mutual information on all levels!
    if n >= 1_536 {
        return write_pvlz_substream(1, data, bopts, level, false, min_save_num, false, enc, dst);
    }

    let mut counts_ll = [0u64; 256];
    let mut counts_ml = [0u64; 256];
    let min_save = ((n * min_save_num) >> 8) + 8;

    let use_nibble = if level == Level::Fast {
        for &t in data {
            counts_ll[usize::from(t >> 4)] += 1;
            counts_ml[usize::from(t & 0x0F)] += 1;
        }
        let lb_nib =
            shannon_lower_bound_bits(&counts_ll, n) + shannon_lower_bound_bits(&counts_ml, n);
        if 9 + (lb_nib as usize).div_ceil(8) + min_save >= n {
            dst.extend_from_slice(&(n as u32).to_le_bytes());
            dst.push(0);
            dst.extend_from_slice(data);
            return Ok(());
        }
        true
    } else {
        let counts = histogram(data);
        let mut active_fused = 0u64;
        for (s, &c) in counts.iter().enumerate() {
            if c > 0 {
                active_fused += 1;
                counts_ll[s >> 4] += c;
                counts_ml[s & 0x0F] += c;
            }
        }
        if active_fused <= 1 {
            return write_pvlz_substream(
                1,
                data,
                bopts,
                level,
                false,
                min_save_num,
                false,
                enc,
                dst,
            );
        }
        let lb_fused = shannon_lower_bound_bits(&counts, n);
        let fused_can_repeat = enc.pvlz_prev_trees[1].as_ref().is_some_and(|prev| {
            prev.tree.rank_to_sym().len() >= 2
                && counts
                    .iter()
                    .enumerate()
                    .all(|(s, &c)| c == 0 || prev.lens[s] > 0)
        });
        let est_fused_total = lb_fused
            + if fused_can_repeat {
                48
            } else {
                active_fused * 7 + 48
            };

        let active_ll = counts_ll[..16].iter().filter(|&&c| c > 0).count() as u64;
        let active_ml = counts_ml[..16].iter().filter(|&&c| c > 0).count() as u64;
        let lb_nib =
            shannon_lower_bound_bits(&counts_ll, n) + shannon_lower_bound_bits(&counts_ml, n);
        let ll_rep = enc.pvlz_prev_nib_trees[0].as_ref().is_some_and(|prev| {
            prev.tree.rank_to_sym().len() >= 2
                && counts_ll[..16]
                    .iter()
                    .enumerate()
                    .all(|(s, &c)| c == 0 || prev.lens[s] > 0)
        });
        let ml_rep = enc.pvlz_prev_nib_trees[1].as_ref().is_some_and(|prev| {
            prev.tree.rank_to_sym().len() >= 2
                && counts_ml[..16]
                    .iter()
                    .enumerate()
                    .all(|(s, &c)| c == 0 || prev.lens[s] > 0)
        });
        let nib_hdr_bits = 8
            + if ll_rep { 16 } else { active_ll * 8 + 32 }
            + if ml_rep { 16 } else { active_ml * 8 + 32 };
        est_fused_total >= lb_nib + nib_hdr_bits + 24
    };

    if !use_nibble {
        return write_pvlz_substream(1, data, bopts, level, false, min_save_num, false, enc, dst);
    }

    enc.saved_prev_nib.clone_from(&enc.pvlz_prev_nib_trees);
    let mut ll_buf = core::mem::take(&mut enc.ll_u8_buf);
    let mut ml_buf = core::mem::take(&mut enc.ml_u8_buf);
    split_tok_nibbles(data, &mut ll_buf, &mut ml_buf);

    dst.extend_from_slice(&(n as u32).to_le_bytes());
    let mode_pos = dst.len();
    dst.push(4);
    let flags_pos = dst.len();
    dst.push(0); // placeholder for `nib_flags`
    let pha_nib = level != Level::Fast && bopts.pha_enabled;

    let res_ll = encode_nibble_channel(
        0,
        &ll_buf[..n],
        &counts_ll,
        pha_nib,
        bopts.joint_effort,
        enc,
        dst,
    );
    let res_ml = match res_ll {
        Ok(m_ll) => encode_nibble_channel(
            1,
            &ml_buf[..n],
            &counts_ml,
            pha_nib,
            bopts.joint_effort,
            enc,
            dst,
        )
        .map(|m_ml| (m_ll, m_ml)),
        Err(e) => Err(e),
    };

    enc.ll_u8_buf = ll_buf;
    enc.ml_u8_buf = ml_buf;
    let (m_ll, m_ml) = match res_ml {
        Ok(pair) => pair,
        Err(e) => {
            core::mem::swap(&mut enc.pvlz_prev_nib_trees, &mut enc.saved_prev_nib);
            dst.truncate(mode_pos);
            return Err(e);
        }
    };
    dst[flags_pos] = m_ll | (m_ml << 2);

    if (dst.len() - (mode_pos + 1)) + min_save >= n {
        // Mode 0 raw fallback: restore `pvlz_prev_nib_trees` with zero heap allocs!
        core::mem::swap(&mut enc.pvlz_prev_nib_trees, &mut enc.saved_prev_nib);
        dst.truncate(mode_pos);
        dst.push(0);
        dst.extend_from_slice(data);
    }
    Ok(())
}

pub(crate) fn decode_nibble_channel(
    nib_mode: u8,
    nib_slot: usize,
    wire: &[u8],
    cursor: &mut usize,
    raw_len: usize,
    prev_nib_trees: &mut [Option<PivcoTree>; 2],
    dec: &mut ByteDecoder,
    padded_buf: &mut Vec<u8>,
) -> Result<()> {
    let needed = raw_len + WILDCOPY_SLACK;
    if padded_buf.len() < needed {
        padded_buf.resize(needed, 0);
    }
    match nib_mode {
        1 => {
            lz_ensure!(
                *cursor + 2 <= wire.len(),
                "Truncated PVLZ nibble tree length"
            );
            let p = *cursor;
            let t_len = u16::from_le_bytes([wire[p], wire[p + 1]]) as usize;
            *cursor = p + 2;
            lz_ensure!(
                *cursor + t_len <= wire.len(),
                "Truncated PVLZ nibble tree bytes"
            );
            let tree = prev_nib_trees[nib_slot].get_or_insert_with(|| PivcoTree::single_symbol(0));
            tree.parse_into(&wire[*cursor..*cursor + t_len], 16)?;
            *cursor += t_len;
            decode_chunks_with_tree(tree, wire, cursor, raw_len, dec, &mut padded_buf[..])
        }
        3 => {
            let tree = prev_nib_trees[nib_slot]
                .as_ref()
                .ok_or_else(|| lz_err!("PVLZ nibble repeat without prior tree"))?;
            decode_chunks_with_tree(tree, wire, cursor, raw_len, dec, &mut padded_buf[..])
        }
        _ => Err(lz_err!("Invalid PVLZ nibble channel mode {nib_mode}")),
    }
}

pub(crate) fn fuse_tok_nibbles(ll: &[u8], ml: &[u8], n: usize, dst: &mut [u8]) {
    let mut k = 0usize;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::vandq_u8;
        use core::arch::aarch64::vdupq_n_u8;
        use core::arch::aarch64::vld1q_u8;
        use core::arch::aarch64::vorrq_u8;
        use core::arch::aarch64::vshlq_n_u8;
        use core::arch::aarch64::vst1q_u8;
        let lp = ll.as_ptr();
        let mp = ml.as_ptr();
        let dp = dst.as_mut_ptr();
        let m0f = unsafe { vdupq_n_u8(0x0F) };
        while k + 16 <= n {
            unsafe {
                let vl = vshlq_n_u8::<4>(vld1q_u8(lp.add(k)));
                let vm = vandq_u8(vld1q_u8(mp.add(k)), m0f);
                vst1q_u8(dp.add(k), vorrq_u8(vl, vm));
            }
            k += 16;
        }
    }
    while k < n {
        dst[k] = (ll[k] << 4) | (ml[k] & 0x0F);
        k += 1;
    }
}

pub(crate) fn decode_byte_substream<'a>(
    slot: usize,
    wire: &'a [u8],
    cursor: &mut usize,
    max_raw_len: usize,
    prev_trees: &mut [Option<PivcoTree>; 3],
    prev_nib_trees: &mut [Option<PivcoTree>; 2],
    ll_scratch: &mut Vec<u8>,
    ml_scratch: &mut Vec<u8>,
    dec: &mut ByteDecoder,
    padded_dst: &'a mut Vec<u8>,
) -> Result<usize> {
    lz_ensure!(*cursor + 5 <= wire.len(), "Truncated PVLZ substream header");
    let c = *cursor;
    let raw_len = u32::from_le_bytes([wire[c], wire[c + 1], wire[c + 2], wire[c + 3]]) as usize;
    let mode = wire[c + 4];
    *cursor = c + 5;
    lz_ensure!(
        raw_len <= max_raw_len,
        "PVLZ substream length {raw_len} exceeds block limit {max_raw_len}"
    );

    let needed = raw_len + WILDCOPY_SLACK;
    if padded_dst.len() < needed {
        padded_dst.resize(needed, 0);
    }
    if raw_len == 0 {
        return Ok(0);
    }
    let max_syms = 256usize;
    let _ = slot;
    match mode {
        0 => {
            lz_ensure!(
                *cursor + raw_len <= wire.len(),
                "Truncated raw PVLZ substream"
            );
            padded_dst[..raw_len].copy_from_slice(&wire[*cursor..*cursor + raw_len]);
            *cursor += raw_len;
        }
        1 => {
            lz_ensure!(*cursor + 2 <= wire.len(), "Truncated PVLZ tree length");
            let p = *cursor;
            let t_len = u16::from_le_bytes([wire[p], wire[p + 1]]) as usize;
            *cursor = p + 2;
            lz_ensure!(*cursor + t_len <= wire.len(), "Truncated PVLZ tree bytes");
            let tree = prev_trees[slot].get_or_insert_with(|| PivcoTree::single_symbol(0));
            tree.parse_into(&wire[*cursor..*cursor + t_len], max_syms)?;
            *cursor += t_len;
            decode_chunks_with_tree(tree, wire, cursor, raw_len, dec, &mut padded_dst[..])?;
        }
        2 => {
            lz_ensure!(*cursor + 6 <= wire.len(), "Truncated PVLZ split substream");
            let p = *cursor;
            let split_at =
                u32::from_le_bytes([wire[p], wire[p + 1], wire[p + 2], wire[p + 3]]) as usize;
            *cursor = p + 4;
            lz_ensure!(
                split_at > 0 && split_at < raw_len,
                "Invalid PVLZ split_at {split_at} for len {raw_len}"
            );
            lz_ensure!(*cursor + 2 <= wire.len(), "Truncated PVLZ split tree 0 len");
            let t0_len = u16::from_le_bytes([wire[*cursor], wire[*cursor + 1]]) as usize;
            *cursor += 2;
            lz_ensure!(
                *cursor + t0_len <= wire.len(),
                "Truncated PVLZ split tree 0"
            );
            let tree = prev_trees[slot].get_or_insert_with(|| PivcoTree::single_symbol(0));
            tree.parse_into(&wire[*cursor..*cursor + t0_len], max_syms)?;
            *cursor += t0_len;
            decode_chunks_with_tree(tree, wire, cursor, split_at, dec, &mut padded_dst[..])?;

            lz_ensure!(*cursor + 2 <= wire.len(), "Truncated PVLZ split tree 1 len");
            let t1_len = u16::from_le_bytes([wire[*cursor], wire[*cursor + 1]]) as usize;
            *cursor += 2;
            lz_ensure!(
                *cursor + t1_len <= wire.len(),
                "Truncated PVLZ split tree 1"
            );
            tree.parse_into(&wire[*cursor..*cursor + t1_len], max_syms)?;
            *cursor += t1_len;
            decode_chunks_with_tree(
                tree,
                wire,
                cursor,
                raw_len - split_at,
                dec,
                &mut padded_dst[split_at..],
            )?;
        }
        3 => {
            let tree = prev_trees[slot]
                .as_ref()
                .ok_or_else(|| lz_err!("PVLZ repeat substream without prior tree"))?;
            decode_chunks_with_tree(tree, wire, cursor, raw_len, dec, &mut padded_dst[..])?;
        }
        4 => {
            lz_ensure!(
                slot == 1 && *cursor < wire.len(),
                "Invalid PVLZ mode-4 nibble substream"
            );
            let nib_flags = wire[*cursor];
            *cursor += 1;
            decode_nibble_channel(
                nib_flags & 3,
                0,
                wire,
                cursor,
                raw_len,
                prev_nib_trees,
                dec,
                ll_scratch,
            )?;
            decode_nibble_channel(
                (nib_flags >> 2) & 3,
                1,
                wire,
                cursor,
                raw_len,
                prev_nib_trees,
                dec,
                ml_scratch,
            )?;
            fuse_tok_nibbles(ll_scratch, ml_scratch, raw_len, &mut padded_dst[..raw_len]);
        }
        _ => return Err(lz_err!("Invalid PVLZ substream mode {mode}")),
    }
    Ok(raw_len)
}

pub(crate) fn swap_pvlz_filt_tables(enc: &mut Encoder) {
    core::mem::swap(&mut enc.pvlz_l1_ht, &mut enc.filt_l1_ht);
    core::mem::swap(&mut enc.pvlz_short_ht, &mut enc.filt_short_ht);
    core::mem::swap(&mut enc.pvlz_long_ht, &mut enc.filt_long_ht);
    core::mem::swap(&mut enc.pvlz_row_tags, &mut enc.filt_row_tags);
    core::mem::swap(&mut enc.pvlz_row_head, &mut enc.filt_row_head);
    core::mem::swap(&mut enc.pvlz_row_pos, &mut enc.filt_row_pos);
    core::mem::swap(&mut enc.ht_base, &mut enc.filt_ht_base);
}

pub(crate) fn encode_pvlz_v7_block_maybe_filtered(
    slice: &[u8],
    b_start: usize,
    b_end: usize,
    abs_offset: usize,
    level: Level,
    rep: &mut [usize; 4],
    ht_base: u32,
    enc: &mut Encoder,
    out: &mut Vec<u8>,
) -> Result<()> {
    if level == Level::Warp {
        encode_pvlz_hyper_block::<true>(slice, b_start, b_end, ht_base, enc, out);
        return Ok(());
    }
    if level == Level::Hyper {
        encode_pvlz_hyper_block::<false>(slice, b_start, b_end, ht_base, enc, out);
        return Ok(());
    }
    if level == Level::Sprint {
        let block = &slice[b_start..b_end];
        let tf = sp_now!();
        let lq = estimate_lit_quarter_bits(block);
        let did_split = try_encode_pvlz_stride_split(block, lq, level, enc, out);
        sp_add!(ENC_FILTER, tf);
        if did_split {
            return Ok(());
        }
        encode_pvlz_sprint_block::<false>(slice, b_start, b_end, lq, ht_base, enc, out)?;
        return Ok(());
    }
    if level == Level::RapidOpt {
        let block = &slice[b_start..b_end];
        let tf = sp_now!();
        let lq = estimate_lit_quarter_bits(block);
        let did_split = try_encode_pvlz_stride_split(block, lq, level, enc, out);
        sp_add!(ENC_FILTER, tf);
        if did_split {
            return Ok(());
        }
        encode_pvlz_sprint_block::<true>(slice, b_start, b_end, lq, ht_base, enc, out)?;
        return Ok(());
    }
    if level == Level::Rapid {
        let block = &slice[b_start..b_end];
        let tf = sp_now!();
        let lq = estimate_lit_quarter_bits(block);
        let did_split = try_encode_pvlz_stride_split(block, lq, level, enc, out);
        sp_add!(ENC_FILTER, tf);
        if did_split {
            return Ok(());
        }
        encode_pvlz_rapid_block::<true>(slice, b_start, b_end, lq, ht_base, enc, out)?;
        return Ok(());
    }
    if level == Level::Turbo {
        encode_pvlz_turbo_pak5_block(slice, b_start, b_end, ht_base, enc, out);
        return Ok(());
    }
    let block = &slice[b_start..b_end];
    let block_len = block.len();
    let tf = sp_now!();
    let lit_qbits = estimate_lit_quarter_bits(block);
    let include_binary_filters = !matches!(
        level,
        Level::Warp
            | Level::Hyper
            | Level::Turbo
            | Level::Sprint
            | Level::Rapid
            | Level::RapidOpt
            | Level::Fast
    );
    let fid = detect_pvlz_block_filter(block, lit_qbits, include_binary_filters);

    if fid != 1 && try_encode_pvlz_stride_split(block, lit_qbits, level, enc, out) {
        sp_add!(ENC_FILTER, tf);
        return Ok(());
    }
    sp_add!(ENC_FILTER, tf);
    if fid == 0 {
        return encode_pvlz_v7_block_raw(
            slice, b_start, b_end, lit_qbits, level, rep, ht_base, true, enc, out,
        );
    }

    let mut filter_buf = core::mem::take(&mut enc.filter_buf);

    // Decisive `16 KiB` `Fast (L1)` Slice Pilot (`< 18 µs`, zero `Box` allocs!):
    // Compares `fid` applied to `&block[p_off..p_off + p_len]` against `&block[p_off..p_off + p_len]`
    // and commits to a SINGLE `128 KiB` pass (filtered OR raw — never encoding `128 KiB` twice!).
    if fid != 1 && block_len >= 16_384 {
        let p_len = 16_384usize;
        let p_off = (block_len - p_len) / 3;
        let p_raw_slice = &block[p_off..p_off + p_len];
        apply_pvlz_block_filter(p_raw_slice, abs_offset + p_off, fid, &mut filter_buf);
        let p_filt_qbits = estimate_lit_quarter_bits(&filter_buf);

        let mut pilot_filt = core::mem::take(&mut enc.filt_cand_buf);
        let mut pilot_raw = core::mem::take(&mut enc.filt_pilot_buf);
        pilot_filt.clear();
        pilot_raw.clear();

        *enc.iso_prev_trees = [None, None, None];
        *enc.iso_prev_nib = [None, None];
        let saved_litsub = enc.pvlz_prev_was_litsub;
        core::mem::swap(&mut enc.pvlz_prev_trees, &mut enc.iso_prev_trees);
        core::mem::swap(&mut enc.pvlz_prev_nib_trees, &mut enc.iso_prev_nib);
        enc.pvlz_prev_was_litsub = false;
        swap_pvlz_filt_tables(enc);

        let mut p_rep_f = [1usize, 4, 8, 16];
        let p_ht_f = enc.bump_pvlz_ht_base(p_len, Level::Fast);
        let r_f = encode_pvlz_v7_block_raw(
            &filter_buf,
            0,
            p_len,
            p_filt_qbits,
            Level::Fast,
            &mut p_rep_f,
            p_ht_f,
            false,
            enc,
            &mut pilot_filt,
        );

        *enc.pvlz_prev_trees = [None, None, None];
        *enc.pvlz_prev_nib_trees = [None, None];
        enc.pvlz_prev_was_litsub = false;
        let mut p_rep_r = [1usize, 4, 8, 16];
        let p_ht_r = enc.bump_pvlz_ht_base(p_len, Level::Fast);
        let r_r = encode_pvlz_v7_block_raw(
            p_raw_slice,
            0,
            p_len,
            lit_qbits,
            Level::Fast,
            &mut p_rep_r,
            p_ht_r,
            false,
            enc,
            &mut pilot_raw,
        );

        swap_pvlz_filt_tables(enc);
        core::mem::swap(&mut enc.pvlz_prev_trees, &mut enc.iso_prev_trees);
        core::mem::swap(&mut enc.pvlz_prev_nib_trees, &mut enc.iso_prev_nib);
        enc.pvlz_prev_was_litsub = saved_litsub;

        let pf_len = pilot_filt.len();
        let pr_len = pilot_raw.len();
        enc.filt_cand_buf = pilot_filt;
        enc.filt_pilot_buf = pilot_raw;
        r_f?;
        r_r?;

        if pf_len + 20 >= pr_len {
            enc.filter_buf = filter_buf;
            return encode_pvlz_v7_block_raw(
                slice, b_start, b_end, lit_qbits, level, rep, ht_base, true, enc, out,
            );
        }
    }

    apply_pvlz_block_filter(block, abs_offset, fid, &mut filter_buf);
    let filt_qbits = estimate_lit_quarter_bits(&filter_buf);
    if fid == 1 && filt_qbits > lit_qbits {
        enc.filter_buf = filter_buf;
        return encode_pvlz_v7_block_raw(
            slice, b_start, b_end, lit_qbits, level, rep, ht_base, true, enc, out,
        );
    }

    let mut filt_cand = core::mem::take(&mut enc.filt_cand_buf);
    filt_cand.clear();
    let mut filt_rep = [1usize, 4, 8, 16];
    *enc.iso_prev_trees = [None, None, None];
    *enc.iso_prev_nib = [None, None];
    let saved_litsub = enc.pvlz_prev_was_litsub;

    core::mem::swap(&mut enc.pvlz_prev_trees, &mut enc.iso_prev_trees);
    core::mem::swap(&mut enc.pvlz_prev_nib_trees, &mut enc.iso_prev_nib);
    enc.pvlz_prev_was_litsub = false;
    swap_pvlz_filt_tables(enc);

    let filt_ht_base = enc.bump_pvlz_ht_base(block_len, level);
    let filt_res = encode_pvlz_v7_block_raw(
        &filter_buf,
        0,
        block_len,
        filt_qbits,
        level,
        &mut filt_rep,
        filt_ht_base,
        false,
        enc,
        &mut filt_cand,
    );

    swap_pvlz_filt_tables(enc);
    core::mem::swap(&mut enc.pvlz_prev_trees, &mut enc.iso_prev_trees);
    core::mem::swap(&mut enc.pvlz_prev_nib_trees, &mut enc.iso_prev_nib);
    enc.pvlz_prev_was_litsub = saved_litsub;
    filt_res?;

    if 6 + filt_cand.len() < 5 + block_len {
        out.push(7);
        out.extend_from_slice(&(block_len as u32).to_le_bytes());
        out.push(fid);
        out.extend_from_slice(&filt_cand);
    } else {
        out.push(0);
        out.extend_from_slice(&(block_len as u32).to_le_bytes());
        out.extend_from_slice(block);
    }
    enc.filter_buf = filter_buf;
    enc.filt_cand_buf = filt_cand;
    Ok(())
}

pub(crate) fn encode_pvlz_v7_block_raw(
    slice: &[u8],
    b_start: usize,
    b_end: usize,
    lit_qbits: isize,
    level: Level,
    rep: &mut [usize; 4],
    ht_base: u32,
    allow_litsub: bool,
    enc: &mut Encoder,
    out: &mut Vec<u8>,
) -> Result<()> {
    let block = &slice[b_start..b_end];
    let block_len = block.len();
    if block_len < 32 {
        out.push(0);
        out.extend_from_slice(&(block_len as u32).to_le_bytes());
        out.extend_from_slice(block);
        return Ok(());
    }

    let bopts = match level {
        Level::Warp
        | Level::Hyper
        | Level::Turbo
        | Level::Sprint
        | Level::Rapid
        | Level::RapidOpt
        | Level::Fast => ByteOptions::ph()
            .with_block_size(MAX_BYTE_BLOCK_SIZE)
            .with_max_depth(9),
        Level::Balanced => ByteOptions::pha()
            .with_block_size(MAX_BYTE_BLOCK_SIZE)
            .with_max_depth(10),
        Level::High | Level::Optimal | Level::Ultra => ByteOptions::pha()
            .with_block_size(MAX_BYTE_BLOCK_SIZE)
            .with_joint_effort(JointEffort::Auto),
    };
    let of_bopts = if matches!(level, Level::High | Level::Optimal | Level::Ultra) {
        bopts.with_max_depth(7)
    } else {
        bopts.with_max_depth(8)
    };
    let lit_save_num = match level {
        Level::Warp
        | Level::Hyper
        | Level::Turbo
        | Level::Sprint
        | Level::Rapid
        | Level::RapidOpt
        | Level::Fast => 12,
        Level::Balanced => 8,
        Level::High | Level::Optimal | Level::Ultra => 4,
    };

    let saved_rep = *rep;
    let track_sub = allow_litsub
        && matches!(level, Level::High | Level::Optimal | Level::Ultra)
        && lit_qbits >= 20;

    let tlz = sp_now!();
    let num_seqs = match level {
        Level::Warp
        | Level::Hyper
        | Level::Turbo
        | Level::Sprint
        | Level::Rapid
        | Level::RapidOpt
        | Level::Fast => encode_pvlz_block_l1(slice, b_start, b_end, rep, ht_base, lit_qbits, enc),
        Level::Balanced => encode_pvlz_block_l3(
            slice, b_start, b_end, rep, ht_base, lit_qbits, track_sub, enc,
        ),
        Level::High => encode_pvlz_block_l6_lazy2(
            slice, b_start, b_end, rep, ht_base, lit_qbits, track_sub, enc,
        ),
        Level::Optimal | Level::Ultra => {
            if lit_qbits >= 30 && is_block_incompressible_fast(&slice[b_start..b_end]) {
                0
            } else {
                encode_pvlz_block_l9(
                    slice, b_start, b_end, rep, ht_base, lit_qbits, track_sub, enc,
                )
            }
        }
    };
    sp_add!(ENC_LZ, tlz);

    if num_seqs == 0 {
        let tp = sp_now!();
        *rep = saved_rep;
        if lit_qbits >= 31 {
            out.push(0);
            out.extend_from_slice(&(block_len as u32).to_le_bytes());
            out.extend_from_slice(block);
            sp_add!(ENC_PACK, tp);
            return Ok(());
        }
        enc.stream_tmp.clear();
        enc.byte_enc
            .compress_into(block, bopts, &mut enc.stream_tmp)?;
        if enc.stream_tmp.len() + 16 < block_len {
            out.push(1);
            out.extend_from_slice(&(block_len as u32).to_le_bytes());
            out.extend_from_slice(&(enc.stream_tmp.len() as u32).to_le_bytes());
            out.extend_from_slice(&enc.stream_tmp);
        } else {
            out.push(0);
            out.extend_from_slice(&(block_len as u32).to_le_bytes());
            out.extend_from_slice(block);
        }
        sp_add!(ENC_PACK, tp);
        return Ok(());
    }

    // Oodle Kraken `litsub` (`mode = 6`) vs `raw_lit` (`mode = 5`) per-`128 KiB` block auto-select!
    // Note: if `PvlzBitSink` aborted `track_sub` early, `sub_literals.len() < literals.len()`.
    let tls = sp_now!();
    let use_litsub =
        if track_sub && enc.sub_literals.len() == enc.literals.len() && enc.literals.len() >= 256 {
            let mut h_raw = [0u32; 256];
            let mut h_sub = [0u32; 256];
            let step = (enc.literals.len() / 2_048).max(1);
            let mut s_cnt = 0usize;
            let mut k = 0usize;
            while k < enc.literals.len() {
                h_raw[usize::from(enc.literals[k])] += 1;
                h_sub[usize::from(enc.sub_literals[k])] += 1;
                s_cnt += 1;
                k += step;
            }
            let est_raw = approx_entropy_bytes(&h_raw, s_cnt);
            let est_sub = approx_entropy_bytes(&h_sub, s_cnt);
            est_sub + (s_cnt / 64) + 12 < est_raw
        } else {
            false
        };
    sp_add!(ENC_LITSUB, tls);

    // Snapshot `pvlz_prev_trees` when expansion or `PurePivco` fallback is reachable (high
    // literals, tiny blocks, or small-alphabet blocks like DNA/hex where 0th-order PIVCO can beat LZ).
    let tp0 = sp_now!();
    let raw_est_bytes = (block_len * (lit_qbits.clamp(4, 32) as usize)) >> 5;
    let may_rollback = enc.literals.len() * 20 >= block_len * 13
        || block_len < 1_024
        || (lit_qbits <= 26 && raw_est_bytes + 64 < enc.literals.len() + num_seqs * 2);
    if may_rollback {
        enc.saved_prev_trees.clone_from(&enc.pvlz_prev_trees);
        enc.saved_prev_nib.clone_from(&enc.pvlz_prev_nib_trees);
    }
    let saved_litsub = enc.pvlz_prev_was_litsub;
    let checkpoint_out = out.len();
    let is_col_mode = matches!(
        level,
        Level::Warp
            | Level::Hyper
            | Level::Turbo
            | Level::Sprint
            | Level::Rapid
            | Level::RapidOpt
            | Level::Fast
            | Level::Balanced
    );
    if is_col_mode {
        out.push(12);
        out.extend_from_slice(&(block_len as u32).to_le_bytes());
        out.extend_from_slice(&(num_seqs as u32).to_le_bytes());
        out.extend_from_slice(&(enc.raw_bits_buf.len() as u32).to_le_bytes());
        out.extend_from_slice(&enc.raw_bits_buf);
        out.extend_from_slice(&(enc.extra_len_buf.len() as u32).to_le_bytes());
        out.extend_from_slice(&enc.extra_len_buf);
        out.extend_from_slice(&(enc.sub_literals.len() as u32).to_le_bytes());
        out.extend_from_slice(&enc.sub_literals);
    } else {
        out.push(if use_litsub { 6 } else { 5 });
        out.extend_from_slice(&(block_len as u32).to_le_bytes());
        out.extend_from_slice(&(num_seqs as u32).to_le_bytes());
        out.extend_from_slice(&(enc.raw_bits_buf.len() as u32).to_le_bytes());
        out.extend_from_slice(&enc.raw_bits_buf);
        out.extend_from_slice(&(enc.extra_len_buf.len() as u32).to_le_bytes());
        out.extend_from_slice(&enc.extra_len_buf);
    }
    sp_add!(ENC_PACK, tp0);

    let lit_vec = if use_litsub {
        core::mem::take(&mut enc.sub_literals)
    } else {
        core::mem::take(&mut enc.literals)
    };
    let tok_vec = core::mem::take(&mut enc.seq_tok_buf);
    let of_vec = core::mem::take(&mut enc.seq_of_buf);
    let t_el = sp_now!();
    write_pvlz_substream(
        0,
        &lit_vec,
        bopts,
        level,
        true,
        lit_save_num,
        !use_litsub,
        enc,
        out,
    )?;
    sp_add!(ENC_ENT_LIT, t_el);
    let t_et = sp_now!();
    write_pvlz_tok_substream(&tok_vec, bopts, level, 6, enc, out)?;
    sp_add!(ENC_ENT_TOK, t_et);
    let t_eo = sp_now!();
    write_pvlz_substream(2, &of_vec, of_bopts, level, false, 6, false, enc, out)?;
    sp_add!(ENC_ENT_OF, t_eo);
    enc.pvlz_prev_was_litsub = use_litsub;
    if use_litsub {
        enc.sub_literals = lit_vec;
    } else {
        enc.literals = lit_vec;
    }
    enc.seq_tok_buf = tok_vec;
    enc.seq_of_buf = of_vec;

    let tp1 = sp_now!();
    let lz_wire_len = out.len() - checkpoint_out;
    if may_rollback
        && (lz_wire_len + 8 >= block_len || (lit_qbits <= 26 && 24 + raw_est_bytes < lz_wire_len))
    {
        if lit_qbits <= 26 && 24 + raw_est_bytes < lz_wire_len {
            enc.stream_tmp.clear();
            let pure_opts = if level == Level::Fast {
                ByteOptions::ph().with_block_size(MAX_BYTE_BLOCK_SIZE)
            } else {
                ByteOptions::pha().with_block_size(MAX_BYTE_BLOCK_SIZE)
            };
            enc.byte_enc
                .compress_into(block, pure_opts, &mut enc.stream_tmp)?;
            if 9 + enc.stream_tmp.len() < lz_wire_len && 9 + enc.stream_tmp.len() < 5 + block_len {
                out.truncate(checkpoint_out);
                *rep = saved_rep;
                core::mem::swap(&mut enc.pvlz_prev_trees, &mut enc.saved_prev_trees);
                core::mem::swap(&mut enc.pvlz_prev_nib_trees, &mut enc.saved_prev_nib);
                enc.pvlz_prev_was_litsub = saved_litsub;
                out.push(1);
                out.extend_from_slice(&(block_len as u32).to_le_bytes());
                out.extend_from_slice(&(enc.stream_tmp.len() as u32).to_le_bytes());
                out.extend_from_slice(&enc.stream_tmp);
                sp_add!(ENC_PACK, tp1);
                return Ok(());
            }
        }
        if 5 + block_len <= lz_wire_len {
            out.truncate(checkpoint_out);
            *rep = saved_rep;
            core::mem::swap(&mut enc.pvlz_prev_trees, &mut enc.saved_prev_trees);
            core::mem::swap(&mut enc.pvlz_prev_nib_trees, &mut enc.saved_prev_nib);
            enc.pvlz_prev_was_litsub = saved_litsub;
            out.push(0);
            out.extend_from_slice(&(block_len as u32).to_le_bytes());
            out.extend_from_slice(block);
        }
    }
    sp_add!(ENC_PACK, tp1);
    Ok(())
}

/// Decompresses a self-contained `PVLZ` binary frame produced by [`compress_bytes`].
pub fn decompress_bytes(wire: &[u8]) -> Result<Vec<u8>> {
    let raw_len = decompressed_len(wire)?;
    let cap = raw_len
        .checked_add(WILDCOPY_SLACK)
        .ok_or_else(|| lz_err!("PVLZ decompressed length overflow"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(cap)
        .map_err(|_| lz_err!("PVLZ output allocation failed for {raw_len} bytes"))?;
    out.resize(cap, 0);
    let mut dec = Decoder::new();
    let n = decompress_bytes_into(wire, &mut dec, &mut out[..raw_len])?;
    lz_ensure_eq!(n, raw_len, "PVLZ decompressed length mismatch");
    out.truncate(raw_len);
    Ok(out)
}

/// Decompresses a `PVLZ` frame into `out[..decompressed_len(wire)]` reusing `dec`'s buffers.
pub fn decompress_bytes_into(wire: &[u8], dec: &mut Decoder, out: &mut [u8]) -> Result<usize> {
    let total_len = decompressed_len(wire)?;
    lz_ensure!(
        out.len() >= total_len,
        "PVLZ output buffer too small ({} < {total_len})",
        out.len()
    );
    let flags = wire[5];
    let has_checksum = (flags & PVLZ_FLAG_CHECKSUM) != 0;
    let (payload, expected_cksum) = if has_checksum {
        lz_ensure!(wire.len() >= 24, "Truncated PVLZ checksum trailer");
        let split = wire.len() - 8;
        let expected = u64::from_le_bytes([
            wire[split],
            wire[split + 1],
            wire[split + 2],
            wire[split + 3],
            wire[split + 4],
            wire[split + 5],
            wire[split + 6],
            wire[split + 7],
        ]);
        (&wire[..split], Some(expected))
    } else {
        (wire, None)
    };
    if total_len == 0 {
        lz_ensure_eq!(
            payload.len(),
            16,
            "Unexpected trailing bytes in empty PVLZ frame"
        );
        if let Some(expected) = expected_cksum {
            lz_ensure_eq!(
                pvlz_content_checksum(&[]),
                expected,
                "PVLZ content checksum mismatch"
            );
        }
        return Ok(0);
    }
    let out = &mut out[..total_len];

    *dec.pvlz_prev_trees = [None, None, None];
    *dec.pvlz_prev_nib_trees = [None, None];
    let multi = (flags & PVLZ_FLAG_MULTI) != 0;
    let mut rep = [1usize, 4, 8, 16];

    if multi {
        lz_ensure!(payload.len() >= 20, "Truncated PVLZ multi-block header");
        let num_blocks =
            u32::from_le_bytes([payload[16], payload[17], payload[18], payload[19]]) as usize;
        let table_end = 20usize
            .checked_add(
                num_blocks
                    .checked_mul(4)
                    .ok_or_else(|| lz_err!("PVLZ block table overflow"))?,
            )
            .ok_or_else(|| lz_err!("PVLZ block table offset overflow"))?;
        lz_ensure!(table_end <= payload.len(), "Truncated PVLZ block table");

        let mut w_cursor = table_end;
        let mut out_pos = 0usize;
        for b_idx in 0..num_blocks {
            let t = 20 + b_idx * 4;
            let b_len =
                u32::from_le_bytes([payload[t], payload[t + 1], payload[t + 2], payload[t + 3]])
                    as usize;
            let next_cursor = w_cursor
                .checked_add(b_len)
                .ok_or_else(|| lz_err!("PVLZ block offset overflow"))?;
            lz_ensure!(next_cursor <= payload.len(), "Truncated PVLZ block {b_idx}");
            let written = decode_pvlz_block(
                &payload[w_cursor..next_cursor],
                &mut rep,
                dec,
                out,
                out_pos,
                true,
            )?;
            w_cursor = next_cursor;
            out_pos += written;
        }
        lz_ensure_eq!(out_pos, total_len, "PVLZ multi-block output mismatch");
        lz_ensure_eq!(
            w_cursor,
            payload.len(),
            "Unexpected trailing bytes in PVLZ multi-block frame"
        );
    } else {
        let written = decode_pvlz_block(&payload[16..], &mut rep, dec, out, 0, true)?;
        lz_ensure_eq!(written, total_len, "PVLZ single-block output mismatch");
    }
    if let Some(expected) = expected_cksum {
        lz_ensure_eq!(
            pvlz_content_checksum(out),
            expected,
            "PVLZ content checksum mismatch"
        );
    }
    Ok(total_len)
}

pub(crate) fn decode_pvlz_block(
    bwire: &[u8],
    rep: &mut [usize; 4],
    dec: &mut Decoder,
    out: &mut [u8],
    out_start: usize,
    allow_filtered: bool,
) -> Result<usize> {
    lz_ensure!(bwire.len() >= 5, "Truncated PVLZ block header");
    let mode = bwire[0];
    let block_raw_len = u32::from_le_bytes([bwire[1], bwire[2], bwire[3], bwire[4]]) as usize;
    let out_end = out_start
        .checked_add(block_raw_len)
        .ok_or_else(|| lz_err!("PVLZ block output length overflow"))?;
    lz_ensure!(out_end <= out.len(), "PVLZ block output exceeds buffer");

    if mode == 0 {
        let tr = sp_now!();
        let raw_end = 5usize
            .checked_add(block_raw_len)
            .ok_or_else(|| lz_err!("PVLZ raw block length overflow"))?;
        lz_ensure_eq!(bwire.len(), raw_end, "Invalid raw PVLZ block length");
        out[out_start..out_end].copy_from_slice(&bwire[5..raw_end]);
        sp_add!(DEC_RAW_STRIDE, tr);
        return Ok(block_raw_len);
    }
    if mode == 1 {
        let tr = sp_now!();
        lz_ensure!(bwire.len() >= 9, "Truncated PurePivco PVLZ block");
        let comp_len =
            u32::from_le_bytes([bwire[5], bwire[6], bwire[7], cwire_b(bwire, 8)]) as usize;
        let comp_end = 9usize
            .checked_add(comp_len)
            .ok_or_else(|| lz_err!("PurePivco payload length overflow"))?;
        lz_ensure_eq!(bwire.len(), comp_end, "Invalid PurePivco payload length");
        let n = dec
            .byte_dec
            .decompress_into(&bwire[9..comp_end], &mut out[out_start..])?;
        lz_ensure_eq!(n, block_raw_len, "PurePivco block length mismatch");
        sp_add!(DEC_RAW_STRIDE, tr);
        return Ok(block_raw_len);
    }
    if mode == crate::ultra::PVLZ_MODE_ULTRA {
        let state = dec
            .ultra_dec
            .get_or_insert_with(|| Box::new(crate::ultra::UltraDecoderState::new()));
        return crate::ultra::decode_pvlz_ultra_block(
            bwire,
            block_raw_len,
            state,
            &mut dec.byte_dec,
            out,
            out_start,
        );
    }
    if mode == 7 {
        lz_ensure!(
            allow_filtered && bwire.len() >= 11,
            "Invalid PVLZ filtered block"
        );
        let fid = bwire[5];
        let mut filt_rep = [1usize, 4, 8, 16];
        dec.pvlz_iso_trees.fill_with(|| None);
        dec.pvlz_iso_nib_trees.fill_with(|| None);

        // Zero-scratch, zero-`memcpy` fast path for `fid == 2` (`E8/E9` x86 CALL/JMP): decode
        // self-contained inner block straight into `&mut out[out_start..]` and unfilter in place!
        if fid == 2 {
            core::mem::swap(&mut dec.pvlz_prev_trees, &mut dec.pvlz_iso_trees);
            core::mem::swap(&mut dec.pvlz_prev_nib_trees, &mut dec.pvlz_iso_nib_trees);
            let inner_res = decode_pvlz_block(
                &bwire[6..],
                &mut filt_rep,
                dec,
                &mut out[out_start..],
                0,
                false,
            );
            core::mem::swap(&mut dec.pvlz_prev_trees, &mut dec.pvlz_iso_trees);
            core::mem::swap(&mut dec.pvlz_prev_nib_trees, &mut dec.pvlz_iso_nib_trees);
            let written = inner_res?;
            lz_ensure_eq!(
                written,
                block_raw_len,
                "PVLZ filtered inner length mismatch"
            );
            let tu = sp_now!();
            undo_e8e9_in_place(&mut out[out_start..out_start + block_raw_len], out_start);
            sp_add!(DEC_UNDO_FILTER, tu);
            return Ok(block_raw_len);
        }

        let needed = block_raw_len + WILDCOPY_SLACK;
        let mut scratch = core::mem::take(&mut dec.filter_scratch);
        if scratch.len() < needed {
            scratch.resize(needed, 0);
        }
        core::mem::swap(&mut dec.pvlz_prev_trees, &mut dec.pvlz_iso_trees);
        core::mem::swap(&mut dec.pvlz_prev_nib_trees, &mut dec.pvlz_iso_nib_trees);
        let inner_res = decode_pvlz_block(&bwire[6..], &mut filt_rep, dec, &mut scratch, 0, false);
        core::mem::swap(&mut dec.pvlz_prev_trees, &mut dec.pvlz_iso_trees);
        core::mem::swap(&mut dec.pvlz_prev_nib_trees, &mut dec.pvlz_iso_nib_trees);
        let written = match inner_res {
            Ok(w) => w,
            Err(e) => {
                dec.filter_scratch = scratch;
                return Err(e);
            }
        };
        if written != block_raw_len {
            dec.filter_scratch = scratch;
            return Err(lz_err!("PVLZ filtered inner length mismatch"));
        }
        let tu = sp_now!();
        let u_res = undo_pvlz_block_filter(
            &scratch[..block_raw_len],
            out_start,
            fid,
            &mut out[out_start..out_start + block_raw_len],
        );
        sp_add!(DEC_UNDO_FILTER, tu);
        dec.filter_scratch = scratch;
        u_res?;
        return Ok(block_raw_len);
    }

    if mode == 8 {
        let tl = sp_now!();
        let r = decode_pvlz_turbo_block(bwire, block_raw_len, dec, out, out_start);
        sp_add!(DEC_LZ_EXEC, tl);
        return r;
    }
    if mode == 9 {
        return decode_pvlz_turbo_pivco_block(bwire, block_raw_len, dec, out, out_start);
    }
    if mode == 10 {
        return decode_pvlz_rapid_block(bwire, block_raw_len, dec, out, out_start);
    }
    if mode == 11 {
        let tr = sp_now!();
        let r = decode_pvlz_stride_split_block(bwire, block_raw_len, dec, out, out_start);
        sp_add!(DEC_RAW_STRIDE, tr);
        return r;
    }
    if mode == 12 {
        return decode_pvlz_col_block(bwire, block_raw_len, rep, dec, out, out_start);
    }
    if mode == 13 {
        let tl = sp_now!();
        let r = decode_pvlz_pak_block::<MIN_MATCH_TURBO, 1>(bwire, block_raw_len, out, out_start);
        sp_add!(DEC_LZ_EXEC, tl);
        return r;
    }

    lz_ensure!(mode == 5 || mode == 6, "Unsupported PVLZ block mode {mode}");
    let litsub_mode = mode == 6;
    lz_ensure!(bwire.len() >= 17, "Truncated PVLZ mode-5/6 block header");

    let num_seqs = u32::from_le_bytes([bwire[5], bwire[6], bwire[7], bwire[8]]) as usize;
    let rb_len = u32::from_le_bytes([bwire[9], bwire[10], bwire[11], bwire[12]]) as usize;
    let mut cur = 13usize;
    lz_ensure!(
        cur.checked_add(rb_len)
            .is_some_and(|e| e + 8 <= bwire.len()),
        "Truncated PVLZ raw_bits"
    );
    let bwire_from_rb = &bwire[cur..];
    cur += rb_len;

    let el_len =
        u32::from_le_bytes([bwire[cur], bwire[cur + 1], bwire[cur + 2], bwire[cur + 3]]) as usize;
    cur += 4;
    lz_ensure!(cur + el_len <= bwire.len(), "Truncated PVLZ extra_len");
    let extra_len = &bwire[cur..cur + el_len];
    cur += el_len;

    // Zero-copy slice helper for `mode == 0` RAW substreams: borrows directly from `bwire`
    // whenever `need_pad` slack bytes exist in `bwire`, avoiding `wire -> scratch -> out` double copy!
    let t_dl = sp_now!();
    let lit_res: (&[u8], usize) = if cur + 5 <= bwire.len() && bwire[cur + 4] == 0 {
        let rl = u32::from_le_bytes([bwire[cur], bwire[cur + 1], bwire[cur + 2], bwire[cur + 3]])
            as usize;
        if cur
            .checked_add(5 + rl + WILDCOPY_SLACK)
            .is_some_and(|e| e <= bwire.len())
        {
            let s = cur + 5;
            cur = s + rl;
            (&bwire[s..s + rl + WILDCOPY_SLACK], rl)
        } else {
            let n = decode_byte_substream(
                0,
                bwire,
                &mut cur,
                block_raw_len,
                &mut dec.pvlz_prev_trees,
                &mut dec.pvlz_prev_nib_trees,
                &mut dec.ll_buf,
                &mut dec.ml_buf,
                &mut dec.byte_dec,
                &mut dec.lit_buf,
            )?;
            (&dec.lit_buf, n)
        }
    } else {
        let n = decode_byte_substream(
            0,
            bwire,
            &mut cur,
            block_raw_len,
            &mut dec.pvlz_prev_trees,
            &mut dec.pvlz_prev_nib_trees,
            &mut dec.ll_buf,
            &mut dec.ml_buf,
            &mut dec.byte_dec,
            &mut dec.lit_buf,
        )?;
        (&dec.lit_buf, n)
    };
    let (lit_slice, lit_total) = lit_res;
    sp_add!(DEC_ENT_LIT, t_dl);

    let t_dt = sp_now!();
    let (tok_slice, tok_len): (&[u8], usize) = if cur + 5 <= bwire.len() && bwire[cur + 4] == 0 {
        let rl = u32::from_le_bytes([bwire[cur], bwire[cur + 1], bwire[cur + 2], bwire[cur + 3]])
            as usize;
        let s = cur + 5;
        lz_ensure!(
            s.checked_add(rl).is_some_and(|e| e <= bwire.len()),
            "Truncated raw PVLZ tok substream"
        );
        cur = s + rl;
        (&bwire[s..s + rl], rl)
    } else {
        let n = decode_byte_substream(
            1,
            bwire,
            &mut cur,
            block_raw_len,
            &mut dec.pvlz_prev_trees,
            &mut dec.pvlz_prev_nib_trees,
            &mut dec.ll_buf,
            &mut dec.ml_buf,
            &mut dec.byte_dec,
            &mut dec.tok_buf,
        )?;
        (&dec.tok_buf[..n], n)
    };
    sp_add!(DEC_ENT_TOK, t_dt);

    let t_do = sp_now!();
    let (of_slice, of_len): (&[u8], usize) = if cur + 5 <= bwire.len() && bwire[cur + 4] == 0 {
        let rl = u32::from_le_bytes([bwire[cur], bwire[cur + 1], bwire[cur + 2], bwire[cur + 3]])
            as usize;
        let s = cur + 5;
        lz_ensure!(
            s.checked_add(rl).is_some_and(|e| e <= bwire.len()),
            "Truncated raw PVLZ of substream"
        );
        cur = s + rl;
        (&bwire[s..s + rl], rl)
    } else {
        let n = decode_byte_substream(
            2,
            bwire,
            &mut cur,
            block_raw_len,
            &mut dec.pvlz_prev_trees,
            &mut dec.pvlz_prev_nib_trees,
            &mut dec.ll_buf,
            &mut dec.ml_buf,
            &mut dec.byte_dec,
            &mut dec.of_buf,
        )?;
        (&dec.of_buf[..n], n)
    };
    sp_add!(DEC_ENT_OF, t_do);
    lz_ensure_eq!(
        cur,
        bwire.len(),
        "Unexpected trailing bytes in PVLZ mode-5/6 block"
    );
    lz_ensure!(
        tok_len == num_seqs && of_len == num_seqs,
        "PVLZ mode-5/6 sequence length mismatch"
    );

    let t_ex = sp_now!();
    let written = exec_pvlz_v7_block(
        lit_slice,
        lit_total,
        tok_slice,
        of_slice,
        bwire_from_rb,
        rb_len,
        extra_len,
        litsub_mode,
        rep,
        out,
        out_start,
        block_raw_len,
    )?;
    sp_add!(DEC_LZ_EXEC, t_ex);
    lz_ensure_eq!(
        written,
        block_raw_len,
        "PVLZ mode-5/6 block output mismatch"
    );
    Ok(written)
}

#[inline(always)]
unsafe fn unpack_pvlz_col_batch16(
    tok_p: *const u8,
    of_hi_p: *const u8,
    of_extra_p: &mut *const u8,
    of_extra_end: *const u8,
    extra_ll_p: &mut *const u8,
    extra_ll_end: *const u8,
    extra_ml_p: &mut *const u8,
    extra_ml_end: *const u8,
    r0: &mut u32,
    r1: &mut u32,
    r2: &mut u32,
    lls: &mut [u32; 16],
    mls: &mut [u32; 16],
    offs: &mut [u32; 16],
) -> Option<(usize, usize)> {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe {
        use core::arch::aarch64::{
            vaddlvq_u8, vaddq_u8, vaddq_u32, vaddv_u8, vandq_u8, vbslq_u8, vceqq_u8, vcgeq_u8,
            vdupq_n_u8, vdupq_n_u32, vextq_u8, vget_high_u8, vget_high_u16, vget_low_u8,
            vget_low_u16, vld1q_u8, vld1q_u8_x2, vmaxvq_u8, vminvq_u8, vmovl_u8, vmovl_u16,
            vqtbl2q_u8, vreinterpretq_u16_u8, vreinterpretq_u32_u16, vshrq_n_u8, vst1q_u8,
            vst1q_u32, vsubq_u8, vzip1q_u8, vzip1q_u16, vzip2q_u8, vzip2q_u16,
        };
        const BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

        let t = vld1q_u8(tok_p);
        let ll4 = vshrq_n_u8::<4>(t);
        let ml4 = vandq_u8(t, vdupq_n_u8(0x0F));
        let ml_u8 = vaddq_u8(ml4, vdupq_n_u8(4));

        let mut batch_lit = vaddlvq_u8(ll4) as usize;
        let mut batch_out = batch_lit + (vaddlvq_u8(ml_u8) as usize);

        let ll_lo16 = vmovl_u8(vget_low_u8(ll4));
        let ll_hi16 = vmovl_u8(vget_high_u8(ll4));
        vst1q_u32(lls.as_mut_ptr(), vmovl_u16(vget_low_u16(ll_lo16)));
        vst1q_u32(lls.as_mut_ptr().add(4), vmovl_u16(vget_high_u16(ll_lo16)));
        vst1q_u32(lls.as_mut_ptr().add(8), vmovl_u16(vget_low_u16(ll_hi16)));
        vst1q_u32(lls.as_mut_ptr().add(12), vmovl_u16(vget_high_u16(ll_hi16)));

        let ml_lo16 = vmovl_u8(vget_low_u8(ml_u8));
        let ml_hi16 = vmovl_u8(vget_high_u8(ml_u8));
        vst1q_u32(mls.as_mut_ptr(), vmovl_u16(vget_low_u16(ml_lo16)));
        vst1q_u32(mls.as_mut_ptr().add(4), vmovl_u16(vget_high_u16(ml_lo16)));
        vst1q_u32(mls.as_mut_ptr().add(8), vmovl_u16(vget_low_u16(ml_hi16)));
        vst1q_u32(mls.as_mut_ptr().add(12), vmovl_u16(vget_high_u16(ml_hi16)));

        if vmaxvq_u8(ll4) == 15 {
            let w = vld1q_u8(BIT_WEIGHTS.as_ptr());
            let eq = vandq_u8(vceqq_u8(ll4, vdupq_n_u8(15)), w);
            let mut mask =
                u32::from(vaddv_u8(vget_low_u8(eq))) | (u32::from(vaddv_u8(vget_high_u8(eq))) << 8);
            while mask != 0 {
                let i = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let extra = read_col_varbyte_ptr(extra_ll_p, extra_ll_end)?;
                *lls.get_unchecked_mut(i) = 15u32.checked_add(extra)?;
                batch_lit = batch_lit.checked_add(extra as usize)?;
                batch_out = batch_out.checked_add(extra as usize)?;
            }
        }
        if vmaxvq_u8(ml4) == 15 {
            let w = vld1q_u8(BIT_WEIGHTS.as_ptr());
            let eq = vandq_u8(vceqq_u8(ml4, vdupq_n_u8(15)), w);
            let mut mask =
                u32::from(vaddv_u8(vget_low_u8(eq))) | (u32::from(vaddv_u8(vget_high_u8(eq))) << 8);
            while mask != 0 {
                let i = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let extra = read_col_varbyte_ptr(extra_ml_p, extra_ml_end)?;
                *mls.get_unchecked_mut(i) = 19u32.checked_add(extra)?;
                batch_out = batch_out.checked_add(extra as usize)?;
            }
        }

        // Unpack 16 byte-aligned offsets via NEON exclusive prefix sum + `vqtbl2q_u8` gather.
        let hi = vld1q_u8(of_hi_p);
        let m1 = vcgeq_u8(hi, vdupq_n_u8(35));
        let m2 = vcgeq_u8(hi, vdupq_n_u8(99));
        let nb = vaddq_u8(vshrq_n_u8::<7>(m1), vshrq_n_u8::<7>(m2));
        let total_extra = vaddlvq_u8(nb) as usize;
        if total_extra > (of_extra_end as usize).saturating_sub(*of_extra_p as usize) {
            return None;
        }

        let zero = vdupq_n_u8(0);
        let s1 = vaddq_u8(nb, vextq_u8::<15>(zero, nb));
        let s2 = vaddq_u8(s1, vextq_u8::<14>(zero, s1));
        let s4 = vaddq_u8(s2, vextq_u8::<12>(zero, s2));
        let inc = vaddq_u8(s4, vextq_u8::<8>(zero, s4));
        let pos = vsubq_u8(inc, nb);

        let extra_tbl = vld1q_u8_x2(*of_extra_p);
        *of_extra_p = (*of_extra_p).add(total_extra);

        let lo_g = vqtbl2q_u8(extra_tbl, pos);
        let mid_g = vqtbl2q_u8(extra_tbl, vaddq_u8(pos, vdupq_n_u8(1)));

        let b0 = vbslq_u8(m1, lo_g, vsubq_u8(hi, vdupq_n_u8(3)));
        let b1 = vandq_u8(m1, vbslq_u8(m2, mid_g, vsubq_u8(hi, vdupq_n_u8(35))));
        let b2 = vandq_u8(m2, vsubq_u8(hi, vdupq_n_u8(99)));

        let w01_lo = vreinterpretq_u16_u8(vzip1q_u8(b0, b1));
        let w01_hi = vreinterpretq_u16_u8(vzip2q_u8(b0, b1));
        let w23_lo = vreinterpretq_u16_u8(vzip1q_u8(b2, zero));
        let w23_hi = vreinterpretq_u16_u8(vzip2q_u8(b2, zero));
        let one32 = vdupq_n_u32(1);

        vst1q_u32(
            offs.as_mut_ptr(),
            vaddq_u32(vreinterpretq_u32_u16(vzip1q_u16(w01_lo, w23_lo)), one32),
        );
        vst1q_u32(
            offs.as_mut_ptr().add(4),
            vaddq_u32(vreinterpretq_u32_u16(vzip2q_u16(w01_lo, w23_lo)), one32),
        );
        vst1q_u32(
            offs.as_mut_ptr().add(8),
            vaddq_u32(vreinterpretq_u32_u16(vzip1q_u16(w01_hi, w23_hi)), one32),
        );
        vst1q_u32(
            offs.as_mut_ptr().add(12),
            vaddq_u32(vreinterpretq_u32_u16(vzip2q_u16(w01_hi, w23_hi)), one32),
        );

        if vminvq_u8(hi) >= 3 {
            *r2 = offs[13];
            *r1 = offs[14];
            *r0 = offs[15];
        } else {
            let mut tr0 = *r0;
            let mut tr1 = *r1;
            let mut tr2 = *r2;
            let mut hi_arr = [0u8; 16];
            vst1q_u8(hi_arr.as_mut_ptr(), hi);
            for i in 0..16 {
                let h = *hi_arr.get_unchecked(i);
                let o_raw = *offs.get_unchecked(i);
                let o01 = core::hint::select_unpredictable(h == 0, tr0, tr1);
                let o_rep = core::hint::select_unpredictable(h < 2, o01, tr2);
                let o = core::hint::select_unpredictable(h < 3, o_rep, o_raw);
                tr2 = core::hint::select_unpredictable(h >= 2, tr1, tr2);
                tr1 = core::hint::select_unpredictable(h >= 1, tr0, tr1);
                tr0 = o;
                *offs.get_unchecked_mut(i) = o;
            }
            *r0 = tr0;
            *r1 = tr1;
            *r2 = tr2;
        }
        Some((batch_lit, batch_out))
    }

    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    unsafe {
        let mut tr0 = *r0;
        let mut tr1 = *r1;
        let mut tr2 = *r2;
        let mut batch_lit = 0usize;
        let mut batch_out = 0usize;
        for i in 0..16 {
            let t = *tok_p.add(i);
            let ll4 = u32::from(t >> 4);
            let ml4 = u32::from(t & 0x0F);
            lls[i] = if ll4 == 15 {
                15u32.checked_add(read_col_varbyte_ptr(extra_ll_p, extra_ll_end)?)?
            } else {
                ll4
            };
            mls[i] = if ml4 == 15 {
                19u32.checked_add(read_col_varbyte_ptr(extra_ml_p, extra_ml_end)?)?
            } else {
                ml4 + 4
            };
            let ll_usize = lls[i] as usize;
            let ml_usize = mls[i] as usize;
            batch_lit = batch_lit.checked_add(ll_usize)?;
            batch_out = batch_out.checked_add(ll_usize)?.checked_add(ml_usize)?;
            let h = *of_hi_p.add(i);
            let o_raw = if h < 3 {
                0
            } else if h < 35 {
                u32::from(h - 2)
            } else if h < 99 {
                if *of_extra_p >= of_extra_end {
                    return None;
                }
                let lo = u32::from(**of_extra_p);
                *of_extra_p = (*of_extra_p).add(1);
                (u32::from(h - 35) << 8) + lo + 1
            } else {
                if (of_extra_end as usize).saturating_sub(*of_extra_p as usize) < 2 {
                    return None;
                }
                let lo = u32::from(u16::from_le_bytes(*((*of_extra_p).cast::<[u8; 2]>())));
                *of_extra_p = (*of_extra_p).add(2);
                (u32::from(h - 99) << 16) + lo + 1
            };
            let o01 = core::hint::select_unpredictable(h == 0, tr0, tr1);
            let o_rep = core::hint::select_unpredictable(h < 2, o01, tr2);
            let o = core::hint::select_unpredictable(h < 3, o_rep, o_raw);
            tr2 = core::hint::select_unpredictable(h >= 2, tr1, tr2);
            tr1 = core::hint::select_unpredictable(h >= 1, tr0, tr1);
            tr0 = o;
            offs[i] = o;
        }
        *r0 = tr0;
        *r1 = tr1;
        *r2 = tr2;
        Some((batch_lit, batch_out))
    }
}

#[inline(never)]
#[expect(clippy::too_many_arguments)]
pub(crate) fn exec_pvlz_col_block<const CHECK_OFF: bool>(
    lits_padded: &[u8],
    lit_total: usize,
    toks: &[u8],
    of_hi: &[u8],
    of_extra_buf: &[u8],
    oe_len: usize,
    extra_ll: &[u8],
    extra_ml: &[u8],
    rep: &mut [usize; 4],
    out: &mut [u8],
    out_start: usize,
    block_raw_len: usize,
) -> Result<usize> {
    let num_seqs = toks.len();
    let out_block_end = out_start + block_raw_len;
    let out_base = out.as_mut_ptr();
    let lit_base = lits_padded.as_ptr();
    let tok_base = toks.as_ptr();
    let of_hi_base = of_hi.as_ptr();
    let oe_base = of_extra_buf.as_ptr();
    let ell_base = extra_ll.as_ptr();
    let eml_base = extra_ml.as_ptr();

    let safe_out_end = out_block_end.min(out.len().saturating_sub(64));
    let safe_lit_end = lit_total.min(lits_padded.len().saturating_sub(48));
    let has_oe_slack = of_extra_buf.len().saturating_sub(oe_len) >= 32;
    let safe_oe_end = if has_oe_slack {
        oe_len
    } else {
        oe_len.saturating_sub(32)
    };

    let mut r0 = rep[0] as u32;
    let mut r1 = rep[1] as u32;
    let mut r2 = rep[2] as u32;

    let mut seq_idx = 0usize;
    let mut lls = [0u32; 16];
    let mut mls = [0u32; 16];
    let mut offs = [0u32; 16];

    let (mut lit_rel, mut out_pos, mut oe_pos, mut ell_pos, mut eml_pos) = unsafe {
        let safe_out_p = out_base.add(safe_out_end);
        let safe_lit_p = lit_base.add(safe_lit_end);
        let safe_oe_p = oe_base.add(safe_oe_end);
        let oe_end_p = oe_base.add(oe_len);
        let ell_end_p = ell_base.add(extra_ll.len());
        let eml_end_p = eml_base.add(extra_ml.len());

        let mut lit_p = lit_base;
        let mut out_p = out_base.add(out_start);
        let mut oe_p = oe_base;
        let mut ell_p = ell_base;
        let mut eml_p = eml_base;

        while seq_idx + 16 <= num_seqs
            && oe_p <= safe_oe_p
            && out_p <= safe_out_p
            && lit_p <= safe_lit_p
        {
            let saved_oe = oe_p;
            let saved_ell = ell_p;
            let saved_eml = eml_p;
            let saved_reps = (r0, r1, r2);
            let Some((batch_lit, batch_out)) = unpack_pvlz_col_batch16(
                tok_base.add(seq_idx),
                of_hi_base.add(seq_idx),
                &mut oe_p,
                oe_end_p,
                &mut ell_p,
                ell_end_p,
                &mut eml_p,
                eml_end_p,
                &mut r0,
                &mut r1,
                &mut r2,
                &mut lls,
                &mut mls,
                &mut offs,
            ) else {
                oe_p = saved_oe;
                ell_p = saved_ell;
                eml_p = saved_eml;
                (r0, r1, r2) = saved_reps;
                break;
            };
            let rem_out = safe_out_p.offset_from(out_p) as usize;
            let rem_lit = safe_lit_p.offset_from(lit_p) as usize;
            if batch_out > rem_out || batch_lit > rem_lit {
                oe_p = saved_oe;
                ell_p = saved_ell;
                eml_p = saved_eml;
                (r0, r1, r2) = saved_reps;
                break;
            }

            for i in 0..16usize {
                let ll = *lls.get_unchecked(i) as usize;
                let ml = *mls.get_unchecked(i) as usize;
                let off = *offs.get_unchecked(i) as usize;
                let match_out_p = out_p.add(ll);
                let next_out_p = match_out_p.add(ml);
                if CHECK_OFF {
                    let cur_out_pos = match_out_p.offset_from(out_base) as usize;
                    lz_ensure!(off > 0 && off <= cur_out_pos, "Invalid PVLZ-Col offset");
                }
                let sp = match_out_p.sub(off);

                prefetch_l1(sp);
                copy16_neon(out_p, lit_p);
                if ll > 16 {
                    wildcopy_step32_cold(out_p.add(16), lit_p.add(16), ll - 16);
                }
                lit_p = lit_p.add(ll);

                if off >= 32 {
                    copy32_neon(match_out_p, sp);
                    if ml > 32 {
                        wildcopy_step32_cold(match_out_p.add(32), sp.add(32), ml - 32);
                    }
                } else if off >= 16 {
                    copy16_neon(match_out_p, sp);
                    if ml > 16 {
                        wildcopy_step16(match_out_p.add(16), sp.add(16), ml - 16);
                    }
                } else if off >= ml {
                    copy16_neon(match_out_p, sp);
                } else {
                    copy_pak_overlap_cold(match_out_p, off, ml);
                }
                out_p = next_out_p;
            }
            seq_idx += 16;
        }

        (
            lit_p.offset_from(lit_base) as usize,
            out_p.offset_from(out_base) as usize,
            oe_p.offset_from(oe_base) as usize,
            ell_p.offset_from(ell_base) as usize,
            eml_p.offset_from(eml_base) as usize,
        )
    };

    // Fully checked scalar tail for remaining sequences.
    while seq_idx < num_seqs {
        let t = toks[seq_idx];
        let ll4 = usize::from(t >> 4);
        let ml4 = usize::from(t & 0x0F);
        let ll = if ll4 == 15 {
            15usize
                .checked_add(read_col_varbyte_checked(extra_ll, &mut ell_pos)?)
                .ok_or_else(|| lz_err!("PVLZ-Col ll overflow"))?
        } else {
            ll4
        };
        let ml = if ml4 == 15 {
            19usize
                .checked_add(read_col_varbyte_checked(extra_ml, &mut eml_pos)?)
                .ok_or_else(|| lz_err!("PVLZ-Col ml overflow"))?
        } else {
            ml4 + 4
        };
        let h = of_hi[seq_idx];
        let off = if h == 0 {
            r0 as usize
        } else if h == 1 {
            core::mem::swap(&mut r1, &mut r0);
            r0 as usize
        } else if h == 2 {
            let o = r2;
            r2 = r1;
            r1 = r0;
            r0 = o;
            o as usize
        } else {
            let o = if h < 35 {
                u32::from(h - 2)
            } else if h < 99 {
                lz_ensure!(oe_pos < oe_len, "Truncated PVLZ-Col 1B offset");
                let lo = u32::from(of_extra_buf[oe_pos]);
                oe_pos += 1;
                (u32::from(h - 35) << 8) + lo + 1
            } else {
                lz_ensure!(oe_pos + 2 <= oe_len, "Truncated PVLZ-Col 2B offset");
                let lo = u32::from(u16::from_le_bytes([
                    of_extra_buf[oe_pos],
                    of_extra_buf[oe_pos + 1],
                ]));
                oe_pos += 2;
                (u32::from(h - 99) << 16) + lo + 1
            };
            r2 = r1;
            r1 = r0;
            r0 = o;
            o as usize
        };
        let m_pos = out_pos
            .checked_add(ll)
            .ok_or_else(|| lz_err!("PVLZ-Col ll overflow"))?;
        let next_out = m_pos
            .checked_add(ml)
            .ok_or_else(|| lz_err!("PVLZ-Col ml overflow"))?;
        lz_ensure!(
            off > 0
                && off <= m_pos
                && next_out <= out_block_end
                && lit_rel.checked_add(ll).is_some_and(|e| e <= lit_total),
            "Invalid PVLZ-Col sequence"
        );
        if ll > 0 {
            copy_padded_to_out(out, out_pos, lits_padded, lit_rel, ll);
            lit_rel += ll;
        }
        copy_window_match(out, m_pos, off, ml);
        out_pos = next_out;
        seq_idx += 1;
    }

    let rem_lit = lit_total
        .checked_sub(lit_rel)
        .ok_or_else(|| lz_err!("PVLZ-Col literal overrun"))?;
    lz_ensure!(
        oe_pos == oe_len
            && ell_pos == extra_ll.len()
            && eml_pos == extra_ml.len()
            && out_pos + rem_lit == out_block_end,
        "PVLZ-Col trailing length mismatch"
    );
    copy_padded_to_out(out, out_pos, lits_padded, lit_rel, rem_lit);
    rep[0] = r0 as usize;
    rep[1] = r1 as usize;
    rep[2] = r2 as usize;
    Ok(block_raw_len)
}

pub(crate) fn decode_pvlz_col_block(
    bwire: &[u8],
    block_raw_len: usize,
    rep: &mut [usize; 4],
    dec: &mut Decoder,
    out: &mut [u8],
    out_start: usize,
) -> Result<usize> {
    lz_ensure!(bwire.len() >= 21, "Truncated PVLZ mode-12 header");
    let num_seqs = u32::from_le_bytes([bwire[5], bwire[6], bwire[7], bwire[8]]) as usize;
    let oe_len = u32::from_le_bytes([bwire[9], bwire[10], bwire[11], bwire[12]]) as usize;
    let mut cur = 13usize;
    lz_ensure!(
        cur.checked_add(oe_len)
            .is_some_and(|e| e + 8 <= bwire.len()),
        "Truncated PVLZ-Col of_extra"
    );
    let of_extra_buf = &bwire[cur..];
    cur += oe_len;

    let ell_len =
        u32::from_le_bytes([bwire[cur], bwire[cur + 1], bwire[cur + 2], bwire[cur + 3]]) as usize;
    cur += 4;
    lz_ensure!(
        cur.checked_add(ell_len)
            .is_some_and(|e| e + 4 <= bwire.len()),
        "Truncated PVLZ-Col extra_ll"
    );
    let extra_ll = &bwire[cur..cur + ell_len];
    cur += ell_len;

    let eml_len =
        u32::from_le_bytes([bwire[cur], bwire[cur + 1], bwire[cur + 2], bwire[cur + 3]]) as usize;
    cur += 4;
    lz_ensure!(
        cur.checked_add(eml_len).is_some_and(|e| e <= bwire.len()),
        "Truncated PVLZ-Col extra_ml"
    );
    let extra_ml = &bwire[cur..cur + eml_len];
    cur += eml_len;

    let t_dl = sp_now!();
    let (lit_slice, lit_total): (&[u8], usize) = if cur + 5 <= bwire.len() && bwire[cur + 4] == 0 {
        let rl = u32::from_le_bytes([bwire[cur], bwire[cur + 1], bwire[cur + 2], bwire[cur + 3]])
            as usize;
        if cur
            .checked_add(5 + rl + WILDCOPY_SLACK)
            .is_some_and(|e| e <= bwire.len())
        {
            let s = cur + 5;
            cur = s + rl;
            (&bwire[s..s + rl + WILDCOPY_SLACK], rl)
        } else {
            let n = decode_byte_substream(
                0,
                bwire,
                &mut cur,
                block_raw_len,
                &mut dec.pvlz_prev_trees,
                &mut dec.pvlz_prev_nib_trees,
                &mut dec.ll_buf,
                &mut dec.ml_buf,
                &mut dec.byte_dec,
                &mut dec.lit_buf,
            )?;
            (&dec.lit_buf, n)
        }
    } else {
        let n = decode_byte_substream(
            0,
            bwire,
            &mut cur,
            block_raw_len,
            &mut dec.pvlz_prev_trees,
            &mut dec.pvlz_prev_nib_trees,
            &mut dec.ll_buf,
            &mut dec.ml_buf,
            &mut dec.byte_dec,
            &mut dec.lit_buf,
        )?;
        (&dec.lit_buf, n)
    };
    sp_add!(DEC_ENT_LIT, t_dl);

    let t_dt = sp_now!();
    let (tok_slice, tok_len): (&[u8], usize) = if cur + 5 <= bwire.len() && bwire[cur + 4] == 0 {
        let rl = u32::from_le_bytes([bwire[cur], bwire[cur + 1], bwire[cur + 2], bwire[cur + 3]])
            as usize;
        let s = cur + 5;
        lz_ensure!(
            s.checked_add(rl).is_some_and(|e| e <= bwire.len()),
            "Truncated raw PVLZ-Col tok"
        );
        cur = s + rl;
        (&bwire[s..s + rl], rl)
    } else {
        let n = decode_byte_substream(
            1,
            bwire,
            &mut cur,
            block_raw_len,
            &mut dec.pvlz_prev_trees,
            &mut dec.pvlz_prev_nib_trees,
            &mut dec.ll_buf,
            &mut dec.ml_buf,
            &mut dec.byte_dec,
            &mut dec.tok_buf,
        )?;
        (&dec.tok_buf[..n], n)
    };
    sp_add!(DEC_ENT_TOK, t_dt);

    let t_do = sp_now!();
    let (of_slice, of_len): (&[u8], usize) = if cur + 5 <= bwire.len() && bwire[cur + 4] == 0 {
        let rl = u32::from_le_bytes([bwire[cur], bwire[cur + 1], bwire[cur + 2], bwire[cur + 3]])
            as usize;
        let s = cur + 5;
        lz_ensure!(
            s.checked_add(rl).is_some_and(|e| e <= bwire.len()),
            "Truncated raw PVLZ-Col of_hi"
        );
        cur = s + rl;
        (&bwire[s..s + rl], rl)
    } else {
        let n = decode_byte_substream(
            2,
            bwire,
            &mut cur,
            block_raw_len,
            &mut dec.pvlz_prev_trees,
            &mut dec.pvlz_prev_nib_trees,
            &mut dec.ll_buf,
            &mut dec.ml_buf,
            &mut dec.byte_dec,
            &mut dec.of_buf,
        )?;
        (&dec.of_buf[..n], n)
    };
    sp_add!(DEC_ENT_OF, t_do);
    lz_ensure_eq!(
        cur,
        bwire.len(),
        "Unexpected trailing bytes in PVLZ-Col block"
    );

    lz_ensure!(
        tok_len == num_seqs && of_len == num_seqs,
        "PVLZ-Col sequence length mismatch"
    );
    let max_hi = max_u8_slice(of_slice);
    lz_ensure!(max_hi <= 162, "Invalid PVLZ-Col offset code");
    let max_possible_off = if max_hi < 3 {
        0
    } else if max_hi < 35 {
        usize::from(max_hi - 2)
    } else if max_hi < 99 {
        (usize::from(max_hi - 35) << 8) + 256
    } else {
        (usize::from(max_hi - 99) << 16) + 65_536
    };
    let max_rep = rep[0].max(rep[1]).max(rep[2]);
    let need_off_check = max_possible_off.max(max_rep) > out_start;

    let t_ex = sp_now!();
    let written = if need_off_check {
        exec_pvlz_col_block::<true>(
            lit_slice,
            lit_total,
            tok_slice,
            of_slice,
            of_extra_buf,
            oe_len,
            extra_ll,
            extra_ml,
            rep,
            out,
            out_start,
            block_raw_len,
        )?
    } else {
        exec_pvlz_col_block::<false>(
            lit_slice,
            lit_total,
            tok_slice,
            of_slice,
            of_extra_buf,
            oe_len,
            extra_ll,
            extra_ml,
            rep,
            out,
            out_start,
            block_raw_len,
        )?
    };
    sp_add!(DEC_LZ_EXEC, t_ex);
    Ok(written)
}

#[inline(always)]
pub(crate) fn read_pvlz_len_overflow(extra_len: &[u8], el_pos: &mut usize) -> Result<usize> {
    let p = *el_pos;
    lz_ensure!(p < extra_len.len(), "Truncated PVLZ extra_len");
    let b = extra_len[p];
    if b < 255 {
        *el_pos = p + 1;
        Ok(262 + usize::from(b))
    } else {
        lz_ensure!(
            extra_len.len().saturating_sub(p) >= 5,
            "Truncated u32 PVLZ extra_len"
        );
        *el_pos = p + 5;
        let raw = u32::from_le_bytes([
            extra_len[p + 1],
            extra_len[p + 2],
            extra_len[p + 3],
            extra_len[p + 4],
        ]);
        usize::try_from(raw)
            .ok()
            .and_then(|v| v.checked_add(262))
            .ok_or_else(|| lz_err!("PVLZ extra_len overflow"))
    }
}

#[inline(always)]
pub(crate) fn decode_code4_slow(
    code4: u8,
    word: u64,
    bit_shift: usize,
    extra_len: &[u8],
    el_pos: &mut usize,
) -> Result<(usize, usize)> {
    if code4 < 8 {
        Ok((usize::from(code4), 0))
    } else if code4 < 15 {
        let nb = usize::from(code4 - 7);
        let base = (1usize << nb) + 6;
        let ex = ((word >> bit_shift) as usize) & ((1usize << nb) - 1);
        Ok((base + ex, nb))
    } else {
        Ok((read_pvlz_len_overflow(extra_len, el_pos)?, 0))
    }
}

/// Register-resident, zero-spill `PVLZ` v12 fast-path sequence execution kernel (`td >= 0`:
/// all non-overflow tokens, `lit_len <= 261`, `match_len <= 265`), with branchless `bit_pos`
/// advancement, branchless `csel` `rep[0..3]` rotation, inline NEON short-overlap copy, 32B
/// wildcopy tails, and match-source `prfm pldl1keep`.
/// Caller guarantees `of_codes` was pre-validated (`max_oc <= PVLZ_MAX_OF_CODE`) and, when
/// `CHECK_OFF == false`, that `out_start >= max_possible_off(max_oc).max(max(rep))`.
#[inline(never)]
#[expect(clippy::too_many_arguments)]
unsafe fn exec_pvlz_v7_fast<const LITSUB: bool, const CHECK_OFF: bool>(
    mut lit_p: *const u8,
    safe_lit_p: *const u8,
    mut tok_p: *const u8,
    tok_end: *const u8,
    mut of_p: *const u8,
    bits_ptr: *const u8,
    mut bit_pos: usize,
    max_bits: usize,
    out_base: *mut u8,
    mut out_p: *mut u8,
    safe_out_p: *mut u8,
    rep: &mut [usize; 4],
) -> (*const u8, *const u8, *const u8, usize, *mut u8, bool) {
    let [mut r0, mut r1, mut r2, mut r3] = *rep;
    let tok_tab = PVLZ_TOK_TAB.as_ptr();
    let off_tab = PVLZ_OFF_TAB.as_ptr();
    unsafe {
        while tok_p < tok_end && bit_pos <= max_bits {
            let tok = *tok_p;
            let td = *tok_tab.add(usize::from(tok));
            if (td as i64) < 0 {
                break;
            }
            let word = read_u64_le_ptr(bits_ptr.add(bit_pos >> 3)) >> (bit_pos & 7);
            let ll_mask = ((td >> 16) & 0xFF) as usize;
            let ml_mask = ((td >> 24) & 0xFF) as usize;
            let ll_nb = ((td >> 32) & 0x0F) as usize;
            let len_nb = ((td >> 36) & 0xFF) as usize;
            let lit_len = ((td & 0xFF) as usize) + ((word as usize) & ll_mask);
            let match_len = (((td >> 8) & 0xFF) as usize) + (((word >> ll_nb) as usize) & ml_mask);

            let rem_lit = (safe_lit_p as usize).saturating_sub(lit_p as usize);
            let rem_out = (safe_out_p as usize).saturating_sub(out_p as usize);
            let Some(seq_out) = lit_len.checked_add(match_len) else {
                break;
            };
            if lit_len > rem_lit || seq_out > rem_out {
                break;
            }
            let next_lit_p = lit_p.add(lit_len);
            let match_out_p = out_p.add(lit_len);
            let next_out_p = match_out_p.add(match_len);

            let lit_rep0 = r0;
            let oc = *of_p;
            let o_entry = *off_tab.add(usize::from(oc));
            let o_base = (o_entry & 0x03FF_FFFF) as usize;
            let o_mask = ((o_entry >> 26) & 0x00FF_FFFF) as usize;
            let o_nb = (o_entry >> 50) as usize;
            // Branchless `bit_pos` update: depends only on `tok` and `oc` so ARM64 OoO can
            // pipeline `bits_ptr` loads multiple sequences ahead!
            bit_pos += len_nb + o_nb;
            let resolved = o_base + (((word >> len_nb) as usize) & o_mask);

            let code = core::hint::select_unpredictable(
                oc < 3,
                usize::from(oc) + usize::from(lit_len == 0),
                4usize,
            );
            let r01 = core::hint::select_unpredictable(code == 0, r0, r1);
            let r23 = core::hint::select_unpredictable(code == 2, r2, r3);
            let r_any = core::hint::select_unpredictable(code < 2, r01, r23);
            let off = core::hint::select_unpredictable(code == 4, resolved, r_any);
            r3 = core::hint::select_unpredictable(code >= 3, r2, r3);
            r2 = core::hint::select_unpredictable(code >= 2, r1, r2);
            r1 = core::hint::select_unpredictable(code >= 1, r0, r1);
            r0 = off;

            if CHECK_OFF {
                let cur_out_pos = match_out_p.offset_from(out_base) as usize;
                if off > cur_out_pos {
                    *rep = [r0, r1, r2, r3];
                    return (lit_p, tok_p, of_p, bit_pos, out_p, false);
                }
            }

            let sp = match_out_p.sub(off);
            prefetch_l1(sp);

            if LITSUB {
                if lit_len > 0 {
                    let lit_out_pos = out_p.offset_from(out_base) as usize;
                    copy_litsub_fast(out_base, lit_out_pos, lit_p, lit_len, lit_rep0);
                }
            } else {
                copy16_neon(out_p, lit_p);
                if lit_len > 16 {
                    wildcopy_step32_cold(out_p.add(16), lit_p.add(16), lit_len - 16);
                }
            }
            lit_p = next_lit_p;

            if off >= 32 {
                copy32_neon(match_out_p, sp);
                if match_len > 32 {
                    wildcopy_step32_cold(match_out_p.add(32), sp.add(32), match_len - 32);
                }
            } else if off >= 16 {
                copy16_neon(match_out_p, sp);
                if match_len > 16 {
                    wildcopy_step16(match_out_p.add(16), sp.add(16), match_len - 16);
                }
            } else if off >= match_len {
                copy16_neon(match_out_p, sp);
            } else {
                copy_pak_overlap_cold(match_out_p, off, match_len);
            }
            out_p = next_out_p;
            tok_p = tok_p.add(1);
            of_p = of_p.add(1);
        }
    }
    *rep = [r0, r1, r2, r3];
    (lit_p, tok_p, of_p, bit_pos, out_p, true)
}

#[expect(clippy::too_many_arguments)]
pub(crate) fn exec_pvlz_v7_block(
    full_lits_padded: &[u8],
    lit_total: usize,
    toks: &[u8],
    of_codes: &[u8],
    bwire_from_rb: &[u8],
    rb_len: usize,
    extra_len: &[u8],
    litsub_mode: bool,
    rep: &mut [usize; 4],
    out: &mut [u8],
    out_start: usize,
    block_raw_len: usize,
) -> Result<usize> {
    if litsub_mode {
        exec_pvlz_v7_block_inner::<true>(
            full_lits_padded,
            lit_total,
            toks,
            of_codes,
            bwire_from_rb,
            rb_len,
            extra_len,
            rep,
            out,
            out_start,
            block_raw_len,
        )
    } else {
        exec_pvlz_v7_block_inner::<false>(
            full_lits_padded,
            lit_total,
            toks,
            of_codes,
            bwire_from_rb,
            rb_len,
            extra_len,
            rep,
            out,
            out_start,
            block_raw_len,
        )
    }
}

#[inline(always)]
#[expect(clippy::too_many_arguments)]
fn exec_pvlz_v7_block_inner<const LITSUB: bool>(
    full_lits_padded: &[u8],
    lit_total: usize,
    toks: &[u8],
    of_codes: &[u8],
    bwire_from_rb: &[u8],
    rb_len: usize,
    extra_len: &[u8],
    rep: &mut [usize; 4],
    out: &mut [u8],
    out_start: usize,
    block_raw_len: usize,
) -> Result<usize> {
    let sc = toks.len();
    lz_ensure_eq!(of_codes.len(), sc, "PVLZ of_codes length mismatch");
    let out_block_end = out_start + block_raw_len;
    let max_bits = rb_len * 8;

    let mut lit_rel = 0usize;
    let mut out_pos = out_start;
    let mut bit_pos = 0usize;
    let mut el_pos = 0usize;
    let mut i = 0usize;

    let max_oc = max_u8_slice(of_codes);
    lz_ensure!(max_oc <= PVLZ_MAX_OF_CODE, "Invalid PVLZ offset code");
    let max_off_entry = PVLZ_OFF_TAB[usize::from(max_oc)];
    let max_possible_off =
        ((max_off_entry & 0x03FF_FFFF) as usize) + (((max_off_entry >> 26) & 0x00FF_FFFF) as usize);
    let max_rep = rep[0].max(rep[1]).max(rep[2]).max(rep[3]);
    let need_off_check = max_possible_off.max(max_rep) > out_start;

    let safe_out_end = out_block_end.min(out.len().saturating_sub(64));
    let safe_lit_end = lit_total.min(full_lits_padded.len().saturating_sub(48));

    let tok_ptr = toks.as_ptr();
    let of_ptr = of_codes.as_ptr();
    let lit_base_ptr = full_lits_padded.as_ptr();
    let bits_ptr = bwire_from_rb.as_ptr();

    while i < sc && lit_rel <= safe_lit_end && out_pos <= safe_out_end && bit_pos <= max_bits {
        if out_pos > out_start {
            // Re-derive `out_base_ptr` after any scalar `&mut [u8]` helper calls to preserve
            // Stacked Borrows provenance.
            let out_base_ptr = out.as_mut_ptr();
            let (new_lit_p, new_tok_p, _new_of_p, new_bp, new_out_p, ok) = unsafe {
                if need_off_check {
                    exec_pvlz_v7_fast::<LITSUB, true>(
                        lit_base_ptr.add(lit_rel),
                        lit_base_ptr.add(safe_lit_end),
                        tok_ptr.add(i),
                        tok_ptr.add(sc),
                        of_ptr.add(i),
                        bits_ptr,
                        bit_pos,
                        max_bits,
                        out_base_ptr,
                        out_base_ptr.add(out_pos),
                        out_base_ptr.add(safe_out_end),
                        rep,
                    )
                } else {
                    exec_pvlz_v7_fast::<LITSUB, false>(
                        lit_base_ptr.add(lit_rel),
                        lit_base_ptr.add(safe_lit_end),
                        tok_ptr.add(i),
                        tok_ptr.add(sc),
                        of_ptr.add(i),
                        bits_ptr,
                        bit_pos,
                        max_bits,
                        out_base_ptr,
                        out_base_ptr.add(out_pos),
                        out_base_ptr.add(safe_out_end),
                        rep,
                    )
                }
            };
            lz_ensure!(ok, "Invalid PVLZ fast LZ sequence");
            lit_rel = unsafe { new_lit_p.offset_from(lit_base_ptr) as usize };
            i = unsafe { new_tok_p.offset_from(tok_ptr) as usize };
            bit_pos = new_bp;
            out_pos = unsafe { new_out_p.offset_from(out_base_ptr) as usize };

            if i == sc || bit_pos > max_bits {
                break;
            }
            let tok = toks[i];
            if (PVLZ_TOK_TAB[usize::from(tok)] as i64) >= 0 {
                break;
            }
        }

        // Handle sequence 0 (`out_pos == out_start`) or 1 rare `code == 15` (`>= 262`) overflow
        // sequence, then enter/re-enter `exec_pvlz_v7_fast`!
        let tok = toks[i];
        let oc = of_codes[i];
        let word = unsafe { read_u64_le_ptr(bits_ptr.add(bit_pos >> 3)) >> (bit_pos & 7) };
        let lit_rep0 = rep[0];

        let (lit_len, ll_nb) = decode_code4_slow(tok >> 4, word, 0, extra_len, &mut el_pos)?;
        let (ml_m4, ml_nb) = decode_code4_slow(tok & 0x0F, word, ll_nb, extra_len, &mut el_pos)?;
        let match_len = PVLZ_MIN_MATCH
            .checked_add(ml_m4)
            .ok_or_else(|| lz_err!("PVLZ match_len overflow"))?;

        let off = if oc < 3 {
            let r_idx = usize::from(oc) + usize::from(lit_len == 0 && out_pos > out_start);
            promote_rep4(rep, r_idx)
        } else {
            lz_ensure!(oc <= PVLZ_MAX_OF_CODE, "Invalid PVLZ offset code");
            let (resolved, nb) = decode_pvlz_off(oc, word, ll_nb + ml_nb);
            bit_pos += nb;
            rep[3] = rep[2];
            rep[2] = rep[1];
            rep[1] = rep[0];
            rep[0] = resolved;
            resolved
        };
        bit_pos += ll_nb + ml_nb;
        i += 1;

        if lit_len > 0 {
            lz_ensure!(
                lit_rel.checked_add(lit_len).is_some_and(|e| e <= lit_total)
                    && out_pos
                        .checked_add(lit_len)
                        .is_some_and(|e| e <= out_block_end),
                "PVLZ literal bounds exceeded"
            );
            if LITSUB {
                copy_litsub_checked(out, out_pos, full_lits_padded, lit_rel, lit_len, lit_rep0);
            } else {
                copy_padded_to_out(out, out_pos, full_lits_padded, lit_rel, lit_len);
            }
            lit_rel += lit_len;
            out_pos += lit_len;
        }
        lz_ensure!(
            off >= 1
                && off <= out_pos
                && out_pos
                    .checked_add(match_len)
                    .is_some_and(|e| e <= out_block_end),
            "PVLZ match bounds exceeded"
        );
        copy_window_match(out, out_pos, off, match_len);
        out_pos += match_len;
    }

    // Safe tail loop for the final `<= 64` bytes of `out` or `<= 24` bytes of `literals`
    while i < sc {
        let tok = toks[i];
        let oc = of_codes[i];
        i += 1;
        lz_ensure!(bit_pos <= max_bits, "PVLZ raw_bits overrun");
        let word = unsafe { read_u64_le_ptr(bits_ptr.add(bit_pos >> 3)) >> (bit_pos & 7) };
        let lit_rep0 = rep[0];

        let (lit_len, ll_nb) = decode_code4_slow(tok >> 4, word, 0, extra_len, &mut el_pos)?;
        let (ml_m4, ml_nb) = decode_code4_slow(tok & 0x0F, word, ll_nb, extra_len, &mut el_pos)?;
        let match_len = PVLZ_MIN_MATCH
            .checked_add(ml_m4)
            .ok_or_else(|| lz_err!("PVLZ match_len overflow"))?;

        let off = if oc < 3 {
            let r_idx = usize::from(oc) + usize::from(lit_len == 0 && out_pos > out_start);
            promote_rep4(rep, r_idx)
        } else {
            lz_ensure!(oc <= PVLZ_MAX_OF_CODE, "Invalid PVLZ offset code");
            let (resolved, nb) = decode_pvlz_off(oc, word, ll_nb + ml_nb);
            bit_pos += nb;
            rep[3] = rep[2];
            rep[2] = rep[1];
            rep[1] = rep[0];
            rep[0] = resolved;
            resolved
        };
        bit_pos += ll_nb + ml_nb;

        if lit_len > 0 {
            lz_ensure!(
                lit_rel.checked_add(lit_len).is_some_and(|e| e <= lit_total)
                    && out_pos
                        .checked_add(lit_len)
                        .is_some_and(|e| e <= out_block_end),
                "PVLZ tail literal bounds exceeded"
            );
            if LITSUB {
                copy_litsub_checked(out, out_pos, full_lits_padded, lit_rel, lit_len, lit_rep0);
            } else {
                copy_padded_to_out(out, out_pos, full_lits_padded, lit_rel, lit_len);
            }
            lit_rel += lit_len;
            out_pos += lit_len;
        }

        lz_ensure!(
            off >= 1
                && off <= out_pos
                && out_pos
                    .checked_add(match_len)
                    .is_some_and(|e| e <= out_block_end),
            "PVLZ tail match bounds exceeded"
        );
        copy_window_match(out, out_pos, off, match_len);
        out_pos += match_len;
    }

    lz_ensure!(
        bit_pos <= max_bits && el_pos == extra_len.len(),
        "PVLZ bitstream / extra_len framing mismatch"
    );

    let rem_lits = lit_total - lit_rel;
    if rem_lits > 0 {
        lz_ensure!(
            out_pos + rem_lits <= out_block_end,
            "PVLZ trailing literal bounds exceeded"
        );
        if LITSUB {
            copy_litsub_checked(out, out_pos, full_lits_padded, lit_rel, rem_lits, rep[0]);
        } else {
            copy_padded_to_out(out, out_pos, full_lits_padded, lit_rel, rem_lits);
        }
        out_pos += rem_lits;
    }
    lz_ensure_eq!(out_pos, out_block_end, "PVLZ block decoded length mismatch");
    Ok(out_pos - out_start)
}
