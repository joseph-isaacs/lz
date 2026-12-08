// SPDX-License-Identifier: Apache-2.0

//! Raw PAK-LZ77 modes (`Warp`, `Hyper`, `Turbo` — `mode = 8 / 13`, zero PIVCO entropy).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::inline_always,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use crate::WILDCOPY_SLACK;
use crate::error::Result;
use crate::error::lz_ensure;
use crate::error::lz_ensure_eq;
use crate::error::lz_err;
use crate::prefilter::estimate_lit_quarter_bits;
use crate::simd::common_prefix_len_fast;
use crate::simd::copy_padded_to_out;
use crate::simd::copy_pak_overlap_cold;
use crate::simd::copy16_neon;
use crate::simd::copy32_neon;
use crate::simd::read_u32_le_ptr;
use crate::simd::read_u64_le_ptr;
use crate::simd::wildcopy_step32;
use crate::simd::wildcopy_step32_cold;
use crate::stage_prof::sp_add;
use crate::stage_prof::sp_now;
use crate::workspace::Decoder;
use crate::workspace::Encoder;

#[inline(always)]
pub(crate) const fn cwire_b(b: &[u8], i: usize) -> u8 {
    b[i]
}

// ============================================================================
// PVLZ-Turbo (`mode = 8`): Zero-Copy Branchless `32B` (`64 KiB`, `off >= 32`)
// ============================================================================

pub(crate) const MIN_MATCH_TURBO: usize = 5;
pub(crate) const MIN_OFF_TURBO: usize = 32;
pub(crate) const MAX_OFF_TURBO: usize = MIN_OFF_TURBO + u16::MAX as usize;

#[inline(always)]
pub(crate) fn read_turbo_len_u32(extra_len: &[u8], el_pos: &mut usize) -> Result<usize> {
    let p = *el_pos;
    lz_ensure!(
        extra_len.len().saturating_sub(p) >= 4,
        "Truncated u32 PVLZ Turbo extra_len"
    );
    *el_pos = p + 4;
    let raw = u32::from_le_bytes([
        extra_len[p],
        extra_len[p + 1],
        extra_len[p + 2],
        extra_len[p + 3],
    ]);
    usize::try_from(raw)
        .ok()
        .and_then(|v| v.checked_add(255))
        .ok_or_else(|| lz_err!("PVLZ Turbo extra_len overflow"))
}

pub(crate) fn encode_pvlz_hyper_block<const WARP: bool>(
    slice: &[u8],
    b_start: usize,
    b_end: usize,
    ht_base: u32,
    enc: &mut Encoder,
    out: &mut Vec<u8>,
) {
    #[inline(always)]
    fn hash_hyper<const WARP: bool>(cur8: u64) -> usize {
        if WARP {
            // `16K x u32` (`64 KiB` L1D-resident) `6B` hash for high ratio + zero L2 stalls!
            (((cur8 << 16).wrapping_mul(0xCF1B_BCDC_BFA5_635D)) >> 50) as usize
        } else {
            (((cur8 << 24).wrapping_mul(0xCF1B_BCDC_BFA5_635D)) >> 50) as usize
        }
    }

    let block = &slice[b_start..b_end];
    let block_len = block.len();
    if block_len < 64 {
        out.push(0);
        out.extend_from_slice(&(block_len as u32).to_le_bytes());
        out.extend_from_slice(block);
        return;
    }

    let max_seqs = block_len / MIN_MATCH_TURBO + 8;
    enc.raw_bits_buf.clear();
    enc.raw_bits_buf.reserve(max_seqs * 4);
    enc.extra_len_buf.clear();

    // Reserve header + direct-to-output literal buffer (zero double copy!).
    let block_hdr_pos = out.len();
    out.reserve(17 + block_len + WILDCOPY_SLACK + 32);
    let lit_base = unsafe { out.as_mut_ptr().add(block_hdr_pos + 17) };
    let seq_base = enc.raw_bits_buf.as_mut_ptr().cast::<[u8; 4]>();
    let mut lit_p = lit_base;
    let mut seq_p = seq_base;

    let mut ht_vec = core::mem::take(&mut enc.pvlz_l1_ht);
    let ht_ptr = ht_vec.as_mut_ptr();

    let base_ptr = slice.as_ptr();
    let fast_limit = b_end - 32;
    let mut anchor = b_start;
    let mut pos = b_start;
    let mut misses = 0usize;
    let mut bail_pos = b_start + if WARP { 8_192 } else { 16_384 };

    let tlz = sp_now!();
    while pos < fast_limit {
        let cur8 = unsafe { read_u64_le_ptr(base_ptr.add(pos)) };
        let h = hash_hyper::<WARP>(cur8);
        let raw_entry = unsafe { *ht_ptr.add(h) };
        let cand = raw_entry.wrapping_sub(ht_base) as usize;
        let off = pos.wrapping_sub(cand);
        if raw_entry < ht_base || off >= MIN_OFF_TURBO {
            unsafe {
                *ht_ptr.add(h) = ht_base + (pos as u32);
            }
        }

        if raw_entry >= ht_base && off.wrapping_sub(MIN_OFF_TURBO) <= 65_535 {
            let diff = unsafe { cur8 ^ read_u64_le_ptr(base_ptr.add(cand)) };
            let tz = diff.trailing_zeros();
            let hit = if WARP {
                tz >= 48
            } else {
                tz >= 48 || (tz >= 40 && off <= 4096)
            };
            if hit {
                let mut mlen = if diff != 0 {
                    (tz >> 3) as usize
                } else {
                    8 + common_prefix_len_fast(&slice[cand + 8..], &slice[pos + 8..b_end])
                };
                // Recover preceding matching bytes after stride-2+ skips.
                let mut cand = cand;
                while pos > anchor
                    && cand > 0
                    && unsafe { *base_ptr.add(pos - 1) == *base_ptr.add(cand - 1) }
                {
                    pos -= 1;
                    cand -= 1;
                    mlen += 1;
                }
                let ll = pos - anchor;
                unsafe {
                    if ll <= 16 {
                        copy16_neon(lit_p, base_ptr.add(anchor));
                    } else if ll <= 32 {
                        copy32_neon(lit_p, base_ptr.add(anchor));
                    } else {
                        core::ptr::copy_nonoverlapping(base_ptr.add(anchor), lit_p, ll);
                    }
                    lit_p = lit_p.add(ll);
                    let ll8 = if ll < 255 {
                        ll as u32
                    } else {
                        enc.extra_len_buf
                            .extend_from_slice(&((ll - 255) as u32).to_le_bytes());
                        255
                    };
                    let ml_m5 = mlen - MIN_MATCH_TURBO;
                    let ml8 = if ml_m5 < 255 {
                        ml_m5 as u32
                    } else {
                        enc.extra_len_buf
                            .extend_from_slice(&((ml_m5 - 255) as u32).to_le_bytes());
                        255
                    };
                    let enc_off = (off - MIN_OFF_TURBO) as u32;
                    seq_p.write((ll8 | (ml8 << 8) | (enc_off << 16)).to_le_bytes());
                    seq_p = seq_p.add(1);
                }
                pos += mlen;
                anchor = pos;
                misses = 0;
                continue;
            }
        }

        pos += if WARP {
            4 + (misses >> 2)
        } else if misses == 0 {
            1
        } else {
            2 + (misses >> 2)
        };
        misses += 1;

        // Deterministic incompressible bailout (fires at most once per block).
        // Verify midpoint entropy on large blocks so a random header before compressible prose
        // doesn't force the entire block to store raw.
        if pos >= bail_pos {
            bail_pos = usize::MAX;
            let lit_so_far = unsafe { lit_p.offset_from(lit_base) as usize } + (pos - anchor);
            let seq_so_far = unsafe { seq_p.offset_from(seq_base) as usize };
            let bail_margin = if WARP { 512 } else { 256 };
            if lit_so_far + seq_so_far * 4 + bail_margin >= pos - b_start {
                let mid_incomp = if block_len >= 65_536 {
                    let mid = block_len >> 1;
                    estimate_lit_quarter_bits(&block[mid..(mid + 4096).min(block_len)]) >= 29
                } else {
                    true
                };
                if mid_incomp {
                    enc.pvlz_l1_ht = ht_vec;
                    out.push(0);
                    out.extend_from_slice(&(block_len as u32).to_le_bytes());
                    out.extend_from_slice(block);
                    return;
                }
            }
        }
    }

    let num_seqs = unsafe { seq_p.offset_from(seq_base) as usize };
    let mut lit_len = unsafe { lit_p.offset_from(lit_base) as usize };
    if anchor < b_end {
        let rem = b_end - anchor;
        unsafe {
            core::ptr::copy_nonoverlapping(base_ptr.add(anchor), lit_p, rem);
        }
        lit_len += rem;
    }
    unsafe {
        enc.raw_bits_buf.set_len(num_seqs * 4);
    }
    enc.pvlz_l1_ht = ht_vec;
    sp_add!(ENC_LZ, tlz);

    let tp = sp_now!();
    let min_block_save = if WARP {
        (block_len >> 4) + 64
    } else {
        (block_len >> 6) + 64
    };
    let total_turbo_wire = 17 + enc.extra_len_buf.len() + lit_len + num_seqs * 4;
    if num_seqs == 0 || total_turbo_wire + min_block_save >= block_len {
        out.push(0);
        out.extend_from_slice(&(block_len as u32).to_le_bytes());
        out.extend_from_slice(block);
        sp_add!(ENC_PACK, tp);
        return;
    }

    // Patch 17B header in-place and commit the already-written literals (zero literal copy!).
    unsafe {
        let hdr = out.as_mut_ptr().add(block_hdr_pos);
        *hdr = 8;
        hdr.add(1)
            .cast::<[u8; 4]>()
            .write_unaligned((block_len as u32).to_le_bytes());
        hdr.add(5)
            .cast::<[u8; 4]>()
            .write_unaligned((num_seqs as u32).to_le_bytes());
        hdr.add(9)
            .cast::<[u8; 4]>()
            .write_unaligned((lit_len as u32).to_le_bytes());
        hdr.add(13)
            .cast::<[u8; 4]>()
            .write_unaligned((enc.extra_len_buf.len() as u32).to_le_bytes());
        out.set_len(block_hdr_pos + 17 + lit_len);
    }
    out.extend_from_slice(&enc.extra_len_buf);
    out.extend_from_slice(&enc.raw_bits_buf);
    sp_add!(ENC_PACK, tp);
}

pub(crate) fn decode_pvlz_turbo_pivco_block(
    bwire: &[u8],
    block_raw_len: usize,
    dec: &mut Decoder,
    out: &mut [u8],
    out_start: usize,
) -> Result<usize> {
    lz_ensure!(bwire.len() >= 21, "Truncated PVLZ Turbo-PIVCO header");
    let num_seqs = u32::from_le_bytes([bwire[5], bwire[6], bwire[7], bwire[8]]) as usize;
    let lit_total = u32::from_le_bytes([bwire[9], bwire[10], bwire[11], bwire[12]]) as usize;
    let lit_wire_len = u32::from_le_bytes([bwire[13], bwire[14], bwire[15], bwire[16]]) as usize;
    let el_len = u32::from_le_bytes([bwire[17], bwire[18], bwire[19], bwire[20]]) as usize;

    let lit_start = 21usize;
    let el_start = lit_start
        .checked_add(lit_wire_len)
        .ok_or_else(|| lz_err!("PVLZ Turbo-PIVCO lit_wire overflow"))?;
    let seq_start = el_start
        .checked_add(el_len)
        .ok_or_else(|| lz_err!("PVLZ Turbo-PIVCO el_len overflow"))?;
    let end_wire = num_seqs
        .checked_mul(4)
        .and_then(|o| seq_start.checked_add(o))
        .ok_or_else(|| lz_err!("PVLZ Turbo-PIVCO seqs overflow"))?;
    lz_ensure!(
        num_seqs >= 1 && end_wire == bwire.len(),
        "Invalid PVLZ Turbo-PIVCO payload length"
    );
    lz_ensure!(
        lit_total <= block_raw_len && num_seqs <= block_raw_len,
        "PVLZ Turbo-PIVCO literal/sequence count exceeds block size"
    );

    let needed = lit_total + WILDCOPY_SLACK;
    if dec.lit_buf.len() < needed {
        dec.lit_buf.resize(needed, 0);
    }
    let decoded_lits = dec
        .byte_dec
        .decompress_into(&bwire[lit_start..el_start], &mut dec.lit_buf[..lit_total])?;
    lz_ensure_eq!(
        decoded_lits,
        lit_total,
        "PVLZ Turbo-PIVCO literal length mismatch"
    );

    exec_pvlz_turbo_block(
        &dec.lit_buf[..needed],
        lit_total,
        &bwire[seq_start..end_wire],
        num_seqs,
        &bwire[el_start..seq_start],
        out,
        out_start,
        block_raw_len,
    )
}

pub(crate) fn decode_pvlz_turbo_block(
    bwire: &[u8],
    block_raw_len: usize,
    _dec: &mut Decoder,
    out: &mut [u8],
    out_start: usize,
) -> Result<usize> {
    decode_pvlz_pak_block::<MIN_MATCH_TURBO, MIN_OFF_TURBO>(bwire, block_raw_len, out, out_start)
}

pub(crate) fn decode_pvlz_pak_block<const MIN_M: usize, const MIN_O: usize>(
    bwire: &[u8],
    block_raw_len: usize,
    out: &mut [u8],
    out_start: usize,
) -> Result<usize> {
    lz_ensure!(bwire.len() >= 17, "Truncated PVLZ Turbo block header");
    let num_seqs = u32::from_le_bytes([bwire[5], bwire[6], bwire[7], bwire[8]]) as usize;
    let lit_total = u32::from_le_bytes([bwire[9], bwire[10], bwire[11], bwire[12]]) as usize;
    let el_len = u32::from_le_bytes([bwire[13], bwire[14], bwire[15], bwire[16]]) as usize;

    let lit_start = 17usize;
    let el_start = lit_start
        .checked_add(lit_total)
        .ok_or_else(|| lz_err!("PVLZ Turbo lit_total overflow"))?;
    let seq_start = el_start
        .checked_add(el_len)
        .ok_or_else(|| lz_err!("PVLZ Turbo el_len overflow"))?;
    let end_wire = num_seqs
        .checked_mul(4)
        .and_then(|o| seq_start.checked_add(o))
        .ok_or_else(|| lz_err!("PVLZ Turbo seqs overflow"))?;
    lz_ensure!(
        num_seqs >= 1 && end_wire == bwire.len(),
        "Invalid PVLZ Turbo payload length"
    );

    exec_pvlz_pak_block::<MIN_M, MIN_O>(
        &bwire[lit_start..end_wire],
        lit_total,
        &bwire[seq_start..end_wire],
        num_seqs,
        &bwire[el_start..seq_start],
        out,
        out_start,
        block_raw_len,
    )
}

#[inline(never)]
#[expect(clippy::too_many_arguments)]
unsafe fn exec_pvlz_pak_fast<const CHECK_OFF: bool, const MIN_M: usize, const MIN_O: usize>(
    out_base: *mut u8,
    mut out_p: *mut u8,
    out_end_pad: *mut u8,
    mut lit_p: *const u8,
    lit_end_pad: *const u8,
    mut seq_p: *const u8,
    seq_end: *const u8,
    mut el_p: *const u8,
    el_end: *const u8,
) -> (*mut u8, *const u8, *const u8, *const u8, bool) {
    macro_rules! pak_inline_step {
        ($s:expr, $idx:expr) => {{
            let seq = $s;
            let ll = (seq & 0xFF) as usize;
            let ml = MIN_M + (((seq >> 8) & 0xFF) as usize);
            let off = ((seq >> 16) as usize) + MIN_O;
            copy32_neon(out_p, lit_p);
            if ll > 32 {
                let mut k = 32usize;
                while k < ll {
                    copy32_neon(out_p.add(k), lit_p.add(k));
                    k += 32;
                }
            }
            let mp = out_p.add(ll);
            if CHECK_OFF && off > mp.offset_from(out_base) as usize {
                return (out_p, lit_p, seq_p.add($idx * 4), el_p, false);
            }
            let sp = mp.sub(off);
            if MIN_O >= 32 || off >= 32 {
                copy32_neon(mp, sp);
                if ml > 32 {
                    let mut k = 32usize;
                    while k < ml {
                        copy32_neon(mp.add(k), sp.add(k));
                        k += 32;
                    }
                }
            } else {
                copy_pak_overlap_cold(mp, off, ml);
            }
            lit_p = lit_p.add(ll);
            out_p = mp.add(ml);
        }};
    }

    unsafe {
        while seq_p < seq_end
            && out_end_pad.offset_from(out_p) >= 515
            && lit_end_pad.offset_from(lit_p) >= 255
        {
            // Pure 4x unrolled NEON `ldp/stp q0,q1` loop: single SWAR `0xFF` test per 4 seqs,
            // zero overflow branches and zero `el_p` pressure inside the 4x body!
            while seq_end.offset_from(seq_p) >= 16
                && out_end_pad.offset_from(out_p) >= 2060
                && lit_end_pad.offset_from(lit_p) >= 1024
            {
                let s01 = read_u64_le_ptr(seq_p);
                let s23 = read_u64_le_ptr(seq_p.add(8));
                let x01 = (!s01) & 0x0000_FFFF_0000_FFFFu64;
                let x23 = (!s23) & 0x0000_FFFF_0000_FFFFu64;
                let has_ff =
                    ((x01.wrapping_sub(0x0000_0101_0000_0101) & !x01 & 0x0000_8080_0000_8080)
                        | (x23.wrapping_sub(0x0000_0101_0000_0101) & !x23 & 0x0000_8080_0000_8080))
                        != 0;
                if has_ff {
                    break;
                }
                pak_inline_step!(s01 as u32, 0);
                pak_inline_step!((s01 >> 32) as u32, 1);
                pak_inline_step!(s23 as u32, 2);
                pak_inline_step!((s23 >> 32) as u32, 3);
                seq_p = seq_p.add(16);
            }

            if seq_p >= seq_end
                || out_end_pad.offset_from(out_p) < 515
                || lit_end_pad.offset_from(lit_p) < 255
            {
                break;
            }

            // Handle 1 sequence (including `ll == 255` / `ml8 == 255` overflow) without exiting!
            let seq = read_u32_le_ptr(seq_p);
            let mut ll = (seq & 0xFF) as usize;
            let ml8 = ((seq >> 8) & 0xFF) as usize;
            let mut ml = MIN_M + ml8;
            let off = ((seq >> 16) as usize) + MIN_O;
            if (ll == 255) || (ml8 == 255) {
                let saved_el = el_p;
                if ll == 255 {
                    if el_end.offset_from(el_p) < 4 {
                        return (out_p, lit_p, seq_p, saved_el, true);
                    }
                    let extra = read_u32_le_ptr(el_p);
                    let Some(new_ll) = usize::try_from(extra).ok().and_then(|x| x.checked_add(255))
                    else {
                        return (out_p, lit_p, seq_p, saved_el, true);
                    };
                    ll = new_ll;
                    el_p = el_p.add(4);
                }
                if ml8 == 255 {
                    if el_end.offset_from(el_p) < 4 {
                        return (out_p, lit_p, seq_p, saved_el, true);
                    }
                    let extra = read_u32_le_ptr(el_p);
                    let Some(new_ml) = usize::try_from(extra)
                        .ok()
                        .and_then(|x| x.checked_add(MIN_M + 255))
                    else {
                        return (out_p, lit_p, seq_p, saved_el, true);
                    };
                    ml = new_ml;
                    el_p = el_p.add(4);
                }
                let rem_lit = lit_end_pad.offset_from(lit_p) as usize;
                let rem_out = out_end_pad.offset_from(out_p) as usize;
                let Some(seq_out) = ll.checked_add(ml) else {
                    return (out_p, lit_p, seq_p, saved_el, true);
                };
                if ll > rem_lit || seq_out > rem_out {
                    return (out_p, lit_p, seq_p, saved_el, true);
                }
            }
            copy32_neon(out_p, lit_p);
            if ll > 32 {
                wildcopy_step32_cold(out_p.add(32), lit_p.add(32), ll - 32);
            }
            let mp = out_p.add(ll);
            if CHECK_OFF && off > mp.offset_from(out_base) as usize {
                return (out_p, lit_p, seq_p, el_p, false);
            }
            let sp = mp.sub(off);
            if MIN_O >= 32 || off >= 32 {
                copy32_neon(mp, sp);
                if ml > 32 {
                    wildcopy_step32_cold(mp.add(32), sp.add(32), ml - 32);
                }
            } else {
                copy_pak_overlap_cold(mp, off, ml);
            }
            lit_p = lit_p.add(ll);
            out_p = mp.add(ml);
            seq_p = seq_p.add(4);
        }
        (out_p, lit_p, seq_p, el_p, true)
    }
}

#[expect(clippy::too_many_arguments)]
pub(crate) fn exec_pvlz_turbo_block(
    lits_padded: &[u8],
    lit_total: usize,
    seqs_bytes: &[u8],
    sc: usize,
    extra_len: &[u8],
    out: &mut [u8],
    out_start: usize,
    block_raw_len: usize,
) -> Result<usize> {
    exec_pvlz_pak_block::<MIN_MATCH_TURBO, MIN_OFF_TURBO>(
        lits_padded,
        lit_total,
        seqs_bytes,
        sc,
        extra_len,
        out,
        out_start,
        block_raw_len,
    )
}

#[expect(clippy::too_many_arguments)]
pub(crate) fn exec_pvlz_pak_block<const MIN_M: usize, const MIN_O: usize>(
    lits_padded: &[u8],
    lit_total: usize,
    seqs_bytes: &[u8],
    sc: usize,
    extra_len: &[u8],
    out: &mut [u8],
    out_start: usize,
    block_raw_len: usize,
) -> Result<usize> {
    let max_off = 65_535 + MIN_O;
    let out_block_end = out_start + block_raw_len;
    let seq_base = seqs_bytes.as_ptr();
    let lit_base = lits_padded.as_ptr();
    let el_base = extra_len.as_ptr();
    let el_end = unsafe { el_base.add(extra_len.len()) };

    let mut lit_rel = 0usize;
    let mut out_pos = out_start;
    let mut el_pos = 0usize;
    let mut i = 0usize;

    let out_end_pad = out_block_end.saturating_sub(64);
    let lit_end_pad = lit_total
        .saturating_sub(64)
        .min(lits_padded.len().saturating_sub(64));

    while i < sc {
        if out_pos + 515 <= out_end_pad && lit_rel + 255 <= lit_end_pad {
            // Re-derive `out_base` after any scalar `&mut [u8]` slice ops to preserve
            // Stacked Borrows provenance.
            let out_base = out.as_mut_ptr();
            let (new_out_p, new_lit_p, new_seq_p, new_el_p, ok) = if out_pos >= max_off {
                unsafe {
                    exec_pvlz_pak_fast::<false, MIN_M, MIN_O>(
                        out_base,
                        out_base.add(out_pos),
                        out_base.add(out_end_pad),
                        lit_base.add(lit_rel),
                        lit_base.add(lit_end_pad),
                        seq_base.add(i * 4),
                        seq_base.add(sc * 4),
                        el_base.add(el_pos),
                        el_end,
                    )
                }
            } else {
                let checked_end_pad = out_end_pad.min(max_off + 2060);
                unsafe {
                    exec_pvlz_pak_fast::<true, MIN_M, MIN_O>(
                        out_base,
                        out_base.add(out_pos),
                        out_base.add(checked_end_pad),
                        lit_base.add(lit_rel),
                        lit_base.add(lit_end_pad),
                        seq_base.add(i * 4),
                        seq_base.add(sc * 4),
                        el_base.add(el_pos),
                        el_end,
                    )
                }
            };
            lz_ensure!(ok, "Invalid PVLZ Turbo offset");
            out_pos = unsafe { new_out_p.offset_from(out_base) as usize };
            lit_rel = unsafe { new_lit_p.offset_from(lit_base) as usize };
            el_pos = unsafe { new_el_p.offset_from(el_base) as usize };
            let next_i = unsafe { (new_seq_p.offset_from(seq_base) as usize) >> 2 };
            let advanced = next_i > i;
            i = next_i;
            if i == sc {
                break;
            }
            if advanced
                && out_pos >= max_off
                && out_pos + 515 <= out_end_pad
                && lit_rel + 255 <= lit_end_pad
            {
                continue;
            }
        }

        // Single safe/overflow/tail sequence.
        let seq = u32::from_le_bytes([
            seqs_bytes[i * 4],
            seqs_bytes[i * 4 + 1],
            seqs_bytes[i * 4 + 2],
            seqs_bytes[i * 4 + 3],
        ]);
        let ll8 = (seq & 0xFF) as usize;
        let ml8 = ((seq >> 8) & 0xFF) as usize;
        let off = ((seq >> 16) as usize) + MIN_O;
        let ll = if ll8 < 255 {
            ll8
        } else {
            read_turbo_len_u32(extra_len, &mut el_pos)?
        };
        let ml_extra = if ml8 < 255 {
            ml8
        } else {
            read_turbo_len_u32(extra_len, &mut el_pos)?
        };
        let ml = MIN_M
            .checked_add(ml_extra)
            .ok_or_else(|| lz_err!("PVLZ Turbo ml overflow"))?;
        let m_pos = out_pos
            .checked_add(ll)
            .ok_or_else(|| lz_err!("PVLZ Turbo ll overflow"))?;
        let next_out = m_pos
            .checked_add(ml)
            .ok_or_else(|| lz_err!("PVLZ Turbo ml overflow"))?;
        lz_ensure!(
            off <= m_pos
                && next_out <= out_block_end
                && lit_rel.checked_add(ll).is_some_and(|e| e <= lit_total),
            "Invalid PVLZ Turbo sequence"
        );
        if ll > 0 {
            if m_pos + 32 <= out_block_end && lit_rel + ll + 32 <= lits_padded.len() {
                unsafe {
                    wildcopy_step32(out.as_mut_ptr().add(out_pos), lit_base.add(lit_rel), ll);
                }
            } else {
                out[out_pos..m_pos].copy_from_slice(&lits_padded[lit_rel..lit_rel + ll]);
            }
            lit_rel += ll;
        }
        if (MIN_O >= 32 || off >= 32) && next_out + 32 <= out_block_end {
            let out_base = out.as_mut_ptr();
            unsafe {
                wildcopy_step32(out_base.add(m_pos), out_base.add(m_pos - off), ml);
            }
        } else if off >= ml {
            out.copy_within(m_pos - off..m_pos - off + ml, m_pos);
        } else {
            let src_start = m_pos - off;
            for k in 0..ml {
                out[m_pos + k] = out[src_start + k];
            }
        }
        out_pos = next_out;
        i += 1;
    }

    let rem_lit = lit_total
        .checked_sub(lit_rel)
        .ok_or_else(|| lz_err!("PVLZ Turbo literal overrun"))?;
    lz_ensure!(
        el_pos == extra_len.len() && out_pos + rem_lit == out_block_end,
        "PVLZ Turbo trailing literal mismatch"
    );
    copy_padded_to_out(out, out_pos, lits_padded, lit_rel, rem_lit);
    Ok(block_raw_len)
}

/// `PVLZ-Turbo` (`mode = 13`, `PAK-5` with `MIN_OFF = 1`): 2-way `64K × 2` `5B` hash + 1-step lazy
/// (`< 16B`), emitting zero-entropy `u32` PAK sequences (`ll: u8`, `ml_m5: u8`, `off_m1: u16`) so
/// decode runs at full 4x-unrolled NEON `ldp/stp q0,q1` speed with `#[cold]` NEON overlap tiling
/// for `off < 32` — beating `ZXC-3 (Default)` on ratio, encode, AND decode!
pub(crate) fn encode_pvlz_turbo_pak5_block(
    slice: &[u8],
    b_start: usize,
    b_end: usize,
    ht_base: u32,
    enc: &mut Encoder,
    out: &mut Vec<u8>,
) {
    #[inline(always)]
    fn probe_2way_pak5(
        slice: &[u8],
        base_ptr: *const u8,
        pos: usize,
        b_end: usize,
        cur8: u64,
        ht_base: u32,
        sht: &mut [u32],
    ) -> (usize, usize) {
        let h = (((cur8 << 24).wrapping_mul(0xCF1B_BCDC_BFA5_635D)) >> 48) as usize;
        let slot = h << 1;
        let r0 = sht[slot];
        let r1 = sht[slot + 1];
        sht[slot + 1] = r0;
        sht[slot] = ht_base + (pos as u32);
        let mut best_len = 0usize;
        let mut best_off = 0usize;
        for raw in [r0, r1] {
            if raw < ht_base {
                break;
            }
            let cand = (raw - ht_base) as usize;
            if cand >= pos {
                continue;
            }
            let off = pos - cand;
            if off > 65_536 {
                break;
            }
            let diff = unsafe { cur8 ^ read_u64_le_ptr(base_ptr.add(cand)) };
            let tz = diff.trailing_zeros();
            if tz >= 40 {
                let mlen = if diff != 0 {
                    (tz >> 3) as usize
                } else {
                    8 + common_prefix_len_fast(&slice[cand + 8..], &slice[pos + 8..b_end])
                };
                if mlen > best_len {
                    best_len = mlen;
                    best_off = off;
                    if best_len >= 32 {
                        break;
                    }
                }
            }
        }
        (best_len, best_off)
    }

    let block = &slice[b_start..b_end];
    let block_len = block.len();
    if block_len < 64 {
        out.push(0);
        out.extend_from_slice(&(block_len as u32).to_le_bytes());
        out.extend_from_slice(block);
        return;
    }

    let max_seqs = block_len / MIN_MATCH_TURBO + 8;
    enc.raw_bits_buf.clear();
    enc.raw_bits_buf.reserve(max_seqs * 4);
    enc.extra_len_buf.clear();

    let block_hdr_pos = out.len();
    out.reserve(17 + block_len + WILDCOPY_SLACK + 32);
    let lit_base = unsafe { out.as_mut_ptr().add(block_hdr_pos + 17) };
    let seq_base = enc.raw_bits_buf.as_mut_ptr().cast::<[u8; 4]>();
    let mut lit_p = lit_base;
    let mut seq_p = seq_base;

    let mut sht_vec = core::mem::take(&mut enc.pvlz_short_ht);
    let sht = &mut sht_vec[..131_072];

    let base_ptr = slice.as_ptr();
    let fast_limit = b_end - 8;
    let mut anchor = b_start;
    let mut pos = b_start;
    let mut misses = 0usize;
    let mut bail_pos = b_start + 16_384;

    let tlz = sp_now!();
    while pos < fast_limit {
        let cur8 = unsafe { read_u64_le_ptr(base_ptr.add(pos)) };
        let (mut best_len, mut best_off) =
            probe_2way_pak5(slice, base_ptr, pos, b_end, cur8, ht_base, sht);
        if best_len >= MIN_MATCH_TURBO {
            let mut best_pos = pos;
            if best_len < 16 && pos + 1 < fast_limit {
                let p1 = pos + 1;
                let n8 = unsafe { read_u64_le_ptr(base_ptr.add(p1)) };
                let (nlen, noff) = probe_2way_pak5(slice, base_ptr, p1, b_end, n8, ht_base, sht);
                if nlen >= best_len + 2 {
                    best_len = nlen;
                    best_off = noff;
                    best_pos = p1;
                }
            }

            let ll = best_pos - anchor;
            unsafe {
                if ll > 0 {
                    if ll <= 16 && anchor + 16 <= slice.len() {
                        copy16_neon(lit_p, base_ptr.add(anchor));
                    } else if ll <= 32 && anchor + 32 <= slice.len() {
                        copy32_neon(lit_p, base_ptr.add(anchor));
                    } else {
                        core::ptr::copy_nonoverlapping(base_ptr.add(anchor), lit_p, ll);
                    }
                    lit_p = lit_p.add(ll);
                }
                let ll8 = if ll < 255 {
                    ll as u32
                } else {
                    enc.extra_len_buf
                        .extend_from_slice(&((ll - 255) as u32).to_le_bytes());
                    255
                };
                let ml_m5 = best_len - MIN_MATCH_TURBO;
                let ml8 = if ml_m5 < 255 {
                    ml_m5 as u32
                } else {
                    enc.extra_len_buf
                        .extend_from_slice(&((ml_m5 - 255) as u32).to_le_bytes());
                    255
                };
                let enc_off = (best_off - 1) as u32;
                seq_p.write((ll8 | (ml8 << 8) | (enc_off << 16)).to_le_bytes());
                seq_p = seq_p.add(1);
            }

            let end = best_pos + best_len;
            if best_len >= 6 && end <= fast_limit {
                let t_pos = end - 2;
                let t8 = unsafe { read_u64_le_ptr(base_ptr.add(t_pos)) };
                let tslot =
                    ((((t8 << 24).wrapping_mul(0xCF1B_BCDC_BFA5_635D)) >> 48) as usize) << 1;
                sht[tslot + 1] = sht[tslot];
                sht[tslot] = ht_base + (t_pos as u32);
            }
            pos = end;
            anchor = pos;
            misses = 0;
            continue;
        }
        misses += 1;
        pos += 1 + (misses >> 4);

        if pos >= bail_pos {
            bail_pos = usize::MAX;
            let lit_so_far = unsafe { lit_p.offset_from(lit_base) as usize } + (pos - anchor);
            let seq_so_far = unsafe { seq_p.offset_from(seq_base) as usize };
            if lit_so_far + seq_so_far * 4 + 256 >= pos - b_start {
                let mid_incomp = if block_len >= 65_536 {
                    let mid = block_len >> 1;
                    estimate_lit_quarter_bits(&block[mid..(mid + 4096).min(block_len)]) >= 29
                } else {
                    true
                };
                if mid_incomp {
                    enc.pvlz_short_ht = sht_vec;
                    sp_add!(ENC_LZ, tlz);
                    out.push(0);
                    out.extend_from_slice(&(block_len as u32).to_le_bytes());
                    out.extend_from_slice(block);
                    return;
                }
            }
        }
    }

    let num_seqs = unsafe { seq_p.offset_from(seq_base) as usize };
    let mut lit_len = unsafe { lit_p.offset_from(lit_base) as usize };
    if anchor < b_end {
        let rem = b_end - anchor;
        unsafe {
            core::ptr::copy_nonoverlapping(base_ptr.add(anchor), lit_p, rem);
        }
        lit_len += rem;
    }
    unsafe {
        enc.raw_bits_buf.set_len(num_seqs * 4);
    }
    enc.pvlz_short_ht = sht_vec;
    sp_add!(ENC_LZ, tlz);

    let tp = sp_now!();
    let min_block_save = (block_len >> 6) + 64;
    let total_pak_wire = 17 + enc.extra_len_buf.len() + lit_len + num_seqs * 4;
    if num_seqs == 0 || total_pak_wire + min_block_save >= 5 + block_len {
        out.push(0);
        out.extend_from_slice(&(block_len as u32).to_le_bytes());
        out.extend_from_slice(block);
        sp_add!(ENC_PACK, tp);
        return;
    }

    unsafe {
        let hdr = out.as_mut_ptr().add(block_hdr_pos);
        *hdr = 13;
        hdr.add(1)
            .cast::<[u8; 4]>()
            .write((block_len as u32).to_le_bytes());
        hdr.add(5)
            .cast::<[u8; 4]>()
            .write((num_seqs as u32).to_le_bytes());
        hdr.add(9)
            .cast::<[u8; 4]>()
            .write((lit_len as u32).to_le_bytes());
        hdr.add(13)
            .cast::<[u8; 4]>()
            .write((enc.extra_len_buf.len() as u32).to_le_bytes());
        out.set_len(block_hdr_pos + 17 + lit_len);
    }
    out.extend_from_slice(&enc.extra_len_buf);
    out.extend_from_slice(&enc.raw_bits_buf);
    sp_add!(ENC_PACK, tp);
}
