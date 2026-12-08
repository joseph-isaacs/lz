// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
//
// Standalone prototype for `mode = 14`:
// Branchless `misa77`-style Entropy LZ + PIVCO Entropy Coding + Split-Byte NEON Offset Merge
// + Per-Cell (4 KiB) Adaptive Delta Stride.
//
// Two encoder gears:
// - `Mode14-High`: 32K x 16-way NEON Tag Row-Hash + 6B long hash + 3B close hash + lazy2
// - `Mode14-Deep`: 16K x 16-way NEON Tag Row-Hash + 6B long hash + 3B close hash + fast 1-pass DP

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::inline_always,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::panic,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::{Duration, Instant};

use pivco::{
    ByteDecoder, ByteEncoder, JointEffort, MAX_SYMBOLS, PivcoTree, PivcoTreeMode, histogram,
};

const MAGIC: [u8; 4] = *b"M14E";
const BLOCK_SIZE: usize = 256 * 1024;
const CELL_SIZE: usize = 4096;
const MAX_CELLS: usize = BLOCK_SIZE / CELL_SIZE;
const PIVCO_CHUNK: usize = 16_384;

const MIN_DIS: usize = 32;
const MAX_OFF_3B: usize = MIN_DIS + 0x00FF_FFFF;
const WINDOW_SIZE: usize = 8 * 1024 * 1024;
const FIRST_NEW: usize = 96;

const FLAG_RAW_BLOCK: u8 = 1 << 0;
const FLAG_LITSUB: u8 = 1 << 1;
const FLAG_DELTA_STRIDE: u8 = 1 << 2;
const FLAG_PREAMBLE32: u8 = 1 << 3;

// ============================================================================
// Static 256-entry branchless command codebook
// ============================================================================

#[allow(dead_code)]
struct Codebook {
    ll: [u8; 256],
    adv: [u8; 256],
    ml: [u8; 256],
    rep_code: [[u8; 33]; 16],
    new_code: [[u8; 33]; 16],
}

const fn build_codebook() -> Codebook {
    let mut ll = [0u8; 256];
    let mut adv = [0u8; 256];
    let mut ml = [0u8; 256];
    let mut rep_code = [[0xFFu8; 33]; 16];
    let mut new_code = [[0xFFu8; 33]; 16];

    // 0: no-op
    rep_code[0][0] = 0;

    // 1..=15: lit-only (ml = 0)
    let mut idx = 1usize;
    let mut l = 1usize;
    while l <= 15 {
        ll[idx] = l as u8;
        adv[idx] = l as u8;
        ml[idx] = 0;
        rep_code[l][0] = idx as u8;
        idx += 1;
        l += 1;
    }

    // Rep matches (0..FIRST_NEW): 80 codes -> total 96
    let rep_specs: [(usize, usize, usize); 8] = [
        (0, 2, 32), // 31
        (1, 2, 17), // 16
        (2, 2, 13), // 12
        (3, 2, 9),  // 8
        (4, 2, 6),  // 5
        (5, 2, 5),  // 4
        (6, 2, 4),  // 3
        (7, 3, 3),  // 1
    ];
    let mut s = 0;
    while s < rep_specs.len() {
        let (l_val, m_lo, m_hi) = rep_specs[s];
        let mut m = m_lo;
        while m <= m_hi {
            ll[idx] = l_val as u8;
            adv[idx] = (l_val + m) as u8;
            ml[idx] = m as u8;
            rep_code[l_val][m] = idx as u8;
            idx += 1;
            m += 1;
        }
        s += 1;
    }
    assert!(idx == FIRST_NEW);

    // New-offset matches (FIRST_NEW..256): 160 codes, all ml >= 3
    let new_specs: [(usize, usize, usize); 16] = [
        (0, 3, 32), // 30
        (1, 3, 24), // 22
        (2, 3, 20), // 18
        (3, 3, 17), // 15
        (4, 3, 15), // 13
        (5, 3, 13), // 11
        (6, 3, 12), // 10
        (7, 3, 11), // 9
        (8, 3, 10), // 8
        (9, 3, 9),  // 7
        (10, 3, 7), // 5
        (11, 3, 6), // 4
        (12, 3, 5), // 3
        (13, 3, 4), // 2
        (14, 3, 4), // 2
        (15, 3, 3), // 1
    ];
    let mut s = 0;
    while s < new_specs.len() {
        let (l_val, m_lo, m_hi) = new_specs[s];
        let mut m = m_lo;
        while m <= m_hi {
            ll[idx] = l_val as u8;
            adv[idx] = (l_val + m) as u8;
            ml[idx] = m as u8;
            new_code[l_val][m] = idx as u8;
            idx += 1;
            m += 1;
        }
        s += 1;
    }
    assert!(idx == 256);

    Codebook {
        ll,
        adv,
        ml,
        rep_code,
        new_code,
    }
}

static CB: Codebook = build_codebook();

const fn build_cmd_pack() -> [u16; 256] {
    let cb = build_codebook();
    let mut out = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        out[i] = (cb.ll[i] as u16) | ((cb.adv[i] as u16) << 8);
        i += 1;
    }
    out
}

static CMD_PACK: [u16; 256] = build_cmd_pack();

// ============================================================================
// NEON vqtbl Offset Merge LUTs
// ============================================================================

const fn build_lut_lo_12() -> [[u8; 8]; 256] {
    let mut lut = [[0u8; 8]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut r0 = 0u8;
        let mut r1 = 0u8;
        let mut b = 0usize;
        while b < 8 {
            if ((m >> b) & 1) == 0 {
                lut[m][b] = r0;
                r0 += 1;
            } else {
                lut[m][b] = 8 + r1;
                r1 += 1;
            }
            b += 1;
        }
        m += 1;
    }
    lut
}

const fn build_lut_hi_12() -> [[u8; 8]; 256] {
    let mut lut = [[0xFFu8; 8]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut r1 = 0u8;
        let mut b = 0usize;
        while b < 8 {
            if ((m >> b) & 1) != 0 {
                lut[m][b] = r1;
                r1 += 1;
            }
            b += 1;
        }
        m += 1;
    }
    lut
}

static LUT_LO_12: [[u8; 8]; 256] = build_lut_lo_12();
static LUT_HI_12: [[u8; 8]; 256] = build_lut_hi_12();

// ============================================================================
// Per-Cell (4 KiB) Adaptive Delta Stride (0..=32)
// ============================================================================

#[inline]
fn approx_entropy_bits(hist: &[u32; 256], n: usize) -> f32 {
    if n == 0 {
        return 0.0;
    }
    let inv_n = 1.0 / (n as f32);
    let mut bits = 0.0f32;
    for &c in hist {
        if c > 0 {
            let p = (c as f32) * inv_n;
            bits -= (c as f32) * p.log2();
        }
    }
    bits
}

fn detect_cell_stride(cell: &[u8], deep: bool) -> u8 {
    let n = cell.len();
    if n < 256 {
        return 0;
    }
    // Fast ASCII text check on 64 samples: never delta-code text.
    let mut ascii = 0u32;
    let step = (n / 64).max(1);
    let mut idx = 0;
    let mut sampled = 0u32;
    while idx < n && sampled < 64 {
        let b = cell[idx];
        if b == b'\n' || b == b'\r' || b == b'\t' || (0x20..=0x7E).contains(&b) {
            ascii += 1;
        }
        idx += step;
        sampled += 1;
    }
    if ascii * 100 >= sampled * 85 {
        return 0;
    }

    let win_end = n.min(288);
    let mut best_s = 0u8;
    let mut best_l1 = u32::MAX;

    const FAST_STRIDES: [usize; 11] = [1, 2, 4, 8, 3, 6, 12, 16, 24, 28, 32];
    if deep {
        for s in 1..=32usize {
            let mut l1 = 0u32;
            for i in 32..win_end {
                let d = cell[i].wrapping_sub(cell[i - s]) as i8;
                l1 += d.unsigned_abs() as u32;
            }
            if l1 < best_l1 {
                best_l1 = l1;
                best_s = s as u8;
            }
        }
    } else {
        for &s in &FAST_STRIDES {
            let mut l1 = 0u32;
            for i in 32..win_end {
                let d = cell[i].wrapping_sub(cell[i - s]) as i8;
                l1 += d.unsigned_abs() as u32;
            }
            if l1 < best_l1 {
                best_l1 = l1;
                best_s = s as u8;
            }
        }
    }

    if best_s == 0 {
        return 0;
    }

    // Verify order-0 entropy reduction on a 1024-byte sample: require >= 0.35 bits/byte gain.
    let s = best_s as usize;
    let sample_end = n.min(s + 1024);
    let sample_len = sample_end - s;
    let mut h_raw = [0u32; 256];
    let mut h_del = [0u32; 256];
    for i in s..sample_end {
        h_raw[cell[i] as usize] += 1;
        h_del[cell[i].wrapping_sub(cell[i - s]) as usize] += 1;
    }
    let raw_bits = approx_entropy_bits(&h_raw, sample_len);
    let del_bits = approx_entropy_bits(&h_del, sample_len);
    if del_bits + 0.35 * (sample_len as f32) < raw_bits {
        best_s
    } else {
        0
    }
}

fn apply_delta_stride_block(src: &[u8], dst: &mut [u8], strides: &[u8]) {
    let mut offset = 0usize;
    for &s_u8 in strides {
        let clen = (src.len() - offset).min(CELL_SIZE);
        let s = s_u8 as usize;
        let sc = &src[offset..offset + clen];
        let dc = &mut dst[offset..offset + clen];
        if s == 0 || s >= clen {
            dc.copy_from_slice(sc);
        } else {
            dc[..s].copy_from_slice(&sc[..s]);
            for i in s..clen {
                dc[i] = sc[i].wrapping_sub(sc[i - s]);
            }
        }
        offset += clen;
    }
}

#[inline]
fn undo_delta_stride_cell(cell: &mut [u8], stride: usize) {
    let n = cell.len();
    if stride == 0 || stride >= n {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::*;
        let ptr = cell.as_mut_ptr();
        match stride {
            16 => {
                let mut acc = vld1q_u8(ptr);
                let mut i = 16usize;
                while i + 16 <= n {
                    let v = vld1q_u8(ptr.add(i));
                    acc = vaddq_u8(acc, v);
                    vst1q_u8(ptr.add(i), acc);
                    i += 16;
                }
                while i < n {
                    *ptr.add(i) = (*ptr.add(i)).wrapping_add(*ptr.add(i - 16));
                    i += 1;
                }
                return;
            }
            32 => {
                let mut acc0 = vld1q_u8(ptr);
                let mut acc1 = vld1q_u8(ptr.add(16));
                let mut i = 32usize;
                while i + 32 <= n {
                    acc0 = vaddq_u8(acc0, vld1q_u8(ptr.add(i)));
                    acc1 = vaddq_u8(acc1, vld1q_u8(ptr.add(i + 16)));
                    vst1q_u8(ptr.add(i), acc0);
                    vst1q_u8(ptr.add(i + 16), acc1);
                    i += 32;
                }
                while i < n {
                    *ptr.add(i) = (*ptr.add(i)).wrapping_add(*ptr.add(i - 32));
                    i += 1;
                }
                return;
            }
            17..=31 => {
                let mut i = stride;
                while i + 16 <= n {
                    let prev = vld1q_u8(ptr.add(i - stride));
                    let cur = vld1q_u8(ptr.add(i));
                    vst1q_u8(ptr.add(i), vaddq_u8(cur, prev));
                    i += 16;
                }
                while i < n {
                    *ptr.add(i) = (*ptr.add(i)).wrapping_add(*ptr.add(i - stride));
                    i += 1;
                }
                return;
            }
            8 => {
                let mut acc = vld1_u8(ptr);
                let mut i = 8usize;
                while i + 8 <= n {
                    acc = vadd_u8(acc, vld1_u8(ptr.add(i)));
                    vst1_u8(ptr.add(i), acc);
                    i += 8;
                }
                while i < n {
                    *ptr.add(i) = (*ptr.add(i)).wrapping_add(*ptr.add(i - 8));
                    i += 1;
                }
                return;
            }
            4 => {
                let zero = vdupq_n_u8(0);
                let mut acc = vdupq_laneq_u32(vreinterpretq_u32_u8(vld1q_u8(ptr)), 0);
                let mut i = 4usize;
                while i + 16 <= n {
                    let mut v = vld1q_u8(ptr.add(i));
                    v = vaddq_u8(v, vextq_u8(zero, v, 12));
                    v = vaddq_u8(v, vextq_u8(zero, v, 8));
                    v = vaddq_u8(v, vreinterpretq_u8_u32(acc));
                    vst1q_u8(ptr.add(i), v);
                    acc = vdupq_laneq_u32(vreinterpretq_u32_u8(v), 3);
                    i += 16;
                }
                while i < n {
                    *ptr.add(i) = (*ptr.add(i)).wrapping_add(*ptr.add(i - 4));
                    i += 1;
                }
                return;
            }
            2 => {
                let zero = vdupq_n_u8(0);
                let mut acc = vdupq_n_u16(u16::from_le_bytes([*ptr, *ptr.add(1)]));
                let mut i = 2usize;
                while i + 16 <= n {
                    let mut v = vld1q_u8(ptr.add(i));
                    v = vaddq_u8(v, vextq_u8(zero, v, 14));
                    v = vaddq_u8(v, vextq_u8(zero, v, 12));
                    v = vaddq_u8(v, vextq_u8(zero, v, 8));
                    v = vaddq_u8(v, vreinterpretq_u8_u16(acc));
                    vst1q_u8(ptr.add(i), v);
                    acc = vdupq_laneq_u16(vreinterpretq_u16_u8(v), 7);
                    i += 16;
                }
                while i < n {
                    *ptr.add(i) = (*ptr.add(i)).wrapping_add(*ptr.add(i - 2));
                    i += 1;
                }
                return;
            }
            1 => {
                let zero = vdupq_n_u8(0);
                let mut acc = vdupq_n_u8(*ptr);
                let mut i = 1usize;
                while i + 16 <= n {
                    let mut v = vld1q_u8(ptr.add(i));
                    v = vaddq_u8(v, vextq_u8(zero, v, 15));
                    v = vaddq_u8(v, vextq_u8(zero, v, 14));
                    v = vaddq_u8(v, vextq_u8(zero, v, 12));
                    v = vaddq_u8(v, vextq_u8(zero, v, 8));
                    v = vaddq_u8(v, acc);
                    vst1q_u8(ptr.add(i), v);
                    acc = vdupq_laneq_u8(v, 15);
                    i += 16;
                }
                while i < n {
                    *ptr.add(i) = (*ptr.add(i)).wrapping_add(*ptr.add(i - 1));
                    i += 1;
                }
                return;
            }
            9..=15 => {
                let mut i = stride;
                while i + 8 <= n {
                    let prev = vld1_u8(ptr.add(i - stride));
                    let cur = vld1_u8(ptr.add(i));
                    vst1_u8(ptr.add(i), vadd_u8(cur, prev));
                    i += 8;
                }
                while i < n {
                    *ptr.add(i) = (*ptr.add(i)).wrapping_add(*ptr.add(i - stride));
                    i += 1;
                }
                return;
            }
            _ => {}
        }
    }

    for i in stride..n {
        cell[i] = cell[i].wrapping_add(cell[i - stride]);
    }
}

fn undo_delta_stride_block(buf: &mut [u8], strides: &[u8]) {
    let mut offset = 0usize;
    for &s in strides {
        let clen = (buf.len() - offset).min(CELL_SIZE);
        if s != 0 {
            undo_delta_stride_cell(&mut buf[offset..offset + clen], s as usize);
        }
        offset += clen;
    }
}

// ============================================================================
// Compact PIVCO Plane Codec (Raw / Constant / PH / PHA)
// ============================================================================

const PLANE_RAW: u8 = 0;
const PLANE_CONST: u8 = 1;
const PLANE_PIVCO: u8 = 2;

fn encode_plane(
    enc: &mut ByteEncoder,
    data: &[u8],
    allow_pha: bool,
    max_depth: u8,
    effort: JointEffort,
    scratch: &mut Vec<u8>,
    tmp_chunk: &mut Vec<u8>,
    out: &mut Vec<u8>,
) {
    let n = data.len();
    if n == 0 {
        return;
    }
    if n < 32 {
        out.push(PLANE_RAW);
        out.extend_from_slice(data);
        return;
    }

    let counts = histogram(data);
    let mut active = 0usize;
    let mut only_sym = 0u8;
    let mut max_cnt = 0u64;
    for (s, &c) in counts.iter().enumerate() {
        if c > 0 {
            active += 1;
            only_sym = s as u8;
            if c > max_cnt {
                max_cnt = c;
            }
        }
    }
    if active == 1 {
        out.push(PLANE_CONST);
        out.push(only_sym);
        return;
    }

    // Quick incompressibility skip for near-uniform high-entropy planes (e.g. o2l, o3l).
    if active >= 240 && (max_cnt as usize) * 64 < n {
        out.push(PLANE_RAW);
        out.extend_from_slice(data);
        return;
    }

    // Only engage PHA on genuinely skewed planes (breaks 1 bit/sym floor on f1/f2/o3h/o2h & skewed cmd)
    // while keeping PH raw bitmaps + flat subtrees for peak decode speed on broad planes!
    let pha =
        allow_pha && ((max_cnt as usize) * 4 >= n || (active <= 16 && (max_cnt as usize) * 2 >= n));
    let eff = if n >= 4096 {
        effort
    } else {
        JointEffort::Plain
    };

    let tree = PivcoTree::from_histogram_with_options(
        &counts,
        PivcoTreeMode::Huffman,
        true,
        max_depth,
        eff,
        pha,
        n.min(PIVCO_CHUNK),
    )
    .expect("valid PivcoTree");
    let tree_bytes = tree.to_bytes();

    scratch.clear();
    scratch.push(PLANE_PIVCO);
    scratch.extend_from_slice(&(tree_bytes.len() as u16).to_le_bytes());
    scratch.extend_from_slice(&tree_bytes);

    for chunk in data.chunks(PIVCO_CHUNK) {
        tmp_chunk.clear();
        enc.encode_block(&tree, chunk, pha, tmp_chunk)
            .expect("encode_block");
        if tmp_chunk.len() < chunk.len() && tmp_chunk.len() <= u16::MAX as usize {
            scratch.extend_from_slice(&(tmp_chunk.len() as u16).to_le_bytes());
            scratch.extend_from_slice(tmp_chunk);
        } else {
            scratch.extend_from_slice(&0u16.to_le_bytes());
            scratch.extend_from_slice(chunk);
        }
    }

    // Require at least ~1.5% savings to beat 25 GB/s raw memcpy on decode.
    if scratch.len() + 16 + (n >> 7) < 1 + n {
        out.extend_from_slice(scratch);
    } else {
        out.push(PLANE_RAW);
        out.extend_from_slice(data);
    }
}

fn decode_plane(
    dec: &mut ByteDecoder,
    tree: &mut PivcoTree,
    src: &[u8],
    cursor: &mut usize,
    raw_len: usize,
    dst: &mut Vec<u8>,
    pad_bytes: usize,
) -> Result<(), &'static str> {
    dst.clear();
    if raw_len == 0 {
        dst.resize(pad_bytes, 0);
        return Ok(());
    }
    if *cursor >= src.len() {
        return Err("truncated plane mode");
    }
    let mode = src[*cursor];
    *cursor += 1;
    match mode {
        PLANE_RAW => {
            if src.len() - *cursor < raw_len {
                return Err("truncated raw plane");
            }
            dst.reserve(raw_len + pad_bytes);
            unsafe { dst.set_len(raw_len + pad_bytes) };
            dst[..raw_len].copy_from_slice(&src[*cursor..*cursor + raw_len]);
            dst[raw_len..raw_len + pad_bytes].fill(0);
            *cursor += raw_len;
            Ok(())
        }
        PLANE_CONST => {
            if *cursor >= src.len() {
                return Err("truncated const plane");
            }
            let val = src[*cursor];
            *cursor += 1;
            dst.reserve(raw_len + pad_bytes);
            unsafe { dst.set_len(raw_len + pad_bytes) };
            dst[..raw_len].fill(val);
            dst[raw_len..raw_len + pad_bytes].fill(0);
            Ok(())
        }
        PLANE_PIVCO => {
            if src.len() - *cursor < 2 {
                return Err("truncated tree len");
            }
            let tree_len = u16::from_le_bytes([src[*cursor], src[*cursor + 1]]) as usize;
            *cursor += 2;
            if src.len() - *cursor < tree_len {
                return Err("truncated tree bytes");
            }
            tree.parse_into(&src[*cursor..*cursor + tree_len], MAX_SYMBOLS)
                .map_err(|_| "invalid pivco tree")?;
            *cursor += tree_len;

            dst.reserve(raw_len + pad_bytes);
            unsafe { dst.set_len(raw_len + pad_bytes) };
            dst[raw_len..raw_len + pad_bytes].fill(0);
            let mut pos = 0usize;
            while pos < raw_len {
                let clen = (raw_len - pos).min(PIVCO_CHUNK);
                if src.len() - *cursor < 2 {
                    return Err("truncated chunk len");
                }
                let wire_len = u16::from_le_bytes([src[*cursor], src[*cursor + 1]]) as usize;
                *cursor += 2;
                if wire_len == 0 {
                    if src.len() - *cursor < clen {
                        return Err("truncated raw chunk");
                    }
                    dst[pos..pos + clen].copy_from_slice(&src[*cursor..*cursor + clen]);
                    *cursor += clen;
                } else {
                    if src.len() - *cursor < wire_len {
                        return Err("truncated pivco chunk");
                    }
                    dec.decode_block(
                        tree,
                        &src[*cursor..*cursor + wire_len],
                        clen,
                        &mut dst[pos..pos + clen],
                    )
                    .map_err(|_| "pivco decode_block failed")?;
                    *cursor += wire_len;
                }
                pos += clen;
            }
            Ok(())
        }
        _ => Err("unknown plane mode"),
    }
}

// ============================================================================
// NEON vqtbl Split-Byte Offset Merge Pass
// ============================================================================

fn merge_offsets_neon(
    n_new: usize,
    n1: usize,
    n2: usize,
    n3: usize,
    f1: &[u8],
    f2: &[u8],
    o1: &[u8],
    o2l: &[u8],
    o2h: &[u8],
    o3l: &[u8],
    o3m: &[u8],
    o3h: &[u8],
    neg_offs: &mut Vec<i32>,
) -> Result<u32, &'static str> {
    neg_offs.clear();
    neg_offs.reserve(n_new + 8);
    unsafe { neg_offs.set_len(n_new + 8) };
    neg_offs[n_new..n_new + 8].fill(-(MIN_DIS as i32));
    if n_new == 0 {
        return Ok(0);
    }

    if n2 == 0 && n3 == 0 {
        if n1 != n_new {
            return Err("offset count mismatch (1B)");
        }
        let mut max_off: u32;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use core::arch::aarch64::*;
            let v32 = vdupq_n_u32(MIN_DIS as u32);
            let mut vmax = vdupq_n_u32(0);
            let mut i = 0usize;
            while i + 8 <= n_new {
                let v8 = vld1_u8(o1.as_ptr().add(i));
                let v16 = vmovl_u8(v8);
                let lo = vaddq_u32(vmovl_u16(vget_low_u16(v16)), v32);
                let hi = vaddq_u32(vmovl_u16(vget_high_u16(v16)), v32);
                vmax = vmaxq_u32(vmax, vmaxq_u32(lo, hi));
                vst1q_s32(
                    neg_offs.as_mut_ptr().add(i),
                    vnegq_s32(vreinterpretq_s32_u32(lo)),
                );
                vst1q_s32(
                    neg_offs.as_mut_ptr().add(i + 4),
                    vnegq_s32(vreinterpretq_s32_u32(hi)),
                );
                i += 8;
            }
            max_off = vmaxvq_u32(vmax);
            while i < n_new {
                let off = o1[i] as u32 + MIN_DIS as u32;
                if off > max_off {
                    max_off = off;
                }
                neg_offs[i] = -(off as i32);
                i += 1;
            }
            return Ok(max_off);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            max_off = 0;
            for i in 0..n_new {
                let off = o1[i] as u32 + MIN_DIS as u32;
                max_off = max_off.max(off);
                neg_offs[i] = -(off as i32);
            }
            return Ok(max_off);
        }
    }

    let n_groups = n_new / 8;
    let mut p1 = 0usize;
    let mut p2 = 0usize;
    let mut p3 = 0usize;
    #[cfg(not(target_arch = "aarch64"))]
    let mut max_off = 0u32;
    #[cfg(target_arch = "aarch64")]
    let mut max_off: u32;

    #[cfg(target_arch = "aarch64")]
    if n3 == 0 {
        unsafe {
            use core::arch::aarch64::*;
            let v32 = vdupq_n_u32(MIN_DIS as u32);
            let mut vmax = vdupq_n_u32(0);
            let o1_ptr = o1.as_ptr();
            let o2l_ptr = o2l.as_ptr();
            let o2h_ptr = o2h.as_ptr();
            let out_ptr = neg_offs.as_mut_ptr();
            let zero8 = vdup_n_u8(0);

            for g in 0..n_groups {
                let m1 = *f1.get_unchecked(g) as usize;
                let c2 = (m1 as u8).count_ones() as usize;
                let c1 = 8 - c2;
                if p1 + c1 > n1 || p2 + c2 > n2 {
                    return Err("offset plane underflow (12)");
                }
                let v1 = vld1_u8(o1_ptr.add(p1));
                let v2l = vld1_u8(o2l_ptr.add(p2));
                let v2h = vld1_u8(o2h_ptr.add(p2));
                let tbl_lo = vcombine_u8(v1, v2l);
                let tbl_hi = vcombine_u8(v2h, zero8);
                let idx_lo = vld1_u8(LUT_LO_12.get_unchecked(m1).as_ptr());
                let idx_hi = vld1_u8(LUT_HI_12.get_unchecked(m1).as_ptr());
                let lo_b = vqtbl1_u8(tbl_lo, idx_lo);
                let hi_b = vqtbl1_u8(tbl_hi, idx_hi);
                let v16_lo = vreinterpret_u16_u8(vzip1_u8(lo_b, hi_b));
                let v16_hi = vreinterpret_u16_u8(vzip2_u8(lo_b, hi_b));
                let off_lo = vaddq_u32(vmovl_u16(v16_lo), v32);
                let off_hi = vaddq_u32(vmovl_u16(v16_hi), v32);
                vmax = vmaxq_u32(vmax, vmaxq_u32(off_lo, off_hi));
                vst1q_s32(out_ptr.add(g * 8), vnegq_s32(vreinterpretq_s32_u32(off_lo)));
                vst1q_s32(
                    out_ptr.add(g * 8 + 4),
                    vnegq_s32(vreinterpretq_s32_u32(off_hi)),
                );
                p1 += c1;
                p2 += c2;
            }
            max_off = vmaxvq_u32(vmax);
        }
        for i in (n_groups * 8)..n_new {
            let b1 = (f1[i >> 3] >> (i & 7)) & 1;
            let v = if b1 == 0 {
                if p1 >= n1 {
                    return Err("o1 underflow");
                }
                let x = o1[p1] as u32;
                p1 += 1;
                x
            } else {
                if p2 >= n2 {
                    return Err("o2 underflow");
                }
                let x = (o2l[p2] as u32) | ((o2h[p2] as u32) << 8);
                p2 += 1;
                x
            };
            let off = v + MIN_DIS as u32;
            max_off = max_off.max(off);
            neg_offs[i] = -(off as i32);
        }
        if p1 != n1 || p2 != n2 {
            return Err("offset plane leftover (12)");
        }
        return Ok(max_off);
    }

    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::*;
        let v32 = vdupq_n_u32(MIN_DIS as u32);
        let mut vmax = vdupq_n_u32(0);
        let o1_ptr = o1.as_ptr();
        let o2l_ptr = o2l.as_ptr();
        let o2h_ptr = o2h.as_ptr();
        let o3l_ptr = o3l.as_ptr();
        let o3m_ptr = o3m.as_ptr();
        let o3h_ptr = o3h.as_ptr();
        let out_ptr = neg_offs.as_mut_ptr();
        let zero8 = vdup_n_u8(0);

        for g in 0..n_groups {
            let m1 = *f1.get_unchecked(g);
            let m2 = *f2.get_unchecked(g);
            if m2 == 0 {
                let c2 = m1.count_ones() as usize;
                let c1 = 8 - c2;
                if p1 + c1 > n1 || p2 + c2 > n2 {
                    return Err("offset plane underflow (12/3)");
                }
                let v1 = vld1_u8(o1_ptr.add(p1));
                let v2l = vld1_u8(o2l_ptr.add(p2));
                let v2h = vld1_u8(o2h_ptr.add(p2));
                let tbl_lo = vcombine_u8(v1, v2l);
                let tbl_hi = vcombine_u8(v2h, zero8);
                let idx_lo = vld1_u8(LUT_LO_12.get_unchecked(m1 as usize).as_ptr());
                let idx_hi = vld1_u8(LUT_HI_12.get_unchecked(m1 as usize).as_ptr());
                let lo_b = vqtbl1_u8(tbl_lo, idx_lo);
                let hi_b = vqtbl1_u8(tbl_hi, idx_hi);
                let v16_lo = vreinterpret_u16_u8(vzip1_u8(lo_b, hi_b));
                let v16_hi = vreinterpret_u16_u8(vzip2_u8(lo_b, hi_b));
                let off_lo = vaddq_u32(vmovl_u16(v16_lo), v32);
                let off_hi = vaddq_u32(vmovl_u16(v16_hi), v32);
                vmax = vmaxq_u32(vmax, vmaxq_u32(off_lo, off_hi));
                vst1q_s32(out_ptr.add(g * 8), vnegq_s32(vreinterpretq_s32_u32(off_lo)));
                vst1q_s32(
                    out_ptr.add(g * 8 + 4),
                    vnegq_s32(vreinterpretq_s32_u32(off_hi)),
                );
                p1 += c1;
                p2 += c2;
            } else {
                let m_1b = !m1;
                let m_2b = m1 & !m2;
                let m_3b = m2;
                let c1 = m_1b.count_ones() as usize;
                let c2 = m_2b.count_ones() as usize;
                let c3 = m_3b.count_ones() as usize;
                if p1 + c1 > n1 || p2 + c2 > n2 || p3 + c3 > n3 {
                    return Err("offset plane underflow (3)");
                }
                let idx1 = vld1_u8(LUT_HI_12.get_unchecked(m_1b as usize).as_ptr());
                let idx2 = vld1_u8(LUT_HI_12.get_unchecked(m_2b as usize).as_ptr());
                let idx3 = vld1_u8(LUT_HI_12.get_unchecked(m_3b as usize).as_ptr());

                let b0 = vorr_u8(
                    vorr_u8(
                        vqtbl1_u8(vcombine_u8(vld1_u8(o1_ptr.add(p1)), zero8), idx1),
                        vqtbl1_u8(vcombine_u8(vld1_u8(o2l_ptr.add(p2)), zero8), idx2),
                    ),
                    vqtbl1_u8(vcombine_u8(vld1_u8(o3l_ptr.add(p3)), zero8), idx3),
                );
                let b1 = vorr_u8(
                    vqtbl1_u8(vcombine_u8(vld1_u8(o2h_ptr.add(p2)), zero8), idx2),
                    vqtbl1_u8(vcombine_u8(vld1_u8(o3m_ptr.add(p3)), zero8), idx3),
                );
                let b2 = vqtbl1_u8(vcombine_u8(vld1_u8(o3h_ptr.add(p3)), zero8), idx3);

                let lo16_a = vreinterpret_u16_u8(vzip1_u8(b0, b1));
                let lo16_b = vreinterpret_u16_u8(vzip2_u8(b0, b1));
                let hi16_a = vreinterpret_u16_u8(vzip1_u8(b2, zero8));
                let hi16_b = vreinterpret_u16_u8(vzip2_u8(b2, zero8));

                let off_lo = vaddq_u32(
                    vorrq_u32(vmovl_u16(lo16_a), vshlq_n_u32(vmovl_u16(hi16_a), 16)),
                    v32,
                );
                let off_hi = vaddq_u32(
                    vorrq_u32(vmovl_u16(lo16_b), vshlq_n_u32(vmovl_u16(hi16_b), 16)),
                    v32,
                );
                vmax = vmaxq_u32(vmax, vmaxq_u32(off_lo, off_hi));
                vst1q_s32(out_ptr.add(g * 8), vnegq_s32(vreinterpretq_s32_u32(off_lo)));
                vst1q_s32(
                    out_ptr.add(g * 8 + 4),
                    vnegq_s32(vreinterpretq_s32_u32(off_hi)),
                );
                p1 += c1;
                p2 += c2;
                p3 += c3;
            }
        }
        max_off = vmaxvq_u32(vmax);
    }

    #[cfg(not(target_arch = "aarch64"))]
    let start_tail = 0usize;
    #[cfg(target_arch = "aarch64")]
    let start_tail = n_groups * 8;

    for i in start_tail..n_new {
        let b1 = (f1[i >> 3] >> (i & 7)) & 1;
        let b2 = if n3 > 0 {
            (f2[i >> 3] >> (i & 7)) & 1
        } else {
            0
        };
        let v = if b1 == 0 {
            if p1 >= n1 {
                return Err("o1 tail underflow");
            }
            let x = o1[p1] as u32;
            p1 += 1;
            x
        } else if b2 == 0 {
            if p2 >= n2 {
                return Err("o2 tail underflow");
            }
            let x = (o2l[p2] as u32) | ((o2h[p2] as u32) << 8);
            p2 += 1;
            x
        } else {
            if p3 >= n3 {
                return Err("o3 tail underflow");
            }
            let x = (o3l[p3] as u32) | ((o3m[p3] as u32) << 8) | ((o3h[p3] as u32) << 16);
            p3 += 1;
            x
        };
        let off = v + MIN_DIS as u32;
        max_off = max_off.max(off);
        neg_offs[i] = -(off as i32);
    }

    if p1 != n1 || p2 != n2 || p3 != n3 {
        return Err("offset plane leftover");
    }
    Ok(max_off)
}

// ============================================================================
// Zero-Branch 4x Unrolled ARM64 NEON Command Loop
// ============================================================================

#[inline(always)]
unsafe fn exec_one_cmd<const SUB: bool, const CHECK_OFF: bool>(
    cmd: usize,
    lit_ptr: &mut *const u8,
    off_ptr: &mut *const i32,
    out_ptr: &mut *mut u8,
    out_base: *const u8,
    neg_r0: &mut i32,
) -> Result<(), &'static str> {
    unsafe {
        let packed = *CMD_PACK.get_unchecked(cmd);
        let ll = (packed & 0xFF) as usize;
        let adv = (packed >> 8) as usize;
        let is_new = cmd >= FIRST_NEW;

        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::*;
            let vlit = vld1q_u8(*lit_ptr);
            if SUB {
                if CHECK_OFF {
                    let pos = (*out_ptr as usize) - (out_base as usize);
                    if (-(*neg_r0)) as usize > pos {
                        return Err("litsub offset out of bounds");
                    }
                }
                let vref = vld1q_u8((*out_ptr).offset(*neg_r0 as isize));
                vst1q_u8(*out_ptr, vaddq_u8(vlit, vref));
            } else {
                vst1q_u8(*out_ptr, vlit);
            }

            let cand = **off_ptr;
            *neg_r0 = core::hint::select_unpredictable(is_new, cand, *neg_r0);
            *off_ptr = (*off_ptr).add(usize::from(is_new));

            let dst_m = (*out_ptr).add(ll);
            if CHECK_OFF {
                let mpos = (dst_m as usize) - (out_base as usize);
                if (-(*neg_r0)) as usize > mpos {
                    return Err("match offset out of bounds");
                }
            }
            let src_m = dst_m.offset(*neg_r0 as isize);
            let m0 = vld1q_u8(src_m);
            let m1 = vld1q_u8(src_m.add(16));
            vst1q_u8(dst_m, m0);
            vst1q_u8(dst_m.add(16), m1);
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            if SUB {
                if CHECK_OFF {
                    let pos = (*out_ptr as usize) - (out_base as usize);
                    if (-(*neg_r0)) as usize > pos {
                        return Err("litsub offset out of bounds");
                    }
                }
                let ref_p = (*out_ptr).offset(*neg_r0 as isize);
                for k in 0..16 {
                    *(*out_ptr).add(k) = (*(*lit_ptr).add(k)).wrapping_add(*ref_p.add(k));
                }
            } else {
                core::ptr::copy_nonoverlapping(*lit_ptr, *out_ptr, 16);
            }
            let cand = **off_ptr;
            *neg_r0 = core::hint::select_unpredictable(is_new, cand, *neg_r0);
            *off_ptr = (*off_ptr).add(usize::from(is_new));
            let dst_m = (*out_ptr).add(ll);
            if CHECK_OFF {
                let mpos = (dst_m as usize) - (out_base as usize);
                if (-(*neg_r0)) as usize > mpos {
                    return Err("match offset out of bounds");
                }
            }
            let src_m = dst_m.offset(*neg_r0 as isize);
            core::ptr::copy_nonoverlapping(src_m, dst_m, 32);
        }

        *lit_ptr = (*lit_ptr).add(ll);
        *out_ptr = (*out_ptr).add(adv);
        Ok(())
    }
}

#[inline(never)]
fn exec_mode14_fast<const SUB: bool, const CHECK_OFF: bool>(
    cmds: &[u8],
    lits: &[u8],
    lit_len: usize,
    neg_offs: &[i32],
    n_new: usize,
    out: &mut [u8],
    block_start: usize,
    block_end: usize,
    init_pos: usize,
    max_off: usize,
) -> Result<(), &'static str> {
    let cmd_len = cmds.len();
    let mut ci = 0usize;
    let mut li = 0usize;
    let mut oi = 0usize;
    let mut pos = init_pos;
    let mut neg_r0: i32 = -(MIN_DIS as i32);

    while ci < cmd_len && pos < 32 {
        let cmd = cmds[ci] as usize;
        ci += 1;
        let ll = CB.ll[cmd] as usize;
        let ml = CB.ml[cmd] as usize;
        let is_new = cmd >= FIRST_NEW;
        if li + ll > lit_len || pos + ll + ml > block_end {
            return Err("early scalar bounds");
        }
        if SUB {
            let r0 = (-neg_r0) as usize;
            if r0 > pos {
                return Err("early litsub bounds");
            }
            for k in 0..ll {
                out[pos + k] = lits[li + k].wrapping_add(out[pos + k - r0]);
            }
        } else {
            out[pos..pos + ll].copy_from_slice(&lits[li..li + ll]);
        }
        li += ll;
        pos += ll;
        if is_new {
            if oi >= n_new {
                return Err("early off bounds");
            }
            neg_r0 = neg_offs[oi];
            oi += 1;
        }
        if ml > 0 {
            let r0 = (-neg_r0) as usize;
            if r0 > pos || r0 < MIN_DIS {
                return Err("early match off bounds");
            }
            let src_start = pos - r0;
            out.copy_within(src_start..src_start + ml, pos);
            pos += ml;
        }
    }

    // Precompute safe integer-checked limits BEFORE any pointer arithmetic!
    if cmd_len >= 4 && lit_len >= 64 && n_new >= 4 && block_end >= 192 {
        let cmd_limit = cmd_len - 4;
        let lit_limit_idx = lit_len - 64;
        let off_limit_idx = n_new - 4;
        let out_limit_idx = block_end - 192;

        unsafe {
            let out_base = out.as_ptr();
            let cmd_base = cmds.as_ptr();
            let lit_base = lits.as_ptr();
            let off_base = neg_offs.as_ptr();

            let lit_limit = lit_base.add(lit_limit_idx);
            let off_limit = off_base.add(off_limit_idx);
            let out_limit = out.as_mut_ptr().add(out_limit_idx);

            let mut lit_ptr = lit_base.add(li);
            let mut off_ptr = off_base.add(oi);
            let mut out_ptr = out.as_mut_ptr().add(pos);

            // If CHECK_OFF is needed initially, run checked 4x loop only while pos < max_off.
            if CHECK_OFF {
                let safe_pos_ptr = out.as_mut_ptr().add(max_off.min(block_end));
                while ci <= cmd_limit
                    && lit_ptr <= lit_limit
                    && off_ptr <= off_limit
                    && out_ptr <= out_limit
                    && out_ptr < safe_pos_ptr
                {
                    let c0 = *cmd_base.add(ci) as usize;
                    let c1 = *cmd_base.add(ci + 1) as usize;
                    let c2 = *cmd_base.add(ci + 2) as usize;
                    let c3 = *cmd_base.add(ci + 3) as usize;
                    ci += 4;

                    exec_one_cmd::<SUB, true>(
                        c0,
                        &mut lit_ptr,
                        &mut off_ptr,
                        &mut out_ptr,
                        out_base,
                        &mut neg_r0,
                    )?;
                    exec_one_cmd::<SUB, true>(
                        c1,
                        &mut lit_ptr,
                        &mut off_ptr,
                        &mut out_ptr,
                        out_base,
                        &mut neg_r0,
                    )?;
                    exec_one_cmd::<SUB, true>(
                        c2,
                        &mut lit_ptr,
                        &mut off_ptr,
                        &mut out_ptr,
                        out_base,
                        &mut neg_r0,
                    )?;
                    exec_one_cmd::<SUB, true>(
                        c3,
                        &mut lit_ptr,
                        &mut off_ptr,
                        &mut out_ptr,
                        out_base,
                        &mut neg_r0,
                    )?;
                }
            }

            // Unchecked 4x unrolled NEON loop with decoupled pointer arithmetic!
            // Guaranteed safe because either !CHECK_OFF or out_ptr >= out_base + max_off!
            while ci <= cmd_limit
                && lit_ptr <= lit_limit
                && off_ptr <= off_limit
                && out_ptr <= out_limit
            {
                let c0 = *cmd_base.add(ci) as usize;
                let c1 = *cmd_base.add(ci + 1) as usize;
                let c2 = *cmd_base.add(ci + 2) as usize;
                let c3 = *cmd_base.add(ci + 3) as usize;
                ci += 4;

                let p0 = *CMD_PACK.get_unchecked(c0);
                let p1 = *CMD_PACK.get_unchecked(c1);
                let p2 = *CMD_PACK.get_unchecked(c2);
                let p3 = *CMD_PACK.get_unchecked(c3);

                let ll0 = (p0 & 0xFF) as usize;
                let adv0 = (p0 >> 8) as usize;
                let ll1 = (p1 & 0xFF) as usize;
                let adv1 = (p1 >> 8) as usize;
                let ll2 = (p2 & 0xFF) as usize;
                let adv2 = (p2 >> 8) as usize;
                let ll3 = (p3 & 0xFF) as usize;
                let adv3 = (p3 >> 8) as usize;

                let n0 = c0 >= FIRST_NEW;
                let n1 = c1 >= FIRST_NEW;
                let n2 = c2 >= FIRST_NEW;
                let n3 = c3 >= FIRST_NEW;

                let o_idx1 = usize::from(n0);
                let o_idx2 = o_idx1 + usize::from(n1);
                let o_idx3 = o_idx2 + usize::from(n2);
                let o_tot = o_idx3 + usize::from(n3);

                let off0 = *off_ptr;
                let off1 = *off_ptr.add(o_idx1);
                let off2 = *off_ptr.add(o_idx2);
                let off3 = *off_ptr.add(o_idx3);
                off_ptr = off_ptr.add(o_tot);

                let out0 = out_ptr;
                let out1 = out0.add(adv0);
                let out2 = out1.add(adv1);
                let out3 = out2.add(adv2);
                out_ptr = out3.add(adv3);

                let lit0 = lit_ptr;
                let lit1 = lit0.add(ll0);
                let lit2 = lit1.add(ll1);
                let lit3 = lit2.add(ll2);
                lit_ptr = lit3.add(ll3);

                #[cfg(target_arch = "aarch64")]
                {
                    use core::arch::aarch64::*;
                    // Cmd 0
                    let vl0 = vld1q_u8(lit0);
                    if SUB {
                        vst1q_u8(out0, vaddq_u8(vl0, vld1q_u8(out0.offset(neg_r0 as isize))));
                    } else {
                        vst1q_u8(out0, vl0);
                    }
                    neg_r0 = core::hint::select_unpredictable(n0, off0, neg_r0);
                    let dm0 = out0.add(ll0);
                    let sm0 = dm0.offset(neg_r0 as isize);
                    let m0a = vld1q_u8(sm0);
                    let m0b = vld1q_u8(sm0.add(16));
                    vst1q_u8(dm0, m0a);
                    vst1q_u8(dm0.add(16), m0b);

                    // Cmd 1
                    let vl1 = vld1q_u8(lit1);
                    if SUB {
                        vst1q_u8(out1, vaddq_u8(vl1, vld1q_u8(out1.offset(neg_r0 as isize))));
                    } else {
                        vst1q_u8(out1, vl1);
                    }
                    neg_r0 = core::hint::select_unpredictable(n1, off1, neg_r0);
                    let dm1 = out1.add(ll1);
                    let sm1 = dm1.offset(neg_r0 as isize);
                    let m1a = vld1q_u8(sm1);
                    let m1b = vld1q_u8(sm1.add(16));
                    vst1q_u8(dm1, m1a);
                    vst1q_u8(dm1.add(16), m1b);

                    // Cmd 2
                    let vl2 = vld1q_u8(lit2);
                    if SUB {
                        vst1q_u8(out2, vaddq_u8(vl2, vld1q_u8(out2.offset(neg_r0 as isize))));
                    } else {
                        vst1q_u8(out2, vl2);
                    }
                    neg_r0 = core::hint::select_unpredictable(n2, off2, neg_r0);
                    let dm2 = out2.add(ll2);
                    let sm2 = dm2.offset(neg_r0 as isize);
                    let m2a = vld1q_u8(sm2);
                    let m2b = vld1q_u8(sm2.add(16));
                    vst1q_u8(dm2, m2a);
                    vst1q_u8(dm2.add(16), m2b);

                    // Cmd 3
                    let vl3 = vld1q_u8(lit3);
                    if SUB {
                        vst1q_u8(out3, vaddq_u8(vl3, vld1q_u8(out3.offset(neg_r0 as isize))));
                    } else {
                        vst1q_u8(out3, vl3);
                    }
                    neg_r0 = core::hint::select_unpredictable(n3, off3, neg_r0);
                    let dm3 = out3.add(ll3);
                    let sm3 = dm3.offset(neg_r0 as isize);
                    let m3a = vld1q_u8(sm3);
                    let m3b = vld1q_u8(sm3.add(16));
                    vst1q_u8(dm3, m3a);
                    vst1q_u8(dm3.add(16), m3b);
                }

                #[cfg(not(target_arch = "aarch64"))]
                {
                    let mut lp = lit0;
                    let mut op = off_ptr.sub(o_tot);
                    let mut outp = out0;
                    exec_one_cmd::<SUB, false>(
                        c0,
                        &mut lp,
                        &mut op,
                        &mut outp,
                        out_base,
                        &mut neg_r0,
                    )?;
                    exec_one_cmd::<SUB, false>(
                        c1,
                        &mut lp,
                        &mut op,
                        &mut outp,
                        out_base,
                        &mut neg_r0,
                    )?;
                    exec_one_cmd::<SUB, false>(
                        c2,
                        &mut lp,
                        &mut op,
                        &mut outp,
                        out_base,
                        &mut neg_r0,
                    )?;
                    exec_one_cmd::<SUB, false>(
                        c3,
                        &mut lp,
                        &mut op,
                        &mut outp,
                        out_base,
                        &mut neg_r0,
                    )?;
                }
            }

            li = (lit_ptr as usize) - (lit_base as usize);
            oi = ((off_ptr as usize) - (off_base as usize)) / 4;
            pos = (out_ptr as usize) - (out_base as usize);
        }
    }

    // Exact bounds-checked scalar tail (zero writes past block_end!).
    while ci < cmd_len {
        let cmd = cmds[ci] as usize;
        ci += 1;
        let ll = CB.ll[cmd] as usize;
        let ml = CB.ml[cmd] as usize;
        let is_new = cmd >= FIRST_NEW;

        if ll > lit_len - li || ll + ml > block_end - pos {
            return Err("tail bounds overflow");
        }
        if ll > 0 {
            if SUB {
                let r0 = (-neg_r0) as usize;
                if r0 > pos {
                    return Err("tail litsub bounds");
                }
                for k in 0..ll {
                    out[pos + k] = lits[li + k].wrapping_add(out[pos + k - r0]);
                }
            } else {
                out[pos..pos + ll].copy_from_slice(&lits[li..li + ll]);
            }
            li += ll;
            pos += ll;
        }
        if is_new {
            if oi >= n_new {
                return Err("tail off underflow");
            }
            neg_r0 = neg_offs[oi];
            oi += 1;
        }
        if ml > 0 {
            let r0 = (-neg_r0) as usize;
            if r0 > pos || r0 < MIN_DIS {
                return Err("tail match off bounds");
            }
            let src_start = pos - r0;
            out.copy_within(src_start..src_start + ml, pos);
            pos += ml;
        }
    }

    if pos != block_end || li != lit_len || oi != n_new {
        let _ = block_start;
        return Err("block decode length mismatch");
    }
    Ok(())
}

// ============================================================================
// Decoder State & Full Stream Decompression
// ============================================================================

#[derive(Default, Clone, Copy)]
struct DecProf {
    cmd_ns: u64,
    lit_ns: u64,
    off_ns: u64,
    merge_ns: u64,
    exec_ns: u64,
    undo_ns: u64,
    blocks_nocheck: u64,
    blocks_check: u64,
}

struct Mode14Decoder {
    pivco_dec: ByteDecoder,
    tree: PivcoTree,
    cmds: Vec<u8>,
    lits: Vec<u8>,
    f1: Vec<u8>,
    f2: Vec<u8>,
    o1: Vec<u8>,
    o2l: Vec<u8>,
    o2h: Vec<u8>,
    o3l: Vec<u8>,
    o3m: Vec<u8>,
    o3h: Vec<u8>,
    neg_offs: Vec<i32>,
    prof: DecProf,
}

impl Mode14Decoder {
    fn new() -> Self {
        Self {
            pivco_dec: ByteDecoder::new(),
            tree: PivcoTree::single_symbol(0),
            cmds: Vec::with_capacity(64 * 1024),
            lits: Vec::with_capacity(256 * 1024 + 64),
            f1: Vec::with_capacity(8192),
            f2: Vec::with_capacity(8192),
            o1: Vec::with_capacity(32 * 1024),
            o2l: Vec::with_capacity(32 * 1024),
            o2h: Vec::with_capacity(32 * 1024),
            o3l: Vec::with_capacity(16 * 1024),
            o3m: Vec::with_capacity(16 * 1024),
            o3h: Vec::with_capacity(16 * 1024),
            neg_offs: Vec::with_capacity(64 * 1024),
            prof: DecProf::default(),
        }
    }

    fn decompress_into(&mut self, src: &[u8], out: &mut [u8]) -> Result<usize, &'static str> {
        self.decompress_into_inner::<false>(src, out)
    }

    fn decompress_into_profiled(
        &mut self,
        src: &[u8],
        out: &mut [u8],
    ) -> Result<usize, &'static str> {
        self.prof = DecProf::default();
        self.decompress_into_inner::<true>(src, out)
    }

    fn decompress_into_inner<const PROF: bool>(
        &mut self,
        src: &[u8],
        out: &mut [u8],
    ) -> Result<usize, &'static str> {
        if src.len() < 12 || src[0..4] != MAGIC {
            return Err("bad magic");
        }
        let raw_len = u64::from_le_bytes(src[4..12].try_into().unwrap()) as usize;
        if out.len() < raw_len {
            return Err("output buffer too small");
        }
        let out = &mut out[..raw_len];
        let mut cursor = 12usize;
        let mut block_start = 0usize;

        while block_start < raw_len {
            let block_len = (raw_len - block_start).min(BLOCK_SIZE);
            let block_end = block_start + block_len;

            if cursor >= src.len() {
                return Err("truncated block flags");
            }
            let flags = src[cursor];
            cursor += 1;

            if (flags & FLAG_RAW_BLOCK) != 0 {
                if src.len() - cursor < block_len {
                    return Err("truncated raw block");
                }
                out[block_start..block_end].copy_from_slice(&src[cursor..cursor + block_len]);
                cursor += block_len;
                block_start = block_end;
                continue;
            }

            let has_litsub = (flags & FLAG_LITSUB) != 0;
            let has_delta = (flags & FLAG_DELTA_STRIDE) != 0;
            let has_preamble = (flags & FLAG_PREAMBLE32) != 0;

            let n_cells = block_len.div_ceil(CELL_SIZE);
            let mut strides = [0u8; MAX_CELLS];
            if has_delta {
                if src.len() - cursor < n_cells {
                    return Err("truncated strides");
                }
                strides[..n_cells].copy_from_slice(&src[cursor..cursor + n_cells]);
                cursor += n_cells;
            }

            let mut init_pos = block_start;
            if has_preamble {
                let pre_len = block_len.min(MIN_DIS);
                if src.len() - cursor < pre_len {
                    return Err("truncated preamble");
                }
                out[block_start..block_start + pre_len]
                    .copy_from_slice(&src[cursor..cursor + pre_len]);
                cursor += pre_len;
                init_pos += pre_len;
            }

            if src.len() - cursor < 20 {
                return Err("truncated stream header");
            }
            let n_cmd = u32::from_le_bytes(src[cursor..cursor + 4].try_into().unwrap()) as usize;
            let lit_len =
                u32::from_le_bytes(src[cursor + 4..cursor + 8].try_into().unwrap()) as usize;
            let n1 = u32::from_le_bytes(src[cursor + 8..cursor + 12].try_into().unwrap()) as usize;
            let n2 = u32::from_le_bytes(src[cursor + 12..cursor + 16].try_into().unwrap()) as usize;
            let n3 = u32::from_le_bytes(src[cursor + 16..cursor + 20].try_into().unwrap()) as usize;
            cursor += 20;

            let n_new = n1 + n2 + n3;
            let f_bytes = n_new.div_ceil(8);

            let t0 = if PROF { Some(Instant::now()) } else { None };
            decode_plane(
                &mut self.pivco_dec,
                &mut self.tree,
                src,
                &mut cursor,
                n_cmd,
                &mut self.cmds,
                0,
            )?;
            let t1 = if PROF { Some(Instant::now()) } else { None };
            decode_plane(
                &mut self.pivco_dec,
                &mut self.tree,
                src,
                &mut cursor,
                lit_len,
                &mut self.lits,
                64,
            )?;
            let t2 = if PROF { Some(Instant::now()) } else { None };

            if n2 > 0 || n3 > 0 {
                decode_plane(
                    &mut self.pivco_dec,
                    &mut self.tree,
                    src,
                    &mut cursor,
                    f_bytes,
                    &mut self.f1,
                    16,
                )?;
            } else {
                self.f1.clear();
            }
            if n3 > 0 {
                decode_plane(
                    &mut self.pivco_dec,
                    &mut self.tree,
                    src,
                    &mut cursor,
                    f_bytes,
                    &mut self.f2,
                    16,
                )?;
            } else {
                self.f2.clear();
            }
            decode_plane(
                &mut self.pivco_dec,
                &mut self.tree,
                src,
                &mut cursor,
                n1,
                &mut self.o1,
                16,
            )?;
            decode_plane(
                &mut self.pivco_dec,
                &mut self.tree,
                src,
                &mut cursor,
                n2,
                &mut self.o2l,
                16,
            )?;
            decode_plane(
                &mut self.pivco_dec,
                &mut self.tree,
                src,
                &mut cursor,
                n2,
                &mut self.o2h,
                16,
            )?;
            decode_plane(
                &mut self.pivco_dec,
                &mut self.tree,
                src,
                &mut cursor,
                n3,
                &mut self.o3l,
                16,
            )?;
            decode_plane(
                &mut self.pivco_dec,
                &mut self.tree,
                src,
                &mut cursor,
                n3,
                &mut self.o3m,
                16,
            )?;
            decode_plane(
                &mut self.pivco_dec,
                &mut self.tree,
                src,
                &mut cursor,
                n3,
                &mut self.o3h,
                16,
            )?;
            let t3 = if PROF { Some(Instant::now()) } else { None };

            let max_off = merge_offsets_neon(
                n_new,
                n1,
                n2,
                n3,
                &self.f1,
                &self.f2,
                &self.o1,
                &self.o2l,
                &self.o2h,
                &self.o3l,
                &self.o3m,
                &self.o3h,
                &mut self.neg_offs,
            )?;
            let t4 = if PROF { Some(Instant::now()) } else { None };

            if (max_off as usize) >= block_end && n_new > 0 {
                return Err("offset exceeds block_end");
            }
            let safe_no_check = (max_off as usize) <= init_pos && init_pos >= MIN_DIS;
            if PROF {
                if safe_no_check {
                    self.prof.blocks_nocheck += 1;
                } else {
                    self.prof.blocks_check += 1;
                }
            }
            match (has_litsub, safe_no_check) {
                (false, true) => exec_mode14_fast::<false, false>(
                    &self.cmds,
                    &self.lits,
                    lit_len,
                    &self.neg_offs,
                    n_new,
                    out,
                    block_start,
                    block_end,
                    init_pos,
                    max_off as usize,
                )?,
                (false, false) => exec_mode14_fast::<false, true>(
                    &self.cmds,
                    &self.lits,
                    lit_len,
                    &self.neg_offs,
                    n_new,
                    out,
                    block_start,
                    block_end,
                    init_pos,
                    max_off as usize,
                )?,
                (true, true) => exec_mode14_fast::<true, false>(
                    &self.cmds,
                    &self.lits,
                    lit_len,
                    &self.neg_offs,
                    n_new,
                    out,
                    block_start,
                    block_end,
                    init_pos,
                    max_off as usize,
                )?,
                (true, false) => exec_mode14_fast::<true, true>(
                    &self.cmds,
                    &self.lits,
                    lit_len,
                    &self.neg_offs,
                    n_new,
                    out,
                    block_start,
                    block_end,
                    init_pos,
                    max_off as usize,
                )?,
            }
            let t5 = if PROF { Some(Instant::now()) } else { None };

            if has_delta {
                undo_delta_stride_block(&mut out[block_start..block_end], &strides[..n_cells]);
            }
            if PROF {
                let t6 = Instant::now();
                self.prof.cmd_ns += (t1.unwrap() - t0.unwrap()).as_nanos() as u64;
                self.prof.lit_ns += (t2.unwrap() - t1.unwrap()).as_nanos() as u64;
                self.prof.off_ns += (t3.unwrap() - t2.unwrap()).as_nanos() as u64;
                self.prof.merge_ns += (t4.unwrap() - t3.unwrap()).as_nanos() as u64;
                self.prof.exec_ns += (t5.unwrap() - t4.unwrap()).as_nanos() as u64;
                self.prof.undo_ns += (t6 - t5.unwrap()).as_nanos() as u64;
            }

            block_start = block_end;
        }

        if cursor != src.len() {
            return Err("trailing garbage in stream");
        }
        Ok(raw_len)
    }
}

// ============================================================================
// Encoder Primitives: Hash, Match Extension, NEON Tag Row-Hash, Sequence Emitter
// ============================================================================

#[inline(always)]
fn read_u32_le(src: &[u8], pos: usize) -> u32 {
    unsafe {
        (src.as_ptr().add(pos) as *const u32)
            .read_unaligned()
            .to_le()
    }
}

#[inline(always)]
fn read_u64_le(src: &[u8], pos: usize) -> u64 {
    unsafe {
        (src.as_ptr().add(pos) as *const u64)
            .read_unaligned()
            .to_le()
    }
}

#[inline(always)]
fn hash3(v: u32) -> usize {
    ((v & 0x00FF_FFFF).wrapping_mul(0x1E35_A7BD) >> 18) as usize
}

#[inline(always)]
fn hash4(v: u32) -> u32 {
    v.wrapping_mul(0x9E37_79B1)
}

#[inline(always)]
fn hash6(src: &[u8], pos: usize) -> u32 {
    let v = read_u64_le(src, pos) & 0x0000_FFFF_FFFF_FFFF;
    (v.wrapping_mul(0xCF1B_BCDC_BBA5_A5A5) >> 47) as u32
}

#[inline(always)]
fn match_len(src: &[u8], mut a: usize, mut b: usize, end: usize) -> usize {
    let start = b;
    while b + 8 <= end {
        let diff = read_u64_le(src, a) ^ read_u64_le(src, b);
        if diff != 0 {
            return (b - start) + (diff.trailing_zeros() >> 3) as usize;
        }
        a += 8;
        b += 8;
    }
    while b < end && src[a] == src[b] {
        a += 1;
        b += 1;
    }
    b - start
}

/// 16-way NEON Tag Row-Hash + 6B long hash + 3B close hash (16K).
struct NeonRowHash {
    bucket_mask: usize,
    bucket_shift: u32,
    tags: Vec<[u8; 16]>,
    pos: Vec<[u32; 16]>,
    head: Vec<u8>,
    long_ht: Vec<u32>,
    long_mask: usize,
    ht3: Vec<u32>,
}

const EMPTY_POS: u32 = u32::MAX;

impl NeonRowHash {
    fn new(buckets: usize, long_buckets: usize) -> Self {
        assert!(buckets.is_power_of_two());
        assert!(long_buckets.is_power_of_two());
        let bits = buckets.trailing_zeros();
        Self {
            bucket_mask: buckets - 1,
            bucket_shift: 32 - bits,
            tags: vec![[0u8; 16]; buckets],
            pos: vec![[EMPTY_POS; 16]; buckets],
            head: vec![0u8; buckets],
            long_ht: vec![EMPTY_POS; long_buckets],
            long_mask: long_buckets - 1,
            ht3: vec![EMPTY_POS; 16384],
        }
    }

    fn reset(&mut self) {
        self.tags.fill([0u8; 16]);
        self.pos.fill([EMPTY_POS; 16]);
        self.head.fill(0);
        self.long_ht.fill(EMPTY_POS);
        self.ht3.fill(EMPTY_POS);
    }

    #[inline(always)]
    fn insert(&mut self, src: &[u8], p: usize, end: usize) {
        if p + 8 > end {
            return;
        }
        let v4 = read_u32_le(src, p);
        let h4 = hash4(v4);
        let b = ((h4 >> self.bucket_shift) as usize) & self.bucket_mask;
        let tag = (h4 >> 9) as u8;
        let slot = self.head[b] as usize;
        self.tags[b][slot] = tag;
        self.pos[b][slot] = p as u32;
        self.head[b] = ((slot + 1) & 15) as u8;

        let h6 = (hash6(src, p) as usize) & self.long_mask;
        self.long_ht[h6] = p as u32;

        let h3 = hash3(v4) & 16383;
        self.ht3[h3] = p as u32;
    }

    #[inline(always)]
    fn tag_mask(&self, b: usize, tag: u8) -> u16 {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use core::arch::aarch64::*;
            const BIT_WEIGHTS: [u8; 16] =
                [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
            let vtags = vld1q_u8(self.tags.get_unchecked(b).as_ptr());
            let vcmp = vceqq_u8(vtags, vdupq_n_u8(tag));
            let vw = vld1q_u8(BIT_WEIGHTS.as_ptr());
            let masked = vandq_u8(vcmp, vw);
            let lo = vaddv_u8(vget_low_u8(masked)) as u16;
            let hi = vaddv_u8(vget_high_u8(masked)) as u16;
            lo | (hi << 8)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut m = 0u16;
            let row = &self.tags[b];
            for i in 0..16 {
                if row[i] == tag {
                    m |= 1u16 << i;
                }
            }
            m
        }
    }
}

#[inline(always)]
fn offset_cost_8(off: usize) -> u32 {
    let v = off - MIN_DIS;
    if v < 256 {
        72
    } else if v < 65536 {
        let hi = v >> 8;
        let hi_bits = 32 - (hi as u32 | 1).leading_zeros();
        72 + hi_bits * 8
    } else {
        let hi = v >> 16;
        let hi_bits = 32 - (hi as u32 | 1).leading_zeros();
        144 + hi_bits * 8
    }
}

#[inline(always)]
fn match_score_8(ml: usize, off: usize, is_rep: bool) -> i32 {
    let gain = (ml as i32) * 52;
    let cost = if is_rep {
        44
    } else {
        48 + offset_cost_8(off) as i32
    };
    let split_pen = if ml > 32 {
        ((ml - 1) / 32) as i32 * 36
    } else {
        0
    };
    gain - cost - split_pen
}

struct SeqStreams {
    cmds: Vec<u8>,
    lits: Vec<u8>,
    lits_sub: Vec<u8>,
    f1: Vec<u8>,
    f2: Vec<u8>,
    o1: Vec<u8>,
    o2l: Vec<u8>,
    o2h: Vec<u8>,
    o3l: Vec<u8>,
    o3m: Vec<u8>,
    o3h: Vec<u8>,
    n_new: usize,
}

impl SeqStreams {
    fn new() -> Self {
        Self {
            cmds: Vec::with_capacity(64 * 1024),
            lits: Vec::with_capacity(256 * 1024),
            lits_sub: Vec::with_capacity(256 * 1024),
            f1: Vec::with_capacity(8192),
            f2: Vec::with_capacity(8192),
            o1: Vec::with_capacity(32 * 1024),
            o2l: Vec::with_capacity(32 * 1024),
            o2h: Vec::with_capacity(32 * 1024),
            o3l: Vec::with_capacity(16 * 1024),
            o3m: Vec::with_capacity(16 * 1024),
            o3h: Vec::with_capacity(16 * 1024),
            n_new: 0,
        }
    }

    fn clear(&mut self) {
        self.cmds.clear();
        self.lits.clear();
        self.lits_sub.clear();
        self.f1.clear();
        self.f2.clear();
        self.o1.clear();
        self.o2l.clear();
        self.o2h.clear();
        self.o3l.clear();
        self.o3m.clear();
        self.o3h.clear();
        self.n_new = 0;
    }

    #[inline(always)]
    fn push_offset(&mut self, off: usize) {
        debug_assert!(off >= MIN_DIS && off <= MAX_OFF_3B);
        let idx = self.n_new;
        self.n_new += 1;
        if (idx & 7) == 0 {
            self.f1.push(0);
            self.f2.push(0);
        }
        let v = off - MIN_DIS;
        if v < 256 {
            self.o1.push(v as u8);
        } else if v < 65536 {
            self.f1[idx >> 3] |= 1u8 << (idx & 7);
            self.o2l.push((v & 0xFF) as u8);
            self.o2h.push((v >> 8) as u8);
        } else {
            self.f1[idx >> 3] |= 1u8 << (idx & 7);
            self.f2[idx >> 3] |= 1u8 << (idx & 7);
            self.o3l.push((v & 0xFF) as u8);
            self.o3m.push(((v >> 8) & 0xFF) as u8);
            self.o3h.push(((v >> 16) & 0xFF) as u8);
        }
    }

    #[inline(always)]
    fn push_lits(&mut self, src: &[u8], start: usize, len: usize, r0: usize, can_litsub: bool) {
        self.lits.extend_from_slice(&src[start..start + len]);
        if can_litsub {
            let old_len = self.lits_sub.len();
            self.lits_sub.resize(old_len + len, 0);
            let dst = &mut self.lits_sub[old_len..old_len + len];
            let s_cur = &src[start..start + len];
            let s_ref = &src[start - r0..start - r0 + len];
            for k in 0..len {
                dst[k] = s_cur[k].wrapping_sub(s_ref[k]);
            }
        }
    }

    fn emit_lit_only(
        &mut self,
        src: &[u8],
        mut lit_pos: usize,
        mut ll: usize,
        r0: usize,
        can_litsub: bool,
    ) {
        while ll > 0 {
            let chunk = ll.min(15);
            self.push_lits(src, lit_pos, chunk, r0, can_litsub);
            self.cmds.push(CB.rep_code[chunk][0]);
            lit_pos += chunk;
            ll -= chunk;
        }
    }

    fn emit_seq(
        &mut self,
        src: &[u8],
        mut lit_pos: usize,
        mut ll: usize,
        mut ml: usize,
        off: usize,
        is_rep: bool,
        r0: &mut usize,
        can_litsub: bool,
    ) {
        let ml1 = if ml <= 32 {
            ml
        } else if ml == 33 {
            31
        } else {
            32
        };

        let target_table = if is_rep { &CB.rep_code } else { &CB.new_code };
        while ll > 15 || target_table[ll][ml1] == 0xFF {
            let chunk = if ll > 15 {
                15
            } else {
                let mut l_best = 0usize;
                for l_cand in (1..ll).rev() {
                    if target_table[l_cand][ml1] != 0xFF {
                        l_best = l_cand;
                        break;
                    }
                }
                ll - l_best
            };
            self.push_lits(src, lit_pos, chunk, *r0, can_litsub);
            self.cmds.push(CB.rep_code[chunk][0]);
            lit_pos += chunk;
            ll -= chunk;
        }

        if ll > 0 {
            self.push_lits(src, lit_pos, ll, *r0, can_litsub);
        }
        let code = target_table[ll][ml1];
        debug_assert_ne!(code, 0xFF);
        self.cmds.push(code);
        if !is_rep {
            self.push_offset(off);
            *r0 = off;
        }

        ml -= ml1;
        while ml > 0 {
            let mchunk = if ml <= 32 {
                ml
            } else if ml == 33 {
                31
            } else {
                32
            };
            let rep_c = CB.rep_code[0][mchunk];
            debug_assert_ne!(rep_c, 0xFF);
            self.cmds.push(rep_c);
            ml -= mchunk;
        }
    }
}

// ============================================================================
// Gear 1: Mode14-High (32K x 16-way NEON Tag Row-Hash + 6B + 3B + lazy2)
// ============================================================================

#[inline(always)]
fn find_best_match_high(
    ht: &NeonRowHash,
    src: &[u8],
    pos: usize,
    win_start: usize,
    end: usize,
    r0: usize,
) -> (usize, usize, bool, i32) {
    let mut best_ml = 0usize;
    let mut best_off = 0usize;
    let mut best_rep = false;
    let mut best_score = 0i32;

    // 1. Repcode r0 (ml >= 2)
    if pos >= win_start + r0 && r0 >= MIN_DIS && pos + 2 <= end {
        let ref_p = pos - r0;
        if src[ref_p] == src[pos] && src[ref_p + 1] == src[pos + 1] {
            let ml = 2 + match_len(src, ref_p + 2, pos + 2, end);
            let sc = match_score_8(ml, r0, true);
            if sc > best_score {
                best_ml = ml;
                best_off = r0;
                best_rep = true;
                best_score = sc;
                if ml >= 32 {
                    return (best_ml, best_off, best_rep, best_score);
                }
            }
        }
    }

    if pos + 8 > end {
        return (best_ml, best_off, best_rep, best_score);
    }

    let min_pos = win_start.max(pos.saturating_sub(WINDOW_SIZE.min(MAX_OFF_3B)));
    let cur4 = read_u32_le(src, pos);

    // 2. 6B long hash probe
    let h6 = (hash6(src, pos) as usize) & ht.long_mask;
    let lp_u32 = ht.long_ht[h6];
    if lp_u32 != EMPTY_POS {
        let lp = lp_u32 as usize;
        if lp >= min_pos && lp + MIN_DIS <= pos && read_u32_le(src, lp) == cur4 {
            let ml = 4 + match_len(src, lp + 4, pos + 4, end);
            let off = pos - lp;
            let is_rep = off == r0;
            let sc = match_score_8(ml, off, is_rep);
            if sc > best_score {
                best_ml = ml;
                best_off = off;
                best_rep = is_rep;
                best_score = sc;
                if ml >= 48 {
                    return (best_ml, best_off, best_rep, best_score);
                }
            }
        }
    }

    // 3. 32K x 16-way NEON Tag Row-Hash probe (newest-first, capped at 6 probes)
    let h4 = hash4(cur4);
    let b = ((h4 >> ht.bucket_shift) as usize) & ht.bucket_mask;
    let tag = (h4 >> 9) as u8;
    let raw_mask = ht.tag_mask(b, tag);
    if raw_mask != 0 {
        // Rotate mask so newest slot (`head - 1`) is bit 0 -> check closest offsets first!
        let head = ht.head[b] as u32;
        let rot = (16 - head) & 15;
        let mut mask = raw_mask.rotate_left(rot).reverse_bits();
        let row = &ht.pos[b];
        let mut probes = 0u32;
        while mask != 0 && probes < 10 {
            let tz = mask.trailing_zeros();
            mask &= mask - 1;
            let lane = ((head + 15 - tz) & 15) as usize;
            let cand_u32 = row[lane];
            if cand_u32 == EMPTY_POS {
                continue;
            }
            let cand = cand_u32 as usize;
            if cand < min_pos || cand + MIN_DIS > pos {
                continue;
            }
            probes += 1;
            if read_u32_le(src, cand) != cur4 {
                continue;
            }
            if best_ml >= 4
                && pos + best_ml <= end
                && src[cand + best_ml - 1] != src[pos + best_ml - 1]
            {
                if pos - cand >= best_off && !best_rep {
                    continue;
                }
            }
            let ml = 4 + match_len(src, cand + 4, pos + 4, end);
            let off = pos - cand;
            let is_rep = off == r0;
            let sc = match_score_8(ml, off, is_rep);
            if sc > best_score {
                best_ml = ml;
                best_off = off;
                best_rep = is_rep;
                best_score = sc;
                if ml >= 48 {
                    return (best_ml, best_off, best_rep, best_score);
                }
            }
        }
    }

    // 4. 3B close hash probe (only when no good match yet, 1-byte offset off < 288!)
    if best_ml < 4 {
        let h3 = hash3(cur4) & 16383;
        let c3_u32 = ht.ht3[h3];
        if c3_u32 != EMPTY_POS {
            let c3 = c3_u32 as usize;
            if c3 >= min_pos && c3 + MIN_DIS <= pos && (pos - c3) < MIN_DIS + 256 {
                if (read_u32_le(src, c3) & 0x00FF_FFFF) == (cur4 & 0x00FF_FFFF) {
                    let off = pos - c3;
                    let is_rep = off == r0;
                    let sc = match_score_8(3, off, is_rep);
                    if sc > best_score {
                        best_ml = 3;
                        best_off = off;
                        best_rep = is_rep;
                        best_score = sc;
                    }
                }
            }
        }
    }

    (best_ml, best_off, best_rep, best_score)
}

fn parse_block_high(
    ht: &mut NeonRowHash,
    src: &[u8],
    win_start: usize,
    init_pos: usize,
    block_end: usize,
    can_litsub: bool,
    seqs: &mut SeqStreams,
) {
    seqs.clear();
    let mut pos = init_pos;
    let mut anchor = init_pos;
    let mut r0 = MIN_DIS;

    while pos + 4 <= block_end {
        let (mut ml, mut off, mut is_rep, mut sc) =
            find_best_match_high(ht, src, pos, win_start, block_end, r0);
        ht.insert(src, pos, block_end);

        if ml == 0 || sc <= 0 {
            pos += 1;
            continue;
        }

        // Fast lazy2: check pos+1 if ml < 32, and pos+2 if ml < 20.
        if ml < 32 && pos + 5 <= block_end {
            let (ml1, off1, rep1, sc1) =
                find_best_match_high(ht, src, pos + 1, win_start, block_end, r0);
            if ml1 > 0 && sc1 > sc + 24 {
                ht.insert(src, pos + 1, block_end);
                pos += 1;
                ml = ml1;
                off = off1;
                is_rep = rep1;
                sc = sc1;

                if ml < 20 && pos + 5 <= block_end {
                    let (ml2, off2, rep2, sc2) =
                        find_best_match_high(ht, src, pos + 1, win_start, block_end, r0);
                    if ml2 > 0 && sc2 > sc + 24 {
                        ht.insert(src, pos + 1, block_end);
                        pos += 1;
                        ml = ml2;
                        off = off2;
                        is_rep = rep2;
                    }
                }
            }
        }

        let ll = pos - anchor;
        seqs.emit_seq(src, anchor, ll, ml, off, is_rep, &mut r0, can_litsub);

        let next_pos = pos + ml;
        // Balanced interior inserts: recover ratio while staying fast.
        if ml <= 12 {
            let mut p = pos + 1;
            while p < next_pos && p + 8 <= block_end {
                ht.insert(src, p, block_end);
                p += 1;
            }
        } else {
            let step = if ml >= 48 { 4 } else { 2 };
            let mut p = pos + 1;
            while p < next_pos && p + 8 <= block_end {
                ht.insert(src, p, block_end);
                p += step;
            }
        }
        pos = next_pos;
        anchor = next_pos;
    }

    if anchor < block_end {
        seqs.emit_lit_only(src, anchor, block_end - anchor, r0, can_litsub);
    }
}

// ============================================================================
// Gear 2: Mode14-Deep (16K x 16-way Row-Hash + 6B + 3B + Fast 1-Pass DP)
// ============================================================================

#[derive(Clone, Copy)]
struct DpNode {
    cost: u32,
    prev: u16,
    off: u32,
    r0: u32,
    is_rep: bool,
}

const DP_CHUNK: usize = 8192;
const DP_INF: u32 = u32::MAX / 2;

fn parse_block_deep(
    ht: &mut NeonRowHash,
    src: &[u8],
    win_start: usize,
    init_pos: usize,
    block_end: usize,
    can_litsub: bool,
    seqs: &mut SeqStreams,
    dp: &mut Vec<DpNode>,
) {
    seqs.clear();

    let counts = histogram(&src[init_pos..block_end]);
    let total = (block_end - init_pos).max(1) as f32;
    let mut lit_cost = [56u32; 256];
    for i in 0..256 {
        let c = counts[i].max(1) as f32;
        let bits = -(c / total).log2();
        lit_cost[i] = (bits * 8.0).clamp(8.0, 96.0) as u32;
    }

    let mut r0 = MIN_DIS;
    let mut chunk_start = init_pos;
    let mut path_buf: Vec<(usize, usize, usize, bool)> = Vec::with_capacity(2048);

    while chunk_start < block_end {
        let clen = (block_end - chunk_start).min(DP_CHUNK);
        let chunk_end = chunk_start + clen;
        dp.clear();
        dp.resize(
            clen + 1,
            DpNode {
                cost: DP_INF,
                prev: 0,
                off: 0,
                r0: MIN_DIS as u32,
                is_rep: false,
            },
        );
        dp[0].cost = 0;
        dp[0].r0 = r0 as u32;

        let mut pareto: [(usize, usize); 8] = [(0, 0); 8];

        let mut i = 0usize;
        while i < clen {
            let cur_cost = dp[i].cost;
            let cur_r0 = dp[i].r0 as usize;
            let pos = chunk_start + i;

            // 1. Literal transition i -> i + 1
            let l_cost = cur_cost + lit_cost[src[pos] as usize] + 4;
            if l_cost < dp[i + 1].cost {
                dp[i + 1] = DpNode {
                    cost: l_cost,
                    prev: i as u16,
                    off: 0,
                    r0: cur_r0 as u32,
                    is_rep: false,
                };
            }

            let rem = clen - i;

            // 2. Repcode r0 match (ml >= 2)
            let mut best_rep_ml = 0usize;
            if rem >= 2 && pos >= win_start + cur_r0 && cur_r0 >= MIN_DIS {
                let ref_p = pos - cur_r0;
                if src[ref_p] == src[pos] && src[ref_p + 1] == src[pos + 1] {
                    let ml = 2 + match_len(src, ref_p + 2, pos + 2, chunk_end);
                    best_rep_ml = ml;
                    let base_rep = cur_cost + 40;
                    let extra_chunks = if ml > 32 {
                        ((ml - 1) / 32) as u32 * 34
                    } else {
                        0
                    };
                    let c_full = base_rep + extra_chunks;
                    if c_full < dp[i + ml].cost {
                        dp[i + ml] = DpNode {
                            cost: c_full,
                            prev: i as u16,
                            off: cur_r0 as u32,
                            r0: cur_r0 as u32,
                            is_rep: true,
                        };
                    }
                    if ml > 32 && base_rep < dp[i + 32].cost {
                        dp[i + 32] = DpNode {
                            cost: base_rep,
                            prev: i as u16,
                            off: cur_r0 as u32,
                            r0: cur_r0 as u32,
                            is_rep: true,
                        };
                    }
                    if ml >= 4 && ml <= 32 {
                        let m1 = ml - 1;
                        if base_rep < dp[i + m1].cost {
                            dp[i + m1] = DpNode {
                                cost: base_rep,
                                prev: i as u16,
                                off: cur_r0 as u32,
                                r0: cur_r0 as u32,
                                is_rep: true,
                            };
                        }
                    }
                }
            }

            // Fast-forward on long rep matches (>= 64B) with sparse interior inserts
            if best_rep_ml >= 64 {
                let mut p = pos;
                let end_p = pos + best_rep_ml;
                while p < end_p && p + 8 <= block_end {
                    ht.insert(src, p, block_end);
                    p += 4;
                }
                i += best_rep_ml;
                continue;
            }

            // 3. New-offset matches from 16K x 16-way Row-Hash + 6B + 3B
            if rem >= 4 && pos + 8 <= block_end {
                let min_pos = win_start.max(pos.saturating_sub(WINDOW_SIZE.min(MAX_OFF_3B)));
                let cur4 = read_u32_le(src, pos);
                let mut n_par = 0usize;
                let mut max_ml = 3usize;
                let mut min_off_seen = usize::MAX;

                // 6B long hash
                let h6 = (hash6(src, pos) as usize) & ht.long_mask;
                let lp_u32 = ht.long_ht[h6];
                if lp_u32 != EMPTY_POS {
                    let lp = lp_u32 as usize;
                    if lp >= min_pos && lp + MIN_DIS <= pos && read_u32_le(src, lp) == cur4 {
                        let ml = 4 + match_len(src, lp + 4, pos + 4, chunk_end);
                        let off = pos - lp;
                        pareto[n_par] = (ml, off);
                        n_par += 1;
                        max_ml = ml;
                        min_off_seen = off;
                    }
                }

                // 16K x 16-way NEON Tag Row-Hash (newest-first, capped at 6 probes!)
                if max_ml < 48 {
                    let h4 = hash4(cur4);
                    let b = ((h4 >> ht.bucket_shift) as usize) & ht.bucket_mask;
                    let tag = (h4 >> 9) as u8;
                    let raw_mask = ht.tag_mask(b, tag);
                    if raw_mask != 0 {
                        let head = ht.head[b] as u32;
                        let rot = (16 - head) & 15;
                        let mut mask = raw_mask.rotate_left(rot).reverse_bits();
                        let row = &ht.pos[b];
                        let mut probes = 0u32;
                        while mask != 0 && probes < 6 && n_par < 8 {
                            let tz = mask.trailing_zeros();
                            mask &= mask - 1;
                            let lane = ((head + 15 - tz) & 15) as usize;
                            let cand_u32 = row[lane];
                            if cand_u32 == EMPTY_POS {
                                continue;
                            }
                            let cand = cand_u32 as usize;
                            if cand < min_pos || cand + MIN_DIS > pos {
                                continue;
                            }
                            probes += 1;
                            let off = pos - cand;
                            if read_u32_le(src, cand) != cur4 {
                                continue;
                            }
                            if off >= min_off_seen
                                && pos + max_ml < chunk_end
                                && src[cand + max_ml] != src[pos + max_ml]
                            {
                                continue;
                            }
                            let ml = 4 + match_len(src, cand + 4, pos + 4, chunk_end);
                            if ml > max_ml || off < min_off_seen {
                                pareto[n_par] = (ml, off);
                                n_par += 1;
                                if ml > max_ml {
                                    max_ml = ml;
                                }
                                if off < min_off_seen {
                                    min_off_seen = off;
                                }
                                if max_ml >= 48 {
                                    break;
                                }
                            }
                        }
                    }
                }

                // 3B close match (only when no 4B match found!)
                if n_par == 0 {
                    let h3 = hash3(cur4) & 16383;
                    let c3_u32 = ht.ht3[h3];
                    if c3_u32 != EMPTY_POS {
                        let c3 = c3_u32 as usize;
                        if c3 >= min_pos && c3 + MIN_DIS <= pos && (pos - c3) < MIN_DIS + 256 {
                            if (read_u32_le(src, c3) & 0x00FF_FFFF) == (cur4 & 0x00FF_FFFF) {
                                pareto[n_par] = (3, pos - c3);
                                n_par += 1;
                            }
                        }
                    }
                }

                ht.insert(src, pos, block_end);

                // Relax DP edges
                let mut best_k = 0usize;
                let mut best_k_ml = 0usize;
                for k in 0..n_par {
                    let (ml, off) = pareto[k];
                    if ml > best_k_ml {
                        best_k_ml = ml;
                        best_k = k;
                    }
                    let is_rep = off == cur_r0;
                    let base_c = if is_rep {
                        cur_cost + 40
                    } else {
                        cur_cost + 48 + offset_cost_8(off)
                    };
                    let extra = if ml > 32 {
                        ((ml - 1) / 32) as u32 * 34
                    } else {
                        0
                    };
                    let c_full = base_c + extra;
                    if c_full < dp[i + ml].cost {
                        dp[i + ml] = DpNode {
                            cost: c_full,
                            prev: i as u16,
                            off: off as u32,
                            r0: off as u32,
                            is_rep,
                        };
                    }
                    if ml > 32 && base_c < dp[i + 32].cost {
                        dp[i + 32] = DpNode {
                            cost: base_c,
                            prev: i as u16,
                            off: off as u32,
                            r0: off as u32,
                            is_rep,
                        };
                    }
                }
                if best_k_ml >= 5 && best_k_ml <= 32 {
                    let (ml, off) = pareto[best_k];
                    let is_rep = off == cur_r0;
                    let base_c = if is_rep {
                        cur_cost + 40
                    } else {
                        cur_cost + 48 + offset_cost_8(off)
                    };
                    let m1 = ml - 1;
                    if base_c < dp[i + m1].cost {
                        dp[i + m1] = DpNode {
                            cost: base_c,
                            prev: i as u16,
                            off: off as u32,
                            r0: off as u32,
                            is_rep,
                        };
                    }
                }

                // Fast-forward on long matches (>= 64B) with sparse interior inserts
                if max_ml >= 64 {
                    let mut p = pos + 1;
                    let end_p = pos + max_ml;
                    while p < end_p && p + 8 <= block_end {
                        ht.insert(src, p, block_end);
                        p += 4;
                    }
                    i += max_ml;
                    continue;
                }
            } else {
                ht.insert(src, pos, block_end);
            }

            i += 1;
        }

        // Backtrack optimal path.
        path_buf.clear();
        let mut cur = clen;
        while cur > 0 {
            let node = dp[cur];
            let prev = node.prev as usize;
            if node.off != 0 {
                path_buf.push((
                    chunk_start + prev,
                    cur - prev,
                    node.off as usize,
                    node.is_rep,
                ));
            }
            cur = prev;
        }
        path_buf.reverse();

        let mut anchor = chunk_start;
        for &(mpos, ml, off, is_rep) in &path_buf {
            let ll = mpos - anchor;
            let actual_rep = is_rep && (off == r0);
            seqs.emit_seq(src, anchor, ll, ml, off, actual_rep, &mut r0, can_litsub);
            anchor = mpos + ml;
        }
        if anchor < chunk_start + clen {
            seqs.emit_lit_only(src, anchor, (chunk_start + clen) - anchor, r0, can_litsub);
        }

        chunk_start += clen;
    }
}

// ============================================================================
// Top-Level Mode14 Encoder
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode14Gear {
    High,
    Deep,
}

impl Mode14Gear {
    fn name(self) -> &'static str {
        match self {
            Self::High => "Mode14-High",
            Self::Deep => "Mode14-Deep",
        }
    }
}

struct Mode14Encoder {
    gear: Mode14Gear,
    ht: NeonRowHash,
    pivco_enc: ByteEncoder,
    seqs: SeqStreams,
    filtered_buf: Vec<u8>,
    plane_scratch: Vec<u8>,
    tmp_chunk: Vec<u8>,
    block_scratch: Vec<u8>,
    dp: Vec<DpNode>,
}

impl Mode14Encoder {
    fn new(gear: Mode14Gear) -> Self {
        let ht = match gear {
            Mode14Gear::High => NeonRowHash::new(32768, 65536),
            Mode14Gear::Deep => NeonRowHash::new(16384, 131072),
        };
        Self {
            gear,
            ht,
            pivco_enc: ByteEncoder::new(),
            seqs: SeqStreams::new(),
            filtered_buf: vec![0u8; BLOCK_SIZE],
            plane_scratch: Vec::with_capacity(256 * 1024),
            tmp_chunk: Vec::with_capacity(PIVCO_CHUNK + 4096),
            block_scratch: Vec::with_capacity(256 * 1024 + 4096),
            dp: Vec::with_capacity(DP_CHUNK + 1),
        }
    }

    fn compress_into(&mut self, src: &[u8], out: &mut Vec<u8>) {
        out.clear();
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&(src.len() as u64).to_le_bytes());

        self.ht.reset();
        let deep = self.gear == Mode14Gear::Deep;
        let effort = if deep {
            JointEffort::Auto
        } else {
            JointEffort::Plain
        };

        let mut block_start = 0usize;
        while block_start < src.len() {
            let block_len = (src.len() - block_start).min(BLOCK_SIZE);
            let block_end = block_start + block_len;
            let raw_block = &src[block_start..block_end];

            // 1. Detect per-cell (4 KiB) adaptive delta stride.
            let n_cells = block_len.div_ceil(CELL_SIZE);
            let mut strides = [0u8; MAX_CELLS];
            let mut any_stride = false;
            for c in 0..n_cells {
                let c_lo = c * CELL_SIZE;
                let c_hi = (c_lo + CELL_SIZE).min(block_len);
                let s = detect_cell_stride(&raw_block[c_lo..c_hi], deep);
                strides[c] = s;
                if s != 0 {
                    any_stride = true;
                }
            }

            // 2. Prepare LZ source slice.
            let (lz_src, win_start, b_start, b_end) = if any_stride {
                apply_delta_stride_block(
                    raw_block,
                    &mut self.filtered_buf[..block_len],
                    &strides[..n_cells],
                );
                self.ht.reset();
                (&self.filtered_buf[..block_len], 0usize, 0usize, block_len)
            } else {
                (src, 0usize, block_start, block_end)
            };

            let need_preamble = b_start == 0 && block_len >= MIN_DIS;
            let init_pos = if need_preamble {
                b_start + MIN_DIS
            } else {
                b_start
            };
            let can_litsub = init_pos >= win_start + MIN_DIS;

            if need_preamble {
                for p in b_start..init_pos {
                    self.ht.insert(lz_src, p, b_end);
                }
            }

            // 3. Run LZ matchfinder + parser.
            match self.gear {
                Mode14Gear::High => parse_block_high(
                    &mut self.ht,
                    lz_src,
                    win_start,
                    init_pos,
                    b_end,
                    can_litsub,
                    &mut self.seqs,
                ),
                Mode14Gear::Deep => parse_block_deep(
                    &mut self.ht,
                    lz_src,
                    win_start,
                    init_pos,
                    b_end,
                    can_litsub,
                    &mut self.seqs,
                    &mut self.dp,
                ),
            }

            // 4. Decide `litsub`: require >= 0.15 bits/lit gain.
            let use_litsub = if can_litsub && self.seqs.lits.len() >= 128 {
                let h_raw = histogram(&self.seqs.lits);
                let h_sub = histogram(&self.seqs.lits_sub);
                let mut h_r32 = [0u32; 256];
                let mut h_s32 = [0u32; 256];
                for i in 0..256 {
                    h_r32[i] = h_raw[i] as u32;
                    h_s32[i] = h_sub[i] as u32;
                }
                let raw_b = approx_entropy_bits(&h_r32, self.seqs.lits.len());
                let sub_b = approx_entropy_bits(&h_s32, self.seqs.lits_sub.len());
                sub_b + 0.15 * (self.seqs.lits.len() as f32) < raw_b
            } else {
                false
            };

            // 5. Encode block header + PIVCO planes into `block_scratch`.
            self.block_scratch.clear();
            let mut flags = 0u8;
            if use_litsub {
                flags |= FLAG_LITSUB;
            }
            if any_stride {
                flags |= FLAG_DELTA_STRIDE;
            }
            if need_preamble {
                flags |= FLAG_PREAMBLE32;
            }
            self.block_scratch.push(flags);

            if any_stride {
                self.block_scratch.extend_from_slice(&strides[..n_cells]);
            }
            if need_preamble {
                self.block_scratch
                    .extend_from_slice(&lz_src[b_start..init_pos]);
            }

            let n_cmd = self.seqs.cmds.len() as u32;
            let lit_len = self.seqs.lits.len() as u32;
            let n1 = self.seqs.o1.len() as u32;
            let n2 = self.seqs.o2l.len() as u32;
            let n3 = self.seqs.o3l.len() as u32;
            self.block_scratch.extend_from_slice(&n_cmd.to_le_bytes());
            self.block_scratch.extend_from_slice(&lit_len.to_le_bytes());
            self.block_scratch.extend_from_slice(&n1.to_le_bytes());
            self.block_scratch.extend_from_slice(&n2.to_le_bytes());
            self.block_scratch.extend_from_slice(&n3.to_le_bytes());

            let lit_slice = if use_litsub {
                &self.seqs.lits_sub
            } else {
                &self.seqs.lits
            };

            // PH on broad planes (lit, o1, o2l, o3l, o3m) for peak decode speed;
            // Adaptive PHA (only triggers when max_cnt*3 >= n) on cmd, f1, f2, o2h, o3h!
            encode_plane(
                &mut self.pivco_enc,
                &self.seqs.cmds,
                true,
                10,
                effort,
                &mut self.plane_scratch,
                &mut self.tmp_chunk,
                &mut self.block_scratch,
            );
            encode_plane(
                &mut self.pivco_enc,
                lit_slice,
                false,
                10,
                effort,
                &mut self.plane_scratch,
                &mut self.tmp_chunk,
                &mut self.block_scratch,
            );
            if n2 > 0 || n3 > 0 {
                encode_plane(
                    &mut self.pivco_enc,
                    &self.seqs.f1,
                    true,
                    10,
                    effort,
                    &mut self.plane_scratch,
                    &mut self.tmp_chunk,
                    &mut self.block_scratch,
                );
            }
            if n3 > 0 {
                encode_plane(
                    &mut self.pivco_enc,
                    &self.seqs.f2,
                    true,
                    10,
                    effort,
                    &mut self.plane_scratch,
                    &mut self.tmp_chunk,
                    &mut self.block_scratch,
                );
            }
            encode_plane(
                &mut self.pivco_enc,
                &self.seqs.o1,
                false,
                10,
                effort,
                &mut self.plane_scratch,
                &mut self.tmp_chunk,
                &mut self.block_scratch,
            );
            encode_plane(
                &mut self.pivco_enc,
                &self.seqs.o2l,
                false,
                9,
                effort,
                &mut self.plane_scratch,
                &mut self.tmp_chunk,
                &mut self.block_scratch,
            );
            encode_plane(
                &mut self.pivco_enc,
                &self.seqs.o2h,
                true,
                10,
                effort,
                &mut self.plane_scratch,
                &mut self.tmp_chunk,
                &mut self.block_scratch,
            );
            encode_plane(
                &mut self.pivco_enc,
                &self.seqs.o3l,
                false,
                9,
                effort,
                &mut self.plane_scratch,
                &mut self.tmp_chunk,
                &mut self.block_scratch,
            );
            encode_plane(
                &mut self.pivco_enc,
                &self.seqs.o3m,
                false,
                9,
                effort,
                &mut self.plane_scratch,
                &mut self.tmp_chunk,
                &mut self.block_scratch,
            );
            encode_plane(
                &mut self.pivco_enc,
                &self.seqs.o3h,
                true,
                10,
                effort,
                &mut self.plane_scratch,
                &mut self.tmp_chunk,
                &mut self.block_scratch,
            );

            if self.block_scratch.len() < 1 + block_len {
                out.extend_from_slice(&self.block_scratch);
            } else {
                out.push(FLAG_RAW_BLOCK);
                out.extend_from_slice(raw_block);
            }

            if any_stride {
                self.ht.reset();
            }
            block_start = block_end;
        }
    }
}

// ============================================================================
// Verification (0xA5 poison + 64B trailing sentinel) & Benchmark Harness
// ============================================================================

fn verify_roundtrip(
    label: &str,
    data: &[u8],
    enc: &mut Mode14Encoder,
    dec: &mut Mode14Decoder,
) -> (usize, f64, f64) {
    let mut comp = Vec::with_capacity(data.len() + 4096);
    enc.compress_into(data, &mut comp);

    let sentinel_len = 64usize;
    let mut out_full = vec![0xA5u8; data.len() + sentinel_len];
    let n = dec
        .decompress_into_profiled(&comp, &mut out_full[..data.len()])
        .unwrap_or_else(|e| panic!("{} ({}) decompress failed: {e}", enc.gear.name(), label));
    assert_eq!(n, data.len(), "decoded len mismatch on {label}");
    assert_eq!(
        &out_full[..data.len()],
        data,
        "bit-exact mismatch on {label} ({})",
        enc.gear.name()
    );
    assert!(
        out_full[data.len()..].iter().all(|&b| b == 0xA5),
        "POISON VIOLATION: wrote past raw_len on {label} ({})",
        enc.gear.name()
    );

    let target_dur = Duration::from_millis(150);

    let mut enc_best = Duration::MAX;
    let mut enc_total = Duration::ZERO;
    let mut enc_iters = 0u32;
    while enc_iters < 3 || enc_total < target_dur {
        let t0 = Instant::now();
        enc.compress_into(black_box(data), &mut comp);
        let dt = t0.elapsed();
        enc_best = enc_best.min(dt);
        enc_total += dt;
        enc_iters += 1;
        if enc_iters >= 20 {
            break;
        }
    }

    let mut dec_best = Duration::MAX;
    let mut dec_total = Duration::ZERO;
    let mut dec_iters = 0u32;
    while dec_iters < 5 || dec_total < target_dur {
        let t0 = Instant::now();
        let got = dec
            .decompress_into(black_box(&comp), &mut out_full[..data.len()])
            .unwrap();
        black_box(got);
        let dt = t0.elapsed();
        dec_best = dec_best.min(dt);
        dec_total += dt;
        dec_iters += 1;
        if dec_iters >= 200 {
            break;
        }
    }

    let mb = data.len() as f64 / 1_000_000.0;
    let enc_mbs = mb / enc_best.as_secs_f64();
    let dec_mbs = mb / dec_best.as_secs_f64();
    (comp.len(), enc_mbs, dec_mbs)
}

fn synthetic_fp32(n_floats: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n_floats * 4);
    for i in 0..n_floats {
        let v = (i as f32 * 0.001).sin() * 100.0 + (i as f32 * 0.01);
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();

    {
        let mut enc_h = Mode14Encoder::new(Mode14Gear::High);
        let mut enc_d = Mode14Encoder::new(Mode14Gear::Deep);
        let mut dec = Mode14Decoder::new();

        let zeros = vec![0u8; 512 * 1024];
        let fp32 = synthetic_fp32(256 * 1024);
        let tiny = b"hello mode14 world!".to_vec();
        let exact32 = (0u8..32).collect::<Vec<u8>>();
        let exact256k = (0..BLOCK_SIZE)
            .map(|i| ((i * 7 + (i >> 8)) & 0xFF) as u8)
            .collect::<Vec<u8>>();

        for (name, buf) in [
            ("tiny(19B)", &tiny),
            ("exact32(32B)", &exact32),
            ("exact256k", &exact256k),
            ("zeros(512KiB)", &zeros),
            ("synth_fp32(1MiB)", &fp32),
        ] {
            let (ch, eh, dh) = verify_roundtrip(name, buf, &mut enc_h, &mut dec);
            let (cd, ed, dd) = verify_roundtrip(name, buf, &mut enc_d, &mut dec);
            println!(
                "[VERIFY OK] {:<18} | High: {:>7.2}x {:>6.0}/{:>6.0} MB/s | Deep: {:>7.2}x {:>6.0}/{:>6.0} MB/s",
                name,
                buf.len() as f64 / ch as f64,
                eh,
                dh,
                buf.len() as f64 / cd as f64,
                ed,
                dd,
            );
        }
    }

    let files: Vec<String> = if args.is_empty() {
        vec![
            "/tmp/corpora/calgary.all".to_string(),
            "/tmp/corpora/enwik8/enwik8_25mb".to_string(),
            "/tmp/corpora/logs_mix.all".to_string(),
            "/tmp/corpora/smollm2_bf16.safetensors".to_string(),
        ]
    } else {
        args
    };

    let mut inputs: Vec<(String, Vec<u8>)> = Vec::new();
    for path_str in &files {
        let p = Path::new(path_str);
        if !p.exists() {
            eprintln!("Skipping missing file: {path_str}");
            continue;
        }
        let data = fs::read(p).expect("read input");
        let name = p
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path_str.clone());
        inputs.push((name, data));
    }

    if inputs.is_empty() {
        return;
    }

    for gear in [Mode14Gear::High, Mode14Gear::Deep] {
        let mut enc = Mode14Encoder::new(gear);
        let mut dec = Mode14Decoder::new();

        println!("\n=== {} ===", gear.name());
        println!(
            "{:<28} {:>10} {:>10} {:>8} {:>10} {:>10}",
            "File", "Raw B", "Comp B", "Ratio", "Enc MB/s", "Dec MB/s"
        );
        println!("{}", "-".repeat(82));

        let mut total_raw = 0u64;
        let mut total_comp = 0u64;
        let mut log_ratio = 0.0f64;
        let mut log_enc = 0.0f64;
        let mut log_dec = 0.0f64;
        let mut weighted_enc_time = 0.0f64;
        let mut weighted_dec_time = 0.0f64;

        for (name, data) in &inputs {
            let (comp_len, enc_mbs, dec_mbs) = verify_roundtrip(name, data, &mut enc, &mut dec);
            let ratio = data.len() as f64 / comp_len as f64;
            let p = dec.prof;
            let tot =
                (p.cmd_ns + p.lit_ns + p.off_ns + p.merge_ns + p.exec_ns + p.undo_ns).max(1) as f64;
            println!(
                "{:<28} {:>10} {:>10} {:>7.3}x {:>10.1} {:>10.1}  [cmd:{:>2.0}% lit:{:>2.0}% off:{:>2.0}% mrg:{:>2.0}% lz:{:>2.0}% dl:{:>2.0}% nc:{}/{}]",
                name,
                data.len(),
                comp_len,
                ratio,
                enc_mbs,
                dec_mbs,
                100.0 * p.cmd_ns as f64 / tot,
                100.0 * p.lit_ns as f64 / tot,
                100.0 * p.off_ns as f64 / tot,
                100.0 * p.merge_ns as f64 / tot,
                100.0 * p.exec_ns as f64 / tot,
                100.0 * p.undo_ns as f64 / tot,
                p.blocks_nocheck,
                p.blocks_nocheck + p.blocks_check,
            );

            total_raw += data.len() as u64;
            total_comp += comp_len as u64;
            log_ratio += ratio.ln();
            log_enc += enc_mbs.ln();
            log_dec += dec_mbs.ln();
            weighted_enc_time += (data.len() as f64 / 1_000_000.0) / enc_mbs;
            weighted_dec_time += (data.len() as f64 / 1_000_000.0) / dec_mbs;
        }

        let n = inputs.len() as f64;
        let gm_ratio = (log_ratio / n).exp();
        let gm_enc = (log_enc / n).exp();
        let gm_dec = (log_dec / n).exp();

        let bp_ratio = total_raw as f64 / total_comp as f64;
        let bp_enc = (total_raw as f64 / 1_000_000.0) / weighted_enc_time;
        let bp_dec = (total_raw as f64 / 1_000_000.0) / weighted_dec_time;

        println!("{}", "-".repeat(82));
        println!(
            "{:<28} {:>10} {:>10} {:>7.3}x {:>10.1} {:>10.1}",
            format!("GM({})", inputs.len()),
            "-",
            "-",
            gm_ratio,
            gm_enc,
            gm_dec
        );
        println!(
            "{:<28} {:>10} {:>10} {:>7.3}x {:>10.1} {:>10.1}",
            "Byte-Pooled", total_raw, total_comp, bp_ratio, bp_enc, bp_dec
        );
    }
}
