// SPDX-License-Identifier: Apache-2.0

//! Reversible block pre-filters (`T2d`, `E8/E9` BCJ, stride transpose, and stride-2 lane split).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::inline_always,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use pivco::ByteOptions;
use pivco::MAX_BYTE_BLOCK_SIZE;

use crate::error::{Result, lz_ensure, lz_ensure_eq, lz_err};
use crate::workspace::{Decoder, Encoder, Level, approx_entropy_bytes};

/// Reversible block pre-filter applied before LZ compression and undone after decoding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Prefilter {
    /// Identity (no pre-filter).
    #[default]
    None,
    /// Stride-2 byte transpose + wrapping `u8` delta (16-bit sensor/medical/audio data).
    T2d,
    /// Bijective x86 `E8`/`E9` (`CALL`/`JMP rel32 -> abs32`) BCJ transform.
    E8E9,
    /// Column-major byte transpose for fixed-width `stride`-byte binary records
    /// (typically `4`, `8`, `16`, or `28`; falls back gracefully to identity when
    /// `block.len() < stride` or `stride <= 1`).
    TransposeStride(usize),
}

impl Prefilter {
    /// Fast `< 1.2 µs` heuristic probe selecting a reversible pre-filter for `block`.
    #[must_use]
    pub fn detect(block: &[u8]) -> Self {
        let lit_qbits = estimate_lit_quarter_bits(block);
        match detect_pvlz_block_filter(block, lit_qbits, true) {
            0 => Self::None,
            1 => Self::T2d,
            2 => Self::E8E9,
            s => Self::TransposeStride(usize::from(s)),
        }
    }

    /// Applies this pre-filter to `src`, writing the transformed bytes into `dst`.
    ///
    /// Clears `dst` before writing so repeated calls reuse its capacity with zero heap
    /// allocations after warmup.
    pub fn apply_into(self, src: &[u8], dst: &mut Vec<u8>) {
        match self {
            Self::None => {
                dst.clear();
                dst.extend_from_slice(src);
            }
            Self::T2d => apply_pvlz_block_filter(src, 0, 1, dst),
            Self::E8E9 => apply_pvlz_block_filter(src, 0, 2, dst),
            Self::TransposeStride(s) => apply_transpose_stride(src, s, dst),
        }
    }

    /// Undoes this pre-filter in place on `buf`, using `scratch` only when needed.
    ///
    /// - [`Prefilter::None`] — no-op.
    /// - [`Prefilter::E8E9`] — strictly in-place via NEON-accelerated `undo_e8e9_in_place`.
    /// - [`Prefilter::T2d`] / [`Prefilter::TransposeStride`] — reuses `scratch` with zero heap
    ///   allocations after warmup.
    pub fn undo_in_place(self, buf: &mut [u8], scratch: &mut Vec<u8>) {
        match self {
            Self::None => {}
            Self::E8E9 => undo_e8e9_in_place(buf, 0),
            Self::T2d => {
                scratch.clear();
                scratch.extend_from_slice(buf);
                let _ = undo_pvlz_block_filter(scratch, 0, 1, buf);
            }
            Self::TransposeStride(s) => {
                if s <= 1 || buf.len() < s {
                    return;
                }
                scratch.clear();
                scratch.extend_from_slice(buf);
                undo_transpose_stride(scratch, s, buf);
            }
        }
    }
}

/// Fast approximate literal entropy in quarter-bits per byte (`8..=32`, i.e. `2.0..=8.0` bits/byte).
pub(crate) fn estimate_lit_quarter_bits(block: &[u8]) -> isize {
    let mut counts = [0u32; 256];
    let mut total = 0u32;
    if block.len() <= 4_096 {
        for &b in block {
            counts[usize::from(b)] += 1;
        }
        total = block.len() as u32;
    } else {
        let step = (block.len() / 1_024).max(1);
        let mut k = 0usize;
        while k < block.len() {
            counts[usize::from(block[k])] += 1;
            total += 1;
            k += step;
        }
    }
    if total < 64 {
        return 24;
    }
    let total_log_q = (total.ilog2() as isize) * 4
        + (((u64::from(total) << 2) >> total.ilog2()).saturating_sub(4) as isize);
    let mut weighted_qbits = 0i64;
    for &c in &counts {
        if c > 0 {
            let lg = c.ilog2();
            let c_log_q =
                (lg as isize) * 4 + (((u64::from(c) << 2) >> lg).saturating_sub(4) as isize);
            let sym_qbits = (total_log_q - c_log_q).clamp(4, 40);
            weighted_qbits += i64::from(c) * (sym_qbits as i64);
        }
    }
    ((weighted_qbits / i64::from(total)) as isize).clamp(8, 32)
}

// ============================================================================
// Meta OpenZL / 7z Reversible `128 KiB` Block Pre-Filters (`T2d`, `E8E9`, `T_N`)
// ============================================================================

/// Fast `< 1.2 µs` sample probe on `block` returning an optional filter code:
/// - `1`: `T2d` (`stride = 2` byte-transpose + `u8` delta; crushes 16-bit medical/sensor images)
/// - `2`: `E8E9` (`x86 CALL/JMP rel32 -> abs32` bijective BCJ transform)
/// - `4 | 8 | 16 | 28`: `TransposeStride(S)` for fixed-width binary record tables (`sao`, etc.)
pub(crate) fn detect_pvlz_block_filter(
    block: &[u8],
    lit_qbits: isize,
    include_binary_filters: bool,
) -> u8 {
    if block.len() < 4_096 {
        return 0;
    }
    let s_off = (block.len() / 8).min(block.len() - 2_048);
    let sample = &block[s_off..s_off + 2_048];

    // Pre-filters (`T2d` 16-bit medical/audio, `E8/E9` x86 code, `TransposeStride` binary structs)
    // apply strictly to binary data; reject pure printable ASCII text/JSON/URL/UUID blocks in O(sample)!
    let mut non_ascii = 0u32;
    for &b in sample {
        if !(b.is_ascii_graphic() || b == b' ' || b == b'\n' || b == b'\r' || b == b'\t') {
            non_ascii += 1;
        }
    }
    if non_ascii < 256 {
        return 0;
    }

    // 1. Check `T2d` (`stride = 2` transpose + delta) via lag-1 vs lag-2 `|diff|` sum:
    let mut diff1 = 0u32;
    let mut diff2 = 0u32;
    for i in 2..sample.len() {
        diff1 += u32::from(sample[i].abs_diff(sample[i - 1]));
        diff2 += u32::from(sample[i].abs_diff(sample[i - 2]));
    }
    if diff1 > 4_096 && diff2.saturating_mul(100) < diff1.saturating_mul(66) {
        return 1;
    }
    if !include_binary_filters {
        return 0;
    }

    // 2. Check `x86 E8/E9` `CALL`/`JMP rel32` density (`hi in {0x00, 0xFF}`):
    let mut e8_hits = 0u32;
    let mut i = 0usize;
    while i + 5 <= sample.len() {
        let b = sample[i];
        if b == 0xE8 || b == 0xE9 {
            let hi = sample[i + 4];
            if hi == 0x00 || hi == 0xFF {
                e8_hits += 1;
                i += 5;
                continue;
            }
        }
        i += 1;
    }
    if e8_hits >= 14 {
        return 2;
    }

    // 3. On high-entropy binary blocks (`lit_qbits >= 26`), check fixed-record stride correlation:
    if lit_qbits >= 26 {
        let mut eq1 = 0u32;
        for k in 28..sample.len() {
            if sample[k].abs_diff(sample[k - 1]) <= 1 {
                eq1 += 1;
            }
        }
        let mut best_s = 0u8;
        let mut best_eq = eq1.saturating_mul(5) / 2 + 128;
        for s in [28usize, 8, 4, 16] {
            let mut eq_s = 0u32;
            for k in 28..sample.len() {
                if sample[k].abs_diff(sample[k - s]) <= 1 {
                    eq_s += 1;
                }
            }
            if eq_s > best_eq {
                best_eq = eq_s;
                best_s = s as u8;
            }
        }
        if best_s != 0 {
            return best_s;
        }
    }
    0
}

pub(crate) fn apply_pvlz_block_filter(src: &[u8], abs_offset: usize, fid: u8, dst: &mut Vec<u8>) {
    let n = src.len();
    dst.clear();
    dst.resize(n, 0);
    match fid {
        1 => {
            let m2 = (n / 2) * 2;
            let half = m2 / 2;
            let mut k = 0usize;
            let mut p0 = 0u8;
            let mut p1 = 0u8;
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            if half >= 16 {
                use core::arch::aarch64::vdupq_n_u8;
                use core::arch::aarch64::vextq_u8;
                use core::arch::aarch64::vgetq_lane_u8;
                use core::arch::aarch64::vld2q_u8;
                use core::arch::aarch64::vst1q_u8;
                use core::arch::aarch64::vsubq_u8;
                let sp = src.as_ptr();
                let d0 = dst.as_mut_ptr();
                let d1 = unsafe { dst.as_mut_ptr().add(half) };
                let (mut prev0, mut prev1) = unsafe { (vdupq_n_u8(0), vdupq_n_u8(0)) };
                while k + 16 <= half {
                    unsafe {
                        let pair = vld2q_u8(sp.add(k * 2));
                        let s0 = vextq_u8::<15>(prev0, pair.0);
                        let s1 = vextq_u8::<15>(prev1, pair.1);
                        vst1q_u8(d0.add(k), vsubq_u8(pair.0, s0));
                        vst1q_u8(d1.add(k), vsubq_u8(pair.1, s1));
                        prev0 = pair.0;
                        prev1 = pair.1;
                        p0 = vgetq_lane_u8::<15>(pair.0);
                        p1 = vgetq_lane_u8::<15>(pair.1);
                    }
                    k += 16;
                }
            }
            while k < half {
                let b0 = src[k * 2];
                let b1 = src[k * 2 + 1];
                dst[k] = b0.wrapping_sub(p0);
                dst[half + k] = b1.wrapping_sub(p1);
                p0 = b0;
                p1 = b1;
                k += 1;
            }
            if m2 < n {
                dst[m2] = src[m2];
            }
        }
        2 => {
            dst.copy_from_slice(src);
            let mut i = 0usize;
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            {
                use core::arch::aarch64::vandq_u8;
                use core::arch::aarch64::vceqq_u8;
                use core::arch::aarch64::vdupq_n_u8;
                use core::arch::aarch64::vld1q_u8;
                use core::arch::aarch64::vmaxvq_u8;
                let dp = dst.as_mut_ptr();
                let (mask_fe, tag_e8) = unsafe { (vdupq_n_u8(0xFE), vdupq_n_u8(0xE8)) };
                while i + 20 <= n {
                    let has_call_jmp = unsafe {
                        let v = vld1q_u8(dp.add(i));
                        vmaxvq_u8(vceqq_u8(vandq_u8(v, mask_fe), tag_e8)) != 0
                    };
                    if !has_call_jmp {
                        i += 16;
                        continue;
                    }
                    let stop = i + 16;
                    while i < stop {
                        let op = dst[i];
                        if op == 0xE8 || op == 0xE9 {
                            let v = u32::from_le_bytes([
                                dst[i + 1],
                                dst[i + 2],
                                dst[i + 3],
                                dst[i + 4],
                            ]);
                            let u = v.wrapping_add(0x0100_0000);
                            if u < 0x0200_0000 {
                                let addr = ((abs_offset + i) as u32) & 0x00FF_FFFF;
                                let u_enc = u.wrapping_add(addr) & 0x01FF_FFFF;
                                let v_enc = u_enc.wrapping_sub(0x0100_0000);
                                dst[i + 1..i + 5].copy_from_slice(&v_enc.to_le_bytes());
                            }
                            i += 5;
                            continue;
                        }
                        i += 1;
                    }
                }
            }
            while i + 5 <= n {
                let op = dst[i];
                if op == 0xE8 || op == 0xE9 {
                    let v = u32::from_le_bytes([dst[i + 1], dst[i + 2], dst[i + 3], dst[i + 4]]);
                    let u = v.wrapping_add(0x0100_0000);
                    if u < 0x0200_0000 {
                        let addr = ((abs_offset + i) as u32) & 0x00FF_FFFF;
                        let u_enc = u.wrapping_add(addr) & 0x01FF_FFFF;
                        let v_enc = u_enc.wrapping_sub(0x0100_0000);
                        dst[i + 1..i + 5].copy_from_slice(&v_enc.to_le_bytes());
                    }
                    i += 5;
                    continue;
                }
                i += 1;
            }
        }
        s if s == 4 || s == 8 || s == 16 || s == 28 => {
            apply_transpose_stride(src, usize::from(s), dst);
        }
        _ => unreachable!(),
    }
}

/// Transposes fixed-width `stride`-byte records in `src` into column-major order in `dst`.
///
/// Falls back to a plain copy when `stride <= 1` or `src.len() < stride`.
pub(crate) fn apply_transpose_stride(src: &[u8], stride: usize, dst: &mut Vec<u8>) {
    let n = src.len();
    dst.clear();
    dst.resize(n, 0);
    if stride <= 1 || n < stride {
        dst.copy_from_slice(src);
        return;
    }
    let rows = n / stride;
    let m = rows * stride;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if stride == 4 && rows >= 16 {
        use core::arch::aarch64::vld4q_u8;
        use core::arch::aarch64::vst1q_u8;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut r = 0usize;
        while r + 16 <= rows {
            unsafe {
                let quad = vld4q_u8(sp.add(r * 4));
                vst1q_u8(dp.add(r), quad.0);
                vst1q_u8(dp.add(rows + r), quad.1);
                vst1q_u8(dp.add(2 * rows + r), quad.2);
                vst1q_u8(dp.add(3 * rows + r), quad.3);
            }
            r += 16;
        }
        while r < rows {
            dst[r] = src[r * 4];
            dst[rows + r] = src[r * 4 + 1];
            dst[2 * rows + r] = src[r * 4 + 2];
            dst[3 * rows + r] = src[r * 4 + 3];
            r += 1;
        }
        if m < n {
            dst[m..n].copy_from_slice(&src[m..n]);
        }
        return;
    }
    for col in 0..stride {
        let out_base = col * rows;
        for r in 0..rows {
            dst[out_base + r] = src[r * stride + col];
        }
    }
    if m < n {
        dst[m..n].copy_from_slice(&src[m..n]);
    }
}

pub(crate) fn undo_pvlz_block_filter(
    src: &[u8],
    abs_offset: usize,
    fid: u8,
    dst: &mut [u8],
) -> Result<()> {
    let n = src.len();
    lz_ensure_eq!(dst.len(), n, "PVLZ filter output length mismatch");
    match fid {
        1 => {
            let m2 = (n / 2) * 2;
            let half = m2 / 2;
            let mut k = 0usize;
            let mut p0 = 0u8;
            let mut p1 = 0u8;

            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            if half >= 16 {
                use core::arch::aarch64::uint8x16x2_t;
                use core::arch::aarch64::vaddq_u8;
                use core::arch::aarch64::vdupq_n_u8;
                use core::arch::aarch64::vextq_u8;
                use core::arch::aarch64::vgetq_lane_u8;
                use core::arch::aarch64::vld1q_u8;
                use core::arch::aarch64::vst2q_u8;
                let s0 = src.as_ptr();
                let s1 = unsafe { src.as_ptr().add(half) };
                let dp = dst.as_mut_ptr();
                let (zero, mut c0, mut c1) = unsafe {
                    let z = vdupq_n_u8(0);
                    (z, z, z)
                };
                while k + 16 <= half {
                    unsafe {
                        let mut v0 = vld1q_u8(s0.add(k));
                        let mut v1 = vld1q_u8(s1.add(k));
                        v0 = vaddq_u8(v0, vextq_u8::<15>(zero, v0));
                        v1 = vaddq_u8(v1, vextq_u8::<15>(zero, v1));
                        v0 = vaddq_u8(v0, vextq_u8::<14>(zero, v0));
                        v1 = vaddq_u8(v1, vextq_u8::<14>(zero, v1));
                        v0 = vaddq_u8(v0, vextq_u8::<12>(zero, v0));
                        v1 = vaddq_u8(v1, vextq_u8::<12>(zero, v1));
                        v0 = vaddq_u8(v0, vextq_u8::<8>(zero, v0));
                        v1 = vaddq_u8(v1, vextq_u8::<8>(zero, v1));
                        v0 = vaddq_u8(v0, c0);
                        v1 = vaddq_u8(v1, c1);
                        let last0 = vgetq_lane_u8::<15>(v0);
                        let last1 = vgetq_lane_u8::<15>(v1);
                        c0 = vdupq_n_u8(last0);
                        c1 = vdupq_n_u8(last1);
                        p0 = last0;
                        p1 = last1;
                        vst2q_u8(dp.add(k * 2), uint8x16x2_t(v0, v1));
                    }
                    k += 16;
                }
            }
            while k < half {
                p0 = p0.wrapping_add(src[k]);
                p1 = p1.wrapping_add(src[half + k]);
                dst[k * 2] = p0;
                dst[k * 2 + 1] = p1;
                k += 1;
            }
            if m2 < n {
                dst[m2] = src[m2];
            }
            Ok(())
        }
        2 => {
            dst.copy_from_slice(src);
            undo_e8e9_in_place(dst, abs_offset);
            Ok(())
        }
        s if s == 4 || s == 8 || s == 16 || s == 28 => {
            undo_transpose_stride(src, usize::from(s), dst);
            Ok(())
        }
        _ => Err(lz_err!("Invalid PVLZ block filter {fid}")),
    }
}

/// Inverse of [`apply_transpose_stride`]: restores row-major `stride`-byte records into `dst`.
pub(crate) fn undo_transpose_stride(src: &[u8], stride: usize, dst: &mut [u8]) {
    let n = src.len();
    debug_assert_eq!(dst.len(), n);
    if stride <= 1 || n < stride {
        dst.copy_from_slice(src);
        return;
    }
    let rows = n / stride;
    let m = rows * stride;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if stride == 4 && rows >= 16 {
        use core::arch::aarch64::uint8x16x4_t;
        use core::arch::aarch64::vld1q_u8;
        use core::arch::aarch64::vst4q_u8;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut r = 0usize;
        while r + 16 <= rows {
            unsafe {
                let c0 = vld1q_u8(sp.add(r));
                let c1 = vld1q_u8(sp.add(rows + r));
                let c2 = vld1q_u8(sp.add(2 * rows + r));
                let c3 = vld1q_u8(sp.add(3 * rows + r));
                vst4q_u8(dp.add(r * 4), uint8x16x4_t(c0, c1, c2, c3));
            }
            r += 16;
        }
        while r < rows {
            dst[r * 4] = src[r];
            dst[r * 4 + 1] = src[rows + r];
            dst[r * 4 + 2] = src[2 * rows + r];
            dst[r * 4 + 3] = src[3 * rows + r];
            r += 1;
        }
        if m < n {
            dst[m..n].copy_from_slice(&src[m..n]);
        }
        return;
    }
    for col in 0..stride {
        let in_base = col * rows;
        for r in 0..rows {
            dst[r * stride + col] = src[in_base + r];
        }
    }
    if m < n {
        dst[m..n].copy_from_slice(&src[m..n]);
    }
}

pub(crate) fn undo_e8e9_in_place(dst: &mut [u8], abs_offset: usize) {
    let n = dst.len();
    let mut i = 0usize;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::vandq_u8;
        use core::arch::aarch64::vceqq_u8;
        use core::arch::aarch64::vdupq_n_u8;
        use core::arch::aarch64::vget_lane_u64;
        use core::arch::aarch64::vld1q_u8;
        use core::arch::aarch64::vreinterpret_u64_u8;
        use core::arch::aarch64::vreinterpretq_u16_u8;
        use core::arch::aarch64::vshrn_n_u16;
        let dp = dst.as_mut_ptr();
        let (mask_fe, tag_e8) = unsafe { (vdupq_n_u8(0xFE), vdupq_n_u8(0xE8)) };
        // Aligned 16-byte NEON scan using `vshrn_n_u16` (4 bits/byte in 1 instruction, 4-cycle
        // latency vs 12-cycle `vpaddq` tree) + carry-over `skip` to keep every load aligned!
        let mut skip = 0usize;
        while i + 20 <= n {
            let mut m = unsafe {
                let eq = vceqq_u8(vandq_u8(vld1q_u8(dp.add(i)), mask_fe), tag_e8);
                vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(
                    eq,
                ))))
            };
            m &= !0u64 << (skip << 2);
            skip = 0;
            while m != 0 {
                let lane = (m.trailing_zeros() as usize) >> 2;
                let pos = i + lane;
                unsafe {
                    let ptr = dp.add(pos + 1).cast::<[u8; 4]>();
                    let val = u32::from_le_bytes(ptr.read_unaligned());
                    let u_enc = val.wrapping_add(0x0100_0000);
                    let addr = ((abs_offset + pos) as u32) & 0x00FF_FFFF;
                    let u_dec = u_enc.wrapping_sub(addr) & 0x01FF_FFFF;
                    let v_orig = u_dec.wrapping_sub(0x0100_0000);
                    let v_out = core::hint::select_unpredictable(u_enc < 0x0200_0000, v_orig, val);
                    ptr.write_unaligned(v_out.to_le_bytes());
                }
                let advance = lane + 5;
                if advance >= 16 {
                    skip = advance - 16;
                    break;
                }
                m &= !0u64 << (advance << 2);
            }
            i += 16;
        }
        i += skip;
    }
    while i + 5 <= n {
        let op = dst[i];
        if op == 0xE8 || op == 0xE9 {
            let v = u32::from_le_bytes([dst[i + 1], dst[i + 2], dst[i + 3], dst[i + 4]]);
            let u_enc = v.wrapping_add(0x0100_0000);
            if u_enc < 0x0200_0000 {
                let addr = ((abs_offset + i) as u32) & 0x00FF_FFFF;
                let u = u_enc.wrapping_sub(addr) & 0x01FF_FFFF;
                let v_orig = u.wrapping_sub(0x0100_0000);
                dst[i + 1..i + 5].copy_from_slice(&v_orig.to_le_bytes());
            }
            i += 5;
            continue;
        }
        i += 1;
    }
}

/// De-interleave `src` (`stride = 2`) into `lane0` (even bytes) and `lane1` (odd bytes).
pub(crate) fn split_stride2(src: &[u8], lane0: &mut Vec<u8>, lane1: &mut Vec<u8>) {
    let n = src.len();
    let n0 = n.div_ceil(2);
    let n1 = n / 2;
    lane0.clear();
    lane1.clear();
    lane0.resize(n0, 0);
    lane1.resize(n1, 0);
    let mut i = 0usize;
    let mut j = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vld2q_u8, vst1q_u8};
        let sp = src.as_ptr();
        let p0 = lane0.as_mut_ptr();
        let p1 = lane1.as_mut_ptr();
        while i + 32 <= n {
            unsafe {
                let v = vld2q_u8(sp.add(i));
                vst1q_u8(p0.add(j), v.0);
                vst1q_u8(p1.add(j), v.1);
            }
            i += 32;
            j += 16;
        }
    }
    while i + 2 <= n {
        lane0[j] = src[i];
        lane1[j] = src[i + 1];
        i += 2;
        j += 1;
    }
    if i < n {
        lane0[j] = src[i];
    }
}

/// Interleave `lane0` (even bytes) and `lane1` (odd bytes) directly into `dst`.
pub(crate) fn merge_stride2(lane0: &[u8], lane1: &[u8], dst: &mut [u8]) {
    let n = dst.len();
    let mut i = 0usize;
    let mut j = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{uint8x16x2_t, vld1q_u8, vst2q_u8};
        let p0 = lane0.as_ptr();
        let p1 = lane1.as_ptr();
        let dp = dst.as_mut_ptr();
        while i + 32 <= n {
            unsafe {
                let v = uint8x16x2_t(vld1q_u8(p0.add(j)), vld1q_u8(p1.add(j)));
                vst2q_u8(dp.add(i), v);
            }
            i += 32;
            j += 16;
        }
    }
    while i + 2 <= n {
        dst[i] = lane0[j];
        dst[i + 1] = lane1[j];
        i += 2;
        j += 1;
    }
    if i < n {
        dst[i] = lane0[j];
    }
}

/// `PVLZ` `mode = 11`: Stride-2 lane-split entropy codec (`BF16`/`FP16` model weights & 16-bit
/// asymmetric streams). Keeps near-random mantissa lanes `RAW` (zero-copy!) and compresses skewed
/// exponent lanes with `PIVCO`, interleaving via NEON `vst2q_u8` at `> 5 GB/s`.
pub(crate) fn try_encode_pvlz_stride_split(
    block: &[u8],
    lit_qbits: isize,
    level: Level,
    enc: &mut Encoder,
    out: &mut Vec<u8>,
) -> bool {
    let block_len = block.len();
    if block_len < 4_096 || lit_qbits < 20 {
        return false;
    }
    let s_off = ((block_len - 2_048) / 2) & !3;
    let sample = &block[s_off..s_off + 2_048];
    let mut h0 = [0u32; 256];
    let mut h1 = [0u32; 256];
    let mut k = 0usize;
    while k < 2_048 {
        h0[usize::from(sample[k])] += 1;
        h1[usize::from(sample[k + 1])] += 1;
        k += 2;
    }
    let e0 = approx_entropy_bytes(&h0, 1_024);
    let e1 = approx_entropy_bytes(&h1, 1_024);
    // Convert sample byte entropy (`0..=1024`) to quarter-bits/byte (`0..=32`).
    let q0 = (e0 * 32) / 1_024;
    let q1 = (e1 * 32) / 1_024;
    if q0.abs_diff(q1) < 8 || q0.min(q1) > 22 || q0.max(q1) < 27 {
        return false;
    }

    let mut lane0 = core::mem::take(&mut enc.literals);
    let mut lane1 = core::mem::take(&mut enc.sub_literals);
    split_stride2(block, &mut lane0, &mut lane1);

    let lane_opts = if matches!(
        level,
        Level::Sprint | Level::Rapid | Level::RapidOpt | Level::Fast
    ) {
        ByteOptions::ph()
            .with_max_depth(8)
            .with_block_size(MAX_BYTE_BLOCK_SIZE)
    } else {
        ByteOptions::pha()
            .with_max_depth(9)
            .with_block_size(MAX_BYTE_BLOCK_SIZE)
    };

    let mut lane_modes = 0u8;
    let mut comp0 = core::mem::take(&mut enc.stream_tmp);
    let mut comp1 = core::mem::take(&mut enc.pvlz_rapid_tok_wire);
    comp0.clear();
    comp1.clear();
    if q0 < 27
        && enc
            .byte_enc
            .compress_into(&lane0, lane_opts, &mut comp0)
            .is_ok()
        && comp0.len() + 32 < lane0.len()
    {
        lane_modes |= 1;
    }
    if q1 < 27
        && enc
            .byte_enc
            .compress_into(&lane1, lane_opts, &mut comp1)
            .is_ok()
        && comp1.len() + 32 < lane1.len()
    {
        lane_modes |= 2;
    }

    if lane_modes == 0 {
        enc.literals = lane0;
        enc.sub_literals = lane1;
        enc.stream_tmp = comp0;
        enc.pvlz_rapid_tok_wire = comp1;
        return false;
    }

    let w0 = if (lane_modes & 1) != 0 {
        4 + comp0.len()
    } else {
        lane0.len()
    };
    let w1 = if (lane_modes & 2) != 0 {
        4 + comp1.len()
    } else {
        lane1.len()
    };
    let total_wire = 7 + w0 + w1;
    if total_wire + 64 >= block_len {
        enc.literals = lane0;
        enc.sub_literals = lane1;
        enc.stream_tmp = comp0;
        enc.pvlz_rapid_tok_wire = comp1;
        return false;
    }

    out.reserve(total_wire);
    out.push(11);
    out.extend_from_slice(&(block_len as u32).to_le_bytes());
    out.push(2); // stride = 2
    out.push(lane_modes);
    if (lane_modes & 1) != 0 {
        out.extend_from_slice(&(comp0.len() as u32).to_le_bytes());
        out.extend_from_slice(&comp0);
    } else {
        out.extend_from_slice(&lane0);
    }
    if (lane_modes & 2) != 0 {
        out.extend_from_slice(&(comp1.len() as u32).to_le_bytes());
        out.extend_from_slice(&comp1);
    } else {
        out.extend_from_slice(&lane1);
    }

    enc.literals = lane0;
    enc.sub_literals = lane1;
    enc.stream_tmp = comp0;
    enc.pvlz_rapid_tok_wire = comp1;
    true
}

pub(crate) fn decode_pvlz_stride_split_block(
    bwire: &[u8],
    block_raw_len: usize,
    dec: &mut Decoder,
    out: &mut [u8],
    out_start: usize,
) -> Result<usize> {
    lz_ensure!(bwire.len() >= 7, "Truncated PVLZ mode-11 header");
    let stride = usize::from(bwire[5]);
    lz_ensure!(stride == 2, "Unsupported PVLZ mode-11 stride {stride}");
    let lane_modes = bwire[6];
    let n0 = block_raw_len.div_ceil(2);
    let n1 = block_raw_len / 2;
    let mut cur = 7usize;

    let lane0: &[u8] = if (lane_modes & 1) == 0 {
        lz_ensure!(
            bwire.len().saturating_sub(cur) >= n0,
            "Truncated PVLZ mode-11 raw lane0"
        );
        let s = &bwire[cur..cur + n0];
        cur += n0;
        s
    } else {
        lz_ensure!(
            bwire.len().saturating_sub(cur) >= 4,
            "Truncated PVLZ mode-11 comp0 len"
        );
        let clen = u32::from_le_bytes([bwire[cur], bwire[cur + 1], bwire[cur + 2], bwire[cur + 3]])
            as usize;
        cur += 4;
        lz_ensure!(
            bwire.len().saturating_sub(cur) >= clen,
            "Truncated PVLZ mode-11 comp0"
        );
        if dec.lit_buf.len() < n0 {
            dec.lit_buf.resize(n0, 0);
        }
        let d = dec
            .byte_dec
            .decompress_into(&bwire[cur..cur + clen], &mut dec.lit_buf[..n0])?;
        lz_ensure_eq!(d, n0, "PVLZ mode-11 lane0 size mismatch");
        cur += clen;
        &dec.lit_buf[..n0]
    };

    let lane1: &[u8] = if (lane_modes & 2) == 0 {
        lz_ensure!(
            bwire.len().saturating_sub(cur) >= n1,
            "Truncated PVLZ mode-11 raw lane1"
        );
        let s = &bwire[cur..cur + n1];
        cur += n1;
        s
    } else {
        lz_ensure!(
            bwire.len().saturating_sub(cur) >= 4,
            "Truncated PVLZ mode-11 comp1 len"
        );
        let clen = u32::from_le_bytes([bwire[cur], bwire[cur + 1], bwire[cur + 2], bwire[cur + 3]])
            as usize;
        cur += 4;
        lz_ensure!(
            bwire.len().saturating_sub(cur) >= clen,
            "Truncated PVLZ mode-11 comp1"
        );
        if dec.tok_buf.len() < n1 {
            dec.tok_buf.resize(n1, 0);
        }
        let d = dec
            .byte_dec
            .decompress_into(&bwire[cur..cur + clen], &mut dec.tok_buf[..n1])?;
        lz_ensure_eq!(d, n1, "PVLZ mode-11 lane1 size mismatch");
        cur += clen;
        &dec.tok_buf[..n1]
    };

    lz_ensure!(cur == bwire.len(), "PVLZ mode-11 trailing byte mismatch");
    merge_stride2(lane0, lane1, &mut out[out_start..out_start + block_raw_len]);
    Ok(block_raw_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefilter_all_variants_roundtrip_and_detect() {
        let variants = [
            Prefilter::None,
            Prefilter::T2d,
            Prefilter::E8E9,
            Prefilter::TransposeStride(0),
            Prefilter::TransposeStride(1),
            Prefilter::TransposeStride(4),
            Prefilter::TransposeStride(5),
            Prefilter::TransposeStride(8),
            Prefilter::TransposeStride(16),
            Prefilter::TransposeStride(28),
        ];

        let mut st = 0x1234_5678_9ABC_DEF0u64;
        let mut e8_data = vec![0u8; 8_192];
        for b in &mut e8_data {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            *b = st as u8;
        }
        for k in (0..8_000).step_by(32) {
            e8_data[k] = if (k / 32) % 2 == 0 { 0xE8 } else { 0xE9 };
            let rel: i32 = -((k as i32) + 128);
            e8_data[k + 1..k + 5].copy_from_slice(&rel.to_le_bytes());
        }

        let mut t2d_data = Vec::with_capacity(8_192);
        for i in 0u16..4_096 {
            let v = i.wrapping_mul(3).wrapping_add(1000);
            t2d_data.extend_from_slice(&v.to_le_bytes());
        }

        let payloads: &[&[u8]] = &[&[], &[7], &[1, 2, 3], &e8_data, &t2d_data];
        let mut filtered = Vec::new();
        let mut scratch = Vec::new();
        for &pf in &variants {
            for &src in payloads {
                pf.apply_into(src, &mut filtered);
                assert_eq!(filtered.len(), src.len());
                pf.undo_in_place(&mut filtered, &mut scratch);
                assert_eq!(filtered.as_slice(), src);
            }
        }

        assert_eq!(Prefilter::detect(&t2d_data), Prefilter::T2d);
        assert_eq!(Prefilter::detect(&e8_data), Prefilter::E8E9);
        assert_eq!(Prefilter::detect(b"short"), Prefilter::None);
    }

    #[test]
    fn stride2_split_and_merge_roundtrip() {
        let mut l0 = Vec::new();
        let mut l1 = Vec::new();
        for n in [0usize, 1, 2, 3, 15, 16, 31, 32, 33, 100, 1025] {
            let src: Vec<u8> = (0..n).map(|i| (i.wrapping_mul(37) ^ 0x5A) as u8).collect();
            split_stride2(&src, &mut l0, &mut l1);
            let mut dst = vec![0u8; n];
            merge_stride2(&l0, &l1, &mut dst);
            assert_eq!(dst, src);
        }
    }
}
