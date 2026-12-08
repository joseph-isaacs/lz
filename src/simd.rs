// SPDX-License-Identifier: Apache-2.0

//! Low-level SIMD (NEON / `x86_64`) and portable wildcopy, overlap-tiling, and tag-match kernels.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::inline_always,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

#[inline(always)]
pub(crate) unsafe fn read_u64_le_ptr(ptr: *const u8) -> u64 {
    unsafe { ptr.cast::<u64>().read_unaligned() }.to_le()
}

#[inline(always)]
pub(crate) unsafe fn read_u32_le_ptr(ptr: *const u8) -> u32 {
    unsafe { ptr.cast::<u32>().read_unaligned() }.to_le()
}

#[inline(always)]
pub(crate) fn common_prefix_len_fast(a: &[u8], b: &[u8]) -> usize {
    let limit = a.len().min(b.len());
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let mut n = 0usize;
    while n + 8 <= limit {
        // SAFETY: `n + 8 <= limit <= a.len(), b.len()`.
        let diff = unsafe { read_u64_le_ptr(a_ptr.add(n)) ^ read_u64_le_ptr(b_ptr.add(n)) };
        if diff != 0 {
            return n + (diff.trailing_zeros() as usize >> 3);
        }
        n += 8;
    }
    while n < limit && a[n] == b[n] {
        n += 1;
    }
    n
}

#[inline(always)]
pub(crate) fn match_row_tags16(row_tags_ptr: *const u8, tag8: u8) -> u16 {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        use core::arch::aarch64::vandq_u8;
        use core::arch::aarch64::vceqq_u8;
        use core::arch::aarch64::vdupq_n_u8;
        use core::arch::aarch64::vgetq_lane_u16;
        use core::arch::aarch64::vld1q_u8;
        use core::arch::aarch64::vpaddq_u8;
        use core::arch::aarch64::vreinterpretq_u16_u8;
        static WEIGHTS16: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        unsafe {
            let cm = vceqq_u8(vld1q_u8(row_tags_ptr), vdupq_n_u8(tag8));
            let w = vandq_u8(cm, vld1q_u8(WEIGHTS16.as_ptr()));
            let p1 = vpaddq_u8(w, w);
            let p2 = vpaddq_u8(p1, p1);
            let p3 = vpaddq_u8(p2, p2);
            vgetq_lane_u16::<0>(vreinterpretq_u16_u8(p3))
        }
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )))]
    {
        let mut m = 0u16;
        for s in 0..16usize {
            if unsafe { *row_tags_ptr.add(s) } == tag8 {
                m |= 1u16 << s;
            }
        }
        m
    }
}

/// 32-byte stepped wildcopy (`len >= 1`).
///
/// # Safety
/// `dst` must be writable for `len + 31` bytes, `src` must be readable for `len + 31` bytes, and
/// if `src` aliases `dst`, `dst >= src + 32` must hold.
#[inline(always)]
pub(crate) unsafe fn wildcopy_step32(mut dst: *mut u8, mut src: *const u8, len: usize) {
    debug_assert!(len > 0);
    unsafe {
        let end = dst.add(len);
        loop {
            copy32_neon(dst, src);
            src = src.add(32);
            dst = dst.add(32);
            if dst >= end {
                break;
            }
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn wildcopy_step32_cold(dst: *mut u8, src: *const u8, len: usize) {
    unsafe { wildcopy_step32(dst, src, len) }
}

#[cold]
#[inline(never)]
pub(crate) unsafe fn copy_pak_overlap_cold(mp: *mut u8, off: usize, ml: usize) {
    unsafe {
        let sp = mp.sub(off);
        if off >= 16 {
            let mut k = 0usize;
            while k < ml {
                mp.add(k)
                    .cast::<u128>()
                    .write_unaligned(sp.add(k).cast::<u128>().read_unaligned());
                k += 16;
            }
            return;
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::vdupq_n_u8;
            use core::arch::aarch64::vld1q_u8;
            use core::arch::aarch64::vqtbl1q_u8;
            use core::arch::aarch64::vst1q_u8;
            if off == 1 {
                let v = vdupq_n_u8(*sp);
                let mut k = 0usize;
                loop {
                    vst1q_u8(mp.add(k), v);
                    vst1q_u8(mp.add(k + 16), v);
                    k += 32;
                    if k >= ml {
                        break;
                    }
                }
            } else {
                let raw = vld1q_u8(sp);
                let shuf = vld1q_u8(OVERLAP_SHUF_TAB.0[off].as_ptr());
                let pat = vqtbl1q_u8(raw, shuf);
                let stride = 16 - (16 % off);
                let mut k = 0usize;
                loop {
                    vst1q_u8(mp.add(k), pat);
                    k += stride;
                    if k >= ml {
                        break;
                    }
                }
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        {
            for k in 0..ml {
                *mp.add(k) = *sp.add(k);
            }
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn copy16_neon(dst: *mut u8, src: *const u8) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe {
        use core::arch::aarch64::vld1q_u8;
        use core::arch::aarch64::vst1q_u8;
        vst1q_u8(dst, vld1q_u8(src));
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    unsafe {
        dst.cast::<u128>()
            .write_unaligned(src.cast::<u128>().read_unaligned());
    }
}

#[inline(always)]
pub(crate) unsafe fn copy32_neon(dst: *mut u8, src: *const u8) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe {
        use core::arch::aarch64::vld1q_u8;
        use core::arch::aarch64::vst1q_u8;
        let a = vld1q_u8(src);
        let b = vld1q_u8(src.add(16));
        vst1q_u8(dst, a);
        vst1q_u8(dst.add(16), b);
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    unsafe {
        let a = src.cast::<u128>().read_unaligned();
        let b = src.add(16).cast::<u128>().read_unaligned();
        dst.cast::<u128>().write_unaligned(a);
        dst.add(16).cast::<u128>().write_unaligned(b);
    }
}

// ============================================================================
// Wildcopy & NEON Periodic Overlap Execution Kernels
// ============================================================================

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[repr(align(16))]
struct OverlapTable([[u8; 16]; 16]);

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
static OVERLAP_SHUF_TAB: OverlapTable = {
    let mut t = [[0u8; 16]; 16];
    let mut off = 1usize;
    while off < 16 {
        let mut i = 0usize;
        while i < 16 {
            t[off][i] = (i % off) as u8;
            i += 1;
        }
        off += 1;
    }
    OverlapTable(t)
};

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
static OVERLAP_ROT_TAB: OverlapTable = {
    let mut t = [[0u8; 16]; 16];
    let mut off = 1usize;
    while off < 16 {
        let step = 16 % off;
        let mut i = 0usize;
        while i < 16 {
            t[off][i] = ((i + step) % off) as u8;
            i += 1;
        }
        off += 1;
    }
    OverlapTable(t)
};

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
static OVERLAP_STRIDE_32: [usize; 16] = {
    let mut t = [0usize; 16];
    let mut off = 1usize;
    while off < 16 {
        t[off] = (32 / off) * off;
        off += 1;
    }
    t
};

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn prefetch_l1(ptr: *const u8) {
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) ptr,
            options(nostack, readonly, preserves_flags)
        );
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
pub(crate) unsafe fn prefetch_l1(_ptr: *const u8) {}

#[inline(always)]
pub(crate) fn max_u8_slice(data: &[u8]) -> u8 {
    let mut i = 0usize;
    let n = data.len();
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let mut max_v = {
        use core::arch::aarch64::vdupq_n_u8;
        use core::arch::aarch64::vld1q_u8;
        use core::arch::aarch64::vmaxq_u8;
        use core::arch::aarch64::vmaxvq_u8;
        let p = data.as_ptr();
        let mut m0 = unsafe { vdupq_n_u8(0) };
        let mut m1 = m0;
        let mut m2 = m0;
        let mut m3 = m0;
        while i + 64 <= n {
            unsafe {
                m0 = vmaxq_u8(m0, vld1q_u8(p.add(i)));
                m1 = vmaxq_u8(m1, vld1q_u8(p.add(i + 16)));
                m2 = vmaxq_u8(m2, vld1q_u8(p.add(i + 32)));
                m3 = vmaxq_u8(m3, vld1q_u8(p.add(i + 48)));
            }
            i += 64;
        }
        unsafe {
            m0 = vmaxq_u8(vmaxq_u8(m0, m1), vmaxq_u8(m2, m3));
            while i + 16 <= n {
                m0 = vmaxq_u8(m0, vld1q_u8(p.add(i)));
                i += 16;
            }
            vmaxvq_u8(m0)
        }
    };
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    let mut max_v = 0u8;
    while i < n {
        let b = data[i];
        if b > max_v {
            max_v = b;
        }
        i += 1;
    }
    max_v
}

/// 16-byte stepped wildcopy (`len >= 1`).
///
/// # Safety
/// `dst` must be writable for `len + 15` bytes, `src` must be readable for `len + 15` bytes, and
/// if `src` aliases `dst`, `dst >= src + 16` must hold.
#[inline(always)]
pub(crate) unsafe fn wildcopy_step16(mut dst: *mut u8, mut src: *const u8, len: usize) {
    debug_assert!(len > 0);
    unsafe {
        let end = dst.add(len);
        loop {
            let chunk = src.cast::<u128>().read_unaligned();
            dst.cast::<u128>().write_unaligned(chunk);
            src = src.add(16);
            dst = dst.add(16);
            if dst >= end {
                break;
            }
        }
    }
}

#[inline(always)]
pub(crate) fn copy_padded_to_out(
    out: &mut [u8],
    out_pos: usize,
    padded_src: &[u8],
    src_pos: usize,
    len: usize,
) {
    if len == 0 {
        return;
    }
    if len <= 16 && out_pos + 16 <= out.len() && src_pos + 16 <= padded_src.len() {
        unsafe {
            let v = padded_src
                .as_ptr()
                .add(src_pos)
                .cast::<u128>()
                .read_unaligned();
            out.as_mut_ptr()
                .add(out_pos)
                .cast::<u128>()
                .write_unaligned(v);
        }
    } else if len <= 32 && out_pos + 32 <= out.len() && src_pos + 32 <= padded_src.len() {
        unsafe {
            let sp = padded_src.as_ptr().add(src_pos);
            let dp = out.as_mut_ptr().add(out_pos);
            dp.cast::<u128>()
                .write_unaligned(sp.cast::<u128>().read_unaligned());
            dp.add(16)
                .cast::<u128>()
                .write_unaligned(sp.add(16).cast::<u128>().read_unaligned());
        }
    } else if out_pos + len + 16 <= out.len() && src_pos + len + 16 <= padded_src.len() {
        unsafe {
            wildcopy_step16(
                out.as_mut_ptr().add(out_pos),
                padded_src.as_ptr().add(src_pos),
                len,
            );
        }
    } else {
        out[out_pos..out_pos + len].copy_from_slice(&padded_src[src_pos..src_pos + len]);
    }
}

#[inline(always)]
pub(crate) fn copy_window_match(out: &mut [u8], out_pos: usize, offset: usize, match_len: usize) {
    let src_pos = out_pos - offset;
    if match_len <= 16 && offset >= match_len && out_pos + 16 <= out.len() {
        // Non-overlapping short match (`offset >= match_len`): 1 `u128` load into register before
        // store copies all `match_len` bytes in 2 instructions with zero table lookup!
        unsafe {
            let base = out.as_mut_ptr();
            let v = base.add(src_pos).cast::<u128>().read_unaligned();
            base.add(out_pos).cast::<u128>().write_unaligned(v);
        }
        return;
    }
    if offset >= 16 && out_pos + match_len + 16 <= out.len() {
        unsafe {
            let base = out.as_mut_ptr();
            wildcopy_step16(base.add(out_pos), base.add(src_pos), match_len);
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if out_pos + match_len.max(16) + 32 <= out.len() {
        use core::arch::aarch64::vdupq_n_u8;
        use core::arch::aarch64::vld1q_u8;
        use core::arch::aarch64::vqtbl1q_u8;
        use core::arch::aarch64::vst1q_u8;
        unsafe {
            let base = out.as_mut_ptr();
            let dst = base.add(out_pos);
            if offset == 1 {
                let pat = vdupq_n_u8(*base.add(src_pos));
                vst1q_u8(dst, pat);
                if match_len > 16 {
                    let mut written = 16usize;
                    while written < match_len {
                        vst1q_u8(dst.add(written), pat);
                        vst1q_u8(dst.add(written + 16), pat);
                        written += 32;
                    }
                }
            } else {
                let raw = vld1q_u8(base.add(src_pos));
                let shuf = vld1q_u8(OVERLAP_SHUF_TAB.0[offset].as_ptr());
                let pat0 = vqtbl1q_u8(raw, shuf);
                vst1q_u8(dst, pat0);
                if match_len > 16 {
                    let rot = vld1q_u8(OVERLAP_ROT_TAB.0[offset].as_ptr());
                    let pat1 = vqtbl1q_u8(pat0, rot);
                    vst1q_u8(dst.add(16), pat1);
                    if match_len > 32 {
                        let stride = OVERLAP_STRIDE_32[offset];
                        let mut written = stride;
                        while written < match_len {
                            vst1q_u8(dst.add(written), pat0);
                            vst1q_u8(dst.add(written + 16), pat1);
                            written += stride;
                        }
                    }
                }
            }
        }
        return;
    }
    if offset >= match_len {
        out.copy_within(src_pos..src_pos + match_len, out_pos);
    } else if offset == 1 {
        let b = out[src_pos];
        out[out_pos..out_pos + match_len].fill(b);
    } else {
        for k in 0..match_len {
            out[out_pos + k] = out[src_pos + k];
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn copy_litsub_fast(
    out_base: *mut u8,
    out_pos: usize,
    lit_ptr: *const u8,
    lit_len: usize,
    lit_rep0: usize,
) {
    unsafe {
        let op = out_base.add(out_pos);
        if lit_len <= 16 && lit_rep0 >= lit_len && out_pos >= lit_rep0 {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            {
                use core::arch::aarch64::vaddq_u8;
                use core::arch::aarch64::vld1q_u8;
                use core::arch::aarch64::vst1q_u8;
                let d0 = vld1q_u8(lit_ptr);
                let p0 = vld1q_u8(op.sub(lit_rep0));
                vst1q_u8(op, vaddq_u8(d0, p0));
                return;
            }
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
            {
                for k in 0..lit_len {
                    *op.add(k) = (*lit_ptr.add(k)).wrapping_add(*op.sub(lit_rep0).add(k));
                }
                return;
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if lit_rep0 >= 16 && out_pos >= lit_rep0 {
            use core::arch::aarch64::vaddq_u8;
            use core::arch::aarch64::vld1q_u8;
            use core::arch::aarch64::vst1q_u8;
            let mut k = 0usize;
            while k < lit_len {
                let d = vld1q_u8(lit_ptr.add(k));
                let p = vld1q_u8(op.sub(lit_rep0).add(k));
                vst1q_u8(op.add(k), vaddq_u8(d, p));
                k += 16;
            }
            return;
        }
        for k in 0..lit_len {
            let cur = out_pos + k;
            let pred = if cur >= lit_rep0 {
                *out_base.add(cur - lit_rep0)
            } else {
                0
            };
            *out_base.add(cur) = (*lit_ptr.add(k)).wrapping_add(pred);
        }
    }
}

pub(crate) fn copy_litsub_checked(
    out: &mut [u8],
    out_pos: usize,
    lits: &[u8],
    lit_rel: usize,
    lit_len: usize,
    lit_rep0: usize,
) {
    if lit_len == 0 {
        return;
    }
    if out_pos + lit_len + 16 <= out.len() && lit_rel + lit_len + 16 <= lits.len() {
        unsafe {
            copy_litsub_fast(
                out.as_mut_ptr(),
                out_pos,
                lits.as_ptr().add(lit_rel),
                lit_len,
                lit_rep0,
            );
        }
    } else {
        for k in 0..lit_len {
            let cur = out_pos + k;
            let pred = if cur >= lit_rep0 {
                out[cur - lit_rep0]
            } else {
                0
            };
            out[cur] = lits[lit_rel + k].wrapping_add(pred);
        }
    }
}

#[cold]
#[inline(never)]
pub(crate) unsafe fn copy_window_match_overlap_cold(
    out_ptr: *mut u8,
    out_len: usize,
    out_pos: usize,
    off: usize,
    len: usize,
) {
    let out = unsafe { core::slice::from_raw_parts_mut(out_ptr, out_len) };
    copy_window_match(out, out_pos, off, len);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_window_match_all_overlap_periods() {
        for period in 1..=20usize {
            let pat: Vec<u8> = (0..period).map(|i| b'a' + (i as u8)).collect();
            let total = period + 128;
            let mut buf = vec![0u8; total + 64];
            buf[..period].copy_from_slice(&pat);
            copy_window_match(&mut buf, period, period, 128);
            for i in 0..total {
                assert_eq!(buf[i], pat[i % period], "mismatch at period={period} i={i}");
            }
        }
    }

    #[test]
    fn wildcopy_and_litsub_roundtrip() {
        let src: Vec<u8> = (0..256).map(|i| (i as u8).wrapping_mul(13)).collect();
        let mut padded_src = src.clone();
        padded_src.resize(src.len() + 64, 0);

        for len in [0usize, 1, 7, 15, 16, 17, 31, 32, 33, 127, 200] {
            let mut dst16 = vec![0u8; len + 64];
            let mut dst32 = vec![0u8; len + 64];
            unsafe {
                if len > 0 {
                    wildcopy_step16(dst16.as_mut_ptr(), padded_src.as_ptr(), len);
                    wildcopy_step32(dst32.as_mut_ptr(), padded_src.as_ptr(), len);
                }
            }
            assert_eq!(&dst16[..len], &src[..len]);
            assert_eq!(&dst32[..len], &src[..len]);
        }

        // Verify `copy_litsub_checked` adds `out[pos - rep0]` wrappingly.
        let mut out = vec![0u8; 128];
        for (i, b) in out[..32].iter_mut().enumerate() {
            *b = i as u8;
        }
        let lits: Vec<u8> = (0..96).map(|i| (i as u8).wrapping_mul(3)).collect();
        copy_litsub_checked(&mut out, 32, &lits, 0, 64, 16);
        for i in 0..64 {
            let expected = lits[i].wrapping_add(out[32 + i - 16]);
            assert_eq!(out[32 + i], expected);
        }
    }
}
