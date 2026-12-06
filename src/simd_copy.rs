//! High-speed SIMD copy, `offset < 16` overlap expansion (`vqtbl1q_u8` on ARM64 NEON),
//! and `sub`-literal reconstruction (`vaddq_u8` on ARM64 NEON).

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    uint8x16_t, vaddq_u8, vdupq_n_u8, vld1q_u8, vqtbl1q_u8, vst1q_u8,
};

/// Precomputed 16-byte shuffle masks for `offset in 1..16`: `SHUF_EXPAND[off][j] = j % off`.
#[repr(align(16))]
struct AlignedTable16([[u8; 16]; 16]);

const fn build_expand_table() -> AlignedTable16 {
    let mut tab = [[0u8; 16]; 16];
    let mut off = 1usize;
    while off < 16 {
        let mut j = 0usize;
        while j < 16 {
            tab[off][j] = (j % off) as u8;
            j += 1;
        }
        off += 1;
    }
    AlignedTable16(tab)
}

/// Precomputed in-register rotation masks for `offset in 1..16` when `match_len > 16`.
/// After expanding `v` via `SHUF_EXPAND[off]`, rotating by `16 % off` produces the exact
/// next 16 bytes of the periodic pattern with ZERO memory loads!
const fn build_rotate_table() -> AlignedTable16 {
    let mut tab = [[0u8; 16]; 16];
    let mut off = 1usize;
    while off < 16 {
        let shift = 16 % off;
        let mut j = 0usize;
        while j < 16 {
            tab[off][j] = ((j + shift) % off) as u8;
            j += 1;
        }
        off += 1;
    }
    AlignedTable16(tab)
}

static SHUF_EXPAND: AlignedTable16 = build_expand_table();
static SHUF_ROTATE: AlignedTable16 = build_rotate_table();

/// Copies `len` bytes from `src` to `dst` using unconditional 16-byte wildcopies.
///
/// # Safety
/// Both `src` and `dst` must have at least `len + 32` readable/writable bytes, and
/// `src` and `dst` must not overlap.
#[inline(always)]
pub unsafe fn wildcopy_16(mut dst: *mut u8, mut src: *const u8, len: usize) {
    unsafe {
        core::ptr::copy_nonoverlapping(src, dst, 16);
        if len > 16 {
            let end = dst.add(len);
            dst = dst.add(16);
            src = src.add(16);
            while dst < end {
                core::ptr::copy_nonoverlapping(src, dst, 16);
                src = src.add(16);
                dst = dst.add(16);
            }
        }
    }
}

/// Copies a match of `len` bytes from `dst - offset` to `dst`.
/// Uses unconditional 16B wildcopy when `offset >= 16`, and NEON `vqtbl1q_u8`
/// shuffle + in-register rotation when `offset < 16` (zero STLF stalls!).
///
/// # Safety
/// `dst` must have at least `len + 32` writable bytes ahead and `offset` valid bytes behind.
#[inline(always)]
pub unsafe fn copy_match_simd(mut dst: *mut u8, offset: usize, len: usize) {
    unsafe {
        if offset >= 8 && len <= 8 {
            let v = core::ptr::read_unaligned(dst.sub(offset).cast::<u64>());
            core::ptr::write_unaligned(dst.cast::<u64>(), v);
            return;
        }
        if offset >= 16 {
            let mut src = dst.sub(offset);
            core::ptr::copy_nonoverlapping(src, dst, 16);
            if len > 16 {
                let end = dst.add(len);
                src = src.add(16);
                dst = dst.add(16);
                if offset >= 32 {
                    while dst.add(32) <= end {
                        core::ptr::copy_nonoverlapping(src, dst, 32);
                        src = src.add(32);
                        dst = dst.add(32);
                    }
                }
                while dst < end {
                    core::ptr::copy_nonoverlapping(src, dst, 16);
                    src = src.add(16);
                    dst = dst.add(16);
                }
            }
            return;
        }

        // Fast overlapping copy (`1 <= offset < 16`)
        #[cfg(target_arch = "aarch64")]
        {
            if offset == 1 {
                let v = vdupq_n_u8(*dst.sub(1));
                vst1q_u8(dst, v);
                if len > 16 {
                    let end = dst.add(len);
                    dst = dst.add(16);
                    while dst.add(32) <= end {
                        vst1q_u8(dst, v);
                        vst1q_u8(dst.add(16), v);
                        dst = dst.add(32);
                    }
                    while dst < end {
                        vst1q_u8(dst, v);
                        dst = dst.add(16);
                    }
                }
                return;
            }
            let raw: uint8x16_t = vld1q_u8(dst.sub(offset));
            let expand_idx: uint8x16_t = vld1q_u8(SHUF_EXPAND.0[offset].as_ptr());
            let mut v: uint8x16_t = vqtbl1q_u8(raw, expand_idx);
            vst1q_u8(dst, v);
            if len > 16 {
                let rot_idx: uint8x16_t = vld1q_u8(SHUF_ROTATE.0[offset].as_ptr());
                let end = dst.add(len);
                dst = dst.add(16);
                while dst < end {
                    v = vqtbl1q_u8(v, rot_idx);
                    vst1q_u8(dst, v);
                    dst = dst.add(16);
                }
            }
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            if offset == 1 {
                let b = *dst.sub(1);
                core::ptr::write_bytes(dst, b, len);
            } else {
                for i in 0..len {
                    *dst.add(i) = *dst.add(i).sub(offset);
                }
            }
        }
    }
}

/// Reconstructs `len` delta-coded (`sub`) literals: `dst[i] = (lit[i] + dst[i - rep0]) & 0xFF`.
/// Uses NEON `vaddq_u8` 16B/step when `rep0 >= 16`.
///
/// # Safety
/// `rep0` must be `> 0`. `dst` must have `len + 16` writable bytes ahead and `rep0` valid bytes behind.
/// `lit` must have `len + 16` readable bytes ahead.
#[inline(always)]
pub unsafe fn copy_sub_literals_simd(
    mut dst: *mut u8,
    mut lit: *const u8,
    rep0: usize,
    len: usize,
) {
    unsafe {
        #[cfg(target_arch = "aarch64")]
        if rep0 >= 16 {
            let mut pred = dst.sub(rep0);
            let a = vld1q_u8(lit);
            let b = vld1q_u8(pred);
            vst1q_u8(dst, vaddq_u8(a, b));
            if len > 16 {
                let end = dst.add(len);
                dst = dst.add(16);
                lit = lit.add(16);
                pred = pred.add(16);
                while dst < end {
                    let a = vld1q_u8(lit);
                    let b = vld1q_u8(pred);
                    vst1q_u8(dst, vaddq_u8(a, b));
                    dst = dst.add(16);
                    lit = lit.add(16);
                    pred = pred.add(16);
                }
            }
            return;
        }

        for i in 0..len {
            *dst.add(i) = (*lit.add(i)).wrapping_add(*dst.add(i).sub(rep0));
        }
    }
}
