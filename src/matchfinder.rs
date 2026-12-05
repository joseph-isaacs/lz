// SPDX-License-Identifier: Apache-2.0

//! Continuous-window PVLZ matchfinders (`Fast`, `Balanced`, `High`, `Optimal`), optimal DP, and sequence sinks.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::inline_always,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use crate::column::LzPivcoEncoder;
use crate::column::MIN_MATCH;
use crate::column::PVLZ_MAX_OF_CODE;
use crate::column::PVLZ_WIN_FAST;
use crate::column::PVLZ_WIN_OPT;
use crate::column::WILDCOPY_SLACK;
use crate::column::approx_entropy_bytes;
use crate::error::Result;
use crate::error::lz_ensure;
use crate::simd::common_prefix_len_fast;
use crate::simd::match_row_tags16;
use crate::simd::read_u32_le_ptr;
use crate::simd::read_u64_le_ptr;

// PVLZ v7 Log2 Bit-Exact Sequence Coder & Continuous-Window Matchfinders
// ============================================================================

/// `1 KiB` L1 lookup table mapping `tok = (ll_code4 << 4) | ml_code4` to:
/// - `bits 0..8`: `ll_base` (`0..=134`)
/// - `bits 8..16`: `ml_base` (`MIN_MATCH + 0..=134` = `4..=138`)
/// - `bits 16..20`: `ll_nb` (`0..=7`)
/// - `bits 20..24`: `ml_nb` (`0..=7`)
/// - `bit 31`: `1` if `ll_code4 == 15 || ml_code4 == 15` (`extra_len` overflow, `>= 262`).
pub(crate) const PVLZ_MIN_MATCH: usize = 3;

pub(crate) static PVLZ_TOK_TAB: [u64; 256] = {
    const fn code4_spec(c: usize) -> (u64, u64) {
        if c < 8 {
            (c as u64, 0)
        } else if c < 15 {
            let nb = (c - 7) as u64;
            ((1u64 << nb) + 6, nb)
        } else {
            (255, 0)
        }
    }
    let mut t = [0u64; 256];
    let mut tok = 0usize;
    while tok < 256 {
        let lc = tok >> 4;
        let mc = tok & 0x0F;
        let (lb, lnb) = code4_spec(lc);
        let (mb, mnb) = code4_spec(mc);
        let lmask = (1u64 << lnb) - 1;
        let mmask = (1u64 << mnb) - 1;
        let slow = if lc == 15 || mc == 15 { 1u64 << 63 } else { 0 };
        let mb_adj = if mc < 15 {
            mb + (PVLZ_MIN_MATCH as u64)
        } else {
            255
        };
        t[tok] = lb
            | (mb_adj << 8)
            | (lmask << 16)
            | (mmask << 24)
            | (lnb << 32)
            | ((lnb + mnb) << 36)
            | slow;
        tok += 1;
    }
    t
};

pub(crate) static LEN_CODE4_LUT: [u16; 262] = {
    let mut t = [0u16; 262];
    let mut val = 0usize;
    while val < 8 {
        t[val] = val as u16;
        val += 1;
    }
    while val < 262 {
        let v = val - 6;
        let nb = v.ilog2() as u16;
        let base = (1usize << nb) + 6;
        let extra = (val - base) as u16;
        t[val] = (7 + nb) | (nb << 4) | (extra << 8);
        val += 1;
    }
    t
};

#[cold]
#[inline(never)]
pub(crate) fn encode_len_code4_overflow(val: usize, extra_len: &mut Vec<u8>) -> (u8, u64, u32) {
    let rem = val - 262;
    if rem < 255 {
        extra_len.push(rem as u8);
    } else {
        extra_len.push(255);
        extra_len.extend_from_slice(&(rem as u32).to_le_bytes());
    }
    (15, 0, 0)
}

#[inline(always)]
pub(crate) fn encode_len_code4(val: usize, extra_len: &mut Vec<u8>) -> (u8, u64, u32) {
    if val < 262 {
        let packed = unsafe { *LEN_CODE4_LUT.get_unchecked(val) };
        let c = (packed & 0x0F) as u8;
        let nb = u32::from((packed >> 4) & 0x0F);
        let extra = u64::from(packed >> 8);
        (c, extra, nb)
    } else {
        encode_len_code4_overflow(val, extra_len)
    }
}

#[inline(always)]
pub(crate) fn promote_rep4(rep: &mut [usize; 4], r_idx: usize) -> usize {
    let r = rep[r_idx];
    let r0 = rep[0];
    let r1 = rep[1];
    let r2 = rep[2];
    rep[3] = if r_idx == 3 { r2 } else { rep[3] };
    rep[2] = if r_idx >= 2 { r1 } else { r2 };
    rep[1] = if r_idx >= 1 { r0 } else { r1 };
    rep[0] = r;
    r
}

#[inline(always)]
pub(crate) fn append_sub_literals(
    sub_lits: &mut Vec<u8>,
    slice: &[u8],
    start: usize,
    end: usize,
    lit_rep0: usize,
) {
    let len = end - start;
    if len == 0 {
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if start >= lit_rep0 {
        use core::arch::aarch64::vld1q_u8;
        use core::arch::aarch64::vst1q_u8;
        use core::arch::aarch64::vsubq_u8;
        let old = sub_lits.len();
        if len <= 16 && old + 16 <= sub_lits.capacity() && start + 16 <= slice.len() {
            unsafe {
                let sp = slice.as_ptr();
                let dp = sub_lits.as_mut_ptr().add(old);
                vst1q_u8(
                    dp,
                    vsubq_u8(vld1q_u8(sp.add(start)), vld1q_u8(sp.add(start - lit_rep0))),
                );
                sub_lits.set_len(old + len);
            }
            return;
        }
        if len >= 16 {
            sub_lits.resize(old + len, 0);
            let sp = slice.as_ptr();
            let dp = unsafe { sub_lits.as_mut_ptr().add(old) };
            let mut k = 0usize;
            while k + 16 <= len {
                unsafe {
                    let v = vld1q_u8(sp.add(start + k));
                    let p = vld1q_u8(sp.add(start + k - lit_rep0));
                    vst1q_u8(dp.add(k), vsubq_u8(v, p));
                }
                k += 16;
            }
            while k < len {
                let cur = start + k;
                unsafe {
                    *dp.add(k) = slice[cur].wrapping_sub(slice[cur - lit_rep0]);
                }
                k += 1;
            }
            return;
        }
    }
    sub_lits.reserve(len);
    for cur in start..end {
        let pred = if cur >= lit_rep0 {
            slice[cur - lit_rep0]
        } else {
            0
        };
        sub_lits.push(slice[cur].wrapping_sub(pred));
    }
}

pub(crate) struct PvlzBitSink<'a> {
    literals: &'a mut Vec<u8>,
    sub_literals: &'a mut Vec<u8>,
    track_sub: bool,
    sub_checked: bool,
    b_start: usize,
    seq_tok: &'a mut Vec<u8>,
    seq_of: &'a mut Vec<u8>,
    raw_bits: &'a mut Vec<u8>,
    extra_len: &'a mut Vec<u8>,
    lit_base: *mut u8,
    lit_ptr: *mut u8,
    tok_base: *mut u8,
    tok_ptr: *mut u8,
    of_ptr: *mut u8,
    rb_base: *mut u8,
    rb_ptr: *mut u8,
    bit_acc: u64,
    bit_cnt: u32,
}

impl<'a> PvlzBitSink<'a> {
    pub(crate) fn new(
        enc: &'a mut LzPivcoEncoder,
        b_start: usize,
        block_len: usize,
        track_sub: bool,
    ) -> Self {
        let max_seqs = block_len / PVLZ_MIN_MATCH + 16;
        enc.literals.clear();
        enc.sub_literals.clear();
        enc.seq_tok_buf.clear();
        enc.seq_of_buf.clear();
        enc.raw_bits_buf.clear();
        enc.extra_len_buf.clear();
        enc.literals.reserve(block_len + 32);
        if track_sub {
            enc.sub_literals.reserve(block_len + 32);
        }
        enc.seq_tok_buf.reserve(max_seqs);
        enc.seq_of_buf.reserve(max_seqs);
        enc.raw_bits_buf.reserve(max_seqs * 8 + 32);
        let lit_base = enc.literals.as_mut_ptr();
        let tok_base = enc.seq_tok_buf.as_mut_ptr();
        let of_base = enc.seq_of_buf.as_mut_ptr();
        let rb_base = enc.raw_bits_buf.as_mut_ptr();
        Self {
            literals: &mut enc.literals,
            sub_literals: &mut enc.sub_literals,
            track_sub,
            sub_checked: false,
            b_start,
            seq_tok: &mut enc.seq_tok_buf,
            seq_of: &mut enc.seq_of_buf,
            raw_bits: &mut enc.raw_bits_buf,
            extra_len: &mut enc.extra_len_buf,
            lit_base,
            lit_ptr: lit_base,
            tok_base,
            tok_ptr: tok_base,
            of_ptr: of_base,
            rb_base,
            rb_ptr: rb_base,
            bit_acc: 0,
            bit_cnt: 0,
        }
    }

    #[cold]
    #[inline(never)]
    fn check_sub_pilot(&mut self) {
        self.sub_checked = true;
        let lit_len = unsafe { self.lit_ptr.offset_from(self.lit_base) as usize };
        unsafe {
            self.literals.set_len(lit_len);
        }
        let n = self.sub_literals.len();
        let step = (n / 128).max(1);
        let mut h_raw = [0u32; 256];
        let mut h_sub = [0u32; 256];
        let mut cnt = 0usize;
        let mut k = 0usize;
        while k < n {
            h_raw[usize::from(self.literals[k])] += 1;
            h_sub[usize::from(self.sub_literals[k])] += 1;
            cnt += 1;
            k += step;
        }
        let est_raw = approx_entropy_bytes(&h_raw, cnt);
        let est_sub = approx_entropy_bytes(&h_sub, cnt);
        if est_sub + 4 >= est_raw {
            self.track_sub = false;
        }
    }

    #[inline(always)]
    pub(crate) fn emit_seq(
        &mut self,
        slice: &[u8],
        anchor: usize,
        pos: usize,
        mlen: usize,
        off: usize,
        rep_idx: Option<u8>,
        rep: &mut [usize; 4],
    ) {
        let ll = pos - anchor;
        let lit_rep0 = rep[0];
        if ll <= 16 && anchor + 16 <= slice.len() {
            unsafe {
                let chunk = slice.as_ptr().add(anchor).cast::<u128>().read_unaligned();
                self.lit_ptr.cast::<u128>().write_unaligned(chunk);
                self.lit_ptr = self.lit_ptr.add(ll);
            }
        } else if ll > 0 {
            unsafe {
                core::ptr::copy_nonoverlapping(slice.as_ptr().add(anchor), self.lit_ptr, ll);
                self.lit_ptr = self.lit_ptr.add(ll);
            }
        }
        if self.track_sub && ll > 0 {
            append_sub_literals(self.sub_literals, slice, anchor, pos, lit_rep0);
            if !self.sub_checked && self.sub_literals.len() >= 512 {
                self.check_sub_pilot();
            }
        }
        let (ll_c, ll_ex, ll_nb) = encode_len_code4(ll, self.extra_len);
        let (ml_c, ml_ex, ml_nb) = encode_len_code4(mlen - PVLZ_MIN_MATCH, self.extra_len);

        let shift_rep = u8::from(ll == 0 && pos > self.b_start);
        let (of_code, of_ex, of_nb) = if let Some(r_idx) = rep_idx {
            debug_assert!(r_idx >= shift_rep && r_idx < shift_rep + 3);
            promote_rep4(rep, usize::from(r_idx));
            (r_idx - shift_rep, 0u64, 0u32)
        } else {
            rep[3] = rep[2];
            rep[2] = rep[1];
            rep[1] = rep[0];
            rep[0] = off;
            encode_pvlz_off(off)
        };

        unsafe {
            *self.tok_ptr = (ll_c << 4) | ml_c;
            self.tok_ptr = self.tok_ptr.add(1);
            *self.of_ptr = of_code;
            self.of_ptr = self.of_ptr.add(1);
        }

        // Branchless byte-granular bit draining (`bit_cnt <= 7`, `total_nb <= 37` -> `<= 44 < 64`).
        let total_nb = ll_nb + ml_nb + of_nb;
        let packed = ll_ex | (ml_ex << ll_nb) | (of_ex << (ll_nb + ml_nb));
        self.bit_acc |= packed << self.bit_cnt;
        self.bit_cnt += total_nb;
        unsafe {
            self.rb_ptr
                .cast::<u64>()
                .write_unaligned(self.bit_acc.to_le());
            let out_bytes = (self.bit_cnt >> 3) as usize;
            self.rb_ptr = self.rb_ptr.add(out_bytes);
            self.bit_acc >>= out_bytes << 3;
            self.bit_cnt &= 7;
        }
    }

    #[inline]
    pub(crate) fn finish(
        self,
        slice: &[u8],
        anchor: usize,
        b_end: usize,
        cur_rep0: usize,
    ) -> usize {
        unsafe {
            let lit_len = self.lit_ptr.offset_from(self.lit_base) as usize;
            self.literals.set_len(lit_len);
            let n_seqs = self.tok_ptr.offset_from(self.tok_base) as usize;
            self.seq_tok.set_len(n_seqs);
            self.seq_of.set_len(n_seqs);
            let rb_len = self.rb_ptr.offset_from(self.rb_base) as usize;
            self.raw_bits.set_len(rb_len);
        }
        if anchor < b_end {
            self.literals.extend_from_slice(&slice[anchor..b_end]);
            if self.track_sub {
                append_sub_literals(self.sub_literals, slice, anchor, b_end, cur_rep0);
            }
        }
        if self.bit_cnt > 0 {
            self.raw_bits.push(self.bit_acc as u8);
        }
        self.seq_tok.len()
    }
}

/// Zero-bitshift columnar byte-aligned sequence sink for `PVLZ-Fast` (`mode = 12`):
/// - `tok`: `(ll4 << 4) | ml4`, `ll4/ml4 == 15` -> varbyte in `extra_ll`/`extra_ml`
/// - `of_hi`: `0..=2` rep, `3..=34` direct `1..=32`, `35..=98` 1B `of_extra`, `99..=162` 2B `of_extra`
pub(crate) struct PvlzColSink<'a> {
    literals: &'a mut Vec<u8>,
    seq_tok: &'a mut Vec<u8>,
    seq_of: &'a mut Vec<u8>,
    of_extra: &'a mut Vec<u8>,
    extra_ll: &'a mut Vec<u8>,
    extra_ml: &'a mut Vec<u8>,
    lit_base: *mut u8,
    lit_ptr: *mut u8,
    tok_base: *mut u8,
    tok_ptr: *mut u8,
    of_ptr: *mut u8,
    oe_base: *mut u8,
    oe_ptr: *mut u8,
}

#[inline(always)]
pub(crate) fn push_col_varbyte(buf: &mut Vec<u8>, mut v: usize) {
    while v >= 128 {
        buf.push(((v & 0x7F) as u8) | 0x80);
        v >>= 7;
    }
    buf.push(v as u8);
}

#[inline(always)]
pub(crate) unsafe fn read_col_varbyte_ptr(p: &mut *const u8, end: *const u8) -> Option<u32> {
    unsafe {
        if *p >= end {
            return None;
        }
        let b0 = u32::from(**p);
        *p = (*p).add(1);
        if b0 < 128 {
            return Some(b0);
        }
        let mut val = b0 & 0x7F;
        let mut shift = 7u32;
        loop {
            if *p >= end || shift > 28 {
                return None;
            }
            let b = u32::from(**p);
            *p = (*p).add(1);
            val |= (b & 0x7F) << shift;
            if b < 128 {
                return Some(val);
            }
            shift += 7;
        }
    }
}

#[inline(always)]
pub(crate) fn read_col_varbyte_checked(buf: &[u8], pos: &mut usize) -> Result<usize> {
    let mut val = 0usize;
    let mut shift = 0u32;
    loop {
        lz_ensure!(
            *pos < buf.len() && shift <= 28,
            "Truncated PVLZ-Col varbyte"
        );
        let b = usize::from(buf[*pos]);
        *pos += 1;
        val |= (b & 0x7F) << shift;
        if b < 128 {
            return Ok(val);
        }
        shift += 7;
    }
}

impl<'a> PvlzColSink<'a> {
    #[inline]
    pub(crate) fn new(enc: &'a mut LzPivcoEncoder, block_len: usize) -> Self {
        let max_seqs = block_len / 4 + 8;
        enc.literals.clear();
        enc.literals.reserve(block_len + WILDCOPY_SLACK + 16);
        enc.seq_tok_buf.clear();
        enc.seq_tok_buf.reserve(max_seqs);
        enc.seq_of_buf.clear();
        enc.seq_of_buf.reserve(max_seqs);
        enc.raw_bits_buf.clear();
        enc.raw_bits_buf.reserve(max_seqs * 2 + 32);
        enc.extra_len_buf.clear();
        enc.sub_literals.clear();
        let lit_base = enc.literals.as_mut_ptr();
        let tok_base = enc.seq_tok_buf.as_mut_ptr();
        let of_ptr = enc.seq_of_buf.as_mut_ptr();
        let oe_base = enc.raw_bits_buf.as_mut_ptr();
        Self {
            literals: &mut enc.literals,
            seq_tok: &mut enc.seq_tok_buf,
            seq_of: &mut enc.seq_of_buf,
            of_extra: &mut enc.raw_bits_buf,
            extra_ll: &mut enc.extra_len_buf,
            extra_ml: &mut enc.sub_literals,
            lit_base,
            lit_ptr: lit_base,
            tok_base,
            tok_ptr: tok_base,
            of_ptr,
            oe_base,
            oe_ptr: oe_base,
        }
    }

    #[inline(always)]
    pub(crate) fn emit_seq(
        &mut self,
        slice: &[u8],
        anchor: usize,
        pos: usize,
        mlen: usize,
        off: usize,
        rep_idx: Option<u8>,
        rep: &mut [usize; 4],
    ) {
        let ll = pos - anchor;
        if ll > 0 {
            unsafe {
                let sp = slice.as_ptr().add(anchor);
                if ll <= 16 && anchor + 16 <= slice.len() {
                    self.lit_ptr
                        .cast::<u128>()
                        .write_unaligned(sp.cast::<u128>().read_unaligned());
                } else {
                    core::ptr::copy_nonoverlapping(sp, self.lit_ptr, ll);
                }
                self.lit_ptr = self.lit_ptr.add(ll);
            }
        }
        let ll4 = ll.min(15);
        let ml4 = (mlen - 4).min(15);
        unsafe {
            *self.tok_ptr = ((ll4 as u8) << 4) | (ml4 as u8);
            self.tok_ptr = self.tok_ptr.add(1);
        }
        if ll4 == 15 {
            push_col_varbyte(self.extra_ll, ll - 15);
        }
        if ml4 == 15 {
            push_col_varbyte(self.extra_ml, mlen - 19);
        }

        let of_code = if let Some(ri) = rep_idx
            && ri < 3
        {
            if ri == 1 {
                rep[1] = rep[0];
                rep[0] = off;
            } else if ri == 2 {
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = off;
            }
            ri
        } else if off == rep[0] {
            0
        } else if off == rep[1] {
            rep[1] = rep[0];
            rep[0] = off;
            1
        } else if off == rep[2] {
            rep[2] = rep[1];
            rep[1] = rep[0];
            rep[0] = off;
            2
        } else {
            rep[3] = rep[2];
            rep[2] = rep[1];
            rep[1] = rep[0];
            rep[0] = off;
            let om1 = off - 1;
            if om1 < 32 {
                (3 + om1) as u8
            } else if om1 < 16_384 {
                unsafe {
                    *self.oe_ptr = om1 as u8;
                    self.oe_ptr = self.oe_ptr.add(1);
                }
                (35 + (om1 >> 8)) as u8
            } else {
                unsafe {
                    self.oe_ptr
                        .cast::<u16>()
                        .write_unaligned((om1 as u16).to_le());
                    self.oe_ptr = self.oe_ptr.add(2);
                }
                (99 + (om1 >> 16)) as u8
            }
        };
        unsafe {
            *self.of_ptr = of_code;
            self.of_ptr = self.of_ptr.add(1);
        }
    }

    #[inline]
    pub(crate) fn finish(self, slice: &[u8], anchor: usize, b_end: usize) -> usize {
        unsafe {
            let lit_len = self.lit_ptr.offset_from(self.lit_base) as usize;
            self.literals.set_len(lit_len);
            let n_seqs = self.tok_ptr.offset_from(self.tok_base) as usize;
            self.seq_tok.set_len(n_seqs);
            self.seq_of.set_len(n_seqs);
            let oe_len = self.oe_ptr.offset_from(self.oe_base) as usize;
            self.of_extra.set_len(oe_len);
        }
        if anchor < b_end {
            self.literals.extend_from_slice(&slice[anchor..b_end]);
        }
        self.seq_tok.len()
    }
}

/// `49`-symbol 1-bit sub-bucketed `PVLZ` offset code (`0..=48`):
/// - `0..=2`: Kraken `rep[0..3]` (`0` raw bits)
/// - `3..=4`: exact `off = 1..=2` (`0` raw bits)
/// - `5..=48`: `off >= 3`, `v = off + 1`, `nb = v.ilog2() - 1`, `mant1 = (v >> nb) & 1`,
///   `oc = 5 + ((nb - 1) << 1) + mant1`, `ex = v & ((1 << nb) - 1)` (`nb` raw bits; in NEON
///   `nb = vqsubq_u8(oc, 3) >> 1` for all `oc in 0..=48`!).
#[inline(always)]
pub(crate) const fn encode_pvlz_off(off: usize) -> (u8, u64, u32) {
    debug_assert!(off >= 1);
    if off <= 2 {
        ((off + 2) as u8, 0, 0)
    } else {
        let v = off + 1;
        let nb = v.ilog2() - 1;
        let mant1 = ((v >> nb) & 1) as u8;
        let ex = (v as u64) & ((1u64 << nb) - 1);
        (5 + (((nb as u8) - 1) << 1) + mant1, ex, nb)
    }
}

#[inline(always)]
pub(crate) const fn pvlz_off_code_only(off: usize) -> u8 {
    if off <= 2 {
        (off + 2) as u8
    } else {
        let v = off + 1;
        let nb = v.ilog2() - 1;
        let mant1 = ((v >> nb) & 1) as u8;
        5 + (((nb as u8) - 1) << 1) + mant1
    }
}

pub(crate) static PVLZ_OFF_TAB: [u64; 256] = {
    let mut t = [0u64; 256];
    t[3] = 1;
    t[4] = 2;
    let mut oc = 5usize;
    while oc <= PVLZ_MAX_OF_CODE as usize {
        let adj = oc - 5;
        let nb = (adj >> 1) + 1;
        let base = ((2 | (adj & 1)) << nb) - 1;
        let mask = (1u64 << nb) - 1;
        t[oc] = (base as u64) | (mask << 26) | ((nb as u64) << 50);
        oc += 1;
    }
    t
};

#[inline(always)]
pub(crate) fn decode_pvlz_off(oc: u8, word: u64, shift: usize) -> (usize, usize) {
    let entry = unsafe { *PVLZ_OFF_TAB.get_unchecked(usize::from(oc)) };
    let base = (entry & 0x03FF_FFFF) as usize;
    let mask = ((entry >> 26) & 0x00FF_FFFF) as usize;
    let nb = (entry >> 50) as usize;
    let ex = ((word >> shift) as usize) & mask;
    (base + ex, nb)
}

/// Per-`128 KiB` block empirical quarter-bit cost table (`336 B` L1-resident) built from prior
/// block `PivcoTree` code lengths (or a `512`-sample strided histogram on block 0).
pub(crate) struct PvlzPriceModel {
    pub(crate) lit_tab: [u8; 256],
    of_tab: [u8; 50],
    of_lg2: [u8; 24],
    avg_lit: u8,
}

impl PvlzPriceModel {
    pub(crate) fn build(
        slice: &[u8],
        b_start: usize,
        b_end: usize,
        lit_qbits: isize,
        enc: &LzPivcoEncoder,
    ) -> Self {
        let avg_q = (lit_qbits.clamp(18, 32)) as u8;
        let mut lit_q = [avg_q; 256];

        let mut cnt = [0u32; 256];
        let mut total = 0u32;
        if b_end - b_start >= 512 {
            let block = &slice[b_start..b_end];
            let step = (block.len() / 4096).max(1);
            let mut k = 0usize;
            while k < block.len() {
                cnt[usize::from(block[k])] += 1;
                total += 1;
                k += step;
            }
        }

        let mut used_prev = false;
        if !enc.pvlz_prev_was_litsub
            && let Some(prev_lit) = enc.pvlz_prev_trees[0].as_ref()
            && prev_lit.tree.rank_to_sym().len() >= 2
        {
            let mut missing = 0u32;
            if total > 0 {
                for (b, &c) in cnt.iter().enumerate() {
                    if c > 0 && prev_lit.lens[b] == 0 {
                        missing += c;
                    }
                }
            }
            // Reject stale cross-block literal prices on regime shift (>8.3% unseen bytes).
            if total == 0 || missing * 12 <= total {
                for (b, dst) in lit_q.iter_mut().enumerate() {
                    let l = prev_lit.lens[b];
                    *dst = if l > 0 { (l * 4).clamp(4, 42) } else { 42 };
                }
                used_prev = true;
            }
        }
        if !used_prev && total > 0 {
            let t_lg = total.max(2).ilog2();
            let t_frac = if t_lg >= 2 {
                (total >> (t_lg - 2)) & 3
            } else {
                0
            };
            let tot_lg4 = (t_lg * 4 + t_frac) as u8;
            for (b, dst) in lit_q.iter_mut().enumerate() {
                let c = cnt[b];
                *dst = if c == 0 {
                    42
                } else {
                    let c_lg = c.ilog2();
                    let c_frac = if c_lg >= 2 { (c >> (c_lg - 2)) & 3 } else { 0 };
                    let c_lg4 = (c_lg * 4 + c_frac) as u8;
                    tot_lg4.saturating_sub(c_lg4).clamp(4, 42)
                };
            }
        }

        let mut of_q = [0u8; 50];
        if let Some(prev_of) = enc.pvlz_prev_trees[2].as_ref()
            && prev_of.tree.rank_to_sym().len() >= 2
        {
            let l0 = prev_of.lens[0];
            of_q[0] = (if l0 > 0 { l0 * 4 } else { 12 }).saturating_add(12);
            for oc in 1..=2usize {
                let l = prev_of.lens[oc];
                of_q[oc] = (if l > 0 { l * 4 } else { 16 }).saturating_add(12);
            }
            for oc in 3..=usize::from(PVLZ_MAX_OF_CODE) {
                let l = prev_of.lens[oc];
                let sym_q = if l > 0 { u16::from(l) * 4 } else { 28 };
                let nb_q = u16::from((oc as u8 - 3) >> 1) * 4;
                of_q[oc] = (sym_q + nb_q + 19).min(255) as u8;
            }
        } else {
            of_q[0] = 20;
            of_q[1] = 25;
            of_q[2] = 26;
            for oc in 3..=usize::from(PVLZ_MAX_OF_CODE) {
                let nb_q = u16::from((oc as u8 - 3) >> 1) * 4;
                of_q[oc] = (39 + nb_q).min(255) as u8;
            }
        }

        let mut of_lg2 = [0u8; 24];
        for (lg, dst) in of_lg2.iter_mut().enumerate() {
            let sample_off = (1usize << lg).max(1);
            *dst = of_q[usize::from(pvlz_off_code_only(sample_off))];
        }

        Self {
            lit_tab: lit_q,
            of_tab: of_q,
            of_lg2,
            avg_lit: avg_q,
        }
    }

    #[inline(always)]
    fn lit4_sav(&self, cur8: u64) -> isize {
        isize::from(self.lit_tab[(cur8 & 0xFF) as usize])
            + isize::from(self.lit_tab[((cur8 >> 8) & 0xFF) as usize])
            + isize::from(self.lit_tab[((cur8 >> 16) & 0xFF) as usize])
            + isize::from(self.lit_tab[((cur8 >> 24) & 0xFF) as usize])
    }

    /// Ultra-fast branchless/loopless match score for `Balanced (L3)` (`0` `lit_tab` reloads when `lit4` is hoisted!).
    #[inline(always)]
    fn gain_fast_pre(&self, lit4: isize, mlen: usize, off: usize, rep_slot: Option<u8>) -> isize {
        let sav = if mlen == 3 {
            lit4 - isize::from(self.avg_lit)
        } else {
            lit4 + ((mlen - MIN_MATCH) as isize) * isize::from(self.avg_lit)
        };
        let ml_m3 = mlen - PVLZ_MIN_MATCH;
        let ml_extra = (((LEN_CODE4_LUT[ml_m3.min(261)] >> 4) & 0x0F) as isize) * 4;
        let of_cost = match rep_slot {
            Some(r) => isize::from(self.of_tab[usize::from(r.min(2))]),
            None => isize::from(self.of_lg2[(off.ilog2() as usize).min(23)]),
        };
        sav - (of_cost + ml_extra)
    }

    #[inline(always)]
    fn gain_fast(&self, cur8: u64, mlen: usize, off: usize, rep_slot: Option<u8>) -> isize {
        self.gain_fast_pre(self.lit4_sav(cur8), mlen, off, rep_slot)
    }

    /// Exact sub-bucket match score for `Optimal (L9)`.
    #[inline(always)]
    fn gain_qbits(
        &self,
        lit4: isize,
        cur8: u64,
        mlen: usize,
        off: usize,
        rep_slot: Option<u8>,
    ) -> isize {
        let sav = if mlen == 3 {
            lit4 - isize::from(self.lit_tab[((cur8 >> 24) & 0xFF) as usize])
        } else if mlen == 4 {
            lit4
        } else if mlen == 5 {
            lit4 + isize::from(self.lit_tab[((cur8 >> 32) & 0xFF) as usize])
        } else {
            lit4 + isize::from(self.lit_tab[((cur8 >> 32) & 0xFF) as usize])
                + ((mlen - 5) as isize) * isize::from(self.avg_lit)
        };
        let ml_m3 = mlen - PVLZ_MIN_MATCH;
        let ml_extra = if ml_m3 < 8 {
            0isize
        } else {
            (ml_m3.saturating_sub(6).ilog2() as isize) * 4
        };
        let oc = match rep_slot {
            Some(r) => usize::from(r.min(2)),
            None => usize::from(pvlz_off_code_only(off)),
        };
        sav - (isize::from(self.of_tab[oc]) + ml_extra)
    }
}

/// `PVLZ` `Fast (L1)`: Single `128 KiB` L1D-resident `32K` rolling hash table with `lit_qbits`
/// small-alphabet `5B` collision guard (`uuid_urns`), `ll == 0` `rep[1]`, and `1 + (misses >> 2)` step!
pub(crate) fn encode_pvlz_block_l1(
    slice: &[u8],
    b_start: usize,
    b_end: usize,
    rep: &mut [usize; 4],
    ht_base: u32,
    lit_qbits: isize,
    enc: &mut LzPivcoEncoder,
) -> usize {
    if lit_qbits <= 19 {
        encode_pvlz_block_l1_inner::<true>(slice, b_start, b_end, rep, ht_base, enc)
    } else {
        encode_pvlz_block_l1_inner::<false>(slice, b_start, b_end, rep, ht_base, enc)
    }
}

static DUMMY_MATCH: [u8; 8] = [0u8; 8];

#[inline(never)]
fn encode_pvlz_block_l1_inner<const HASH5: bool>(
    slice: &[u8],
    b_start: usize,
    b_end: usize,
    rep: &mut [usize; 4],
    ht_base: u32,
    enc: &mut LzPivcoEncoder,
) -> usize {
    #[inline(always)]
    fn hash_l1<const HASH5: bool>(cur8: u64) -> (usize, u8) {
        if HASH5 {
            let h = (cur8 << 24).wrapping_mul(0xCF1B_BCDC_BFA5_635D);
            ((h >> 49) as usize, (h >> 41) as u8)
        } else {
            let h = (cur8 as u32).wrapping_mul(0x9E37_79B1);
            ((h >> 17) as usize, (h >> 9) as u8)
        }
    }

    #[inline(always)]
    fn hash_l1_long(cur8: u64) -> (usize, u8) {
        let h = (cur8 << 16).wrapping_mul(0xCF1B_BCDC_BFA5_635D);
        ((h >> 48) as usize, (h >> 40) as u8)
    }

    let block_len = b_end - b_start;
    if block_len < 16 {
        enc.literals.clear();
        enc.sub_literals.clear();
        enc.seq_tok_buf.clear();
        enc.seq_of_buf.clear();
        enc.raw_bits_buf.clear();
        enc.extra_len_buf.clear();
        enc.literals.extend_from_slice(&slice[b_start..b_end]);
        return 0;
    }

    let max_4b_off = if HASH5 { 256usize } else { 32_768usize };
    let base_ptr = slice.as_ptr();
    let fast_limit = b_end - 8;
    let mut anchor = b_start;
    let mut pos = b_start;
    let mut misses = 0usize;

    let mut ht_vec = core::mem::take(&mut enc.pvlz_l1_ht);
    let mut lht_vec = core::mem::take(&mut enc.pvlz_long_ht);
    let ht = &mut ht_vec[..32_768];
    let lht = &mut lht_vec[..65_536];
    let mut sink = PvlzColSink::new(enc, block_len);

    if rep[0] <= pos {
        let cand = pos - rep[0];
        let diff =
            unsafe { read_u64_le_ptr(base_ptr.add(pos)) ^ read_u64_le_ptr(base_ptr.add(cand)) };
        if (diff as u32) == 0 {
            let mlen = if diff != 0 {
                (diff.trailing_zeros() >> 3) as usize
            } else {
                8 + common_prefix_len_fast(&slice[cand + 8..], &slice[pos + 8..b_end])
            };
            sink.emit_seq(slice, anchor, pos, mlen, rep[0], Some(0), rep);
            pos += mlen;
            anchor = pos;
        }
    }

    while pos < fast_limit {
        let mut match_len = 0usize;
        let mut match_off = 0usize;

        // Dedicated 2-position software-pipelined miss loop (`misses >= 2`, modeled on
        // `zstd_fast.c:261-348`): overlaps 2 independent `ht` loads (`prev0`, `prev1`) with zero
        // `lht` branches during literal runs, then falls through to the unified post-match `rep` loop!
        if misses >= 2 {
            while pos < fast_limit {
                let step = 1 + (misses >> 3);
                let pos1 = pos + step;
                if pos1 >= fast_limit {
                    break;
                }
                let cur8_0 = unsafe { read_u64_le_ptr(base_ptr.add(pos)) };
                let cur8_1 = unsafe { read_u64_le_ptr(base_ptr.add(pos1)) };
                let (h0, tag0) = hash_l1::<HASH5>(cur8_0);
                let (h1, tag1) = hash_l1::<HASH5>(cur8_1);
                let prev0 = ht[h0];
                let prev1 = ht[h1];

                let idx0 = ht_base.wrapping_add(pos as u32) & 0x00FF_FFFF;
                let max_win0 = pos.min(PVLZ_WIN_FAST);
                let off0 = ((idx0.wrapping_sub(prev0)) & 0x00FF_FFFF) as usize;
                let valid0 = (prev0 >> 24) == u32::from(tag0) && off0.wrapping_sub(1) < max_win0;
                ht[h0] = (u32::from(tag0) << 24) | idx0;
                if valid0 {
                    let cand0 = pos - off0;
                    let diff0 = unsafe { cur8_0 ^ read_u64_le_ptr(base_ptr.add(cand0)) };
                    let tz0 = diff0.trailing_zeros();
                    if tz0 >= 40 || (tz0 >= 32 && off0 <= max_4b_off) {
                        if misses <= 3 {
                            let (slh, sltag) = hash_l1_long(cur8_0);
                            lht[slh] = (u32::from(sltag) << 24) | idx0;
                        }
                        match_len = if diff0 != 0 {
                            (tz0 >> 3) as usize
                        } else {
                            8 + common_prefix_len_fast(&slice[cand0 + 8..], &slice[pos + 8..b_end])
                        };
                        match_off = off0;
                        break;
                    }
                }

                misses += 1;
                let idx1 = ht_base.wrapping_add(pos1 as u32) & 0x00FF_FFFF;
                let max_win1 = pos1.min(PVLZ_WIN_FAST);
                let eff_prev1 = if h1 == h0 {
                    (u32::from(tag0) << 24) | idx0
                } else {
                    prev1
                };
                let off1 = ((idx1.wrapping_sub(eff_prev1)) & 0x00FF_FFFF) as usize;
                let valid1 =
                    (eff_prev1 >> 24) == u32::from(tag1) && off1.wrapping_sub(1) < max_win1;
                ht[h1] = (u32::from(tag1) << 24) | idx1;
                if valid1 {
                    let cand1 = pos1 - off1;
                    let diff1 = unsafe { cur8_1 ^ read_u64_le_ptr(base_ptr.add(cand1)) };
                    let tz1 = diff1.trailing_zeros();
                    if tz1 >= 40 || (tz1 >= 32 && off1 <= max_4b_off) {
                        if misses <= 3 {
                            let (slh, sltag) = hash_l1_long(cur8_1);
                            lht[slh] = (u32::from(sltag) << 24) | idx1;
                        }
                        pos = pos1;
                        match_len = if diff1 != 0 {
                            (tz1 >> 3) as usize
                        } else {
                            8 + common_prefix_len_fast(&slice[cand1 + 8..], &slice[pos1 + 8..b_end])
                        };
                        match_off = off1;
                        break;
                    }
                }
                misses += 1;
                pos = pos1 + (1 + (misses >> 3));
            }
            if pos >= fast_limit {
                break;
            }
        }

        if match_len == 0 {
            let cur8 = unsafe { read_u64_le_ptr(base_ptr.add(pos)) };
            let cur_idx = ht_base.wrapping_add(pos as u32) & 0x00FF_FFFF;
            let max_win = pos.min(PVLZ_WIN_FAST);

            // 1. Inline-tag8 `doubleFast` L1 probe: single cache line per table, branchless `csel`
            //    validation, and `lht` pre-loaded before `ht` compare when `misses <= 1` for ARM64 MLP.
            let (h, htag) = hash_l1::<HASH5>(cur8);
            let prev = ht[h];
            ht[h] = (u32::from(htag) << 24) | cur_idx;

            let (lh, ltag, prev_l) = if misses <= 1 {
                let (lh, ltag) = hash_l1_long(cur8);
                let pl = lht[lh];
                (lh, ltag, pl)
            } else {
                (0usize, 0u8, 0u32)
            };

            let off = ((cur_idx.wrapping_sub(prev)) & 0x00FF_FFFF) as usize;
            let valid = (prev >> 24) == u32::from(htag) && off.wrapping_sub(1) < max_win;
            let safe_off = core::hint::select_unpredictable(valid, off, 0);
            let cand_ptr = core::hint::select_unpredictable(
                valid,
                unsafe { base_ptr.add(pos - safe_off) },
                DUMMY_MATCH.as_ptr(),
            );
            let diff = unsafe { cur8 ^ read_u64_le_ptr(cand_ptr) };
            let tz = diff.trailing_zeros();

            if valid && (tz >= 40 || (tz >= 32 && off <= max_4b_off)) {
                if misses <= 3 {
                    let (slh, sltag) = if misses <= 1 {
                        (lh, ltag)
                    } else {
                        hash_l1_long(cur8)
                    };
                    lht[slh] = (u32::from(sltag) << 24) | cur_idx;
                }
                let cand = pos - off;
                match_len = if diff != 0 {
                    (tz >> 3) as usize
                } else {
                    8 + common_prefix_len_fast(&slice[cand + 8..], &slice[pos + 8..b_end])
                };
                match_off = off;
            } else if misses <= 1 {
                lht[lh] = (u32::from(ltag) << 24) | cur_idx;
                let loff = ((cur_idx.wrapping_sub(prev_l)) & 0x00FF_FFFF) as usize;
                let lvalid = (prev_l >> 24) == u32::from(ltag) && loff.wrapping_sub(1) < max_win;
                let lsafe = core::hint::select_unpredictable(lvalid, loff, 0);
                let lcand_ptr = core::hint::select_unpredictable(
                    lvalid,
                    unsafe { base_ptr.add(pos - lsafe) },
                    DUMMY_MATCH.as_ptr(),
                );
                let ldiff = unsafe { cur8 ^ read_u64_le_ptr(lcand_ptr) };
                let ltz = ldiff.trailing_zeros();
                if lvalid && ltz >= 48 {
                    let lcand = pos - loff;
                    match_len = if ldiff != 0 {
                        (ltz >> 3) as usize
                    } else {
                        8 + common_prefix_len_fast(&slice[lcand + 8..], &slice[pos + 8..b_end])
                    };
                    match_off = loff;
                }
            }
        }

        if match_len == 0 {
            misses += 1;
            let step = 1 + (misses >> 3);
            pos += step;
            continue;
        }

        sink.emit_seq(slice, anchor, pos, match_len, match_off, None, rep);
        let end = pos + match_len;
        if match_len >= 6 && end <= fast_limit {
            let t_pos = end - 2;
            let t8 = unsafe { read_u64_le_ptr(base_ptr.add(t_pos)) };
            let t_idx = ht_base.wrapping_add(t_pos as u32) & 0x00FF_FFFF;
            let (th, ttag) = hash_l1::<HASH5>(t8);
            ht[th] = (u32::from(ttag) << 24) | t_idx;
        }
        pos = end;
        anchor = pos;

        // Post-match rep loop (modeled on `zstd_fast.c:410-420`): checks `ll == 0` `rep[1]` and
        // `ll == 1` `rep[0]` right after a match, removing `if misses == 0` from the miss loop!
        while pos < fast_limit {
            let pcur8 = unsafe { read_u64_le_ptr(base_ptr.add(pos)) };
            let r1 = rep[1];
            if pos > b_start && r1 <= pos {
                let rc1 = pos - r1;
                let d1 = unsafe { pcur8 ^ read_u64_le_ptr(base_ptr.add(rc1)) };
                if (d1 as u32) == 0 {
                    let rlen = if d1 != 0 {
                        (d1.trailing_zeros() >> 3) as usize
                    } else {
                        8 + common_prefix_len_fast(&slice[rc1 + 8..], &slice[pos + 8..b_end])
                    };
                    let pidx = ht_base.wrapping_add(pos as u32) & 0x00FF_FFFF;
                    let (ph, ptag) = hash_l1::<HASH5>(pcur8);
                    ht[ph] = (u32::from(ptag) << 24) | pidx;
                    let (plh, pltag) = hash_l1_long(pcur8);
                    lht[plh] = (u32::from(pltag) << 24) | pidx;
                    sink.emit_seq(slice, anchor, pos, rlen, r1, Some(1), rep);
                    let rend = pos + rlen;
                    if rlen >= 6 && rend <= fast_limit {
                        let t_pos = rend - 2;
                        let t8 = unsafe { read_u64_le_ptr(base_ptr.add(t_pos)) };
                        let t_idx = ht_base.wrapping_add(t_pos as u32) & 0x00FF_FFFF;
                        let (th, ttag) = hash_l1::<HASH5>(t8);
                        ht[th] = (u32::from(ttag) << 24) | t_idx;
                    }
                    pos = rend;
                    anchor = pos;
                    continue;
                }
            }
            let r0 = rep[0];
            if r0 <= pos + 1 {
                let rcand = pos + 1 - r0;
                let r4 = unsafe { read_u32_le_ptr(base_ptr.add(rcand)) };
                if ((pcur8 >> 8) as u32) == r4 {
                    let pidx = ht_base.wrapping_add(pos as u32) & 0x00FF_FFFF;
                    let (ph, ptag) = hash_l1::<HASH5>(pcur8);
                    ht[ph] = (u32::from(ptag) << 24) | pidx;
                    let (plh, pltag) = hash_l1_long(pcur8);
                    lht[plh] = (u32::from(pltag) << 24) | pidx;
                    let p1 = pos + 1;
                    let rdiff = unsafe {
                        read_u64_le_ptr(base_ptr.add(p1)) ^ read_u64_le_ptr(base_ptr.add(rcand))
                    };
                    let rlen = if rdiff != 0 {
                        (rdiff.trailing_zeros() >> 3) as usize
                    } else {
                        8 + common_prefix_len_fast(&slice[rcand + 8..], &slice[p1 + 8..b_end])
                    };
                    sink.emit_seq(slice, anchor, p1, rlen, r0, Some(0), rep);
                    let rend = p1 + rlen;
                    if rlen >= 6 && rend <= fast_limit {
                        let t_pos = rend - 2;
                        let t8 = unsafe { read_u64_le_ptr(base_ptr.add(t_pos)) };
                        let t_idx = ht_base.wrapping_add(t_pos as u32) & 0x00FF_FFFF;
                        let (th, ttag) = hash_l1::<HASH5>(t8);
                        ht[th] = (u32::from(ttag) << 24) | t_idx;
                        let (tlh, tltag) = hash_l1_long(t8);
                        lht[tlh] = (u32::from(tltag) << 24) | t_idx;
                    }
                    pos = rend;
                    anchor = pos;
                    continue;
                }
            }
            break;
        }
        misses = 0;
    }

    let n_seqs = sink.finish(slice, anchor, b_end);
    enc.pvlz_l1_ht = ht_vec;
    enc.pvlz_long_ht = lht_vec;
    n_seqs
}

/// `PVLZ` `Balanced (L3)`: 2-way `64K x 2` `4B` short + 2-way `64K x 2` `6B` `4 MiB` long dual
/// hash with Kraken `rep[0..3]`, empirical `PvlzPriceModel`, and deduplicated `rep0` lookahead.
pub(crate) fn encode_pvlz_block_l3(
    slice: &[u8],
    b_start: usize,
    b_end: usize,
    rep: &mut [usize; 4],
    ht_base: u32,
    lit_qbits: isize,
    track_sub: bool,
    enc: &mut LzPivcoEncoder,
) -> usize {
    let block_len = b_end - b_start;
    if block_len < 16 {
        enc.literals.clear();
        enc.sub_literals.clear();
        enc.seq_tok_buf.clear();
        enc.seq_of_buf.clear();
        enc.raw_bits_buf.clear();
        enc.extra_len_buf.clear();
        enc.literals.extend_from_slice(&slice[b_start..b_end]);
        return 0;
    }

    let price = PvlzPriceModel::build(slice, b_start, b_end, lit_qbits, enc);
    let base_ptr = slice.as_ptr();
    let fast_limit = b_end - 8;
    let mut anchor = b_start;
    let mut pos = b_start;
    let mut misses = 0usize;

    let mut sht_vec = core::mem::take(&mut enc.pvlz_short_ht);
    let mut lht_vec = core::mem::take(&mut enc.pvlz_long_ht);
    let sht = &mut sht_vec[..131_072]; // 64K x 2-way (`512 KiB` L2-resident, inline tag8!)
    let lht = &mut lht_vec[..131_072]; // 128K 1-way (`512 KiB` L2-resident, inline tag8!)
    let mut sink = PvlzColSink::new(enc, block_len);
    let _ = track_sub;

    if rep[0] <= pos {
        let cand = pos - rep[0];
        let diff =
            unsafe { read_u64_le_ptr(base_ptr.add(pos)) ^ read_u64_le_ptr(base_ptr.add(cand)) };
        if (diff as u32) == 0 {
            let mlen = if diff != 0 {
                (diff.trailing_zeros() >> 3) as usize
            } else {
                8 + common_prefix_len_fast(&slice[cand + 8..], &slice[pos + 8..b_end])
            };
            sink.emit_seq(slice, anchor, pos, mlen, rep[0], Some(0), rep);
            pos += mlen;
            anchor = pos;
        }
    }

    let max_4b_off = if lit_qbits <= 19 {
        512usize
    } else {
        65_536usize
    };

    while pos < fast_limit {
        let mut cur8 = 0u64;
        let mut val_s0 = false;
        let mut val_s1 = false;
        let mut val_l0 = false;
        let mut off_s0 = 0usize;
        let mut off_s1 = 0usize;
        let mut off_l0 = 0usize;
        let mut preloaded = false;
        let r0 = rep[0];

        // Dedicated 2-position software-pipelined miss loop (`misses >= 2`): issues all 6 table
        // loads (`lht[lh0]`, `lht[lh1]`, `sht[sslot0..+2]`, `sht[sslot1..+2]`) upfront for ARM64
        // MLP, breaking to candidate scoring on the first tag hit (`0.000x` ratio loss!).
        if misses >= 2 {
            while pos < fast_limit {
                let step0 = 1 + (misses >> 4);
                let pos1 = pos + step0;
                if pos1 >= fast_limit {
                    break;
                }
                let c8_0 = unsafe { read_u64_le_ptr(base_ptr.add(pos)) };
                let c8_1 = unsafe { read_u64_le_ptr(base_ptr.add(pos1)) };

                let sh0 = (c8_0 as u32).wrapping_mul(0x9E37_79B1);
                let sslot0 = ((sh0 >> 16) as usize) << 1;
                let stag0 = (sh0 >> 8) as u8;
                let lh0_f = (c8_0 << 16).wrapping_mul(0xCF1B_BCDC_BFA5_635D);
                let lh0 = (lh0_f >> 47) as usize;
                let ltag0 = (lh0_f >> 39) as u8;

                let sh1 = (c8_1 as u32).wrapping_mul(0x9E37_79B1);
                let sslot1 = ((sh1 >> 16) as usize) << 1;
                let stag1 = (sh1 >> 8) as u8;
                let lh1_f = (c8_1 << 16).wrapping_mul(0xCF1B_BCDC_BFA5_635D);
                let lh1 = (lh1_f >> 47) as usize;
                let ltag1 = (lh1_f >> 39) as u8;

                let pl0 = lht[lh0];
                let pl1 = lht[lh1];
                let ps0_0 = sht[sslot0];
                let ps0_1 = sht[sslot0 + 1];
                let ps1_0 = sht[sslot1];
                let ps1_1 = sht[sslot1 + 1];

                let idx0 = ht_base.wrapping_add(pos as u32) & 0x00FF_FFFF;
                let ent_l0 = (u32::from(ltag0) << 24) | idx0;
                let ent_s0 = (u32::from(stag0) << 24) | idx0;
                lht[lh0] = ent_l0;
                sht[sslot0 + 1] = ps0_0;
                sht[sslot0] = ent_s0;

                let mw0 = pos.min(PVLZ_WIN_FAST);
                let os0 = ((idx0.wrapping_sub(ps0_0)) & 0x00FF_FFFF) as usize;
                let vs0 = (ps0_0 >> 24) == u32::from(stag0) && os0.wrapping_sub(1) < mw0;
                let os1 = ((idx0.wrapping_sub(ps0_1)) & 0x00FF_FFFF) as usize;
                let vs1 = (ps0_1 >> 24) == u32::from(stag0) && os1.wrapping_sub(1) < mw0;
                let ol0 = ((idx0.wrapping_sub(pl0)) & 0x00FF_FFFF) as usize;
                let vl0 = (pl0 >> 24) == u32::from(ltag0) && ol0.wrapping_sub(1) < mw0;

                if vs0 | vs1 | vl0 {
                    cur8 = c8_0;
                    val_s0 = vs0;
                    val_s1 = vs1;
                    val_l0 = vl0;
                    off_s0 = os0;
                    off_s1 = os1;
                    off_l0 = ol0;
                    preloaded = true;
                    break;
                }

                misses += 1;
                let idx1 = ht_base.wrapping_add(pos1 as u32) & 0x00FF_FFFF;
                let eff_pl1 = if lh1 == lh0 { ent_l0 } else { pl1 };
                let (eff_ps1_0, eff_ps1_1) = if sslot1 == sslot0 {
                    (ent_s0, ps0_0)
                } else {
                    (ps1_0, ps1_1)
                };
                lht[lh1] = (u32::from(ltag1) << 24) | idx1;
                sht[sslot1 + 1] = eff_ps1_0;
                sht[sslot1] = (u32::from(stag1) << 24) | idx1;

                let mw1 = pos1.min(PVLZ_WIN_FAST);
                let os1_0 = ((idx1.wrapping_sub(eff_ps1_0)) & 0x00FF_FFFF) as usize;
                let vs1_0 = (eff_ps1_0 >> 24) == u32::from(stag1) && os1_0.wrapping_sub(1) < mw1;
                let os1_1 = ((idx1.wrapping_sub(eff_ps1_1)) & 0x00FF_FFFF) as usize;
                let vs1_1 = (eff_ps1_1 >> 24) == u32::from(stag1) && os1_1.wrapping_sub(1) < mw1;
                let ol1 = ((idx1.wrapping_sub(eff_pl1)) & 0x00FF_FFFF) as usize;
                let vl1 = (eff_pl1 >> 24) == u32::from(ltag1) && ol1.wrapping_sub(1) < mw1;

                if vs1_0 | vs1_1 | vl1 {
                    pos = pos1;
                    cur8 = c8_1;
                    val_s0 = vs1_0;
                    val_s1 = vs1_1;
                    val_l0 = vl1;
                    off_s0 = os1_0;
                    off_s1 = os1_1;
                    off_l0 = ol1;
                    preloaded = true;
                    break;
                }

                misses += 1;
                pos = pos1 + (1 + (misses >> 4));
            }
            if pos >= fast_limit {
                break;
            }
        }

        if !preloaded {
            cur8 = unsafe { read_u64_le_ptr(base_ptr.add(pos)) };
            let cur_idx = ht_base.wrapping_add(pos as u32) & 0x00FF_FFFF;

            // Check `rep[0]` at `pos + 1` ONLY on the first 2 literal misses right after a match!
            if misses < 2 && r0 <= pos + 1 {
                let rcand = pos + 1 - r0;
                let r4 = unsafe { read_u32_le_ptr(base_ptr.add(rcand)) };
                if ((cur8 >> 8) as u32) == r4 {
                    let sh_f = (cur8 as u32).wrapping_mul(0x9E37_79B1);
                    let sslot = ((sh_f >> 16) as usize) << 1;
                    let stag = (sh_f >> 8) as u8;
                    sht[sslot + 1] = sht[sslot];
                    sht[sslot] = (u32::from(stag) << 24) | cur_idx;
                    let lh_f = (cur8 << 16).wrapping_mul(0xCF1B_BCDC_BFA5_635D);
                    let lh = (lh_f >> 47) as usize;
                    let ltag = (lh_f >> 39) as u8;
                    lht[lh] = (u32::from(ltag) << 24) | cur_idx;

                    let p1 = pos + 1;
                    let rdiff = unsafe {
                        read_u64_le_ptr(base_ptr.add(p1)) ^ read_u64_le_ptr(base_ptr.add(rcand))
                    };
                    let mlen = if rdiff != 0 {
                        (rdiff.trailing_zeros() >> 3) as usize
                    } else {
                        8 + common_prefix_len_fast(&slice[rcand + 8..], &slice[p1 + 8..b_end])
                    };
                    sink.emit_seq(slice, anchor, p1, mlen, r0, Some(0), rep);
                    let end = p1 + mlen;
                    if mlen >= 6 && end <= fast_limit {
                        let t_pos = end - 2;
                        let t8 = unsafe { read_u64_le_ptr(base_ptr.add(t_pos)) };
                        let t_idx = ht_base.wrapping_add(t_pos as u32) & 0x00FF_FFFF;
                        let t_sh = (t8 as u32).wrapping_mul(0x9E37_79B1);
                        let tslot = ((t_sh >> 16) as usize) << 1;
                        let tstag = (t_sh >> 8) as u8;
                        sht[tslot + 1] = sht[tslot];
                        sht[tslot] = (u32::from(tstag) << 24) | t_idx;
                        let t_lh_f = (t8 << 16).wrapping_mul(0xCF1B_BCDC_BFA5_635D);
                        let t_lh = (t_lh_f >> 47) as usize;
                        let tltag = (t_lh_f >> 39) as u8;
                        lht[t_lh] = (u32::from(tltag) << 24) | t_idx;
                    }
                    pos = end;
                    anchor = pos;
                    misses = 0;
                    continue;
                }
            }

            let sh_full = (cur8 as u32).wrapping_mul(0x9E37_79B1);
            let sslot = ((sh_full >> 16) as usize) << 1;
            let stag = (sh_full >> 8) as u8;
            let lh_full = (cur8 << 16).wrapping_mul(0xCF1B_BCDC_BFA5_635D);
            let lh = (lh_full >> 47) as usize;
            let ltag = (lh_full >> 39) as u8;

            let prev_l0 = lht[lh];
            lht[lh] = (u32::from(ltag) << 24) | cur_idx;

            let prev_s0 = sht[sslot];
            let prev_s1 = sht[sslot + 1];
            sht[sslot + 1] = prev_s0;
            sht[sslot] = (u32::from(stag) << 24) | cur_idx;

            let max_win = pos.min(PVLZ_WIN_FAST);
            off_s0 = ((cur_idx.wrapping_sub(prev_s0)) & 0x00FF_FFFF) as usize;
            val_s0 = (prev_s0 >> 24) == u32::from(stag) && off_s0.wrapping_sub(1) < max_win;
            off_s1 = ((cur_idx.wrapping_sub(prev_s1)) & 0x00FF_FFFF) as usize;
            val_s1 = (prev_s1 >> 24) == u32::from(stag) && off_s1.wrapping_sub(1) < max_win;
            off_l0 = ((cur_idx.wrapping_sub(prev_l0)) & 0x00FF_FFFF) as usize;
            val_l0 = (prev_l0 >> 24) == u32::from(ltag) && off_l0.wrapping_sub(1) < max_win;

            if !(val_s0 | val_s1 | val_l0) && misses >= 2 {
                misses += 1;
                pos += 1 + (misses >> 4);
                continue;
            }
        }
        let max_win = pos.min(PVLZ_WIN_FAST);

        let mut lit4_cached: isize = -1;
        let mut best_len = 0usize;
        let mut best_off = 0usize;
        let mut best_rep: Option<u8> = None;
        let mut best_gain = 4isize;

        // 3. Probe `rep[1..3]` (`>= 4B` for `ColLZ-Batch16`) right after a match or on first miss!
        if misses < 2 {
            for (r_idx, &ro) in rep.iter().enumerate().take(3).skip(1) {
                if ro <= max_win {
                    let rcand = pos - ro;
                    let diff = unsafe { cur8 ^ read_u64_le_ptr(base_ptr.add(rcand)) };
                    if diff.trailing_zeros() >= 32 {
                        let mlen = if diff != 0 {
                            (diff.trailing_zeros() >> 3) as usize
                        } else {
                            8 + common_prefix_len_fast(&slice[rcand + 8..], &slice[pos + 8..b_end])
                        };
                        if lit4_cached < 0 {
                            lit4_cached = price.lit4_sav(cur8);
                        }
                        let g = price.gain_fast_pre(lit4_cached, mlen, ro, Some(r_idx as u8));
                        if g > best_gain {
                            best_gain = g;
                            best_len = mlen;
                            best_off = ro;
                            best_rep = Some(r_idx as u8);
                        }
                    }
                }
            }
        }

        // 4. Closest-first: probe 2-way `64K x 2` `4B` short table FIRST!
        if best_len < 24 && (val_s0 | val_s1) {
            for (is_val, off) in [(val_s0, off_s0), (val_s1, off_s1)] {
                if !is_val {
                    continue;
                }
                let cand = pos - off;
                let diff = unsafe { cur8 ^ read_u64_le_ptr(base_ptr.add(cand)) };
                let tz = diff.trailing_zeros();
                if tz >= 40 || (tz >= 32 && off <= max_4b_off) {
                    let mlen = if diff != 0 {
                        (tz >> 3) as usize
                    } else {
                        (8 + common_prefix_len_fast(&slice[cand + 8..], &slice[pos + 8..b_end]))
                            .min(65_535)
                    };
                    if mlen > best_len {
                        if lit4_cached < 0 {
                            lit4_cached = price.lit4_sav(cur8);
                        }
                        let g = price.gain_fast_pre(lit4_cached, mlen, off, None);
                        if g > best_gain {
                            best_gain = g;
                            best_len = mlen;
                            best_off = off;
                            best_rep = None;
                        }
                    }
                }
            }
        }

        // 5. Probe `128K` `6B` long-range table (`<= 4 MiB`) strictly for longer matches!
        if best_len < 24 && val_l0 {
            let cand = pos - off_l0;
            let diff = unsafe { cur8 ^ read_u64_le_ptr(base_ptr.add(cand)) };
            let tz = diff.trailing_zeros();
            if tz >= 48 {
                let mlen = if diff != 0 {
                    (tz >> 3) as usize
                } else {
                    (8 + common_prefix_len_fast(&slice[cand + 8..], &slice[pos + 8..b_end]))
                        .min(65_535)
                };
                if mlen > best_len {
                    if lit4_cached < 0 {
                        lit4_cached = price.lit4_sav(cur8);
                    }
                    let g = price.gain_fast_pre(lit4_cached, mlen, off_l0, None);
                    if g > best_gain {
                        best_gain = g;
                        best_len = mlen;
                        best_off = off_l0;
                        best_rep = None;
                    }
                }
            }
        }

        if best_len < MIN_MATCH {
            misses += 1;
            pos += 1 + (misses >> 4);
            continue;
        }
        misses = 0;

        // 6. Cheap 1-step lookahead at `pos + 1` strictly when `best_len <= 7`!
        if best_len <= 7 && best_rep.is_none() && pos + 1 < fast_limit {
            let p1 = pos + 1;
            let next8 = unsafe { read_u64_le_ptr(base_ptr.add(p1)) };

            let mut skip_to_rep0_p2 = false;
            if best_len <= 5 && r0 <= pos + 2 && pos + 2 < fast_limit {
                let p2 = pos + 2;
                let rc2 = p2 - r0;
                let r4_2 = unsafe { read_u32_le_ptr(base_ptr.add(rc2)) };
                if ((next8 >> 8) as u32) == r4_2 {
                    let p2_8 = unsafe { read_u64_le_ptr(base_ptr.add(p2)) };
                    let rd2 = unsafe { p2_8 ^ read_u64_le_ptr(base_ptr.add(rc2)) };
                    let rlen2 = if rd2 != 0 {
                        (rd2.trailing_zeros() >> 3) as usize
                    } else {
                        8 + common_prefix_len_fast(&slice[rc2 + 8..], &slice[p2 + 8..b_end])
                    };
                    let rg2 = price.gain_fast(p2_8, rlen2, r0, Some(0));
                    if rg2 > best_gain {
                        pos = p2;
                        best_len = rlen2;
                        best_off = r0;
                        best_rep = Some(0);
                        skip_to_rep0_p2 = true;
                    }
                }
            }

            if !skip_to_rep0_p2 {
                let p1_idx = ht_base.wrapping_add(p1 as u32) & 0x00FF_FFFF;
                let p1_win = p1.min(PVLZ_WIN_FAST);
                let n_lh_f = (next8 << 16).wrapping_mul(0xCF1B_BCDC_BFA5_635D);
                let n_lh = (n_lh_f >> 47) as usize;
                let n_ltag = (n_lh_f >> 39) as u8;
                let nl = lht[n_lh];

                let noff_l = ((p1_idx.wrapping_sub(nl)) & 0x00FF_FFFF) as usize;
                if (nl >> 24) == u32::from(n_ltag) && noff_l.wrapping_sub(1) < p1_win {
                    let ncand = p1 - noff_l;
                    let ndiff = unsafe { next8 ^ read_u64_le_ptr(base_ptr.add(ncand)) };
                    let ntz = ndiff.trailing_zeros();
                    if ntz >= 48 {
                        let nlen = if ndiff != 0 {
                            (ntz >> 3) as usize
                        } else {
                            8 + common_prefix_len_fast(&slice[ncand + 8..], &slice[p1 + 8..b_end])
                        };
                        let ng = price.gain_fast(next8, nlen, noff_l, None);
                        if ng > best_gain + 4 {
                            lht[n_lh] = (u32::from(n_ltag) << 24) | p1_idx;
                            let n_sh_f = (next8 as u32).wrapping_mul(0x9E37_79B1);
                            let n_sslot = ((n_sh_f >> 16) as usize) << 1;
                            let n_stag = (n_sh_f >> 8) as u8;
                            sht[n_sslot + 1] = sht[n_sslot];
                            sht[n_sslot] = (u32::from(n_stag) << 24) | p1_idx;
                            pos = p1;
                            best_gain = ng;
                            best_len = nlen;
                            best_off = noff_l;
                        }
                    }
                }
                if pos != p1 && best_len <= 5 {
                    let n_sh_f = (next8 as u32).wrapping_mul(0x9E37_79B1);
                    let n_sslot = ((n_sh_f >> 16) as usize) << 1;
                    let n_stag = (n_sh_f >> 8) as u8;
                    let ns = sht[n_sslot];
                    let noff_s = ((p1_idx.wrapping_sub(ns)) & 0x00FF_FFFF) as usize;
                    if (ns >> 24) == u32::from(n_stag) && noff_s.wrapping_sub(1) < p1_win {
                        let ncand = p1 - noff_s;
                        let ndiff = unsafe { next8 ^ read_u64_le_ptr(base_ptr.add(ncand)) };
                        let ntz = ndiff.trailing_zeros();
                        if ntz >= 40 {
                            let nlen = if ndiff != 0 {
                                (ntz >> 3) as usize
                            } else {
                                8 + common_prefix_len_fast(
                                    &slice[ncand + 8..],
                                    &slice[p1 + 8..b_end],
                                )
                            };
                            let ng = price.gain_fast(next8, nlen, noff_s, None);
                            if ng > best_gain + 4 {
                                lht[n_lh] = (u32::from(n_ltag) << 24) | p1_idx;
                                sht[n_sslot + 1] = ns;
                                sht[n_sslot] = (u32::from(n_stag) << 24) | p1_idx;
                                pos = p1;
                                best_len = nlen;
                                best_off = noff_s;
                            }
                        }
                    }
                }
            }
        }

        sink.emit_seq(slice, anchor, pos, best_len, best_off, best_rep, rep);

        let end = pos + best_len;
        if best_len >= 6 && end <= fast_limit {
            let t_pos = end - 2;
            let t8 = unsafe { read_u64_le_ptr(base_ptr.add(t_pos)) };
            let t_idx = ht_base.wrapping_add(t_pos as u32) & 0x00FF_FFFF;
            let t_sh = (t8 as u32).wrapping_mul(0x9E37_79B1);
            let tslot = ((t_sh >> 16) as usize) << 1;
            let tstag = (t_sh >> 8) as u8;
            sht[tslot + 1] = sht[tslot];
            sht[tslot] = (u32::from(tstag) << 24) | t_idx;
            let t_lh_f = (t8 << 16).wrapping_mul(0xCF1B_BCDC_BFA5_635D);
            let t_lh = (t_lh_f >> 47) as usize;
            let tltag = (t_lh_f >> 39) as u8;
            lht[t_lh] = (u32::from(tltag) << 24) | t_idx;
        }
        pos = end;
        anchor = pos;
    }

    let _ = rep[0];
    let n_seqs = sink.finish(slice, anchor, b_end);
    enc.pvlz_short_ht = sht_vec;
    enc.pvlz_long_ht = lht_vec;
    n_seqs
}

#[derive(Clone, Copy)]
struct PvlzCand {
    len: usize,
    off: usize,
    rep_idx: Option<u8>,
    gain: isize,
}

fn insert_pvlz_l9_row_only(
    cur8: u64,
    pos: usize,
    ht_base: u32,
    row_tags: &mut [u8],
    row_head: &mut [u8],
    row_pos: &mut [u32],
) {
    let h32 = (cur8 as u32).wrapping_mul(0x9E37_79B1);
    let row = (h32 >> 17) as usize;
    let tag8 = ((h32 >> 9) as u8) | 1;
    let head = row_head[row].wrapping_sub(1) & 15;
    row_head[row] = head;
    let idx = (row << 4) | usize::from(head);
    row_tags[idx] = tag8;
    row_pos[idx] = ht_base + (pos as u32);
}

#[inline(always)]
fn insert_pvlz_l9_long(cur8: u64, pos: usize, ht_base: u32, long_ht: &mut [u32]) {
    let lh_f = (cur8 << 16).wrapping_mul(0xCF1B_BCDC_BFA5_635D);
    let lh = (lh_f >> 48) as usize;
    let ltag = (lh_f >> 40) as u8;
    let cur_idx = ht_base.wrapping_add(pos as u32) & 0x00FF_FFFF;
    let slot = lh << 2;
    long_ht[slot + 3] = long_ht[slot + 2];
    long_ht[slot + 2] = long_ht[slot + 1];
    long_ht[slot + 1] = long_ht[slot];
    long_ht[slot] = (u32::from(ltag) << 24) | cur_idx;
}

/// Lighter interior seeding for `High (L6)`: caps at 3 inserts (`head`, `mid` long, `tail`) instead
/// of up to 11 inserts (33 cache misses per match).
#[inline(always)]
#[expect(clippy::too_many_arguments)]
fn seed_pvlz_l6_interior(
    base_ptr: *const u8,
    start_pos: usize,
    mlen: usize,
    fast_limit: usize,
    ht_base: u32,
    row_tags: &mut [u8],
    row_head: &mut [u8],
    row_pos: &mut [u32],
    long_ht: &mut [u32],
    first_delta: usize,
) {
    let end = start_pos + mlen;
    let seed_limit = end.min(fast_limit);
    let p0 = start_pos + first_delta.max(2);
    if p0 < seed_limit {
        let c8 = unsafe { read_u64_le_ptr(base_ptr.add(p0)) };
        insert_pvlz_l9_row_only(c8, p0, ht_base, row_tags, row_head, row_pos);
    }
    if mlen >= 8 {
        let mid = (start_pos + (mlen >> 1)).min(seed_limit.saturating_sub(1));
        if mid > start_pos {
            let m8 = unsafe { read_u64_le_ptr(base_ptr.add(mid)) };
            insert_pvlz_l9_long(m8, mid, ht_base, long_ht);
        }
    }
    if mlen >= 6 {
        let tp = end.saturating_sub(2);
        if tp > p0 && tp < seed_limit {
            let t8 = unsafe { read_u64_le_ptr(base_ptr.add(tp)) };
            insert_pvlz_l9_row_only(t8, tp, ht_base, row_tags, row_head, row_pos);
        }
    }
}

/// Leviathan-style `rep0` arrival lookahead bonus: checks if choosing `off` at `(pos, mlen)`
/// immediately yields a `4B+` `rep[0]` match after a 1-byte or 2-byte literal mismatch!
#[inline(always)]
fn pvlz_rep0_arrival_bonus(
    base_ptr: *const u8,
    pos: usize,
    cand: usize,
    mlen: usize,
    b_end: usize,
) -> isize {
    if mlen >= 48 || pos + mlen + 5 > b_end {
        return 0;
    }
    let after_p = pos + mlen + 1;
    let after_c = cand + mlen + 1;
    let m1 =
        unsafe { read_u32_le_ptr(base_ptr.add(after_p)) == read_u32_le_ptr(base_ptr.add(after_c)) };
    if m1 {
        return 26;
    }
    if pos + mlen + 6 <= b_end {
        let m2 = unsafe {
            read_u32_le_ptr(base_ptr.add(after_p + 1)) == read_u32_le_ptr(base_ptr.add(after_c + 1))
        };
        if m2 {
            return 18;
        }
    }
    0
}

#[inline(always)]
#[expect(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
fn probe_pvlz_l9_at(
    slice: &[u8],
    pos: usize,
    b_end: usize,
    is_ll0_after_start: bool,
    max_probes: usize,
    nice_len: usize,
    min_gain: isize,
    check_reps: bool,
    use_long: bool,
    use_ht3: bool,
    lit_qbits: isize,
    rep: &[usize; 4],
    ht_base: u32,
    price: &PvlzPriceModel,
    row_tags: &mut [u8],
    row_head: &mut [u8],
    row_pos: &mut [u32],
    long_ht: &mut [u32],
    ht3: &mut [u32],
) -> Option<PvlzCand> {
    let base_ptr = slice.as_ptr();
    let cur8 = unsafe { read_u64_le_ptr(base_ptr.add(pos)) };
    let mut lit4_cached: isize = -1;
    let mut best: Option<PvlzCand> = None;
    let mut best_gain = min_gain;
    let mut best_exp_len = MIN_MATCH - 1;

    // 1. Probe `rep[1..4]` when `ll == 0 && pos > b_start`, else `rep[0..3]` (`0` raw offset bits).
    if check_reps {
        let shift_r = u8::from(is_ll0_after_start);
        let (r_lo, r_hi) = if is_ll0_after_start { (1, 4) } else { (0, 3) };
        for (r_idx, &ro) in rep.iter().enumerate().take(r_hi).skip(r_lo) {
            if ro > pos || ro > PVLZ_WIN_OPT {
                continue;
            }
            let rcand = pos - ro;
            let diff = unsafe { cur8 ^ read_u64_le_ptr(base_ptr.add(rcand)) };
            if diff.trailing_zeros() >= 24 {
                let mlen = if diff != 0 {
                    (diff.trailing_zeros() >> 3) as usize
                } else {
                    8 + common_prefix_len_fast(&slice[rcand + 8..], &slice[pos + 8..b_end])
                };
                if lit4_cached < 0 {
                    lit4_cached = price.lit4_sav(cur8);
                }
                let base_g =
                    price.gain_qbits(lit4_cached, cur8, mlen, ro, Some((r_idx as u8) - shift_r));
                let g = if base_g + 26 > best_gain {
                    base_g + pvlz_rep0_arrival_bonus(base_ptr, pos, rcand, mlen, b_end)
                } else {
                    base_g
                };
                if g > best_gain {
                    best_gain = g;
                    best_exp_len = best_exp_len.max(mlen);
                    best = Some(PvlzCand {
                        len: mlen,
                        off: ro,
                        rep_idx: Some(r_idx as u8),
                        gain: g,
                    });
                    if mlen >= nice_len {
                        insert_pvlz_l9_row_only(cur8, pos, ht_base, row_tags, row_head, row_pos);
                        insert_pvlz_l9_long(cur8, pos, ht_base, long_ht);
                        return best;
                    }
                }
            }
        }
    }

    // 2. Closest-first 32K × 16-way L2-resident NEON Tag Row-Hash (`2.5 MiB` working set):
    let h32 = (cur8 as u32).wrapping_mul(0x9E37_79B1);
    let row = (h32 >> 17) as usize;
    let tag8 = ((h32 >> 9) as u8) | 1;
    let row_base = row << 4;
    let old_head = row_head[row] & 15;
    let mask16 = match_row_tags16(unsafe { row_tags.as_ptr().add(row_base) }, tag8);

    let new_head = old_head.wrapping_sub(1) & 15;
    row_head[row] = new_head;
    let ins_idx = row_base | usize::from(new_head);
    row_tags[ins_idx] = tag8;
    row_pos[ins_idx] = ht_base + (pos as u32);

    let mut end_u32 = 0u32;
    let mut end_shift = 4usize;
    if mask16 != 0 {
        let mut ordered_mask = mask16.rotate_right(u32::from(old_head));
        let mut probed = 0usize;
        while ordered_mask != 0 && probed < max_probes {
            let rel = ordered_mask.trailing_zeros() as usize;
            ordered_mask &= ordered_mask - 1;
            let slot = (usize::from(old_head) + rel) & 15;
            let raw_p = row_pos[row_base | slot];
            if raw_p < ht_base {
                break;
            }
            let c_pos = (raw_p - ht_base) as usize;
            if c_pos >= pos {
                continue;
            }
            let off = pos - c_pos;
            if off > PVLZ_WIN_OPT {
                break;
            }
            probed += 1;

            let guard_ok = if best_exp_len >= 4 && pos + best_exp_len + (4 - end_shift) <= b_end {
                unsafe {
                    read_u32_le_ptr(base_ptr.add(c_pos + best_exp_len - end_shift)) == end_u32
                }
            } else {
                true
            };
            if guard_ok {
                let diff = unsafe { cur8 ^ read_u64_le_ptr(base_ptr.add(c_pos)) };
                let tz = diff.trailing_zeros();
                if tz >= 40 || (tz >= 32 && off <= 98_304) {
                    if tz < 40 {
                        if lit4_cached < 0 {
                            lit4_cached = price.lit4_sav(cur8);
                        }
                        let max_4b_off = if lit_qbits <= 15 || lit4_cached <= best_gain + 18 {
                            512usize
                        } else if lit4_cached <= best_gain + 50 {
                            65_536
                        } else {
                            98_304
                        };
                        if off > max_4b_off {
                            continue;
                        }
                    }
                    let mlen = if diff != 0 {
                        (tz >> 3) as usize
                    } else {
                        8 + common_prefix_len_fast(&slice[c_pos + 8..], &slice[pos + 8..b_end])
                    };
                    if mlen > best_exp_len || (mlen == best_exp_len && mlen <= 10) {
                        best_exp_len = mlen;
                        end_shift = if best_exp_len >= 11 { 3 } else { 4 };
                        if best_exp_len >= 4 && pos + best_exp_len + (4 - end_shift) <= b_end {
                            end_u32 = unsafe {
                                read_u32_le_ptr(base_ptr.add(pos + best_exp_len - end_shift))
                            };
                        }
                        if lit4_cached < 0 {
                            lit4_cached = price.lit4_sav(cur8);
                        }
                        let base_g = price.gain_qbits(lit4_cached, cur8, mlen, off, None);
                        let g = if base_g + 26 > best_gain {
                            base_g + pvlz_rep0_arrival_bonus(base_ptr, pos, c_pos, mlen, b_end)
                        } else {
                            base_g
                        };
                        if g > best_gain {
                            best_gain = g;
                            best = Some(PvlzCand {
                                len: mlen,
                                off,
                                rep_idx: None,
                                gain: g,
                            });
                        }
                        if best_exp_len >= nice_len || pos + best_exp_len >= b_end {
                            insert_pvlz_l9_long(cur8, pos, ht_base, long_ht);
                            return best;
                        }
                    }
                }
            }
        }
    }

    // 3. Probe inline-`tag8` 4-way `1 MiB` `6B` long-range hash table (`<= 16 MiB`);
    //    skip load/shift/probe completely on literal miss runs (`!use_long`) or `best_exp_len >= 32`!
    if use_long && best_exp_len < 32 && pos + best_exp_len < b_end {
        let lh_f = (cur8 << 16).wrapping_mul(0xCF1B_BCDC_BFA5_635D);
        let lh = (lh_f >> 48) as usize;
        let ltag = (lh_f >> 40) as u8;
        let cur_idx = ht_base.wrapping_add(pos as u32) & 0x00FF_FFFF;
        let max_win = pos.min(PVLZ_WIN_OPT);
        let lslot = lh << 2;
        let l0 = long_ht[lslot];
        let l1 = long_ht[lslot + 1];
        let l2 = long_ht[lslot + 2];
        let l3 = long_ht[lslot + 3];
        long_ht[lslot + 3] = l2;
        long_ht[lslot + 2] = l1;
        long_ht[lslot + 1] = l0;
        long_ht[lslot] = (u32::from(ltag) << 24) | cur_idx;

        for raw_l in [l0, l1, l2, l3] {
            if (raw_l >> 24) != u32::from(ltag) {
                continue;
            }
            let off = ((cur_idx.wrapping_sub(raw_l)) & 0x00FF_FFFF) as usize;
            if off.wrapping_sub(1) < max_win {
                let cand = pos - off;
                let guard_ok = if best_exp_len >= 4 && pos + best_exp_len < b_end {
                    unsafe {
                        read_u32_le_ptr(base_ptr.add(cand + best_exp_len - 3))
                            == read_u32_le_ptr(base_ptr.add(pos + best_exp_len - 3))
                    }
                } else {
                    true
                };
                if guard_ok {
                    let diff = unsafe { cur8 ^ read_u64_le_ptr(base_ptr.add(cand)) };
                    let tz = diff.trailing_zeros();
                    if tz >= 48 {
                        let mlen = if diff != 0 {
                            (tz >> 3) as usize
                        } else {
                            8 + common_prefix_len_fast(&slice[cand + 8..], &slice[pos + 8..b_end])
                        };
                        if mlen > best_exp_len {
                            best_exp_len = mlen;
                            if lit4_cached < 0 {
                                lit4_cached = price.lit4_sav(cur8);
                            }
                            let base_g = price.gain_qbits(lit4_cached, cur8, mlen, off, None);
                            let g = if base_g + 26 > best_gain {
                                base_g + pvlz_rep0_arrival_bonus(base_ptr, pos, cand, mlen, b_end)
                            } else {
                                base_g
                            };
                            if g > best_gain {
                                best_gain = g;
                                best = Some(PvlzCand {
                                    len: mlen,
                                    off,
                                    rep_idx: None,
                                    gain: g,
                                });
                            }
                            if best_exp_len >= nice_len || pos + best_exp_len >= b_end {
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Probe 2-way `16K × 2` L1D `3B` short-match table (`<= 1024B`) only when `use_ht3` & no `>= 4B` match!
    if use_ht3 && best_exp_len < 4 {
        let h3 = ((((cur8 as u32) & 0x00FF_FFFF).wrapping_mul(0x9E37_79B1) >> 18) as usize) << 1;
        let raw3_0 = ht3[h3];
        let raw3_1 = ht3[h3 + 1];
        ht3[h3 + 1] = raw3_0;
        ht3[h3] = ht_base + (pos as u32);
        for raw3 in [raw3_0, raw3_1] {
            if raw3 < ht_base {
                break;
            }
            let cand3 = (raw3 - ht_base) as usize;
            if cand3 < pos {
                let off3 = pos - cand3;
                if off3 <= 1024 {
                    let d3 = unsafe { (cur8 as u32) ^ read_u32_le_ptr(base_ptr.add(cand3)) };
                    if d3.trailing_zeros() >= 24 {
                        if lit4_cached < 0 {
                            lit4_cached = price.lit4_sav(cur8);
                        }
                        let g = price.gain_qbits(lit4_cached, cur8, 3, off3, None);
                        if g > best_gain {
                            best = Some(PvlzCand {
                                len: 3,
                                off: off3,
                                rep_idx: None,
                                gain: g,
                            });
                            break;
                        }
                    }
                }
            }
        }
    }

    best
}

/// `PVLZ` `High (L6)`: `16 MiB` `rowHash` + `lazy2` parser (`64K × 16-way` NEON Tag Row-Hash +
/// inline-tag8 4-way `6B` long hash + 2-way `ht3` + empirical `PvlzPriceModel`).
pub(crate) fn encode_pvlz_block_l6_lazy2(
    slice: &[u8],
    b_start: usize,
    b_end: usize,
    rep: &mut [usize; 4],
    ht_base: u32,
    lit_qbits: isize,
    track_sub: bool,
    enc: &mut LzPivcoEncoder,
) -> usize {
    let block_len = b_end - b_start;
    if block_len < 16 {
        enc.literals.clear();
        enc.sub_literals.clear();
        enc.seq_tok_buf.clear();
        enc.seq_of_buf.clear();
        enc.raw_bits_buf.clear();
        enc.extra_len_buf.clear();
        enc.literals.extend_from_slice(&slice[b_start..b_end]);
        return 0;
    }

    let price = PvlzPriceModel::build(slice, b_start, b_end, lit_qbits, enc);
    let base_ptr = slice.as_ptr();
    let fast_limit = b_end - 8;
    let mut anchor = b_start;
    let mut pos = b_start;
    let mut misses = 0usize;

    let mut r_tags_vec = core::mem::take(&mut enc.pvlz_row_tags);
    let mut r_head_vec = core::mem::take(&mut enc.pvlz_row_head);
    let mut r_pos_vec = core::mem::take(&mut enc.pvlz_row_pos);
    let mut lht_vec = core::mem::take(&mut enc.pvlz_long_ht);
    let mut ht3_vec = core::mem::take(&mut enc.pvlz_l1_ht);
    let r_tags = &mut r_tags_vec[..1_048_576];
    let r_head = &mut r_head_vec[..65_536];
    let r_pos = &mut r_pos_vec[..1_048_576];
    let lht = &mut lht_vec[..262_144];
    let ht3 = &mut ht3_vec[..32_768];
    let mut sink = PvlzBitSink::new(enc, b_start, block_len, track_sub);

    while pos <= fast_limit {
        if misses >= 2 {
            let cur4 = unsafe { read_u32_le_ptr(base_ptr.add(pos)) };
            let h32 = cur4.wrapping_mul(0x9E37_79B1);
            let row = (h32 >> 17) as usize;
            let tag8 = ((h32 >> 9) as u8) | 1;
            let row_base = row << 4;
            if match_row_tags16(unsafe { r_tags.as_ptr().add(row_base) }, tag8) == 0 {
                let new_head = r_head[row].wrapping_sub(1) & 15;
                r_head[row] = new_head;
                let ins_idx = row_base | usize::from(new_head);
                r_tags[ins_idx] = tag8;
                r_pos[ins_idx] = ht_base + (pos as u32);
                misses += 1;
                pos += 1 + (misses >> 4);
                continue;
            }
        }
        let is_ll0_after_start = pos == anchor && pos > b_start;
        let (eff_probes, eff_nice) = if misses >= 4 { (6, 48) } else { (12, 64) };
        let Some(mut m) = probe_pvlz_l9_at(
            slice,
            pos,
            b_end,
            is_ll0_after_start,
            eff_probes,
            eff_nice,
            4,
            misses < 2 || is_ll0_after_start,
            true,
            misses < 3,
            lit_qbits,
            rep,
            ht_base,
            &price,
            r_tags,
            r_head,
            r_pos,
            lht,
            ht3,
        ) else {
            misses += 1;
            pos += 1 + (misses >> 4);
            continue;
        };

        misses = 0;

        let mut probed_ahead = 0usize;
        let mut lazy_steps = 0usize;
        while lazy_steps < 2
            && m.len < 20
            && !(m.rep_idx == Some(0) && m.len >= 8)
            && pos < fast_limit
        {
            probed_ahead = 1;
            if let Some(m_next) = probe_pvlz_l9_at(
                slice,
                pos + 1,
                b_end,
                false,
                8,
                48,
                m.gain + 4,
                true,
                false,
                false,
                lit_qbits,
                rep,
                ht_base,
                &price,
                r_tags,
                r_head,
                r_pos,
                lht,
                ht3,
            ) {
                pos += 1;
                m = m_next;
                probed_ahead = 0;
                lazy_steps += 1;
                continue;
            }

            if lazy_steps == 0 && m.len <= 7 && m.rep_idx != Some(0) && pos + 2 <= fast_limit {
                probed_ahead = 2;
                if let Some(m_next2) = probe_pvlz_l9_at(
                    slice,
                    pos + 2,
                    b_end,
                    false,
                    6,
                    48,
                    m.gain + 8,
                    false,
                    false,
                    false,
                    lit_qbits,
                    rep,
                    ht_base,
                    &price,
                    r_tags,
                    r_head,
                    r_pos,
                    lht,
                    ht3,
                ) {
                    pos += 2;
                    m = m_next2;
                    probed_ahead = 0;
                }
            }
            break;
        }

        let end = pos + m.len;
        sink.emit_seq(slice, anchor, pos, m.len, m.off, m.rep_idx, rep);
        seed_pvlz_l6_interior(
            base_ptr,
            pos,
            m.len,
            fast_limit,
            ht_base,
            r_tags,
            r_head,
            r_pos,
            lht,
            probed_ahead + 1,
        );
        pos = end;
        anchor = pos;
    }

    let cur_rep0 = rep[0];
    let n_seqs = sink.finish(slice, anchor, b_end, cur_rep0);
    enc.pvlz_row_tags = r_tags_vec;
    enc.pvlz_row_head = r_head_vec;
    enc.pvlz_row_pos = r_pos_vec;
    enc.pvlz_long_ht = lht_vec;
    enc.pvlz_l1_ht = ht3_vec;
    n_seqs
}

/// `PVLZ` `Optimal (L9)`: Forward Arrival-State Optimal DP parser over `32K × 16-way` NEON Tag
/// Row-Hash (`8 MiB`), 4-way `6B` long hash, `16K` `3B` short hash, and empirical `PvlzPriceModel`.
pub(crate) fn encode_pvlz_block_l9(
    slice: &[u8],
    b_start: usize,
    b_end: usize,
    rep: &mut [usize; 4],
    ht_base: u32,
    lit_qbits: isize,
    track_sub: bool,
    enc: &mut LzPivcoEncoder,
) -> usize {
    const NICE_LEN: usize = 192;
    const FAST_FWD_LEN: usize = 256;

    #[inline(always)]
    #[expect(clippy::too_many_arguments)]
    fn relax_opt_const_span(
        dp_cost: &mut [u32],
        dp_mlen: &mut [u32],
        dp_off: &mut [u32],
        i: usize,
        m_lo: usize,
        m_hi: usize,
        nc: u32,
        off_u32: u32,
    ) {
        if m_lo > m_hi {
            return;
        }
        let mut m = m_lo;
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::vaddq_u32;
            use core::arch::aarch64::vbslq_u32;
            use core::arch::aarch64::vcgtq_u32;
            use core::arch::aarch64::vdupq_n_u32;
            use core::arch::aarch64::vld1q_u32;
            use core::arch::aarch64::vmaxvq_u32;
            use core::arch::aarch64::vst1q_u32;
            let cost_p = dp_cost.as_mut_ptr();
            let mlen_p = dp_mlen.as_mut_ptr();
            let off_p = dp_off.as_mut_ptr();
            let v_nc = unsafe { vdupq_n_u32(nc) };
            let v_off = unsafe { vdupq_n_u32(off_u32) };
            let v_step = unsafe { vdupq_n_u32(4) };
            let mut v_m = unsafe {
                let init = [m as u32, (m + 1) as u32, (m + 2) as u32, (m + 3) as u32];
                vld1q_u32(init.as_ptr())
            };
            while m + 3 <= m_hi {
                unsafe {
                    let cp = cost_p.add(i + m);
                    let cur_c = vld1q_u32(cp);
                    let better = vcgtq_u32(cur_c, v_nc);
                    if vmaxvq_u32(better) != 0 {
                        let mp = mlen_p.add(i + m);
                        let op = off_p.add(i + m);
                        vst1q_u32(cp, vbslq_u32(better, v_nc, cur_c));
                        vst1q_u32(mp, vbslq_u32(better, v_m, vld1q_u32(mp)));
                        vst1q_u32(op, vbslq_u32(better, v_off, vld1q_u32(op)));
                    }
                    v_m = vaddq_u32(v_m, v_step);
                }
                m += 4;
            }
        }
        while m <= m_hi {
            let dst = i + m;
            if nc < dp_cost[dst] {
                dp_cost[dst] = nc;
                dp_mlen[dst] = m as u32;
                dp_off[dst] = off_u32;
            }
            m += 1;
        }
    }

    #[inline(always)]
    #[expect(clippy::too_many_arguments)]
    fn relax_range(
        i: usize,
        cur_cost: u32,
        m_lo: usize,
        m_hi: usize,
        off: usize,
        oc: usize,
        covered: bool,
        price: &PvlzPriceModel,
        dp_cost: &mut [u32],
        dp_mlen: &mut [u32],
        dp_off: &mut [u32],
    ) {
        // Piecewise-constant `ml_ex` segments for `LEN_CODE4_LUT[m - 3] >> 4`:
        // `3..=10 (0), 11..=12 (4), 13..=16 (8), 17..=24 (12), 25..=40 (16), 41..=72 (20),
        //  73..=136 (24), 137..=264 (28)` — relaxed 4-wide in NEON across the full `<= 264` span!
        const SEGS: [(usize, usize, u32); 8] = [
            (3, 10, 0),
            (11, 12, 4),
            (13, 16, 8),
            (17, 24, 12),
            (25, 40, 16),
            (41, 72, 20),
            (73, 136, 24),
            (137, 264, 28),
        ];
        let base_c = cur_cost + u32::from(price.of_tab[oc]);
        let off_u32 = off as u32;
        if covered {
            // Strictly covered by position `i - 1`'s longer match: only relax segment tops + `m_hi`.
            for &(s_lo, s_hi, ex_q) in &SEGS {
                if s_lo > m_hi {
                    break;
                }
                let m = s_hi.min(m_hi);
                if m >= m_lo {
                    let nc = base_c + ex_q;
                    let dst = i + m;
                    if nc < dp_cost[dst] {
                        dp_cost[dst] = nc;
                        dp_mlen[dst] = m as u32;
                        dp_off[dst] = off_u32;
                    }
                }
            }
            if m_hi > 264 {
                let nc = base_c + 40;
                if nc < dp_cost[i + m_hi] {
                    dp_cost[i + m_hi] = nc;
                    dp_mlen[i + m_hi] = m_hi as u32;
                    dp_off[i + m_hi] = off_u32;
                }
            }
            return;
        }
        let relax_cap = m_hi.min(264);
        for &(s_lo, s_hi, ex_q) in &SEGS {
            if s_lo > relax_cap {
                break;
            }
            if s_hi < m_lo {
                continue;
            }
            relax_opt_const_span(
                dp_cost,
                dp_mlen,
                dp_off,
                i,
                m_lo.max(s_lo),
                relax_cap.min(s_hi),
                base_c + ex_q,
                off_u32,
            );
        }
        if m_hi > 264 {
            let nc = base_c + 40;
            if nc < dp_cost[i + m_hi] {
                dp_cost[i + m_hi] = nc;
                dp_mlen[i + m_hi] = m_hi as u32;
                dp_off[i + m_hi] = off_u32;
            }
        }
    }

    let block_len = b_end - b_start;
    if block_len < 16 {
        enc.literals.clear();
        enc.sub_literals.clear();
        enc.seq_tok_buf.clear();
        enc.seq_of_buf.clear();
        enc.raw_bits_buf.clear();
        enc.extra_len_buf.clear();
        enc.literals.extend_from_slice(&slice[b_start..b_end]);
        return 0;
    }

    let price = PvlzPriceModel::build(slice, b_start, b_end, lit_qbits, enc);
    let base_ptr = slice.as_ptr();
    let max_probe_rel = block_len.saturating_sub(8);
    let _ = lit_qbits;

    let mut r_tags = core::mem::take(&mut enc.pvlz_row_tags);
    let mut r_head = core::mem::take(&mut enc.pvlz_row_head);
    let mut r_pos = core::mem::take(&mut enc.pvlz_row_pos);
    let mut lht_vec = core::mem::take(&mut enc.pvlz_long_ht);
    let mut ht3_vec = core::mem::take(&mut enc.pvlz_l1_ht);
    let ht3 = &mut ht3_vec[..32_768];

    // Zero-alloc DP buffers reusing `enc` scratch vecs.
    let mut dp_cost = core::mem::take(&mut enc.raw_ll);
    dp_cost.clear();
    dp_cost.resize(block_len + 1, u32::MAX / 2);
    let mut dp_mlen = core::mem::take(&mut enc.raw_ml);
    if dp_mlen.len() < block_len + 1 {
        dp_mlen.resize(block_len + 1, 0);
    }
    let mut dp_off = core::mem::take(&mut enc.raw_off);
    if dp_off.len() < block_len + 1 {
        dp_off.resize(block_len + 1, 0);
    }
    let mut dp_rep0 = core::mem::take(&mut enc.pair_counts);
    if dp_rep0.len() < block_len + 1 {
        dp_rep0.resize(block_len + 1, 0);
    }
    let mut dp_rep1 = core::mem::take(&mut enc.pvlz_short_ht);
    if dp_rep1.len() < block_len + 1 {
        dp_rep1.resize(block_len + 1, 0);
    }
    let mut dp_rep2 = core::mem::take(&mut enc.pvlz_dp_rep2);
    if dp_rep2.len() < block_len + 1 {
        dp_rep2.resize(block_len + 1, 0);
    }
    let mut dp_rep3 = core::mem::take(&mut enc.pvlz_dp_rep3);
    if dp_rep3.len() < block_len + 1 {
        dp_rep3.resize(block_len + 1, 0);
    }
    dp_cost[0] = 0;
    dp_mlen[0] = 0;
    dp_rep0[0] = rep[0] as u32;
    dp_rep1[0] = rep[1] as u32;
    dp_rep2[0] = rep[2] as u32;
    dp_rep3[0] = rep[3] as u32;

    let mut skip_until = 0usize;
    let mut prev_match_pos = usize::MAX;
    let mut prev_match_len = 0usize;
    let mut prev_match_cost = u32::MAX;

    for i in 0..block_len {
        let cur_cost = dp_cost[i];
        let pos = b_start + i;

        // Lazy rep-history update on arrival (modeled on `zstd_opt.c:1262-1267`):
        // computes `[r0, r1, r2, r3]` once per byte `i`, unlocking all 4 Kraken repcodes in DP!
        let (cur_rep0, cur_rep1, cur_rep2, cur_rep3) = if i == 0 {
            (dp_rep0[0], dp_rep1[0], dp_rep2[0], dp_rep3[0])
        } else {
            let arr_ml = dp_mlen[i] as usize;
            if arr_ml == 0 {
                (
                    dp_rep0[i - 1],
                    dp_rep1[i - 1],
                    dp_rep2[i - 1],
                    dp_rep3[i - 1],
                )
            } else {
                let prev = i - arr_ml;
                let off_u = dp_off[i];
                let pr0 = dp_rep0[prev];
                let pr1 = dp_rep1[prev];
                let pr2 = dp_rep2[prev];
                let pr3 = dp_rep3[prev];
                if off_u == pr0 {
                    (pr0, pr1, pr2, pr3)
                } else if off_u == pr1 {
                    (pr1, pr0, pr2, pr3)
                } else if off_u == pr2 {
                    (pr2, pr0, pr1, pr3)
                } else {
                    (off_u, pr0, pr1, pr2)
                }
            }
        };
        dp_rep0[i] = cur_rep0;
        dp_rep1[i] = cur_rep1;
        dp_rep2[i] = cur_rep2;
        dp_rep3[i] = cur_rep3;

        // 1. Literal transition `i -> i + 1` using exact empirical per-byte quarter-bit price.
        let lit_c = cur_cost + u32::from(price.lit_tab[usize::from(unsafe { *base_ptr.add(pos) })]);
        if lit_c < dp_cost[i + 1] {
            dp_cost[i + 1] = lit_c;
            dp_mlen[i + 1] = 0;
            dp_off[i + 1] = 0;
        }
        if i > max_probe_rel {
            continue;
        }

        let cur8 = unsafe { read_u64_le_ptr(base_ptr.add(pos)) };
        let h4 = (cur8 as u32).wrapping_mul(0x9E37_79B1);
        // `32K × 32-way` NEON Tag Row-Hash (same `1 MiB` tags + `4 MiB` pos, 2× history depth!).
        let row = (h4 >> 17) as usize;
        let tag8 = ((h4 >> 9) as u8) | 1;
        let row_base = row << 5;

        if i < skip_until {
            if i.trailing_zeros() >= 2 {
                let nh = r_head[row].wrapping_sub(1) & 31;
                r_head[row] = nh;
                let ins_idx = row_base | usize::from(nh);
                r_tags[ins_idx] = tag8;
                r_pos[ins_idx] = ht_base + (pos as u32);
                insert_pvlz_l9_long(cur8, pos, ht_base, &mut lht_vec);
            }
            continue;
        }

        // Dominated-position pruning (`zstd_opt.c:1274-1278`): if `i + 1` is already reachable for
        // `<= cur_cost`, `i` is strictly dominated by an earlier match covering `i + 1`; keep hash
        // tables warm and skip probing!
        if dp_cost[i + 1] <= cur_cost {
            let nh = r_head[row].wrapping_sub(1) & 31;
            r_head[row] = nh;
            let ins_idx = row_base | usize::from(nh);
            r_tags[ins_idx] = tag8;
            r_pos[ins_idx] = ht_base + (pos as u32);
            let h3 =
                ((((cur8 as u32) & 0x00FF_FFFF).wrapping_mul(0x9E37_79B1) >> 18) as usize) << 1;
            ht3[h3 + 1] = ht3[h3];
            ht3[h3] = ht_base + (pos as u32);
            if i.trailing_zeros() >= 2 {
                insert_pvlz_l9_long(cur8, pos, ht_base, &mut lht_vec);
            }
            continue;
        }

        let mut best_len = 0usize;

        // 2. Check active `rep[0]` (when `ll > 0`), `rep[1]`, and `rep[2]` (both `ll > 0` and shifted `ll == 0`!).
        let r0 = cur_rep0 as usize;
        let is_lit_arrival = dp_mlen[i] == 0;
        if is_lit_arrival && r0 > 0 && r0 <= pos && r0 <= PVLZ_WIN_OPT {
            let rcand = pos - r0;
            let diff = unsafe { cur8 ^ read_u64_le_ptr(base_ptr.add(rcand)) };
            if diff.trailing_zeros() >= 24 {
                let mlen = if diff != 0 {
                    (diff.trailing_zeros() >> 3) as usize
                } else {
                    (8 + common_prefix_len_fast(&slice[rcand + 8..], &slice[pos + 8..b_end]))
                        .min(65_535)
                };
                best_len = mlen;
                let covered =
                    prev_match_len > mlen && prev_match_pos + 1 == i && cur_cost >= prev_match_cost;
                relax_range(
                    i,
                    cur_cost,
                    PVLZ_MIN_MATCH,
                    mlen,
                    r0,
                    0,
                    covered,
                    &price,
                    &mut dp_cost,
                    &mut dp_mlen,
                    &mut dp_off,
                );
            }
        }
        let r1 = cur_rep1 as usize;
        if r1 > 0 && r1 != r0 && r1 <= pos && r1 <= PVLZ_WIN_OPT {
            let rcand = pos - r1;
            let diff = unsafe { cur8 ^ read_u64_le_ptr(base_ptr.add(rcand)) };
            if diff.trailing_zeros() >= 24 {
                let mlen = if diff != 0 {
                    (diff.trailing_zeros() >> 3) as usize
                } else {
                    (8 + common_prefix_len_fast(&slice[rcand + 8..], &slice[pos + 8..b_end]))
                        .min(65_535)
                };
                if mlen > best_len {
                    best_len = mlen;
                }
                let oc1 = usize::from(is_lit_arrival); // 0 if ll==0 (shifted rep1), 1 if ll>0
                let covered =
                    prev_match_len > mlen && prev_match_pos + 1 == i && cur_cost >= prev_match_cost;
                relax_range(
                    i,
                    cur_cost,
                    PVLZ_MIN_MATCH,
                    mlen,
                    r1,
                    oc1,
                    covered,
                    &price,
                    &mut dp_cost,
                    &mut dp_mlen,
                    &mut dp_off,
                );
            }
        }
        let r2 = cur_rep2 as usize;
        if r2 > 0 && r2 != r0 && r2 != r1 && r2 <= pos && r2 <= PVLZ_WIN_OPT {
            let rcand = pos - r2;
            let diff = unsafe { cur8 ^ read_u64_le_ptr(base_ptr.add(rcand)) };
            if diff.trailing_zeros() >= 24 {
                let mlen = if diff != 0 {
                    (diff.trailing_zeros() >> 3) as usize
                } else {
                    (8 + common_prefix_len_fast(&slice[rcand + 8..], &slice[pos + 8..b_end]))
                        .min(65_535)
                };
                if mlen > best_len {
                    best_len = mlen;
                }
                let oc2 = 1 + usize::from(is_lit_arrival); // 1 if ll==0 (shifted rep2), 2 if ll>0
                let covered =
                    prev_match_len > mlen && prev_match_pos + 1 == i && cur_cost >= prev_match_cost;
                relax_range(
                    i,
                    cur_cost,
                    PVLZ_MIN_MATCH,
                    mlen,
                    r2,
                    oc2,
                    covered,
                    &price,
                    &mut dp_cost,
                    &mut dp_mlen,
                    &mut dp_off,
                );
            }
        }
        let r3 = cur_rep3 as usize;
        if !is_lit_arrival
            && r3 > 0
            && r3 != r0
            && r3 != r1
            && r3 != r2
            && r3 <= pos
            && r3 <= PVLZ_WIN_OPT
        {
            let rcand = pos - r3;
            let diff = unsafe { cur8 ^ read_u64_le_ptr(base_ptr.add(rcand)) };
            if diff.trailing_zeros() >= 24 {
                let mlen = if diff != 0 {
                    (diff.trailing_zeros() >> 3) as usize
                } else {
                    (8 + common_prefix_len_fast(&slice[rcand + 8..], &slice[pos + 8..b_end]))
                        .min(65_535)
                };
                if mlen > best_len {
                    best_len = mlen;
                }
                let covered =
                    prev_match_len > mlen && prev_match_pos + 1 == i && cur_cost >= prev_match_cost;
                relax_range(
                    i,
                    cur_cost,
                    PVLZ_MIN_MATCH,
                    mlen,
                    r3,
                    2,
                    covered,
                    &price,
                    &mut dp_cost,
                    &mut dp_mlen,
                    &mut dp_off,
                );
            }
        }

        // 3. Probe `32K × 32-way` NEON Tag Row-Hash (`<= 16 MiB`, 2×16B on same cache line!).
        //    Since any repcode match (`oc <= 2`) is strictly cheaper than any explicit offset
        //    (`oc >= 3`), initializing `best_exp_len = best_len.max(MIN_MATCH - 1)` is 100% lossless!
        let old_head = r_head[row] & 31;
        let mask32 = if best_len < NICE_LEN {
            let m_lo16 = u32::from(match_row_tags16(
                unsafe { r_tags.as_ptr().add(row_base) },
                tag8,
            ));
            let m_hi16 = u32::from(match_row_tags16(
                unsafe { r_tags.as_ptr().add(row_base + 16) },
                tag8,
            ));
            m_lo16 | (m_hi16 << 16)
        } else {
            0u32
        };
        let new_head = old_head.wrapping_sub(1) & 31;
        r_head[row] = new_head;
        let ins_idx = row_base | usize::from(new_head);
        r_tags[ins_idx] = tag8;
        r_pos[ins_idx] = ht_base + (pos as u32);

        let mut best_exp_len = best_len.max(MIN_MATCH - 1);
        let mut end_u32 = if best_exp_len >= 4 && pos + best_exp_len < b_end {
            unsafe { read_u32_le_ptr(base_ptr.add(pos + best_exp_len - 3)) }
        } else {
            0u32
        };
        if mask32 != 0 && best_len < NICE_LEN && pos + best_exp_len < b_end {
            let mut ordered_mask = mask32.rotate_right(u32::from(old_head));
            let mut probed = 0usize;
            while ordered_mask != 0 && probed < 32 {
                let rel = ordered_mask.trailing_zeros() as usize;
                ordered_mask &= ordered_mask - 1;
                let slot = (usize::from(old_head) + rel) & 31;
                let raw_p = r_pos[row_base | slot];
                if raw_p < ht_base {
                    break;
                }
                let c_pos = (raw_p - ht_base) as usize;
                if c_pos >= pos {
                    continue;
                }
                let off = pos - c_pos;
                if off > PVLZ_WIN_OPT {
                    break;
                }
                probed += 1;

                let guard_ok = if best_exp_len >= 4 {
                    unsafe { read_u32_le_ptr(base_ptr.add(c_pos + best_exp_len - 3)) == end_u32 }
                } else {
                    true
                };
                if guard_ok {
                    let diff = unsafe { cur8 ^ read_u64_le_ptr(base_ptr.add(c_pos)) };
                    let tz = diff.trailing_zeros();
                    if tz >= 32 {
                        let mlen = if diff != 0 {
                            (tz >> 3) as usize
                        } else {
                            (8 + common_prefix_len_fast(
                                &slice[c_pos + 8..],
                                &slice[pos + 8..b_end],
                            ))
                            .min(65_535)
                        };
                        if mlen > best_exp_len {
                            let m_lo = if best_exp_len < MIN_MATCH {
                                MIN_MATCH
                            } else {
                                best_exp_len + 1
                            };
                            best_exp_len = mlen;
                            if best_exp_len >= 4 && pos + best_exp_len < b_end {
                                end_u32 = unsafe {
                                    read_u32_le_ptr(base_ptr.add(pos + best_exp_len - 3))
                                };
                            }
                            if mlen > best_len {
                                best_len = mlen;
                            }
                            let oc = usize::from(pvlz_off_code_only(off));
                            let covered = prev_match_len > mlen
                                && prev_match_pos + 1 == i
                                && cur_cost >= prev_match_cost;
                            relax_range(
                                i,
                                cur_cost,
                                m_lo,
                                mlen,
                                off,
                                oc,
                                covered,
                                &price,
                                &mut dp_cost,
                                &mut dp_mlen,
                                &mut dp_off,
                            );
                            if best_exp_len >= NICE_LEN || pos + best_exp_len >= b_end {
                                break;
                            }
                        }
                    }
                }
            }
        }

        // 4. Probe inline-`tag8` 4-way `6B` long-range hash table (`<= 16 MiB`); skip load/shift/probe
        //    when `best_exp_len >= 32`!
        if best_exp_len < 32 && pos + best_exp_len < b_end {
            let lh_f = (cur8 << 16).wrapping_mul(0xCF1B_BCDC_BFA5_635D);
            let lh = (lh_f >> 48) as usize;
            let ltag = (lh_f >> 40) as u8;
            let cur_idx = ht_base.wrapping_add(pos as u32) & 0x00FF_FFFF;
            let max_win = pos.min(PVLZ_WIN_OPT);
            let lslot = lh << 2;
            let l0 = lht_vec[lslot];
            let l1 = lht_vec[lslot + 1];
            let l2 = lht_vec[lslot + 2];
            let l3 = lht_vec[lslot + 3];
            lht_vec[lslot + 3] = l2;
            lht_vec[lslot + 2] = l1;
            lht_vec[lslot + 1] = l0;
            lht_vec[lslot] = (u32::from(ltag) << 24) | cur_idx;

            for raw_l in [l0, l1, l2, l3] {
                if (raw_l >> 24) != u32::from(ltag) {
                    continue;
                }
                let off = ((cur_idx.wrapping_sub(raw_l)) & 0x00FF_FFFF) as usize;
                if off.wrapping_sub(1) < max_win {
                    let cand = pos - off;
                    let guard_ok = if best_exp_len >= 4 {
                        unsafe { read_u32_le_ptr(base_ptr.add(cand + best_exp_len - 3)) == end_u32 }
                    } else {
                        true
                    };
                    if guard_ok {
                        let diff = unsafe { cur8 ^ read_u64_le_ptr(base_ptr.add(cand)) };
                        let tz = diff.trailing_zeros();
                        if tz >= 48 {
                            let mlen = if diff != 0 {
                                (tz >> 3) as usize
                            } else {
                                (8 + common_prefix_len_fast(
                                    &slice[cand + 8..],
                                    &slice[pos + 8..b_end],
                                ))
                                .min(65_535)
                            };
                            if mlen > best_exp_len {
                                let m_lo = if best_exp_len < MIN_MATCH {
                                    MIN_MATCH
                                } else {
                                    best_exp_len + 1
                                };
                                best_exp_len = mlen;
                                if best_exp_len >= 4 && pos + best_exp_len < b_end {
                                    end_u32 = unsafe {
                                        read_u32_le_ptr(base_ptr.add(pos + best_exp_len - 3))
                                    };
                                }
                                if mlen > best_len {
                                    best_len = mlen;
                                }
                                let oc = usize::from(pvlz_off_code_only(off));
                                let covered = prev_match_len > mlen
                                    && prev_match_pos + 1 == i
                                    && cur_cost >= prev_match_cost;
                                relax_range(
                                    i,
                                    cur_cost,
                                    m_lo,
                                    mlen,
                                    off,
                                    oc,
                                    covered,
                                    &price,
                                    &mut dp_cost,
                                    &mut dp_mlen,
                                    &mut dp_off,
                                );
                                if best_exp_len >= NICE_LEN || pos + best_exp_len >= b_end {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 5. Probe 2-way `16K × 2` L1D `3B` short-match table (`<= 4096B`) so cheap close
        //    3B matches can compete in DP even when a distant 4B match was found!
        let h3 = ((((cur8 as u32) & 0x00FF_FFFF).wrapping_mul(0x9E37_79B1) >> 18) as usize) << 1;
        let raw3_0 = ht3[h3];
        let raw3_1 = ht3[h3 + 1];
        ht3[h3 + 1] = raw3_0;
        ht3[h3] = ht_base + (pos as u32);
        if cur_cost + u32::from(price.of_tab[3]) < dp_cost[i + 3] {
            for raw3 in [raw3_0, raw3_1] {
                if raw3 < ht_base {
                    break;
                }
                let cand3 = (raw3 - ht_base) as usize;
                if cand3 < pos {
                    let off3 = pos - cand3;
                    if off3 <= 4096 {
                        let d3 = unsafe { (cur8 as u32) ^ read_u32_le_ptr(base_ptr.add(cand3)) };
                        if d3.trailing_zeros() >= 24 {
                            let oc = usize::from(pvlz_off_code_only(off3));
                            relax_range(
                                i,
                                cur_cost,
                                PVLZ_MIN_MATCH,
                                PVLZ_MIN_MATCH,
                                off3,
                                oc,
                                false,
                                &price,
                                &mut dp_cost,
                                &mut dp_mlen,
                                &mut dp_off,
                            );
                            break;
                        }
                    }
                }
            }
        }

        if best_len >= PVLZ_MIN_MATCH {
            prev_match_pos = i;
            prev_match_len = best_len;
            prev_match_cost = cur_cost;
        }
        if best_len >= FAST_FWD_LEN {
            skip_until = skip_until.max(i + best_len);
        }
    }

    // Backward trace reusing `dp_cost` (`rel_pos`), `dp_rep0` (`off`), and `enc.active_pairs` (`mlen: u16`) — zero allocs, zero aliasing!
    dp_cost.clear();
    dp_rep0.clear();
    let mut trace_mlen = core::mem::take(&mut enc.active_pairs);
    trace_mlen.clear();
    let mut cur_i = block_len;
    while cur_i > 0 {
        let mlen = dp_mlen[cur_i] as usize;
        if mlen == 0 {
            cur_i -= 1;
        } else {
            let off = dp_off[cur_i];
            cur_i -= mlen;
            dp_cost.push(cur_i as u32);
            dp_rep0.push(off);
            trace_mlen.push(mlen as u16);
        }
    }

    let num_m = dp_cost.len();
    let mut sink = PvlzBitSink::new(enc, b_start, block_len, track_sub);
    let mut anchor = b_start;
    for k in (0..num_m).rev() {
        let mpos = b_start + (dp_cost[k] as usize);
        let mlen = usize::from(trace_mlen[k]);
        let off = dp_rep0[k] as usize;
        let shift_rep = usize::from(mpos == anchor && mpos > b_start);
        let mut rep_idx = None;
        for (r, &ro) in rep.iter().enumerate().take(shift_rep + 3).skip(shift_rep) {
            if ro == off {
                rep_idx = Some(r as u8);
                break;
            }
        }
        sink.emit_seq(slice, anchor, mpos, mlen, off, rep_idx, rep);
        anchor = mpos + mlen;
    }

    let cur_rep0 = rep[0];
    let n_seqs = sink.finish(slice, anchor, b_end, cur_rep0);
    enc.pvlz_row_tags = r_tags;
    enc.pvlz_row_head = r_head;
    enc.pvlz_row_pos = r_pos;
    enc.pvlz_long_ht = lht_vec;
    enc.pvlz_l1_ht = ht3_vec;
    enc.raw_ll = dp_cost;
    enc.raw_ml = dp_mlen;
    enc.raw_off = dp_off;
    enc.pair_counts = dp_rep0;
    enc.pvlz_short_ht = dp_rep1;
    enc.pvlz_dp_rep2 = dp_rep2;
    enc.pvlz_dp_rep3 = dp_rep3;
    enc.active_pairs = trace_mlen;
    n_seqs
}
