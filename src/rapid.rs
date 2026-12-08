// SPDX-License-Identifier: Apache-2.0

//! Stateless `64 KiB` `u16`-offset modes (`Rapid`, `Sprint`, `RapidOpt` — `mode = 10`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::inline_always,
    clippy::missing_const_for_fn,
    clippy::ptr_as_ptr,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unnecessary_cast
)]

use pivco::ByteOptions;
use pivco::MAX_BYTE_BLOCK_SIZE;

use crate::MIN_MATCH;
use crate::WILDCOPY_SLACK;
use crate::error::Result;
use crate::error::lz_ensure;
use crate::error::lz_ensure_eq;
use crate::error::lz_err;
use crate::matchfinder::PvlzPriceModel;
use crate::prefilter::estimate_lit_quarter_bits;
use crate::simd::common_prefix_len_fast;
use crate::simd::copy_padded_to_out;
use crate::simd::copy_pak_overlap_cold;
use crate::simd::copy_window_match;
use crate::simd::copy_window_match_overlap_cold;
use crate::simd::copy16_neon;
use crate::simd::copy32_neon;
use crate::simd::match_row_tags16;
use crate::simd::read_u64_le_ptr;
use crate::simd::wildcopy_step16;
use crate::simd::wildcopy_step32_cold;
use crate::stage_prof::sp_add;
use crate::stage_prof::sp_now;
use crate::workspace::Decoder;
use crate::workspace::Encoder;

/// Maximum literal or match length representable in a single rapid sequence (`< u32::MAX`).
pub(crate) const MAX_RAPID_LEN: usize = 0x7FFF_FFFF;

// ============================================================================
// PVLZ-Rapid (`mode = 10`): Stateless `64 KiB` `u16` Offsets, Zero `rep[0..3]`,
// Zero `raw_bits`, 2-Way Lazy Matchfinder + `PIVCO-PH(d7)` Literals & Tokens
// ============================================================================

#[inline(always)]
pub(crate) fn push_rapid_len_overflow(rem: usize, extra_len: &mut Vec<u8>) {
    if rem < 255 {
        extra_len.push(rem as u8);
    } else {
        extra_len.push(255);
        extra_len.extend_from_slice(&(rem as u32).to_le_bytes());
    }
}

#[inline(always)]
pub(crate) fn read_rapid_len_overflow(extra_len: &[u8], el_pos: &mut usize) -> Result<usize> {
    let p = *el_pos;
    lz_ensure!(p < extra_len.len(), "Truncated PVLZ Rapid extra_len");
    let b = extra_len[p];
    if b < 255 {
        *el_pos = p + 1;
        Ok(15 + usize::from(b))
    } else {
        lz_ensure!(
            p + 5 <= extra_len.len(),
            "Truncated u32 PVLZ Rapid extra_len"
        );
        *el_pos = p + 5;
        let v = u32::from_le_bytes([
            extra_len[p + 1],
            extra_len[p + 2],
            extra_len[p + 3],
            extra_len[p + 4],
        ]);
        usize::try_from(v)
            .ok()
            .and_then(|x| x.checked_add(15))
            .ok_or_else(|| lz_err!("PVLZ Rapid extra_len overflow"))
    }
}

/// Zero-cost sequence sink shared between packed `PVLZ mode = 10` and split-stream `transform`.
pub(crate) trait RapidSeqSink {
    fn reserve_for_block(&mut self, block_len: usize, max_seqs: usize);

    /// # Safety
    /// `lit_src` must be valid for `ll` bytes (and `16` bytes if `slice_rem >= 16`).
    unsafe fn push_seq(
        &mut self,
        lit_src: *const u8,
        ll: usize,
        ml_m4: usize,
        off_m1: u16,
        slice_rem: usize,
    );

    /// # Safety
    /// `tail_src` must be valid for `tail_len` bytes.
    unsafe fn finish(&mut self, tail_src: *const u8, tail_len: usize) -> (usize, usize);
}

struct PackedRapidSink<'a> {
    literals: &'a mut Vec<u8>,
    seq_tok_buf: &'a mut Vec<u8>,
    raw_bits_buf: &'a mut Vec<u8>,
    extra_len_buf: &'a mut Vec<u8>,
    lit_base: *mut u8,
    tok_base: *mut u8,
    lit_p: *mut u8,
    tok_p: *mut u8,
    offs_p: *mut [u8; 2],
}

impl<'a> PackedRapidSink<'a> {
    #[inline(always)]
    fn new(
        literals: &'a mut Vec<u8>,
        seq_tok_buf: &'a mut Vec<u8>,
        raw_bits_buf: &'a mut Vec<u8>,
        extra_len_buf: &'a mut Vec<u8>,
    ) -> Self {
        Self {
            literals,
            seq_tok_buf,
            raw_bits_buf,
            extra_len_buf,
            lit_base: core::ptr::null_mut(),
            tok_base: core::ptr::null_mut(),
            lit_p: core::ptr::null_mut(),
            tok_p: core::ptr::null_mut(),
            offs_p: core::ptr::null_mut(),
        }
    }
}

impl RapidSeqSink for PackedRapidSink<'_> {
    #[inline(always)]
    fn reserve_for_block(&mut self, block_len: usize, max_seqs: usize) {
        self.literals.clear();
        self.literals.reserve(block_len + WILDCOPY_SLACK + 32);
        self.seq_tok_buf.clear();
        self.seq_tok_buf.reserve(max_seqs);
        self.raw_bits_buf.clear();
        self.raw_bits_buf.reserve(max_seqs * 2);
        self.extra_len_buf.clear();
        self.lit_base = self.literals.as_mut_ptr();
        self.tok_base = self.seq_tok_buf.as_mut_ptr();
        self.lit_p = self.lit_base;
        self.tok_p = self.tok_base;
        self.offs_p = self.raw_bits_buf.as_mut_ptr().cast::<[u8; 2]>();
    }

    #[inline(always)]
    unsafe fn push_seq(
        &mut self,
        lit_src: *const u8,
        ll: usize,
        ml_m4: usize,
        off_m1: u16,
        slice_rem: usize,
    ) {
        unsafe {
            if ll > 0 {
                if ll <= 16 && slice_rem >= 16 {
                    self.lit_p
                        .cast::<u128>()
                        .write_unaligned(lit_src.cast::<u128>().read_unaligned());
                } else {
                    core::ptr::copy_nonoverlapping(lit_src, self.lit_p, ll);
                }
                self.lit_p = self.lit_p.add(ll);
            }
            let ll4 = if ll < 15 {
                ll as u8
            } else {
                push_rapid_len_overflow(ll - 15, self.extra_len_buf);
                15
            };
            let ml4 = if ml_m4 < 15 {
                ml_m4 as u8
            } else {
                push_rapid_len_overflow(ml_m4 - 15, self.extra_len_buf);
                15
            };
            *self.tok_p = (ll4 << 4) | ml4;
            self.tok_p = self.tok_p.add(1);
            self.offs_p.write(off_m1.to_le_bytes());
            self.offs_p = self.offs_p.add(1);
        }
    }

    #[inline(always)]
    unsafe fn finish(&mut self, tail_src: *const u8, tail_len: usize) -> (usize, usize) {
        unsafe {
            let num_seqs = self.tok_p.offset_from(self.tok_base) as usize;
            let mut lit_total = self.lit_p.offset_from(self.lit_base) as usize;
            if tail_len > 0 {
                core::ptr::copy_nonoverlapping(tail_src, self.lit_p, tail_len);
                lit_total += tail_len;
            }
            self.literals.set_len(lit_total);
            self.seq_tok_buf.set_len(num_seqs);
            self.raw_bits_buf.set_len(num_seqs * 2);
            (num_seqs, lit_total)
        }
    }
}

/// Stateless `64 KiB` 2-way `4B` hash + 1-step lazy matchfinder shared by `Rapid` and
/// `transform::MatchMode::Fast`.
pub(crate) fn find_pvlz_rapid_seqs<const ENTROPY: bool, S: RapidSeqSink>(
    slice: &[u8],
    b_start: usize,
    b_end: usize,
    ht_base: u32,
    sht: &mut [u32],
    sink: &mut S,
) -> (usize, usize) {
    const MAX_OFF_RAPID: usize = 65_536;

    #[inline(always)]
    fn probe_2way(
        slice: &[u8],
        base_ptr: *const u8,
        pos: usize,
        b_end: usize,
        cur8: u64,
        ht_base: u32,
        sht: &mut [u32],
    ) -> (usize, usize) {
        let sslot = (((cur8 as u32).wrapping_mul(0x9E37_79B1) >> 16) as usize) << 1;
        let raw0 = sht[sslot];
        let raw1 = sht[sslot + 1];
        sht[sslot + 1] = raw0;
        sht[sslot] = ht_base + (pos as u32);
        let mut best_len = 0usize;
        let mut best_off = 0usize;
        for raw in [raw0, raw1] {
            if raw < ht_base {
                break;
            }
            let cand = (raw - ht_base) as usize;
            if cand >= pos {
                continue;
            }
            let off = pos - cand;
            if off <= MAX_OFF_RAPID {
                let diff = unsafe { cur8 ^ read_u64_le_ptr(base_ptr.add(cand)) };
                if (diff as u32) == 0 {
                    let mlen = if diff != 0 {
                        (diff.trailing_zeros() >> 3) as usize
                    } else {
                        (8 + common_prefix_len_fast(&slice[cand + 8..], &slice[pos + 8..b_end]))
                            .min(MAX_RAPID_LEN)
                    };
                    if mlen > best_len {
                        best_len = mlen;
                        best_off = off;
                    }
                }
            }
        }
        (best_len, best_off)
    }

    let block_len = b_end - b_start;
    let max_seqs = block_len / MIN_MATCH + 8;
    sink.reserve_for_block(block_len, max_seqs);

    let base_ptr = slice.as_ptr();
    if block_len < 8 {
        return unsafe { sink.finish(base_ptr.add(b_start), block_len) };
    }

    let sht = &mut sht[..131_072]; // 2-way `64K x 2` `4B` hash!
    let fast_limit = b_end - 8;
    let mut anchor = b_start;
    let mut pos = b_start;
    let mut misses = 0usize;

    while pos < fast_limit {
        let cur8 = unsafe { read_u64_le_ptr(base_ptr.add(pos)) };
        let (mut best_len, mut best_off) =
            probe_2way(slice, base_ptr, pos, b_end, cur8, ht_base, sht);
        if best_len >= MIN_MATCH {
            let mut best_pos = pos;
            // 1-step lazy match evaluation (same quality as ZXC-6/L3!).
            let lazy_cap = if ENTROPY { 24 } else { 16 };
            if best_len < lazy_cap && pos + 1 < fast_limit {
                let p1 = pos + 1;
                let n8 = unsafe { read_u64_le_ptr(base_ptr.add(p1)) };
                let (nlen, noff) = probe_2way(slice, base_ptr, p1, b_end, n8, ht_base, sht);
                if nlen >= best_len + 2 {
                    best_len = nlen;
                    best_off = noff;
                    best_pos = p1;
                }
            }

            let ll = best_pos - anchor;
            unsafe {
                sink.push_seq(
                    base_ptr.add(anchor),
                    ll,
                    best_len - MIN_MATCH,
                    (best_off - 1) as u16,
                    slice.len() - anchor,
                );
            }

            let end = best_pos + best_len;
            if best_len >= 6 && end <= fast_limit {
                let t_pos = end - 2;
                let t8 = unsafe { read_u64_le_ptr(base_ptr.add(t_pos)) };
                let tslot = (((t8 as u32).wrapping_mul(0x9E37_79B1) >> 16) as usize) << 1;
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
    }

    unsafe { sink.finish(base_ptr.add(anchor), b_end - anchor) }
}

pub(crate) fn encode_pvlz_rapid_block<const ENTROPY: bool>(
    slice: &[u8],
    b_start: usize,
    b_end: usize,
    lit_qbits: isize,
    ht_base: u32,
    enc: &mut Encoder,
    out: &mut Vec<u8>,
) -> Result<()> {
    let block = &slice[b_start..b_end];
    let block_len = block.len();
    if block_len < 64 {
        out.push(0);
        out.extend_from_slice(&(block_len as u32).to_le_bytes());
        out.extend_from_slice(block);
        return Ok(());
    }

    let mut sht_vec = core::mem::take(&mut enc.pvlz_short_ht);
    let tlz = sp_now!();
    let (num_seqs, lit_total) = {
        let mut sink = PackedRapidSink::new(
            &mut enc.literals,
            &mut enc.seq_tok_buf,
            &mut enc.raw_bits_buf,
            &mut enc.extra_len_buf,
        );
        find_pvlz_rapid_seqs::<ENTROPY, _>(slice, b_start, b_end, ht_base, &mut sht_vec, &mut sink)
    };
    enc.pvlz_short_ht = sht_vec;
    sp_add!(ENC_LZ, tlz);

    let mut lit_mode = 0u8;
    let mut tok_mode = 0u8;
    let mut tok_wire = core::mem::take(&mut enc.pvlz_rapid_tok_wire);
    tok_wire.clear();

    let t_el = sp_now!();
    if ENTROPY {
        let ph7 = ByteOptions::ph()
            .with_max_depth(7)
            .with_block_size(MAX_BYTE_BLOCK_SIZE);
        if lit_total >= 512 && estimate_lit_quarter_bits(&enc.literals) <= 27 {
            enc.stream_tmp.clear();
            if enc
                .byte_enc
                .compress_into(&enc.literals, ph7, &mut enc.stream_tmp)
                .is_ok()
                && enc.stream_tmp.len() + 32 < lit_total
            {
                lit_mode = 1;
            }
        }
        sp_add!(ENC_ENT_LIT, t_el);
        let t_et = sp_now!();
        if num_seqs >= 512
            && estimate_lit_quarter_bits(&enc.seq_tok_buf) <= 27
            && enc
                .byte_enc
                .compress_into(&enc.seq_tok_buf, ph7, &mut tok_wire)
                .is_ok()
            && tok_wire.len() + 32 < num_seqs
        {
            tok_mode = 1;
        }
        sp_add!(ENC_ENT_TOK, t_et);
    } else {
        sp_add!(ENC_ENT_LIT, t_el);
    }
    let lit_wire_len = if lit_mode == 1 {
        enc.stream_tmp.len()
    } else {
        lit_total
    };
    let tok_wire_len = if tok_mode == 1 {
        tok_wire.len()
    } else {
        num_seqs
    };

    let rapid_wire_len = 27 + lit_wire_len + tok_wire_len + enc.extra_len_buf.len() + num_seqs * 2;
    if ENTROPY {
        let ph7 = ByteOptions::ph()
            .with_max_depth(7)
            .with_block_size(MAX_BYTE_BLOCK_SIZE);
        let raw_est_bytes = (block_len * (lit_qbits.clamp(4, 32) as usize)) >> 5;
        if lit_qbits <= 26 && 24 + raw_est_bytes < rapid_wire_len {
            let mut pure_tmp = Vec::new();
            enc.byte_enc.compress_into(block, ph7, &mut pure_tmp)?;
            if 9 + pure_tmp.len() < rapid_wire_len && 9 + pure_tmp.len() < 5 + block_len {
                enc.pvlz_rapid_tok_wire = tok_wire;
                out.push(1);
                out.extend_from_slice(&(block_len as u32).to_le_bytes());
                out.extend_from_slice(&(pure_tmp.len() as u32).to_le_bytes());
                out.extend_from_slice(&pure_tmp);
                return Ok(());
            }
        }
    }

    let min_save = if ENTROPY { 8 } else { (block_len >> 6) + 64 };
    if num_seqs == 0 || rapid_wire_len + min_save >= block_len {
        enc.pvlz_rapid_tok_wire = tok_wire;
        out.push(0);
        out.extend_from_slice(&(block_len as u32).to_le_bytes());
        out.extend_from_slice(block);
        return Ok(());
    }

    out.reserve(rapid_wire_len);
    out.push(10);
    out.extend_from_slice(&(block_len as u32).to_le_bytes());
    out.extend_from_slice(&(num_seqs as u32).to_le_bytes());
    out.extend_from_slice(&(lit_total as u32).to_le_bytes());
    out.extend_from_slice(&(enc.extra_len_buf.len() as u32).to_le_bytes());
    out.push(lit_mode);
    out.extend_from_slice(&(lit_wire_len as u32).to_le_bytes());
    if lit_mode == 1 {
        out.extend_from_slice(&enc.stream_tmp);
    } else {
        out.extend_from_slice(&enc.literals);
    }
    out.push(tok_mode);
    out.extend_from_slice(&(tok_wire_len as u32).to_le_bytes());
    if tok_mode == 1 {
        out.extend_from_slice(&tok_wire);
    } else {
        out.extend_from_slice(&enc.seq_tok_buf);
    }
    out.extend_from_slice(&enc.extra_len_buf);
    out.extend_from_slice(&enc.raw_bits_buf);
    enc.pvlz_rapid_tok_wire = tok_wire;
    Ok(())
}

/// NEON 4-wide piecewise-constant DP relaxation (`m in m_lo..=m_hi`, constant cost `nc`,
/// `dp_pick[i + m] = (m << 16) | off_m1`). Modeled on `zxc_opt_dp_update_const_cost`.
#[inline(always)]
pub(crate) fn relax_sprint_const_span(
    dp_cost: &mut [u32],
    dp_pick: &mut [u32],
    i: usize,
    m_lo: usize,
    m_hi: usize,
    nc: u32,
    off_m1: u32,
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
        use core::arch::aarch64::vst1q_u32;
        let cost_p = dp_cost.as_mut_ptr();
        let pick_p = dp_pick.as_mut_ptr();
        let v_nc = unsafe { vdupq_n_u32(nc) };
        let v_step = unsafe { vdupq_n_u32(4u32 << 16) };
        let mut v_pick = unsafe {
            let init: [u32; 4] = [
                ((m as u32) << 16) | off_m1,
                (((m + 1) as u32) << 16) | off_m1,
                (((m + 2) as u32) << 16) | off_m1,
                (((m + 3) as u32) << 16) | off_m1,
            ];
            vld1q_u32(init.as_ptr())
        };
        while m + 3 <= m_hi {
            unsafe {
                let cp = cost_p.add(i + m);
                let cur_c = vld1q_u32(cp);
                let better = vcgtq_u32(cur_c, v_nc);
                if core::arch::aarch64::vmaxvq_u32(better) != 0 {
                    let pp = pick_p.add(i + m);
                    vst1q_u32(cp, vbslq_u32(better, v_nc, cur_c));
                    vst1q_u32(pp, vbslq_u32(better, v_pick, vld1q_u32(pp)));
                }
                v_pick = vaddq_u32(v_pick, v_step);
            }
            m += 4;
        }
    }
    while m <= m_hi {
        let dst = i + m;
        if nc < dp_cost[dst] {
            dp_cost[dst] = nc;
            dp_pick[dst] = ((m as u32) << 16) | off_m1;
        }
        m += 1;
    }
}

/// Builds a standalone per-byte literal price table (quarter-bits, clamped to `4..=42`)
/// matching [`PvlzPriceModel::build`] when no cross-block tree cache is present.
pub(crate) fn build_standalone_lit_price_tab(block: &[u8], lit_qbits: isize) -> [u8; 256] {
    let avg_q = (lit_qbits.clamp(18, 32)) as u8;
    let mut lit_q = [avg_q; 256];
    if block.len() < 512 {
        return lit_q;
    }
    let mut cnt = [0u32; 256];
    let mut total = 0u32;
    let step = (block.len() / 4096).max(1);
    let mut k = 0usize;
    while k < block.len() {
        cnt[usize::from(block[k])] += 1;
        total += 1;
        k += step;
    }
    if total > 0 {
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
    lit_q
}

/// NEON Tag Row-Hash arrival-state DP matchfinder shared by `Sprint` (`ENTROPY = false`),
/// `RapidOpt` (`ENTROPY = true`), and `transform::MatchMode::{Balanced, Optimal}`.
///
/// Returns `Some((num_seqs, lit_total))`, or `None` if `!ENTROPY` triggered the early
/// incompressible bailout (in which case `sink` is untouched).
#[expect(clippy::too_many_lines)]
pub(crate) fn find_pvlz_sprint_seqs<const ENTROPY: bool, S: RapidSeqSink>(
    slice: &[u8],
    b_start: usize,
    b_end: usize,
    lit_qbits: isize,
    lit_price_tab: Option<&[u8; 256]>,
    ht_base: u32,
    r_tags: &mut [u8],
    r_head: &mut [u8],
    r_pos: &mut [u32],
    dp_cost: &mut Vec<u32>,
    dp_pick: &mut Vec<u32>,
    match_pos_buf: &mut Vec<u32>,
    sink: &mut S,
) -> Option<(usize, usize)> {
    const MAX_OFF_SPRINT: usize = 65_535;
    let nice_len: usize = if ENTROPY { 192 } else { 128 };
    let fast_fwd_len: usize = 256;
    let max_probes: usize = if ENTROPY { 32 } else { 16 };

    let block = &slice[b_start..b_end];
    let block_len = block.len();
    let base_ptr = slice.as_ptr();
    if block_len < MIN_MATCH {
        sink.reserve_for_block(block_len, 0);
        return Some(unsafe { sink.finish(base_ptr.add(b_start), block_len) });
    }

    dp_cost.clear();
    dp_cost.resize(block_len + 1, u32::MAX);
    // Packed `(mlen_u16 << 16) | (off_m1_u16)`; `mlen == 0` denotes a 1-byte literal transition.
    // Always reset `dp_pick` so reusing scratch across blocks can never follow a stale pick.
    dp_pick.clear();
    dp_pick.resize(block_len + 1, 0);
    dp_cost[0] = 0;

    let max_probe_rel = block_len.saturating_sub(4);
    let mut skip_until = 0usize;
    let mut last_off = 0usize;
    let mut prev_match_pos = usize::MAX;
    let mut prev_match_len = 0usize;
    let mut prev_match_cost = u32::MAX;

    let relax_match = |dp_cost: &mut [u32],
                       dp_pick: &mut [u32],
                       i: usize,
                       cur_cost: u32,
                       m_lo: usize,
                       m_hi: usize,
                       off_m1: u32,
                       covered: bool| {
        if covered {
            // Covered by previous position's longer match: only relax segment boundaries + `m_hi`.
            for &m in &[18usize, 273usize, m_hi] {
                if m >= m_lo && m <= m_hi {
                    let mc = if ENTROPY {
                        if m < 19 {
                            88u32
                        } else if m < 274 {
                            120u32
                        } else {
                            248u32
                        }
                    } else if m < 19 {
                        3u32
                    } else if m < 274 {
                        4u32
                    } else {
                        8u32
                    };
                    let nc = cur_cost.saturating_add(mc);
                    if nc < dp_cost[i + m] {
                        dp_cost[i + m] = nc;
                        dp_pick[i + m] = ((m as u32) << 16) | off_m1;
                    }
                }
            }
            return;
        }
        // Segment 1: `m in 4..=18` (no extra_len byte).
        if m_lo <= 18 {
            let s1_hi = m_hi.min(18);
            let mc1 = if ENTROPY { 88u32 } else { 3u32 };
            relax_sprint_const_span(
                dp_cost,
                dp_pick,
                i,
                m_lo,
                s1_hi,
                cur_cost.saturating_add(mc1),
                off_m1,
            );
        }
        // Segment 2: `m in 19..=273` (+1 extra_len byte).
        if m_hi >= 19 {
            let s2_lo = m_lo.max(19);
            let s2_hi = m_hi.min(273);
            if s2_lo <= s2_hi {
                let mc2 = if ENTROPY { 120u32 } else { 4u32 };
                relax_sprint_const_span(
                    dp_cost,
                    dp_pick,
                    i,
                    s2_lo,
                    s2_hi,
                    cur_cost.saturating_add(mc2),
                    off_m1,
                );
            }
        }
        // Segment 3: `m >= 274` (flat 5B overflow: `255` + `u32`).
        if m_hi >= 274 {
            let s3_lo = m_lo.max(274);
            let mc3 = if ENTROPY { 248u32 } else { 8u32 };
            relax_sprint_const_span(
                dp_cost,
                dp_pick,
                i,
                s3_lo,
                m_hi,
                cur_cost.saturating_add(mc3),
                off_m1,
            );
        }
    };

    for i in 0..block_len {
        if !ENTROPY && i == 16_384 && dp_cost[i] + 256 >= 16_384 {
            let mid_incomp = if block_len >= 65_536 {
                let mid = block_len >> 1;
                estimate_lit_quarter_bits(&block[mid..(mid + 4096).min(block_len)]) >= 29
            } else {
                true
            };
            if mid_incomp {
                return None;
            }
        }
        let cur_cost = dp_cost[i];
        let pos = b_start + i;
        let lit_step = if let Some(tab) = lit_price_tab {
            if lit_qbits > 28 {
                32u32
            } else {
                u32::from(tab[usize::from(unsafe { *base_ptr.add(pos) })].min(38))
            }
        } else {
            1u32
        };
        let lit_cost = cur_cost.saturating_add(lit_step);
        if lit_cost < dp_cost[i + 1] {
            dp_cost[i + 1] = lit_cost;
            dp_pick[i + 1] = 0;
        }
        if i >= max_probe_rel {
            continue;
        }

        let cur4 = unsafe { base_ptr.add(pos).cast::<u32>().read_unaligned() };
        let h4 = cur4.wrapping_mul(0x9E37_79B1);
        // `RapidOpt` (`ENTROPY`): `32K × 32-way` NEON Tag Row-Hash; `Sprint`: `32K × 16-way`.
        let row = (h4 >> 17) as usize;
        let tag8 = ((h4 >> 9) as u8) | 1;
        let (row_base, way_mask) = if ENTROPY {
            (row << 5, 31u8)
        } else {
            (row << 4, 15u8)
        };

        if i < skip_until {
            if i.trailing_zeros() >= 2 {
                let nh = r_head[row].wrapping_sub(1) & way_mask;
                r_head[row] = nh;
                let ins_idx = row_base | usize::from(nh);
                r_tags[ins_idx] = tag8;
                r_pos[ins_idx] = ht_base + (pos as u32);
            }
            continue;
        }

        // Strict dominated-position pruning for BOTH `Sprint` and `RapidOpt`: if `i + 1` is
        // already reachable for `<= cur_cost`, keep the row table warm and skip probing!
        if dp_cost[i + 1] <= cur_cost {
            let nh = r_head[row].wrapping_sub(1) & way_mask;
            r_head[row] = nh;
            let ins_idx = row_base | usize::from(nh);
            r_tags[ins_idx] = tag8;
            r_pos[ins_idx] = ht_base + (pos as u32);
            continue;
        }

        let old_head = r_head[row] & way_mask;
        let mask32 = if ENTROPY {
            let m_lo = u32::from(match_row_tags16(
                unsafe { r_tags.as_ptr().add(row_base) },
                tag8,
            ));
            let m_hi = u32::from(match_row_tags16(
                unsafe { r_tags.as_ptr().add(row_base + 16) },
                tag8,
            ));
            m_lo | (m_hi << 16)
        } else {
            u32::from(match_row_tags16(
                unsafe { r_tags.as_ptr().add(row_base) },
                tag8,
            ))
        };
        let new_head = old_head.wrapping_sub(1) & way_mask;
        r_head[row] = new_head;
        let ins_idx = row_base | usize::from(new_head);
        r_tags[ins_idx] = tag8;
        r_pos[ins_idx] = ht_base + (pos as u32);

        let rem_len = (b_end - pos).min(65_535);
        let mut best_len = 0usize;
        let mut best_off = 0usize;

        // Repeat-offset seed (`zxc_compress.c:613-635`): test `last_off` first to raise `best_len`!
        if last_off > 0 && last_off <= pos && last_off <= MAX_OFF_SPRINT {
            let rcand = pos - last_off;
            let cand4 = unsafe { base_ptr.add(rcand).cast::<u32>().read_unaligned() };
            if cand4 == cur4 {
                let mlen = if rem_len >= 8 {
                    let diff = unsafe {
                        read_u64_le_ptr(base_ptr.add(pos)) ^ read_u64_le_ptr(base_ptr.add(rcand))
                    };
                    if diff != 0 {
                        (diff.trailing_zeros() >> 3) as usize
                    } else {
                        (8 + common_prefix_len_fast(&slice[rcand + 8..], &slice[pos + 8..b_end]))
                            .min(rem_len)
                    }
                } else {
                    (4 + common_prefix_len_fast(&slice[rcand + 4..], &slice[pos + 4..b_end]))
                        .min(rem_len)
                };
                if mlen >= MIN_MATCH {
                    best_len = mlen;
                    best_off = last_off;
                    let covered = prev_match_len > mlen
                        && prev_match_pos + 1 == i
                        && cur_cost >= prev_match_cost;
                    relax_match(
                        dp_cost,
                        dp_pick,
                        i,
                        cur_cost,
                        MIN_MATCH,
                        mlen,
                        (last_off - 1) as u32,
                        covered,
                    );
                }
            }
        }

        if mask32 != 0 && best_len < nice_len && best_len < rem_len {
            let mut end_u32 = if best_len >= MIN_MATCH {
                unsafe {
                    base_ptr
                        .add(pos + best_len - 3)
                        .cast::<u32>()
                        .read_unaligned()
                }
            } else {
                0u32
            };
            let mut ordered_mask = if ENTROPY {
                mask32.rotate_right(u32::from(old_head))
            } else {
                u32::from((mask32 as u16).rotate_right(u32::from(old_head)))
            };
            let mut probed = 0usize;
            while ordered_mask != 0 && probed < max_probes {
                let rel = ordered_mask.trailing_zeros() as usize;
                ordered_mask &= ordered_mask - 1;
                let slot = (usize::from(old_head) + rel) & usize::from(way_mask);
                let raw_p = r_pos[row_base | slot];
                if raw_p < ht_base {
                    break;
                }
                let cand = (raw_p - ht_base) as usize;
                if cand >= pos {
                    continue;
                }
                let off = pos - cand;
                if off > MAX_OFF_SPRINT {
                    break;
                }
                probed += 1;

                if best_len >= MIN_MATCH && best_len < rem_len {
                    let cand_end = unsafe {
                        base_ptr
                            .add(cand + best_len - 3)
                            .cast::<u32>()
                            .read_unaligned()
                    };
                    if cand_end != end_u32 {
                        continue;
                    }
                }

                let cand4 = unsafe { base_ptr.add(cand).cast::<u32>().read_unaligned() };
                if cand4 == cur4 {
                    let mlen = if rem_len >= 8 {
                        let diff = unsafe {
                            read_u64_le_ptr(base_ptr.add(pos)) ^ read_u64_le_ptr(base_ptr.add(cand))
                        };
                        if diff != 0 {
                            (diff.trailing_zeros() >> 3) as usize
                        } else {
                            (8 + common_prefix_len_fast(&slice[cand + 8..], &slice[pos + 8..b_end]))
                                .min(rem_len)
                        }
                    } else {
                        (4 + common_prefix_len_fast(&slice[cand + 4..], &slice[pos + 4..b_end]))
                            .min(rem_len)
                    };

                    if mlen > best_len {
                        let prev_best = best_len.max(MIN_MATCH - 1);
                        best_len = mlen;
                        best_off = off;
                        if best_len < rem_len {
                            end_u32 = unsafe {
                                base_ptr
                                    .add(pos + best_len - 3)
                                    .cast::<u32>()
                                    .read_unaligned()
                            };
                        }
                        let covered = prev_match_len > mlen
                            && prev_match_pos + 1 == i
                            && cur_cost >= prev_match_cost;
                        relax_match(
                            dp_cost,
                            dp_pick,
                            i,
                            cur_cost,
                            prev_best + 1,
                            mlen,
                            (off - 1) as u32,
                            covered,
                        );
                        if best_len >= nice_len || best_len == rem_len {
                            break;
                        }
                    }
                }
            }
        }

        if best_len >= MIN_MATCH {
            last_off = best_off;
            prev_match_pos = i;
            prev_match_len = best_len;
            prev_match_cost = cur_cost;
        }
        if best_len >= fast_fwd_len && best_off > 0 {
            skip_until = skip_until.max(i + best_len);
        }
    }

    // Backward trace reusing `match_pos_buf` (`rel_pos`) and `dp_cost` (`packed pick`) — zero allocs!
    match_pos_buf.clear();
    dp_cost.clear();
    let mut cur_i = block_len;
    while cur_i > 0 {
        let pick = dp_pick[cur_i];
        let mlen = (pick >> 16) as usize;
        if mlen == 0 {
            cur_i -= 1;
        } else {
            cur_i -= mlen;
            match_pos_buf.push(cur_i as u32);
            dp_cost.push(pick);
        }
    }

    let num_seqs = match_pos_buf.len();
    sink.reserve_for_block(block_len, num_seqs);

    let mut anchor = b_start;
    for k in (0..num_seqs).rev() {
        let mpos = b_start + (match_pos_buf[k] as usize);
        let pick = dp_cost[k];
        let mlen = (pick >> 16) as usize;
        let off_m1 = (pick & 0xFFFF) as u16;
        let ll = mpos - anchor;
        unsafe {
            sink.push_seq(
                base_ptr.add(anchor),
                ll,
                mlen - MIN_MATCH,
                off_m1,
                slice.len() - anchor,
            );
        }
        anchor = mpos + mlen;
    }
    Some(unsafe { sink.finish(base_ptr.add(anchor), b_end - anchor) })
}

/// Optimal-parse `64 KiB` stateless-offset encoder (`mode = 10` with raw or `PIVCO-PH` streams).
///
/// Uses a **NEON Tag Row-Hash** (`16K × 16-way` for `Sprint`, `32K × 32-way` for `RapidOpt` —
/// zero serial pointer chasing!), 4-byte end-gate, repeat-offset seed, dominated-position pruning,
/// and full-span NEON piecewise-constant arrival-state DP so decode jumps directly into the
/// 4x-batched `exec_pvlz_rapid_fast` kernel.
#[expect(clippy::too_many_lines)]
pub(crate) fn encode_pvlz_sprint_block<const ENTROPY: bool>(
    slice: &[u8],
    b_start: usize,
    b_end: usize,
    lit_qbits: isize,
    ht_base: u32,
    enc: &mut Encoder,
    out: &mut Vec<u8>,
) -> Result<()> {
    let block = &slice[b_start..b_end];
    let block_len = block.len();
    if block_len < 64 {
        out.push(0);
        out.extend_from_slice(&(block_len as u32).to_le_bytes());
        out.extend_from_slice(block);
        return Ok(());
    }

    let price = ENTROPY.then(|| PvlzPriceModel::build(slice, b_start, b_end, lit_qbits, enc));
    let tlz = sp_now!();
    let mut r_tags = core::mem::take(&mut enc.pvlz_row_tags);
    let mut r_head = core::mem::take(&mut enc.pvlz_row_head);
    let mut r_pos = core::mem::take(&mut enc.pvlz_row_pos);
    let mut dp_cost = core::mem::take(&mut enc.raw_ll);
    let mut dp_pick = core::mem::take(&mut enc.raw_ml);
    let mut match_pos_buf = core::mem::take(&mut enc.raw_off);

    let res = {
        let mut sink = PackedRapidSink::new(
            &mut enc.literals,
            &mut enc.seq_tok_buf,
            &mut enc.raw_bits_buf,
            &mut enc.extra_len_buf,
        );
        find_pvlz_sprint_seqs::<ENTROPY, _>(
            slice,
            b_start,
            b_end,
            lit_qbits,
            price.as_ref().map(|p| &p.lit_tab),
            ht_base,
            &mut r_tags,
            &mut r_head,
            &mut r_pos,
            &mut dp_cost,
            &mut dp_pick,
            &mut match_pos_buf,
            &mut sink,
        )
    };
    enc.pvlz_row_tags = r_tags;
    enc.pvlz_row_head = r_head;
    enc.pvlz_row_pos = r_pos;
    enc.raw_ll = dp_cost;
    enc.raw_ml = dp_pick;
    enc.raw_off = match_pos_buf;
    sp_add!(ENC_LZ, tlz);

    let Some((num_seqs, lit_total)) = res else {
        out.push(0);
        out.extend_from_slice(&(block_len as u32).to_le_bytes());
        out.extend_from_slice(block);
        return Ok(());
    };
    let ph_lit = ByteOptions::ph()
        .with_max_depth(if lit_total >= 4096 { 10 } else { 9 })
        .with_block_size(MAX_BYTE_BLOCK_SIZE);
    let ph_tok = ByteOptions::ph()
        .with_max_depth(if num_seqs >= 4096 { 10 } else { 9 })
        .with_block_size(MAX_BYTE_BLOCK_SIZE);

    let t_el = sp_now!();
    let mut lit_mode = 0u8;
    if ENTROPY && lit_total >= 512 && estimate_lit_quarter_bits(&enc.literals) <= 28 {
        enc.stream_tmp.clear();
        if enc
            .byte_enc
            .compress_into(&enc.literals, ph_lit, &mut enc.stream_tmp)
            .is_ok()
            && enc.stream_tmp.len() + 32 < lit_total
        {
            lit_mode = 1;
        }
    }
    sp_add!(ENC_ENT_LIT, t_el);
    let lit_wire_len = if lit_mode == 1 {
        enc.stream_tmp.len()
    } else {
        lit_total
    };

    let t_et = sp_now!();
    let mut tok_mode = 0u8;
    let mut tok_wire = core::mem::take(&mut enc.pvlz_rapid_tok_wire);
    tok_wire.clear();
    if ENTROPY
        && num_seqs >= 512
        && estimate_lit_quarter_bits(&enc.seq_tok_buf) <= 28
        && enc
            .byte_enc
            .compress_into(&enc.seq_tok_buf, ph_tok, &mut tok_wire)
            .is_ok()
        && tok_wire.len() + 32 < num_seqs
    {
        tok_mode = 1;
    }
    sp_add!(ENC_ENT_TOK, t_et);
    let tok_wire_len = if tok_mode == 1 {
        tok_wire.len()
    } else {
        num_seqs
    };

    let sprint_wire_len = 27 + lit_wire_len + tok_wire_len + enc.extra_len_buf.len() + num_seqs * 2;

    // Small-alphabet fallback (e.g. 4-symbol DNA) -> `PurePivco` (`mode = 1`, `~6 GB/s` dec).
    let raw_est_bytes = (block_len * (lit_qbits.clamp(4, 32) as usize)) >> 5;
    if lit_qbits <= 26 && 24 + raw_est_bytes < sprint_wire_len {
        let mut pure_tmp = Vec::new();
        enc.byte_enc.compress_into(block, ph_lit, &mut pure_tmp)?;
        if 9 + pure_tmp.len() < sprint_wire_len && 9 + pure_tmp.len() < 5 + block_len {
            enc.pvlz_rapid_tok_wire = tok_wire;
            out.push(1);
            out.extend_from_slice(&(block_len as u32).to_le_bytes());
            out.extend_from_slice(&(pure_tmp.len() as u32).to_le_bytes());
            out.extend_from_slice(&pure_tmp);
            return Ok(());
        }
    }

    if num_seqs == 0 || sprint_wire_len + 8 >= block_len {
        enc.pvlz_rapid_tok_wire = tok_wire;
        out.push(0);
        out.extend_from_slice(&(block_len as u32).to_le_bytes());
        out.extend_from_slice(block);
        return Ok(());
    }

    out.reserve(sprint_wire_len);
    out.push(10);
    out.extend_from_slice(&(block_len as u32).to_le_bytes());
    out.extend_from_slice(&(num_seqs as u32).to_le_bytes());
    out.extend_from_slice(&(lit_total as u32).to_le_bytes());
    out.extend_from_slice(&(enc.extra_len_buf.len() as u32).to_le_bytes());
    out.push(lit_mode);
    out.extend_from_slice(&(lit_wire_len as u32).to_le_bytes());
    if lit_mode == 1 {
        out.extend_from_slice(&enc.stream_tmp);
    } else {
        out.extend_from_slice(&enc.literals);
    }
    out.push(tok_mode);
    out.extend_from_slice(&(tok_wire_len as u32).to_le_bytes());
    if tok_mode == 1 {
        out.extend_from_slice(&tok_wire);
    } else {
        out.extend_from_slice(&enc.seq_tok_buf);
    }
    out.extend_from_slice(&enc.extra_len_buf);
    out.extend_from_slice(&enc.raw_bits_buf);
    enc.pvlz_rapid_tok_wire = tok_wire;
    Ok(())
}

/// Zero-cost stream cursor shared between packed `PVLZ mode = 10` and split-stream `transform`.
pub(crate) trait RapidExecCursor {
    /// Loads the next 4 match offsets (`>= 1`).
    ///
    /// # Safety
    /// At least 4 sequences must remain.
    unsafe fn load_off4(&self) -> [usize; 4];

    /// Advances the offset stream pointer(s) by `n` sequences.
    ///
    /// # Safety
    /// At least `n` sequences must remain.
    unsafe fn advance_off(&mut self, n: usize);

    /// Loads the next single match offset (`>= 1`).
    ///
    /// # Safety
    /// At least 1 sequence must remain.
    unsafe fn load_off1(&self) -> usize;

    /// Returns `true` if a 4-sequence 1-byte-overflow batch can be safely decoded without
    /// hitting a `0xFF` 5-byte overflow or running past the end of the extra-length stream(s).
    ///
    /// # Safety
    /// Cursor pointers must remain within their originating slices.
    unsafe fn can_batch_1b_overflow(&self) -> bool;

    /// Branchlessly reads a 1-byte literal-length overflow when `is_ov == 1`, advancing by `is_ov`.
    ///
    /// # Safety
    /// Must only be called inside a batch validated by [`Self::can_batch_1b_overflow`].
    unsafe fn next_ll_ov(&mut self, is_ov: usize) -> usize;

    /// Branchlessly reads a 1-byte match-length overflow when `is_ov == 1`, advancing by `is_ov`.
    ///
    /// # Safety
    /// Must only be called inside a batch validated by [`Self::can_batch_1b_overflow`].
    unsafe fn next_ml_ov(&mut self, is_ov: usize) -> usize;

    /// Attempts to decode a single sequence's `(ll, ml)` when at least one nibble is `15`,
    /// returning `None` (without mutating `self`) if a `255` 5-byte overflow or end-of-stream is hit.
    ///
    /// # Safety
    /// Cursor pointers must remain within their originating slices.
    unsafe fn try_single_ov(&mut self, ll4: usize, ml4: usize) -> Option<(usize, usize)>;
}

struct PackedRapidCursor {
    offs_p: *const u8,
    el_p: *const u8,
    safe_el_end: *const u8,
}

impl RapidExecCursor for PackedRapidCursor {
    #[inline(always)]
    unsafe fn load_off4(&self) -> [usize; 4] {
        let o4 = unsafe { read_u64_le_ptr(self.offs_p) };
        [
            ((o4 & 0xFFFF) as usize) + 1,
            (((o4 >> 16) & 0xFFFF) as usize) + 1,
            (((o4 >> 32) & 0xFFFF) as usize) + 1,
            (((o4 >> 48) & 0xFFFF) as usize) + 1,
        ]
    }

    #[inline(always)]
    unsafe fn advance_off(&mut self, n: usize) {
        self.offs_p = unsafe { self.offs_p.add(n * 2) };
    }

    #[inline(always)]
    unsafe fn load_off1(&self) -> usize {
        usize::from(u16::from_le_bytes(unsafe {
            *(self.offs_p.cast::<[u8; 2]>())
        })) + 1
    }

    #[inline(always)]
    unsafe fn can_batch_1b_overflow(&self) -> bool {
        unsafe {
            if self.safe_el_end.offset_from(self.el_p) < 8 {
                return false;
            }
            let e8 = read_u64_le_ptr(self.el_p);
            let inv_e = !e8;
            (inv_e.wrapping_sub(0x0101_0101_0101_0101) & !inv_e & 0x8080_8080_8080_8080) == 0
        }
    }

    #[inline(always)]
    unsafe fn next_ll_ov(&mut self, is_ov: usize) -> usize {
        unsafe {
            let v = is_ov * usize::from(*self.el_p);
            self.el_p = self.el_p.add(is_ov);
            v
        }
    }

    #[inline(always)]
    unsafe fn next_ml_ov(&mut self, is_ov: usize) -> usize {
        unsafe {
            let v = is_ov * usize::from(*self.el_p);
            self.el_p = self.el_p.add(is_ov);
            v
        }
    }

    #[inline(always)]
    unsafe fn try_single_ov(&mut self, ll4: usize, ml4: usize) -> Option<(usize, usize)> {
        unsafe {
            if self.el_p >= self.safe_el_end {
                return None;
            }
            let mut next_el = self.el_p;
            let ll = if ll4 < 15 {
                ll4
            } else {
                let b = usize::from(*next_el);
                if b == 255 {
                    return None;
                }
                next_el = next_el.add(1);
                15 + b
            };
            let ml = MIN_MATCH
                + if ml4 < 15 {
                    ml4
                } else {
                    let b = usize::from(*next_el);
                    if b == 255 {
                        return None;
                    }
                    next_el = next_el.add(1);
                    15 + b
                };
            self.el_p = next_el;
            Some((ll, ml))
        }
    }
}

#[inline(never)]
#[expect(clippy::too_many_arguments)]
pub(crate) unsafe fn exec_pvlz_rapid_fast<const CHECK_OFF: bool, C: RapidExecCursor>(
    out_base: *mut u8,
    out_len: usize,
    mut out_p: *mut u8,
    fast_out_end: *mut u8,
    mut lit_p: *const u8,
    fast_lit_end: *const u8,
    mut tok_p: *const u8,
    tok_end: *const u8,
    cursor: &mut C,
) -> (*mut u8, *const u8, *const u8, bool) {
    unsafe {
        while tok_p < tok_end && out_p < fast_out_end && lit_p < fast_lit_end {
            // 4x batched fast path (modeled on ZXC `DECODE_SPL_BATCH_4X`): handles BOTH
            // non-overflow batches (`ll <= 14, ml <= 18`) AND 1-byte overflow batches (`ll <= 269,
            // ml <= 273`, verified via 1 SWAR `0xFF` peek), unlocking 4x batching on
            // >99% of `RapidOpt`/`Sprint`/`Rapid` sequences!
            while tok_end.offset_from(tok_p) >= 4 && out_p < fast_out_end && lit_p < fast_lit_end {
                let t4 = u32::from_le_bytes(*(tok_p.cast::<[u8; 4]>()));
                let inv = !t4;
                if (inv.wrapping_sub(0x1111_1111) & !inv & 0x8888_8888) == 0 {
                    let offs = cursor.load_off4();
                    for (k, &off) in offs.iter().enumerate() {
                        let tok = (t4 >> (k * 8)) & 0xFF;
                        let ll4 = (tok >> 4) as usize;
                        let ml = MIN_MATCH + ((tok & 0x0F) as usize);

                        copy16_neon(out_p, lit_p);
                        let mp = out_p.add(ll4);
                        if CHECK_OFF {
                            let cur_out_pos = mp.offset_from(out_base) as usize;
                            if off > cur_out_pos {
                                return (out_p, lit_p, tok_p.add(k), false);
                            }
                        }
                        let sp = mp.sub(off);
                        if off >= 32 {
                            copy32_neon(mp, sp);
                        } else if off >= 18 {
                            copy16_neon(mp, sp);
                            mp.add(16)
                                .cast::<u16>()
                                .write_unaligned(sp.add(16).cast::<u16>().read_unaligned());
                        } else if off >= ml && ml <= 16 {
                            copy16_neon(mp, sp);
                        } else {
                            copy_pak_overlap_cold(mp, off, ml);
                        }
                        lit_p = lit_p.add(ll4);
                        out_p = mp.add(ml);
                    }
                    tok_p = tok_p.add(4);
                    cursor.advance_off(4);
                    continue;
                }

                // 1-byte overflow 4x batch: max 4*(269+273)=2168B out, 4*269=1076B lit.
                if fast_out_end.offset_from(out_p) < 1640
                    || fast_lit_end.offset_from(lit_p) < 840
                    || !cursor.can_batch_1b_overflow()
                {
                    break;
                }
                let offs = cursor.load_off4();
                for (k, &off) in offs.iter().enumerate() {
                    let tok = (t4 >> (k * 8)) & 0xFF;
                    let ll4 = (tok >> 4) as usize;
                    let ml4 = (tok & 0x0F) as usize;
                    let ll = ll4 + cursor.next_ll_ov(usize::from(ll4 == 15));
                    let ml = MIN_MATCH + ml4 + cursor.next_ml_ov(usize::from(ml4 == 15));
                    copy16_neon(out_p, lit_p);
                    if ll > 16 {
                        wildcopy_step32_cold(out_p.add(16), lit_p.add(16), ll - 16);
                    }
                    let mp = out_p.add(ll);
                    if CHECK_OFF {
                        let cur_out_pos = mp.offset_from(out_base) as usize;
                        if off > cur_out_pos {
                            return (out_p, lit_p, tok_p.add(k), false);
                        }
                    }
                    let sp = mp.sub(off);
                    if off >= 32 {
                        copy32_neon(mp, sp);
                        if ml > 32 {
                            wildcopy_step32_cold(mp.add(32), sp.add(32), ml - 32);
                        }
                    } else if off >= 16 {
                        copy16_neon(mp, sp);
                        if ml > 16 {
                            wildcopy_step16(mp.add(16), sp.add(16), ml - 16);
                        }
                    } else if off >= ml && ml <= 16 {
                        copy16_neon(mp, sp);
                    } else {
                        copy_pak_overlap_cold(mp, off, ml);
                    }
                    lit_p = lit_p.add(ll);
                    out_p = mp.add(ml);
                }
                tok_p = tok_p.add(4);
                cursor.advance_off(4);
            }
            if tok_p >= tok_end || out_p >= fast_out_end || lit_p >= fast_lit_end {
                break;
            }

            let tok = *tok_p;
            let off = cursor.load_off1();
            let ll4 = usize::from(tok >> 4);
            let ml4 = usize::from(tok & 0x0F);

            if (ll4 < 15) && (ml4 < 15) {
                out_p
                    .cast::<u128>()
                    .write_unaligned(lit_p.cast::<u128>().read_unaligned());
                let mp = out_p.add(ll4);
                if CHECK_OFF {
                    let cur_out_pos = mp.offset_from(out_base) as usize;
                    if off > cur_out_pos {
                        return (out_p, lit_p, tok_p, false);
                    }
                }
                let ml = MIN_MATCH + ml4;
                let sp = mp.sub(off);
                if off >= 18 {
                    mp.cast::<u128>()
                        .write_unaligned(sp.cast::<u128>().read_unaligned());
                    mp.add(16)
                        .cast::<u16>()
                        .write_unaligned(sp.add(16).cast::<u16>().read_unaligned());
                } else if off >= ml && ml <= 16 {
                    mp.cast::<u128>()
                        .write_unaligned(sp.cast::<u128>().read_unaligned());
                } else {
                    let cur_out_pos = mp.offset_from(out_base) as usize;
                    copy_window_match_overlap_cold(out_base, out_len, cur_out_pos, off, ml);
                }
                lit_p = lit_p.add(ll4);
                out_p = mp.add(ml);
                tok_p = tok_p.add(1);
                cursor.advance_off(1);
                continue;
            }

            let Some((ll, ml)) = cursor.try_single_ov(ll4, ml4) else {
                break;
            };

            let mp = out_p.add(ll);
            if CHECK_OFF {
                let cur_out_pos = mp.offset_from(out_base) as usize;
                if off > cur_out_pos {
                    return (out_p, lit_p, tok_p, false);
                }
            }
            if ll > 0 {
                wildcopy_step16(out_p, lit_p, ll);
                lit_p = lit_p.add(ll);
            }
            if off >= 16 {
                wildcopy_step16(mp, mp.sub(off), ml);
            } else {
                let cur_out_pos = mp.offset_from(out_base) as usize;
                copy_window_match_overlap_cold(out_base, out_len, cur_out_pos, off, ml);
            }
            out_p = mp.add(ml);
            tok_p = tok_p.add(1);
            cursor.advance_off(1);
        }
        (out_p, lit_p, tok_p, true)
    }
}

pub(crate) fn decode_pvlz_rapid_block(
    bwire: &[u8],
    block_raw_len: usize,
    dec: &mut Decoder,
    out: &mut [u8],
    out_start: usize,
) -> Result<usize> {
    lz_ensure!(bwire.len() >= 27, "Truncated PVLZ Rapid header");
    let num_seqs = u32::from_le_bytes([bwire[5], bwire[6], bwire[7], bwire[8]]) as usize;
    let lit_total = u32::from_le_bytes([bwire[9], bwire[10], bwire[11], bwire[12]]) as usize;
    let el_len = u32::from_le_bytes([bwire[13], bwire[14], bwire[15], bwire[16]]) as usize;
    let mut cur = 17usize;

    let lit_mode = bwire[cur];
    let lit_wire_len = u32::from_le_bytes([
        bwire[cur + 1],
        bwire[cur + 2],
        bwire[cur + 3],
        bwire[cur + 4],
    ]) as usize;
    cur += 5;
    lz_ensure!(
        cur + lit_wire_len <= bwire.len(),
        "Truncated PVLZ Rapid lits"
    );
    let lit_wire_start = cur;
    cur += lit_wire_len;

    lz_ensure!(cur + 5 <= bwire.len(), "Truncated PVLZ Rapid tok hdr");
    let tok_mode = bwire[cur];
    let tok_wire_len = u32::from_le_bytes([
        bwire[cur + 1],
        bwire[cur + 2],
        bwire[cur + 3],
        bwire[cur + 4],
    ]) as usize;
    cur += 5;
    lz_ensure!(
        cur + tok_wire_len <= bwire.len(),
        "Truncated PVLZ Rapid toks"
    );
    let tok_wire_start = cur;
    cur += tok_wire_len;

    let el_start = cur;
    let offs_start = el_start
        .checked_add(el_len)
        .ok_or_else(|| lz_err!("PVLZ Rapid el overflow"))?;
    let end_wire = num_seqs
        .checked_mul(2)
        .and_then(|o| offs_start.checked_add(o))
        .ok_or_else(|| lz_err!("PVLZ Rapid offs overflow"))?;
    lz_ensure!(
        num_seqs >= 1 && end_wire == bwire.len(),
        "Invalid PVLZ Rapid payload length"
    );
    lz_ensure!(
        lit_total <= block_raw_len && num_seqs <= block_raw_len,
        "PVLZ Rapid literal/sequence count exceeds block size"
    );

    let t_dl = sp_now!();
    let lits_padded: &[u8] = if lit_mode == 0
        && lit_wire_len == lit_total
        && lit_wire_start + lit_total + 32 <= end_wire
    {
        &bwire[lit_wire_start..end_wire]
    } else if lit_mode == 0 {
        lz_ensure_eq!(lit_wire_len, lit_total, "PVLZ Rapid raw lit mismatch");
        let need = lit_total + WILDCOPY_SLACK;
        if dec.lit_buf.len() < need {
            dec.lit_buf.resize(need, 0);
        }
        dec.lit_buf[..lit_total]
            .copy_from_slice(&bwire[lit_wire_start..lit_wire_start + lit_total]);
        &dec.lit_buf[..need]
    } else {
        let need = lit_total + WILDCOPY_SLACK;
        if dec.lit_buf.len() < need {
            dec.lit_buf.resize(need, 0);
        }
        let d = dec.byte_dec.decompress_into(
            &bwire[lit_wire_start..lit_wire_start + lit_wire_len],
            &mut dec.lit_buf[..lit_total],
        )?;
        lz_ensure_eq!(d, lit_total, "PVLZ Rapid PIVCO lit mismatch");
        &dec.lit_buf[..need]
    };
    sp_add!(DEC_ENT_LIT, t_dl);

    let t_dt = sp_now!();
    let toks: &[u8] = if tok_mode == 0 {
        lz_ensure_eq!(tok_wire_len, num_seqs, "PVLZ Rapid raw tok mismatch");
        &bwire[tok_wire_start..tok_wire_start + num_seqs]
    } else {
        if dec.tok_buf.len() < num_seqs + WILDCOPY_SLACK {
            dec.tok_buf.resize(num_seqs + WILDCOPY_SLACK, 0);
        }
        let d = dec.byte_dec.decompress_into(
            &bwire[tok_wire_start..tok_wire_start + tok_wire_len],
            &mut dec.tok_buf[..num_seqs],
        )?;
        lz_ensure_eq!(d, num_seqs, "PVLZ Rapid PIVCO tok mismatch");
        &dec.tok_buf[..num_seqs]
    };
    sp_add!(DEC_ENT_TOK, t_dt);

    let t_ex = sp_now!();
    let extra_len = &bwire[el_start..offs_start];
    let offs_bytes = &bwire[offs_start..end_wire];
    let out_block_end = out_start + block_raw_len;
    let out_len = out.len();
    let lit_base = lits_padded.as_ptr();
    let tok_base = toks.as_ptr();
    let offs_base = offs_bytes.as_ptr();
    let el_base = extra_len.as_ptr();

    let mut lit_rel = 0usize;
    let mut out_pos = out_start;
    let mut el_pos = 0usize;
    let mut i = 0usize;

    let fast_out_limit = out_block_end.saturating_sub(580);
    let fast_lit_limit = lit_total
        .saturating_sub(288)
        .min(lits_padded.len().saturating_sub(288));
    let safe_el_limit = el_len.saturating_sub(2);

    while i < num_seqs {
        if out_pos < fast_out_limit && lit_rel < fast_lit_limit {
            // Reacquire `out_base` on each fast-path entry so mutable reborrows of `out`
            // in the scalar fallback never invalidate a cached raw pointer under Stacked Borrows.
            let out_base = out.as_mut_ptr();
            let mut cursor = unsafe {
                PackedRapidCursor {
                    offs_p: offs_base.add(i * 2),
                    el_p: el_base.add(el_pos),
                    safe_el_end: el_base.add(safe_el_limit),
                }
            };
            let (new_out_p, new_lit_p, new_tok_p, ok) = if out_pos >= 65_536 {
                unsafe {
                    exec_pvlz_rapid_fast::<false, _>(
                        out_base,
                        out_len,
                        out_base.add(out_pos),
                        out_base.add(fast_out_limit),
                        lit_base.add(lit_rel),
                        lit_base.add(fast_lit_limit),
                        tok_base.add(i),
                        tok_base.add(num_seqs),
                        &mut cursor,
                    )
                }
            } else {
                let checked_lim = fast_out_limit.min(65_536);
                unsafe {
                    exec_pvlz_rapid_fast::<true, _>(
                        out_base,
                        out_len,
                        out_base.add(out_pos),
                        out_base.add(checked_lim),
                        lit_base.add(lit_rel),
                        lit_base.add(fast_lit_limit),
                        tok_base.add(i),
                        tok_base.add(num_seqs),
                        &mut cursor,
                    )
                }
            };
            lz_ensure!(ok, "Invalid PVLZ Rapid offset");
            out_pos = unsafe { new_out_p.offset_from(out_base) as usize };
            lit_rel = unsafe { new_lit_p.offset_from(lit_base) as usize };
            i = unsafe { new_tok_p.offset_from(tok_base) as usize };
            el_pos = unsafe { cursor.el_p.offset_from(el_base) as usize };
            if i == num_seqs {
                break;
            }
            if out_pos >= 65_536
                && out_pos < fast_out_limit
                && lit_rel < fast_lit_limit
                && el_pos < safe_el_limit
                && extra_len[el_pos] != 255
                && extra_len[el_pos + 1] != 255
            {
                continue;
            }
        }

        let tok = toks[i];
        let off = usize::from(u16::from_le_bytes([
            offs_bytes[i * 2],
            offs_bytes[i * 2 + 1],
        ])) + 1;
        let ll4 = usize::from(tok >> 4);
        let ml4 = usize::from(tok & 0x0F);
        let ll = if ll4 < 15 {
            ll4
        } else {
            read_rapid_len_overflow(extra_len, &mut el_pos)?
        };
        let ml_extra = if ml4 < 15 {
            ml4
        } else {
            read_rapid_len_overflow(extra_len, &mut el_pos)?
        };
        let ml = MIN_MATCH
            .checked_add(ml_extra)
            .ok_or_else(|| lz_err!("PVLZ Rapid ml overflow"))?;
        let m_pos = out_pos
            .checked_add(ll)
            .ok_or_else(|| lz_err!("PVLZ Rapid ll overflow"))?;
        let next_out = m_pos
            .checked_add(ml)
            .ok_or_else(|| lz_err!("PVLZ Rapid ml overflow"))?;
        lz_ensure!(
            off <= m_pos && next_out <= out_block_end && lit_rel + ll <= lit_total,
            "Invalid PVLZ Rapid sequence"
        );
        if ll > 0 {
            copy_padded_to_out(out, out_pos, lits_padded, lit_rel, ll);
            lit_rel += ll;
        }
        copy_window_match(out, m_pos, off, ml);
        out_pos = next_out;
        i += 1;
    }

    let rem_lit = lit_total
        .checked_sub(lit_rel)
        .ok_or_else(|| lz_err!("PVLZ Rapid literal overrun"))?;
    lz_ensure!(
        el_pos == extra_len.len() && out_pos + rem_lit == out_block_end,
        "PVLZ Rapid trailing literal mismatch"
    );
    copy_padded_to_out(out, out_pos, lits_padded, lit_rel, rem_lit);
    sp_add!(DEC_LZ_EXEC, t_ex);
    Ok(block_raw_len)
}
