// SPDX-License-Identifier: Apache-2.0

//! Stateless 64 KiB `u16`-offset LZ77 matchfinders and SIMD sequence executor.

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

use crate::MIN_MATCH;
use crate::error::Result;
use crate::error::lz_ensure;
use crate::error::lz_err;
use crate::prefilter::estimate_lit_quarter_bits;
use crate::simd::common_prefix_len_fast;
use crate::simd::copy_pak_overlap_cold;
use crate::simd::copy_window_match_overlap_cold;
use crate::simd::copy16_neon;
use crate::simd::copy32_neon;
use crate::simd::match_row_tags16;
use crate::simd::read_u64_le_ptr;
use crate::simd::wildcopy_step16;
use crate::simd::wildcopy_step32_cold;

/// Maximum literal or match length representable in a single rapid sequence (`< u32::MAX`).
pub(crate) const MAX_RAPID_LEN: usize = 0x7FFF_FFFF;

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
            skip_until = (i + best_len).saturating_sub(2);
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
