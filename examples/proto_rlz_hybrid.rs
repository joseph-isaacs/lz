// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
//
// Standalone prototype: Hybrid PIVCO-RLZ (60 KiB Shared Read-Only Reference Dictionary
// + Intra-Page 4 KiB Local LZ) for fast 4 KiB independent random-access pages.
//
// Unified 64 KiB Virtual Window per 4 KiB page (zero extra bits in u16 offset):
// - `off < 61_440` (0xF000): shared read-only dict match at `&dict[off..]`
//   (zero overlap, unconditional 16B/32B NEON copy).
// - `off >= 61_440` (0xF000): intra-page local match at `op - (off - 61_439)`
//   (distance `1..=4,096` inside current 4 KiB page, clean RLE/overlap handling).
//
// Implements two wire formats:
// 1. `Hybrid-RLZ-PAK`: raw packed u32 sequences `[ll: u8, ml_m5: u8, off: u16]` + raw literals.
// 2. `Hybrid-RLZ-PIVCO`: `PIVCO-PH` shared corpus-wide literal & token trees decoded per 4 KiB page.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::inline_always,
    clippy::items_after_statements,
    clippy::many_single_char_names,
    clippy::panic,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unwrap_used,
    clippy::use_debug
)]

use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::{Duration, Instant};

use pivco::{ByteDecoder, ByteEncoder, ByteOptions, PivcoTree, histogram};

const PAGE_SIZE: usize = 4096;
const DICT_SIZE: usize = 61_440; // 0xF000 = 60 KiB (240 x 256B slices)
const LOCAL_OFF_BASE: usize = DICT_SIZE; // 61_440..=65_535 -> local dist 1..=4,096
const SLACK: usize = 32;
const SENTINEL_LEN: usize = 64;
const POISON_BYTE: u8 = 0xA5;

const SLICE_LEN: usize = 256;
const NUM_SLICES: usize = DICT_SIZE / SLICE_LEN; // 240 x 256B = 60 KiB

const DICT_HASH_BITS: usize = 16;
const DICT_HASH_SIZE: usize = 1 << DICT_HASH_BITS; // 64K x u32 (2-way u16)

const LOCAL_HASH_BITS: usize = 11;
const LOCAL_HASH_SIZE: usize = 1 << LOCAL_HASH_BITS; // 2K x u32 (2-way u16, 8 KiB in L1)
const LOCAL_HASH_MASK: usize = LOCAL_HASH_SIZE - 1;

const EMPTY_SLOT: u32 = 0xFFFF;
const EMPTY_ENTRY: u32 = 0xFFFF_FFFF;
const RAW_PAGE_MARKER: u16 = 0xFFFF;
const NO_MATCH_ML_M5: u8 = 255;
const MAX_MATCH_LEN: usize = 5 + 254; // 259 (ml_m5 in 0..=254; 255 = literal-only)

const MAGIC_PAK: [u8; 4] = *b"HRLP";
const MAGIC_PH: [u8; 4] = *b"HRLH";

#[inline(always)]
fn hash5(word: u64) -> usize {
    let w5 = word & 0x00FF_FFFF_FFFF;
    (w5.wrapping_mul(0x9E37_79B1_85EB_CA87) >> (64 - DICT_HASH_BITS)) as usize
}

#[inline(always)]
unsafe fn read_u64_le(ptr: *const u8) -> u64 {
    unsafe { ptr.cast::<u64>().read_unaligned().to_le() }
}

#[inline(always)]
unsafe fn read_u32_le(ptr: *const u8) -> u32 {
    unsafe { ptr.cast::<u32>().read_unaligned().to_le() }
}

#[inline(always)]
unsafe fn read_u16_le(ptr: *const u8) -> u16 {
    unsafe { ptr.cast::<u16>().read_unaligned().to_le() }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn copy16(dst: *mut u8, src: *const u8) {
    use core::arch::aarch64::{vld1q_u8, vst1q_u8};
    unsafe {
        vst1q_u8(dst, vld1q_u8(src));
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
unsafe fn copy16(dst: *mut u8, src: *const u8) {
    unsafe {
        core::ptr::copy_nonoverlapping(src, dst, 16);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn copy32(dst: *mut u8, src: *const u8) {
    use core::arch::aarch64::{vld1q_u8, vst1q_u8};
    unsafe {
        let v0 = vld1q_u8(src);
        let v1 = vld1q_u8(src.add(16));
        vst1q_u8(dst, v0);
        vst1q_u8(dst.add(16), v1);
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
unsafe fn copy32(dst: *mut u8, src: *const u8) {
    unsafe {
        core::ptr::copy_nonoverlapping(src, dst, 32);
    }
}

#[inline(always)]
unsafe fn wildcopy16(mut dst: *mut u8, mut src: *const u8, len: usize) {
    unsafe {
        let end = dst.add(len);
        loop {
            copy16(dst, src);
            dst = dst.add(16);
            src = src.add(16);
            if dst >= end {
                break;
            }
        }
    }
}

#[inline(always)]
unsafe fn wildcopy32(mut dst: *mut u8, mut src: *const u8, len: usize) {
    unsafe {
        let end = dst.add(len);
        loop {
            copy32(dst, src);
            dst = dst.add(32);
            src = src.add(32);
            if dst >= end {
                break;
            }
        }
    }
}

/// Exact overlapping / RLE copy for intra-page local matches (`dist >= 1`),
/// guaranteed never to write past `dst.add(len)`.
#[inline(always)]
unsafe fn copy_local_exact(dst: *mut u8, src: *const u8, dist: usize, len: usize) {
    unsafe {
        if dist == 1 {
            core::ptr::write_bytes(dst, *src, len);
        } else if dist >= len {
            core::ptr::copy_nonoverlapping(src, dst, len);
        } else {
            for k in 0..len {
                *dst.add(k) = *src.add(k);
            }
        }
    }
}

#[inline(always)]
unsafe fn match_len_5plus(a: *const u8, b: *const u8, max_len: usize) -> usize {
    let mut len = 5usize;
    unsafe {
        while len + 8 <= max_len {
            let diff = read_u64_le(a.add(len)) ^ read_u64_le(b.add(len));
            if diff != 0 {
                return len + (diff.trailing_zeros() >> 3) as usize;
            }
            len += 8;
        }
        while len < max_len && *a.add(len) == *b.add(len) {
            len += 1;
        }
    }
    len
}

#[derive(Clone, Copy)]
struct PhPageMeta {
    n_seqs: u16,
    lit_start: u32,
    lit_len: u16,
    tok_start: u32,
    extra_start: u32,
    extra_len: u16,
    off_start: u32,
}

#[derive(Default, Clone, Copy)]
struct MatchStats {
    dict_matches: u64,
    local_matches: u64,
    dict_bytes: u64,
    local_bytes: u64,
}

struct HybridRlzEncoder {
    dict: Vec<u8>,
    dict_table: Vec<u32>,
    local_table: Vec<u32>,
    page_seqs: Vec<u32>,
    page_lits: Vec<u8>,
    // Intermediate storage for Hybrid-RLZ-PIVCO
    all_lits: Vec<u8>,
    all_toks: Vec<u8>,
    all_extras: Vec<u8>,
    all_offs: Vec<u16>,
    page_meta: Vec<PhPageMeta>,
    byte_enc: ByteEncoder,
    lit_tmp: Vec<u8>,
    tok_tmp: Vec<u8>,
    last_stats: MatchStats,
}

impl HybridRlzEncoder {
    fn new() -> Self {
        Self {
            dict: vec![0u8; DICT_SIZE + SLACK],
            dict_table: vec![EMPTY_ENTRY; DICT_HASH_SIZE],
            local_table: vec![EMPTY_ENTRY; LOCAL_HASH_SIZE],
            page_seqs: Vec::with_capacity(1024),
            page_lits: Vec::with_capacity(PAGE_SIZE + SLACK),
            all_lits: Vec::new(),
            all_toks: Vec::new(),
            all_extras: Vec::new(),
            all_offs: Vec::new(),
            page_meta: Vec::new(),
            byte_enc: ByteEncoder::with_capacity(PAGE_SIZE),
            lit_tmp: Vec::with_capacity(PAGE_SIZE + 64),
            tok_tmp: Vec::with_capacity(1024 + 64),
            last_stats: MatchStats::default(),
        }
    }

    /// Deterministically sample a 60 KiB read-only dictionary D from `input` and index it
    /// once with a 64K x u32 (2-way packed u16) hash table.
    fn build_and_index_dict(&mut self, input: &[u8]) -> usize {
        let dict_len = input.len().min(DICT_SIZE);
        self.dict.resize(dict_len + SLACK, 0);
        if input.len() <= DICT_SIZE {
            self.dict[..dict_len].copy_from_slice(input);
        } else {
            let step = (input.len() - SLICE_LEN) / (NUM_SLICES - 1);
            for i in 0..NUM_SLICES {
                let off = i * step;
                let dst_off = i * SLICE_LEN;
                self.dict[dst_off..dst_off + SLICE_LEN]
                    .copy_from_slice(&input[off..off + SLICE_LEN]);
            }
        }
        self.dict[dict_len..dict_len + SLACK].fill(0);

        self.dict_table.fill(EMPTY_ENTRY);
        if dict_len >= 5 {
            let dptr = self.dict.as_ptr();
            let tptr = self.dict_table.as_mut_ptr();
            let limit = dict_len - 5;
            for pos in 0..=limit {
                let word = unsafe { read_u64_le(dptr.add(pos)) };
                let h = hash5(word);
                unsafe {
                    let prev = *tptr.add(h);
                    *tptr.add(h) = (pos as u32) | ((prev & 0xFFFF) << 16);
                }
            }
        }
        dict_len
    }

    /// Probe both local intra-page hash table and shared dict hash table at `pos`.
    /// Returns `(best_ml, encoded_off, is_local)`.
    #[inline(always)]
    unsafe fn find_best_match(
        pptr: *const u8,
        plen: usize,
        pos: usize,
        word: u64,
        h_dict: usize,
        dptr: *const u8,
        dict_len: usize,
        dtptr: *const u32,
        ltptr: *const u32,
    ) -> (usize, usize, bool) {
        let rem = plen - pos;
        let max_page_ml = MAX_MATCH_LEN.min(rem);
        let mut best_ml = 0usize;
        let mut best_off = 0usize;
        let mut best_is_local = false;

        unsafe {
            // 1. Probe shared dictionary (2-way)
            let d_entry = *dtptr.add(h_dict);
            if d_entry != EMPTY_ENTRY {
                let p0 = (d_entry & 0xFFFF) as usize;
                let w0 = read_u64_le(dptr.add(p0));
                if (w0 ^ word).trailing_zeros() >= 40 {
                    let max_ml = max_page_ml.min(dict_len - p0);
                    let ml = match_len_5plus(pptr.add(pos), dptr.add(p0), max_ml);
                    best_ml = ml;
                    best_off = p0;
                }
                let p1 = (d_entry >> 16) as usize;
                if p1 != EMPTY_SLOT as usize {
                    let w1 = read_u64_le(dptr.add(p1));
                    if (w1 ^ word).trailing_zeros() >= 40 {
                        let max_ml = max_page_ml.min(dict_len - p1);
                        let ml = match_len_5plus(pptr.add(pos), dptr.add(p1), max_ml);
                        if ml > best_ml {
                            best_ml = ml;
                            best_off = p1;
                        }
                    }
                }
            }

            // 2. Probe intra-page local hash table (2-way)
            let l_entry = *ltptr.add(h_dict & LOCAL_HASH_MASK);
            if l_entry != EMPTY_ENTRY {
                let lp0 = (l_entry & 0xFFFF) as usize;
                if lp0 < pos {
                    let w0 = read_u64_le(pptr.add(lp0));
                    if (w0 ^ word).trailing_zeros() >= 40 {
                        let ml = match_len_5plus(pptr.add(pos), pptr.add(lp0), max_page_ml);
                        // Prefer dict on tie (zero overlap); take local when strictly longer
                        if ml > best_ml {
                            best_ml = ml;
                            best_off = LOCAL_OFF_BASE + (pos - lp0) - 1;
                            best_is_local = true;
                        }
                    }
                }
                let lp1 = (l_entry >> 16) as usize;
                if lp1 != EMPTY_SLOT as usize && lp1 < pos {
                    let w1 = read_u64_le(pptr.add(lp1));
                    if (w1 ^ word).trailing_zeros() >= 40 {
                        let ml = match_len_5plus(pptr.add(pos), pptr.add(lp1), max_page_ml);
                        if ml > best_ml {
                            best_ml = ml;
                            best_off = LOCAL_OFF_BASE + (pos - lp1) - 1;
                            best_is_local = true;
                        }
                    }
                }
            }
        }

        (best_ml, best_off, best_is_local)
    }

    /// Hybrid match a single <= 4 KiB page against BOTH shared read-only dictionary `D`
    /// and intra-page local history `page[0..pos]`.
    fn encode_page_matches(&mut self, page: &[u8], dict_len: usize, track_stats: bool) {
        self.page_seqs.clear();
        self.page_lits.clear();

        let plen = page.len();
        if plen < 8 {
            self.page_lits.extend_from_slice(page);
            return;
        }

        self.local_table.fill(EMPTY_ENTRY);

        let pptr = page.as_ptr();
        let dptr = self.dict.as_ptr();
        let dtptr = self.dict_table.as_ptr();
        let ltptr = self.local_table.as_mut_ptr();
        let limit = plen - 8;

        let mut pos = 0usize;
        let mut anchor = 0usize;
        let mut miss = 0usize;

        while pos <= limit {
            let word = unsafe { read_u64_le(pptr.add(pos)) };
            let h = hash5(word);

            let (mut best_ml, mut best_off, mut is_local) = unsafe {
                Self::find_best_match(pptr, plen, pos, word, h, dptr, dict_len, dtptr, ltptr)
            };

            // Insert current pos into local table
            unsafe {
                let lh = h & LOCAL_HASH_MASK;
                let prev = *ltptr.add(lh);
                *ltptr.add(lh) = (pos as u32) | ((prev & 0xFFFF) << 16);
            }

            if best_ml >= 5 {
                // 1-step lazy match for short matches (< 24 bytes): improves ratio & reduces seq count
                if best_ml < 24 && pos + 1 <= limit {
                    let pos1 = pos + 1;
                    let word1 = unsafe { read_u64_le(pptr.add(pos1)) };
                    let h1 = hash5(word1);
                    let (ml1, off1, loc1) = unsafe {
                        Self::find_best_match(
                            pptr, plen, pos1, word1, h1, dptr, dict_len, dtptr, ltptr,
                        )
                    };
                    unsafe {
                        let lh1 = h1 & LOCAL_HASH_MASK;
                        let prev = *ltptr.add(lh1);
                        *ltptr.add(lh1) = (pos1 as u32) | ((prev & 0xFFFF) << 16);
                    }
                    if ml1 > best_ml + 1 {
                        pos = pos1;
                        best_ml = ml1;
                        best_off = off1;
                        is_local = loc1;
                    }
                }

                // Backward extension when acceleration skipped matching prefix bytes
                if !is_local {
                    while pos > anchor && best_off > 0 && best_ml < MAX_MATCH_LEN {
                        if unsafe { *pptr.add(pos - 1) == *dptr.add(best_off - 1) } {
                            pos -= 1;
                            best_off -= 1;
                            best_ml += 1;
                        } else {
                            break;
                        }
                    }
                } else {
                    let dist = best_off - LOCAL_OFF_BASE + 1;
                    while pos > anchor && pos > dist && best_ml < MAX_MATCH_LEN {
                        if unsafe { *pptr.add(pos - 1) == *pptr.add(pos - 1 - dist) } {
                            pos -= 1;
                            best_ml += 1;
                        } else {
                            break;
                        }
                    }
                }

                if track_stats {
                    if is_local {
                        self.last_stats.local_matches += 1;
                        self.last_stats.local_bytes += best_ml as u64;
                    } else {
                        self.last_stats.dict_matches += 1;
                        self.last_stats.dict_bytes += best_ml as u64;
                    }
                }

                let mut ll = pos - anchor;
                self.page_lits.extend_from_slice(&page[anchor..pos]);
                while ll > 255 {
                    self.page_seqs
                        .push(255u32 | (u32::from(NO_MATCH_ML_M5) << 8));
                    ll -= 255;
                }
                let ml_m5 = (best_ml - 5) as u32;
                let seq = (ll as u32) | (ml_m5 << 8) | ((best_off as u32) << 16);
                self.page_seqs.push(seq);

                // Seed local table with a couple of positions inside the matched span
                let next_pos = pos + best_ml;
                if best_ml >= 4 && pos + 2 <= limit {
                    let p_ins = pos + 2;
                    let w_ins = unsafe { read_u64_le(pptr.add(p_ins)) };
                    let lh = hash5(w_ins) & LOCAL_HASH_MASK;
                    unsafe {
                        let prev = *ltptr.add(lh);
                        *ltptr.add(lh) = (p_ins as u32) | ((prev & 0xFFFF) << 16);
                    }
                }
                if best_ml >= 6 && next_pos >= 2 && next_pos - 2 <= limit {
                    let p_ins = next_pos - 2;
                    let w_ins = unsafe { read_u64_le(pptr.add(p_ins)) };
                    let lh = hash5(w_ins) & LOCAL_HASH_MASK;
                    unsafe {
                        let prev = *ltptr.add(lh);
                        *ltptr.add(lh) = (p_ins as u32) | ((prev & 0xFFFF) << 16);
                    }
                }

                pos = next_pos;
                anchor = pos;
                miss = 0;
                continue;
            }

            miss += 1;
            pos += 1 + (miss >> 5);
        }

        if anchor < plen {
            self.page_lits.extend_from_slice(&page[anchor..plen]);
        }
    }

    /// Encode full input into `Hybrid-RLZ-PAK` format with O(1) 4 KiB page directory.
    fn compress_pak(&mut self, input: &[u8], out: &mut Vec<u8>, track_stats: bool) {
        out.clear();
        if track_stats {
            self.last_stats = MatchStats::default();
        }
        let raw_len = input.len();
        let num_pages = raw_len.div_ceil(PAGE_SIZE);
        let dict_len = self.build_and_index_dict(input);

        let header_size = 4 + 8 + 4 + 4 + dict_len + (num_pages + 1) * 4;
        out.reserve(header_size + raw_len + 64);

        out.extend_from_slice(&MAGIC_PAK);
        out.extend_from_slice(&(raw_len as u64).to_le_bytes());
        out.extend_from_slice(&(num_pages as u32).to_le_bytes());
        out.extend_from_slice(&(dict_len as u32).to_le_bytes());
        out.extend_from_slice(&self.dict[..dict_len]);

        let offsets_pos = out.len();
        out.resize(offsets_pos + (num_pages + 1) * 4, 0);
        let payload_start = out.len();

        for p in 0..num_pages {
            let page_start = p * PAGE_SIZE;
            let page_end = (page_start + PAGE_SIZE).min(raw_len);
            let page = &input[page_start..page_end];

            let rel_off = (out.len() - payload_start) as u32;
            out[offsets_pos + p * 4..offsets_pos + (p + 1) * 4]
                .copy_from_slice(&rel_off.to_le_bytes());

            self.encode_page_matches(page, dict_len, track_stats);

            let n_seqs = self.page_seqs.len();
            let n_lits = self.page_lits.len();
            let encoded_len = 4 + n_seqs * 4 + n_lits;

            if encoded_len >= page.len() + 2 || n_seqs >= RAW_PAGE_MARKER as usize {
                out.extend_from_slice(&RAW_PAGE_MARKER.to_le_bytes());
                out.extend_from_slice(page);
            } else {
                out.extend_from_slice(&(n_seqs as u16).to_le_bytes());
                out.extend_from_slice(&(n_lits as u16).to_le_bytes());
                #[cfg(target_endian = "little")]
                {
                    let seq_bytes = unsafe {
                        core::slice::from_raw_parts(
                            self.page_seqs.as_ptr().cast::<u8>(),
                            n_seqs * 4,
                        )
                    };
                    out.extend_from_slice(seq_bytes);
                }
                #[cfg(target_endian = "big")]
                for &seq in &self.page_seqs {
                    out.extend_from_slice(&seq.to_le_bytes());
                }
                out.extend_from_slice(&self.page_lits);
            }
        }

        let end_off = (out.len() - payload_start) as u32;
        out[offsets_pos + num_pages * 4..offsets_pos + (num_pages + 1) * 4]
            .copy_from_slice(&end_off.to_le_bytes());

        // 32B slack so NEON 32B wildcopy reads from wire never read past the end
        out.resize(out.len() + SLACK, 0);
    }

    /// Encode full input into `Hybrid-RLZ-PIVCO` format with shared file-level `PivcoTree`s
    /// and O(1) 4 KiB page directory.
    fn compress_ph(&mut self, input: &[u8], out: &mut Vec<u8>, track_stats: bool) {
        out.clear();
        if track_stats {
            self.last_stats = MatchStats::default();
        }
        let raw_len = input.len();
        let num_pages = raw_len.div_ceil(PAGE_SIZE);
        let dict_len = self.build_and_index_dict(input);

        self.all_lits.clear();
        self.all_toks.clear();
        self.all_extras.clear();
        self.all_offs.clear();
        self.page_meta.clear();
        self.page_meta.reserve(num_pages);

        // Pass 1: independent 4 KiB page Hybrid-RLZ matching
        for p in 0..num_pages {
            let page_start = p * PAGE_SIZE;
            let page_end = (page_start + PAGE_SIZE).min(raw_len);
            let page = &input[page_start..page_end];

            self.encode_page_matches(page, dict_len, track_stats);

            let n_seqs = self.page_seqs.len();
            let lit_start = self.all_lits.len() as u32;
            let tok_start = self.all_toks.len() as u32;
            let extra_start = self.all_extras.len() as u32;
            let off_start = self.all_offs.len() as u32;

            if n_seqs == 0 || n_seqs >= RAW_PAGE_MARKER as usize {
                self.page_meta.push(PhPageMeta {
                    n_seqs: RAW_PAGE_MARKER,
                    lit_start,
                    lit_len: 0,
                    tok_start,
                    extra_start,
                    extra_len: 0,
                    off_start,
                });
                continue;
            }

            self.all_lits.extend_from_slice(&self.page_lits);
            for &seq in &self.page_seqs {
                let ll = (seq & 0xFF) as u8;
                let ml_m5 = ((seq >> 8) & 0xFF) as u8;
                let off = (seq >> 16) as u16;

                let ll_nib = ll.min(15);
                let ml_nib = ml_m5.min(15);
                self.all_toks.push((ll_nib << 4) | ml_nib);
                if ll_nib == 15 {
                    self.all_extras.push(ll - 15);
                }
                if ml_nib == 15 {
                    self.all_extras.push(ml_m5 - 15);
                }
                self.all_offs.push(off);
            }

            self.page_meta.push(PhPageMeta {
                n_seqs: n_seqs as u16,
                lit_start,
                lit_len: self.page_lits.len() as u16,
                tok_start,
                extra_start,
                extra_len: (self.all_extras.len() as u32 - extra_start) as u16,
                off_start,
            });
        }

        // Build shared PIVCO-PH trees from global histograms
        let ph_opts = ByteOptions::ph().with_block_size(PAGE_SIZE);
        let lit_tree = if self.all_lits.is_empty() {
            PivcoTree::single_symbol(0)
        } else {
            let counts = histogram(&self.all_lits);
            PivcoTree::from_histogram_with_options(
                &counts,
                ph_opts.tree_mode,
                ph_opts.allow_flat,
                7,
                ph_opts.joint_effort,
                ph_opts.pha_enabled,
                PAGE_SIZE,
            )
            .unwrap()
        };
        let tok_tree = if self.all_toks.is_empty() {
            PivcoTree::single_symbol(0)
        } else {
            let counts = histogram(&self.all_toks);
            PivcoTree::from_histogram_with_options(
                &counts,
                ph_opts.tree_mode,
                ph_opts.allow_flat,
                7,
                ph_opts.joint_effort,
                ph_opts.pha_enabled,
                PAGE_SIZE,
            )
            .unwrap()
        };

        let lit_tree_bytes = lit_tree.to_bytes();
        let tok_tree_bytes = tok_tree.to_bytes();

        // Write header
        out.extend_from_slice(&MAGIC_PH);
        out.extend_from_slice(&(raw_len as u64).to_le_bytes());
        out.extend_from_slice(&(num_pages as u32).to_le_bytes());
        out.extend_from_slice(&(dict_len as u32).to_le_bytes());

        // Compress dictionary D with ByteEncoder + ByteOptions::ph()
        let dict_len_pos = out.len();
        out.extend_from_slice(&0u32.to_le_bytes());
        let dict_wire_start = out.len();
        self.byte_enc
            .compress_into(&self.dict[..dict_len], ByteOptions::ph(), out)
            .unwrap();
        let dict_wire_len = (out.len() - dict_wire_start) as u32;
        out[dict_len_pos..dict_len_pos + 4].copy_from_slice(&dict_wire_len.to_le_bytes());

        out.extend_from_slice(&(lit_tree_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&lit_tree_bytes);
        out.extend_from_slice(&(tok_tree_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&tok_tree_bytes);

        let offsets_pos = out.len();
        out.resize(offsets_pos + (num_pages + 1) * 4, 0);
        let payload_start = out.len();

        // Pass 2: encode each 4 KiB page's literals and tokens with PIVCO-PH
        for p in 0..num_pages {
            let page_start = p * PAGE_SIZE;
            let page_end = (page_start + PAGE_SIZE).min(raw_len);
            let page = &input[page_start..page_end];

            let rel_off = (out.len() - payload_start) as u32;
            out[offsets_pos + p * 4..offsets_pos + (p + 1) * 4]
                .copy_from_slice(&rel_off.to_le_bytes());

            let meta = self.page_meta[p];
            if meta.n_seqs == RAW_PAGE_MARKER {
                out.extend_from_slice(&RAW_PAGE_MARKER.to_le_bytes());
                out.extend_from_slice(page);
                continue;
            }

            let lits = &self.all_lits
                [meta.lit_start as usize..meta.lit_start as usize + meta.lit_len as usize];
            let toks = &self.all_toks
                [meta.tok_start as usize..meta.tok_start as usize + meta.n_seqs as usize];
            let extras = &self.all_extras
                [meta.extra_start as usize..meta.extra_start as usize + meta.extra_len as usize];
            let offs = &self.all_offs
                [meta.off_start as usize..meta.off_start as usize + meta.n_seqs as usize];

            self.lit_tmp.clear();
            let lit_raw = if lits.is_empty() {
                true
            } else {
                self.byte_enc
                    .encode_block(&lit_tree, lits, false, &mut self.lit_tmp)
                    .unwrap();
                self.lit_tmp.len() >= lits.len()
            };
            let lit_payload: &[u8] = if lit_raw { lits } else { &self.lit_tmp };

            self.tok_tmp.clear();
            self.byte_enc
                .encode_block(&tok_tree, toks, false, &mut self.tok_tmp)
                .unwrap();
            let tok_raw = self.tok_tmp.len() >= toks.len();
            let tok_payload: &[u8] = if tok_raw { toks } else { &self.tok_tmp };

            let encoded_len =
                10 + lit_payload.len() + tok_payload.len() + extras.len() + offs.len() * 2;
            if encoded_len >= page.len() + 2 {
                out.extend_from_slice(&RAW_PAGE_MARKER.to_le_bytes());
                out.extend_from_slice(page);
            } else {
                out.extend_from_slice(&meta.n_seqs.to_le_bytes());
                out.extend_from_slice(&meta.lit_len.to_le_bytes());
                let lit_hdr = (lit_payload.len() as u16) | if lit_raw { 0x8000 } else { 0 };
                let tok_hdr = (tok_payload.len() as u16) | if tok_raw { 0x8000 } else { 0 };
                out.extend_from_slice(&lit_hdr.to_le_bytes());
                out.extend_from_slice(&tok_hdr.to_le_bytes());
                out.extend_from_slice(&meta.extra_len.to_le_bytes());
                out.extend_from_slice(lit_payload);
                out.extend_from_slice(tok_payload);
                out.extend_from_slice(extras);
                #[cfg(target_endian = "little")]
                {
                    let off_bytes = unsafe {
                        core::slice::from_raw_parts(offs.as_ptr().cast::<u8>(), offs.len() * 2)
                    };
                    out.extend_from_slice(off_bytes);
                }
                #[cfg(target_endian = "big")]
                for &o in offs {
                    out.extend_from_slice(&o.to_le_bytes());
                }
            }
        }

        let end_off = (out.len() - payload_start) as u32;
        out[offsets_pos + num_pages * 4..offsets_pos + (num_pages + 1) * 4]
            .copy_from_slice(&end_off.to_le_bytes());
        out.resize(out.len() + SLACK, 0);
    }
}

/// Parsed view of a `Hybrid-RLZ-PAK` archive for O(1) random-access page decode and full-file decode.
struct HybridPakReader<'a> {
    raw_len: usize,
    num_pages: usize,
    dict_padded: Vec<u8>,
    offsets_bytes: &'a [u8],
    payload: &'a [u8],
}

impl<'a> HybridPakReader<'a> {
    fn open(wire: &'a [u8]) -> Self {
        assert!(wire.len() >= 20 && wire[0..4] == MAGIC_PAK);
        let raw_len = u64::from_le_bytes(wire[4..12].try_into().unwrap()) as usize;
        let num_pages = u32::from_le_bytes(wire[12..16].try_into().unwrap()) as usize;
        let dict_len = u32::from_le_bytes(wire[16..20].try_into().unwrap()) as usize;

        let dict_start = 20;
        let offsets_start = dict_start + dict_len;
        let payload_start = offsets_start + (num_pages + 1) * 4;

        let mut dict_padded = vec![0u8; dict_len + SLACK];
        dict_padded[..dict_len].copy_from_slice(&wire[dict_start..offsets_start]);

        Self {
            raw_len,
            num_pages,
            dict_padded,
            offsets_bytes: &wire[offsets_start..payload_start],
            payload: &wire[payload_start..],
        }
    }

    #[inline(always)]
    fn page_slice(&self, page_idx: usize) -> &'a [u8] {
        let p = self.offsets_bytes.as_ptr();
        let start = unsafe { read_u32_le(p.add(page_idx * 4)) } as usize;
        let end = unsafe { read_u32_le(p.add((page_idx + 1) * 4)) } as usize;
        &self.payload[start..end]
    }

    #[inline(always)]
    fn page_uncompressed_len(&self, page_idx: usize) -> usize {
        let start = page_idx * PAGE_SIZE;
        (self.raw_len - start).min(PAGE_SIZE)
    }

    /// Decode a single 4 KiB page into exact `&mut dst[..page_len]` (ZERO writes past `page_len`).
    #[inline(always)]
    fn decode_page_into(&self, page_idx: usize, dst: &mut [u8]) -> usize {
        let page_len = self.page_uncompressed_len(page_idx);
        assert!(dst.len() >= page_len);
        let page_wire = self.page_slice(page_idx);
        let wptr = page_wire.as_ptr();
        let n_seqs = unsafe { read_u16_le(wptr) };
        if n_seqs == RAW_PAGE_MARKER {
            unsafe {
                core::ptr::copy_nonoverlapping(wptr.add(2), dst.as_mut_ptr(), page_len);
            }
            return page_len;
        }

        let n_seqs = n_seqs as usize;
        let n_lits = unsafe { read_u16_le(wptr.add(2)) } as usize;
        let seq_ptr = unsafe { wptr.add(4) };
        let mut lit_ptr = unsafe { seq_ptr.add(n_seqs * 4) };
        let lit_end = unsafe { lit_ptr.add(n_lits) };
        let dict_ptr = self.dict_padded.as_ptr();

        let mut op = dst.as_mut_ptr();
        let dst_end = unsafe { op.add(page_len) };

        unsafe {
            for i in 0..n_seqs {
                let seq = read_u32_le(seq_ptr.add(i * 4));
                let ll = (seq & 0xFF) as usize;
                let ml_m5 = ((seq >> 8) & 0xFF) as usize;
                let off = (seq >> 16) as usize;
                let rem_out = dst_end.offset_from(op) as usize;

                if ll <= 16 && ml_m5 <= 11 && rem_out >= 32 {
                    copy16(op, lit_ptr);
                    lit_ptr = lit_ptr.add(ll);
                    op = op.add(ll);
                    let is_local = off >= LOCAL_OFF_BASE;
                    let dist = off.wrapping_sub(LOCAL_OFF_BASE - 1);
                    let src = if is_local {
                        op.wrapping_sub(dist)
                    } else {
                        dict_ptr.wrapping_add(off)
                    };
                    if off.wrapping_sub(LOCAL_OFF_BASE) >= 15 {
                        copy16(op, src);
                    } else {
                        copy_local_exact(op, src, dist, ml_m5 + 5);
                    }
                    op = op.add(ml_m5 + 5);
                } else if ll <= 32 && ml_m5 <= 27 && rem_out >= 64 {
                    copy32(op, lit_ptr);
                    lit_ptr = lit_ptr.add(ll);
                    op = op.add(ll);
                    let is_local = off >= LOCAL_OFF_BASE;
                    let dist = off.wrapping_sub(LOCAL_OFF_BASE - 1);
                    let src = if is_local {
                        op.wrapping_sub(dist)
                    } else {
                        dict_ptr.wrapping_add(off)
                    };
                    if off.wrapping_sub(LOCAL_OFF_BASE) >= 31 {
                        copy32(op, src);
                    } else if dist >= 16 {
                        copy16(op, src);
                        copy16(op.add(16), src.add(16));
                    } else {
                        copy_local_exact(op, src, dist, ml_m5 + 5);
                    }
                    op = op.add(ml_m5 + 5);
                } else {
                    if ll > 0 {
                        if ll + 31 <= dst_end.offset_from(op) as usize {
                            wildcopy32(op, lit_ptr, ll);
                        } else {
                            core::ptr::copy_nonoverlapping(lit_ptr, op, ll);
                        }
                        lit_ptr = lit_ptr.add(ll);
                        op = op.add(ll);
                    }
                    if ml_m5 != NO_MATCH_ML_M5 as usize {
                        let ml = ml_m5 + 5;
                        let rem_m = dst_end.offset_from(op) as usize;
                        if off < LOCAL_OFF_BASE {
                            let src = dict_ptr.add(off);
                            if ml + 31 <= rem_m {
                                wildcopy32(op, src, ml);
                            } else {
                                core::ptr::copy_nonoverlapping(src, op, ml);
                            }
                        } else {
                            let dist = off - LOCAL_OFF_BASE + 1;
                            let src = op.sub(dist);
                            if dist >= 32 && ml + 31 <= rem_m {
                                wildcopy32(op, src, ml);
                            } else if dist >= 16 && ml + 15 <= rem_m {
                                wildcopy16(op, src, ml);
                            } else {
                                copy_local_exact(op, src, dist, ml);
                            }
                        }
                        op = op.add(ml);
                    }
                }
            }
            let rem = lit_end.offset_from(lit_ptr) as usize;
            if rem > 0 {
                core::ptr::copy_nonoverlapping(lit_ptr, op, rem);
            }
        }
        page_len
    }

    /// Decode full archive into exact `&mut dst[..raw_len]`.
    fn decode_all_into(&self, dst: &mut [u8]) -> usize {
        assert!(dst.len() >= self.raw_len);
        for p in 0..self.num_pages {
            let off = p * PAGE_SIZE;
            let plen = self.page_uncompressed_len(p);
            self.decode_page_into(p, &mut dst[off..off + plen]);
        }
        self.raw_len
    }
}

/// Parsed view of a `Hybrid-RLZ-PIVCO` archive for O(1) random-access page decode and full-file decode.
struct HybridPhReader<'a> {
    raw_len: usize,
    num_pages: usize,
    dict_padded: Vec<u8>,
    lit_tree: PivcoTree,
    tok_tree: PivcoTree,
    offsets_bytes: &'a [u8],
    payload: &'a [u8],
}

struct HybridPhScratch {
    byte_dec: ByteDecoder,
    lit_buf: Vec<u8>,
    tok_buf: Vec<u8>,
}

impl HybridPhScratch {
    fn new() -> Self {
        Self {
            byte_dec: ByteDecoder::new(),
            lit_buf: vec![0u8; PAGE_SIZE + SLACK],
            tok_buf: vec![0u8; PAGE_SIZE + SLACK],
        }
    }
}

impl<'a> HybridPhReader<'a> {
    fn open(wire: &'a [u8], scratch: &mut HybridPhScratch) -> Self {
        assert!(wire.len() >= 24 && wire[0..4] == MAGIC_PH);
        let raw_len = u64::from_le_bytes(wire[4..12].try_into().unwrap()) as usize;
        let num_pages = u32::from_le_bytes(wire[12..16].try_into().unwrap()) as usize;
        let dict_len = u32::from_le_bytes(wire[16..20].try_into().unwrap()) as usize;
        let dict_wire_len = u32::from_le_bytes(wire[20..24].try_into().unwrap()) as usize;

        let mut pos = 24;
        let mut dict_padded = vec![0u8; dict_len + SLACK];
        let dec_dict = scratch
            .byte_dec
            .decompress_into(
                &wire[pos..pos + dict_wire_len],
                &mut dict_padded[..dict_len],
            )
            .unwrap();
        assert_eq!(dec_dict, dict_len);
        pos += dict_wire_len;

        let lit_tree_len = u16::from_le_bytes(wire[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 2;
        let lit_tree = PivcoTree::from_bytes(&wire[pos..pos + lit_tree_len]).unwrap();
        pos += lit_tree_len;

        let tok_tree_len = u16::from_le_bytes(wire[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 2;
        let tok_tree = PivcoTree::from_bytes(&wire[pos..pos + tok_tree_len]).unwrap();
        pos += tok_tree_len;

        let offsets_start = pos;
        let payload_start = offsets_start + (num_pages + 1) * 4;

        Self {
            raw_len,
            num_pages,
            dict_padded,
            lit_tree,
            tok_tree,
            offsets_bytes: &wire[offsets_start..payload_start],
            payload: &wire[payload_start..],
        }
    }

    #[inline(always)]
    fn page_slice(&self, page_idx: usize) -> &'a [u8] {
        let p = self.offsets_bytes.as_ptr();
        let start = unsafe { read_u32_le(p.add(page_idx * 4)) } as usize;
        let end = unsafe { read_u32_le(p.add((page_idx + 1) * 4)) } as usize;
        &self.payload[start..end]
    }

    #[inline(always)]
    fn page_uncompressed_len(&self, page_idx: usize) -> usize {
        let start = page_idx * PAGE_SIZE;
        (self.raw_len - start).min(PAGE_SIZE)
    }

    /// Decode a single 4 KiB page into exact `&mut dst[..page_len]` (ZERO writes past `page_len`).
    fn decode_page_into(
        &self,
        page_idx: usize,
        scratch: &mut HybridPhScratch,
        dst: &mut [u8],
    ) -> usize {
        let page_len = self.page_uncompressed_len(page_idx);
        assert!(dst.len() >= page_len);
        let page_wire = self.page_slice(page_idx);
        let wptr = page_wire.as_ptr();
        let n_seqs = unsafe { read_u16_le(wptr) };
        if n_seqs == RAW_PAGE_MARKER {
            unsafe {
                core::ptr::copy_nonoverlapping(wptr.add(2), dst.as_mut_ptr(), page_len);
            }
            return page_len;
        }

        let n_seqs = n_seqs as usize;
        let n_lits = unsafe { read_u16_le(wptr.add(2)) } as usize;
        let lit_hdr = unsafe { read_u16_le(wptr.add(4)) };
        let tok_hdr = unsafe { read_u16_le(wptr.add(6)) };
        let extra_len = unsafe { read_u16_le(wptr.add(8)) } as usize;

        let lit_raw = (lit_hdr & 0x8000) != 0;
        let lit_wire_len = (lit_hdr & 0x7FFF) as usize;
        let tok_raw = (tok_hdr & 0x8000) != 0;
        let tok_wire_len = (tok_hdr & 0x7FFF) as usize;

        let lit_off = 10;
        let tok_off = lit_off + lit_wire_len;
        let extra_off = tok_off + tok_wire_len;
        let off_off = extra_off + extra_len;

        let mut lit_ptr = if lit_raw {
            unsafe { wptr.add(lit_off) }
        } else {
            scratch
                .byte_dec
                .decode_block(
                    &self.lit_tree,
                    &page_wire[lit_off..tok_off],
                    n_lits,
                    &mut scratch.lit_buf[..n_lits],
                )
                .unwrap();
            scratch.lit_buf.as_ptr()
        };
        let lit_end = unsafe { lit_ptr.add(n_lits) };

        let tok_ptr = if tok_raw {
            unsafe { wptr.add(tok_off) }
        } else {
            scratch
                .byte_dec
                .decode_block(
                    &self.tok_tree,
                    &page_wire[tok_off..extra_off],
                    n_seqs,
                    &mut scratch.tok_buf[..n_seqs],
                )
                .unwrap();
            scratch.tok_buf.as_ptr()
        };

        let mut extra_ptr = unsafe { wptr.add(extra_off) };
        let off_ptr = unsafe { wptr.add(off_off) };
        let dict_ptr = self.dict_padded.as_ptr();

        let mut op = dst.as_mut_ptr();
        let dst_end = unsafe { op.add(page_len) };

        unsafe {
            for i in 0..n_seqs {
                let tok = *tok_ptr.add(i);
                let mut ll = (tok >> 4) as usize;
                let mut ml_m5 = (tok & 0x0F) as usize;
                let off = read_u16_le(off_ptr.add(i * 2)) as usize;
                let rem_out = dst_end.offset_from(op) as usize;

                if ll < 15 && ml_m5 < 15 && rem_out >= 48 {
                    // ll <= 14, ml <= 19; copy16(lit) + copy32(match) writes at most 14 + 32 = 46 <= 48 bytes
                    copy16(op, lit_ptr);
                    lit_ptr = lit_ptr.add(ll);
                    op = op.add(ll);
                    let is_local = off >= LOCAL_OFF_BASE;
                    let dist = off.wrapping_sub(LOCAL_OFF_BASE - 1);
                    let src = if is_local {
                        op.wrapping_sub(dist)
                    } else {
                        dict_ptr.wrapping_add(off)
                    };
                    if off.wrapping_sub(LOCAL_OFF_BASE) >= 31 {
                        copy32(op, src);
                    } else if dist >= 16 {
                        copy16(op, src);
                        copy16(op.add(16), src.add(16));
                    } else {
                        copy_local_exact(op, src, dist, ml_m5 + 5);
                    }
                    op = op.add(ml_m5 + 5);
                } else {
                    if ll == 15 {
                        ll += *extra_ptr as usize;
                        extra_ptr = extra_ptr.add(1);
                    }
                    if ml_m5 == 15 {
                        ml_m5 += *extra_ptr as usize;
                        extra_ptr = extra_ptr.add(1);
                    }
                    if ll > 0 {
                        if ll + 31 <= dst_end.offset_from(op) as usize {
                            wildcopy32(op, lit_ptr, ll);
                        } else {
                            core::ptr::copy_nonoverlapping(lit_ptr, op, ll);
                        }
                        lit_ptr = lit_ptr.add(ll);
                        op = op.add(ll);
                    }
                    if ml_m5 != NO_MATCH_ML_M5 as usize {
                        let ml = ml_m5 + 5;
                        let rem_m = dst_end.offset_from(op) as usize;
                        if off < LOCAL_OFF_BASE {
                            let src = dict_ptr.add(off);
                            if ml + 31 <= rem_m {
                                wildcopy32(op, src, ml);
                            } else {
                                core::ptr::copy_nonoverlapping(src, op, ml);
                            }
                        } else {
                            let dist = off - LOCAL_OFF_BASE + 1;
                            let src = op.sub(dist);
                            if dist >= 32 && ml + 31 <= rem_m {
                                wildcopy32(op, src, ml);
                            } else if dist >= 16 && ml + 15 <= rem_m {
                                wildcopy16(op, src, ml);
                            } else {
                                copy_local_exact(op, src, dist, ml);
                            }
                        }
                        op = op.add(ml);
                    }
                }
            }
            let rem = lit_end.offset_from(lit_ptr) as usize;
            if rem > 0 {
                core::ptr::copy_nonoverlapping(lit_ptr, op, rem);
            }
        }
        page_len
    }

    fn decode_all_into(&self, scratch: &mut HybridPhScratch, dst: &mut [u8]) -> usize {
        assert!(dst.len() >= self.raw_len);
        for p in 0..self.num_pages {
            let off = p * PAGE_SIZE;
            let plen = self.page_uncompressed_len(p);
            self.decode_page_into(p, scratch, &mut dst[off..off + plen]);
        }
        self.raw_len
    }
}

fn measure<F: FnMut()>(min_dur: Duration, min_iters: usize, mut f: F) -> f64 {
    f(); // warmup
    let t0 = Instant::now();
    let mut iters = 0usize;
    loop {
        f();
        iters += 1;
        let dt = t0.elapsed();
        if iters >= min_iters && dt >= min_dur {
            return dt.as_secs_f64() / iters as f64;
        }
    }
}

struct XorShift64(u64);
impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

#[derive(Default)]
struct CodecStats {
    ratios: Vec<f64>,
    enc_mbs: Vec<f64>,
    dec_mbs: Vec<f64>,
    ra_ns: Vec<f64>,
    ra_gbs: Vec<f64>,
    dict_ms: Vec<f64>,
}

fn geomean(vals: &[f64]) -> f64 {
    let sum_ln: f64 = vals.iter().map(|&v| v.ln()).sum();
    (sum_ln / vals.len() as f64).exp()
}

fn main() {
    let corpora = [
        "/tmp/corpora/calgary.all",
        "/tmp/corpora/enwik8/enwik8_25mb",
        "/tmp/corpora/simdjson_mix.json",
        "/tmp/corpora/gharchive_25mb.ndjson",
        "/tmp/corpora/logs_mix.all",
    ];

    let min_dur = Duration::from_millis(150);
    let mut enc = HybridRlzEncoder::new();
    let mut ph_scratch = HybridPhScratch::new();

    let mut stats_pak = CodecStats::default();
    let mut stats_ph = CodecStats::default();

    println!(
        "{:<22} {:>7} | {:<16} {:>6} {:>9} {:>9} {:>10} {:>8} {:>9} | {:>16}",
        "Corpus",
        "Size",
        "Codec",
        "Ratio",
        "Enc MB/s",
        "Dec MB/s",
        "RA ns/pg",
        "RA GB/s",
        "Dict ms",
        "Local/Dict %"
    );
    println!("{}", "-".repeat(126));

    for path_str in corpora {
        let path = Path::new(path_str);
        let name = path.file_name().unwrap().to_str().unwrap();
        let data = fs::read(path).unwrap_or_else(|e| panic!("failed to read {path_str}: {e}"));
        let raw_len = data.len();
        let mb = raw_len as f64 / 1e6;
        let num_pages = raw_len.div_ceil(PAGE_SIZE);

        // Measure dictionary build + index time
        let dict_sec = measure(Duration::from_millis(20), 5, || {
            black_box(enc.build_and_index_dict(black_box(&data)));
        });
        let dict_ms = dict_sec * 1e3;

        // 1,000 deterministic random 4 KiB page indices (include last partial page explicitly)
        let mut rng = XorShift64(0xDEAD_BEEF_CAFE_BABEu64 ^ (raw_len as u64));
        let mut rand_pages: Vec<usize> = (0..1000)
            .map(|_| (rng.next() as usize) % num_pages)
            .collect();
        rand_pages[0] = num_pages - 1;

        let mut wire = Vec::with_capacity(raw_len + 65_536);
        let mut out_buf = vec![POISON_BYTE; raw_len + SENTINEL_LEN];
        let mut page_buf = vec![POISON_BYTE; PAGE_SIZE + SENTINEL_LEN];

        // 1. Hybrid-RLZ-PAK
        enc.compress_pak(&data, &mut wire, true);
        let pak_ratio = raw_len as f64 / wire.len() as f64;
        let mstats = enc.last_stats;
        let total_mbytes = (mstats.local_bytes + mstats.dict_bytes).max(1) as f64;
        let loc_pct = 100.0 * mstats.local_bytes as f64 / total_mbytes;
        let dict_pct = 100.0 * mstats.dict_bytes as f64 / total_mbytes;

        {
            let reader = HybridPakReader::open(&wire);

            // Full-file exact buffer + 0xA5 poison + 64B trailing sentinel verification
            out_buf.fill(POISON_BYTE);
            let n = reader.decode_all_into(&mut out_buf[..raw_len]);
            assert_eq!(
                n, raw_len,
                "Hybrid-RLZ-PAK full decode length mismatch on {name}"
            );
            assert_eq!(
                &out_buf[..raw_len],
                &data[..],
                "Hybrid-RLZ-PAK full decode bit mismatch on {name}"
            );
            assert!(
                out_buf[raw_len..raw_len + SENTINEL_LEN]
                    .iter()
                    .all(|&b| b == POISON_BYTE),
                "Hybrid-RLZ-PAK full decode overwrote 64B trailing sentinel on {name}"
            );

            // 1,000 random 4 KiB page exact buffer + 0xA5 poison + 64B trailing sentinel verification
            for &p in &rand_pages {
                let start = p * PAGE_SIZE;
                let end = (start + PAGE_SIZE).min(raw_len);
                let expected_len = end - start;
                page_buf.fill(POISON_BYTE);
                let plen = reader.decode_page_into(p, &mut page_buf[..expected_len]);
                assert_eq!(plen, expected_len);
                assert_eq!(
                    &page_buf[..plen],
                    &data[start..end],
                    "Hybrid-RLZ-PAK RA page {p} bit mismatch on {name}"
                );
                assert!(
                    page_buf[plen..plen + SENTINEL_LEN]
                        .iter()
                        .all(|&b| b == POISON_BYTE),
                    "Hybrid-RLZ-PAK RA page {p} overwrote 64B trailing sentinel on {name}"
                );
            }

            let enc_s = measure(min_dur, 3, || {
                enc.compress_pak(black_box(&data), &mut wire, false);
                black_box(wire.len());
            });
            let reader = HybridPakReader::open(&wire);
            let dec_s = measure(min_dur, 3, || {
                let n = reader.decode_all_into(&mut out_buf[..raw_len]);
                black_box(n);
            });
            let ra_1k_s = measure(min_dur, 5, || {
                let mut acc = 0usize;
                for &p in &rand_pages {
                    let plen = reader.page_uncompressed_len(p);
                    let got = reader.decode_page_into(black_box(p), &mut page_buf[..plen]);
                    acc ^= page_buf[0] as usize ^ got;
                }
                black_box(acc);
            });
            let enc_mbs = mb / enc_s;
            let dec_mbs = mb / dec_s;
            let ra_ns = (ra_1k_s / 1000.0) * 1e9;
            let ra_gbs = (PAGE_SIZE as f64) / (ra_1k_s / 1000.0) / 1e9;

            stats_pak.ratios.push(pak_ratio);
            stats_pak.enc_mbs.push(enc_mbs);
            stats_pak.dec_mbs.push(dec_mbs);
            stats_pak.ra_ns.push(ra_ns);
            stats_pak.ra_gbs.push(ra_gbs);
            stats_pak.dict_ms.push(dict_ms);

            println!(
                "{:<22} {:>5.2}MB | {:<16} {:>5.2}x {:>9.1} {:>9.1} {:>8.0}ns {:>7.2} {:>7.3}ms | {:>6.1}% / {:>5.1}%",
                name,
                mb,
                "Hybrid-RLZ-PAK",
                pak_ratio,
                enc_mbs,
                dec_mbs,
                ra_ns,
                ra_gbs,
                dict_ms,
                loc_pct,
                dict_pct
            );
        }

        // 2. Hybrid-RLZ-PIVCO
        enc.compress_ph(&data, &mut wire, false);
        let ph_ratio = raw_len as f64 / wire.len() as f64;
        {
            let reader = HybridPhReader::open(&wire, &mut ph_scratch);

            // Full-file exact buffer + 0xA5 poison + 64B trailing sentinel verification
            out_buf.fill(POISON_BYTE);
            let n = reader.decode_all_into(&mut ph_scratch, &mut out_buf[..raw_len]);
            assert_eq!(
                n, raw_len,
                "Hybrid-RLZ-PIVCO full decode length mismatch on {name}"
            );
            assert_eq!(
                &out_buf[..raw_len],
                &data[..],
                "Hybrid-RLZ-PIVCO full decode bit mismatch on {name}"
            );
            assert!(
                out_buf[raw_len..raw_len + SENTINEL_LEN]
                    .iter()
                    .all(|&b| b == POISON_BYTE),
                "Hybrid-RLZ-PIVCO full decode overwrote 64B trailing sentinel on {name}"
            );

            // 1,000 random 4 KiB page exact buffer + 0xA5 poison + 64B trailing sentinel verification
            for &p in &rand_pages {
                let start = p * PAGE_SIZE;
                let end = (start + PAGE_SIZE).min(raw_len);
                let expected_len = end - start;
                page_buf.fill(POISON_BYTE);
                let plen =
                    reader.decode_page_into(p, &mut ph_scratch, &mut page_buf[..expected_len]);
                assert_eq!(plen, expected_len);
                assert_eq!(
                    &page_buf[..plen],
                    &data[start..end],
                    "Hybrid-RLZ-PIVCO RA page {p} bit mismatch on {name}"
                );
                assert!(
                    page_buf[plen..plen + SENTINEL_LEN]
                        .iter()
                        .all(|&b| b == POISON_BYTE),
                    "Hybrid-RLZ-PIVCO RA page {p} overwrote 64B trailing sentinel on {name}"
                );
            }

            let enc_s = measure(min_dur, 3, || {
                enc.compress_ph(black_box(&data), &mut wire, false);
                black_box(wire.len());
            });
            let reader = HybridPhReader::open(&wire, &mut ph_scratch);
            let dec_s = measure(min_dur, 3, || {
                let n = reader.decode_all_into(&mut ph_scratch, &mut out_buf[..raw_len]);
                black_box(n);
            });
            let ra_1k_s = measure(min_dur, 5, || {
                let mut acc = 0usize;
                for &p in &rand_pages {
                    let plen = reader.page_uncompressed_len(p);
                    let got = reader.decode_page_into(
                        black_box(p),
                        &mut ph_scratch,
                        &mut page_buf[..plen],
                    );
                    acc ^= page_buf[0] as usize ^ got;
                }
                black_box(acc);
            });
            let enc_mbs = mb / enc_s;
            let dec_mbs = mb / dec_s;
            let ra_ns = (ra_1k_s / 1000.0) * 1e9;
            let ra_gbs = (PAGE_SIZE as f64) / (ra_1k_s / 1000.0) / 1e9;

            stats_ph.ratios.push(ph_ratio);
            stats_ph.enc_mbs.push(enc_mbs);
            stats_ph.dec_mbs.push(dec_mbs);
            stats_ph.ra_ns.push(ra_ns);
            stats_ph.ra_gbs.push(ra_gbs);
            stats_ph.dict_ms.push(dict_ms);

            println!(
                "{:<22} {:>7} | {:<16} {:>5.2}x {:>9.1} {:>9.1} {:>8.0}ns {:>7.2} {:>7.3}ms |",
                "", "", "Hybrid-RLZ-PIVCO", ph_ratio, enc_mbs, dec_mbs, ra_ns, ra_gbs, dict_ms
            );
        }
        println!("{}", "-".repeat(126));
    }

    println!("\n=== 5-Corpus Geometric Mean (vs Pure PIVCO-RLZ Baseline) ===");
    println!(
        "{:<20} {:>7} {:>10} {:>10} {:>12} {:>9} {:>10}",
        "Codec", "Ratio", "Enc MB/s", "Dec MB/s", "RA ns/pg", "RA GB/s", "Dict ms"
    );
    println!("{}", "-".repeat(86));
    println!(
        "{:<20} {:>6.2}x {:>10.1} {:>10.1} {:>10.0}ns {:>8.2} {:>8.3}ms",
        "Hybrid-RLZ-PAK",
        geomean(&stats_pak.ratios),
        geomean(&stats_pak.enc_mbs),
        geomean(&stats_pak.dec_mbs),
        geomean(&stats_pak.ra_ns),
        geomean(&stats_pak.ra_gbs),
        geomean(&stats_pak.dict_ms),
    );
    println!(
        "{:<20} {:>6.2}x {:>10.1} {:>10.1} {:>10.0}ns {:>8.2} {:>8.3}ms",
        "Hybrid-RLZ-PIVCO",
        geomean(&stats_ph.ratios),
        geomean(&stats_ph.enc_mbs),
        geomean(&stats_ph.dec_mbs),
        geomean(&stats_ph.ra_ns),
        geomean(&stats_ph.ra_gbs),
        geomean(&stats_ph.dict_ms),
    );
    println!("{}", "-".repeat(86));
    println!(
        "{:<20} {:>6.2}x {:>10} {:>10} {:>10}ns {:>8.2} {:>10}",
        "Pure RLZ-PAK (ref)", 1.86, "-", "-", "542", 7.56, "~0.07ms"
    );
    println!(
        "{:<20} {:>6.2}x {:>10} {:>10} {:>10}ns {:>8.2} {:>10}",
        "Pure RLZ-PH (ref)", 2.33, "286.0", "3843.0", "1021", 4.01, "~0.07ms"
    );
}
