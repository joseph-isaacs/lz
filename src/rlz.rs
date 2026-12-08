// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! 4 KiB random-access **Relative Lempel-Ziv (`PIVCO-RLZ`)** codec.
//!
//! Eliminates the LZ77 backward-dependency chain by referencing a shared `<= 64 KiB` read-only
//! reference dictionary `D` (`RlzDict`), so every 4 KiB page decodes independently in `O(1)` via
//! a per-page offset directory and pure non-overlapping NEON 32-byte wildcopies (zero overlap
//! copies ever).
//!
//! Two wire formats are supported via [`RlzMode`]:
//! - [`RlzMode::RawPak`] (`RLZP`): packed `u32` sequences `[ll: u8, ml_m5: u8, dict_pos: u16]` +
//!   raw literals for peak random-access throughput (~`0.54 µs/page`).
//! - [`RlzMode::PivcoPh`] (`RLZH`): compresses literals and `(ll4, ml4)` tokens with shared
//!   file-level `pivco::PivcoTree`s (`ByteOptions::ph()`, depth `<= 7`, zero per-page tree
//!   overhead) for substantially higher compression ratio at ~`1 µs/page` random access.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::inline_always,
    clippy::similar_names,
    clippy::too_many_lines
)]

use pivco::ByteDecoder;
use pivco::ByteEncoder;
use pivco::ByteOptions;
use pivco::PivcoTree;
use pivco::histogram;

use crate::error::Result;
use crate::error::lz_ensure;
use crate::error::lz_ensure_eq;
use crate::error::lz_err;
use crate::simd::copy16_neon;
use crate::simd::copy32_neon;
use crate::simd::read_u32_le_ptr;
use crate::simd::read_u64_le_ptr;
use crate::simd::wildcopy_step32;

/// Fixed random-access page size (`4 KiB`).
pub const PAGE_SIZE: usize = 4096;

/// Default maximum shared reference dictionary size (`64 KiB`).
pub const DEFAULT_RLZ_DICT_SIZE: usize = 65_536;

const DICT_SLACK: usize = 32;
const SLICE_LEN: usize = 256;
const HASH_BITS: usize = 16;
const HASH_SIZE: usize = 1 << HASH_BITS;
const EMPTY_SLOT: u32 = 0xFFFF;
const EMPTY_ENTRY: u32 = 0xFFFF_FFFF;
const RAW_PAGE_MARKER: u16 = 0xFFFF;
const NO_MATCH_ML_M5: u8 = 255;
const MAX_MATCH_LEN: usize = 5 + 254; // 259 (`ml_m5` in `0..=254`; `255` = literal-only)

const MAGIC_PAK: [u8; 4] = *b"RLZP";
const MAGIC_PH: [u8; 4] = *b"RLZH";

/// Compression mode for [`RlzArchive`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum RlzMode {
    /// Raw packed `u32` sequences (`RLZP`): fastest random-access decode, zero entropy coding.
    RawPak,
    /// Shared file-level `PIVCO-PH` entropy coding (`RLZH`): higher ratio with independent 4 KiB
    /// page random access.
    #[default]
    PivcoPh,
}

/// Configuration options for [`RlzArchive::compress_with_options`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RlzOptions {
    /// Wire mode (`RawPak` or `PivcoPh`).
    pub mode: RlzMode,
    /// Maximum shared reference dictionary size in bytes (clamped to `<= 65_536`).
    pub dict_size: usize,
}

impl Default for RlzOptions {
    fn default() -> Self {
        Self {
            mode: RlzMode::PivcoPh,
            dict_size: DEFAULT_RLZ_DICT_SIZE,
        }
    }
}

impl RlzOptions {
    /// Creates options for the given [`RlzMode`] with the default `64 KiB` dictionary.
    #[must_use]
    pub const fn new(mode: RlzMode) -> Self {
        Self {
            mode,
            dict_size: DEFAULT_RLZ_DICT_SIZE,
        }
    }

    /// Sets the maximum reference dictionary size (clamped to `<= 65_536`).
    #[must_use]
    pub const fn with_dict_size(mut self, dict_size: usize) -> Self {
        self.dict_size = dict_size;
        self
    }
}

/// Shared read-only reference dictionary (`<= 64 KiB`) indexed with a 2-way `64K` 5-byte hash
/// table for `PIVCO-RLZ` encoding.
#[derive(Clone, Debug)]
pub struct RlzDict {
    dict_len: usize,
    dict_padded: Vec<u8>,
    table: Vec<u32>,
}

impl RlzDict {
    /// Deterministically samples up to `64 KiB` from `input` via uniform stride slicing and builds
    /// the 2-way hash index.
    #[must_use]
    pub fn build(input: &[u8]) -> Self {
        Self::build_with_size(input, DEFAULT_RLZ_DICT_SIZE)
    }

    /// Deterministically samples up to `max_bytes` (clamped to `65_536`) from `input` and builds
    /// the 2-way hash index.
    #[must_use]
    pub fn build_with_size(input: &[u8], max_bytes: usize) -> Self {
        let cap = max_bytes.min(DEFAULT_RLZ_DICT_SIZE);
        let dict_len = input.len().min(cap);
        let mut dict_padded = vec![0u8; dict_len + DICT_SLACK];
        if input.len() <= cap || dict_len < SLICE_LEN * 2 {
            dict_padded[..dict_len].copy_from_slice(&input[..dict_len]);
        } else {
            let num_slices = dict_len / SLICE_LEN;
            let actual_len = num_slices * SLICE_LEN;
            let step = (input.len() - SLICE_LEN) / (num_slices - 1);
            for i in 0..num_slices {
                let off = i * step;
                let dst_off = i * SLICE_LEN;
                dict_padded[dst_off..dst_off + SLICE_LEN]
                    .copy_from_slice(&input[off..off + SLICE_LEN]);
            }
            if actual_len < dict_len {
                let rem = dict_len - actual_len;
                dict_padded[actual_len..dict_len].copy_from_slice(&input[input.len() - rem..]);
            }
        }
        Self::from_padded(dict_padded, dict_len)
    }

    /// Builds an indexed [`RlzDict`] from raw dictionary bytes (at most `65_536` bytes).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        lz_ensure!(
            bytes.len() <= DEFAULT_RLZ_DICT_SIZE,
            "RLZ dictionary length {} exceeds maximum {}",
            bytes.len(),
            DEFAULT_RLZ_DICT_SIZE
        );
        let mut dict_padded = vec![0u8; bytes.len() + DICT_SLACK];
        dict_padded[..bytes.len()].copy_from_slice(bytes);
        Ok(Self::from_padded(dict_padded, bytes.len()))
    }

    fn from_padded(dict_padded: Vec<u8>, dict_len: usize) -> Self {
        let mut table: Vec<u32> = Vec::with_capacity(HASH_SIZE);
        // SAFETY: `u32` has no invalid bit patterns; `0xFF` per byte is `0xFFFF_FFFF == EMPTY_ENTRY`.
        unsafe {
            std::ptr::write_bytes(table.as_mut_ptr(), 0xFF, HASH_SIZE);
            table.set_len(HASH_SIZE);
        }
        if dict_len >= 5 {
            let dptr = dict_padded.as_ptr();
            let tptr = table.as_mut_ptr();
            let limit = dict_len - 5;
            for pos in 0..=limit {
                // SAFETY: `pos <= dict_len - 5` and `dict_padded` has `DICT_SLACK = 32` trailing
                // bytes, so reading 8 bytes at `pos` is in-bounds.
                let word = unsafe { read_u64_le_ptr(dptr.add(pos)) };
                let h = hash5(word);
                // SAFETY: `h < HASH_SIZE == table.len()`.
                unsafe {
                    let prev = *tptr.add(h);
                    *tptr.add(h) = (pos as u32) | ((prev & 0xFFFF) << 16);
                }
            }
        }
        Self {
            dict_len,
            dict_padded,
            table,
        }
    }

    /// Returns the raw dictionary bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.dict_padded[..self.dict_len]
    }

    /// Returns the dictionary length in bytes.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.dict_len
    }

    /// Returns `true` if the dictionary is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.dict_len == 0
    }
}

/// Reusable scratch buffers for zero-allocation repeated [`RlzArchive::decompress_page_into`]
/// calls.
pub struct RlzScratch {
    byte_dec: ByteDecoder,
    lit_buf: Vec<u8>,
    tok_buf: Vec<u8>,
}

impl Default for RlzScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl RlzScratch {
    /// Allocates a new reusable RLZ decoder scratch workspace.
    #[must_use]
    pub fn new() -> Self {
        Self {
            byte_dec: ByteDecoder::new(),
            lit_buf: vec![0u8; PAGE_SIZE + DICT_SLACK],
            tok_buf: vec![0u8; PAGE_SIZE + DICT_SLACK],
        }
    }
}

/// Self-contained 4 KiB random-access `PIVCO-RLZ` archive.
pub struct RlzArchive {
    mode: RlzMode,
    wire: Vec<u8>,
    raw_len: usize,
    num_pages: usize,
    dict_padded: Vec<u8>,
    lit_tree: Option<PivcoTree>,
    tok_tree: Option<PivcoTree>,
    offsets_start: usize,
    payload_start: usize,
}

impl RlzArchive {
    /// Compresses `input` into a self-contained [`RlzArchive`] using the given [`RlzMode`] and an
    /// automatically sampled `64 KiB` dictionary.
    pub fn compress(input: &[u8], mode: RlzMode) -> Result<Self> {
        Self::compress_with_options(input, RlzOptions::new(mode))
    }

    /// Compresses `input` using custom [`RlzOptions`].
    pub fn compress_with_options(input: &[u8], opts: RlzOptions) -> Result<Self> {
        let dict = RlzDict::build_with_size(input, opts.dict_size);
        Self::compress_with_dict(input, &dict, opts.mode)
    }

    /// Compresses `input` against a pre-built [`RlzDict`] in the chosen [`RlzMode`].
    pub fn compress_with_dict(input: &[u8], dict: &RlzDict, mode: RlzMode) -> Result<Self> {
        let mut enc = RlzEncoderState::new();
        let mut wire = Vec::new();
        match mode {
            RlzMode::RawPak => enc.compress_pak(input, dict, &mut wire)?,
            RlzMode::PivcoPh => enc.compress_ph(input, dict, &mut wire)?,
        }
        Self::from_bytes(wire)
    }

    /// Parses and validates a serialized [`RlzArchive`] wire buffer.
    pub fn from_bytes(wire: Vec<u8>) -> Result<Self> {
        lz_ensure!(wire.len() >= 20, "Truncated RLZ archive header");
        if wire[..4] == MAGIC_PAK {
            Self::parse_pak(wire)
        } else if wire[..4] == MAGIC_PH {
            Self::parse_ph(wire)
        } else {
            Err(lz_err!("Invalid RLZ magic bytes"))
        }
    }

    fn parse_pak(wire: Vec<u8>) -> Result<Self> {
        let raw_len = usize::try_from(u64::from_le_bytes([
            wire[4], wire[5], wire[6], wire[7], wire[8], wire[9], wire[10], wire[11],
        ]))
        .map_err(|_| lz_err!("RLZ raw length exceeds usize"))?;
        let num_pages = u32::from_le_bytes([wire[12], wire[13], wire[14], wire[15]]) as usize;
        let dict_len = u32::from_le_bytes([wire[16], wire[17], wire[18], wire[19]]) as usize;

        lz_ensure_eq!(
            num_pages,
            raw_len.div_ceil(PAGE_SIZE),
            "RLZ num_pages mismatch"
        );
        lz_ensure!(
            dict_len <= DEFAULT_RLZ_DICT_SIZE,
            "RLZ dict_len {dict_len} exceeds maximum {DEFAULT_RLZ_DICT_SIZE}"
        );

        let dict_start = 20usize;
        let offsets_start = dict_start
            .checked_add(dict_len)
            .ok_or_else(|| lz_err!("RLZ header overflow"))?;
        let offsets_bytes = (num_pages + 1)
            .checked_mul(4)
            .ok_or_else(|| lz_err!("RLZ page directory overflow"))?;
        let payload_start = offsets_start
            .checked_add(offsets_bytes)
            .ok_or_else(|| lz_err!("RLZ payload start overflow"))?;
        lz_ensure!(
            payload_start + DICT_SLACK <= wire.len(),
            "Truncated RLZ-PAK archive"
        );

        let mut dict_padded = vec![0u8; dict_len + DICT_SLACK];
        dict_padded[..dict_len].copy_from_slice(&wire[dict_start..offsets_start]);

        validate_page_offsets(
            &wire[offsets_start..payload_start],
            num_pages,
            wire.len() - payload_start - DICT_SLACK,
        )?;

        Ok(Self {
            mode: RlzMode::RawPak,
            wire,
            raw_len,
            num_pages,
            dict_padded,
            lit_tree: None,
            tok_tree: None,
            offsets_start,
            payload_start,
        })
    }

    fn parse_ph(wire: Vec<u8>) -> Result<Self> {
        lz_ensure!(wire.len() >= 24, "Truncated RLZ-PH archive header");
        let raw_len = usize::try_from(u64::from_le_bytes([
            wire[4], wire[5], wire[6], wire[7], wire[8], wire[9], wire[10], wire[11],
        ]))
        .map_err(|_| lz_err!("RLZ raw length exceeds usize"))?;
        let num_pages = u32::from_le_bytes([wire[12], wire[13], wire[14], wire[15]]) as usize;
        let dict_len = u32::from_le_bytes([wire[16], wire[17], wire[18], wire[19]]) as usize;
        let dict_wire_len = u32::from_le_bytes([wire[20], wire[21], wire[22], wire[23]]) as usize;

        lz_ensure_eq!(
            num_pages,
            raw_len.div_ceil(PAGE_SIZE),
            "RLZ num_pages mismatch"
        );
        lz_ensure!(
            dict_len <= DEFAULT_RLZ_DICT_SIZE,
            "RLZ dict_len {dict_len} exceeds maximum {DEFAULT_RLZ_DICT_SIZE}"
        );

        let mut pos = 24usize;
        let dict_end = pos
            .checked_add(dict_wire_len)
            .ok_or_else(|| lz_err!("RLZ dict_wire_len overflow"))?;
        lz_ensure!(dict_end <= wire.len(), "Truncated RLZ-PH dictionary");

        let mut dict_padded = vec![0u8; dict_len + DICT_SLACK];
        let mut byte_dec = ByteDecoder::new();
        let dec_dict =
            byte_dec.decompress_into(&wire[pos..dict_end], &mut dict_padded[..dict_len])?;
        lz_ensure_eq!(
            dec_dict,
            dict_len,
            "RLZ-PH dictionary decoded length mismatch"
        );
        pos = dict_end;

        lz_ensure!(pos + 2 <= wire.len(), "Truncated RLZ-PH lit_tree_len");
        let lit_tree_len = u16::from_le_bytes([wire[pos], wire[pos + 1]]) as usize;
        pos += 2;
        lz_ensure!(
            pos + lit_tree_len <= wire.len(),
            "Truncated RLZ-PH lit_tree"
        );
        let lit_tree = PivcoTree::from_bytes(&wire[pos..pos + lit_tree_len])?;
        pos += lit_tree_len;

        lz_ensure!(pos + 2 <= wire.len(), "Truncated RLZ-PH tok_tree_len");
        let tok_tree_len = u16::from_le_bytes([wire[pos], wire[pos + 1]]) as usize;
        pos += 2;
        lz_ensure!(
            pos + tok_tree_len <= wire.len(),
            "Truncated RLZ-PH tok_tree"
        );
        let tok_tree = PivcoTree::from_bytes(&wire[pos..pos + tok_tree_len])?;
        pos += tok_tree_len;

        let offsets_start = pos;
        let offsets_bytes = (num_pages + 1)
            .checked_mul(4)
            .ok_or_else(|| lz_err!("RLZ page directory overflow"))?;
        let payload_start = offsets_start
            .checked_add(offsets_bytes)
            .ok_or_else(|| lz_err!("RLZ payload start overflow"))?;
        lz_ensure!(
            payload_start + DICT_SLACK <= wire.len(),
            "Truncated RLZ-PH archive"
        );

        validate_page_offsets(
            &wire[offsets_start..payload_start],
            num_pages,
            wire.len() - payload_start - DICT_SLACK,
        )?;

        Ok(Self {
            mode: RlzMode::PivcoPh,
            wire,
            raw_len,
            num_pages,
            dict_padded,
            lit_tree: Some(lit_tree),
            tok_tree: Some(tok_tree),
            offsets_start,
            payload_start,
        })
    }

    /// Returns the serialized archive bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.wire
    }

    /// Consumes the archive and returns its serialized bytes.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.wire
    }

    /// Returns the compression mode (`RawPak` or `PivcoPh`).
    #[must_use]
    pub const fn mode(&self) -> RlzMode {
        self.mode
    }

    /// Returns the total uncompressed length in bytes.
    #[must_use]
    pub const fn decompressed_len(&self) -> usize {
        self.raw_len
    }

    /// Returns the number of independent 4 KiB pages.
    #[must_use]
    pub const fn num_pages(&self) -> usize {
        self.num_pages
    }

    /// Returns the fixed page size (`4096`).
    #[must_use]
    pub const fn page_size(&self) -> usize {
        PAGE_SIZE
    }

    /// Returns the uncompressed byte length of `page_idx`.
    pub fn page_uncompressed_len(&self, page_idx: usize) -> Result<usize> {
        lz_ensure!(
            page_idx < self.num_pages,
            "RLZ page index {page_idx} out of range (num_pages = {})",
            self.num_pages
        );
        let start = page_idx * PAGE_SIZE;
        Ok((self.raw_len - start).min(PAGE_SIZE))
    }

    /// Returns `(page_padded, page_wire_len)` where `page_padded` starts at the page's payload
    /// offset and extends to `self.wire.len()`, guaranteeing at least `page_wire_len + DICT_SLACK`
    /// accessible bytes under Stacked Borrows for 16B/32B wildcopy reads.
    #[inline(always)]
    fn page_slice_padded(&self, page_idx: usize) -> (&[u8], usize) {
        let off_base = self.offsets_start + page_idx * 4;
        let p = unsafe { self.wire.as_ptr().add(off_base) };
        // SAFETY: `page_idx < self.num_pages` and `offsets_start + (num_pages + 1) * 4 <= wire.len()`.
        let start = unsafe { read_u32_le_ptr(p) } as usize;
        let end = unsafe { read_u32_le_ptr(p.add(4)) } as usize;
        let abs_start = self.payload_start + start;
        (&self.wire[abs_start..], end - start)
    }

    /// Decompresses a single independent 4 KiB page by index.
    pub fn decompress_page(&self, page_idx: usize) -> Result<Vec<u8>> {
        let mut scratch = RlzScratch::new();
        let mut out = Vec::with_capacity(PAGE_SIZE + DICT_SLACK);
        self.decompress_page_into(page_idx, &mut scratch, &mut out)?;
        Ok(out)
    }

    /// Decompresses a single independent 4 KiB page into `dst`, reusing `scratch`.
    ///
    /// Returns the number of decompressed bytes written to `dst`.
    pub fn decompress_page_into(
        &self,
        page_idx: usize,
        scratch: &mut RlzScratch,
        dst: &mut Vec<u8>,
    ) -> Result<usize> {
        let page_len = self.page_uncompressed_len(page_idx)?;
        dst.resize(page_len + DICT_SLACK, 0);
        match self.mode {
            RlzMode::RawPak => self.decode_pak_page_into(page_idx, page_len, dst)?,
            RlzMode::PivcoPh => self.decode_ph_page_into(page_idx, page_len, scratch, dst)?,
        }
        dst.truncate(page_len);
        Ok(page_len)
    }

    /// Decompresses the entire archive sequentially.
    pub fn decompress_all(&self) -> Result<Vec<u8>> {
        if self.raw_len == 0 {
            return Ok(Vec::new());
        }
        let alloc_len = self
            .raw_len
            .checked_add(DICT_SLACK)
            .ok_or_else(|| lz_err!("RLZ output size overflow"))?;
        let mut out = Vec::new();
        out.try_reserve_exact(alloc_len)
            .map_err(|_| lz_err!("RLZ output allocation failed"))?;
        out.resize(alloc_len, 0);
        let mut scratch = RlzScratch::new();
        for p in 0..self.num_pages {
            let off = p * PAGE_SIZE;
            let page_len = (self.raw_len - off).min(PAGE_SIZE);
            match self.mode {
                RlzMode::RawPak => self.decode_pak_page_into(p, page_len, &mut out[off..])?,
                RlzMode::PivcoPh => {
                    self.decode_ph_page_into(p, page_len, &mut scratch, &mut out[off..])?;
                }
            }
        }
        out.truncate(self.raw_len);
        Ok(out)
    }

    fn decode_pak_page_into(&self, page_idx: usize, page_len: usize, dst: &mut [u8]) -> Result<()> {
        let (page_padded, page_wire_len) = self.page_slice_padded(page_idx);
        let page_wire = &page_padded[..page_wire_len];
        lz_ensure!(page_wire.len() >= 2, "Truncated RLZ-PAK page header");
        let n_seqs = u16::from_le_bytes([page_wire[0], page_wire[1]]);
        if n_seqs == RAW_PAGE_MARKER {
            lz_ensure!(
                page_wire.len() >= 2 + page_len,
                "Truncated raw RLZ-PAK page"
            );
            dst[..page_len].copy_from_slice(&page_wire[2..2 + page_len]);
            return Ok(());
        }
        lz_ensure!(page_wire.len() >= 4, "Truncated RLZ-PAK sequence header");
        let n_seqs = usize::from(n_seqs);
        let n_lits = usize::from(u16::from_le_bytes([page_wire[2], page_wire[3]]));
        let lits_off = 4 + n_seqs * 4;
        lz_ensure!(
            lits_off + n_lits <= page_wire.len(),
            "Truncated RLZ-PAK page payload"
        );

        let dict_len = self.dict_padded.len() - DICT_SLACK;
        // Derive `wptr` from `page_padded` (which includes the trailing `DICT_SLACK` bytes)
        // so 16B/32B wildcopies near the end of the page stay within borrow provenance.
        let wptr = page_padded.as_ptr();
        let seq_ptr = unsafe { wptr.add(4) };
        let mut lit_ptr = unsafe { wptr.add(lits_off) };
        let lit_end = unsafe { lit_ptr.add(n_lits) };
        let dict_ptr = self.dict_padded.as_ptr();
        let out_base = dst.as_mut_ptr();
        let mut op = out_base;
        let out_limit = unsafe { out_base.add(page_len) };

        for i in 0..n_seqs {
            // SAFETY: `4 + i * 4 + 4 <= lits_off <= page_wire.len()`.
            let seq = unsafe { read_u32_le_ptr(seq_ptr.add(i * 4)) };
            let ll = (seq & 0xFF) as usize;
            let ml_m5 = ((seq >> 8) & 0xFF) as usize;
            let dpos = (seq >> 16) as usize;
            let ml = if ml_m5 == usize::from(NO_MATCH_ML_M5) {
                0
            } else {
                ml_m5 + 5
            };

            let rem_lits = (lit_end as usize).saturating_sub(lit_ptr as usize);
            let rem_out = (out_limit as usize).saturating_sub(op as usize);
            lz_ensure!(ll <= rem_lits, "RLZ-PAK literal overrun");
            lz_ensure!(ll + ml <= rem_out, "RLZ-PAK output overrun");
            if ml > 0 {
                lz_ensure!(dpos + ml <= dict_len, "RLZ-PAK dictionary overrun");
            }

            // SAFETY: bounds validated above, and `dst`, `self.wire`, and `self.dict_padded`
            // each carry `DICT_SLACK = 32` trailing bytes for 16B/32B wildcopies.
            unsafe {
                if ll <= 16 && ml_m5 <= 11 {
                    copy16_neon(op, lit_ptr);
                    lit_ptr = lit_ptr.add(ll);
                    op = op.add(ll);
                    copy16_neon(op, dict_ptr.add(dpos));
                    op = op.add(ml);
                } else if ll <= 32 && ml_m5 <= 27 {
                    copy32_neon(op, lit_ptr);
                    lit_ptr = lit_ptr.add(ll);
                    op = op.add(ll);
                    copy32_neon(op, dict_ptr.add(dpos));
                    op = op.add(ml);
                } else {
                    if ll > 0 {
                        wildcopy_step32(op, lit_ptr, ll);
                        lit_ptr = lit_ptr.add(ll);
                        op = op.add(ll);
                    }
                    if ml > 0 {
                        wildcopy_step32(op, dict_ptr.add(dpos), ml);
                        op = op.add(ml);
                    }
                }
            }
        }

        let rem = (lit_end as usize).saturating_sub(lit_ptr as usize);
        let rem_out = (out_limit as usize).saturating_sub(op as usize);
        lz_ensure_eq!(rem, rem_out, "RLZ-PAK decoded page length mismatch");
        if rem > 0 {
            // SAFETY: `rem == rem_out`, both `lit_ptr` and `op` are valid for `rem` bytes.
            unsafe {
                core::ptr::copy_nonoverlapping(lit_ptr, op, rem);
            }
        }
        Ok(())
    }

    fn decode_ph_page_into(
        &self,
        page_idx: usize,
        page_len: usize,
        scratch: &mut RlzScratch,
        dst: &mut [u8],
    ) -> Result<()> {
        let (page_padded, page_wire_len) = self.page_slice_padded(page_idx);
        let page_wire = &page_padded[..page_wire_len];
        lz_ensure!(page_wire.len() >= 2, "Truncated RLZ-PH page header");
        let n_seqs = u16::from_le_bytes([page_wire[0], page_wire[1]]);
        if n_seqs == RAW_PAGE_MARKER {
            lz_ensure!(page_wire.len() >= 2 + page_len, "Truncated raw RLZ-PH page");
            dst[..page_len].copy_from_slice(&page_wire[2..2 + page_len]);
            return Ok(());
        }
        lz_ensure!(page_wire.len() >= 10, "Truncated RLZ-PH sequence header");
        let n_seqs = usize::from(n_seqs);
        let n_lits = usize::from(u16::from_le_bytes([page_wire[2], page_wire[3]]));
        let lit_hdr = u16::from_le_bytes([page_wire[4], page_wire[5]]);
        let tok_hdr = u16::from_le_bytes([page_wire[6], page_wire[7]]);
        let extra_len = usize::from(u16::from_le_bytes([page_wire[8], page_wire[9]]));

        let lit_raw = (lit_hdr & 0x8000) != 0;
        let lit_wire_len = usize::from(lit_hdr & 0x7FFF);
        let tok_raw = (tok_hdr & 0x8000) != 0;
        let tok_wire_len = usize::from(tok_hdr & 0x7FFF);

        let lit_off = 10usize;
        let tok_off = lit_off + lit_wire_len;
        let extra_off = tok_off + tok_wire_len;
        let dpos_off = extra_off + extra_len;
        let dpos_end = dpos_off + n_seqs * 2;
        lz_ensure!(dpos_end <= page_wire.len(), "Truncated RLZ-PH page payload");
        lz_ensure!(
            n_lits <= PAGE_SIZE && n_seqs <= PAGE_SIZE,
            "RLZ-PH page counts exceed page size"
        );

        let lit_tree = self
            .lit_tree
            .as_ref()
            .ok_or_else(|| lz_err!("Missing RLZ-PH literal tree"))?;
        let tok_tree = self
            .tok_tree
            .as_ref()
            .ok_or_else(|| lz_err!("Missing RLZ-PH token tree"))?;

        // Derive `wptr` from `page_padded` (which includes the trailing `DICT_SLACK` bytes)
        // so 32B wildcopies on raw-literal pages stay within borrow provenance.
        let wptr = page_padded.as_ptr();
        let mut lit_ptr = if lit_raw {
            lz_ensure_eq!(lit_wire_len, n_lits, "RLZ-PH raw literal length mismatch");
            unsafe { wptr.add(lit_off) }
        } else {
            scratch.byte_dec.decode_block(
                lit_tree,
                &page_wire[lit_off..tok_off],
                n_lits,
                &mut scratch.lit_buf[..n_lits],
            )?;
            scratch.lit_buf.as_ptr()
        };
        let lit_end = unsafe { lit_ptr.add(n_lits) };

        let tok_ptr = if tok_raw {
            lz_ensure_eq!(tok_wire_len, n_seqs, "RLZ-PH raw token length mismatch");
            unsafe { wptr.add(tok_off) }
        } else {
            scratch.byte_dec.decode_block(
                tok_tree,
                &page_wire[tok_off..extra_off],
                n_seqs,
                &mut scratch.tok_buf[..n_seqs],
            )?;
            scratch.tok_buf.as_ptr()
        };

        let mut extra_ptr = unsafe { wptr.add(extra_off) };
        let extra_end = unsafe { wptr.add(dpos_off) };
        let dpos_ptr = extra_end;
        let dict_len = self.dict_padded.len() - DICT_SLACK;
        let dict_ptr = self.dict_padded.as_ptr();
        let out_base = dst.as_mut_ptr();
        let mut op = out_base;
        let out_limit = unsafe { out_base.add(page_len) };

        for i in 0..n_seqs {
            // SAFETY: `i < n_seqs`, `tok_ptr` has `n_seqs` bytes, `dpos_ptr` has `n_seqs * 2` bytes.
            let tok = unsafe { *tok_ptr.add(i) };
            let mut ll = usize::from(tok >> 4);
            let mut ml_m5 = usize::from(tok & 0x0F);
            let dpos = usize::from(unsafe { read_u16_le_ptr(dpos_ptr.add(i * 2)) });

            if ll == 15 {
                lz_ensure!(extra_ptr < extra_end, "RLZ-PH extra_len overrun");
                ll += usize::from(unsafe { *extra_ptr });
                extra_ptr = unsafe { extra_ptr.add(1) };
            }
            if ml_m5 == 15 {
                lz_ensure!(extra_ptr < extra_end, "RLZ-PH extra_len overrun");
                ml_m5 += usize::from(unsafe { *extra_ptr });
                extra_ptr = unsafe { extra_ptr.add(1) };
            }
            let ml = if ml_m5 == usize::from(NO_MATCH_ML_M5) {
                0
            } else {
                ml_m5 + 5
            };

            let rem_lits = (lit_end as usize).saturating_sub(lit_ptr as usize);
            let rem_out = (out_limit as usize).saturating_sub(op as usize);
            lz_ensure!(ll <= rem_lits, "RLZ-PH literal overrun");
            lz_ensure!(ll + ml <= rem_out, "RLZ-PH output overrun");
            if ml > 0 {
                lz_ensure!(dpos + ml <= dict_len, "RLZ-PH dictionary overrun");
            }

            // SAFETY: bounds validated above, and all buffers carry `DICT_SLACK = 32` bytes.
            unsafe {
                if ll < 15 && ml_m5 < 15 {
                    copy32_neon(op, lit_ptr);
                    lit_ptr = lit_ptr.add(ll);
                    op = op.add(ll);
                    copy32_neon(op, dict_ptr.add(dpos));
                    op = op.add(ml);
                } else {
                    if ll > 0 {
                        wildcopy_step32(op, lit_ptr, ll);
                        lit_ptr = lit_ptr.add(ll);
                        op = op.add(ll);
                    }
                    if ml > 0 {
                        wildcopy_step32(op, dict_ptr.add(dpos), ml);
                        op = op.add(ml);
                    }
                }
            }
        }

        let rem = (lit_end as usize).saturating_sub(lit_ptr as usize);
        let rem_out = (out_limit as usize).saturating_sub(op as usize);
        lz_ensure_eq!(rem, rem_out, "RLZ-PH decoded page length mismatch");
        if rem > 0 {
            // SAFETY: `rem == rem_out`.
            unsafe {
                core::ptr::copy_nonoverlapping(lit_ptr, op, rem);
            }
        }
        Ok(())
    }
}

fn validate_page_offsets(offsets_bytes: &[u8], num_pages: usize, payload_len: usize) -> Result<()> {
    let mut prev = 0usize;
    for p in 0..=num_pages {
        let off = u32::from_le_bytes([
            offsets_bytes[p * 4],
            offsets_bytes[p * 4 + 1],
            offsets_bytes[p * 4 + 2],
            offsets_bytes[p * 4 + 3],
        ]) as usize;
        if p == 0 {
            lz_ensure!(
                off <= payload_len,
                "Invalid RLZ page offset {off} at page {p}"
            );
        } else {
            lz_ensure!(
                off > prev && off <= payload_len,
                "Invalid RLZ page offset {off} at page {p}"
            );
        }
        prev = off;
    }
    Ok(())
}

#[inline(always)]
fn hash5(word: u64) -> usize {
    let w5 = word & 0x00FF_FFFF_FFFF;
    (w5.wrapping_mul(0x9E37_79B1_85EB_CA87) >> (64 - HASH_BITS)) as usize
}

#[inline(always)]
unsafe fn read_u16_le_ptr(ptr: *const u8) -> u16 {
    unsafe { ptr.cast::<u16>().read_unaligned() }.to_le()
}

#[inline(always)]
unsafe fn match_len_5plus(a: *const u8, b: *const u8, max_len: usize) -> usize {
    let mut len = 5usize;
    unsafe {
        while len + 8 <= max_len {
            let diff = read_u64_le_ptr(a.add(len)) ^ read_u64_le_ptr(b.add(len));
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
    dpos_start: u32,
}

struct RlzEncoderState {
    page_seqs: Vec<u32>,
    page_lits: Vec<u8>,
    all_lits: Vec<u8>,
    all_toks: Vec<u8>,
    all_extras: Vec<u8>,
    all_dpos: Vec<u16>,
    page_meta: Vec<PhPageMeta>,
    byte_enc: ByteEncoder,
    lit_tmp: Vec<u8>,
    tok_tmp: Vec<u8>,
}

impl RlzEncoderState {
    fn new() -> Self {
        Self {
            page_seqs: Vec::with_capacity(1024),
            page_lits: Vec::with_capacity(PAGE_SIZE + DICT_SLACK),
            all_lits: Vec::new(),
            all_toks: Vec::new(),
            all_extras: Vec::new(),
            all_dpos: Vec::new(),
            page_meta: Vec::new(),
            byte_enc: ByteEncoder::with_capacity(PAGE_SIZE),
            lit_tmp: Vec::with_capacity(PAGE_SIZE + 64),
            tok_tmp: Vec::with_capacity(1024 + 64),
        }
    }

    fn encode_page_matches(&mut self, page: &[u8], dict: &RlzDict) {
        self.page_seqs.clear();
        self.page_lits.clear();

        let plen = page.len();
        let dict_len = dict.dict_len;
        if plen < 8 || dict_len < 5 {
            self.page_lits.extend_from_slice(page);
            return;
        }

        let pptr = page.as_ptr();
        let dptr = dict.dict_padded.as_ptr();
        let tptr = dict.table.as_ptr();
        let limit = plen - 8;

        let mut pos = 0usize;
        let mut anchor = 0usize;
        let mut miss = 0usize;

        while pos <= limit {
            // SAFETY: `pos <= plen - 8` so 8-byte read is in-bounds.
            let word = unsafe { read_u64_le_ptr(pptr.add(pos)) };
            // SAFETY: `hash5(word) < HASH_SIZE == dict.table.len()`.
            let entry = unsafe { *tptr.add(hash5(word)) };
            if entry != EMPTY_ENTRY {
                let p0 = (entry & 0xFFFF) as usize;
                let mut best_ml = 0usize;
                let mut best_pos = 0usize;

                // SAFETY: `p0 <= dict_len - 5` and `dict_padded` has `DICT_SLACK` bytes.
                let w0 = unsafe { read_u64_le_ptr(dptr.add(p0)) };
                if (w0 ^ word).trailing_zeros() >= 40 {
                    let max_ml = MAX_MATCH_LEN.min(plen - pos).min(dict_len - p0);
                    best_ml = unsafe { match_len_5plus(pptr.add(pos), dptr.add(p0), max_ml) };
                    best_pos = p0;
                } else {
                    let p1 = (entry >> 16) as usize;
                    if p1 != EMPTY_SLOT as usize {
                        let w1 = unsafe { read_u64_le_ptr(dptr.add(p1)) };
                        if (w1 ^ word).trailing_zeros() >= 40 {
                            let max_ml = MAX_MATCH_LEN.min(plen - pos).min(dict_len - p1);
                            best_ml =
                                unsafe { match_len_5plus(pptr.add(pos), dptr.add(p1), max_ml) };
                            best_pos = p1;
                        }
                    }
                }

                if best_ml >= 5 {
                    let mut ll = pos - anchor;
                    self.page_lits.extend_from_slice(&page[anchor..pos]);
                    while ll > 255 {
                        self.page_seqs
                            .push(255u32 | (u32::from(NO_MATCH_ML_M5) << 8));
                        ll -= 255;
                    }
                    let ml_m5 = (best_ml - 5) as u32;
                    let seq = (ll as u32) | (ml_m5 << 8) | ((best_pos as u32) << 16);
                    self.page_seqs.push(seq);
                    pos += best_ml;
                    anchor = pos;
                    miss = 0;
                    continue;
                }
            }
            miss += 1;
            pos += 1 + (miss >> 5);
        }

        if anchor < plen {
            self.page_lits.extend_from_slice(&page[anchor..plen]);
        }
    }

    fn compress_pak(&mut self, input: &[u8], dict: &RlzDict, out: &mut Vec<u8>) -> Result<()> {
        out.clear();
        let raw_len = input.len();
        let num_pages = raw_len.div_ceil(PAGE_SIZE);
        let num_pages_u32 =
            u32::try_from(num_pages).map_err(|_| lz_err!("RLZ num_pages exceeds u32::MAX"))?;
        let dict_len = dict.dict_len;
        let dict_len_u32 =
            u32::try_from(dict_len).map_err(|_| lz_err!("RLZ dict_len exceeds u32::MAX"))?;

        let header_size = 20 + dict_len + (num_pages + 1) * 4;
        out.reserve(header_size + raw_len + 64);

        out.extend_from_slice(&MAGIC_PAK);
        out.extend_from_slice(&(raw_len as u64).to_le_bytes());
        out.extend_from_slice(&num_pages_u32.to_le_bytes());
        out.extend_from_slice(&dict_len_u32.to_le_bytes());
        out.extend_from_slice(&dict.dict_padded[..dict_len]);

        let offsets_pos = out.len();
        out.resize(offsets_pos + (num_pages + 1) * 4, 0);
        let payload_start = out.len();

        for p in 0..num_pages {
            let page_start = p * PAGE_SIZE;
            let page_end = (page_start + PAGE_SIZE).min(raw_len);
            let page = &input[page_start..page_end];

            let rel_off = u32::try_from(out.len() - payload_start)
                .map_err(|_| lz_err!("RLZ-PAK payload exceeds 4 GiB"))?;
            out[offsets_pos + p * 4..offsets_pos + (p + 1) * 4]
                .copy_from_slice(&rel_off.to_le_bytes());

            self.encode_page_matches(page, dict);

            let n_seqs = self.page_seqs.len();
            let n_lits = self.page_lits.len();
            let encoded_len = 4 + n_seqs * 4 + n_lits;

            if encoded_len >= page.len() + 2 || n_seqs >= usize::from(RAW_PAGE_MARKER) {
                out.extend_from_slice(&RAW_PAGE_MARKER.to_le_bytes());
                out.extend_from_slice(page);
            } else {
                out.extend_from_slice(&(n_seqs as u16).to_le_bytes());
                out.extend_from_slice(&(n_lits as u16).to_le_bytes());
                #[cfg(target_endian = "little")]
                {
                    // SAFETY: `self.page_seqs` is a contiguous slice of `n_seqs` `u32` values.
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

        let end_off = u32::try_from(out.len() - payload_start)
            .map_err(|_| lz_err!("RLZ-PAK payload exceeds 4 GiB"))?;
        out[offsets_pos + num_pages * 4..offsets_pos + (num_pages + 1) * 4]
            .copy_from_slice(&end_off.to_le_bytes());
        out.resize(out.len() + DICT_SLACK, 0);
        Ok(())
    }

    fn compress_ph(&mut self, input: &[u8], dict: &RlzDict, out: &mut Vec<u8>) -> Result<()> {
        out.clear();
        let raw_len = input.len();
        let num_pages = raw_len.div_ceil(PAGE_SIZE);
        let num_pages_u32 =
            u32::try_from(num_pages).map_err(|_| lz_err!("RLZ num_pages exceeds u32::MAX"))?;
        let dict_len = dict.dict_len;
        let dict_len_u32 =
            u32::try_from(dict_len).map_err(|_| lz_err!("RLZ dict_len exceeds u32::MAX"))?;

        self.all_lits.clear();
        self.all_toks.clear();
        self.all_extras.clear();
        self.all_dpos.clear();
        self.page_meta.clear();
        self.page_meta.reserve(num_pages);

        for p in 0..num_pages {
            let page_start = p * PAGE_SIZE;
            let page_end = (page_start + PAGE_SIZE).min(raw_len);
            let page = &input[page_start..page_end];

            self.encode_page_matches(page, dict);

            let n_seqs = self.page_seqs.len();
            let lit_start = u32::try_from(self.all_lits.len())
                .map_err(|_| lz_err!("RLZ-PH literal stream exceeds 4 GiB"))?;
            let tok_start = u32::try_from(self.all_toks.len())
                .map_err(|_| lz_err!("RLZ-PH token stream exceeds 4 GiB"))?;
            let extra_start = u32::try_from(self.all_extras.len())
                .map_err(|_| lz_err!("RLZ-PH extra-length stream exceeds 4 GiB"))?;
            let dpos_start = u32::try_from(self.all_dpos.len())
                .map_err(|_| lz_err!("RLZ-PH dict-pos stream exceeds 4 GiB"))?;

            if n_seqs == 0 || n_seqs >= usize::from(RAW_PAGE_MARKER) {
                self.page_meta.push(PhPageMeta {
                    n_seqs: RAW_PAGE_MARKER,
                    lit_start,
                    lit_len: 0,
                    tok_start,
                    extra_start,
                    extra_len: 0,
                    dpos_start,
                });
                continue;
            }

            self.all_lits.extend_from_slice(&self.page_lits);
            for &seq in &self.page_seqs {
                let ll = (seq & 0xFF) as u8;
                let ml_m5 = ((seq >> 8) & 0xFF) as u8;
                let dpos = (seq >> 16) as u16;

                let ll_nib = ll.min(15);
                let ml_nib = ml_m5.min(15);
                self.all_toks.push((ll_nib << 4) | ml_nib);
                if ll_nib == 15 {
                    self.all_extras.push(ll - 15);
                }
                if ml_nib == 15 {
                    self.all_extras.push(ml_m5 - 15);
                }
                self.all_dpos.push(dpos);
            }

            self.page_meta.push(PhPageMeta {
                n_seqs: n_seqs as u16,
                lit_start,
                lit_len: self.page_lits.len() as u16,
                tok_start,
                extra_start,
                extra_len: (self.all_extras.len() as u32 - extra_start) as u16,
                dpos_start,
            });
        }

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
            )?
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
            )?
        };

        let lit_tree_bytes = lit_tree.to_bytes();
        let tok_tree_bytes = tok_tree.to_bytes();

        out.extend_from_slice(&MAGIC_PH);
        out.extend_from_slice(&(raw_len as u64).to_le_bytes());
        out.extend_from_slice(&num_pages_u32.to_le_bytes());
        out.extend_from_slice(&dict_len_u32.to_le_bytes());

        let dict_len_pos = out.len();
        out.extend_from_slice(&0u32.to_le_bytes());
        let dict_wire_start = out.len();
        self.byte_enc
            .compress_into(&dict.dict_padded[..dict_len], ByteOptions::ph(), out)?;
        let dict_wire_len = u32::try_from(out.len() - dict_wire_start)
            .map_err(|_| lz_err!("RLZ-PH compressed dictionary exceeds u32::MAX"))?;
        out[dict_len_pos..dict_len_pos + 4].copy_from_slice(&dict_wire_len.to_le_bytes());

        out.extend_from_slice(&(lit_tree_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&lit_tree_bytes);
        out.extend_from_slice(&(tok_tree_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&tok_tree_bytes);

        let offsets_pos = out.len();
        out.resize(offsets_pos + (num_pages + 1) * 4, 0);
        let payload_start = out.len();

        for p in 0..num_pages {
            let page_start = p * PAGE_SIZE;
            let page_end = (page_start + PAGE_SIZE).min(raw_len);
            let page = &input[page_start..page_end];

            let rel_off = u32::try_from(out.len() - payload_start)
                .map_err(|_| lz_err!("RLZ-PH payload exceeds 4 GiB"))?;
            out[offsets_pos + p * 4..offsets_pos + (p + 1) * 4]
                .copy_from_slice(&rel_off.to_le_bytes());

            let meta = self.page_meta[p];
            if meta.n_seqs == RAW_PAGE_MARKER {
                out.extend_from_slice(&RAW_PAGE_MARKER.to_le_bytes());
                out.extend_from_slice(page);
                continue;
            }

            let lits = &self.all_lits
                [meta.lit_start as usize..meta.lit_start as usize + usize::from(meta.lit_len)];
            let toks = &self.all_toks
                [meta.tok_start as usize..meta.tok_start as usize + usize::from(meta.n_seqs)];
            let extras = &self.all_extras[meta.extra_start as usize
                ..meta.extra_start as usize + usize::from(meta.extra_len)];
            let dpos = &self.all_dpos
                [meta.dpos_start as usize..meta.dpos_start as usize + usize::from(meta.n_seqs)];

            self.lit_tmp.clear();
            let lit_raw = if lits.is_empty() {
                true
            } else {
                self.byte_enc
                    .encode_block(&lit_tree, lits, false, &mut self.lit_tmp)?;
                self.lit_tmp.len() >= lits.len()
            };
            let lit_payload: &[u8] = if lit_raw { lits } else { &self.lit_tmp };

            self.tok_tmp.clear();
            self.byte_enc
                .encode_block(&tok_tree, toks, false, &mut self.tok_tmp)?;
            let tok_raw = self.tok_tmp.len() >= toks.len();
            let tok_payload: &[u8] = if tok_raw { toks } else { &self.tok_tmp };

            let encoded_len =
                10 + lit_payload.len() + tok_payload.len() + extras.len() + dpos.len() * 2;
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
                    // SAFETY: `dpos` is a contiguous slice of `u16` values.
                    let dpos_bytes = unsafe {
                        core::slice::from_raw_parts(dpos.as_ptr().cast::<u8>(), dpos.len() * 2)
                    };
                    out.extend_from_slice(dpos_bytes);
                }
                #[cfg(target_endian = "big")]
                for &d in dpos {
                    out.extend_from_slice(&d.to_le_bytes());
                }
            }
        }

        let end_off = u32::try_from(out.len() - payload_start)
            .map_err(|_| lz_err!("RLZ-PH payload exceeds 4 GiB"))?;
        out[offsets_pos + num_pages * 4..offsets_pos + (num_pages + 1) * 4]
            .copy_from_slice(&end_off.to_le_bytes());
        out.resize(out.len() + DICT_SLACK, 0);
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn synthetic_corpus(len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut i = 0u64;
        while out.len() < len {
            let line = format!(
                "{{\"id\":{},\"user\":\"alice_{}\",\"event\":\"page_view\",\"path\":\"/api/v1/items/{}\",\"ok\":true}}\n",
                i,
                i % 37,
                i % 251
            );
            let rem = len - out.len();
            out.extend_from_slice(&line.as_bytes()[..rem.min(line.len())]);
            i += 1;
        }
        out
    }

    #[test]
    fn rlz_roundtrip_and_random_page_access() {
        let data_len = if cfg!(miri) {
            PAGE_SIZE * 2 + 17
        } else {
            200_000
        };
        let data = synthetic_corpus(data_len);
        for mode in [RlzMode::RawPak, RlzMode::PivcoPh] {
            let archive = RlzArchive::compress(&data, mode).unwrap();
            assert_eq!(archive.mode(), mode);
            assert_eq!(archive.decompressed_len(), data.len());
            assert_eq!(archive.num_pages(), data.len().div_ceil(PAGE_SIZE));
            if !cfg!(miri) {
                assert!(
                    archive.as_bytes().len() < data.len(),
                    "expected compression for {mode:?}"
                );
            }

            // Full-archive roundtrip
            assert_eq!(archive.decompress_all().unwrap(), data);

            // Serialization roundtrip
            let reopened = RlzArchive::from_bytes(archive.into_bytes()).unwrap();
            assert_eq!(reopened.decompress_all().unwrap(), data);

            // Reverse + strided random 4 KiB page access with reused scratch
            let mut scratch = RlzScratch::new();
            let mut page_buf = Vec::new();
            for idx in (0..reopened.num_pages()).rev() {
                let n = reopened
                    .decompress_page_into(idx, &mut scratch, &mut page_buf)
                    .unwrap();
                let start = idx * PAGE_SIZE;
                let end = (start + PAGE_SIZE).min(data.len());
                assert_eq!(n, end - start);
                assert_eq!(page_buf.as_slice(), &data[start..end]);
            }
            assert!(reopened.decompress_page(reopened.num_pages()).is_err());
        }
    }

    #[test]
    fn rlz_edge_cases_empty_tiny_exact_page_and_incompressible() {
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut rand_buf = vec![0u8; PAGE_SIZE * 3 + 17];
        for b in &mut rand_buf {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            *b = rng as u8;
        }

        let cases: Vec<Vec<u8>> = vec![
            Vec::new(),
            b"hi".to_vec(),
            b"short string under 16 bytes".to_vec(),
            vec![b'A'; PAGE_SIZE],
            vec![b'B'; PAGE_SIZE + 1],
            rand_buf,
        ];

        for data in &cases {
            for mode in [RlzMode::RawPak, RlzMode::PivcoPh] {
                let archive = RlzArchive::compress(data, mode).unwrap();
                assert_eq!(archive.decompress_all().unwrap(), *data);
                for p in 0..archive.num_pages() {
                    let start = p * PAGE_SIZE;
                    let end = (start + PAGE_SIZE).min(data.len());
                    assert_eq!(archive.decompress_page(p).unwrap(), data[start..end]);
                }
            }
        }
    }

    #[test]
    fn rlz_shared_external_dict_and_error_handling() {
        let (sample_len, dict_size, payload_len) = if cfg!(miri) {
            (8_192, 4_096, PAGE_SIZE + 512)
        } else {
            (96_000, 32_768, 48_000)
        };
        let sample = synthetic_corpus(sample_len);
        let dict = RlzDict::build_with_size(&sample, dict_size);
        assert_eq!(dict.len(), dict_size);
        let dict_rebuilt = RlzDict::from_bytes(dict.as_bytes()).unwrap();

        let payload = synthetic_corpus(payload_len);
        let archive =
            RlzArchive::compress_with_dict(&payload, &dict_rebuilt, RlzMode::PivcoPh).unwrap();
        assert_eq!(archive.decompress_all().unwrap(), payload);

        assert!(RlzArchive::from_bytes(b"BAD!".to_vec()).is_err());
        assert!(RlzDict::from_bytes(&vec![0u8; DEFAULT_RLZ_DICT_SIZE + 1]).is_err());
    }
}
