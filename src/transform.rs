// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Composable, zero-copy `LZ77` stream-splitting and reversible block pre-filter API.
//!
//! This module exposes the stateless `64 KiB` `u16`-offset matchfinders (`Fast`, `Balanced`,
//! `Optimal`), the 4x-batched NEON/SIMD sequence executor, and the reversible block pre-filters
//! (`T2d`, `E8/E9` BCJ, stride transpose) as standalone building blocks so callers (such as
//! columnar formats or custom framing layers) can compress each LZ stream independently and mix
//! zero-copy borrowed raw slices with entropy-decoded scratch buffers.
//!
//! # Stream Layout
//!
//! [`split_into`] decomposes an input slice into 6 independent byte streams stored in an
//! [`LzStreamsBuf`]:
//!
//! - [`StreamKind::Literals`] — raw literal bytes (in sequence order, plus any trailing literals).
//! - [`StreamKind::Tokens`] — 1 byte per sequence (`(ll4 << 4) | ml4`), where `ll4 = ll.min(15)`
//!   and `ml4 = (ml - 4).min(15)`.
//! - [`StreamKind::OffsetsLo`] — low byte `(off - 1) & 0xFF` of each 16-bit match offset
//!   (typically near-uniform; ideal to store raw and borrow zero-copy via [`StreamData::Borrowed`]).
//! - [`StreamKind::OffsetsHi`] — high byte `(off - 1) >> 8` of each 16-bit match offset
//!   (typically skewed toward small offsets; compresses strongly with entropy coding).
//! - [`StreamKind::ExtraLit`] — overflow bytes for sequences with `ll >= 15` (`rem < 255` as 1
//!   byte, else `0xFF` followed by `rem as u32` little-endian).
//! - [`StreamKind::ExtraMl`] — overflow bytes for sequences with `ml - 4 >= 15` (same encoding).
//!
//! # Per-Stream Custom Coding Example
//!
//! ```
//! use lz::transform::{
//!     LzStreamsBuf, MatchMode, StreamData, StreamKind, execute_with, split_into,
//! };
//!
//! let input = b"{\"event\":\"click\",\"user\":\"alice\",\"ok\":true}\n".repeat(256);
//!
//! // 1. Split into 6 reusable LZ streams.
//! let mut enc_buf = LzStreamsBuf::new();
//! split_into(&input, MatchMode::Balanced, &mut enc_buf);
//!
//! // 2. Encode each stream with the best codec for its distribution.
//! let lit_len = enc_buf.literals().len();
//! let lit_wire = pivco::compress_bytes(enc_buf.literals(), pivco::ByteOptions::pha())?;
//! let tok_wire = pivco::compress_bytes(enc_buf.tokens(), pivco::ByteOptions::ph())?;
//! let off_lo_raw = enc_buf.offsets_lo().to_vec(); // near-uniform: store raw!
//! let off_hi_wire = pivco::compress_bytes(enc_buf.offsets_hi(), pivco::ByteOptions::ph())?;
//! let extra_lit_raw = enc_buf.extra_lit().to_vec();
//! let extra_ml_raw = enc_buf.extra_ml().to_vec();
//! let num_seqs = enc_buf.num_seqs();
//!
//! // 3. Decode directly into output, mixing zero-copy Borrowed slices and Decoded scratch.
//! let mut dec_scratch = LzStreamsBuf::new();
//! let mut out = vec![0u8; input.len()];
//! execute_with(num_seqs, &mut dec_scratch, &mut out, |kind, scratch| {
//!     match kind {
//!         StreamKind::Literals => {
//!             scratch.resize(lit_len, 0);
//!             let written = pivco::decompress_bytes_into(&lit_wire, scratch)?;
//!             Ok(StreamData::Decoded(written))
//!         }
//!         StreamKind::Tokens => {
//!             scratch.resize(num_seqs, 0);
//!             let written = pivco::decompress_bytes_into(&tok_wire, scratch)?;
//!             Ok(StreamData::Decoded(written))
//!         }
//!         StreamKind::OffsetsLo => Ok(StreamData::Borrowed(&off_lo_raw)),
//!         StreamKind::OffsetsHi => {
//!             scratch.resize(num_seqs, 0);
//!             let written = pivco::decompress_bytes_into(&off_hi_wire, scratch)?;
//!             Ok(StreamData::Decoded(written))
//!         }
//!         StreamKind::ExtraLit => Ok(StreamData::Borrowed(&extra_lit_raw)),
//!         StreamKind::ExtraMl => Ok(StreamData::Borrowed(&extra_ml_raw)),
//!     }
//! })?;
//!
//! assert_eq!(out, input);
//! # Ok::<(), lz::Error>(())
//! ```

use crate::column::LzPivcoLevel;
use crate::column::MIN_MATCH;
use crate::column::WILDCOPY_SLACK;
use crate::column::estimate_lit_quarter_bits;
use crate::error::Result;
use crate::error::lz_ensure;
use crate::error::lz_ensure_eq;
use crate::error::lz_err;
use crate::prefilter::apply_pvlz_block_filter;
use crate::prefilter::apply_transpose_stride;
use crate::prefilter::detect_pvlz_block_filter;
use crate::prefilter::undo_e8e9_in_place;
use crate::prefilter::undo_pvlz_block_filter;
use crate::prefilter::undo_transpose_stride;
use crate::rapid::RapidExecCursor;
use crate::rapid::RapidSeqSink;
use crate::rapid::build_standalone_lit_price_tab;
use crate::rapid::exec_pvlz_rapid_fast;
use crate::rapid::find_pvlz_rapid_seqs;
use crate::rapid::find_pvlz_sprint_seqs;
use crate::rapid::push_rapid_len_overflow;
use crate::rapid::read_rapid_len_overflow;
use crate::simd::copy_window_match;

// ============================================================================
// Reversible Block Pre-Filters
// ============================================================================

/// Reversible block pre-filter applied before LZ splitting and undone after execution.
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
    /// (typically `4`, `8`, `16`, or `28`; any `stride >= 2` is supported, falling back
    /// gracefully to identity when `block.len() < stride` or `stride <= 1`).
    TransposeStride(usize),
}

impl Prefilter {
    /// Fast `< 1.2 µs` heuristic probe selecting a reversible pre-filter for `block`.
    #[must_use]
    pub fn detect(block: &[u8]) -> Self {
        let lit_qbits = estimate_lit_quarter_bits(&[block]);
        match detect_pvlz_block_filter(block, lit_qbits, LzPivcoLevel::Balanced) {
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
    /// - [`Prefilter::E8E9`] — strictly in-place via NEON-accelerated `undo_e8e9_in_place`
    ///   (zero copies, zero scratch).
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

// ============================================================================
// Stateless 64 KiB LZ Match Modes & Split Streams
// ============================================================================

/// Matchfinding effort for [`split_into`] (all produce the exact same 6-stream format).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MatchMode {
    /// Stateless `64 KiB` 2-way `u16`-offset hash + 1-step lazy matchfinder (like `Level::Rapid`).
    Fast,
    /// Stateless `64 KiB` `32K × 16-way` NEON tag row-hash + arrival-state DP
    /// (like `Level::Sprint`).
    #[default]
    Balanced,
    /// Stateless `64 KiB` `32K × 32-way` NEON tag row-hash + price-aware optimal DP
    /// (like `Level::RapidOpt`).
    Optimal,
}

/// Identifies one of the 6 independent byte streams produced by [`split_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StreamKind {
    /// Raw literal bytes (sequence literals followed by any trailing literals).
    Literals,
    /// One token byte per sequence: `(ll4 << 4) | ml4`.
    Tokens,
    /// Low byte `(off - 1) & 0xFF` of each sequence's `u16` match offset.
    OffsetsLo,
    /// High byte `(off - 1) >> 8` of each sequence's `u16` match offset.
    OffsetsHi,
    /// Literal-length overflow bytes for sequences with `ll >= 15`.
    ExtraLit,
    /// Match-length overflow bytes for sequences with `ml - 4 >= 15`.
    ExtraMl,
}

impl StreamKind {
    /// All 6 stream kinds in canonical order.
    pub const ALL: [Self; 6] = [
        Self::Literals,
        Self::Tokens,
        Self::OffsetsLo,
        Self::OffsetsHi,
        Self::ExtraLit,
        Self::ExtraMl,
    ];
}

/// Reusable matchfinder tables lazily allocated inside [`LzStreamsBuf`] on first [`split_into`].
#[derive(Debug, Default)]
struct SplitScratch {
    short_ht: Vec<u32>,
    row_tags: Vec<u8>,
    row_head: Vec<u8>,
    row_pos: Vec<u32>,
    dp_cost: Vec<u32>,
    dp_pick: Vec<u32>,
    match_pos: Vec<u32>,
    ht_base: u32,
}

impl SplitScratch {
    fn new() -> Self {
        Self {
            ht_base: 1,
            ..Self::default()
        }
    }

    fn prepare_fast(&mut self, span_len: usize) -> u32 {
        if self.short_ht.len() < 131_072 {
            self.short_ht.resize(131_072, 0);
        }
        self.bump_ht_base(span_len)
    }

    fn prepare_sprint(&mut self, span_len: usize) -> u32 {
        if self.row_pos.len() < 1_048_576 {
            self.row_tags.resize(1_048_576, 0);
            self.row_head.resize(65_536, 0);
            self.row_pos.resize(1_048_576, 0);
        } else {
            self.row_tags[..1_048_576].fill(0);
            self.row_head[..65_536].fill(0);
        }
        self.bump_ht_base(span_len)
    }

    fn bump_ht_base(&mut self, span_len: usize) -> u32 {
        let add = (span_len as u32).saturating_add(8);
        if let Some(next) = self.ht_base.checked_add(add) {
            let base = self.ht_base;
            self.ht_base = next;
            base
        } else {
            self.short_ht.fill(0);
            self.row_tags.fill(0);
            self.row_pos.fill(0);
            self.ht_base = add.saturating_add(1);
            1
        }
    }
}

/// Reusable caller-owned workspace holding the 6 split LZ streams (plus lazy matchfinder scratch).
///
/// Reusing an `LzStreamsBuf` across calls to [`split_into`] or [`execute_with`] avoids heap
/// allocations after warmup. Decode-only callers never allocate matchfinder tables.
#[derive(Debug, Default)]
pub struct LzStreamsBuf {
    literals: Vec<u8>,
    tokens: Vec<u8>,
    offsets_lo: Vec<u8>,
    offsets_hi: Vec<u8>,
    extra_lit: Vec<u8>,
    extra_ml: Vec<u8>,
    num_seqs: usize,
    decoded_len: usize,
    split_scratch: Option<Box<SplitScratch>>,
}

impl LzStreamsBuf {
    /// Creates an empty reusable [`LzStreamsBuf`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clears all 6 stream buffers and resets `num_seqs` and `decoded_len` to `0`, preserving
    /// allocated capacities.
    pub fn clear(&mut self) {
        self.literals.clear();
        self.tokens.clear();
        self.offsets_lo.clear();
        self.offsets_hi.clear();
        self.extra_lit.clear();
        self.extra_ml.clear();
        self.num_seqs = 0;
        self.decoded_len = 0;
    }

    /// Borrows all 6 streams as a zero-copy [`LzStreamsRef`].
    #[must_use]
    pub fn as_ref(&self) -> LzStreamsRef<'_> {
        LzStreamsRef {
            literals: &self.literals,
            tokens: &self.tokens,
            offsets_lo: &self.offsets_lo,
            offsets_hi: &self.offsets_hi,
            extra_lit: &self.extra_lit,
            extra_ml: &self.extra_ml,
            num_seqs: self.num_seqs,
        }
    }

    /// Returns the literal bytes stream.
    #[must_use]
    pub fn literals(&self) -> &[u8] {
        &self.literals
    }

    /// Returns the sequence token bytes stream.
    #[must_use]
    pub fn tokens(&self) -> &[u8] {
        &self.tokens
    }

    /// Returns the low-byte match offset stream.
    #[must_use]
    pub fn offsets_lo(&self) -> &[u8] {
        &self.offsets_lo
    }

    /// Returns the high-byte match offset stream.
    #[must_use]
    pub fn offsets_hi(&self) -> &[u8] {
        &self.offsets_hi
    }

    /// Returns the literal-length overflow stream.
    #[must_use]
    pub fn extra_lit(&self) -> &[u8] {
        &self.extra_lit
    }

    /// Returns the match-length overflow stream.
    #[must_use]
    pub fn extra_ml(&self) -> &[u8] {
        &self.extra_ml
    }

    /// Returns the requested stream slice by [`StreamKind`].
    #[must_use]
    pub fn stream(&self, kind: StreamKind) -> &[u8] {
        match kind {
            StreamKind::Literals => &self.literals,
            StreamKind::Tokens => &self.tokens,
            StreamKind::OffsetsLo => &self.offsets_lo,
            StreamKind::OffsetsHi => &self.offsets_hi,
            StreamKind::ExtraLit => &self.extra_lit,
            StreamKind::ExtraMl => &self.extra_ml,
        }
    }

    /// Returns the number of LZ sequences currently stored in this buffer.
    #[must_use]
    pub const fn num_seqs(&self) -> usize {
        self.num_seqs
    }

    /// Returns the uncompressed byte length represented by the stored streams.
    #[must_use]
    pub const fn decoded_len(&self) -> usize {
        self.decoded_len
    }

    /// Mutable access to the literal bytes buffer (for caller-driven `decompress_into`).
    pub fn literals_mut(&mut self) -> &mut Vec<u8> {
        &mut self.literals
    }

    /// Mutable access to the sequence token buffer.
    pub fn tokens_mut(&mut self) -> &mut Vec<u8> {
        &mut self.tokens
    }

    /// Mutable access to the low-byte offset buffer.
    pub fn offsets_lo_mut(&mut self) -> &mut Vec<u8> {
        &mut self.offsets_lo
    }

    /// Mutable access to the high-byte offset buffer.
    pub fn offsets_hi_mut(&mut self) -> &mut Vec<u8> {
        &mut self.offsets_hi
    }

    /// Mutable access to the literal-length overflow buffer.
    pub fn extra_lit_mut(&mut self) -> &mut Vec<u8> {
        &mut self.extra_lit
    }

    /// Mutable access to the match-length overflow buffer.
    pub fn extra_ml_mut(&mut self) -> &mut Vec<u8> {
        &mut self.extra_ml
    }

    /// Mutable access to the requested stream buffer by [`StreamKind`].
    pub fn stream_mut(&mut self, kind: StreamKind) -> &mut Vec<u8> {
        match kind {
            StreamKind::Literals => &mut self.literals,
            StreamKind::Tokens => &mut self.tokens,
            StreamKind::OffsetsLo => &mut self.offsets_lo,
            StreamKind::OffsetsHi => &mut self.offsets_hi,
            StreamKind::ExtraLit => &mut self.extra_lit,
            StreamKind::ExtraMl => &mut self.extra_ml,
        }
    }

    /// Updates the stored sequence count (useful when populating buffers manually).
    pub const fn set_num_seqs(&mut self, num_seqs: usize) {
        self.num_seqs = num_seqs;
    }

    /// Updates the stored uncompressed byte length (useful when populating buffers manually).
    pub const fn set_decoded_len(&mut self, decoded_len: usize) {
        self.decoded_len = decoded_len;
    }
}

/// Zero-copy borrowed view of the 6 split LZ streams passed to [`execute`].
///
/// Callers can construct an `LzStreamsRef` mixing raw slices borrowed directly from a compressed
/// wire buffer with slices decoded into reusable scratch buffers.
#[derive(Clone, Copy, Debug)]
pub struct LzStreamsRef<'a> {
    /// Raw literal bytes.
    pub literals: &'a [u8],
    /// Sequence token bytes (`len == num_seqs`).
    pub tokens: &'a [u8],
    /// Low offset bytes (`len == num_seqs`).
    pub offsets_lo: &'a [u8],
    /// High offset bytes (`len == num_seqs`).
    pub offsets_hi: &'a [u8],
    /// Literal-length overflow bytes.
    pub extra_lit: &'a [u8],
    /// Match-length overflow bytes.
    pub extra_ml: &'a [u8],
    /// Number of LZ sequences.
    pub num_seqs: usize,
}

/// Result returned by the `fetch` callback of [`execute_with`] for each [`StreamKind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamData<'a> {
    /// Zero-copy slice borrowed directly from the compressed input buffer.
    Borrowed(&'a [u8]),
    /// Caller decoded `n` bytes directly into the provided `&mut Vec<u8>` scratch buffer.
    ///
    /// [`execute_with`] validates `n <= scratch.len()` and reads `&scratch[..n]`.
    Decoded(usize),
}

// ============================================================================
// Split Sink & Executor Cursor
// ============================================================================

struct SplitRapidSink<'a> {
    literals: &'a mut Vec<u8>,
    tokens: &'a mut Vec<u8>,
    offsets_lo: &'a mut Vec<u8>,
    offsets_hi: &'a mut Vec<u8>,
    extra_lit: &'a mut Vec<u8>,
    extra_ml: &'a mut Vec<u8>,
    lit_base: *mut u8,
    tok_base: *mut u8,
    lit_p: *mut u8,
    tok_p: *mut u8,
    lo_p: *mut u8,
    hi_p: *mut u8,
}

impl<'a> SplitRapidSink<'a> {
    #[inline]
    fn new(
        literals: &'a mut Vec<u8>,
        tokens: &'a mut Vec<u8>,
        offsets_lo: &'a mut Vec<u8>,
        offsets_hi: &'a mut Vec<u8>,
        extra_lit: &'a mut Vec<u8>,
        extra_ml: &'a mut Vec<u8>,
    ) -> Self {
        Self {
            literals,
            tokens,
            offsets_lo,
            offsets_hi,
            extra_lit,
            extra_ml,
            lit_base: core::ptr::null_mut(),
            tok_base: core::ptr::null_mut(),
            lit_p: core::ptr::null_mut(),
            tok_p: core::ptr::null_mut(),
            lo_p: core::ptr::null_mut(),
            hi_p: core::ptr::null_mut(),
        }
    }
}

impl RapidSeqSink for SplitRapidSink<'_> {
    #[inline]
    fn reserve_for_block(&mut self, block_len: usize, max_seqs: usize) {
        self.literals.clear();
        self.literals.reserve(block_len + WILDCOPY_SLACK + 32);
        self.tokens.clear();
        self.tokens.reserve(max_seqs);
        self.offsets_lo.clear();
        self.offsets_lo.reserve(max_seqs);
        self.offsets_hi.clear();
        self.offsets_hi.reserve(max_seqs);
        self.extra_lit.clear();
        self.extra_ml.clear();
        self.lit_base = self.literals.as_mut_ptr();
        self.tok_base = self.tokens.as_mut_ptr();
        self.lit_p = self.lit_base;
        self.tok_p = self.tok_base;
        self.lo_p = self.offsets_lo.as_mut_ptr();
        self.hi_p = self.offsets_hi.as_mut_ptr();
    }

    #[inline]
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
                push_rapid_len_overflow(ll - 15, self.extra_lit);
                15
            };
            let ml4 = if ml_m4 < 15 {
                ml_m4 as u8
            } else {
                push_rapid_len_overflow(ml_m4 - 15, self.extra_ml);
                15
            };
            *self.tok_p = (ll4 << 4) | ml4;
            self.tok_p = self.tok_p.add(1);
            *self.lo_p = (off_m1 & 0xFF) as u8;
            self.lo_p = self.lo_p.add(1);
            *self.hi_p = (off_m1 >> 8) as u8;
            self.hi_p = self.hi_p.add(1);
        }
    }

    #[inline]
    unsafe fn finish(&mut self, tail_src: *const u8, tail_len: usize) -> (usize, usize) {
        unsafe {
            let num_seqs = self.tok_p.offset_from(self.tok_base) as usize;
            let mut lit_total = self.lit_p.offset_from(self.lit_base) as usize;
            if tail_len > 0 {
                core::ptr::copy_nonoverlapping(tail_src, self.lit_p, tail_len);
                lit_total += tail_len;
            }
            self.literals.set_len(lit_total);
            self.tokens.set_len(num_seqs);
            self.offsets_lo.set_len(num_seqs);
            self.offsets_hi.set_len(num_seqs);
            (num_seqs, lit_total)
        }
    }
}

struct SplitRapidCursor {
    lo_p: *const u8,
    hi_p: *const u8,
    elit_p: *const u8,
    elit_end: *const u8,
    eml_p: *const u8,
    eml_end: *const u8,
}

impl RapidExecCursor for SplitRapidCursor {
    #[inline]
    unsafe fn load_off4(&self) -> [usize; 4] {
        let lo = unsafe { *(self.lo_p.cast::<[u8; 4]>()) };
        let hi = unsafe { *(self.hi_p.cast::<[u8; 4]>()) };
        [
            usize::from(u16::from_le_bytes([lo[0], hi[0]])) + 1,
            usize::from(u16::from_le_bytes([lo[1], hi[1]])) + 1,
            usize::from(u16::from_le_bytes([lo[2], hi[2]])) + 1,
            usize::from(u16::from_le_bytes([lo[3], hi[3]])) + 1,
        ]
    }

    #[inline]
    unsafe fn advance_off(&mut self, n: usize) {
        unsafe {
            self.lo_p = self.lo_p.add(n);
            self.hi_p = self.hi_p.add(n);
        }
    }

    #[inline]
    unsafe fn load_off1(&self) -> usize {
        unsafe { usize::from(u16::from_le_bytes([*self.lo_p, *self.hi_p])) + 1 }
    }

    #[inline]
    unsafe fn can_batch_1b_overflow(&self) -> bool {
        unsafe {
            if self.elit_end.offset_from(self.elit_p) < 4
                || self.eml_end.offset_from(self.eml_p) < 4
            {
                return false;
            }
            let il = !u32::from_le_bytes(*(self.elit_p.cast::<[u8; 4]>()));
            let im = !u32::from_le_bytes(*(self.eml_p.cast::<[u8; 4]>()));
            let has_ff_l = (il.wrapping_sub(0x0101_0101) & !il & 0x8080_8080) != 0;
            let has_ff_m = (im.wrapping_sub(0x0101_0101) & !im & 0x8080_8080) != 0;
            !has_ff_l && !has_ff_m
        }
    }

    #[inline]
    unsafe fn next_ll_ov(&mut self, is_ov: usize) -> usize {
        unsafe {
            let v = is_ov * usize::from(*self.elit_p);
            self.elit_p = self.elit_p.add(is_ov);
            v
        }
    }

    #[inline]
    unsafe fn next_ml_ov(&mut self, is_ov: usize) -> usize {
        unsafe {
            let v = is_ov * usize::from(*self.eml_p);
            self.eml_p = self.eml_p.add(is_ov);
            v
        }
    }

    #[inline]
    unsafe fn try_single_ov(&mut self, ll4: usize, ml4: usize) -> Option<(usize, usize)> {
        unsafe {
            let mut next_elit = self.elit_p;
            let mut next_eml = self.eml_p;
            let ll = if ll4 < 15 {
                ll4
            } else {
                if next_elit >= self.elit_end {
                    return None;
                }
                let b = usize::from(*next_elit);
                if b == 255 {
                    return None;
                }
                next_elit = next_elit.add(1);
                15 + b
            };
            let ml = MIN_MATCH
                + if ml4 < 15 {
                    ml4
                } else {
                    if next_eml >= self.eml_end {
                        return None;
                    }
                    let b = usize::from(*next_eml);
                    if b == 255 {
                        return None;
                    }
                    next_eml = next_eml.add(1);
                    15 + b
                };
            self.elit_p = next_elit;
            self.eml_p = next_eml;
            Some((ll, ml))
        }
    }
}

// ============================================================================
// Core Functions: `split_into`, `execute`, `execute_with`
// ============================================================================

/// Splits `input` into 6 stateless `64 KiB`-window LZ streams in `out`.
///
/// Reuses `out`'s stream buffers and internal matchfinder scratch tables (zero heap allocations
/// on repeated calls after warmup).
pub fn split_into(input: &[u8], mode: MatchMode, out: &mut LzStreamsBuf) {
    out.clear();
    out.decoded_len = input.len();
    if input.is_empty() {
        return;
    }

    let scratch = out
        .split_scratch
        .get_or_insert_with(|| Box::new(SplitScratch::new()));

    let mut sink = SplitRapidSink::new(
        &mut out.literals,
        &mut out.tokens,
        &mut out.offsets_lo,
        &mut out.offsets_hi,
        &mut out.extra_lit,
        &mut out.extra_ml,
    );

    let num_seqs = match mode {
        MatchMode::Fast => {
            let ht_base = scratch.prepare_fast(input.len());
            let (n, _) = find_pvlz_rapid_seqs::<true, _>(
                input,
                0,
                input.len(),
                ht_base,
                &mut scratch.short_ht,
                &mut sink,
            );
            n
        }
        MatchMode::Balanced => {
            let ht_base = scratch.prepare_sprint(input.len());
            if let Some((n, _)) = find_pvlz_sprint_seqs::<false, _>(
                input,
                0,
                input.len(),
                32,
                None,
                ht_base,
                &mut scratch.row_tags,
                &mut scratch.row_head,
                &mut scratch.row_pos,
                &mut scratch.dp_cost,
                &mut scratch.dp_pick,
                &mut scratch.match_pos,
                &mut sink,
            ) {
                n
            } else {
                // Early incompressible bailout: emit all literals, 0 sequences.
                out.literals.clear();
                out.literals.extend_from_slice(input);
                0
            }
        }
        MatchMode::Optimal => {
            let lit_qbits = estimate_lit_quarter_bits(&[input]);
            let lit_tab = build_standalone_lit_price_tab(input, lit_qbits);
            let ht_base = scratch.prepare_sprint(input.len());
            let (n, _) = find_pvlz_sprint_seqs::<true, _>(
                input,
                0,
                input.len(),
                lit_qbits,
                Some(&lit_tab),
                ht_base,
                &mut scratch.row_tags,
                &mut scratch.row_head,
                &mut scratch.row_pos,
                &mut scratch.dp_cost,
                &mut scratch.dp_pick,
                &mut scratch.match_pos,
                &mut sink,
            )
            .unwrap_or((0, 0));
            n
        }
    };
    out.num_seqs = num_seqs;
}

/// Executes `streams` directly into `dst` using the 4x-batched NEON/SIMD rapid executor.
///
/// Validates all stream lengths, offsets, and bounds cleanly — malformed or truncated streams
/// always return `Err` and never panic or access out of bounds.
pub fn execute(streams: LzStreamsRef<'_>, dst: &mut [u8]) -> Result<()> {
    let num_seqs = streams.num_seqs;
    let lit_total = streams.literals.len();
    let dst_len = dst.len();

    lz_ensure_eq!(
        streams.tokens.len(),
        num_seqs,
        "LZ transform tokens length mismatch"
    );
    lz_ensure_eq!(
        streams.offsets_lo.len(),
        num_seqs,
        "LZ transform offsets_lo length mismatch"
    );
    lz_ensure_eq!(
        streams.offsets_hi.len(),
        num_seqs,
        "LZ transform offsets_hi length mismatch"
    );
    lz_ensure!(
        lit_total <= dst_len,
        "LZ transform literals length exceeds destination"
    );

    if num_seqs == 0 {
        lz_ensure!(
            streams.extra_lit.is_empty() && streams.extra_ml.is_empty(),
            "LZ transform unexpected extra_len bytes with 0 sequences"
        );
        lz_ensure_eq!(
            lit_total,
            dst_len,
            "LZ transform literal-only length mismatch"
        );
        dst.copy_from_slice(streams.literals);
        return Ok(());
    }

    let lit_base = streams.literals.as_ptr();
    let tok_base = streams.tokens.as_ptr();
    let lo_base = streams.offsets_lo.as_ptr();
    let hi_base = streams.offsets_hi.as_ptr();
    let elit_base = streams.extra_lit.as_ptr();
    let eml_base = streams.extra_ml.as_ptr();
    let elit_len = streams.extra_lit.len();
    let eml_len = streams.extra_ml.len();

    let mut lit_rel = 0usize;
    let mut out_pos = 0usize;
    let mut elit_pos = 0usize;
    let mut eml_pos = 0usize;
    let mut i = 0usize;

    let fast_out_limit = dst_len.saturating_sub(580);
    let fast_lit_limit = lit_total.saturating_sub(288);

    while i < num_seqs {
        if out_pos < fast_out_limit && lit_rel < fast_lit_limit {
            // Reacquire `out_base` on each fast-path entry so mutable reborrows of `dst`
            // in the scalar fallback never invalidate a cached raw pointer under Stacked Borrows.
            let out_base = dst.as_mut_ptr();
            let mut cursor = unsafe {
                SplitRapidCursor {
                    lo_p: lo_base.add(i),
                    hi_p: hi_base.add(i),
                    elit_p: elit_base.add(elit_pos),
                    elit_end: elit_base.add(elit_len),
                    eml_p: eml_base.add(eml_pos),
                    eml_end: eml_base.add(eml_len),
                }
            };
            let (new_out_p, new_lit_p, new_tok_p, ok) = if out_pos >= 65_536 {
                unsafe {
                    exec_pvlz_rapid_fast::<false, _>(
                        out_base,
                        dst_len,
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
                        dst_len,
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
            lz_ensure!(ok, "Invalid LZ transform match offset");
            out_pos = unsafe { new_out_p.offset_from(out_base) as usize };
            lit_rel = unsafe { new_lit_p.offset_from(lit_base) as usize };
            i = unsafe { new_tok_p.offset_from(tok_base) as usize };
            elit_pos = unsafe { cursor.elit_p.offset_from(elit_base) as usize };
            eml_pos = unsafe { cursor.eml_p.offset_from(eml_base) as usize };
            if i == num_seqs {
                break;
            }
            if out_pos >= 65_536
                && out_pos < fast_out_limit
                && lit_rel < fast_lit_limit
                && (elit_pos >= elit_len || streams.extra_lit[elit_pos] != 255)
                && (eml_pos >= eml_len || streams.extra_ml[eml_pos] != 255)
            {
                let tok = streams.tokens[i];
                let need_elit = (tok >> 4) == 15;
                let need_eml = (tok & 0x0F) == 15;
                if (!need_elit || elit_pos < elit_len) && (!need_eml || eml_pos < eml_len) {
                    continue;
                }
            }
        }

        let tok = streams.tokens[i];
        let off = usize::from(u16::from_le_bytes([
            streams.offsets_lo[i],
            streams.offsets_hi[i],
        ])) + 1;
        let ll4 = usize::from(tok >> 4);
        let ml4 = usize::from(tok & 0x0F);
        let ll = if ll4 < 15 {
            ll4
        } else {
            read_rapid_len_overflow(streams.extra_lit, &mut elit_pos)?
        };
        let ml_extra = if ml4 < 15 {
            ml4
        } else {
            read_rapid_len_overflow(streams.extra_ml, &mut eml_pos)?
        };
        let ml = MIN_MATCH
            .checked_add(ml_extra)
            .ok_or_else(|| lz_err!("LZ transform match length overflow"))?;
        let m_pos = out_pos
            .checked_add(ll)
            .ok_or_else(|| lz_err!("LZ transform literal length overflow"))?;
        let next_out = m_pos
            .checked_add(ml)
            .ok_or_else(|| lz_err!("LZ transform match length overflow"))?;
        let next_lit = lit_rel
            .checked_add(ll)
            .ok_or_else(|| lz_err!("LZ transform literal cursor overflow"))?;
        lz_ensure!(
            off <= m_pos && next_out <= dst_len && next_lit <= lit_total,
            "Invalid LZ transform sequence"
        );
        if ll > 0 {
            dst[out_pos..m_pos].copy_from_slice(&streams.literals[lit_rel..next_lit]);
            lit_rel = next_lit;
        }
        copy_window_match(dst, m_pos, off, ml);
        out_pos = next_out;
        i += 1;
    }

    let rem_lit = lit_total
        .checked_sub(lit_rel)
        .ok_or_else(|| lz_err!("LZ transform literal overrun"))?;
    lz_ensure!(
        elit_pos == elit_len && eml_pos == eml_len && out_pos + rem_lit == dst_len,
        "LZ transform trailing stream mismatch"
    );
    if rem_lit > 0 {
        dst[out_pos..dst_len].copy_from_slice(&streams.literals[lit_rel..lit_total]);
    }
    Ok(())
}

/// Fetches each of the 6 streams via `fetch` (mixing zero-copy [`StreamData::Borrowed`] slices
/// and [`StreamData::Decoded`] scratch buffers) and executes them directly into `dst`.
///
/// Each stream's dedicated scratch `Vec<u8>` in `scratch` is cleared before calling `fetch`.
pub fn execute_with<'a, F>(
    num_seqs: usize,
    scratch: &mut LzStreamsBuf,
    dst: &mut [u8],
    mut fetch: F,
) -> Result<()>
where
    F: FnMut(StreamKind, &mut Vec<u8>) -> Result<StreamData<'a>>,
{
    fn resolve_stream<'a>(
        data: StreamData<'a>,
        buf: &'a [u8],
        kind: StreamKind,
    ) -> Result<&'a [u8]> {
        match data {
            StreamData::Borrowed(s) => Ok(s),
            StreamData::Decoded(n) => {
                lz_ensure!(
                    n <= buf.len(),
                    "LZ transform decoded length {n} for {kind:?} exceeds scratch length {}",
                    buf.len()
                );
                Ok(&buf[..n])
            }
        }
    }

    scratch.num_seqs = 0;
    scratch.decoded_len = 0;
    scratch.literals.clear();
    let lit_data = fetch(StreamKind::Literals, &mut scratch.literals)?;
    scratch.tokens.clear();
    let tok_data = fetch(StreamKind::Tokens, &mut scratch.tokens)?;
    scratch.offsets_lo.clear();
    let lo_data = fetch(StreamKind::OffsetsLo, &mut scratch.offsets_lo)?;
    scratch.offsets_hi.clear();
    let hi_data = fetch(StreamKind::OffsetsHi, &mut scratch.offsets_hi)?;
    scratch.extra_lit.clear();
    let elit_data = fetch(StreamKind::ExtraLit, &mut scratch.extra_lit)?;
    scratch.extra_ml.clear();
    let eml_data = fetch(StreamKind::ExtraMl, &mut scratch.extra_ml)?;

    let streams = LzStreamsRef {
        literals: resolve_stream(lit_data, &scratch.literals, StreamKind::Literals)?,
        tokens: resolve_stream(tok_data, &scratch.tokens, StreamKind::Tokens)?,
        offsets_lo: resolve_stream(lo_data, &scratch.offsets_lo, StreamKind::OffsetsLo)?,
        offsets_hi: resolve_stream(hi_data, &scratch.offsets_hi, StreamKind::OffsetsHi)?,
        extra_lit: resolve_stream(elit_data, &scratch.extra_lit, StreamKind::ExtraLit)?,
        extra_ml: resolve_stream(eml_data, &scratch.extra_ml, StreamKind::ExtraMl)?,
        num_seqs,
    };
    execute(streams, dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_incompressible(len: usize) -> Vec<u8> {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        (0..len)
            .map(|_| {
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8
            })
            .collect()
    }

    fn make_structured_json(repeats: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(repeats * 64);
        for i in 0..repeats {
            out.extend_from_slice(
                format!(
                    "{{\"id\":{i},\"url\":\"https://example.com/api/v1/items/{}\",\"ok\":true}}\n",
                    i % 37
                )
                .as_bytes(),
            );
        }
        out
    }

    #[test]
    fn split_and_execute_all_modes_and_input_shapes() {
        let (incomp_len, rle_len, json_rows) = if cfg!(miri) {
            (512, 600, 32)
        } else {
            (32_768, 80_000, 1_500)
        };
        let inputs: Vec<Vec<u8>> = vec![
            Vec::new(),
            vec![42u8],
            b"abc".to_vec(),
            b"abcdefg".to_vec(),
            b"aaaaaaaaaaaa".to_vec(),
            b"hello world! ".repeat(5),
            make_incompressible(incomp_len),
            vec![0x5Au8; rle_len], // long RLE (triggers extra_ml overflow)
            make_structured_json(json_rows), // structured repetitive data
        ];

        let mut buf = LzStreamsBuf::new();
        for mode in [MatchMode::Fast, MatchMode::Balanced, MatchMode::Optimal] {
            for input in &inputs {
                split_into(input, mode, &mut buf);
                assert_eq!(buf.decoded_len(), input.len());
                assert_eq!(buf.tokens().len(), buf.num_seqs());
                assert_eq!(buf.offsets_lo().len(), buf.num_seqs());
                assert_eq!(buf.offsets_hi().len(), buf.num_seqs());

                let mut out = vec![0u8; input.len()];
                execute(buf.as_ref(), &mut out).expect("execute should succeed");
                assert_eq!(out, *input);
            }
        }
    }

    #[test]
    fn execute_with_mixed_borrowed_and_pivco_decoded_streams() {
        let rows = if cfg!(miri) { 32 } else { 1_200 };
        let input = make_structured_json(rows);
        let mut enc_buf = LzStreamsBuf::new();
        split_into(&input, MatchMode::Optimal, &mut enc_buf);
        assert!(enc_buf.num_seqs() > 10);

        let lit_len = enc_buf.literals().len();
        let lit_wire = pivco::compress_bytes(enc_buf.literals(), pivco::ByteOptions::pha())
            .expect("compress literals");
        let tok_wire = pivco::compress_bytes(enc_buf.tokens(), pivco::ByteOptions::ph())
            .expect("compress tokens");
        let off_lo_raw = enc_buf.offsets_lo().to_vec();
        let off_hi_wire = pivco::compress_bytes(enc_buf.offsets_hi(), pivco::ByteOptions::ph())
            .expect("compress offsets_hi");
        let extra_lit_raw = enc_buf.extra_lit().to_vec();
        let extra_ml_raw = enc_buf.extra_ml().to_vec();
        let num_seqs = enc_buf.num_seqs();

        let mut dec_scratch = LzStreamsBuf::new();
        let mut out = vec![0u8; input.len()];
        for _ in 0..2 {
            out.fill(0);
            execute_with(
                num_seqs,
                &mut dec_scratch,
                &mut out,
                |kind, scratch| match kind {
                    StreamKind::Literals => {
                        scratch.resize(lit_len, 0);
                        let d = pivco::decompress_bytes_into(&lit_wire, scratch)?;
                        assert_eq!(d, lit_len);
                        Ok(StreamData::Decoded(d))
                    }
                    StreamKind::Tokens => {
                        scratch.resize(num_seqs, 0);
                        let d = pivco::decompress_bytes_into(&tok_wire, scratch)?;
                        assert_eq!(d, num_seqs);
                        Ok(StreamData::Decoded(d))
                    }
                    StreamKind::OffsetsLo => Ok(StreamData::Borrowed(&off_lo_raw)),
                    StreamKind::OffsetsHi => {
                        scratch.resize(num_seqs, 0);
                        let d = pivco::decompress_bytes_into(&off_hi_wire, scratch)?;
                        assert_eq!(d, num_seqs);
                        Ok(StreamData::Decoded(d))
                    }
                    StreamKind::ExtraLit => Ok(StreamData::Borrowed(&extra_lit_raw)),
                    StreamKind::ExtraMl => Ok(StreamData::Borrowed(&extra_ml_raw)),
                },
            )
            .expect("execute_with should succeed");
            assert_eq!(out, input);
        }
    }

    #[test]
    fn prefilter_all_variants_roundtrip_and_detect() {
        let variants = [
            Prefilter::None,
            Prefilter::T2d,
            Prefilter::E8E9,
            Prefilter::TransposeStride(4),
            Prefilter::TransposeStride(8),
            Prefilter::TransposeStride(16),
            Prefilter::TransposeStride(28),
            Prefilter::TransposeStride(5),
            Prefilter::TransposeStride(1),
            Prefilter::TransposeStride(0),
        ];

        // Include empty, short (< stride), odd, and multi-KB payloads.
        let mut e8_data = make_incompressible(8_192);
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

        let payloads: Vec<&[u8]> = vec![&[], &[7], &[1, 2, 3], &e8_data, &t2d_data];
        let mut filtered = Vec::new();
        let mut scratch = Vec::new();

        for &pf in &variants {
            for &src in &payloads {
                pf.apply_into(src, &mut filtered);
                assert_eq!(filtered.len(), src.len());
                pf.undo_in_place(&mut filtered, &mut scratch);
                assert_eq!(filtered.as_slice(), src);
            }
        }

        // Verify `Prefilter::detect` picks `T2d` on smooth 16-bit data and `E8E9` on x86-like code.
        assert_eq!(Prefilter::detect(&t2d_data), Prefilter::T2d);
        assert_eq!(Prefilter::detect(&e8_data), Prefilter::E8E9);
        assert_eq!(Prefilter::detect(b"short"), Prefilter::None);
    }

    #[test]
    fn execute_rejects_corrupt_and_truncated_streams() {
        let input = make_structured_json(200);
        let mut buf = LzStreamsBuf::new();
        split_into(&input, MatchMode::Fast, &mut buf);
        assert!(buf.num_seqs() > 10);

        let mut dst = vec![0u8; input.len()];

        // 1. Mismatched tokens length.
        let mut bad = buf.as_ref();
        bad.tokens = &bad.tokens[..bad.tokens.len() - 1];
        assert!(execute(bad, &mut dst).is_err());

        // 2. Mismatched offsets_lo / offsets_hi length.
        let mut bad = buf.as_ref();
        bad.offsets_lo = &bad.offsets_lo[..bad.offsets_lo.len() - 1];
        assert!(execute(bad, &mut dst).is_err());

        let mut bad = buf.as_ref();
        bad.offsets_hi = &bad.offsets_hi[..bad.offsets_hi.len() - 1];
        assert!(execute(bad, &mut dst).is_err());

        // 3. Wrong destination length (too short / too long).
        let mut short_dst = vec![0u8; input.len() - 1];
        assert!(execute(buf.as_ref(), &mut short_dst).is_err());
        let mut long_dst = vec![0u8; input.len() + 1];
        assert!(execute(buf.as_ref(), &mut long_dst).is_err());

        // 4. Out-of-bounds match offset on sequence 0 (offset > current output pos).
        let bad_streams = LzStreamsRef {
            literals: b"ab",
            tokens: &[0x20], // ll = 2, ml = 4
            offsets_lo: &[5],
            offsets_hi: &[0], // off = 6 > 2!
            extra_lit: &[],
            extra_ml: &[],
            num_seqs: 1,
        };
        let mut small_dst = vec![0u8; 6];
        assert!(execute(bad_streams, &mut small_dst).is_err());

        // 5. Truncated extra_lit / extra_ml stream.
        let trunc_elit = LzStreamsRef {
            literals: &[b'a'; 20],
            tokens: &[0xF0], // ll = 15 + overflow, ml = 4
            offsets_lo: &[0],
            offsets_hi: &[0],
            extra_lit: &[], // missing overflow byte!
            extra_ml: &[],
            num_seqs: 1,
        };
        let mut dst24 = vec![0u8; 24];
        assert!(execute(trunc_elit, &mut dst24).is_err());

        let trunc_eml = LzStreamsRef {
            literals: &[b'a'; 4],
            tokens: &[0x4F], // ll = 4, ml = 19 + overflow
            offsets_lo: &[0],
            offsets_hi: &[0],
            extra_lit: &[],
            extra_ml: &[255, 1, 2], // truncated u32 overflow!
            num_seqs: 1,
        };
        assert!(execute(trunc_eml, &mut dst24).is_err());

        // 6. Trailing extra bytes with 0 sequences.
        let bad_zero = LzStreamsRef {
            literals: b"abcd",
            tokens: &[],
            offsets_lo: &[],
            offsets_hi: &[],
            extra_lit: &[0],
            extra_ml: &[],
            num_seqs: 0,
        };
        let mut zero_dst = vec![0u8; 4];
        assert!(execute(bad_zero, &mut zero_dst).is_err());
    }
}
