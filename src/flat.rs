// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Experimental "flat" `LZ` mode: no repeat offsets, bounded reference height, and
//! segment-parallel decode of a **single** stream.
//!
//! Classic `LZ77` decoding is serial for three reasons: the token parse (where does the next token
//! start?), the repeat-offset history (`r0..r2`), and the data chain (a copy may read bytes that an
//! earlier copy wrote, which may read bytes an earlier copy wrote, and so on). This mode removes
//! all three:
//!
//! - **Token parse.** Lengths live in a fixed-width one-byte `(ll4 << 4) | ml4` control stream
//!   with separate overflow streams, so every token's output and literal offsets are prefix sums.
//!   The encoder stores those prefix sums per segment (`out_len`, `lit_len`, `num_seqs`, and
//!   stream sizes), so any core can start decoding at any segment without scanning earlier ones.
//! - **Repeat offsets.** There are none. Every match carries an explicit distance.
//! - **Data chain.** Every output byte has a *height*: literals are `0`; a match piece gets
//!   round `max(1, max over its source bytes q of h(q) + [q lies in an earlier segment])`. Only
//!   references that cross a segment boundary add a level, because a segment's matches of one
//!   round run in order on one thread. The encoder bounds the height by `max_height`; a match
//!   whose cross-segment source is too high is split and each piece is redirected to the source
//!   of the piece that produced those bytes (identical bytes, one level lower): encode-time chain
//!   flattening. Each sequence stores its round.
//!
//! Multi-threaded decode of one stream then runs `max_height + 1` parallel rounds separated by
//! barriers: round `0` entropy-decodes every segment and places its literals; round `r` executes
//! every round-`r` match of every segment, in order within a segment. A round-`r` copy only reads
//! bytes of earlier rounds (complete after the barrier) or bytes its own thread wrote earlier in
//! the same segment and round. Matches still reach back across the whole stream (up to a
//! `16 MiB` window), so the ratio is that of one continuous stream, not of independent blocks.
//! Single-threaded decode ignores the rounds and runs the sequences in order like any `LZ77`
//! decoder.
//!
//! The parse is separate from the format: [`compress`] uses a simple built-in hash-chain lazy
//! parser, and [`compress_sequences`] accepts any external parse (for example zstd's), then
//! flattens it.
//!
//! # Wire Format (`FLZ2`)
//!
//! ```text
//! magic "FLZ2" | u64 decoded_len | u32 num_segments | u8 max_height | 3 x u8 reserved
//! num_segments x segment header (10 x u32):
//!     out_len, lit_len, num_seqs,
//!     literals, tokens, ext_ll, ext_ml, dist_code, dist_extra, rounds   (stream wire sizes)
//! payloads, segment by segment, in header order
//! ```
//!
//! Each stream payload starts with a mode byte (`0` = raw, `1` = `PIVCO`). A distance `d >= 1` is
//! coded as `code = bit_length(d)` in the `dist_code` byte stream plus `code - 1` raw low bits in
//! the little-endian `dist_extra` bit stream.
//!
//! The `rounds` stream is empty when `max_height == 1` (every match is round `1`).
//!
//! This is a research prototype for measuring the ratio cost and the parallel-decode gain of
//! bounded-height parsing; the wire format is not stable and the built-in parser is slow. The
//! multi-threaded decoder checks every bound, but it trusts the per-sequence rounds: a corrupt
//! stream that lies about a round can make two threads touch the same output bytes in one round.
//! Use [`decompress`] (single-threaded, fully validated) for untrusted input.

#![allow(
    clippy::inline_always,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use std::sync::Barrier;
use std::thread;

use crate::error::Error;
use crate::error::Result;
use crate::error::lz_ensure;
use crate::error::lz_err;
use crate::simd::common_prefix_len_fast;
use crate::simd::copy_padded_to_out;
use crate::simd::copy_window_match;

const MAGIC: &[u8; 4] = b"FLZ2";
const HEADER_LEN: usize = 20;
const MIN_MATCH: usize = 4;
const WINDOW: usize = 1 << 24;
const SEG_HEADER_WORDS: usize = 10;
const NUM_STREAMS: usize = 7;
const PAD: usize = 32;
const SEARCH_STRENGTH: usize = 8;
const MODE_RAW: u8 = 0;
const MODE_PIVCO: u8 = 1;

/// Largest supported [`FlatOptions::max_height`].
pub const MAX_HEIGHT: u8 = 64;

/// Match-finder effort for [`compress`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FlatLevel {
    /// Hash chains of depth 4, greedy parse.
    Fast,
    /// Hash chains of depth 16, one-step lazy parse.
    #[default]
    Default,
    /// Hash chains of depth 64, two-step lazy parse.
    High,
}

/// Options for [`compress`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FlatOptions {
    /// Match-finder effort.
    pub level: FlatLevel,
    /// Target decoded bytes per segment, the unit of parallel work (clamped to `>= 4 KiB`). A
    /// segment ends after the first sequence that reaches the target, so matches are never split.
    pub segment_size: usize,
    /// Maximum reference height (`1..=MAX_HEIGHT`): the number of parallel copy rounds the
    /// multi-threaded decoder needs. With `1`, a match may copy across segments only from bytes
    /// that were emitted as literals.
    pub max_height: u8,
}

impl Default for FlatOptions {
    fn default() -> Self {
        Self {
            level: FlatLevel::Default,
            segment_size: 256 * 1024,
            max_height: 4,
        }
    }
}

impl FlatOptions {
    /// Returns the default options at `level`.
    #[must_use]
    pub fn with_level(level: FlatLevel) -> Self {
        Self {
            level,
            ..Self::default()
        }
    }
}

/// Parse statistics of a flat stream, for analysis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlatStats {
    /// Decoded length.
    pub decoded_len: usize,
    /// Number of segments.
    pub num_segments: usize,
    /// Maximum reference height the encoder allowed.
    pub max_height: u8,
    /// Number of sequences (matches).
    pub num_seqs: usize,
    /// Number of literal bytes.
    pub literal_bytes: usize,
    /// Compressed bytes spent on literals.
    pub literal_wire: usize,
    /// Compressed bytes spent on control tokens and length overflows.
    pub length_wire: usize,
    /// Compressed bytes spent on distances.
    pub distance_wire: usize,
    /// Compressed bytes spent on per-sequence rounds.
    pub round_wire: usize,
}

// ============================================================================
// Encoder
// ============================================================================

struct LevelParams {
    depth: usize,
    lazy: usize,
    hash_bits: u32,
}

const fn level_params(level: FlatLevel) -> LevelParams {
    match level {
        FlatLevel::Fast => LevelParams {
            depth: 4,
            lazy: 0,
            hash_bits: 18,
        },
        FlatLevel::Default => LevelParams {
            depth: 16,
            lazy: 1,
            hash_bits: 20,
        },
        FlatLevel::High => LevelParams {
            depth: 64,
            lazy: 2,
            hash_bits: 22,
        },
    }
}

#[inline(always)]
fn read_u32(buf: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]])
}

#[inline(always)]
fn hash4(v: u32, bits: u32) -> usize {
    (v.wrapping_mul(0x9E37_79B1) >> (32 - bits)) as usize
}

#[inline(always)]
const fn bit_len(d: usize) -> u32 {
    usize::BITS - d.leading_zeros()
}

#[inline(always)]
fn match_score(ml: usize, d: usize) -> isize {
    (ml as isize) * 4 - bit_len(d) as isize
}

#[inline(always)]
const fn min_len_for_dist(d: usize) -> usize {
    if d <= 1 << 16 {
        MIN_MATCH
    } else if d <= 1 << 20 {
        MIN_MATCH + 1
    } else {
        MIN_MATCH + 2
    }
}

/// One `LZ77` sequence: `lit_len` literals, then a copy of `match_len` bytes from `dist` bytes
/// back. Literals after the last sequence are implied by the input length.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Sequence {
    /// Literal bytes before the match.
    pub lit_len: u32,
    /// Match length. Matches shorter than 4 bytes are stored as literals.
    pub match_len: u32,
    /// Match distance (`>= 1`); `dist < match_len` is a periodic fill.
    pub dist: u32,
}

/// A flattened sequence: a [`Sequence`] plus the round (height) of its match.
#[derive(Clone, Copy, Debug)]
struct Op {
    lit_len: usize,
    match_len: usize,
    dist: usize,
    round: u8,
}

/// Hash-chain lazy `LZ77` parser (no repeat offsets, unbounded height).
fn parse_native(input: &[u8], level: FlatLevel) -> Vec<Sequence> {
    let params = level_params(level);
    let n = input.len();
    let mut seqs = Vec::with_capacity(n / 16);
    if n < MIN_MATCH {
        return seqs;
    }
    let bits = params.hash_bits;
    let mut head = vec![0u32; 1 << bits];
    let mut prev = vec![0u32; n];
    let insert = |head: &mut [u32], prev: &mut [u32], p: usize| {
        if p + MIN_MATCH <= n {
            let h = hash4(read_u32(input, p), bits);
            prev[p] = head[h];
            head[h] = p as u32 + 1;
        }
    };
    let find = |head: &[u32], prev: &[u32], i: usize| -> Option<(usize, usize)> {
        let max_len = n - i;
        if max_len < MIN_MATCH {
            return None;
        }
        let cur = &input[i..];
        let key = read_u32(cur, 0);
        let mut best: Option<(usize, usize)> = None;
        let mut best_score = isize::MIN;
        let mut cand = head[hash4(key, bits)] as usize;
        let mut steps = params.depth;
        while cand != 0 && steps > 0 {
            let c = cand - 1;
            let d = i - c;
            if d > WINDOW {
                break;
            }
            if read_u32(input, c) == key {
                let ml = common_prefix_len_fast(cur, &input[c..c + max_len]);
                if ml >= min_len_for_dist(d) && match_score(ml, d) > best_score {
                    best_score = match_score(ml, d);
                    best = Some((ml, d));
                    if ml == max_len {
                        break;
                    }
                }
            }
            cand = prev[c] as usize;
            steps -= 1;
        }
        best
    };

    let mut i = 0usize;
    let mut anchor = 0usize;
    while i + MIN_MATCH <= n {
        let Some((mut ml, mut d)) = find(&head, &prev, i) else {
            // Skip faster through long literal runs (incompressible data), like zstd.
            insert(&mut head, &mut prev, i);
            i += 1 + ((i - anchor) >> SEARCH_STRENGTH);
            continue;
        };
        let mut step = 1usize;
        while step <= params.lazy && i + step + MIN_MATCH <= n {
            let j = i + step;
            match find(&head, &prev, j) {
                Some((ml2, d2))
                    if match_score(ml2, d2) > match_score(ml, d) + 4 * step as isize =>
                {
                    for k in i..j {
                        insert(&mut head, &mut prev, k);
                    }
                    (ml, d) = (ml2, d2);
                    i = j;
                    step = 1;
                }
                _ => step += 1,
            }
        }
        seqs.push(Sequence {
            lit_len: (i - anchor) as u32,
            match_len: ml as u32,
            dist: d as u32,
        });
        for k in i..i + ml {
            insert(&mut head, &mut prev, k);
        }
        i += ml;
        anchor = i;
    }
    seqs
}

/// Tracks segment boundaries while the flattener walks the output.
///
/// A boundary is placed as soon as the cursor reaches the target size: inside a literal run
/// exactly at the target, otherwise right after the piece that crossed it. Matches are never
/// split, so every segment starts at a sequence or literal boundary.
struct Segmenter {
    seg_size: usize,
    seg_start: usize,
    target: usize,
    cur: usize,
    bounds: Vec<usize>,
}

impl Segmenter {
    fn literals(&mut self, mut k: usize) {
        while k > 0 && self.cur + k >= self.target {
            k -= self.target - self.cur;
            self.cur = self.target;
            self.cut();
        }
        self.cur += k;
    }

    fn piece(&mut self, len: usize) {
        self.cur += len;
        if self.cur >= self.target {
            self.cut();
        }
    }

    fn cut(&mut self) {
        self.bounds.push(self.cur);
        self.seg_start = self.cur;
        self.target = self.cur + self.seg_size;
    }
}

/// Rewrites `seqs` so that every match fits in `max_height` parallel decode rounds.
///
/// Each output byte gets a height: literals are `0`; a match piece gets round
/// `max(1, max over its source bytes of h(q) + [q is in an earlier segment])`. A source byte in
/// the same segment adds nothing because the decoder runs a segment's matches of one round in
/// order on one thread; only references that cross a segment boundary need another round.
/// When a cross-segment source byte is too high, the piece is redirected to the source of the
/// piece that produced that byte (identical bytes, one level lower): encode-time chain
/// flattening. A match may therefore be split into several pieces; pieces shorter than
/// [`MIN_MATCH`] become literals.
fn flatten(
    input: &[u8],
    seqs: &[Sequence],
    max_height: u8,
    seg_size: usize,
) -> Result<(Vec<Op>, Vec<usize>)> {
    let n = input.len();
    let mut height = vec![0u8; n];
    let mut from = vec![0u32; n];
    let mut ops: Vec<Op> = Vec::with_capacity(seqs.len() + seqs.len() / 4);
    let mut seg = Segmenter {
        seg_size,
        seg_start: 0,
        target: seg_size,
        cur: 0,
        bounds: Vec::with_capacity(n / seg_size + 2),
    };
    let mut pending_lits = 0usize;
    let mut o = 0usize;
    for s in seqs {
        let (ll, ml, d) = (s.lit_len as usize, s.match_len as usize, s.dist as usize);
        lz_ensure!(
            d >= 1 && o + ll + ml <= n && d <= o + ll,
            "FLZ2 invalid input sequence"
        );
        pending_lits += ll;
        seg.literals(ll);
        o += ll;
        let end = o + ml;
        if ml < MIN_MATCH || d > WINDOW {
            // Not representable (e.g. zstd's 3-byte matches): keep the bytes as literals.
            pending_lits += ml;
            seg.literals(ml);
            o = end;
            continue;
        }
        let mut p = o;
        while p < end {
            let seg_start = seg.seg_start;
            // Map this output byte to its original source, then descend while too high.
            let mut src = p - d;
            while src < seg_start && height[src] >= max_height {
                src -= from[src] as usize;
            }
            // Extend the piece while bytes match and source bytes fit in `max_height` rounds.
            let mut len = 0usize;
            let mut round = 1u8;
            while p + len < end && input[src + len] == input[p + len] {
                let q = src + len;
                if q < p {
                    let h = height[q];
                    let eff = if q < seg_start {
                        if h >= max_height {
                            break;
                        }
                        h + 1
                    } else {
                        h
                    };
                    round = round.max(eff);
                }
                len += 1;
            }
            if len >= MIN_MATCH && p - src <= WINDOW {
                ops.push(Op {
                    lit_len: pending_lits,
                    match_len: len,
                    dist: p - src,
                    round,
                });
                pending_lits = 0;
                height[p..p + len].fill(round);
                from[p..p + len].fill((p - src) as u32);
                p += len;
                seg.piece(len);
            } else {
                // Too short to be worth a piece: emit one literal and retry at the next byte.
                pending_lits += 1;
                p += 1;
                seg.literals(1);
            }
        }
        o = end;
    }
    seg.literals(n - o);
    Ok((ops, seg.bounds))
}

#[inline(always)]
fn push_len_overflow(rem: usize, extra: &mut Vec<u8>) {
    if rem < 255 {
        extra.push(rem as u8);
    } else {
        extra.push(255);
        extra.extend_from_slice(&(rem as u32).to_le_bytes());
    }
}

#[derive(Default)]
struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    #[inline(always)]
    fn push(&mut self, v: u64, bits: u32) {
        self.acc |= v << self.n;
        self.n += bits;
        while self.n >= 8 {
            self.buf.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }

    fn finish(&mut self) {
        if self.n > 0 {
            self.buf.push(self.acc as u8);
        }
        self.acc = 0;
        self.n = 0;
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.acc = 0;
        self.n = 0;
    }
}

#[derive(Default)]
struct SegStreams {
    literals: Vec<u8>,
    tokens: Vec<u8>,
    ext_ll: Vec<u8>,
    ext_ml: Vec<u8>,
    dcode: Vec<u8>,
    dextra: BitWriter,
    rounds: Vec<u8>,
}

impl SegStreams {
    fn clear(&mut self) {
        self.literals.clear();
        self.tokens.clear();
        self.ext_ll.clear();
        self.ext_ml.clear();
        self.dcode.clear();
        self.dextra.clear();
        self.rounds.clear();
    }

    #[inline(always)]
    fn push(&mut self, ll: usize, m: &Op) {
        let ll4 = if ll < 15 {
            ll as u8
        } else {
            push_len_overflow(ll - 15, &mut self.ext_ll);
            15
        };
        let mlm = m.match_len - MIN_MATCH;
        let ml4 = if mlm < 15 {
            mlm as u8
        } else {
            push_len_overflow(mlm - 15, &mut self.ext_ml);
            15
        };
        self.tokens.push((ll4 << 4) | ml4);
        let code = bit_len(m.dist);
        self.dcode.push(code as u8);
        self.dextra
            .push((m.dist - (1usize << (code - 1))) as u64, code - 1);
        self.rounds.push(m.round);
    }
}

fn encode_stream(data: &[u8], entropy: bool, out: &mut Vec<u8>) -> Result<usize> {
    let start = out.len();
    if entropy && data.len() >= 64 {
        let wire = pivco::compress_bytes(data, pivco::ByteOptions::pha())?;
        if wire.len() < data.len() {
            out.push(MODE_PIVCO);
            out.extend_from_slice(&wire);
            return Ok(out.len() - start);
        }
    }
    out.push(MODE_RAW);
    out.extend_from_slice(data);
    Ok(out.len() - start)
}

/// Accumulates sequences into segments and writes each closed segment's streams.
struct SegWriter<'a> {
    input: &'a [u8],
    bounds: core::slice::Iter<'a, usize>,
    rounds_needed: bool,
    headers: Vec<[u32; SEG_HEADER_WORDS]>,
    payload: Vec<u8>,
    st: SegStreams,
    o: usize,
    seg_start: usize,
    next_bound: usize,
}

impl SegWriter<'_> {
    /// Appends `ll` literals at the cursor, closing segments at their target size. Returns the
    /// number of literals left in the current segment (the next sequence's literal length).
    fn push_literals(&mut self, mut ll: usize) -> Result<usize> {
        while ll > 0 && self.o + ll >= self.next_bound {
            let t = self.next_bound - self.o;
            self.st
                .literals
                .extend_from_slice(&self.input[self.o..self.o + t]);
            self.o += t;
            ll -= t;
            self.close()?;
        }
        self.st
            .literals
            .extend_from_slice(&self.input[self.o..self.o + ll]);
        self.o += ll;
        Ok(ll)
    }

    fn close(&mut self) -> Result<()> {
        let st = &mut self.st;
        let payload = &mut self.payload;
        st.dextra.finish();
        let lit_w = encode_stream(&st.literals, true, payload)?;
        let tok_w = encode_stream(&st.tokens, true, payload)?;
        let ell_w = encode_stream(&st.ext_ll, true, payload)?;
        let eml_w = encode_stream(&st.ext_ml, true, payload)?;
        let dc_w = encode_stream(&st.dcode, true, payload)?;
        let dx_w = encode_stream(&st.dextra.buf, false, payload)?;
        let rounds: &[u8] = if self.rounds_needed { &st.rounds } else { &[] };
        let rd_w = encode_stream(rounds, true, payload)?;
        self.headers.push([
            (self.o - self.seg_start) as u32,
            st.literals.len() as u32,
            st.tokens.len() as u32,
            lit_w as u32,
            tok_w as u32,
            ell_w as u32,
            eml_w as u32,
            dc_w as u32,
            dx_w as u32,
            rd_w as u32,
        ]);
        st.clear();
        self.seg_start = self.o;
        self.next_bound = self.bounds.next().copied().unwrap_or(usize::MAX);
        Ok(())
    }
}

/// Compresses `input` into a flat `FLZ2` stream with the built-in parser.
pub fn compress(input: &[u8], opts: &FlatOptions) -> Result<Vec<u8>> {
    let seqs = parse_native(input, opts.level);
    compress_sequences(input, &seqs, opts)
}

/// Compresses `input` into a flat `FLZ2` stream from an externally produced parse.
///
/// `seqs` may come from any `LZ77` parser (with repeat offsets already resolved to distances).
/// Every match is flattened to `opts.max_height` (see [`FlatOptions::max_height`]); a sequence
/// whose bytes do not match the input simply degrades to literals, so the output always
/// round-trips. `opts.level` is ignored.
pub fn compress_sequences(input: &[u8], seqs: &[Sequence], opts: &FlatOptions) -> Result<Vec<u8>> {
    lz_ensure!(
        (1..=MAX_HEIGHT).contains(&opts.max_height),
        "FLZ2 max_height must be in 1..={MAX_HEIGHT}"
    );
    let n = input.len();
    lz_ensure!(u32::try_from(n).is_ok(), "FLZ2 input must be < 4 GiB");
    let seg_size = opts.segment_size.max(4096);
    let (ops, bounds) = flatten(input, seqs, opts.max_height, seg_size)?;
    let mut bounds_iter = bounds.iter();
    let first_bound = bounds_iter.next().copied().unwrap_or(usize::MAX);
    let mut w = SegWriter {
        input,
        bounds: bounds_iter,
        rounds_needed: opts.max_height > 1,
        headers: Vec::with_capacity(bounds.len() + 1),
        payload: Vec::with_capacity(n / 2 + 64),
        st: SegStreams::default(),
        o: 0,
        seg_start: 0,
        next_bound: first_bound,
    };
    for op in &ops {
        let ll = w.push_literals(op.lit_len)?;
        w.st.push(ll, op);
        w.o += op.match_len;
        if w.o >= w.next_bound {
            w.close()?;
        }
    }
    w.push_literals(n - w.o)?;
    if w.o > w.seg_start {
        w.close()?;
    }
    let SegWriter {
        headers, payload, ..
    } = w;

    let mut out =
        Vec::with_capacity(HEADER_LEN + headers.len() * SEG_HEADER_WORDS * 4 + payload.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(n as u64).to_le_bytes());
    out.extend_from_slice(&(headers.len() as u32).to_le_bytes());
    out.extend_from_slice(&[opts.max_height, 0, 0, 0]);
    for h in &headers {
        for w in h {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    out.extend_from_slice(&payload);
    Ok(out)
}

// ============================================================================
// Decoder
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct Segment {
    out_pos: usize,
    out_len: usize,
    lit_len: usize,
    num_seqs: usize,
    wire: [(usize, usize); NUM_STREAMS],
}

struct Parsed<'a> {
    decoded_len: usize,
    max_height: u8,
    segments: Vec<Segment>,
    wire: &'a [u8],
}

fn parse(wire: &[u8]) -> Result<Parsed<'_>> {
    lz_ensure!(wire.len() >= HEADER_LEN, "FLZ2 header truncated");
    lz_ensure!(&wire[..4] == MAGIC, "Not an FLZ2 stream");
    let mut len8 = [0u8; 8];
    len8.copy_from_slice(&wire[4..12]);
    let decoded_len = usize::try_from(u64::from_le_bytes(len8))
        .map_err(|_| lz_err!("FLZ2 length overflows usize"))?;
    let num_segments = read_u32(wire, 12) as usize;
    let max_height = wire[16];
    lz_ensure!(
        (1..=MAX_HEIGHT).contains(&max_height),
        "FLZ2 invalid max_height"
    );
    let table_end = num_segments
        .checked_mul(SEG_HEADER_WORDS * 4)
        .and_then(|t| t.checked_add(HEADER_LEN))
        .ok_or_else(|| lz_err!("FLZ2 segment table overflow"))?;
    lz_ensure!(wire.len() >= table_end, "FLZ2 segment table truncated");

    let mut segments = Vec::with_capacity(num_segments);
    let mut out_pos = 0usize;
    let mut wpos = table_end;
    for s in 0..num_segments {
        let base = HEADER_LEN + s * SEG_HEADER_WORDS * 4;
        let h: [usize; SEG_HEADER_WORDS] =
            core::array::from_fn(|k| read_u32(wire, base + 4 * k) as usize);
        let mut ranges = [(0usize, 0usize); NUM_STREAMS];
        for (k, r) in ranges.iter_mut().enumerate() {
            let len = h[3 + k];
            let end = wpos
                .checked_add(len)
                .ok_or_else(|| lz_err!("FLZ2 payload overflow"))?;
            lz_ensure!(len >= 1 && end <= wire.len(), "FLZ2 payload truncated");
            *r = (wpos, end);
            wpos = end;
        }
        lz_ensure!(h[1] <= h[0], "FLZ2 segment literal count exceeds output");
        segments.push(Segment {
            out_pos,
            out_len: h[0],
            lit_len: h[1],
            num_seqs: h[2],
            wire: ranges,
        });
        out_pos = out_pos
            .checked_add(h[0])
            .ok_or_else(|| lz_err!("FLZ2 length overflow"))?;
    }
    lz_ensure!(out_pos == decoded_len, "FLZ2 segment lengths mismatch");
    Ok(Parsed {
        decoded_len,
        max_height,
        segments,
        wire,
    })
}

/// The 7 decoded streams of one segment (each padded by [`PAD`] bytes) and a reusable entropy
/// decoder.
#[derive(Default)]
struct Streams {
    bufs: [Vec<u8>; NUM_STREAMS],
    lens: [usize; NUM_STREAMS],
    dec: Option<pivco::ByteDecoder>,
}

/// Per-thread decode scratch.
#[derive(Default)]
struct Worker {
    ro: Streams,
    /// Per segment of this worker's group, per round: `(out_pos, dist, len)`.
    lists: Vec<Vec<Vec<(u32, u32, u32)>>>,
}

impl Streams {
    /// Entropy-decodes all streams of `seg` into this worker's buffers.
    fn load(&mut self, seg: &Segment, wire: &[u8], max_height: u8) -> Result<()> {
        let dec = self.dec.get_or_insert_with(pivco::ByteDecoder::new);
        for k in 0..NUM_STREAMS {
            let src = &wire[seg.wire[k].0..seg.wire[k].1];
            let (&mode, body) = src
                .split_first()
                .ok_or_else(|| lz_err!("FLZ2 empty stream"))?;
            let n = match mode {
                MODE_RAW => body.len(),
                MODE_PIVCO => pivco::decompressed_len(body)?,
                _ => return Err(lz_err!("FLZ2 unknown stream mode {mode}")),
            };
            lz_ensure!(
                n <= seg.out_len + 5 * seg.num_seqs + 64,
                "FLZ2 stream too long"
            );
            let buf = &mut self.bufs[k];
            if buf.len() < n + PAD {
                buf.resize(n + PAD, 0);
            }
            if mode == MODE_RAW {
                buf[..n].copy_from_slice(body);
            } else {
                let w = dec.decompress_into(body, &mut buf[..n])?;
                lz_ensure!(w == n, "FLZ2 entropy stream length mismatch");
            }
            self.lens[k] = n;
        }
        let n = seg.num_seqs;
        let l = &self.lens;
        lz_ensure!(
            l[0] == seg.lit_len
                && l[1] == n
                && l[4] == n
                && (l[6] == n || (l[6] == 0 && max_height == 1)),
            "FLZ2 sequence stream length mismatch"
        );
        Ok(())
    }
}

#[inline(always)]
fn read_len_overflow(extra: &[u8], pos: &mut usize) -> Result<usize> {
    let p = *pos;
    lz_ensure!(p < extra.len(), "FLZ2 truncated length overflow");
    let b = extra[p];
    if b < 255 {
        *pos = p + 1;
        Ok(usize::from(b))
    } else {
        lz_ensure!(p + 5 <= extra.len(), "FLZ2 truncated length overflow");
        *pos = p + 5;
        Ok(read_u32(extra, p + 1) as usize)
    }
}

/// Walks the sequences of the segment loaded in `w`, calling `emit(lit_pos, ll, out_pos, ml, d,
/// round)` for each after validating every bound, then `emit` once more for the trailing
/// literals with `ml = 0`.
#[inline(always)]
fn for_each_seq<F>(w: &Streams, seg: &Segment, max_height: u8, mut emit: F) -> Result<()>
where
    F: FnMut(usize, usize, usize, usize, usize, u8),
{
    let n = seg.num_seqs;
    let toks = &w.bufs[1][..n];
    let ext_ll = &w.bufs[2][..w.lens[2]];
    let ext_ml = &w.bufs[3][..w.lens[3]];
    let dcode = &w.bufs[4][..n];
    let dx = &w.bufs[5];
    let dx_len = w.lens[5];
    let has_rounds = w.lens[6] != 0;
    let rounds = &w.bufs[6];
    let seg_end = seg.out_pos + seg.out_len;
    let mut o = seg.out_pos;
    let mut lc = 0usize;
    let mut ell = 0usize;
    let mut eml = 0usize;
    let mut bitpos = 0usize;
    for k in 0..n {
        let t = toks[k];
        let mut ll = usize::from(t >> 4);
        if ll == 15 {
            ll += read_len_overflow(ext_ll, &mut ell)?;
        }
        let mut ml = usize::from(t & 15) + MIN_MATCH;
        if ml == 15 + MIN_MATCH {
            ml += read_len_overflow(ext_ml, &mut eml)?;
        }
        let code = u32::from(dcode[k]).wrapping_sub(1);
        let byte = bitpos >> 3;
        lz_ensure!(code < 25 && byte <= dx_len, "FLZ2 invalid distance");
        let mut b8 = [0u8; 8];
        b8.copy_from_slice(&dx[byte..byte + 8]);
        let extra = (u64::from_le_bytes(b8) >> (bitpos & 7)) & ((1u64 << code) - 1);
        bitpos += code as usize;
        let d = (1usize << code) + extra as usize;
        let r = if has_rounds { rounds[k] } else { 1 };
        lz_ensure!(
            lc + ll <= seg.lit_len
                && o + ll + ml <= seg_end
                && d <= o + ll
                && r >= 1
                && r <= max_height,
            "FLZ2 sequence out of bounds"
        );
        emit(lc, ll, o, ml, d, r);
        lc += ll;
        o += ll + ml;
    }
    lz_ensure!(bitpos.div_ceil(8) <= dx_len, "FLZ2 truncated distance bits");
    let tail = seg.lit_len - lc;
    lz_ensure!(o + tail == seg_end, "FLZ2 segment length mismatch");
    emit(lc, tail, o, 0, 0, 0);
    Ok(())
}

/// Copies exactly `len` bytes between non-overlapping regions, without touching any byte
/// outside `[dst, dst + len)`.
///
/// # Safety
/// `src..src + len` must be readable, `dst..dst + len` writable, and the ranges disjoint.
#[inline(always)]
unsafe fn copy_exact(dst: *mut u8, src: *const u8, len: usize) {
    unsafe {
        if len >= 32 {
            let mut k = 0usize;
            while k + 32 <= len {
                let a = src.add(k).cast::<u128>().read_unaligned();
                let b = src.add(k + 16).cast::<u128>().read_unaligned();
                dst.add(k).cast::<u128>().write_unaligned(a);
                dst.add(k + 16).cast::<u128>().write_unaligned(b);
                k += 32;
            }
            if k < len {
                let a = src.add(len - 32).cast::<u128>().read_unaligned();
                let b = src.add(len - 16).cast::<u128>().read_unaligned();
                dst.add(len - 32).cast::<u128>().write_unaligned(a);
                dst.add(len - 16).cast::<u128>().write_unaligned(b);
            }
        } else if len >= 16 {
            let a = src.cast::<u128>().read_unaligned();
            let b = src.add(len - 16).cast::<u128>().read_unaligned();
            dst.cast::<u128>().write_unaligned(a);
            dst.add(len - 16).cast::<u128>().write_unaligned(b);
        } else if len >= 8 {
            let a = src.cast::<u64>().read_unaligned();
            let b = src.add(len - 8).cast::<u64>().read_unaligned();
            dst.cast::<u64>().write_unaligned(a);
            dst.add(len - 8).cast::<u64>().write_unaligned(b);
        } else if len >= 4 {
            let a = src.cast::<u32>().read_unaligned();
            let b = src.add(len - 4).cast::<u32>().read_unaligned();
            dst.cast::<u32>().write_unaligned(a);
            dst.add(len - 4).cast::<u32>().write_unaligned(b);
        } else {
            for k in 0..len {
                *dst.add(k) = *src.add(k);
            }
        }
    }
}

/// Executes one match of distance `d` and length `ml` at `dst`, writing exactly `ml` bytes.
///
/// # Safety
/// `dst - d .. dst + ml` must be valid, and no other thread may write `dst - d .. dst` or
/// `dst .. dst + ml` concurrently.
#[inline(always)]
unsafe fn copy_match_exact(dst: *mut u8, d: usize, ml: usize) {
    unsafe {
        let src = dst.sub(d);
        if d >= ml {
            copy_exact(dst, src, ml);
            return;
        }
        // Periodic fill: grow the copied span in multiples of the period.
        let mut k = 0usize;
        while k < ml {
            let span = ((k + d) / d) * d;
            let n = span.min(ml - k);
            copy_exact(dst.add(k), dst.add(k).sub(span), n);
            k += n;
        }
    }
}

#[derive(Clone, Copy)]
struct SharedOut(*mut u8);
// SAFETY: threads only write disjoint ranges per round, separated by barriers (see module docs).
unsafe impl Send for SharedOut {}
// SAFETY: as above.
unsafe impl Sync for SharedOut {}

/// Assigns segments to at most `threads` contiguous groups of roughly equal output size.
fn partition(segments: &[Segment], threads: usize) -> Vec<core::ops::Range<usize>> {
    let total: usize = segments.iter().map(|s| s.out_len).sum();
    let threads = threads.clamp(1, segments.len().max(1));
    let mut groups = Vec::with_capacity(threads);
    let mut start = 0usize;
    let mut acc = 0usize;
    for (i, s) in segments.iter().enumerate() {
        acc += s.out_len;
        let target = total * (groups.len() + 1) / threads;
        if acc >= target && groups.len() + 1 < threads {
            groups.push(start..i + 1);
            start = i + 1;
        }
    }
    groups.push(start..segments.len());
    groups
}

/// Reusable flat-stream decoder (keeps per-thread scratch buffers between calls).
#[derive(Default)]
pub struct FlatDecoder {
    workers: Vec<Worker>,
}

impl FlatDecoder {
    /// Creates a decoder with no scratch allocated yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Decompresses `wire` into `out` (exactly [`decompressed_len`] bytes) using up to `threads`
    /// threads on this one stream. With `threads <= 1` every byte is bounds-checked and no
    /// `unsafe` aliasing is involved; see the module docs for the multi-threaded caveat.
    pub fn decompress_into(&mut self, wire: &[u8], out: &mut [u8], threads: usize) -> Result<()> {
        let p = parse(wire)?;
        lz_ensure!(out.len() == p.decoded_len, "FLZ2 output length mismatch");
        let groups = partition(&p.segments, threads);
        if self.workers.len() < groups.len() {
            self.workers.resize_with(groups.len(), Worker::default);
        }
        if groups.len() <= 1 {
            let w = &mut self.workers[0].ro;
            for seg in &p.segments {
                w.load(seg, p.wire, p.max_height)?;
                let lits = &w.bufs[0];
                for_each_seq(w, seg, p.max_height, |lc, ll, o, ml, d, _| {
                    copy_padded_to_out(out, o, lits, lc, ll);
                    if ml != 0 {
                        copy_window_match(out, o + ll, d, ml);
                    }
                })?;
            }
            return Ok(());
        }

        let rounds = usize::from(p.max_height);
        let barrier = Barrier::new(groups.len());
        let shared = SharedOut(out.as_mut_ptr());
        let (p, barrier) = (&p, &barrier);
        thread::scope(|scope| -> Result<()> {
            let handles: Vec<_> = groups
                .iter()
                .zip(self.workers.iter_mut())
                .map(|(g, w)| {
                    let segs = &p.segments[g.clone()];
                    scope.spawn(move || -> Result<()> {
                        let shared = shared;
                        if w.lists.len() < segs.len() {
                            w.lists.resize_with(segs.len(), Vec::new);
                        }
                        let mut err: Option<Error> = None;
                        for (si, seg) in segs.iter().enumerate() {
                            let mut lists = core::mem::take(&mut w.lists[si]);
                            lists.resize_with(rounds + 1, Vec::new);
                            for l in &mut lists {
                                l.clear();
                            }
                            let res = w.ro.load(seg, p.wire, p.max_height).and_then(|()| {
                                let (w_ro, lits) = (&w.ro, &w.ro.bufs[0]);
                                // SAFETY: in round 0 each segment's output range is written only
                                // by the worker that owns the segment, and nothing reads it.
                                let seg_out = unsafe {
                                    core::slice::from_raw_parts_mut(
                                        shared.0.add(seg.out_pos),
                                        seg.out_len,
                                    )
                                };
                                let base = seg.out_pos;
                                for_each_seq(w_ro, seg, p.max_height, |lc, ll, o, ml, d, r| {
                                    copy_padded_to_out(seg_out, o - base, lits, lc, ll);
                                    if ml != 0 {
                                        lists[usize::from(r)].push((
                                            (o + ll) as u32,
                                            d as u32,
                                            ml as u32,
                                        ));
                                    }
                                })
                            });
                            w.lists[si] = lists;
                            if let Err(e) = res {
                                err = Some(e);
                                break;
                            }
                        }
                        for r in 1..=rounds {
                            barrier.wait();
                            if err.is_none() {
                                for lists in &w.lists[..segs.len()] {
                                    for &(o, d, ml) in &lists[r] {
                                        // SAFETY: bounds were checked in `for_each_seq`; a round-r
                                        // match reads only bytes of earlier rounds (complete after
                                        // the barrier), bytes this thread wrote earlier in round r
                                        // in the same segment, or its own periodic fill.
                                        unsafe {
                                            copy_match_exact(
                                                shared.0.add(o as usize),
                                                d as usize,
                                                ml as usize,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        err.map_or(Ok(()), Err)
                    })
                })
                .collect();
            for h in handles {
                h.join().map_err(|_| lz_err!("FLZ2 worker panicked"))??;
            }
            Ok(())
        })
    }
}

/// Decompresses a flat stream on one thread (fully validated).
pub fn decompress(wire: &[u8]) -> Result<Vec<u8>> {
    decompress_parallel(wire, 1)
}

/// Returns the decoded length of a flat stream.
pub fn decompressed_len(wire: &[u8]) -> Result<usize> {
    Ok(parse(wire)?.decoded_len)
}

/// Decompresses a flat stream using up to `threads` threads on this one stream.
pub fn decompress_parallel(wire: &[u8], threads: usize) -> Result<Vec<u8>> {
    let len = decompressed_len(wire)?;
    let mut out = vec![0u8; len];
    decompress_into(wire, &mut out, threads)?;
    Ok(out)
}

/// Decompresses a flat stream into `out` (exactly [`decompressed_len`] bytes) using up to
/// `threads` threads. Use [`FlatDecoder`] to reuse scratch buffers across calls.
pub fn decompress_into(wire: &[u8], out: &mut [u8], threads: usize) -> Result<()> {
    FlatDecoder::new().decompress_into(wire, out, threads)
}

/// Returns parse statistics for a flat stream.
pub fn stats(wire: &[u8]) -> Result<FlatStats> {
    let p = parse(wire)?;
    let mut st = FlatStats {
        decoded_len: p.decoded_len,
        num_segments: p.segments.len(),
        max_height: p.max_height,
        ..FlatStats::default()
    };
    for s in &p.segments {
        let w = |k: usize| s.wire[k].1 - s.wire[k].0;
        st.num_seqs += s.num_seqs;
        st.literal_bytes += s.lit_len;
        st.literal_wire += w(0);
        st.length_wire += w(1) + w(2) + w(3);
        st.distance_wire += w(4) + w(5);
        st.round_wire += w(6);
    }
    Ok(st)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corpus() -> Vec<Vec<u8>> {
        let mut text = Vec::new();
        for i in 0..20_000u32 {
            text.extend_from_slice(
                format!("{{\"id\":{i},\"name\":\"user{}\",\"ok\":true}}\n", i % 97).as_bytes(),
            );
        }
        let mut noise = Vec::with_capacity(300_000);
        let mut x = 0x1234_5678u32;
        for _ in 0..300_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            noise.push((x >> 24) as u8);
        }
        let mut runs = Vec::new();
        for i in 0..5_000u32 {
            runs.extend(std::iter::repeat_n((i % 7) as u8, (i % 61) as usize));
            runs.extend_from_slice(b"abcabcabXYZ");
        }
        vec![
            Vec::new(),
            b"a".to_vec(),
            b"abcabcabcabcabcabcabcabcabcabcabc".to_vec(),
            vec![0u8; 1_000_000],
            b"hello world! ".repeat(50_000),
            text,
            noise,
            runs,
        ]
    }

    #[test]
    #[cfg_attr(miri, ignore = "large inputs; see small_roundtrip_threads")]
    fn roundtrip_all_levels_heights_and_threads() -> Result<()> {
        for data in corpus() {
            for level in [FlatLevel::Fast, FlatLevel::Default, FlatLevel::High] {
                for max_height in [1, 2, 4, MAX_HEIGHT] {
                    for seg in [4096, 256 * 1024] {
                        let opts = FlatOptions {
                            level,
                            segment_size: seg,
                            max_height,
                        };
                        let wire = compress(&data, &opts)?;
                        for threads in [1, 2, 3, 8] {
                            assert_eq!(decompress_parallel(&wire, threads)?, data);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Small enough for Miri: exercises the multi-threaded rounds and their `unsafe` copies.
    #[test]
    fn small_roundtrip_threads() -> Result<()> {
        let mut data = b"abcabcabcXYZ-".repeat(400);
        data.extend(std::iter::repeat_n(7u8, 300));
        data.extend_from_slice(&b"abcabcabcXYZ-".repeat(200));
        for max_height in [1, 3] {
            let opts = FlatOptions {
                level: FlatLevel::Fast,
                segment_size: 4096,
                max_height,
            };
            let wire = compress(&data, &opts)?;
            assert_eq!(decompress(&wire)?, data);
            assert_eq!(decompress_parallel(&wire, 3)?, data);
        }
        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore = "large inputs")]
    fn heights_are_bounded() -> Result<()> {
        let data = b"hello world! ".repeat(50_000);
        for max_height in [1, 2, 3] {
            let opts = FlatOptions {
                max_height,
                segment_size: 4096,
                ..FlatOptions::default()
            };
            let wire = compress(&data, &opts)?;
            let p = parse(&wire)?;
            let mut w = Streams::default();
            for seg in &p.segments {
                w.load(seg, p.wire, p.max_height)?;
                for_each_seq(&w, seg, p.max_height, |_, _, _, ml, _, r| {
                    assert!(ml == 0 || (1..=max_height).contains(&r));
                })?;
            }
        }
        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore = "large inputs")]
    fn external_sequences_are_flattened_and_bogus_ones_degrade() -> Result<()> {
        let data = b"abcdefgh-abcdefgh-abcdefgh-ABCDEFGH-abcdefgh".repeat(2_000);
        // A valid parse: copy the previous 9 bytes, with a long chain of repeats.
        let mut seqs = vec![Sequence {
            lit_len: 9,
            match_len: 18,
            dist: 9,
        }];
        seqs.push(Sequence {
            lit_len: 9,
            match_len: (data.len() - 36) as u32,
            dist: 36,
        });
        for max_height in [1, 2, 8] {
            let opts = FlatOptions {
                max_height,
                segment_size: 4096,
                ..FlatOptions::default()
            };
            let wire = compress_sequences(&data, &seqs, &opts)?;
            assert_eq!(decompress(&wire)?, data);
            assert_eq!(decompress_parallel(&wire, 4)?, data);
        }
        // Matches that do not agree with the input become literals instead of corrupting output.
        let bogus = [Sequence {
            lit_len: 3,
            match_len: 50,
            dist: 2,
        }];
        let wire = compress_sequences(&data, &bogus, &FlatOptions::default())?;
        assert_eq!(decompress_parallel(&wire, 3)?, data);
        // Out-of-range sequences are rejected.
        let bad = [Sequence {
            lit_len: 0,
            match_len: 8,
            dist: 1,
        }];
        assert!(compress_sequences(&data, &bad, &FlatOptions::default()).is_err());
        Ok(())
    }

    #[test]
    #[cfg_attr(miri, ignore = "large inputs")]
    fn truncated_input_errors() -> Result<()> {
        let data = b"hello world! ".repeat(10_000);
        let wire = compress(&data, &FlatOptions::default())?;
        for cut in [0, 3, 15, 20, wire.len() / 2, wire.len() - 1] {
            assert!(decompress(&wire[..cut]).is_err());
            assert!(decompress_parallel(&wire[..cut], 4).is_err());
        }
        Ok(())
    }
}
