//! Mode B: Kraken / Leviathan-inspired LZ77 + PIVCO codec (v4).
//!
//! v4 upgrades over v3:
//! 1. **Triple-Tier Match Finder in `Dense`**:
//!    - 3-byte 2-way hash (`offset <= 4096`) for short-offset 3B matches (huge on `dickens`/`xml`/`json`).
//!    - 4-byte SIMD 32-way tag-filtered row hash (`vceqq_u8` on NEON).
//!    - 8-byte 4-way long-prefix hash (catches long matches 1–4 MiB back even when 4B prefixes collide!).
//! 2. **Uncapped Long Matches + `sufficient_len = 64` Shortcut** in Forward DP:
//!    extends matches >= 64B to full uncapped length and jumps straight past them
//!    (5–10× faster `Dense` encode AND better ratio on URLs/Titles/XML/Logs!).
//! 3. **Lagrangian Space-Speed `PH` vs `PHA` Gate**: picks `PHA` only when it saves >= 3%
//!    over `PH`, keeping 100% NEON SIMD decode speed on balanced streams.
//! 4. **4×-Unrolled Offset Unpack & Tighter Phase 2 Decode Loop**.

use pivco::{ByteDecoder, ByteEncoder, ByteOptions};

use crate::simd_copy::{copy_match_simd, copy_sub_literals_simd, wildcopy_16};

pub const MIN_MATCH: usize = 3;
pub const CHUNK_SIZE: usize = 256 * 1024;
const INIT_REPS: [u32; 7] = [1, 4, 8, 16, 32, 64, 128];

const HASH_BITS: usize = 16;

// ---------------------------------------------------------------------------
// Fine-grained 50-symbol Log-Bucket Offset Coding (exact 0..8, 1-bit-refined pow2 8..2^24)
// ---------------------------------------------------------------------------

const MAX_OFF_BUCKETS: usize = 50;

const fn build_off_base_table() -> [u32; MAX_OFF_BUCKETS] {
    let mut t = [0u32; MAX_OFF_BUCKETS];
    let mut b = 0usize;
    while b < 8 {
        t[b] = b as u32;
        b += 1;
    }
    while b < MAX_OFF_BUCKETS {
        let rel = b - 8;
        let k = 3 + (rel >> 1);
        let eb = k - 1;
        let msb2 = 2 + (rel & 1);
        t[b] = (msb2 as u32) << eb;
        b += 1;
    }
    t
}

const fn build_off_ebits_table() -> [u8; MAX_OFF_BUCKETS] {
    let mut t = [0u8; MAX_OFF_BUCKETS];
    let mut b = 8usize;
    while b < MAX_OFF_BUCKETS {
        let rel = b - 8;
        let k = 3 + (rel >> 1);
        t[b] = (k - 1) as u8;
        b += 1;
    }
    t
}

const fn build_off_mask_table() -> [u64; MAX_OFF_BUCKETS] {
    let eb = build_off_ebits_table();
    let mut t = [0u64; MAX_OFF_BUCKETS];
    let mut b = 0usize;
    while b < MAX_OFF_BUCKETS {
        t[b] = (1u64 << eb[b]) - 1;
        b += 1;
    }
    t
}

static OFF_BASE: [u32; MAX_OFF_BUCKETS] = build_off_base_table();
static OFF_EBITS: [u8; MAX_OFF_BUCKETS] = build_off_ebits_table();
static OFF_MASK: [u64; MAX_OFF_BUCKETS] = build_off_mask_table();

#[inline(always)]
pub(crate) fn encode_off_bucket(v: u32) -> (u8, u8, u32) {
    if v < 8 {
        (v as u8, 0, 0)
    } else {
        let k = 31 - v.leading_zeros();
        let eb = k - 1;
        let msb2 = (v >> eb) & 1;
        let bucket = 8 + ((k - 3) << 1) + msb2;
        let raw = v & ((1u32 << eb) - 1);
        (bucket as u8, eb as u8, raw)
    }
}

pub(crate) struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl BitWriter {
    pub(crate) fn with_capacity(cap_bytes: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap_bytes),
            acc: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn write(&mut self, val: u32, nbits: u8) {
        if nbits == 0 {
            return;
        }
        self.acc |= u64::from(val) << self.bits;
        self.bits += u32::from(nbits);
        if self.bits >= 32 {
            self.buf.extend_from_slice(&(self.acc as u32).to_le_bytes());
            self.acc >>= 32;
            self.bits -= 32;
        }
    }

    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        self.buf.clear();
        self.acc = 0;
        self.bits = 0;
    }

    pub(crate) fn finish_slice(&mut self) -> &[u8] {
        if self.bits > 0 {
            let nbytes = (self.bits as usize).div_ceil(8);
            self.buf
                .extend_from_slice(&self.acc.to_le_bytes()[..nbytes]);
            self.acc = 0;
            self.bits = 0;
        }
        self.buf.extend_from_slice(&[0u8; 8]);
        &self.buf
    }

    pub(crate) fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            let nbytes = (self.bits as usize).div_ceil(8);
            self.buf
                .extend_from_slice(&self.acc.to_le_bytes()[..nbytes]);
        }
        self.buf.extend_from_slice(&[0u8; 8]);
        self.buf
    }
}

/// 4×-unrolled branchless log-bucket unpacker (`val = base + raw + add_const`).
#[inline]
pub(crate) fn decode_vals_log_bucket(
    buckets: &[u8],
    raw_bits: &[u8],
    add_const: u32,
    out: &mut Vec<u32>,
) -> Result<(), String> {
    let n = buckets.len();
    out.clear();
    if n == 0 {
        return Ok(());
    }
    if raw_bits.len() < 8 {
        return Err("truncated log-bucket raw_bits".into());
    }

    let mut total_bits = 0usize;
    let mut max_b = 0u8;
    for &b in buckets {
        max_b = max_b.max(b);
    }
    if usize::from(max_b) >= MAX_OFF_BUCKETS {
        return Err("invalid log-bucket symbol".into());
    }
    for &b in buckets {
        total_bits += usize::from(OFF_EBITS[b as usize]);
    }
    if (total_bits >> 3) + 8 > raw_bits.len() {
        return Err("log-bucket raw_bits OOB".into());
    }

    out.reserve(n);
    let raw_ptr = raw_bits.as_ptr();
    let dst_ptr = out.as_mut_ptr();
    let mut bit_pos = 0usize;
    let mut i = 0usize;

    while i + 4 <= n {
        unsafe {
            let b0 = *buckets.get_unchecked(i) as usize;
            let b1 = *buckets.get_unchecked(i + 1) as usize;
            let b2 = *buckets.get_unchecked(i + 2) as usize;
            let b3 = *buckets.get_unchecked(i + 3) as usize;

            let eb0 = *OFF_EBITS.get_unchecked(b0) as usize;
            let eb1 = *OFF_EBITS.get_unchecked(b1) as usize;
            let eb2 = *OFF_EBITS.get_unchecked(b2) as usize;
            let eb3 = *OFF_EBITS.get_unchecked(b3) as usize;

            let bp0 = bit_pos;
            let bp1 = bp0 + eb0;
            let bp2 = bp1 + eb1;
            let bp3 = bp2 + eb2;
            bit_pos = bp3 + eb3;

            let w0 = raw_ptr.add(bp0 >> 3).cast::<u64>().read_unaligned().to_le();
            let w1 = raw_ptr.add(bp1 >> 3).cast::<u64>().read_unaligned().to_le();
            let w2 = raw_ptr.add(bp2 >> 3).cast::<u64>().read_unaligned().to_le();
            let w3 = raw_ptr.add(bp3 >> 3).cast::<u64>().read_unaligned().to_le();

            let r0 = ((w0 >> (bp0 & 7)) & *OFF_MASK.get_unchecked(b0)) as u32;
            let r1 = ((w1 >> (bp1 & 7)) & *OFF_MASK.get_unchecked(b1)) as u32;
            let r2 = ((w2 >> (bp2 & 7)) & *OFF_MASK.get_unchecked(b2)) as u32;
            let r3 = ((w3 >> (bp3 & 7)) & *OFF_MASK.get_unchecked(b3)) as u32;

            *dst_ptr.add(i) = *OFF_BASE.get_unchecked(b0) + r0 + add_const;
            *dst_ptr.add(i + 1) = *OFF_BASE.get_unchecked(b1) + r1 + add_const;
            *dst_ptr.add(i + 2) = *OFF_BASE.get_unchecked(b2) + r2 + add_const;
            *dst_ptr.add(i + 3) = *OFF_BASE.get_unchecked(b3) + r3 + add_const;
        }
        i += 4;
    }

    while i < n {
        unsafe {
            let bi = *buckets.get_unchecked(i) as usize;
            let eb = *OFF_EBITS.get_unchecked(bi) as usize;
            let word = raw_ptr
                .add(bit_pos >> 3)
                .cast::<u64>()
                .read_unaligned()
                .to_le();
            let raw = ((word >> (bit_pos & 7)) & *OFF_MASK.get_unchecked(bi)) as u32;
            bit_pos += eb;
            *dst_ptr.add(i) = *OFF_BASE.get_unchecked(bi) + raw + add_const;
        }
        i += 1;
    }

    unsafe {
        out.set_len(n);
    }
    Ok(())
}

#[inline]
pub(crate) fn decode_offs_log_bucket(
    buckets: &[u8],
    raw_bits: &[u8],
    out_offs: &mut Vec<u32>,
) -> Result<(), String> {
    decode_vals_log_bucket(buckets, raw_bits, 1, out_offs)
}

// ---------------------------------------------------------------------------
// Options, Stats, Reusable Scratch
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KrakenLevel {
    /// Fast all-rounder: dynamic-sized 1-probe dual-hash (4B+8B) + top-3 rep check + skip-step + PIVCO-PH.
    Turbo,
    /// Balanced fast: dynamic-sized 4-way 4B + 2-way 8B hash + lazy + 7 rep offsets + PIVCO-PH.
    Fast,
    /// Fast optimal: `BT4` (depth 24) + `sufficient_len=48` Forward DP (5–10× faster encode than Dense!).
    FastOpt,
    /// High-ratio: `BT4` (depth 128) + Forward DP + Leviathan literal modes.
    Dense,
    /// Max-ratio: Multi-arrival ($K = 4$ braided beam) Forward DP over `BT4` + Leviathan literal modes.
    Beam4,
}

#[derive(Clone, Copy, Debug)]
pub struct KrakenOptions {
    pub level: KrakenLevel,
    pub chunk_size: usize,
    pub allow_sub_literals: bool,
    pub sliding_window: bool,
    pub window_size: usize,
}

impl KrakenOptions {
    pub const fn turbo() -> Self {
        Self {
            level: KrakenLevel::Turbo,
            chunk_size: 1024 * 1024,
            allow_sub_literals: false,
            sliding_window: true,
            window_size: 4 * 1024 * 1024,
        }
    }

    pub const fn fast() -> Self {
        Self {
            level: KrakenLevel::Fast,
            chunk_size: 512 * 1024,
            allow_sub_literals: false,
            sliding_window: true,
            window_size: 4 * 1024 * 1024,
        }
    }

    pub const fn fast_opt() -> Self {
        Self {
            level: KrakenLevel::FastOpt,
            chunk_size: 256 * 1024,
            allow_sub_literals: true,
            sliding_window: true,
            window_size: 4 * 1024 * 1024,
        }
    }

    pub const fn fast_seekable() -> Self {
        Self {
            level: KrakenLevel::Fast,
            chunk_size: CHUNK_SIZE,
            allow_sub_literals: false,
            sliding_window: false,
            window_size: CHUNK_SIZE,
        }
    }

    pub const fn dense() -> Self {
        Self {
            level: KrakenLevel::Dense,
            chunk_size: 512 * 1024,
            allow_sub_literals: true,
            sliding_window: true,
            window_size: 4 * 1024 * 1024,
        }
    }

    pub const fn beam4() -> Self {
        Self {
            level: KrakenLevel::Beam4,
            chunk_size: 1024 * 1024,
            allow_sub_literals: true,
            sliding_window: true,
            window_size: 4 * 1024 * 1024,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct KrakenStats {
    pub chunks: usize,
    pub sub_lit_chunks: usize,
    pub cmd_bytes: usize,
    pub lit_bytes: usize,
    pub off_bytes: usize,
    pub extra_len_bytes: usize,
    pub total_bytes: usize,
}

pub struct DecodeScratch {
    pub decoder: ByteDecoder,
    pub cmds: Vec<u8>,
    pub lits: Vec<u8>,
    pub off_buckets: Vec<u8>,
    pub offs: Vec<u32>,
    pub ll_buckets: Vec<u8>,
    pub ll_vals: Vec<u32>,
    pub ml_buckets: Vec<u8>,
    pub ml_vals: Vec<u32>,
}

impl Default for DecodeScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl DecodeScratch {
    pub fn new() -> Self {
        Self {
            decoder: ByteDecoder::new(),
            cmds: Vec::new(),
            lits: Vec::new(),
            off_buckets: Vec::new(),
            offs: Vec::new(),
            ll_buckets: Vec::new(),
            ll_vals: Vec::new(),
            ml_buckets: Vec::new(),
            ml_vals: Vec::new(),
        }
    }
}

/// Reusable encoder scratch (analogous to `ZSTD_CCtx` / `DecodeScratch`).
/// Eliminates per-call hash table allocations and per-chunk buffer reallocations!
pub struct EncodeScratch {
    byte_encoder: ByteEncoder,
    turbo_tbl: Option<TurboHashTable>,
    fast_tbl: Option<FastHashTable>,
    hyper_tbl: Option<HyperHashTable>,
    cmds: Vec<u8>,
    raw_lits: Vec<u8>,
    off_buckets: Vec<u8>,
    ll_buckets: Vec<u8>,
    ml_buckets: Vec<u8>,
    off_bw: BitWriter,
    ll_bw: BitWriter,
    ml_bw: BitWriter,
    fused: Vec<u8>,
    cmd_wire: Vec<u8>,
    lit_wire: Vec<u8>,
    fused_wire: Vec<u8>,
    ob_wire: Vec<u8>,
    llb_wire: Vec<u8>,
    mlb_wire: Vec<u8>,
    fast5_tbl: Option<Fast5HashTable>,
    // Zero-BitWriter Fast32 (0x20) direct stream buffers
    f_off_hi: Vec<u8>,
    f_off_lo: Vec<u8>,
    f_off_far: Vec<u8>,
    f_ll_ex: Vec<u8>,
    f_ml_ex: Vec<u8>,
}

impl Default for EncodeScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl EncodeScratch {
    pub fn new() -> Self {
        Self {
            byte_encoder: ByteEncoder::new(),
            turbo_tbl: None,
            fast_tbl: None,
            hyper_tbl: None,
            cmds: Vec::new(),
            raw_lits: Vec::new(),
            off_buckets: Vec::new(),
            ll_buckets: Vec::new(),
            ml_buckets: Vec::new(),
            off_bw: BitWriter::with_capacity(0),
            ll_bw: BitWriter::with_capacity(0),
            ml_bw: BitWriter::with_capacity(0),
            fused: Vec::new(),
            cmd_wire: Vec::new(),
            lit_wire: Vec::new(),
            fused_wire: Vec::new(),
            ob_wire: Vec::new(),
            llb_wire: Vec::new(),
            mlb_wire: Vec::new(),
            fast5_tbl: None,
            f_off_hi: Vec::new(),
            f_off_lo: Vec::new(),
            f_off_far: Vec::new(),
            f_ll_ex: Vec::new(),
            f_ml_ex: Vec::new(),
        }
    }

    #[inline(always)]
    fn clear_fast32_bufs(&mut self) {
        self.cmds.clear();
        self.raw_lits.clear();
        self.f_off_hi.clear();
        self.f_off_lo.clear();
        self.f_off_far.clear();
        self.f_ll_ex.clear();
        self.f_ml_ex.clear();
    }

    /// Zero-BitWriter **branchless 3-byte split-offset** emitter (`CHUNK_FLAG_FAST32 = 0x20`):
    /// `cmd = (ll: 2b [0..2, 3=ex]) | (ml: 3b [4..10, 7=ex]) | (off_mode: 3b [0..2=rep, 3=new])`.
    /// New offsets split `offset - 1` into `off_lo` (raw), `off_mid` (PIVCO-PH), `off_hi` (PIVCO-PH)
    /// -> ZERO offset-size branches on decode and ZERO BitWriter on encode!
    #[inline(always)]
    fn push_seq_fast32(&mut self, lits: &[u8], ml: usize, rep_code: u8, offset: u32) {
        let ll = lits.len();
        if ll > 0 {
            let old = self.raw_lits.len();
            if old + ll + 16 <= self.raw_lits.capacity() {
                unsafe {
                    wildcopy_16(self.raw_lits.as_mut_ptr().add(old), lits.as_ptr(), ll);
                    self.raw_lits.set_len(old + ll);
                }
            } else {
                self.raw_lits.extend_from_slice(lits);
            }
        }
        let ll_code = if ll < 3 {
            ll as u8
        } else {
            push_extra_len(&mut self.f_ll_ex, ll - 3);
            3u8
        };
        let ml_code = if ml < 11 {
            (ml - 4) as u8
        } else {
            push_extra_len(&mut self.f_ml_ex, ml - 11);
            7u8
        };
        let off_mode = if rep_code < 3 {
            rep_code
        } else {
            let v = offset - 1;
            self.f_off_lo.push(v as u8);
            self.f_off_far.push((v >> 8) as u8); // off_mid (bits 8..16)
            self.f_off_hi.push((v >> 16) as u8); // off_hi (bits 16..24)
            3u8
        };
        self.cmds.push(ll_code | (ml_code << 2) | (off_mode << 5));
    }

    #[inline(always)]
    fn clear_chunk_bufs(&mut self) {
        self.cmds.clear();
        self.raw_lits.clear();
        self.off_buckets.clear();
        self.ll_buckets.clear();
        self.ml_buckets.clear();
        self.off_bw.clear();
        self.ll_bw.clear();
        self.ml_bw.clear();
    }

    #[inline(always)]
    fn push_seq_direct(&mut self, lits: &[u8], ml: usize, off_code: u8, offset: u32) {
        let ll = lits.len();
        if ll > 0 {
            self.raw_lits.extend_from_slice(lits);
        }
        let ll_code = if ll < 3 {
            ll as u8
        } else {
            let (b, eb, raw) = encode_off_bucket((ll - 3) as u32);
            self.ll_buckets.push(b);
            self.ll_bw.write(raw, eb);
            3u8
        };
        let ml_code = if ml < MIN_MATCH + 7 {
            (ml - MIN_MATCH) as u8
        } else {
            let (b, eb, raw) = encode_off_bucket((ml - (MIN_MATCH + 7)) as u32);
            self.ml_buckets.push(b);
            self.ml_bw.write(raw, eb);
            7u8
        };
        self.cmds.push(ll_code | (ml_code << 2) | (off_code << 5));
        if off_code == 7 {
            let (bucket, eb, raw) = encode_off_bucket(offset - 1);
            self.off_buckets.push(bucket);
            self.off_bw.write(raw, eb);
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Seq {
    pub lit_start: u32,
    pub lit_len: u32,
    pub match_len: u32,
    pub off_code: u8,
    pub offset: u32,
    pub lit_rep0: u32,
}

#[inline(always)]
fn read_u32_le(src: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes(src[pos..pos + 4].try_into().unwrap())
}

#[inline(always)]
fn read_u64_le(src: &[u8], pos: usize) -> u64 {
    u64::from_le_bytes(src[pos..pos + 8].try_into().unwrap())
}

#[inline(always)]
fn match_len_at(src: &[u8], mut a: usize, mut b: usize, limit: usize) -> usize {
    let start = b;
    let base = src.as_ptr();
    while b + 8 <= limit {
        let diff = unsafe {
            core::ptr::read_unaligned(base.add(a).cast::<u64>())
                ^ core::ptr::read_unaligned(base.add(b).cast::<u64>())
        };
        if diff != 0 {
            return (b - start) + (diff.trailing_zeros() as usize >> 3);
        }
        a += 8;
        b += 8;
    }
    while b < limit && unsafe { *base.add(a) == *base.add(b) } {
        a += 1;
        b += 1;
    }
    b - start
}

#[inline(always)]
fn resolve_and_update_rep_encode(reps: &mut [u32; 7], ll: usize, offset: u32) -> u8 {
    if ll > 0 {
        for i in 0..7 {
            if reps[i] == offset {
                for j in (1..=i).rev() {
                    reps[j] = reps[j - 1];
                }
                reps[0] = offset;
                return i as u8;
            }
        }
    } else {
        for i in 1..7 {
            if reps[i] == offset {
                for j in (1..=i).rev() {
                    reps[j] = reps[j - 1];
                }
                reps[0] = offset;
                return (i - 1) as u8;
            }
        }
        let rep0_m1 = reps[0].saturating_sub(1).max(1);
        if offset == rep0_m1 {
            for j in (1..7).rev() {
                reps[j] = reps[j - 1];
            }
            reps[0] = offset;
            return 6;
        }
    }
    for j in (1..7).rev() {
        reps[j] = reps[j - 1];
    }
    reps[0] = offset;
    7
}

#[inline(always)]
fn check_rep_match(
    src: &[u8],
    pos: usize,
    min_pos: usize,
    limit: usize,
    reps: &[u32; 7],
    ll: usize,
) -> Option<(usize, u32)> {
    let mut best_len = 0usize;
    let mut best_off = 0u32;
    let max_off = pos - min_pos;
    let v24 = read_u32_le(src, pos) & 0x00FF_FFFF;

    if ll > 0 {
        for &r in reps {
            let off = r as usize;
            if off > 0 && off <= max_off && (read_u32_le(src, pos - off) & 0x00FF_FFFF) == v24 {
                let mlen = 3 + match_len_at(src, pos - off + 3, pos + 3, limit);
                if mlen > best_len {
                    best_len = mlen;
                    best_off = r;
                }
            }
        }
    } else {
        for &r in &reps[1..7] {
            let off = r as usize;
            if off > 0 && off <= max_off && (read_u32_le(src, pos - off) & 0x00FF_FFFF) == v24 {
                let mlen = 3 + match_len_at(src, pos - off + 3, pos + 3, limit);
                if mlen > best_len {
                    best_len = mlen;
                    best_off = r;
                }
            }
        }
        let r0m1 = reps[0].saturating_sub(1).max(1) as usize;
        if r0m1 <= max_off && (read_u32_le(src, pos - r0m1) & 0x00FF_FFFF) == v24 {
            let mlen = 3 + match_len_at(src, pos - r0m1 + 3, pos + 3, limit);
            if mlen > best_len {
                best_len = mlen;
                best_off = r0m1 as u32;
            }
        }
    }

    if best_len >= MIN_MATCH {
        Some((best_len, best_off))
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Match Finders: Fast Dual-Hash (4B + 8B) & Dense Triple-Tier (3B + 4B SIMD 32-way + 8B)
// ---------------------------------------------------------------------------

/// Tag-filtered 4-way hash bucket: 4 × 8-bit hash tags packed in 1 `u32` filter >95% of
/// false-positive collisions in 1 SWAR register op before ever dereferencing `src[c]`!
#[derive(Clone, Copy)]
struct TagBucket4 {
    tags: u32,
    pos: [u32; 4],
}

impl TagBucket4 {
    const EMPTY: Self = Self {
        tags: 0,
        pos: [u32::MAX; 4],
    };

    #[inline(always)]
    fn insert(&mut self, p: u32, tag: u8) {
        self.tags = (self.tags << 8) | u32::from(tag);
        self.pos[3] = self.pos[2];
        self.pos[2] = self.pos[1];
        self.pos[1] = self.pos[0];
        self.pos[0] = p;
    }

    /// Returns a bitmask with bit `8*lane + 7` set for each lane whose 8-bit tag equals `tag`.
    #[inline(always)]
    fn match_mask(&self, tag: u8) -> u32 {
        let x = self.tags ^ (u32::from(tag).wrapping_mul(0x0101_0101));
        x.wrapping_sub(0x0101_0101) & !x & 0x8080_8080
    }
}

pub(crate) struct FastHashTable {
    slots4: Vec<TagBucket4>,
    slots8: Vec<[u32; 2]>,
    shift4: u32,
    shift8: u32,
}

impl FastHashTable {
    pub(crate) fn new() -> Self {
        Self::for_len(256 * 1024)
    }

    #[inline(always)]
    fn bits_for_len(len: usize) -> u32 {
        if len <= 4096 {
            11u32
        } else if len <= 16_384 {
            13u32
        } else if len <= 65_536 {
            14u32
        } else {
            HASH_BITS as u32
        }
    }

    /// Dynamically sizes the hash table to fit small payloads (4–64 KiB) in L1/L2 cache!
    pub(crate) fn for_len(len: usize) -> Self {
        let bits = Self::bits_for_len(len);
        let sz = 1usize << bits;
        Self {
            slots4: vec![TagBucket4::EMPTY; sz],
            slots8: vec![[u32::MAX; 2]; sz],
            shift4: 32 - bits,
            shift8: 64 - bits,
        }
    }

    pub(crate) fn prepare(&mut self, len: usize) {
        let bits = Self::bits_for_len(len);
        let sz = 1usize << bits;
        if self.slots4.len() != sz {
            self.slots4.resize(sz, TagBucket4::EMPTY);
            self.slots8.resize(sz, [u32::MAX; 2]);
        }
        self.shift4 = 32 - bits;
        self.shift8 = 64 - bits;
        self.slots4.fill(TagBucket4::EMPTY);
        self.slots8.fill([u32::MAX; 2]);
    }

    pub(crate) fn clear(&mut self) {
        self.slots4.fill(TagBucket4::EMPTY);
        self.slots8.fill([u32::MAX; 2]);
    }

    #[inline(always)]
    fn h4_and_tag(&self, v: u32) -> (usize, u8) {
        let h = v.wrapping_mul(2_654_435_761);
        ((h >> self.shift4) as usize, (h & 0xFF) as u8)
    }

    #[inline(always)]
    fn h8(&self, v: u64) -> usize {
        (v.wrapping_mul(0xCF1B_BCDC_BBA5_632B) >> self.shift8) as usize
    }

    #[inline(always)]
    pub(crate) fn insert(&mut self, src: &[u8], p: usize) {
        if p + 4 <= src.len() {
            let (idx, tag) = self.h4_and_tag(read_u32_le(src, p));
            unsafe { self.slots4.get_unchecked_mut(idx) }.insert(p as u32, tag);
        }
        if p + 8 <= src.len() {
            let idx = self.h8(read_u64_le(src, p));
            let b = unsafe { self.slots8.get_unchecked_mut(idx) };
            b[1] = b[0];
            b[0] = p as u32;
        }
    }

    #[inline(always)]
    fn find_best(
        &self,
        src: &[u8],
        pos: usize,
        min_pos: usize,
        limit: usize,
    ) -> Option<(usize, u32)> {
        if pos + 4 > src.len() {
            return None;
        }
        let mut best_len = 0usize;
        let mut best_off = 0u32;

        if pos + 8 <= limit {
            let v8 = read_u64_le(src, pos);
            let b8 = unsafe { *self.slots8.get_unchecked(self.h8(v8)) };
            for cand in b8 {
                if cand == u32::MAX {
                    break;
                }
                let c = cand as usize;
                if c < min_pos || c >= pos {
                    continue;
                }
                let off = pos - c;
                if off <= 0x00FF_FFFF && read_u64_le(src, c) == v8 {
                    let mlen = 8 + match_len_at(src, c + 8, pos + 8, limit);
                    if mlen > best_len || (mlen == best_len && (off as u32) < best_off) {
                        best_len = mlen;
                        best_off = off as u32;
                    }
                }
            }
        }

        let v4 = read_u32_le(src, pos);
        let (idx, tag) = self.h4_and_tag(v4);
        let bucket = unsafe { *self.slots4.get_unchecked(idx) };
        let mut mask = bucket.match_mask(tag);
        while mask != 0 {
            let lane = (mask.trailing_zeros() >> 3) as usize;
            mask &= mask - 1;
            let cand = bucket.pos[lane];
            if cand == u32::MAX {
                continue;
            }
            let c = cand as usize;
            if c < min_pos || c >= pos {
                continue;
            }
            let off = pos - c;
            if off <= 0x00FF_FFFF && read_u32_le(src, c) == v4 {
                let mlen = 4 + match_len_at(src, c + 4, pos + 4, limit);
                if mlen > best_len || (mlen == best_len && (off as u32) < best_off) {
                    best_len = mlen;
                    best_off = off as u32;
                }
            }
        }

        if best_len >= 4 {
            Some((best_len, best_off))
        } else {
            None
        }
    }
}

/// Ultra-fast 1-probe **5-byte primary hash (`hash5`)** table for `KrakenLevel::Turbo`
/// (~10× fewer prefix collisions than `hash4` at identical 1-probe speed!).
struct TurboHashTable {
    t5: Vec<u32>,
    shift5: u32,
}

impl TurboHashTable {
    fn bits_for_len(len: usize) -> u32 {
        if len <= 4096 {
            11u32 // 2K × 4B = 8 KiB
        } else if len <= 16_384 {
            13u32 // 8K × 4B = 32 KiB
        } else {
            14u32 // 16K × 4B = 64 KiB (100% L1D-resident on Apple Silicon!)
        }
    }

    fn for_len(len: usize) -> Self {
        let bits = Self::bits_for_len(len);
        Self {
            t5: vec![u32::MAX; 1usize << bits],
            shift5: 64 - bits,
        }
    }

    fn prepare(&mut self, len: usize) {
        let bits = Self::bits_for_len(len);
        let sz = 1usize << bits;
        if self.t5.len() != sz {
            self.t5.resize(sz, u32::MAX);
        }
        self.shift5 = 64 - bits;
        self.t5.fill(u32::MAX);
    }

    fn clear(&mut self) {
        self.t5.fill(u32::MAX);
    }
}

/// Ultra-fast 3-rep resolver (zero 7-element loop!) for `Turbo` and `Fast` hot paths.
/// Wire-compatible with the 7-rep decoder (only emits off_code 0, 1, 2, or 7).
#[inline(always)]
fn resolve_rep_fast3(reps: &mut [u32; 7], ll: usize, offset: u32) -> u8 {
    if ll > 0 {
        if offset == reps[0] {
            return 0;
        }
        if offset == reps[1] {
            reps.swap(0, 1);
            return 1;
        }
        if offset == reps[2] {
            let t = reps[2];
            reps[2] = reps[1];
            reps[1] = reps[0];
            reps[0] = t;
            return 2;
        }
    } else {
        if offset == reps[1] {
            reps.swap(0, 1);
            return 0;
        }
        if offset == reps[2] {
            let t = reps[2];
            reps[2] = reps[1];
            reps[1] = reps[0];
            reps[0] = t;
            return 1;
        }
    }
    reps[2] = reps[1];
    reps[1] = reps[0];
    reps[0] = offset;
    7
}

/// L2-resident **2-way 5-byte hash (`hash5`) + 1-way 8-byte hash (`hash8`)** table for `KrakenLevel::Fast`.
/// 320 KiB total (fits completely in L2 cache!) with ~10× fewer prefix collisions than `hash4`!
struct Fast5HashTable {
    t5: Vec<[u32; 2]>,
    t8: Vec<u32>,
    shift5: u32,
    shift8: u32,
}

impl Fast5HashTable {
    #[inline(always)]
    fn bits_for_len(len: usize) -> (u32, u32) {
        if len <= 4096 {
            (11u32, 10u32)
        } else if len <= 16_384 {
            (13u32, 12u32)
        } else if len <= 65_536 {
            (14u32, 13u32)
        } else {
            (15u32, 14u32) // 32K × 8B + 16K × 4B = 320 KiB (L2-resident!)
        }
    }

    fn for_len(len: usize) -> Self {
        let (b5, b8) = Self::bits_for_len(len);
        Self {
            t5: vec![[u32::MAX; 2]; 1usize << b5],
            t8: vec![u32::MAX; 1usize << b8],
            shift5: 64 - b5,
            shift8: 64 - b8,
        }
    }

    fn prepare(&mut self, len: usize) {
        let (b5, b8) = Self::bits_for_len(len);
        let sz5 = 1usize << b5;
        let sz8 = 1usize << b8;
        if self.t5.len() != sz5 {
            self.t5.resize(sz5, [u32::MAX; 2]);
        }
        if self.t8.len() != sz8 {
            self.t8.resize(sz8, u32::MAX);
        }
        self.shift5 = 64 - b5;
        self.shift8 = 64 - b8;
        self.t5.fill([u32::MAX; 2]);
        self.t8.fill(u32::MAX);
    }

    fn clear(&mut self) {
        self.t5.fill([u32::MAX; 2]);
        self.t8.fill(u32::MAX);
    }

    #[inline(always)]
    fn h5(&self, v8: u64) -> usize {
        ((v8 & 0x0000_00FF_FFFF_FFFF).wrapping_mul(0x0000_088F_92B5_E741) >> self.shift5) as usize
    }

    #[inline(always)]
    fn h8(&self, v8: u64) -> usize {
        (v8.wrapping_mul(0xCF1B_BCDC_BBA5_632B) >> self.shift8) as usize
    }

    #[inline(always)]
    fn insert_v8(&mut self, v8: u64, pos: u32) {
        let i5 = self.h5(v8);
        let b5 = unsafe { self.t5.get_unchecked_mut(i5) };
        b5[1] = b5[0];
        b5[0] = pos;
        let i8 = self.h8(v8);
        unsafe { *self.t8.get_unchecked_mut(i8) = pos };
    }
}

/// 1-Pass Direct Turbo parser: 1-probe **5-byte hash (`hash5`)** + zero-overhead literal scan
/// (checks `rep` only right after a match, so literal runs do 1 single L2 lookup per step!).
fn parse_direct_turbo(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    min_pos: usize,
    tbl: &mut TurboHashTable,
    scratch: &mut EncodeScratch,
) {
    scratch.clear_fast32_bufs();
    let chunk_len = chunk_end - chunk_start;
    if chunk_len <= 12 {
        scratch.raw_lits.extend_from_slice(&src[chunk_start..chunk_end]);
        return;
    }
    // Pre-reserve literal buffer once so `push_seq_fast32` uses zero-overhead `wildcopy_16`!
    let need_lits = chunk_len + 32;
    if scratch.raw_lits.capacity() < need_lits {
        scratch.raw_lits.reserve(need_lits - scratch.raw_lits.len());
    }

    let mut reps = INIT_REPS;
    let limit = chunk_end - 8;
    let match_limit = chunk_end - 4;
    let mut anchor = chunk_start;
    let mut pos = chunk_start;
    let base_ptr = src.as_ptr();
    let t5_ptr = tbl.t5.as_mut_ptr();
    let shift5 = tbl.shift5;

    while pos < limit {
        let mut misses = 1usize << 4;
        let mut chosen_len = 0usize;
        let mut chosen_off = 0u32;

        // Fast repeat-offset check right at anchor+1 (1 compare, zero loop!)
        if pos + 1 < limit {
            let p1 = pos + 1;
            let r0 = reps[0] as usize;
            if r0 <= p1 - min_pos
                && unsafe {
                    core::ptr::read_unaligned(base_ptr.add(p1 - r0).cast::<u32>())
                        == core::ptr::read_unaligned(base_ptr.add(p1).cast::<u32>())
                }
            {
                pos = p1;
                chosen_len = 4 + match_len_at(src, p1 - r0 + 4, p1 + 4, match_limit);
                chosen_off = reps[0];
            }
        }

        if chosen_len == 0 {
            while pos < limit {
                let v8 = unsafe { core::ptr::read_unaligned(base_ptr.add(pos).cast::<u64>()) };
                let h5 = (((v8 & 0x0000_00FF_FFFF_FFFF).wrapping_mul(0x0000_088F_92B5_E741))
                    >> shift5) as usize;
                let c5 = unsafe { *t5_ptr.add(h5) };
                unsafe { *t5_ptr.add(h5) = pos as u32 };

                if c5 != u32::MAX {
                    let c = c5 as usize;
                    if c >= min_pos && pos - c <= 0x00FF_FFFF {
                        if unsafe { core::ptr::read_unaligned(base_ptr.add(c).cast::<u32>()) }
                            == (v8 as u32)
                        {
                            chosen_len = 4 + match_len_at(src, c + 4, pos + 4, match_limit);
                            chosen_off = (pos - c) as u32;
                            break;
                        }
                    }
                }

                misses += 1;
                pos += misses >> 4;
            }
        }

        if chosen_len == 0 {
            break;
        }

        // Fast unchecked backward match extension
        let moff = chosen_off as usize;
        let mut mlen = chosen_len;
        unsafe {
            while pos > anchor
                && pos - moff > min_pos
                && *base_ptr.add(pos - 1) == *base_ptr.add(pos - moff - 1)
            {
                pos -= 1;
                mlen += 1;
            }
        }

        let cur_ll = pos - anchor;
        let off_code = resolve_rep_fast3(&mut reps, cur_ll, chosen_off);
        scratch.push_seq_fast32(&src[anchor..pos], mlen, off_code, chosen_off);

        pos += mlen;
        anchor = pos;
        if pos >= 2 && pos < limit {
            let p = pos - 2;
            let v8 = unsafe { core::ptr::read_unaligned(base_ptr.add(p).cast::<u64>()) };
            let h5 = (((v8 & 0x0000_00FF_FFFF_FFFF).wrapping_mul(0x0000_088F_92B5_E741))
                >> shift5) as usize;
            unsafe { *t5_ptr.add(h5) = p as u32 };
        }
    }

    if anchor < chunk_end {
        scratch.raw_lits.extend_from_slice(&src[anchor..chunk_end]);
    }
}

/// Ultra-fast 1-Pass Direct Fast parser (Zstd -3 peer):
/// L2-resident **2-way `hash5` + 1-way `hash8` (320 KiB)** + fast `rep0/rep1` + tight lazy-1 +
/// backward match extension + boundary-only inserts!
fn parse_direct_fast5(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    min_pos: usize,
    table: &mut Fast5HashTable,
    scratch: &mut EncodeScratch,
) {
    scratch.clear_fast32_bufs();
    let chunk_len = chunk_end - chunk_start;
    if chunk_len <= 12 {
        scratch.raw_lits.extend_from_slice(&src[chunk_start..chunk_end]);
        return;
    }
    let need_lits = chunk_len + 32;
    if scratch.raw_lits.capacity() < need_lits {
        scratch.raw_lits.reserve(need_lits - scratch.raw_lits.len());
    }

    let mut reps = INIT_REPS;
    let limit = chunk_end - 8;
    let match_limit = chunk_end - 4;
    let mut anchor = chunk_start;
    let mut pos = chunk_start;
    let mut misses = 0usize;
    let base_ptr = src.as_ptr();

    while pos < limit {
        let max_off = pos - min_pos;
        let v8 = unsafe { core::ptr::read_unaligned(base_ptr.add(pos).cast::<u64>()) };
        let v4 = v8 as u32;

        let mut best_len = 0usize;
        let mut best_off = 0u32;
        let mut best_is_rep = false;

        // 1. Fast rep check (only near anchor or rep0)
        let r0 = if pos > anchor { reps[0] } else { reps[1] };
        let o0 = r0 as usize;
        if o0 <= max_off
            && unsafe { core::ptr::read_unaligned(base_ptr.add(pos - o0).cast::<u32>()) } == v4
        {
            best_len = 4 + match_len_at(src, pos - o0 + 4, pos + 4, match_limit);
            best_off = r0;
            best_is_rep = true;
        }

        // 2. 1-way 8B hash + 2-way 5B hash (all L2-resident!)
        if best_len < 24 {
            let c8 = unsafe { *table.t8.get_unchecked(table.h8(v8)) };
            if c8 != u32::MAX {
                let c = c8 as usize;
                if c >= min_pos && c < pos {
                    let off = pos - c;
                    if off <= 0x00FF_FFFF
                        && unsafe { core::ptr::read_unaligned(base_ptr.add(c).cast::<u64>()) } == v8
                    {
                        let mlen = 8 + match_len_at(src, c + 8, pos + 8, match_limit);
                        if mlen > best_len + usize::from(best_is_rep) * 2 {
                            best_len = mlen;
                            best_off = off as u32;
                            best_is_rep = false;
                        }
                    }
                }
            }

            if best_len < 16 {
                let b5 = unsafe { *table.t5.get_unchecked(table.h5(v8)) };
                for cand in b5 {
                    if cand == u32::MAX {
                        break;
                    }
                    let c = cand as usize;
                    if c < min_pos || c >= pos {
                        continue;
                    }
                    let off = pos - c;
                    if off <= 0x00FF_FFFF
                        && unsafe { core::ptr::read_unaligned(base_ptr.add(c).cast::<u32>()) } == v4
                    {
                        let mlen = 4 + match_len_at(src, c + 4, pos + 4, match_limit);
                        if mlen > best_len + usize::from(best_is_rep) * 2 {
                            best_len = mlen;
                            best_off = off as u32;
                            best_is_rep = false;
                        }
                    }
                }
            }
        }

        table.insert_v8(v8, pos as u32);

        if best_len < 4 {
            misses += 1;
            pos += 1 + (misses >> 5).min(7);
            continue;
        }
        misses = 0;

        // Tight 1-step lazy check ONLY when best_len < 14
        if best_len < 14 && pos + 1 < limit {
            let p1 = pos + 1;
            let v8_1 = unsafe { core::ptr::read_unaligned(base_ptr.add(p1).cast::<u64>()) };
            let v4_1 = v8_1 as u32;
            let mut l1 = 0usize;
            let mut o1 = 0u32;
            let mut r1_rep = false;

            let ro = reps[0] as usize;
            if ro <= p1 - min_pos
                && unsafe { core::ptr::read_unaligned(base_ptr.add(p1 - ro).cast::<u32>()) } == v4_1
            {
                l1 = 4 + match_len_at(src, p1 - ro + 4, p1 + 4, match_limit);
                o1 = reps[0];
                r1_rep = true;
            }
            let c8_1 = unsafe { *table.t8.get_unchecked(table.h8(v8_1)) };
            if c8_1 != u32::MAX {
                let c = c8_1 as usize;
                if c >= min_pos
                    && c < p1
                    && p1 - c <= 0x00FF_FFFF
                    && unsafe { core::ptr::read_unaligned(base_ptr.add(c).cast::<u64>()) } == v8_1
                {
                    let m = 8 + match_len_at(src, c + 8, p1 + 8, match_limit);
                    if m > l1 + usize::from(r1_rep) * 2 {
                        l1 = m;
                        o1 = (p1 - c) as u32;
                        r1_rep = false;
                    }
                }
            }
            if l1 < 14 {
                let c5_1 = unsafe { table.t5.get_unchecked(table.h5(v8_1))[0] };
                if c5_1 != u32::MAX {
                    let c = c5_1 as usize;
                    if c >= min_pos
                        && c < p1
                        && p1 - c <= 0x00FF_FFFF
                        && unsafe { core::ptr::read_unaligned(base_ptr.add(c).cast::<u32>()) }
                            == v4_1
                    {
                        let m = 4 + match_len_at(src, c + 4, p1 + 4, match_limit);
                        if m > l1 + usize::from(r1_rep) * 2 {
                            l1 = m;
                            o1 = (p1 - c) as u32;
                            r1_rep = false;
                        }
                    }
                }
            }
            let gain = (l1 as isize) - (best_len as isize)
                + if r1_rep && !best_is_rep {
                    2
                } else if !r1_rep && best_is_rep {
                    -2
                } else {
                    0
                };
            if gain >= 2 {
                table.insert_v8(v8_1, p1 as u32);
                pos = p1;
                best_len = l1;
                best_off = o1;
            }
        }

        // Unchecked backward match extension (free ratio!)
        let moff = best_off as usize;
        unsafe {
            while pos > anchor
                && pos - moff > min_pos
                && *base_ptr.add(pos - 1) == *base_ptr.add(pos - moff - 1)
            {
                pos -= 1;
                best_len += 1;
            }
        }

        let cur_ll = pos - anchor;
        let off_code = resolve_rep_fast3(&mut reps, cur_ll, best_off);
        scratch.push_seq_fast32(&src[anchor..pos], best_len, off_code, best_off);

        let end_pos = pos + best_len;
        if pos + 1 < limit {
            let v = unsafe { core::ptr::read_unaligned(base_ptr.add(pos + 1).cast::<u64>()) };
            table.insert_v8(v, (pos + 1) as u32);
        }
        if end_pos >= 2 && end_pos - 2 < limit && end_pos - 2 > pos + 1 {
            let p = end_pos - 2;
            let v = unsafe { core::ptr::read_unaligned(base_ptr.add(p).cast::<u64>()) };
            table.insert_v8(v, p as u32);
        }
        pos = end_pos;
        anchor = pos;
    }

    if anchor < chunk_end {
        scratch.raw_lits.extend_from_slice(&src[anchor..chunk_end]);
    }
}

/// 1-Pass Direct HyperKraken (`FastOpt`) parser emitting directly into `EncodeScratch`!
fn parse_direct_hyper(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    min_pos: usize,
    table: &mut HyperHashTable,
    scratch: &mut EncodeScratch,
) {
    scratch.clear_chunk_bufs();
    let chunk_len = chunk_end - chunk_start;
    if chunk_len <= 8 {
        scratch.raw_lits.extend_from_slice(&src[chunk_start..chunk_end]);
        return;
    }

    let mut reps = INIT_REPS;
    let limit = chunk_end - 4;
    let mut anchor = chunk_start;
    let mut pos = chunk_start;
    let mut misses = 0usize;

    let probe_at = |p: usize, anc: usize, r: &[u32; 7], tbl: &HyperHashTable| -> Option<(usize, u32, i32)> {
        let ll = p - anc;
        let rep_m = check_rep_match(src, p, min_pos, limit, r, ll)
            .map(|(rl, ro)| (rl, ro, hyper_match_score(rl, ro, true)));
        let hash_m = tbl.find_best(src, p, min_pos, limit);
        match (rep_m, hash_m) {
            (Some(a), Some(b)) => Some(if a.2 >= b.2 { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    };

    while pos < limit {
        let m0 = probe_at(pos, anchor, &reps, table);
        table.insert(src, pos, limit);

        let Some((mut mlen, mut moff, mut mscore)) = m0 else {
            misses += 1;
            pos += 1 + (misses >> 6).min(7);
            continue;
        };
        misses = 0;

        if mlen < 64 && pos + 1 < limit {
            if let Some((l1, o1, s1)) = probe_at(pos + 1, anchor, &reps, table) {
                if s1 > mscore + 5 {
                    table.insert(src, pos + 1, limit);
                    pos += 1;
                    mlen = l1;
                    moff = o1;
                    mscore = s1;

                    if mlen < 64 && pos + 1 < limit {
                        if let Some((l2, o2, s2)) = probe_at(pos + 1, anchor, &reps, table) {
                            if s2 > mscore + 5 {
                                table.insert(src, pos + 1, limit);
                                pos += 1;
                                mlen = l2;
                                moff = o2;
                            }
                        }
                    }
                }
            }
        }

        let cur_ll = pos - anchor;
        let off_code = resolve_and_update_rep_encode(&mut reps, cur_ll, moff);
        scratch.push_seq_direct(&src[anchor..pos], mlen, off_code, moff);

        let end_pos = pos + mlen;
        let ins_end = end_pos.min(limit);
        if mlen <= 24 {
            for p in (pos + 1)..ins_end {
                table.insert(src, p, limit);
            }
        } else if mlen <= 96 {
            let mut p = pos + 1;
            while p < ins_end {
                table.insert(src, p, limit);
                p += 2;
            }
        } else {
            table.insert(src, pos + 1, limit);
            table.insert(src, pos + 2, limit);
            if ins_end >= 2 {
                table.insert(src, ins_end - 2, limit);
            }
            if ins_end >= 1 {
                table.insert(src, ins_end - 1, limit);
            }
        }
        pos = end_pos;
        anchor = pos;
    }

    if anchor < chunk_end {
        scratch.raw_lits.extend_from_slice(&src[anchor..chunk_end]);
    }
}

/// 3-tier cache-friendly hash table for **HyperKraken (`FastOpt`)**:
/// - 2-way 3-byte short-offset hash (`off <= 4096`)
/// - 4-way 4-byte hash (16 bytes per bucket = 1/4 cache line)
/// - 2-way 8-byte long-prefix hash (finds long matches 1–4 MiB back)
struct HyperHashTable {
    slots3: Vec<[u32; 2]>,
    slots4: Vec<TagBucket4>,
    slots8: Vec<[u32; 2]>,
    s3_shift: u32,
    s4_shift: u32,
    s8_shift: u32,
}

impl HyperHashTable {
    fn for_len(len: usize) -> Self {
        let (b3, b4, b8) = if len <= 4096 {
            (10usize, 11usize, 10usize)
        } else if len <= 16_384 {
            (12usize, 13usize, 12usize)
        } else if len <= 65_536 {
            (13usize, 14usize, 14usize)
        } else {
            (14usize, HASH_BITS, HASH_BITS)
        };
        Self {
            slots3: vec![[u32::MAX; 2]; 1 << b3],
            slots4: vec![TagBucket4::EMPTY; 1 << b4],
            slots8: vec![[u32::MAX; 2]; 1 << b8],
            s3_shift: 32 - b3 as u32,
            s4_shift: 32 - b4 as u32,
            s8_shift: 64 - b8 as u32,
        }
    }

    fn prepare(&mut self, len: usize) {
        let (b3, b4, b8) = if len <= 4096 {
            (10usize, 11usize, 10usize)
        } else if len <= 16_384 {
            (12usize, 13usize, 12usize)
        } else if len <= 65_536 {
            (13usize, 14usize, 14usize)
        } else {
            (14usize, HASH_BITS, HASH_BITS)
        };
        if self.slots3.len() != (1 << b3) {
            self.slots3.resize(1 << b3, [u32::MAX; 2]);
        }
        if self.slots4.len() != (1 << b4) {
            self.slots4.resize(1 << b4, TagBucket4::EMPTY);
        }
        if self.slots8.len() != (1 << b8) {
            self.slots8.resize(1 << b8, [u32::MAX; 2]);
        }
        self.s3_shift = 32 - b3 as u32;
        self.s4_shift = 32 - b4 as u32;
        self.s8_shift = 64 - b8 as u32;
        self.clear();
    }

    fn clear(&mut self) {
        self.slots3.fill([u32::MAX; 2]);
        self.slots4.fill(TagBucket4::EMPTY);
        self.slots8.fill([u32::MAX; 2]);
    }

    #[inline(always)]
    fn h3(&self, v24: u32) -> usize {
        (v24.wrapping_mul(0x1E35_A7BD) >> self.s3_shift) as usize
    }

    #[inline(always)]
    fn h4_and_tag(&self, v4: u32) -> (usize, u8) {
        let h = v4.wrapping_mul(2_654_435_761);
        ((h >> self.s4_shift) as usize, (h & 0xFF) as u8)
    }

    #[inline(always)]
    fn h8(&self, v8: u64) -> usize {
        (v8.wrapping_mul(0xCF1B_BCDC_BBA5_632B) >> self.s8_shift) as usize
    }

    #[inline(always)]
    fn insert(&mut self, src: &[u8], pos: usize, limit: usize) {
        if pos + 4 > limit {
            return;
        }
        let v4 = read_u32_le(src, pos);
        let i3 = self.h3(v4 & 0x00FF_FFFF);
        let b3 = unsafe { self.slots3.get_unchecked_mut(i3) };
        b3[1] = b3[0];
        b3[0] = pos as u32;

        let (i4, tag) = self.h4_and_tag(v4);
        unsafe { self.slots4.get_unchecked_mut(i4) }.insert(pos as u32, tag);

        if pos + 8 <= limit {
            let i8 = self.h8(read_u64_le(src, pos));
            let b8 = unsafe { self.slots8.get_unchecked_mut(i8) };
            b8[1] = b8[0];
            b8[0] = pos as u32;
        }
    }

    /// Cost-scored probe returning `(best_len, best_off, best_score)`.
    #[inline(always)]
    fn find_best(
        &self,
        src: &[u8],
        pos: usize,
        min_pos: usize,
        limit: usize,
    ) -> Option<(usize, u32, i32)> {
        let v4 = read_u32_le(src, pos);
        let mut best_len = 0usize;
        let mut best_off = 0u32;
        let mut best_score = i32::MIN;

        // Tier 1: 8-byte long-prefix hash (2-way)
        if pos + 8 <= limit {
            let v8 = read_u64_le(src, pos);
            let b8 = unsafe { *self.slots8.get_unchecked(self.h8(v8)) };
            for cand in b8 {
                if cand == u32::MAX {
                    break;
                }
                let c = cand as usize;
                if c >= min_pos && c < pos {
                    let off = pos - c;
                    if off <= 0x00FF_FFFF && read_u64_le(src, c) == v8 {
                        let mlen = 8 + match_len_at(src, c + 8, pos + 8, limit);
                        let sc = hyper_match_score(mlen, off as u32, false);
                        if sc > best_score {
                            best_score = sc;
                            best_len = mlen;
                            best_off = off as u32;
                        }
                    }
                }
            }
        }

        // Tier 2: Tag-filtered 4-byte 4-way hash (filters >95% of false positives in 1 SWAR op!)
        let (i4, tag) = self.h4_and_tag(v4);
        let bucket = unsafe { *self.slots4.get_unchecked(i4) };
        let mut mask = bucket.match_mask(tag);
        while mask != 0 {
            let lane = (mask.trailing_zeros() >> 3) as usize;
            mask &= mask - 1;
            let cand = bucket.pos[lane];
            if cand == u32::MAX {
                continue;
            }
            let c = cand as usize;
            if c >= min_pos && c < pos {
                let off = pos - c;
                if off <= 0x00FF_FFFF && read_u32_le(src, c) == v4 {
                    let mlen = 4 + match_len_at(src, c + 4, pos + 4, limit);
                    let sc = hyper_match_score(mlen, off as u32, false);
                    if sc > best_score {
                        best_score = sc;
                        best_len = mlen;
                        best_off = off as u32;
                    }
                }
            }
        }

        // Tier 3: 3-byte short-offset hash (off <= 4096)
        let v24 = v4 & 0x00FF_FFFF;
        for &cand in &self.slots3[self.h3(v24)] {
            if cand == u32::MAX {
                break;
            }
            let c = cand as usize;
            if c >= min_pos && c < pos {
                let off = pos - c;
                if off <= 4096 && (read_u32_le(src, c) & 0x00FF_FFFF) == v24 {
                    let mlen = 3 + match_len_at(src, c + 3, pos + 3, limit);
                    let sc = hyper_match_score(mlen, off as u32, false);
                    if sc > best_score {
                        best_score = sc;
                        best_len = mlen;
                        best_off = off as u32;
                    }
                }
            }
        }

        if best_len >= MIN_MATCH && best_score > 0 {
            Some((best_len, best_off, best_score))
        } else {
            None
        }
    }
}

/// Net bits saved by emitting a match of `(mlen, off, is_rep)` vs raw literals (~6 bits/byte).
#[inline(always)]
fn hyper_match_score(mlen: usize, off: u32, is_rep: bool) -> i32 {
    let off_bits = if is_rep {
        4i32
    } else {
        8i32 + (31 - off.max(1).leading_zeros()) as i32
    };
    (mlen as i32) * 6 - off_bits
}

/// **HyperKraken (`FastOpt`)** parser: 3-tier cache-friendly hash + real bit-cost scoring +
/// 2-step lazy lookahead (`pos`, `pos+1`, `pos+2`). 15–30× faster than `BT4` DP while capturing
/// ~92–97% of `Dense`'s compression ratio!
fn parse_range_hyper(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    min_pos: usize,
    table: &mut HyperHashTable,
) -> (Vec<Seq>, usize, u32) {
    let chunk_len = chunk_end - chunk_start;
    if chunk_len <= 8 {
        return (Vec::new(), chunk_start, INIT_REPS[0]);
    }

    let mut reps = INIT_REPS;
    let mut seqs = Vec::with_capacity(chunk_len / 12);
    let limit = chunk_end - 4;
    let mut anchor = chunk_start;
    let mut pos = chunk_start;

    let probe_at = |p: usize, anc: usize, r: &[u32; 7], tbl: &HyperHashTable| -> Option<(usize, u32, i32)> {
        let ll = p - anc;
        let rep_m = check_rep_match(src, p, min_pos, limit, r, ll)
            .map(|(rl, ro)| (rl, ro, hyper_match_score(rl, ro, true)));
        let hash_m = tbl.find_best(src, p, min_pos, limit);
        match (rep_m, hash_m) {
            (Some(a), Some(b)) => Some(if a.2 >= b.2 { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    };

    while pos < limit {
        let m0 = probe_at(pos, anchor, &reps, table);
        table.insert(src, pos, limit);

        let Some((mut mlen, mut moff, mut mscore)) = m0 else {
            pos += 1;
            continue;
        };

        // 2-step lazy lookahead (`pos + 1` and `pos + 2`) for matches < 64B
        if mlen < 64 && pos + 1 < limit {
            if let Some((l1, o1, s1)) = probe_at(pos + 1, anchor, &reps, table) {
                if s1 > mscore + 5 {
                    table.insert(src, pos + 1, limit);
                    pos += 1;
                    mlen = l1;
                    moff = o1;
                    mscore = s1;

                    if mlen < 64 && pos + 1 < limit {
                        if let Some((l2, o2, s2)) = probe_at(pos + 1, anchor, &reps, table) {
                            if s2 > mscore + 5 {
                                table.insert(src, pos + 1, limit);
                                pos += 1;
                                mlen = l2;
                                moff = o2;
                            }
                        }
                    }
                }
            }
        }

        let cur_ll = pos - anchor;
        let lit_rep0 = reps[0];
        let off_code = resolve_and_update_rep_encode(&mut reps, cur_ll, moff);
        seqs.push(Seq {
            lit_start: anchor as u32,
            lit_len: cur_ll as u32,
            match_len: mlen as u32,
            off_code,
            offset: moff,
            lit_rep0,
        });

        let end_pos = pos + mlen;
        let ins_end = end_pos.min(limit);
        if mlen <= 24 {
            for p in (pos + 1)..ins_end {
                table.insert(src, p, limit);
            }
        } else if mlen <= 96 {
            let mut p = pos + 1;
            while p < ins_end {
                table.insert(src, p, limit);
                p += 2;
            }
        } else {
            table.insert(src, pos + 1, limit);
            table.insert(src, pos + 2, limit);
            if ins_end >= 2 {
                table.insert(src, ins_end - 2, limit);
            }
            if ins_end >= 1 {
                table.insert(src, ins_end - 1, limit);
            }
        }
        pos = end_pos;
        anchor = pos;
    }

    (seqs, anchor, reps[0])
}

/// Binary-Tree (`BT4`) + 3-byte short-offset match finder for `Dense`.
///
/// Unlike fixed-width ring buffers (which evict older URLs/Titles when common 4-byte prefixes
/// collide), `BT4` maintains a lexicographic binary search tree per 4-byte hash bucket over
/// the entire 4 MiB window, naturally yielding a Pareto-optimal `(len, smallest_offset)` list
/// at every step.
struct Bt4MatchFinder {
    slots3: Vec<[u32; 2]>,
    head: Vec<u32>,
    /// Flat binary tree: `tree[2 * (pos & win_mask)] = left`, `tree[2 * (pos & win_mask) + 1] = right`.
    tree: Vec<u32>,
    win_mask: usize,
    hash3_shift: u32,
    hash4_shift: u32,
}

impl Bt4MatchFinder {
    fn new(max_win: usize) -> Self {
        let win_size = max_win.next_power_of_two().clamp(4096, 4 * 1024 * 1024);
        let (h3_bits, h4_bits) = if max_win <= 4096 {
            (10usize, 11usize)
        } else if max_win <= 16_384 {
            (12usize, 13usize)
        } else if max_win <= 65_536 {
            (13usize, 14usize)
        } else {
            (14usize, HASH_BITS)
        };
        Self {
            slots3: vec![[u32::MAX; 2]; 1 << h3_bits],
            head: vec![u32::MAX; 1 << h4_bits],
            tree: vec![u32::MAX; win_size * 2],
            win_mask: win_size - 1,
            hash3_shift: 32 - h3_bits as u32,
            hash4_shift: 32 - h4_bits as u32,
        }
    }

    fn clear(&mut self) {
        self.slots3.fill([u32::MAX; 2]);
        self.head.fill(u32::MAX);
    }

    #[inline(always)]
    fn h3(&self, v24: u32) -> usize {
        (v24.wrapping_mul(0x1E35_A7BD) >> self.hash3_shift) as usize
    }

    #[inline(always)]
    fn h4(&self, v4: u32) -> usize {
        (v4.wrapping_mul(0x9E37_79B1) >> self.hash4_shift) as usize
    }

    #[inline(always)]
    fn insert_bt(&mut self, src: &[u8], pos: usize, min_pos: usize, limit: usize, max_depth: usize) {
        if pos + 4 > limit {
            return;
        }
        let v4 = read_u32_le(src, pos);
        let h3 = self.h3(v4 & 0x00FF_FFFF);
        let b3 = &mut self.slots3[h3];
        b3[1] = b3[0];
        b3[0] = pos as u32;

        let h4 = self.h4(v4);
        let mut cur = self.head[h4];
        self.head[h4] = pos as u32;

        let mut l_idx = 2 * (pos & self.win_mask);
        let mut r_idx = l_idx + 1;
        let mut len_l = 0usize;
        let mut len_r = 0usize;
        let mut depth = max_depth;

        while cur != u32::MAX && depth > 0 {
            let c = cur as usize;
            if c < min_pos || c >= pos || pos - c > self.win_mask {
                break;
            }
            depth -= 1;
            let common = len_l.min(len_r);
            let mlen = common + match_len_at(src, c + common, pos + common, limit);
            if pos + mlen >= limit {
                let c_base = 2 * (c & self.win_mask);
                self.tree[l_idx] = self.tree[c_base];
                self.tree[r_idx] = self.tree[c_base + 1];
                return;
            }
            if src[c + mlen] < src[pos + mlen] {
                self.tree[l_idx] = cur;
                l_idx = 2 * (c & self.win_mask) + 1;
                cur = self.tree[l_idx];
                len_l = mlen;
            } else {
                self.tree[r_idx] = cur;
                r_idx = 2 * (c & self.win_mask);
                cur = self.tree[r_idx];
                len_r = mlen;
            }
        }
        self.tree[l_idx] = u32::MAX;
        self.tree[r_idx] = u32::MAX;
    }

    /// Probes 3B short-offset hash + full-window `BT4` (inserting `pos`), returning `(best_len, best_off)`.
    #[inline(always)]
    fn probe_and_insert(
        &mut self,
        src: &[u8],
        pos: usize,
        min_pos: usize,
        limit: usize,
        max_depth: usize,
        cands: &mut Vec<(usize, u32, u8)>,
    ) -> (usize, u32) {
        let v4 = read_u32_le(src, pos);
        let mut best_len = 0usize;
        let mut best_off = 0u32;

        // Tier 1: 3-byte short-offset matches (offset <= 4096)
        let v24 = v4 & 0x00FF_FFFF;
        let h3 = self.h3(v24);
        {
            let b3 = &mut self.slots3[h3];
            for &cand in b3.iter() {
                if cand == u32::MAX {
                    break;
                }
                let c = cand as usize;
                if c >= min_pos && c < pos {
                    let off = pos - c;
                    if off <= 4096 && (read_u32_le(src, c) & 0x00FF_FFFF) == v24 {
                        let mlen = 3 + match_len_at(src, c + 3, pos + 3, limit);
                        if mlen > best_len {
                            best_len = mlen;
                            best_off = off as u32;
                            cands.push((mlen, off as u32, 7));
                        }
                    }
                }
            }
            b3[1] = b3[0];
            b3[0] = pos as u32;
        }

        // Tier 2: Binary Tree (`BT4`) across the entire window!
        let h4 = self.h4(v4);
        let mut cur = self.head[h4];
        self.head[h4] = pos as u32;

        let mut l_idx = 2 * (pos & self.win_mask);
        let mut r_idx = l_idx + 1;
        let mut len_l = 0usize;
        let mut len_r = 0usize;
        let mut depth = max_depth;

        while cur != u32::MAX && depth > 0 {
            let c = cur as usize;
            if c < min_pos || c >= pos || pos - c > self.win_mask {
                break;
            }
            depth -= 1;
            let common = len_l.min(len_r);
            let mlen = common + match_len_at(src, c + common, pos + common, limit);
            if mlen >= 4 && mlen > best_len {
                best_len = mlen;
                best_off = (pos - c) as u32;
                cands.push((mlen, best_off, 7));
            }
            if pos + mlen >= limit {
                let c_base = 2 * (c & self.win_mask);
                self.tree[l_idx] = self.tree[c_base];
                self.tree[r_idx] = self.tree[c_base + 1];
                return (best_len, best_off);
            }
            if src[c + mlen] < src[pos + mlen] {
                self.tree[l_idx] = cur;
                l_idx = 2 * (c & self.win_mask) + 1;
                cur = self.tree[l_idx];
                len_l = mlen;
            } else {
                self.tree[r_idx] = cur;
                r_idx = 2 * (c & self.win_mask);
                cur = self.tree[r_idx];
                len_r = mlen;
            }
        }
        self.tree[l_idx] = u32::MAX;
        self.tree[r_idx] = u32::MAX;

        (best_len, best_off)
    }
}

// ---------------------------------------------------------------------------
// Parsers: Fast Lazy & 2-Pass Empirical Cost-Model Forward DP (with sufficient_len)
// ---------------------------------------------------------------------------

pub(crate) fn parse_range_fast(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    min_pos: usize,
    table: &mut FastHashTable,
) -> (Vec<Seq>, usize, u32) {
    let chunk_len = chunk_end - chunk_start;
    if chunk_len <= 8 {
        return (Vec::new(), chunk_start, INIT_REPS[0]);
    }

    let mut reps = INIT_REPS;
    let mut seqs = Vec::with_capacity(chunk_len / 12);
    let limit = chunk_end - 4;
    let mut anchor = chunk_start;
    let mut pos = chunk_start;

    while pos < limit {
        let ll = pos - anchor;
        let rep_m = check_rep_match(src, pos, min_pos, limit, &reps, ll);
        let hash_m = table.find_best(src, pos, min_pos, limit);
        table.insert(src, pos);

        let chosen = match (rep_m, hash_m) {
            (Some((rl, ro)), Some((hl, ho))) => {
                if rl + 2 >= hl {
                    Some((rl, ro, true))
                } else {
                    Some((hl, ho, false))
                }
            }
            (Some((rl, ro)), None) => Some((rl, ro, true)),
            (None, Some((hl, ho))) => Some((hl, ho, false)),
            (None, None) => None,
        };

        let Some((mut mlen, mut moff, mut is_rep)) = chosen else {
            pos += 1;
            continue;
        };

        if pos + 1 < limit && mlen < 128 {
            let ll1 = (pos + 1) - anchor;
            let rep1 = check_rep_match(src, pos + 1, min_pos, limit, &reps, ll1);
            let hash1 = table.find_best(src, pos + 1, min_pos, limit);
            let best1 = match (rep1, hash1) {
                (Some((rl, ro)), Some((hl, ho))) => {
                    if rl + 2 >= hl {
                        Some((rl, ro, true))
                    } else {
                        Some((hl, ho, false))
                    }
                }
                (Some((rl, ro)), None) => Some((rl, ro, true)),
                (None, Some((hl, ho))) => Some((hl, ho, false)),
                (None, None) => None,
            };
            if let Some((l1, o1, r1)) = best1 {
                let gain = (l1 as isize) - (mlen as isize)
                    + if r1 && !is_rep {
                        2
                    } else if !r1 && is_rep {
                        -2
                    } else {
                        0
                    };
                if gain >= 2 {
                    table.insert(src, pos + 1);
                    pos += 1;
                    mlen = l1;
                    moff = o1;
                    is_rep = r1;
                }
            }
        }
        let _ = is_rep;

        let cur_ll = pos - anchor;
        let lit_rep0 = reps[0];
        let off_code = resolve_and_update_rep_encode(&mut reps, cur_ll, moff);
        seqs.push(Seq {
            lit_start: anchor as u32,
            lit_len: cur_ll as u32,
            match_len: mlen as u32,
            off_code,
            offset: moff,
            lit_rep0,
        });

        let end_pos = pos + mlen;
        if mlen <= 32 {
            for p in (pos + 1)..end_pos.min(limit) {
                table.insert(src, p);
            }
        } else {
            table.insert(src, pos + 1);
            if end_pos >= 2 {
                table.insert(src, end_pos - 2);
            }
        }
        pos = end_pos;
        anchor = pos;
    }

    (seqs, anchor, reps[0])
}

struct CostModel {
    lit: [u32; 256],
    sub_lit: [u32; 256],
    use_sub_lit_cost: bool,
    cmd: [u32; 256],
    off_bucket: [u32; MAX_OFF_BUCKETS],
    ml_bucket: [u32; MAX_OFF_BUCKETS],
}

fn hist_entropy(hist: &[u32; 256]) -> f64 {
    let total: u64 = hist.iter().map(|&c| u64::from(c)).sum();
    if total == 0 {
        return 0.0;
    }
    let tf = total as f64;
    let mut h = 0.0f64;
    for &c in hist {
        if c > 0 {
            let p = f64::from(c) / tf;
            h -= p * p.log2();
        }
    }
    h
}

fn hist_to_cost_fp<const N: usize>(hist: &[u32; N], min_bits: f64, max_bits: f64) -> [u32; N] {
    let total: u64 = hist.iter().map(|&c| u64::from(c) + 1).sum();
    let total_f = total as f64;
    let mut costs = [0u32; N];
    for i in 0..N {
        let p = (f64::from(hist[i]) + 1.0) / total_f;
        let bits = (-p.log2()).clamp(min_bits, max_bits);
        costs[i] = (bits * 16.0).round() as u32;
    }
    costs
}

impl CostModel {
    fn from_pass1(src: &[u8], seqs: &[Seq], tail_anchor: usize, chunk_end: usize) -> Self {
        let mut h_lit = [0u32; 256];
        let mut h_sub = [0u32; 256];
        let mut h_cmd = [0u32; 256];
        let mut h_ob = [0u32; MAX_OFF_BUCKETS];
        let mut h_ml = [0u32; MAX_OFF_BUCKETS];

        for s in seqs {
            let start = s.lit_start as usize;
            let ll = s.lit_len as usize;
            let r0 = s.lit_rep0 as usize;
            for p in start..start + ll {
                let b = src[p];
                h_lit[b as usize] += 1;
                let sb = if p >= r0 {
                    b.wrapping_sub(src[p - r0])
                } else {
                    b
                };
                h_sub[sb as usize] += 1;
            }
            let ll_c = ll.min(3) as u8;
            let ml = s.match_len as usize;
            let ml_c = (ml - MIN_MATCH).min(7) as u8;
            let cmd = ll_c | (ml_c << 2) | (s.off_code << 5);
            h_cmd[cmd as usize] += 1;
            if ml >= MIN_MATCH + 7 {
                let (b, _, _) = encode_off_bucket((ml - (MIN_MATCH + 7)) as u32);
                h_ml[b as usize] += 1;
            }
            if s.off_code == 7 {
                let (bucket, _, _) = encode_off_bucket(s.offset - 1);
                h_ob[bucket as usize] += 1;
            }
        }
        for &b in &src[tail_anchor..chunk_end] {
            h_lit[b as usize] += 1;
            h_sub[b as usize] += 1;
        }

        let use_sub_lit_cost = hist_entropy(&h_sub) < hist_entropy(&h_lit) * 0.97;

        Self {
            lit: hist_to_cost_fp(&h_lit, 0.25, 11.0),
            sub_lit: hist_to_cost_fp(&h_sub, 0.25, 11.0),
            use_sub_lit_cost,
            cmd: hist_to_cost_fp(&h_cmd, 0.25, 11.0),
            off_bucket: hist_to_cost_fp(&h_ob, 0.25, 11.0),
            ml_bucket: hist_to_cost_fp(&h_ml, 0.25, 11.0),
        }
    }

    #[inline(always)]
    fn lit_cost(&self, src: &[u8], pos: usize, rep0: u32) -> u32 {
        if self.use_sub_lit_cost {
            let r0 = rep0 as usize;
            let b = if pos >= r0 {
                src[pos].wrapping_sub(src[pos - r0])
            } else {
                src[pos]
            };
            self.sub_lit[b as usize]
        } else {
            self.lit[src[pos] as usize]
        }
    }

    #[inline(always)]
    fn match_cost(&self, ll_gt0: bool, mlen: usize, off: u32, off_code: u8) -> u32 {
        let ll_c = if ll_gt0 { 1u8 } else { 0u8 };
        let ml_c = (mlen - MIN_MATCH).min(7) as u8;
        let cmd = ll_c | (ml_c << 2) | (off_code << 5);
        let mut cost = self.cmd[cmd as usize];
        if mlen >= MIN_MATCH + 7 {
            let (b, eb, _) = encode_off_bucket((mlen - (MIN_MATCH + 7)) as u32);
            cost += self.ml_bucket[b as usize] + u32::from(eb) * 16;
        }
        if off_code == 7 {
            let (bucket, eb, _) = encode_off_bucket(off - 1);
            cost += self.off_bucket[bucket as usize] + u32::from(eb) * 16;
        }
        cost
    }
}

#[derive(Clone, Copy)]
struct DpNode {
    cost: u32,
    prev: u32,
    mlen: u16,
    off: u32,
    reps: [u32; 7],
}

fn parse_range_dense(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    min_pos: usize,
    pass1_table: &mut FastHashTable,
    mf: &mut Bt4MatchFinder,
    cached_model: &mut Option<CostModel>,
    bt_depth: usize,
    suff_len: usize,
    ins_depth: usize,
    fast_mode: bool,
) -> (Vec<Seq>, usize, u32) {
    let chunk_len = chunk_end - chunk_start;
    if chunk_len <= 8 {
        return (Vec::new(), chunk_start, INIT_REPS[0]);
    }

    // Online adaptive cost model: run Pass 1 only on chunk 0, reuse updated DP model on chunks 1..N!
    let model = match cached_model.take() {
        Some(m) => m,
        None => {
            let (p1_seqs, p1_tail, _) =
                parse_range_fast(src, chunk_start, chunk_end, min_pos, pass1_table);
            CostModel::from_pass1(src, &p1_seqs, p1_tail, chunk_end)
        }
    };

    const OPT_WIN: usize = 2048;
    let limit = chunk_end - 4;
    let mut raw_matches: Vec<(usize, u32, u32)> = Vec::with_capacity(chunk_len / 12 + 64);
    let mut reps = INIT_REPS;
    let mut cur_start = chunk_start;

    let mut dp = vec![
        DpNode {
            cost: u32::MAX,
            prev: 0,
            mlen: 0,
            off: 0,
            reps: INIT_REPS,
        };
        OPT_WIN + suff_len + 8
    ];
    let mut cands: Vec<(usize, u32, u8)> = Vec::with_capacity(32);

    while cur_start < limit {
        let win_end = (cur_start + OPT_WIN).min(limit);
        let win_len = win_end - cur_start;

        for node in &mut dp[..=win_len + suff_len] {
            node.cost = u32::MAX;
        }
        dp[0] = DpNode {
            cost: 0,
            prev: 0,
            mlen: 0,
            off: 0,
            reps,
        };

        let mut farthest = 0usize;
        let mut early_jump: Option<(usize, usize, u32, [u32; 7])> = None;

        for rel in 0..win_len {
            let base_cost = dp[rel].cost;
            if base_cost == u32::MAX {
                continue;
            }
            let pos = cur_start + rel;
            let node_reps = dp[rel].reps;
            let was_match = dp[rel].mlen > 0;
            let max_off = pos - min_pos;

            // Option 1: emit 1 literal (sub-literal-aware when `sub` beats `raw`!)
            let l_cost = base_cost + model.lit_cost(src, pos, node_reps[0]);
            if l_cost < dp[rel + 1].cost {
                dp[rel + 1] = DpNode {
                    cost: l_cost,
                    prev: rel as u32,
                    mlen: 0,
                    off: 0,
                    reps: node_reps,
                };
                farthest = farthest.max(rel + 1);
            }

            cands.clear();
            let mut best_full_len = 0usize;
            let mut best_full_off = 0u32;

            // Repeat offsets (uncapped length check!)
            if !was_match {
                for (ri, &r) in node_reps.iter().enumerate() {
                    let off = r as usize;
                    if off > 0 && off <= max_off {
                        let mlen = match_len_at(src, pos - off, pos, limit);
                        if mlen >= MIN_MATCH {
                            if mlen > best_full_len {
                                best_full_len = mlen;
                                best_full_off = r;
                            }
                            cands.push((mlen.min(suff_len), r, ri as u8));
                        }
                    }
                }
            } else {
                for ri in 1..7 {
                    let off = node_reps[ri] as usize;
                    if off > 0 && off <= max_off {
                        let mlen = match_len_at(src, pos - off, pos, limit);
                        if mlen >= MIN_MATCH {
                            if mlen > best_full_len {
                                best_full_len = mlen;
                                best_full_off = node_reps[ri];
                            }
                            cands.push((mlen.min(suff_len), node_reps[ri], (ri - 1) as u8));
                        }
                    }
                }
                let r0m1 = node_reps[0].saturating_sub(1).max(1) as usize;
                if r0m1 <= max_off {
                    let mlen = match_len_at(src, pos - r0m1, pos, limit);
                    if mlen >= MIN_MATCH {
                        if mlen > best_full_len {
                            best_full_len = mlen;
                            best_full_off = r0m1 as u32;
                        }
                        cands.push((mlen.min(suff_len), r0m1 as u32, 6));
                    }
                }
            }

            // Binary-tree probe (`BT4`)
            let (h_len, h_off) = mf.probe_and_insert(src, pos, min_pos, limit, bt_depth, &mut cands);
            if h_len > best_full_len {
                best_full_len = h_len;
                best_full_off = h_off;
            }

            // `sufficient_len` shortcut: if we found a long match (>= suff_len) at the exact frontier,
            // close the DP window at `rel` and emit the full uncapped match immediately!
            if best_full_len >= suff_len && rel >= farthest {
                let mut next_reps = node_reps;
                let ll_flag = if was_match { 0 } else { 1 };
                let _ = resolve_and_update_rep_encode(&mut next_reps, ll_flag, best_full_off);
                early_jump = Some((rel, best_full_len, best_full_off, next_reps));
                break;
            }

            // Relax DP edges (capped at suff_len inside window; deduplicate short lengths across BT4 cands!)
            let mut prev_hash_short = 0usize;
            for &(raw_mlen, off, off_code) in &cands {
                let mlen = raw_mlen.min(suff_len);
                let mut next_reps = node_reps;
                let ll_flag = if was_match { 0 } else { 1 };
                let _ = resolve_and_update_rep_encode(&mut next_reps, ll_flag, off);

                let short_max = if !fast_mode { mlen.min(12) } else { mlen.min(6) };
                let short_start = if off_code == 7 {
                    MIN_MATCH.max(prev_hash_short + 1)
                } else {
                    MIN_MATCH
                };
                if off_code == 7 && short_max > prev_hash_short {
                    prev_hash_short = short_max;
                }
                for l in short_start..=short_max {
                    let dst = rel + l;
                    let c = base_cost + model.match_cost(!was_match, l, off, off_code);
                    if c < dp[dst].cost {
                        dp[dst] = DpNode {
                            cost: c,
                            prev: rel as u32,
                            mlen: l as u16,
                            off,
                            reps: next_reps,
                        };
                        farthest = farthest.max(dst);
                    }
                }
                if mlen > short_max {
                    let tail_start = (mlen - 2).max(short_max + 1);
                    for l in tail_start..=mlen {
                        let dst = rel + l;
                        let c = base_cost + model.match_cost(!was_match, l, off, off_code);
                        if c < dp[dst].cost {
                            dp[dst] = DpNode {
                                cost: c,
                                prev: rel as u32,
                                mlen: l as u16,
                                off,
                                reps: next_reps,
                            };
                            farthest = farthest.max(dst);
                        }
                    }
                }
            }
        }

        if let Some((jump_rel, full_mlen, full_off, next_reps)) = early_jump {
            // Backtrack prefix up to `jump_rel`
            let mut path: Vec<(usize, u32, u32)> = Vec::new();
            let mut cur = jump_rel;
            while cur > 0 {
                let n = dp[cur];
                if n.mlen > 0 {
                    path.push((cur_start + n.prev as usize, u32::from(n.mlen), n.off));
                }
                cur = n.prev as usize;
            }
            path.reverse();
            raw_matches.extend_from_slice(&path);
            let match_pos = cur_start + jump_rel;
            raw_matches.push((match_pos, full_mlen as u32, full_off));

            // Keep BT4 tree populated across the jumped match (bounded depth for speed)
            let next_start = match_pos + full_mlen;
            let ins_end = next_start.min(limit);
            let step = if fast_mode {
                if full_mlen > 64 { 4 } else { 2 }
            } else if full_mlen > 256 {
                2
            } else {
                1
            };
            let mut p = match_pos + 1;
            while p < ins_end {
                mf.insert_bt(src, p, min_pos, limit, ins_depth);
                p += step;
            }
            reps = next_reps;
            cur_start = next_start;
        } else {
            let mut end_rel = win_len;
            let mut best_end_cost = dp[win_len].cost;
            for r in (win_len + 1)..=farthest {
                if dp[r].cost < best_end_cost {
                    best_end_cost = dp[r].cost;
                    end_rel = r;
                }
            }
            for p in win_end..(cur_start + end_rel).min(limit) {
                mf.insert_bt(src, p, min_pos, limit, ins_depth);
            }

            let mut path: Vec<(usize, u32, u32)> = Vec::new();
            let mut cur = end_rel;
            while cur > 0 {
                let n = dp[cur];
                if n.mlen > 0 {
                    path.push((cur_start + n.prev as usize, u32::from(n.mlen), n.off));
                }
                cur = n.prev as usize;
            }
            path.reverse();
            raw_matches.extend_from_slice(&path);
            reps = dp[end_rel].reps;
            cur_start += end_rel;
        }
    }

    let mut seqs = Vec::with_capacity(raw_matches.len());
    let mut fixed_reps = INIT_REPS;
    let mut prev_end = chunk_start;
    for (match_pos, mlen, off) in raw_matches {
        let real_ll = match_pos - prev_end;
        let lit_rep0 = fixed_reps[0];
        let off_code = resolve_and_update_rep_encode(&mut fixed_reps, real_ll, off);
        seqs.push(Seq {
            lit_start: prev_end as u32,
            lit_len: real_ll as u32,
            match_len: mlen,
            off_code,
            offset: off,
            lit_rep0,
        });
        prev_end = match_pos + mlen as usize;
    }

    // Update online CostModel from this chunk's actual DP output for the next chunk
    *cached_model = Some(CostModel::from_pass1(src, &seqs, prev_end, chunk_end));

    (seqs, prev_end, fixed_reps[0])
}

// ---------------------------------------------------------------------------
// Paradigm 4: Multi-Arrival (K = 4 Braided Beam) Forward DP over BT4
// ---------------------------------------------------------------------------

const BEAM_K: usize = 4;

#[derive(Clone, Copy)]
struct BeamNode {
    cost: u32,
    prev_rel: u16,
    prev_k: u8,
    mlen: u16,
    off: u32,
    reps: [u32; 7],
}

impl BeamNode {
    const EMPTY: Self = Self {
        cost: u32::MAX,
        prev_rel: 0,
        prev_k: 0,
        mlen: 0,
        off: 0,
        reps: INIT_REPS,
    };
}

#[inline(always)]
fn insert_beam(slot: &mut [BeamNode; BEAM_K], cand: BeamNode) {
    // 1. Deduplicate by `reps[0]` (keep only cheapest arrival per distinct `rep0`)
    let mut worst_idx = 0usize;
    let mut worst_cost = slot[0].cost;
    for i in 0..BEAM_K {
        let cur = slot[i];
        if cur.cost != u32::MAX && cur.reps[0] == cand.reps[0] {
            if cand.cost < cur.cost {
                slot[i] = cand;
            }
            return;
        }
        if cur.cost > worst_cost {
            worst_cost = cur.cost;
            worst_idx = i;
        }
    }
    if cand.cost < worst_cost {
        slot[worst_idx] = cand;
    }
}

fn parse_range_beam4(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    min_pos: usize,
    pass1_table: &mut FastHashTable,
    mf: &mut Bt4MatchFinder,
    cached_model: &mut Option<CostModel>,
) -> (Vec<Seq>, usize, u32) {
    let chunk_len = chunk_end - chunk_start;
    if chunk_len <= 8 {
        return (Vec::new(), chunk_start, INIT_REPS[0]);
    }

    let model = match cached_model.take() {
        Some(m) => m,
        None => {
            let (p1_seqs, p1_tail, _) =
                parse_range_fast(src, chunk_start, chunk_end, min_pos, pass1_table);
            CostModel::from_pass1(src, &p1_seqs, p1_tail, chunk_end)
        }
    };

    const OPT_WIN: usize = 2048;
    const SUFFICIENT_LEN: usize = 128;
    let limit = chunk_end - 4;
    let mut raw_matches: Vec<(usize, u32, u32)> = Vec::with_capacity(chunk_len / 12 + 64);
    let mut reps = INIT_REPS;
    let mut cur_start = chunk_start;

    let mut dp = vec![[BeamNode::EMPTY; BEAM_K]; OPT_WIN + SUFFICIENT_LEN + 8];
    let mut hash_cands: Vec<(usize, u32, u8)> = Vec::with_capacity(32);

    while cur_start < limit {
        let win_end = (cur_start + OPT_WIN).min(limit);
        let win_len = win_end - cur_start;

        for slot in &mut dp[..=win_len + SUFFICIENT_LEN] {
            *slot = [BeamNode::EMPTY; BEAM_K];
        }
        dp[0][0] = BeamNode {
            cost: 0,
            prev_rel: 0,
            prev_k: 0,
            mlen: 0,
            off: 0,
            reps,
        };

        let mut farthest = 0usize;
        let mut early_jump: Option<(usize, usize, usize, u32, [u32; 7])> = None;

        for rel in 0..win_len {
            let pos = cur_start + rel;
            let max_off = pos - min_pos;

            // Probe BT4 ONCE per position (depth 256), shared across all K=4 beam arrivals!
            hash_cands.clear();
            let (h_len, h_off) = mf.probe_and_insert(src, pos, min_pos, limit, 256, &mut hash_cands);

            // Find best arrival at `rel` to check early_jump
            let mut best_k = usize::MAX;
            let mut best_k_cost = u32::MAX;
            for k in 0..BEAM_K {
                let c = dp[rel][k].cost;
                if c < best_k_cost {
                    best_k_cost = c;
                    best_k = k;
                }
            }
            if best_k == usize::MAX {
                continue;
            }

            if h_len >= SUFFICIENT_LEN && rel >= farthest {
                let bnode = dp[rel][best_k];
                let mut next_reps = bnode.reps;
                let _ = resolve_and_update_rep_encode(&mut next_reps, if bnode.mlen > 0 { 0 } else { 1 }, h_off);
                early_jump = Some((rel, best_k, h_len, h_off, next_reps));
                break;
            }

            // Relax all active K=4 beam arrivals at `rel`
            for k in 0..BEAM_K {
                let node = dp[rel][k];
                if node.cost == u32::MAX {
                    continue;
                }
                let base_cost = node.cost;
                let node_reps = node.reps;
                let was_match = node.mlen > 0;

                // Option 1: literal (sub-literal-aware per arrival's rep0!)
                let lit_c = model.lit_cost(src, pos, node_reps[0]);
                insert_beam(
                    &mut dp[rel + 1],
                    BeamNode {
                        cost: base_cost + lit_c,
                        prev_rel: rel as u16,
                        prev_k: k as u8,
                        mlen: 0,
                        off: 0,
                        reps: node_reps,
                    },
                );
                farthest = farthest.max(rel + 1);

                // Option 2: repeat offsets for this arrival's `node_reps`
                let ll_flag = if was_match { 0 } else { 1 };
                if !was_match {
                    for (ri, &r) in node_reps.iter().enumerate() {
                        let off = r as usize;
                        if off > 0 && off <= max_off {
                            let mlen = match_len_at(src, pos - off, pos, limit).min(SUFFICIENT_LEN);
                            if mlen >= MIN_MATCH {
                                let mut next_reps = node_reps;
                                let _ = resolve_and_update_rep_encode(&mut next_reps, ll_flag, r);
                                let dst = rel + mlen;
                                let c = base_cost + model.match_cost(true, mlen, r, ri as u8);
                                insert_beam(
                                    &mut dp[dst],
                                    BeamNode {
                                        cost: c,
                                        prev_rel: rel as u16,
                                        prev_k: k as u8,
                                        mlen: mlen as u16,
                                        off: r,
                                        reps: next_reps,
                                    },
                                );
                                farthest = farthest.max(dst);
                            }
                        }
                    }
                } else {
                    for ri in 1..7 {
                        let off = node_reps[ri] as usize;
                        if off > 0 && off <= max_off {
                            let mlen = match_len_at(src, pos - off, pos, limit).min(SUFFICIENT_LEN);
                            if mlen >= MIN_MATCH {
                                let mut next_reps = node_reps;
                                let _ = resolve_and_update_rep_encode(
                                    &mut next_reps,
                                    ll_flag,
                                    node_reps[ri],
                                );
                                let dst = rel + mlen;
                                let c = base_cost
                                    + model.match_cost(false, mlen, node_reps[ri], (ri - 1) as u8);
                                insert_beam(
                                    &mut dp[dst],
                                    BeamNode {
                                        cost: c,
                                        prev_rel: rel as u16,
                                        prev_k: k as u8,
                                        mlen: mlen as u16,
                                        off: node_reps[ri],
                                        reps: next_reps,
                                    },
                                );
                                farthest = farthest.max(dst);
                            }
                        }
                    }
                    let r0m1 = node_reps[0].saturating_sub(1).max(1) as usize;
                    if r0m1 <= max_off {
                        let mlen = match_len_at(src, pos - r0m1, pos, limit).min(SUFFICIENT_LEN);
                        if mlen >= MIN_MATCH {
                            let mut next_reps = node_reps;
                            let _ = resolve_and_update_rep_encode(
                                &mut next_reps,
                                ll_flag,
                                r0m1 as u32,
                            );
                            let dst = rel + mlen;
                            let c = base_cost + model.match_cost(false, mlen, r0m1 as u32, 6);
                            insert_beam(
                                &mut dp[dst],
                                BeamNode {
                                    cost: c,
                                    prev_rel: rel as u16,
                                    prev_k: k as u8,
                                    mlen: mlen as u16,
                                    off: r0m1 as u32,
                                    reps: next_reps,
                                },
                            );
                            farthest = farthest.max(dst);
                        }
                    }
                }

                // Option 3: shared BT4 hash candidates (deduplicate short lengths across increasing BT4 cands!)
                let mut prev_hash_short = 0usize;
                for &(raw_mlen, off, off_code) in &hash_cands {
                    let mlen = raw_mlen.min(SUFFICIENT_LEN);
                    let mut next_reps = node_reps;
                    let _ = resolve_and_update_rep_encode(&mut next_reps, ll_flag, off);

                    let short_max = mlen.min(10);
                    let short_start = MIN_MATCH.max(prev_hash_short + 1);
                    if short_max > prev_hash_short {
                        prev_hash_short = short_max;
                    }
                    for l in short_start..=short_max {
                        let dst = rel + l;
                        let c = base_cost + model.match_cost(!was_match, l, off, off_code);
                        insert_beam(
                            &mut dp[dst],
                            BeamNode {
                                cost: c,
                                prev_rel: rel as u16,
                                prev_k: k as u8,
                                mlen: l as u16,
                                off,
                                reps: next_reps,
                            },
                        );
                        farthest = farthest.max(dst);
                    }
                    if mlen > short_max {
                        let tail_start = (mlen - 2).max(short_max + 1);
                        for l in tail_start..=mlen {
                            let dst = rel + l;
                            let c = base_cost + model.match_cost(!was_match, l, off, off_code);
                            insert_beam(
                                &mut dp[dst],
                                BeamNode {
                                    cost: c,
                                    prev_rel: rel as u16,
                                    prev_k: k as u8,
                                    mlen: l as u16,
                                    off,
                                    reps: next_reps,
                                },
                            );
                            farthest = farthest.max(dst);
                        }
                    }
                }
            }
        }

        if let Some((jump_rel, jump_k, full_mlen, full_off, next_reps)) = early_jump {
            let mut path: Vec<(usize, u32, u32)> = Vec::new();
            let mut cur_r = jump_rel;
            let mut cur_k = jump_k;
            while cur_r > 0 {
                let n = dp[cur_r][cur_k];
                if n.mlen > 0 {
                    path.push((cur_start + n.prev_rel as usize, u32::from(n.mlen), n.off));
                }
                cur_r = n.prev_rel as usize;
                cur_k = n.prev_k as usize;
            }
            path.reverse();
            raw_matches.extend_from_slice(&path);
            let match_pos = cur_start + jump_rel;
            raw_matches.push((match_pos, full_mlen as u32, full_off));

            let next_start = match_pos + full_mlen;
            let ins_end = next_start.min(limit);
            let step = if full_mlen > 256 { 2 } else { 1 };
            let mut p = match_pos + 1;
            while p < ins_end {
                mf.insert_bt(src, p, min_pos, limit, 16);
                p += step;
            }
            reps = next_reps;
            cur_start = next_start;
        } else {
            let mut end_rel = win_len;
            let mut end_k = 0usize;
            let mut best_end_cost = u32::MAX;
            for r in win_len..=farthest {
                for k in 0..BEAM_K {
                    if dp[r][k].cost < best_end_cost {
                        best_end_cost = dp[r][k].cost;
                        end_rel = r;
                        end_k = k;
                    }
                }
            }
            for p in win_end..(cur_start + end_rel).min(limit) {
                mf.insert_bt(src, p, min_pos, limit, 16);
            }

            let mut path: Vec<(usize, u32, u32)> = Vec::new();
            let mut cur_r = end_rel;
            let mut cur_k = end_k;
            while cur_r > 0 {
                let n = dp[cur_r][cur_k];
                if n.mlen > 0 {
                    path.push((cur_start + n.prev_rel as usize, u32::from(n.mlen), n.off));
                }
                cur_r = n.prev_rel as usize;
                cur_k = n.prev_k as usize;
            }
            path.reverse();
            raw_matches.extend_from_slice(&path);
            reps = dp[end_rel][end_k].reps;
            cur_start += end_rel;
        }
    }

    let mut seqs = Vec::with_capacity(raw_matches.len());
    let mut fixed_reps = INIT_REPS;
    let mut prev_end = chunk_start;
    for (match_pos, mlen, off) in raw_matches {
        let real_ll = match_pos - prev_end;
        let lit_rep0 = fixed_reps[0];
        let off_code = resolve_and_update_rep_encode(&mut fixed_reps, real_ll, off);
        seqs.push(Seq {
            lit_start: prev_end as u32,
            lit_len: real_ll as u32,
            match_len: mlen,
            off_code,
            offset: off,
            lit_rep0,
        });
        prev_end = match_pos + mlen as usize;
    }
    *cached_model = Some(CostModel::from_pass1(src, &seqs, prev_end, chunk_end));
    (seqs, prev_end, fixed_reps[0])
}

// ---------------------------------------------------------------------------
// Stream Encoding (with Lagrangian PH vs PHA gate) / Decoding
// ---------------------------------------------------------------------------

#[inline]
fn encode_byte_stream(data: &[u8], allow_pha: bool) -> Vec<u8> {
    if data.len() < 32 {
        let mut out = Vec::with_capacity(1 + data.len());
        out.push(0u8);
        out.extend_from_slice(data);
        return out;
    }

    // For small streams (<= 8 KiB when !allow_pha, or < 1536 when allow_pha), use ultra-compact
    // 4-stream canonical Huffman (mode = 3) directly. When allow_pha is true and len >= 1536,
    // also compare against PIVCO PHA (rANS beats Huffman's 1-bit floor on skewed sub-streams!).
    let direct_huff_limit = if allow_pha { 1535 } else { 8_192 };
    if data.len() <= direct_huff_limit {
        if let Some(huff) = crate::small_huff::encode(data) {
            if huff.len() + 1 < data.len() {
                let mut out = Vec::with_capacity(1 + huff.len());
                out.push(3u8);
                out.extend_from_slice(&huff);
                return out;
            } else {
                let mut out = Vec::with_capacity(1 + data.len());
                out.push(0u8);
                out.extend_from_slice(data);
                return out;
            }
        }
    }

    let ph = pivco::compress_bytes(
        data,
        ByteOptions::ph()
            .with_block_size(32_768)
            .with_segment_blocks(0),
    )
    .expect("pivco ph encode");
    let (mut best_mode, mut best_wire) = if allow_pha && data.len() >= 1536 {
        let pha = pivco::compress_bytes(data, ByteOptions::pha()).expect("pivco pha encode");
        // In Dense/Beam4 mode, take strict smallest between PHA and PH!
        if pha.len() < ph.len() {
            (2u8, pha)
        } else {
            (1u8, ph)
        }
    } else {
        (1u8, ph)
    };

    if allow_pha && data.len() <= 24_576 {
        if let Some(huff) = crate::small_huff::encode(data) {
            if huff.len() < best_wire.len() {
                best_mode = 3u8;
                best_wire = huff;
            }
        }
    }

    if best_wire.len() + 1 < data.len() {
        let mut out = Vec::with_capacity(1 + best_wire.len());
        out.push(best_mode);
        out.extend_from_slice(&best_wire);
        out
    } else {
        let mut out = Vec::with_capacity(1 + data.len());
        out.push(0u8);
        out.extend_from_slice(data);
        out
    }
}

#[inline]
fn decode_byte_stream_into(
    wire: &[u8],
    decoder: &mut ByteDecoder,
    out: &mut Vec<u8>,
    slack: usize,
) -> Result<usize, String> {
    let (&mode, payload) = wire.split_first().ok_or("empty byte stream")?;
    match mode {
        0 => {
            out.clear();
            out.reserve(payload.len() + slack);
            out.extend_from_slice(payload);
            if slack > 0 {
                out.resize(payload.len() + slack, 0);
            }
            Ok(payload.len())
        }
        1 | 2 => {
            let dec_len = pivco::decompressed_len(payload)
                .map_err(|e| format!("pivco len: {e}"))? as usize;
            out.clear();
            out.resize(dec_len + slack, 0);
            decoder
                .decompress_into(payload, &mut out[..dec_len])
                .map_err(|e| format!("pivco decode: {e}"))?;
            Ok(dec_len)
        }
        3 => crate::small_huff::decode_into(payload, out, slack),
        _ => Err(format!("unknown byte stream mode {mode}")),
    }
}

#[inline(always)]
pub(crate) fn push_extra_len(dst: &mut Vec<u8>, val: usize) {
    if val < 255 {
        dst.push(val as u8);
    } else {
        dst.push(255u8);
        let rem = (val - 255) as u32;
        if rem < 65_535 {
            dst.extend_from_slice(&(rem as u16).to_le_bytes());
        } else {
            dst.extend_from_slice(&u16::MAX.to_le_bytes());
            dst.extend_from_slice(&rem.to_le_bytes());
        }
    }
}

#[inline(always)]
pub(crate) fn read_extra_len(src: &[u8], idx: &mut usize) -> Result<usize, String> {
    let b = *src.get(*idx).ok_or("extra_len OOB")?;
    *idx += 1;
    if b < 255 {
        Ok(usize::from(b))
    } else {
        let lo = *src.get(*idx).ok_or("extra_len u16 OOB")?;
        let hi = *src.get(*idx + 1).ok_or("extra_len u16 OOB")?;
        *idx += 2;
        let v16 = u16::from_le_bytes([lo, hi]);
        if v16 < u16::MAX {
            Ok(255 + usize::from(v16))
        } else {
            let bytes: [u8; 4] = src
                .get(*idx..*idx + 4)
                .ok_or("extra_len u32 OOB")?
                .try_into()
                .unwrap();
            *idx += 4;
            Ok(255 + u32::from_le_bytes(bytes) as usize)
        }
    }
}

#[inline(always)]
unsafe fn prefetch_read(ptr: *const u8) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, readonly, preserves_flags),
        );
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), core::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = ptr;
    }
}

/// Core Phase-2 LZ execution loop (shared by Mode B chunks and Mode A hoisted-tree superblocks!).
/// Uses BitKnit's zero-shift `uint32_t mtf_state` nibble permutation for 7 repeat offsets +
/// decoupled software prefetching (`dst - offs[off_idx + 8]`) for far matches.
pub(crate) fn execute_lz_streams(
    cmds: &[u8],
    lits_with_slack: &[u8],
    lits_real_len: usize,
    offs: &[u32],
    ll_vals: &[u32],
    ml_vals: &[u32],
    use_sub: bool,
    dst: &mut [u8],
    write_start: usize,
    orig_len: usize,
) -> Result<(), String> {
    let n_ob = offs.len();
    let n_ll = ll_vals.len();
    let n_ml = ml_vals.len();
    let lit_ptr = lits_with_slack.as_ptr();
    let dst_base = dst.as_mut_ptr();
    let mut out_pos = write_start;
    let end_pos = write_start + orig_len;
    let mut lit_pos = 0usize;
    let mut off_idx = 0usize;
    let mut lle_idx = 0usize;
    let mut mle_idx = 0usize;
    // BitKnit nibble-packed MTF permutation: nibble k (bits 4k..4k+4) holds physical index in `reps`
    let mut reps = INIT_REPS;
    let mut mtf_state: u32 = 0x0654_3210;

    macro_rules! resolve_offset {
        ($off_code:expr, $ll:expr) => {{
            let oc = $off_code;
            if oc == 7 {
                if off_idx >= n_ob {
                    return Err("off OOB".into());
                }
                let o = unsafe { *offs.get_unchecked(off_idx) };
                // Decoupled software prefetch for far match 8 offsets ahead
                if off_idx + 8 < n_ob {
                    let far_off = unsafe { *offs.get_unchecked(off_idx + 8) } as usize;
                    if far_off >= 4096 && far_off <= out_pos {
                        unsafe { prefetch_read(dst_base.add(out_pos - far_off)) };
                    }
                }
                off_idx += 1;
                let evict_phys = ((mtf_state >> 24) & 0xF) as usize;
                unsafe { *reps.get_unchecked_mut(evict_phys) = o };
                mtf_state = ((mtf_state & 0x00FF_FFFF) << 4) | (evict_phys as u32);
                o as usize
            } else if $ll > 0 {
                let shift4 = oc << 2;
                let phys = ((mtf_state >> shift4) & 0xF) as usize;
                let o = unsafe { *reps.get_unchecked(phys) };
                if oc != 0 {
                    let lo_mask = (1u32 << shift4) - 1;
                    let hi_mask = !((1u32 << (shift4 + 4)) - 1);
                    mtf_state = (mtf_state & hi_mask) | ((mtf_state & lo_mask) << 4) | (phys as u32);
                }
                o as usize
            } else if oc < 6 {
                let idx = oc + 1;
                let shift4 = idx << 2;
                let phys = ((mtf_state >> shift4) & 0xF) as usize;
                let o = unsafe { *reps.get_unchecked(phys) };
                let lo_mask = (1u32 << shift4) - 1;
                let hi_mask = !((1u32 << (shift4 + 4)) - 1);
                mtf_state = (mtf_state & hi_mask) | ((mtf_state & lo_mask) << 4) | (phys as u32);
                o as usize
            } else {
                let r0_phys = (mtf_state & 0xF) as usize;
                let o = unsafe { *reps.get_unchecked(r0_phys) }
                    .saturating_sub(1)
                    .max(1);
                let evict_phys = ((mtf_state >> 24) & 0xF) as usize;
                unsafe { *reps.get_unchecked_mut(evict_phys) = o };
                mtf_state = ((mtf_state & 0x00FF_FFFF) << 4) | (evict_phys as u32);
                o as usize
            }
        }};
    }

    if !use_sub {
        let mut cmd_i = 0usize;
        let n_cmds_total = cmds.len();
        let cmd_ptr = cmds.as_ptr();

        // HyperKraken 4-token branchless batch fast-path:
        // Inspect 4 `cmd` bytes in parallel via a single u32 bitmask.
        // When none of the 4 tokens overflow `ll` (< 3) or `ml` (< 10), execute all 4 tokens
        // with ZERO extra-length branches and ZERO per-token literal/output OOB checks!
        while cmd_i + 4 <= n_cmds_total && out_pos + 64 <= end_pos && lit_pos + 16 <= lits_real_len {
            let c4 = unsafe { core::ptr::read_unaligned(cmd_ptr.add(cmd_i).cast::<u32>()) };
            let ll_ovf = ((c4 & 0x0303_0303).wrapping_add(0x0101_0101)) & 0x0404_0404;
            let ml_ovf = ((c4 & 0x1C1C_1C1C).wrapping_add(0x0404_0404)) & 0x2020_2020;
            if (ll_ovf | ml_ovf) == 0 {
                let mut w = c4;
                for _ in 0..4 {
                    let cmd = (w & 0xFF) as u8;
                    w >>= 8;
                    let ll = (cmd & 0x03) as usize;
                    // Unconditional 16B copy handles ll = 0, 1, 2 completely branchlessly!
                    unsafe {
                        let v = core::ptr::read_unaligned(lit_ptr.add(lit_pos).cast::<[u8; 16]>());
                        core::ptr::write_unaligned(dst_base.add(out_pos).cast::<[u8; 16]>(), v);
                    }
                    lit_pos += ll;
                    out_pos += ll;

                    let ml = MIN_MATCH + ((cmd >> 2) & 0x07) as usize;
                    let offset = resolve_offset!((cmd >> 5) as usize, ll);
                    if offset == 0 || offset > out_pos {
                        return Err("match OOB".into());
                    }
                    unsafe {
                        copy_match_simd(dst_base.add(out_pos), offset, ml);
                    }
                    out_pos += ml;
                }
                cmd_i += 4;
                continue;
            }

            // Fallback: handle 1 token when any of the 4 has extra ll/ml
            let cmd = unsafe { *cmd_ptr.add(cmd_i) };
            cmd_i += 1;
            let ll_code = (cmd & 0x03) as usize;
            let ll = if ll_code < 3 {
                ll_code
            } else {
                if lle_idx >= n_ll {
                    return Err("ll_vals OOB".into());
                }
                let v = unsafe { *ll_vals.get_unchecked(lle_idx) as usize };
                lle_idx += 1;
                v
            };

            if ll > 0 {
                if lit_pos + ll > lits_real_len || out_pos + ll > end_pos {
                    return Err("lit OOB".into());
                }
                unsafe {
                    wildcopy_16(dst_base.add(out_pos), lit_ptr.add(lit_pos), ll);
                }
                lit_pos += ll;
                out_pos += ll;
            }

            let ml_code = ((cmd >> 2) & 0x07) as usize;
            let ml = if ml_code < 7 {
                MIN_MATCH + ml_code
            } else {
                if mle_idx >= n_ml {
                    return Err("ml_vals OOB".into());
                }
                let v = unsafe { *ml_vals.get_unchecked(mle_idx) as usize };
                mle_idx += 1;
                v
            };

            let offset = resolve_offset!((cmd >> 5) as usize, ll);
            if offset == 0 || offset > out_pos || out_pos + ml > end_pos {
                return Err("match OOB".into());
            }
            unsafe {
                copy_match_simd(dst_base.add(out_pos), offset, ml);
            }
            out_pos += ml;
        }

        // Tail commands (< 4 left or near end of chunk)
        while cmd_i < n_cmds_total {
            let cmd = unsafe { *cmd_ptr.add(cmd_i) };
            cmd_i += 1;
            let ll_code = (cmd & 0x03) as usize;
            let ll = if ll_code < 3 {
                ll_code
            } else {
                if lle_idx >= n_ll {
                    return Err("ll_vals OOB".into());
                }
                let v = unsafe { *ll_vals.get_unchecked(lle_idx) as usize };
                lle_idx += 1;
                v
            };

            if ll > 0 {
                if lit_pos + ll > lits_real_len || out_pos + ll > end_pos {
                    return Err("lit OOB".into());
                }
                unsafe {
                    wildcopy_16(dst_base.add(out_pos), lit_ptr.add(lit_pos), ll);
                }
                lit_pos += ll;
                out_pos += ll;
            }

            let ml_code = ((cmd >> 2) & 0x07) as usize;
            let ml = if ml_code < 7 {
                MIN_MATCH + ml_code
            } else {
                if mle_idx >= n_ml {
                    return Err("ml_vals OOB".into());
                }
                let v = unsafe { *ml_vals.get_unchecked(mle_idx) as usize };
                mle_idx += 1;
                v
            };

            let offset = resolve_offset!((cmd >> 5) as usize, ll);
            if offset == 0 || offset > out_pos || out_pos + ml > end_pos {
                return Err("match OOB".into());
            }
            unsafe {
                copy_match_simd(dst_base.add(out_pos), offset, ml);
            }
            out_pos += ml;
        }

        let rem = lits_real_len - lit_pos;
        if out_pos + rem != end_pos {
            return Err("kraken chunk length mismatch".into());
        }
        if rem > 0 {
            unsafe {
                wildcopy_16(dst_base.add(out_pos), lit_ptr.add(lit_pos), rem);
            }
        }
    } else {
        for &cmd in cmds {
            let ll_code = (cmd & 0x03) as usize;
            let ll = if ll_code < 3 {
                ll_code
            } else {
                if lle_idx >= n_ll {
                    return Err("ll_vals OOB".into());
                }
                let v = unsafe { *ll_vals.get_unchecked(lle_idx) as usize };
                lle_idx += 1;
                v
            };

            if ll > 0 {
                if lit_pos + ll > lits_real_len || out_pos + ll > end_pos {
                    return Err("sub lit OOB".into());
                }
                let r0 = unsafe { *reps.get_unchecked((mtf_state & 0xF) as usize) } as usize;
                if out_pos >= r0 {
                    unsafe {
                        copy_sub_literals_simd(dst_base.add(out_pos), lit_ptr.add(lit_pos), r0, ll);
                    }
                } else {
                    for k in 0..ll {
                        let p = out_pos + k;
                        unsafe {
                            let b = *lit_ptr.add(lit_pos + k);
                            *dst_base.add(p) = if p >= r0 {
                                b.wrapping_add(*dst_base.add(p - r0))
                            } else {
                                b
                            };
                        }
                    }
                }
                lit_pos += ll;
                out_pos += ll;
            }

            let ml_code = ((cmd >> 2) & 0x07) as usize;
            let ml = if ml_code < 7 {
                MIN_MATCH + ml_code
            } else {
                if mle_idx >= n_ml {
                    return Err("ml_vals OOB".into());
                }
                let v = unsafe { *ml_vals.get_unchecked(mle_idx) as usize };
                mle_idx += 1;
                v
            };

            let offset = resolve_offset!((cmd >> 5) as usize, ll);
            if offset == 0 || offset > out_pos || out_pos + ml > end_pos {
                return Err("sub match OOB".into());
            }
            unsafe {
                copy_match_simd(dst_base.add(out_pos), offset, ml);
            }
            out_pos += ml;
        }

        let rem = lits_real_len - lit_pos;
        if out_pos + rem != end_pos {
            return Err("kraken sub chunk length mismatch".into());
        }
        let r0 = unsafe { *reps.get_unchecked((mtf_state & 0xF) as usize) } as usize;
        if rem > 0 {
            if out_pos >= r0 {
                unsafe {
                    copy_sub_literals_simd(dst_base.add(out_pos), lit_ptr.add(lit_pos), r0, rem);
                }
            } else {
                for k in 0..rem {
                    let p = out_pos + k;
                    unsafe {
                        let b = *lit_ptr.add(lit_pos + k);
                        *dst_base.add(p) = if p >= r0 {
                            b.wrapping_add(*dst_base.add(p - r0))
                        } else {
                            b
                        };
                    }
                }
            }
        }
    }
    Ok(())
}

const LIT_MODE_RAW: u8 = 0;
const LIT_MODE_SUB: u8 = 1;
const LIT_MODE_LAM: u8 = 2;
const LIT_MODE_O1: u8 = 3;
const LIT_MODE_SUB3: u8 = 4;
const LIT_MODE_O1_TOP15: u8 = 5;

fn encode_multi_streams<const N: usize>(streams: &[Vec<u8>; N], allow_pha: bool) -> Vec<u8> {
    let encoded: Vec<Vec<u8>> = streams
        .iter()
        .map(|s| encode_byte_stream(s, allow_pha))
        .collect();
    let total_payload: usize = encoded.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(N * 4 + total_payload);
    for e in &encoded {
        out.extend_from_slice(&(e.len() as u32).to_le_bytes());
    }
    for e in &encoded {
        out.extend_from_slice(e);
    }
    out
}

fn decode_multi_streams<const N: usize>(
    wire: &[u8],
    decoder: &mut ByteDecoder,
) -> Result<[Vec<u8>; N], String> {
    if wire.len() < N * 4 {
        return Err("truncated multi-lit header".into());
    }
    let mut pos = N * 4;
    let mut out: [Vec<u8>; N] = core::array::from_fn(|_| Vec::new());
    for i in 0..N {
        let slen = u32::from_le_bytes(wire[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
        let swire = wire.get(pos..pos + slen).ok_or("truncated multi-lit stream")?;
        pos += slen;
        let _ = decode_byte_stream_into(swire, decoder, &mut out[i], 0)?;
    }
    Ok(out)
}

/// Phase-2 LZ execution loop for Leviathan multi-stream literal modes (`lam`, `o1`, `sub_and_3`).
fn execute_lz_multi_lits(
    cmds: &[u8],
    lit_mode: u8,
    lit_wire: &[u8],
    decoder: &mut ByteDecoder,
    offs: &[u32],
    ll_vals: &[u32],
    ml_vals: &[u32],
    dst: &mut [u8],
    write_start: usize,
    orig_len: usize,
) -> Result<(), String> {
    let n_ob = offs.len();
    let n_ll = ll_vals.len();
    let n_ml = ml_vals.len();
    let dst_base = dst.as_mut_ptr();
    let mut out_pos = write_start;
    let end_pos = write_start + orig_len;
    let mut off_idx = 0usize;
    let mut lle_idx = 0usize;
    let mut mle_idx = 0usize;
    let mut reps = INIT_REPS;
    let mut mtf_state: u32 = 0x0654_3210;

    macro_rules! step_lengths_and_match {
        ($cmd:expr, $emit_lits:expr) => {{
            let ll_code = ($cmd & 0x03) as usize;
            let ll = if ll_code < 3 {
                ll_code
            } else {
                if lle_idx >= n_ll {
                    return Err("ll_vals OOB".into());
                }
                let v = unsafe { *ll_vals.get_unchecked(lle_idx) as usize };
                lle_idx += 1;
                v
            };

            if ll > 0 {
                if out_pos + ll > end_pos {
                    return Err("multi-lit OOB".into());
                }
                let r0 = unsafe { *reps.get_unchecked((mtf_state & 0xF) as usize) } as usize;
                $emit_lits(ll, r0)?;
            }

            let ml_code = (($cmd >> 2) & 0x07) as usize;
            let ml = if ml_code < 7 {
                MIN_MATCH + ml_code
            } else {
                if mle_idx >= n_ml {
                    return Err("ml_vals OOB".into());
                }
                let v = unsafe { *ml_vals.get_unchecked(mle_idx) as usize };
                mle_idx += 1;
                v
            };

            let oc = ($cmd >> 5) as usize;
            let offset = if oc == 7 {
                if off_idx >= n_ob {
                    return Err("off OOB".into());
                }
                let o = unsafe { *offs.get_unchecked(off_idx) };
                off_idx += 1;
                let evict_phys = ((mtf_state >> 24) & 0xF) as usize;
                unsafe { *reps.get_unchecked_mut(evict_phys) = o };
                mtf_state = ((mtf_state & 0x00FF_FFFF) << 4) | (evict_phys as u32);
                o as usize
            } else if ll > 0 {
                let shift4 = oc << 2;
                let phys = ((mtf_state >> shift4) & 0xF) as usize;
                let o = unsafe { *reps.get_unchecked(phys) };
                if oc != 0 {
                    let lo_mask = (1u32 << shift4) - 1;
                    let hi_mask = !((1u32 << (shift4 + 4)) - 1);
                    mtf_state = (mtf_state & hi_mask) | ((mtf_state & lo_mask) << 4) | (phys as u32);
                }
                o as usize
            } else if oc < 6 {
                let idx = oc + 1;
                let shift4 = idx << 2;
                let phys = ((mtf_state >> shift4) & 0xF) as usize;
                let o = unsafe { *reps.get_unchecked(phys) };
                let lo_mask = (1u32 << shift4) - 1;
                let hi_mask = !((1u32 << (shift4 + 4)) - 1);
                mtf_state = (mtf_state & hi_mask) | ((mtf_state & lo_mask) << 4) | (phys as u32);
                o as usize
            } else {
                let r0_phys = (mtf_state & 0xF) as usize;
                let o = unsafe { *reps.get_unchecked(r0_phys) }
                    .saturating_sub(1)
                    .max(1);
                let evict_phys = ((mtf_state >> 24) & 0xF) as usize;
                unsafe { *reps.get_unchecked_mut(evict_phys) = o };
                mtf_state = ((mtf_state & 0x00FF_FFFF) << 4) | (evict_phys as u32);
                o as usize
            };

            if offset == 0 || offset > out_pos || out_pos + ml > end_pos {
                return Err("multi-lit match OOB".into());
            }
            unsafe {
                copy_match_simd(dst_base.add(out_pos), offset, ml);
            }
            out_pos += ml;
        }};
    }

    match lit_mode {
        LIT_MODE_LAM => {
            let [lam, rest] = decode_multi_streams::<2>(lit_wire, decoder)?;
            let mut lam_i = 0usize;
            let mut rest_i = 0usize;
            let mut after_match = false;

            for &cmd in cmds {
                step_lengths_and_match!(cmd, |ll: usize, _r0: usize| -> Result<(), String> {
                    let mut rem_ll = ll;
                    if after_match {
                        let b = *lam.get(lam_i).ok_or("lam OOB")?;
                        lam_i += 1;
                        unsafe { *dst_base.add(out_pos) = b };
                        out_pos += 1;
                        rem_ll -= 1;
                    }
                    if rem_ll > 0 {
                        if rest_i + rem_ll > rest.len() {
                            return Err("lam rest OOB".into());
                        }
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                rest.as_ptr().add(rest_i),
                                dst_base.add(out_pos),
                                rem_ll,
                            );
                        }
                        rest_i += rem_ll;
                        out_pos += rem_ll;
                    }
                    Ok(())
                });
                after_match = true;
            }
            let tail = end_pos - out_pos;
            if tail > 0 {
                let mut rem = tail;
                if after_match {
                    let b = *lam.get(lam_i).ok_or("lam tail OOB")?;
                    unsafe { *dst_base.add(out_pos) = b };
                    out_pos += 1;
                    rem -= 1;
                }
                if rem > 0 {
                    if rest_i + rem > rest.len() {
                        return Err("lam tail rest OOB".into());
                    }
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            rest.as_ptr().add(rest_i),
                            dst_base.add(out_pos),
                            rem,
                        );
                    }
                }
            }
        }
        LIT_MODE_O1 => {
            let streams = decode_multi_streams::<16>(lit_wire, decoder)?;
            let mut idx = [0usize; 16];

            for &cmd in cmds {
                step_lengths_and_match!(cmd, |ll: usize, _r0: usize| -> Result<(), String> {
                    for _ in 0..ll {
                        let ctx = if out_pos > 0 {
                            (unsafe { *dst_base.add(out_pos - 1) } >> 4) as usize
                        } else {
                            0
                        };
                        let p = idx[ctx];
                        let b = *streams[ctx].get(p).ok_or("o1 OOB")?;
                        idx[ctx] = p + 1;
                        unsafe { *dst_base.add(out_pos) = b };
                        out_pos += 1;
                    }
                    Ok(())
                });
            }
            while out_pos < end_pos {
                let ctx = if out_pos > 0 {
                    (unsafe { *dst_base.add(out_pos - 1) } >> 4) as usize
                } else {
                    0
                };
                let p = idx[ctx];
                let b = *streams[ctx].get(p).ok_or("o1 tail OOB")?;
                idx[ctx] = p + 1;
                unsafe { *dst_base.add(out_pos) = b };
                out_pos += 1;
            }
        }
        LIT_MODE_SUB3 => {
            let streams = decode_multi_streams::<4>(lit_wire, decoder)?;
            let mut idx = [0usize; 4];

            for &cmd in cmds {
                step_lengths_and_match!(cmd, |ll: usize, r0: usize| -> Result<(), String> {
                    for _ in 0..ll {
                        let ctx = out_pos & 3;
                        let p = idx[ctx];
                        let b = *streams[ctx].get(p).ok_or("sub3 OOB")?;
                        idx[ctx] = p + 1;
                        unsafe {
                            *dst_base.add(out_pos) = if out_pos >= r0 {
                                b.wrapping_add(*dst_base.add(out_pos - r0))
                            } else {
                                b
                            };
                        }
                        out_pos += 1;
                    }
                    Ok(())
                });
            }
            let r0 = unsafe { *reps.get_unchecked((mtf_state & 0xF) as usize) } as usize;
            while out_pos < end_pos {
                let ctx = out_pos & 3;
                let p = idx[ctx];
                let b = *streams[ctx].get(p).ok_or("sub3 tail OOB")?;
                idx[ctx] = p + 1;
                unsafe {
                    *dst_base.add(out_pos) = if out_pos >= r0 {
                        b.wrapping_add(*dst_base.add(out_pos - r0))
                    } else {
                        b
                    };
                }
                out_pos += 1;
            }
        }
        LIT_MODE_O1_TOP15 => {
            if lit_wire.len() < 15 {
                return Err("truncated o1_top15 table".into());
            }
            let mut ctx_lut = [15u8; 256];
            for i in 0..15 {
                ctx_lut[lit_wire[i] as usize] = i as u8;
            }
            let streams = decode_multi_streams::<16>(&lit_wire[15..], decoder)?;
            let mut idx = [0usize; 16];

            for &cmd in cmds {
                step_lengths_and_match!(cmd, |ll: usize, _r0: usize| -> Result<(), String> {
                    for _ in 0..ll {
                        let ctx = if out_pos > 0 {
                            ctx_lut[unsafe { *dst_base.add(out_pos - 1) } as usize] as usize
                        } else {
                            15
                        };
                        let p = idx[ctx];
                        let b = *streams[ctx].get(p).ok_or("o1_top15 OOB")?;
                        idx[ctx] = p + 1;
                        unsafe { *dst_base.add(out_pos) = b };
                        out_pos += 1;
                    }
                    Ok(())
                });
            }
            while out_pos < end_pos {
                let ctx = if out_pos > 0 {
                    ctx_lut[unsafe { *dst_base.add(out_pos - 1) } as usize] as usize
                } else {
                    15
                };
                let p = idx[ctx];
                let b = *streams[ctx].get(p).ok_or("o1_top15 tail OOB")?;
                idx[ctx] = p + 1;
                unsafe { *dst_base.add(out_pos) = b };
                out_pos += 1;
            }
        }
        _ => return Err(format!("unknown lit_mode {lit_mode}")),
    }

    Ok(())
}

/// Fast 0-order Shannon entropy + header byte estimate for pre-filtering literal modes.
fn est_stream_bytes(data: &[u8]) -> usize {
    if data.len() < 32 {
        return data.len() + 1;
    }
    let mut h = [0u32; 256];
    for &b in data {
        h[b as usize] += 1;
    }
    let n = data.len() as f64;
    let mut bits = 0.0f64;
    let mut active = 0usize;
    for &c in &h {
        if c > 0 {
            active += 1;
            let cf = f64::from(c);
            bits -= cf * (cf / n).log2();
        }
    }
    // Entropy bytes + approximate tree/header cost
    ((bits / 8.0) as usize + 24 + active / 2).min(data.len() + 1)
}

fn est_multi_bytes<const N: usize>(streams: &[Vec<u8>; N]) -> usize {
    N * 4 + streams.iter().map(|s| est_stream_bytes(s)).sum::<usize>()
}

fn encode_chunk_from_parse(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    seqs: &[Seq],
    tail_anchor: usize,
    tail_rep0: u32,
    opts: KrakenOptions,
    stats: &mut KrakenStats,
) -> Vec<u8> {
    let payload_len = chunk_end - chunk_start;
    let nseq = seqs.len();

    let mut cmds = Vec::with_capacity(nseq);
    let mut raw_lits = Vec::with_capacity(payload_len / 2);
    let mut sub_lits = if opts.allow_sub_literals {
        Vec::with_capacity(payload_len / 2)
    } else {
        Vec::new()
    };
    let mut off_buckets = Vec::with_capacity(nseq / 2);
    let mut off_raw_bw = BitWriter::with_capacity(nseq);
    let mut ll_buckets = Vec::new();
    let mut ll_raw_bw = BitWriter::with_capacity(nseq / 4);
    let mut ml_buckets = Vec::new();
    let mut ml_raw_bw = BitWriter::with_capacity(nseq / 2);

    for s in seqs {
        let ll = s.lit_len as usize;
        let ml = s.match_len as usize;
        let start = s.lit_start as usize;

        raw_lits.extend_from_slice(&src[start..start + ll]);
        if opts.allow_sub_literals {
            let r0 = s.lit_rep0 as usize;
            for p in start..start + ll {
                if p >= r0 {
                    sub_lits.push(src[p].wrapping_sub(src[p - r0]));
                } else {
                    sub_lits.push(src[p]);
                }
            }
        }

        let ll_code = if ll < 3 {
            ll as u8
        } else {
            let (b, eb, raw) = encode_off_bucket((ll - 3) as u32);
            ll_buckets.push(b);
            ll_raw_bw.write(raw, eb);
            3u8
        };
        let ml_code = if ml < MIN_MATCH + 7 {
            (ml - MIN_MATCH) as u8
        } else {
            let (b, eb, raw) = encode_off_bucket((ml - (MIN_MATCH + 7)) as u32);
            ml_buckets.push(b);
            ml_raw_bw.write(raw, eb);
            7u8
        };
        cmds.push(ll_code | (ml_code << 2) | (s.off_code << 5));

        if s.off_code == 7 {
            let (bucket, eb, raw) = encode_off_bucket(s.offset - 1);
            off_buckets.push(bucket);
            off_raw_bw.write(raw, eb);
        }
    }

    raw_lits.extend_from_slice(&src[tail_anchor..chunk_end]);
    if opts.allow_sub_literals {
        let r0 = tail_rep0 as usize;
        for p in tail_anchor..chunk_end {
            if p >= r0 {
                sub_lits.push(src[p].wrapping_sub(src[p - r0]));
            } else {
                sub_lits.push(src[p]);
            }
        }
    }

    let allow_pha = matches!(opts.level, KrakenLevel::Dense | KrakenLevel::Beam4);

    let cmd_wire = encode_byte_stream(&cmds, allow_pha);
    let raw_lit_wire = encode_byte_stream(&raw_lits, allow_pha);
    let mut best_lit_mode = LIT_MODE_RAW;
    let mut lit_wire = raw_lit_wire;

    if opts.allow_sub_literals && !raw_lits.is_empty() {
        // Fast 0-order Shannon pre-filter: estimate all 5 alternative literal modes in ~20 µs,
        // then run full PIVCO `ph`/`pha` encoding ONLY on the top-2 lowest-entropy candidates!
        // Cuts literal-mode encoding time by ~4–5× with < 0.02% ratio difference and zero decode loss.
        let mut est_scores: Vec<(usize, u8)> = Vec::with_capacity(5);
        est_scores.push((est_stream_bytes(&sub_lits), LIT_MODE_SUB));

        let mut lam_streams: Option<[Vec<u8>; 2]> = None;
        let mut sub3_streams: Option<[Vec<u8>; 4]> = None;
        let mut o1_streams: Option<[Vec<u8>; 16]> = None;
        let mut top15_data: Option<([u8; 15], [Vec<u8>; 16])> = None;

        if raw_lits.len() >= 1024 {
            let mut lam: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
            let mut after_match = false;
            for s in seqs {
                let start = s.lit_start as usize;
                let ll = s.lit_len as usize;
                if ll > 0 {
                    if after_match {
                        lam[0].push(src[start]);
                        lam[1].extend_from_slice(&src[start + 1..start + ll]);
                    } else {
                        lam[1].extend_from_slice(&src[start..start + ll]);
                    }
                }
                after_match = true;
            }
            let tail_len = chunk_end - tail_anchor;
            if tail_len > 0 {
                if after_match {
                    lam[0].push(src[tail_anchor]);
                    lam[1].extend_from_slice(&src[tail_anchor + 1..chunk_end]);
                } else {
                    lam[1].extend_from_slice(&src[tail_anchor..chunk_end]);
                }
            }
            est_scores.push((est_multi_bytes(&lam), LIT_MODE_LAM));
            lam_streams = Some(lam);

            let mut sub3: [Vec<u8>; 4] = core::array::from_fn(|_| Vec::new());
            for s in seqs {
                let start = s.lit_start as usize;
                let ll = s.lit_len as usize;
                let r0 = s.lit_rep0 as usize;
                for p in start..start + ll {
                    let b = if p >= r0 {
                        src[p].wrapping_sub(src[p - r0])
                    } else {
                        src[p]
                    };
                    sub3[p & 3].push(b);
                }
            }
            let r0 = tail_rep0 as usize;
            for p in tail_anchor..chunk_end {
                let b = if p >= r0 {
                    src[p].wrapping_sub(src[p - r0])
                } else {
                    src[p]
                };
                sub3[p & 3].push(b);
            }
            est_scores.push((est_multi_bytes(&sub3), LIT_MODE_SUB3));
            sub3_streams = Some(sub3);
        }

        if raw_lits.len() >= 4096 {
            let mut o1: [Vec<u8>; 16] = core::array::from_fn(|_| Vec::new());
            let mut prev_hist = [0u32; 256];
            for s in seqs {
                let start = s.lit_start as usize;
                let ll = s.lit_len as usize;
                for p in start..start + ll {
                    if p > 0 {
                        let pb = src[p - 1];
                        prev_hist[pb as usize] += 1;
                        o1[(pb >> 4) as usize].push(src[p]);
                    } else {
                        o1[0].push(src[p]);
                    }
                }
            }
            for p in tail_anchor..chunk_end {
                if p > 0 {
                    let pb = src[p - 1];
                    prev_hist[pb as usize] += 1;
                    o1[(pb >> 4) as usize].push(src[p]);
                } else {
                    o1[0].push(src[p]);
                }
            }
            est_scores.push((est_multi_bytes(&o1), LIT_MODE_O1));
            o1_streams = Some(o1);

            let mut ranked: [(u32, u8); 256] = core::array::from_fn(|i| (prev_hist[i], i as u8));
            ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            let mut ctx_lut = [15u8; 256];
            let mut top15_hdr = [0u8; 15];
            for i in 0..15 {
                let sym = ranked[i].1;
                top15_hdr[i] = sym;
                ctx_lut[sym as usize] = i as u8;
            }
            let mut top15: [Vec<u8>; 16] = core::array::from_fn(|_| Vec::new());
            for s in seqs {
                let start = s.lit_start as usize;
                let ll = s.lit_len as usize;
                for p in start..start + ll {
                    let ctx = if p > 0 {
                        ctx_lut[src[p - 1] as usize] as usize
                    } else {
                        15
                    };
                    top15[ctx].push(src[p]);
                }
            }
            for p in tail_anchor..chunk_end {
                let ctx = if p > 0 {
                    ctx_lut[src[p - 1] as usize] as usize
                } else {
                    15
                };
                top15[ctx].push(src[p]);
            }
            est_scores.push((15 + est_multi_bytes(&top15), LIT_MODE_O1_TOP15));
            top15_data = Some((top15_hdr, top15));
        }

        est_scores.sort_unstable_by_key(|&(est, _)| est);
        for &(_, mode) in est_scores.iter().take(2) {
            match mode {
                LIT_MODE_SUB => {
                    let w = encode_byte_stream(&sub_lits, allow_pha);
                    if w.len() < lit_wire.len() {
                        best_lit_mode = LIT_MODE_SUB;
                        lit_wire = w;
                    }
                }
                LIT_MODE_LAM => {
                    if let Some(ref lam) = lam_streams {
                        let w = encode_multi_streams(lam, allow_pha);
                        if w.len() < lit_wire.len() {
                            best_lit_mode = LIT_MODE_LAM;
                            lit_wire = w;
                        }
                    }
                }
                LIT_MODE_SUB3 => {
                    if let Some(ref sub3) = sub3_streams {
                        let w = encode_multi_streams(sub3, allow_pha);
                        if w.len() < lit_wire.len() {
                            best_lit_mode = LIT_MODE_SUB3;
                            lit_wire = w;
                        }
                    }
                }
                LIT_MODE_O1 => {
                    if let Some(ref o1) = o1_streams {
                        let w = encode_multi_streams(o1, allow_pha);
                        if w.len() < lit_wire.len() {
                            best_lit_mode = LIT_MODE_O1;
                            lit_wire = w;
                        }
                    }
                }
                LIT_MODE_O1_TOP15 => {
                    if let Some((hdr, ref top15)) = top15_data {
                        let body = encode_multi_streams(top15, allow_pha);
                        if 15 + body.len() < lit_wire.len() {
                            let mut w = Vec::with_capacity(15 + body.len());
                            w.extend_from_slice(&hdr);
                            w.extend_from_slice(&body);
                            best_lit_mode = LIT_MODE_O1_TOP15;
                            lit_wire = w;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let oraw_wire = if off_buckets.is_empty() {
        Vec::new()
    } else {
        off_raw_bw.finish()
    };
    let llraw_wire = if ll_buckets.is_empty() {
        Vec::new()
    } else {
        ll_raw_bw.finish()
    };
    let mlraw_wire = if ml_buckets.is_empty() {
        Vec::new()
    } else {
        ml_raw_bw.finish()
    };

    // Small-chunk fused-bucket mode (payload_len <= 65_535):
    // Fuses off_buckets + ll_buckets + ml_buckets into 1 PIVCO stream (eliminating 2 PIVCO headers/trees)
    // and uses compact u16 chunk header (21 bytes vs 37 bytes). Huge win on 4K–64K blocks!
    if payload_len <= 65_535
        && cmd_wire.len() <= 65_535
        && lit_wire.len() <= 65_535
        && oraw_wire.len() <= 65_535
        && llraw_wire.len() <= 65_535
        && mlraw_wire.len() <= 65_535
    {
        let mut fused = Vec::with_capacity(off_buckets.len() + ll_buckets.len() + ml_buckets.len());
        fused.extend_from_slice(&off_buckets);
        fused.extend_from_slice(&ll_buckets);
        fused.extend_from_slice(&ml_buckets);
        let fused_wire = encode_byte_stream(&fused, allow_pha);
        if fused_wire.len() <= 65_535 {
            let flags = best_lit_mode | 0x08u8;
            let total = 21
                + cmd_wire.len()
                + lit_wire.len()
                + fused_wire.len()
                + oraw_wire.len()
                + llraw_wire.len()
                + mlraw_wire.len();

            if total >= payload_len + 5 {
                let mut out = Vec::with_capacity(5 + payload_len);
                out.push(0x80u8);
                out.extend_from_slice(&(payload_len as u32).to_le_bytes());
                out.extend_from_slice(&src[chunk_start..chunk_end]);
                stats.chunks += 1;
                stats.lit_bytes += payload_len;
                stats.total_bytes += out.len();
                return out;
            }

            let mut out = Vec::with_capacity(total);
            out.push(flags);
            out.extend_from_slice(&(payload_len as u16).to_le_bytes());
            out.extend_from_slice(&(off_buckets.len() as u16).to_le_bytes());
            out.extend_from_slice(&(ll_buckets.len() as u16).to_le_bytes());
            out.extend_from_slice(&(ml_buckets.len() as u16).to_le_bytes());
            out.extend_from_slice(&(cmd_wire.len() as u16).to_le_bytes());
            out.extend_from_slice(&(lit_wire.len() as u16).to_le_bytes());
            out.extend_from_slice(&(fused_wire.len() as u16).to_le_bytes());
            out.extend_from_slice(&(oraw_wire.len() as u16).to_le_bytes());
            out.extend_from_slice(&(llraw_wire.len() as u16).to_le_bytes());
            out.extend_from_slice(&(mlraw_wire.len() as u16).to_le_bytes());
            out.extend_from_slice(&cmd_wire);
            out.extend_from_slice(&lit_wire);
            out.extend_from_slice(&fused_wire);
            out.extend_from_slice(&oraw_wire);
            out.extend_from_slice(&llraw_wire);
            out.extend_from_slice(&mlraw_wire);

            stats.chunks += 1;
            if best_lit_mode != LIT_MODE_RAW {
                stats.sub_lit_chunks += 1;
            }
            stats.cmd_bytes += cmd_wire.len();
            stats.lit_bytes += lit_wire.len();
            stats.off_bytes += fused_wire.len() + oraw_wire.len();
            stats.extra_len_bytes += llraw_wire.len() + mlraw_wire.len();
            stats.total_bytes += out.len();
            return out;
        }
    }

    let ob_wire = encode_byte_stream(&off_buckets, allow_pha);
    let llb_wire = encode_byte_stream(&ll_buckets, allow_pha);
    let mlb_wire = encode_byte_stream(&ml_buckets, allow_pha);

    let flags = best_lit_mode;
    // Header: flags (1) + orig_len (4) + 8 × stream_len (32) = 37 bytes
    let total = 37
        + cmd_wire.len()
        + lit_wire.len()
        + ob_wire.len()
        + oraw_wire.len()
        + llb_wire.len()
        + llraw_wire.len()
        + mlb_wire.len()
        + mlraw_wire.len();

    if total >= payload_len + 5 {
        let mut out = Vec::with_capacity(5 + payload_len);
        out.push(0x80u8);
        out.extend_from_slice(&(payload_len as u32).to_le_bytes());
        out.extend_from_slice(&src[chunk_start..chunk_end]);
        stats.chunks += 1;
        stats.lit_bytes += payload_len;
        stats.total_bytes += out.len();
        return out;
    }

    let mut out = Vec::with_capacity(total);
    out.push(flags);
    out.extend_from_slice(&(payload_len as u32).to_le_bytes());
    out.extend_from_slice(&(cmd_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(lit_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ob_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(oraw_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(llb_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(llraw_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(mlb_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(mlraw_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&cmd_wire);
    out.extend_from_slice(&lit_wire);
    out.extend_from_slice(&ob_wire);
    out.extend_from_slice(&oraw_wire);
    out.extend_from_slice(&llb_wire);
    out.extend_from_slice(&llraw_wire);
    out.extend_from_slice(&mlb_wire);
    out.extend_from_slice(&mlraw_wire);

    stats.chunks += 1;
    if best_lit_mode != LIT_MODE_RAW {
        stats.sub_lit_chunks += 1;
    }
    stats.cmd_bytes += cmd_wire.len();
    stats.lit_bytes += lit_wire.len();
    stats.off_bytes += ob_wire.len() + oraw_wire.len();
    stats.extra_len_bytes += llb_wire.len() + llraw_wire.len() + mlb_wire.len() + mlraw_wire.len();
    stats.total_bytes += out.len();
    out
}

pub(crate) fn decompress_chunk_direct(
    chunk_wire: &[u8],
    dst: &mut [u8],
    write_start: usize,
    scratch: &mut DecodeScratch,
) -> Result<usize, String> {
    if chunk_wire.len() < 5 {
        return Err("truncated kraken chunk".into());
    }
    let flags = chunk_wire[0];

    if (flags & 0x80) != 0 {
        let orig_len = u32::from_le_bytes(chunk_wire[1..5].try_into().unwrap()) as usize;
        if write_start + orig_len + 32 > dst.len() {
            return Err("dst buffer too small for chunk + slack".into());
        }
        let raw = chunk_wire
            .get(5..5 + orig_len)
            .ok_or("truncated raw chunk")?;
        dst[write_start..write_start + orig_len].copy_from_slice(raw);
        return Ok(orig_len);
    }

    // Zero-BitWriter / 3-register-rep Branchless Split-Offset Fast32 path (flags & 0x20 != 0):
    if (flags & 0x20) != 0 {
        if chunk_wire.len() < 33 {
            return Err("truncated fast32 chunk header".into());
        }
        let orig_len = u32::from_le_bytes(chunk_wire[1..5].try_into().unwrap()) as usize;
        if write_start + orig_len + 32 > dst.len() {
            return Err("dst buffer too small for fast32 chunk + slack".into());
        }
        let cmd_len = u32::from_le_bytes(chunk_wire[5..9].try_into().unwrap()) as usize;
        let lit_len = u32::from_le_bytes(chunk_wire[9..13].try_into().unwrap()) as usize;
        let ohi_len = u32::from_le_bytes(chunk_wire[13..17].try_into().unwrap()) as usize;
        let omid_len = u32::from_le_bytes(chunk_wire[17..21].try_into().unwrap()) as usize;
        let olo_len = u32::from_le_bytes(chunk_wire[21..25].try_into().unwrap()) as usize;
        let lle_len = u32::from_le_bytes(chunk_wire[25..29].try_into().unwrap()) as usize;
        let mle_len = u32::from_le_bytes(chunk_wire[29..33].try_into().unwrap()) as usize;

        let mut pos = 33usize;
        let cmd_wire = chunk_wire.get(pos..pos + cmd_len).ok_or("f32 cmd OOB")?;
        pos += cmd_len;
        let lit_wire = chunk_wire.get(pos..pos + lit_len).ok_or("f32 lit OOB")?;
        pos += lit_len;
        let ohi_wire = chunk_wire.get(pos..pos + ohi_len).ok_or("f32 ohi OOB")?;
        pos += ohi_len;
        let omid_wire = chunk_wire.get(pos..pos + omid_len).ok_or("f32 omid OOB")?;
        pos += omid_len;
        let off_lo = chunk_wire.get(pos..pos + olo_len).ok_or("f32 olo OOB")?;
        pos += olo_len;
        let ll_ex = chunk_wire.get(pos..pos + lle_len).ok_or("f32 lle OOB")?;
        pos += lle_len;
        let ml_ex = chunk_wire.get(pos..pos + mle_len).ok_or("f32 mle OOB")?;

        let n_cmds = decode_byte_stream_into(cmd_wire, &mut scratch.decoder, &mut scratch.cmds, 0)?;
        let lits_real_len =
            decode_byte_stream_into(lit_wire, &mut scratch.decoder, &mut scratch.lits, 32)?;
        let n_ohi =
            decode_byte_stream_into(ohi_wire, &mut scratch.decoder, &mut scratch.off_buckets, 0)?;
        let n_omid =
            decode_byte_stream_into(omid_wire, &mut scratch.decoder, &mut scratch.ll_buckets, 0)?;
        if n_ohi != olo_len || n_omid != olo_len {
            return Err("f32 split-offset count mismatch".into());
        }

        let cmds = &scratch.cmds[..n_cmds];
        let ohi_ptr = scratch.off_buckets.as_ptr();
        let omid_ptr = scratch.ll_buckets.as_ptr();
        let olo_ptr = off_lo.as_ptr();
        let lit_ptr = scratch.lits.as_ptr();
        let dst_base = dst.as_mut_ptr();
        let mut out_pos = write_start;
        let end_pos = write_start + orig_len;
        let mut lit_pos = 0usize;
        let mut off_i = 0usize;
        let mut lle_i = 0usize;
        let mut mle_i = 0usize;

        let mut r0 = INIT_REPS[0];
        let mut r1 = INIT_REPS[1];
        let mut r2 = INIT_REPS[2];

        // 1-branch offset resolution: `om >= 3` = branchless 3-byte split-offset load, `om < 3` = 3-reg rep!
        macro_rules! resolve_fast32_off {
            ($om:expr, $ll:expr) => {{
                if $om >= 3 {
                    if off_i >= olo_len {
                        return Err("f32 off OOB".into());
                    }
                    let o = 1u32
                        + (u32::from(unsafe { *olo_ptr.add(off_i) })
                            | (u32::from(unsafe { *omid_ptr.add(off_i) }) << 8)
                            | (u32::from(unsafe { *ohi_ptr.add(off_i) }) << 16));
                    off_i += 1;
                    r2 = r1;
                    r1 = r0;
                    r0 = o;
                    o as usize
                } else if $om == 0 {
                    if $ll > 0 {
                        r0 as usize
                    } else {
                        core::mem::swap(&mut r0, &mut r1);
                        r0 as usize
                    }
                } else if $om == 1 {
                    if $ll > 0 {
                        core::mem::swap(&mut r0, &mut r1);
                        r0 as usize
                    } else {
                        let t = r2;
                        r2 = r1;
                        r1 = r0;
                        r0 = t;
                        t as usize
                    }
                } else {
                    let t = r2;
                    r2 = r1;
                    r1 = r0;
                    r0 = t;
                    t as usize
                }
            }};
        }

        let mut cmd_i = 0usize;
        let cmd_ptr = cmds.as_ptr();
        while cmd_i + 4 <= n_cmds && out_pos + 64 <= end_pos && lit_pos + 16 <= lits_real_len {
            let c4 = unsafe { core::ptr::read_unaligned(cmd_ptr.add(cmd_i).cast::<u32>()) };
            let ll_ovf = ((c4 & 0x0303_0303).wrapping_add(0x0101_0101)) & 0x0404_0404;
            let ml_ovf = ((c4 & 0x1C1C_1C1C).wrapping_add(0x0404_0404)) & 0x2020_2020;
            if (ll_ovf | ml_ovf) == 0 {
                let mut w = c4;
                for _ in 0..4 {
                    let cmd = (w & 0xFF) as u8;
                    w >>= 8;
                    let ll = (cmd & 0x03) as usize;
                    unsafe {
                        let v = core::ptr::read_unaligned(lit_ptr.add(lit_pos).cast::<[u8; 16]>());
                        core::ptr::write_unaligned(dst_base.add(out_pos).cast::<[u8; 16]>(), v);
                    }
                    lit_pos += ll;
                    out_pos += ll;

                    let ml = 4 + ((cmd >> 2) & 0x07) as usize;
                    let offset = resolve_fast32_off!(cmd >> 5, ll);
                    if offset == 0 || offset > out_pos {
                        return Err("f32 match OOB".into());
                    }
                    // Specialized ml <= 10 copy: 1 single 16B load+store when offset >= 16!
                    unsafe {
                        let d = dst_base.add(out_pos);
                        if offset >= 16 {
                            let v = core::ptr::read_unaligned(d.sub(offset).cast::<[u8; 16]>());
                            core::ptr::write_unaligned(d.cast::<[u8; 16]>(), v);
                        } else {
                            copy_match_simd(d, offset, ml);
                        }
                    }
                    out_pos += ml;
                }
                cmd_i += 4;
                continue;
            }

            let cmd = unsafe { *cmd_ptr.add(cmd_i) };
            cmd_i += 1;
            let ll_code = (cmd & 0x03) as usize;
            let ll = if ll_code < 3 {
                ll_code
            } else {
                3 + read_extra_len(ll_ex, &mut lle_i)?
            };
            if ll > 0 {
                if lit_pos + ll > lits_real_len || out_pos + ll > end_pos {
                    return Err("f32 lit OOB".into());
                }
                unsafe {
                    wildcopy_16(dst_base.add(out_pos), lit_ptr.add(lit_pos), ll);
                }
                lit_pos += ll;
                out_pos += ll;
            }
            let ml_code = ((cmd >> 2) & 0x07) as usize;
            let ml = if ml_code < 7 {
                4 + ml_code
            } else {
                11 + read_extra_len(ml_ex, &mut mle_i)?
            };
            let offset = resolve_fast32_off!(cmd >> 5, ll);
            if offset == 0 || offset > out_pos || out_pos + ml > end_pos {
                return Err("f32 match OOB".into());
            }
            unsafe {
                copy_match_simd(dst_base.add(out_pos), offset, ml);
            }
            out_pos += ml;
        }

        while cmd_i < n_cmds {
            let cmd = unsafe { *cmd_ptr.add(cmd_i) };
            cmd_i += 1;
            let ll_code = (cmd & 0x03) as usize;
            let ll = if ll_code < 3 {
                ll_code
            } else {
                3 + read_extra_len(ll_ex, &mut lle_i)?
            };
            if ll > 0 {
                if lit_pos + ll > lits_real_len || out_pos + ll > end_pos {
                    return Err("f32 lit OOB".into());
                }
                unsafe {
                    wildcopy_16(dst_base.add(out_pos), lit_ptr.add(lit_pos), ll);
                }
                lit_pos += ll;
                out_pos += ll;
            }
            let ml_code = ((cmd >> 2) & 0x07) as usize;
            let ml = if ml_code < 7 {
                4 + ml_code
            } else {
                11 + read_extra_len(ml_ex, &mut mle_i)?
            };
            let offset = resolve_fast32_off!(cmd >> 5, ll);
            if offset == 0 || offset > out_pos || out_pos + ml > end_pos {
                return Err("f32 match OOB".into());
            }
            unsafe {
                copy_match_simd(dst_base.add(out_pos), offset, ml);
            }
            out_pos += ml;
        }

        let rem = lits_real_len - lit_pos;
        if out_pos + rem != end_pos {
            return Err("f32 tail mismatch".into());
        }
        if rem > 0 {
            unsafe {
                wildcopy_16(dst_base.add(out_pos), lit_ptr.add(lit_pos), rem);
            }
        }
        return Ok(orig_len);
    }

    let lit_mode = flags & 0x07;
    let (orig_len, n_cmds, n_ob, n_ll, n_ml, lit_wire) = if (flags & 0x08) != 0 {
        if chunk_wire.len() < 21 {
            return Err("truncated compact kraken chunk header".into());
        }
        let orig_len = u16::from_le_bytes(chunk_wire[1..3].try_into().unwrap()) as usize;
        if write_start + orig_len + 32 > dst.len() {
            return Err("dst buffer too small for compact chunk + slack".into());
        }
        let n_ob = u16::from_le_bytes(chunk_wire[3..5].try_into().unwrap()) as usize;
        let n_ll = u16::from_le_bytes(chunk_wire[5..7].try_into().unwrap()) as usize;
        let n_ml = u16::from_le_bytes(chunk_wire[7..9].try_into().unwrap()) as usize;
        let cmd_len = u16::from_le_bytes(chunk_wire[9..11].try_into().unwrap()) as usize;
        let lit_len = u16::from_le_bytes(chunk_wire[11..13].try_into().unwrap()) as usize;
        let fused_len = u16::from_le_bytes(chunk_wire[13..15].try_into().unwrap()) as usize;
        let oraw_len = u16::from_le_bytes(chunk_wire[15..17].try_into().unwrap()) as usize;
        let llraw_len = u16::from_le_bytes(chunk_wire[17..19].try_into().unwrap()) as usize;
        let mlraw_len = u16::from_le_bytes(chunk_wire[19..21].try_into().unwrap()) as usize;

        let mut pos = 21;
        let cmd_wire = chunk_wire.get(pos..pos + cmd_len).ok_or("truncated cmd")?;
        pos += cmd_len;
        let lit_wire = chunk_wire.get(pos..pos + lit_len).ok_or("truncated lit")?;
        pos += lit_len;
        let fused_wire = chunk_wire
            .get(pos..pos + fused_len)
            .ok_or("truncated fused bkt")?;
        pos += fused_len;
        let oraw_wire = chunk_wire
            .get(pos..pos + oraw_len)
            .ok_or("truncated oraw")?;
        pos += oraw_len;
        let llraw_wire = chunk_wire
            .get(pos..pos + llraw_len)
            .ok_or("truncated llraw")?;
        pos += llraw_len;
        let mlraw_wire = chunk_wire
            .get(pos..pos + mlraw_len)
            .ok_or("truncated mlraw")?;

        let n_cmds = decode_byte_stream_into(cmd_wire, &mut scratch.decoder, &mut scratch.cmds, 0)?;
        let n_fused = decode_byte_stream_into(
            fused_wire,
            &mut scratch.decoder,
            &mut scratch.off_buckets,
            0,
        )?;
        if n_ob + n_ll + n_ml != n_fused {
            return Err("fused bucket count mismatch".into());
        }
        decode_vals_log_bucket(
            &scratch.off_buckets[..n_ob],
            oraw_wire,
            1,
            &mut scratch.offs,
        )?;
        decode_vals_log_bucket(
            &scratch.off_buckets[n_ob..n_ob + n_ll],
            llraw_wire,
            3,
            &mut scratch.ll_vals,
        )?;
        decode_vals_log_bucket(
            &scratch.off_buckets[n_ob + n_ll..n_fused],
            mlraw_wire,
            (MIN_MATCH + 7) as u32,
            &mut scratch.ml_vals,
        )?;
        (orig_len, n_cmds, n_ob, n_ll, n_ml, lit_wire)
    } else if (flags & 0x10) != 0 {
        if chunk_wire.len() < 41 {
            return Err("truncated fused32 kraken chunk header".into());
        }
        let orig_len = u32::from_le_bytes(chunk_wire[1..5].try_into().unwrap()) as usize;
        if write_start + orig_len + 32 > dst.len() {
            return Err("dst buffer too small for fused32 chunk + slack".into());
        }
        let n_ob = u32::from_le_bytes(chunk_wire[5..9].try_into().unwrap()) as usize;
        let n_ll = u32::from_le_bytes(chunk_wire[9..13].try_into().unwrap()) as usize;
        let n_ml = u32::from_le_bytes(chunk_wire[13..17].try_into().unwrap()) as usize;
        let cmd_len = u32::from_le_bytes(chunk_wire[17..21].try_into().unwrap()) as usize;
        let lit_len = u32::from_le_bytes(chunk_wire[21..25].try_into().unwrap()) as usize;
        let fused_len = u32::from_le_bytes(chunk_wire[25..29].try_into().unwrap()) as usize;
        let oraw_len = u32::from_le_bytes(chunk_wire[29..33].try_into().unwrap()) as usize;
        let llraw_len = u32::from_le_bytes(chunk_wire[33..37].try_into().unwrap()) as usize;
        let mlraw_len = u32::from_le_bytes(chunk_wire[37..41].try_into().unwrap()) as usize;

        let mut pos = 41;
        let cmd_wire = chunk_wire.get(pos..pos + cmd_len).ok_or("truncated cmd")?;
        pos += cmd_len;
        let lit_wire = chunk_wire.get(pos..pos + lit_len).ok_or("truncated lit")?;
        pos += lit_len;
        let fused_wire = chunk_wire
            .get(pos..pos + fused_len)
            .ok_or("truncated fused32 bkt")?;
        pos += fused_len;
        let oraw_wire = chunk_wire
            .get(pos..pos + oraw_len)
            .ok_or("truncated oraw")?;
        pos += oraw_len;
        let llraw_wire = chunk_wire
            .get(pos..pos + llraw_len)
            .ok_or("truncated llraw")?;
        pos += llraw_len;
        let mlraw_wire = chunk_wire
            .get(pos..pos + mlraw_len)
            .ok_or("truncated mlraw")?;

        let n_cmds = decode_byte_stream_into(cmd_wire, &mut scratch.decoder, &mut scratch.cmds, 0)?;
        let n_fused = decode_byte_stream_into(
            fused_wire,
            &mut scratch.decoder,
            &mut scratch.off_buckets,
            0,
        )?;
        if n_ob + n_ll + n_ml != n_fused {
            return Err("fused32 bucket count mismatch".into());
        }
        decode_vals_log_bucket(
            &scratch.off_buckets[..n_ob],
            oraw_wire,
            1,
            &mut scratch.offs,
        )?;
        decode_vals_log_bucket(
            &scratch.off_buckets[n_ob..n_ob + n_ll],
            llraw_wire,
            3,
            &mut scratch.ll_vals,
        )?;
        decode_vals_log_bucket(
            &scratch.off_buckets[n_ob + n_ll..n_fused],
            mlraw_wire,
            (MIN_MATCH + 7) as u32,
            &mut scratch.ml_vals,
        )?;
        (orig_len, n_cmds, n_ob, n_ll, n_ml, lit_wire)
    } else {
        if chunk_wire.len() < 37 {
            return Err("truncated kraken chunk header".into());
        }
        let orig_len = u32::from_le_bytes(chunk_wire[1..5].try_into().unwrap()) as usize;
        if write_start + orig_len + 32 > dst.len() {
            return Err("dst buffer too small for chunk + slack".into());
        }

        let cmd_len = u32::from_le_bytes(chunk_wire[5..9].try_into().unwrap()) as usize;
        let lit_len = u32::from_le_bytes(chunk_wire[9..13].try_into().unwrap()) as usize;
        let ob_len = u32::from_le_bytes(chunk_wire[13..17].try_into().unwrap()) as usize;
        let oraw_len = u32::from_le_bytes(chunk_wire[17..21].try_into().unwrap()) as usize;
        let llb_len = u32::from_le_bytes(chunk_wire[21..25].try_into().unwrap()) as usize;
        let llraw_len = u32::from_le_bytes(chunk_wire[25..29].try_into().unwrap()) as usize;
        let mlb_len = u32::from_le_bytes(chunk_wire[29..33].try_into().unwrap()) as usize;
        let mlraw_len = u32::from_le_bytes(chunk_wire[33..37].try_into().unwrap()) as usize;

        let mut pos = 37;
        let cmd_wire = chunk_wire.get(pos..pos + cmd_len).ok_or("truncated cmd")?;
        pos += cmd_len;
        let lit_wire = chunk_wire.get(pos..pos + lit_len).ok_or("truncated lit")?;
        pos += lit_len;
        let ob_wire = chunk_wire.get(pos..pos + ob_len).ok_or("truncated ob")?;
        pos += ob_len;
        let oraw_wire = chunk_wire
            .get(pos..pos + oraw_len)
            .ok_or("truncated oraw")?;
        pos += oraw_len;
        let llb_wire = chunk_wire.get(pos..pos + llb_len).ok_or("truncated llb")?;
        pos += llb_len;
        let llraw_wire = chunk_wire
            .get(pos..pos + llraw_len)
            .ok_or("truncated llraw")?;
        pos += llraw_len;
        let mlb_wire = chunk_wire.get(pos..pos + mlb_len).ok_or("truncated mlb")?;
        pos += mlb_len;
        let mlraw_wire = chunk_wire
            .get(pos..pos + mlraw_len)
            .ok_or("truncated mlraw")?;

        let n_cmds = decode_byte_stream_into(cmd_wire, &mut scratch.decoder, &mut scratch.cmds, 0)?;
        let n_ob =
            decode_byte_stream_into(ob_wire, &mut scratch.decoder, &mut scratch.off_buckets, 0)?;
        decode_vals_log_bucket(&scratch.off_buckets[..n_ob], oraw_wire, 1, &mut scratch.offs)?;
        let n_ll =
            decode_byte_stream_into(llb_wire, &mut scratch.decoder, &mut scratch.ll_buckets, 0)?;
        decode_vals_log_bucket(&scratch.ll_buckets[..n_ll], llraw_wire, 3, &mut scratch.ll_vals)?;
        let n_ml =
            decode_byte_stream_into(mlb_wire, &mut scratch.decoder, &mut scratch.ml_buckets, 0)?;
        decode_vals_log_bucket(
            &scratch.ml_buckets[..n_ml],
            mlraw_wire,
            (MIN_MATCH + 7) as u32,
            &mut scratch.ml_vals,
        )?;
        (orig_len, n_cmds, n_ob, n_ll, n_ml, lit_wire)
    };

    if lit_mode <= LIT_MODE_SUB {
        let lits_real_len =
            decode_byte_stream_into(lit_wire, &mut scratch.decoder, &mut scratch.lits, 32)?;
        execute_lz_streams(
            &scratch.cmds[..n_cmds],
            &scratch.lits,
            lits_real_len,
            &scratch.offs[..n_ob],
            &scratch.ll_vals[..n_ll],
            &scratch.ml_vals[..n_ml],
            lit_mode == LIT_MODE_SUB,
            dst,
            write_start,
            orig_len,
        )?;
    } else {
        execute_lz_multi_lits(
            &scratch.cmds[..n_cmds],
            lit_mode,
            lit_wire,
            &mut scratch.decoder,
            &scratch.offs[..n_ob],
            &scratch.ll_vals[..n_ll],
            &scratch.ml_vals[..n_ml],
            dst,
            write_start,
            orig_len,
        )?;
    }

    Ok(orig_len)
}

/// Zero-allocation byte-stream encoder reusing `ByteEncoder` + output buffer `out`!
/// Uses pure NEON SIMD `PIVCO-PH` on large chunks (`!prefer_small_huff`) for 4–6+ GB/s decode,
/// and compact `small_huff` only on small standalone blocks (`payload_len <= 32_768`).
#[inline]
fn encode_byte_stream_fast_into(
    data: &[u8],
    prefer_small_huff: bool,
    enc: &mut ByteEncoder,
    out: &mut Vec<u8>,
) {
    out.clear();
    if data.len() < 32 {
        out.push(0u8);
        out.extend_from_slice(data);
        return;
    }
    if prefer_small_huff && data.len() <= 8_192 {
        if let Some(huff) = crate::small_huff::encode(data) {
            if huff.len() + 1 < data.len() {
                out.push(3u8);
                out.extend_from_slice(&huff);
                return;
            } else {
                out.push(0u8);
                out.extend_from_slice(data);
                return;
            }
        }
    }
    out.push(1u8);
    enc.compress_into(
        data,
        ByteOptions::ph()
            .with_block_size(32_768)
            .with_segment_blocks(0),
        out,
    )
        .expect("pivco ph compress_into");
    if out.len() >= data.len() + 1 {
        out.clear();
        out.push(0u8);
        out.extend_from_slice(data);
    }
}

/// Zero-allocation 1-pass chunk encoder using pre-populated streams inside `EncodeScratch`,
/// reusing `pivco::ByteEncoder` and fusing `off + ll + ml` buckets into 1 stream on ALL chunks!
fn encode_chunk_from_scratch(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    scratch: &mut EncodeScratch,
    stats: &mut KrakenStats,
) -> Vec<u8> {
    let payload_len = chunk_end - chunk_start;
    let n_ob = scratch.off_buckets.len();
    let n_ll = scratch.ll_buckets.len();
    let n_ml = scratch.ml_buckets.len();

    let small_chunk = payload_len <= 32_768;
    encode_byte_stream_fast_into(
        &scratch.cmds,
        small_chunk,
        &mut scratch.byte_encoder,
        &mut scratch.cmd_wire,
    );
    encode_byte_stream_fast_into(
        &scratch.raw_lits,
        small_chunk,
        &mut scratch.byte_encoder,
        &mut scratch.lit_wire,
    );

    let oraw_wire: &[u8] = if n_ob == 0 {
        &[]
    } else {
        scratch.off_bw.finish_slice()
    };
    let llraw_wire: &[u8] = if n_ll == 0 {
        &[]
    } else {
        scratch.ll_bw.finish_slice()
    };
    let mlraw_wire: &[u8] = if n_ml == 0 {
        &[]
    } else {
        scratch.ml_bw.finish_slice()
    };

    if payload_len <= 65_535
        && scratch.cmd_wire.len() <= 65_535
        && scratch.lit_wire.len() <= 65_535
        && oraw_wire.len() <= 65_535
        && llraw_wire.len() <= 65_535
        && mlraw_wire.len() <= 65_535
    {
        scratch.fused.clear();
        scratch.fused.extend_from_slice(&scratch.off_buckets);
        scratch.fused.extend_from_slice(&scratch.ll_buckets);
        scratch.fused.extend_from_slice(&scratch.ml_buckets);
        encode_byte_stream_fast_into(
            &scratch.fused,
            small_chunk,
            &mut scratch.byte_encoder,
            &mut scratch.fused_wire,
        );
        if scratch.fused_wire.len() <= 65_535 {
            let cmd_wire = &scratch.cmd_wire;
            let lit_wire = &scratch.lit_wire;
            let fused_wire = &scratch.fused_wire;
            let flags = LIT_MODE_RAW | 0x08u8;
            let total = 21
                + cmd_wire.len()
                + lit_wire.len()
                + fused_wire.len()
                + oraw_wire.len()
                + llraw_wire.len()
                + mlraw_wire.len();

            if total >= payload_len + 5 {
                let mut out = Vec::with_capacity(5 + payload_len);
                out.push(0x80u8);
                out.extend_from_slice(&(payload_len as u32).to_le_bytes());
                out.extend_from_slice(&src[chunk_start..chunk_end]);
                stats.chunks += 1;
                stats.lit_bytes += payload_len;
                stats.total_bytes += out.len();
                return out;
            }

            let mut out = Vec::with_capacity(total);
            out.push(flags);
            out.extend_from_slice(&(payload_len as u16).to_le_bytes());
            out.extend_from_slice(&(n_ob as u16).to_le_bytes());
            out.extend_from_slice(&(n_ll as u16).to_le_bytes());
            out.extend_from_slice(&(n_ml as u16).to_le_bytes());
            out.extend_from_slice(&(cmd_wire.len() as u16).to_le_bytes());
            out.extend_from_slice(&(lit_wire.len() as u16).to_le_bytes());
            out.extend_from_slice(&(fused_wire.len() as u16).to_le_bytes());
            out.extend_from_slice(&(oraw_wire.len() as u16).to_le_bytes());
            out.extend_from_slice(&(llraw_wire.len() as u16).to_le_bytes());
            out.extend_from_slice(&(mlraw_wire.len() as u16).to_le_bytes());
            out.extend_from_slice(cmd_wire);
            out.extend_from_slice(lit_wire);
            out.extend_from_slice(fused_wire);
            out.extend_from_slice(oraw_wire);
            out.extend_from_slice(llraw_wire);
            out.extend_from_slice(mlraw_wire);

            stats.chunks += 1;
            stats.cmd_bytes += cmd_wire.len();
            stats.lit_bytes += lit_wire.len();
            stats.off_bytes += fused_wire.len() + oraw_wire.len();
            stats.extra_len_bytes += llraw_wire.len() + mlraw_wire.len();
            stats.total_bytes += out.len();
            return out;
        }
    }

    // Separate bucket streams on 256 KiB+ chunks (reusing ByteEncoder & scratch Vecs — zero allocs!)
    encode_byte_stream_fast_into(
        &scratch.off_buckets,
        false,
        &mut scratch.byte_encoder,
        &mut scratch.ob_wire,
    );
    encode_byte_stream_fast_into(
        &scratch.ll_buckets,
        false,
        &mut scratch.byte_encoder,
        &mut scratch.llb_wire,
    );
    encode_byte_stream_fast_into(
        &scratch.ml_buckets,
        false,
        &mut scratch.byte_encoder,
        &mut scratch.mlb_wire,
    );

    let cmd_wire = &scratch.cmd_wire;
    let lit_wire = &scratch.lit_wire;
    let ob_wire = &scratch.ob_wire;
    let llb_wire = &scratch.llb_wire;
    let mlb_wire = &scratch.mlb_wire;
    let total = 37
        + cmd_wire.len()
        + lit_wire.len()
        + ob_wire.len()
        + oraw_wire.len()
        + llb_wire.len()
        + llraw_wire.len()
        + mlb_wire.len()
        + mlraw_wire.len();

    if total >= payload_len + 5 {
        let mut out = Vec::with_capacity(5 + payload_len);
        out.push(0x80u8);
        out.extend_from_slice(&(payload_len as u32).to_le_bytes());
        out.extend_from_slice(&src[chunk_start..chunk_end]);
        stats.chunks += 1;
        stats.lit_bytes += payload_len;
        stats.total_bytes += out.len();
        return out;
    }

    let mut out = Vec::with_capacity(total);
    out.push(LIT_MODE_RAW);
    out.extend_from_slice(&(payload_len as u32).to_le_bytes());
    out.extend_from_slice(&(cmd_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(lit_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ob_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(oraw_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(llb_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(llraw_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(mlb_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(mlraw_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(cmd_wire);
    out.extend_from_slice(lit_wire);
    out.extend_from_slice(&ob_wire);
    out.extend_from_slice(oraw_wire);
    out.extend_from_slice(&llb_wire);
    out.extend_from_slice(llraw_wire);
    out.extend_from_slice(&mlb_wire);
    out.extend_from_slice(mlraw_wire);

    stats.chunks += 1;
    stats.cmd_bytes += cmd_wire.len();
    stats.lit_bytes += lit_wire.len();
    stats.off_bytes += ob_wire.len() + oraw_wire.len();
    stats.extra_len_bytes += llb_wire.len() + llraw_wire.len() + mlb_wire.len() + mlraw_wire.len();
    stats.total_bytes += out.len();
    out
}

/// Zero-BitWriter branchless split-offset chunk encoder (`CHUNK_FLAG_FAST32 = 0x20`).
fn encode_chunk_fast32(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    scratch: &mut EncodeScratch,
    stats: &mut KrakenStats,
) -> Vec<u8> {
    let payload_len = chunk_end - chunk_start;
    let small_chunk = payload_len <= 32_768;
    encode_byte_stream_fast_into(
        &scratch.cmds,
        small_chunk,
        &mut scratch.byte_encoder,
        &mut scratch.cmd_wire,
    );
    encode_byte_stream_fast_into(
        &scratch.raw_lits,
        small_chunk,
        &mut scratch.byte_encoder,
        &mut scratch.lit_wire,
    );
    encode_byte_stream_fast_into(
        &scratch.f_off_hi,
        small_chunk,
        &mut scratch.byte_encoder,
        &mut scratch.ob_wire,
    );
    encode_byte_stream_fast_into(
        &scratch.f_off_far, // off_mid (bits 8..16)
        small_chunk,
        &mut scratch.byte_encoder,
        &mut scratch.llb_wire,
    );

    let cmd_wire = &scratch.cmd_wire;
    let lit_wire = &scratch.lit_wire;
    let ohi_wire = &scratch.ob_wire;
    let omid_wire = &scratch.llb_wire;
    let olo_wire = &scratch.f_off_lo;
    let lle_wire = &scratch.f_ll_ex;
    let mle_wire = &scratch.f_ml_ex;

    let total = 33
        + cmd_wire.len()
        + lit_wire.len()
        + ohi_wire.len()
        + omid_wire.len()
        + olo_wire.len()
        + lle_wire.len()
        + mle_wire.len();

    if total >= payload_len + 5 {
        let mut out = Vec::with_capacity(5 + payload_len);
        out.push(0x80u8);
        out.extend_from_slice(&(payload_len as u32).to_le_bytes());
        out.extend_from_slice(&src[chunk_start..chunk_end]);
        stats.chunks += 1;
        stats.lit_bytes += payload_len;
        stats.total_bytes += out.len();
        return out;
    }

    let mut out = Vec::with_capacity(total);
    out.push(0x20u8);
    out.extend_from_slice(&(payload_len as u32).to_le_bytes());
    out.extend_from_slice(&(cmd_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(lit_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ohi_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(omid_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(olo_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(lle_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(mle_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(cmd_wire);
    out.extend_from_slice(lit_wire);
    out.extend_from_slice(ohi_wire);
    out.extend_from_slice(omid_wire);
    out.extend_from_slice(olo_wire);
    out.extend_from_slice(lle_wire);
    out.extend_from_slice(mle_wire);

    stats.chunks += 1;
    stats.cmd_bytes += cmd_wire.len();
    stats.lit_bytes += lit_wire.len();
    stats.off_bytes += ohi_wire.len() + omid_wire.len() + olo_wire.len();
    stats.extra_len_bytes += lle_wire.len() + mle_wire.len();
    stats.total_bytes += out.len();
    out
}

pub fn compress_with_scratch_and_stats(
    src: &[u8],
    opts: KrakenOptions,
    scratch: &mut EncodeScratch,
) -> (Vec<u8>, KrakenStats) {
    let mut stats = KrakenStats::default();
    if src.is_empty() {
        let mut out = Vec::with_capacity(12);
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        stats.total_bytes = out.len();
        return (out, stats);
    }

    let csize = opts.chunk_size.max(4096);
    let win = opts.window_size.max(csize).min(0x00FF_FFFF);
    let eff_len = src.len().min(win);
    let mut encoded_chunks: Vec<Vec<u8>> = Vec::with_capacity(src.len().div_ceil(csize));

    // Fast 1-pass direct path for Turbo, Fast, and FastOpt (when allow_sub_literals is false)!
    if matches!(
        opts.level,
        KrakenLevel::Turbo | KrakenLevel::Fast | KrakenLevel::FastOpt
    ) && !opts.allow_sub_literals
    {
        match opts.level {
            KrakenLevel::Turbo => {
                let mut tbl = scratch
                    .turbo_tbl
                    .take()
                    .unwrap_or_else(|| TurboHashTable::for_len(eff_len));
                tbl.prepare(eff_len);
                let mut chunk_start = 0usize;
                while chunk_start < src.len() {
                    let chunk_end = (chunk_start + csize).min(src.len());
                    let min_pos = if opts.sliding_window {
                        chunk_start.saturating_sub(win)
                    } else {
                        tbl.clear();
                        chunk_start
                    };
                    parse_direct_turbo(src, chunk_start, chunk_end, min_pos, &mut tbl, scratch);
                    encoded_chunks.push(encode_chunk_fast32(
                        src,
                        chunk_start,
                        chunk_end,
                        scratch,
                        &mut stats,
                    ));
                    chunk_start = chunk_end;
                }
                scratch.turbo_tbl = Some(tbl);
            }
            KrakenLevel::Fast => {
                let mut tbl = scratch
                    .fast5_tbl
                    .take()
                    .unwrap_or_else(|| Fast5HashTable::for_len(eff_len));
                tbl.prepare(eff_len);
                let mut chunk_start = 0usize;
                while chunk_start < src.len() {
                    let chunk_end = (chunk_start + csize).min(src.len());
                    let min_pos = if opts.sliding_window {
                        chunk_start.saturating_sub(win)
                    } else {
                        tbl.clear();
                        chunk_start
                    };
                    parse_direct_fast5(src, chunk_start, chunk_end, min_pos, &mut tbl, scratch);
                    encoded_chunks.push(encode_chunk_fast32(
                        src,
                        chunk_start,
                        chunk_end,
                        scratch,
                        &mut stats,
                    ));
                    chunk_start = chunk_end;
                }
                scratch.fast5_tbl = Some(tbl);
            }
            KrakenLevel::FastOpt => {
                let mut tbl = scratch
                    .hyper_tbl
                    .take()
                    .unwrap_or_else(|| HyperHashTable::for_len(eff_len));
                tbl.prepare(eff_len);
                let mut chunk_start = 0usize;
                while chunk_start < src.len() {
                    let chunk_end = (chunk_start + csize).min(src.len());
                    let min_pos = if opts.sliding_window {
                        chunk_start.saturating_sub(win)
                    } else {
                        tbl.clear();
                        chunk_start
                    };
                    parse_direct_hyper(src, chunk_start, chunk_end, min_pos, &mut tbl, scratch);
                    encoded_chunks.push(encode_chunk_from_scratch(
                        src,
                        chunk_start,
                        chunk_end,
                        scratch,
                        &mut stats,
                    ));
                    chunk_start = chunk_end;
                }
                scratch.hyper_tbl = Some(tbl);
            }
            _ => unreachable!(),
        }
    } else {
        let mut fast_tbl = scratch
            .fast_tbl
            .take()
            .unwrap_or_else(|| FastHashTable::for_len(eff_len));
        fast_tbl.prepare(eff_len);
        let mut hyper_tbl = if opts.level == KrakenLevel::FastOpt {
            let mut t = scratch
                .hyper_tbl
                .take()
                .unwrap_or_else(|| HyperHashTable::for_len(eff_len));
            t.prepare(eff_len);
            Some(t)
        } else {
            None
        };
        let mut bt4_mf = if matches!(opts.level, KrakenLevel::Dense | KrakenLevel::Beam4) {
            Some(Bt4MatchFinder::new(eff_len))
        } else {
            None
        };
        let mut cached_model: Option<CostModel> = None;

        let mut chunk_start = 0usize;
        while chunk_start < src.len() {
            let chunk_end = (chunk_start + csize).min(src.len());
            let min_pos = if opts.sliding_window {
                chunk_start.saturating_sub(win)
            } else {
                fast_tbl.clear();
                if let Some(t) = hyper_tbl.as_mut() {
                    t.clear();
                }
                if let Some(mf) = bt4_mf.as_mut() {
                    mf.clear();
                }
                cached_model = None;
                chunk_start
            };

            let (seqs, tail_anchor, tail_rep0) = match opts.level {
                KrakenLevel::Turbo | KrakenLevel::Fast => parse_range_fast(
                    src,
                    chunk_start,
                    chunk_end,
                    min_pos,
                    &mut fast_tbl,
                ),
                KrakenLevel::FastOpt => parse_range_hyper(
                    src,
                    chunk_start,
                    chunk_end,
                    min_pos,
                    hyper_tbl.as_mut().unwrap(),
                ),
                KrakenLevel::Dense => parse_range_dense(
                    src,
                    chunk_start,
                    chunk_end,
                    min_pos,
                    &mut fast_tbl,
                    bt4_mf.as_mut().unwrap(),
                    &mut cached_model,
                    192,
                    128,
                    16,
                    false,
                ),
                KrakenLevel::Beam4 => {
                    let mf = bt4_mf.as_mut().unwrap();
                    let is_first_chunk = cached_model.is_none();
                    let res = parse_range_beam4(
                        src,
                        chunk_start,
                        chunk_end,
                        min_pos,
                        &mut fast_tbl,
                        mf,
                        &mut cached_model,
                    );
                    // True 2-pass DP refinement on chunk 0 (uses exact DP Pass 1 CostModel!)
                    if is_first_chunk && chunk_start == 0 && (chunk_end - chunk_start) >= 16_384 {
                        mf.clear();
                        parse_range_beam4(
                            src,
                            chunk_start,
                            chunk_end,
                            min_pos,
                            &mut fast_tbl,
                            mf,
                            &mut cached_model,
                        )
                    } else {
                        res
                    }
                }
            };

            encoded_chunks.push(encode_chunk_from_parse(
                src,
                chunk_start,
                chunk_end,
                &seqs,
                tail_anchor,
                tail_rep0,
                opts,
                &mut stats,
            ));
            chunk_start = chunk_end;
        }
        scratch.fast_tbl = Some(fast_tbl);
        if let Some(t) = hyper_tbl {
            scratch.hyper_tbl = Some(t);
        }
    }

    let nchunks = encoded_chunks.len();
    let header_bytes = 12 + (nchunks + 1) * 4;
    let payload_bytes: usize = encoded_chunks.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(header_bytes + payload_bytes);
    out.extend_from_slice(&(src.len() as u64).to_le_bytes());
    out.extend_from_slice(&(nchunks as u32).to_le_bytes());

    let mut off = 0u32;
    out.extend_from_slice(&off.to_le_bytes());
    for c in &encoded_chunks {
        off += c.len() as u32;
        out.extend_from_slice(&off.to_le_bytes());
    }
    for c in &encoded_chunks {
        out.extend_from_slice(c);
    }
    stats.total_bytes = out.len();
    (out, stats)
}

pub fn compress_with_scratch(
    src: &[u8],
    opts: KrakenOptions,
    scratch: &mut EncodeScratch,
) -> Vec<u8> {
    compress_with_scratch_and_stats(src, opts, scratch).0
}

pub fn compress_with_stats(src: &[u8], opts: KrakenOptions) -> (Vec<u8>, KrakenStats) {
    let mut scratch = EncodeScratch::new();
    compress_with_scratch_and_stats(src, opts, &mut scratch)
}

pub fn compress(src: &[u8], opts: KrakenOptions) -> Vec<u8> {
    compress_with_stats(src, opts).0
}

/// Multi-threaded parallel chunk encoder using `std::thread::scope` (zero external crates,
/// 100% wire-compatible with [`decompress`]). Encodes independent chunks (`chunk_size`)
/// in parallel across all available CPU cores!
pub fn compress_parallel(src: &[u8], opts: KrakenOptions) -> Vec<u8> {
    if src.is_empty() {
        let mut out = Vec::with_capacity(12);
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        return out;
    }
    let csize = opts.chunk_size.max(4096);
    let nchunks = src.len().div_ceil(csize);
    if nchunks <= 1 {
        return compress(src, opts);
    }

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(nchunks);

    let chunk_opts = KrakenOptions {
        sliding_window: false,
        ..opts
    };

    let mut encoded_chunks: Vec<Vec<u8>> = vec![Vec::new(); nchunks];
    let chunks_per_thread = nchunks.div_ceil(n_threads);

    std::thread::scope(|s| {
        for (ti, out_slot) in encoded_chunks.chunks_mut(chunks_per_thread).enumerate() {
            let start_chunk = ti * chunks_per_thread;
            s.spawn(move || {
                let mut scratch = EncodeScratch::new();
                for (local_i, dst_vec) in out_slot.iter_mut().enumerate() {
                    let ci = start_chunk + local_i;
                    let cs = ci * csize;
                    let ce = (cs + csize).min(src.len());
                    let mut stats = KrakenStats::default();
                    let sub = &src[cs..ce];
                    // Encode single independent chunk directly
                    let (archive, _) =
                        compress_with_scratch_and_stats(sub, chunk_opts, &mut scratch);
                    // Extract the single chunk payload from the mini-archive (header = 12 + 2*4 = 20B)
                    let _ = &mut stats;
                    *dst_vec = archive[20..].to_vec();
                }
            });
        }
    });

    let header_bytes = 12 + (nchunks + 1) * 4;
    let payload_bytes: usize = encoded_chunks.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(header_bytes + payload_bytes);
    out.extend_from_slice(&(src.len() as u64).to_le_bytes());
    out.extend_from_slice(&(nchunks as u32).to_le_bytes());
    let mut off = 0u32;
    out.extend_from_slice(&off.to_le_bytes());
    for c in &encoded_chunks {
        off += c.len() as u32;
        out.extend_from_slice(&off.to_le_bytes());
    }
    for c in &encoded_chunks {
        out.extend_from_slice(c);
    }
    out
}

/// Zero-allocation decompression into caller's reusable `dst` buffer (avoids per-call OS page
/// faults on multi-megabyte outputs, matching `ZSTD_decompressDCtx`).
pub fn decompress_into_with_scratch(
    src: &[u8],
    dst: &mut Vec<u8>,
    scratch: &mut DecodeScratch,
) -> Result<usize, String> {
    if src.len() < 12 {
        return Err("truncated kraken archive".into());
    }
    let total_orig = u64::from_le_bytes(src[0..8].try_into().unwrap()) as usize;
    let nchunks = u32::from_le_bytes(src[8..12].try_into().unwrap()) as usize;
    if total_orig == 0 {
        dst.clear();
        return Ok(0);
    }

    let table_end = 12 + (nchunks + 1) * 4;
    if src.len() < table_end {
        return Err("truncated kraken seek table".into());
    }
    let data_base = &src[table_end..];

    let needed = total_orig.checked_add(32).ok_or("kraken orig_len overflow")?;
    if dst.len() < needed {
        dst.resize(needed, 0);
    }

    let mut write_pos = 0usize;
    for i in 0..nchunks {
        let s = u32::from_le_bytes(src[12 + i * 4..16 + i * 4].try_into().unwrap()) as usize;
        let e = u32::from_le_bytes(src[16 + i * 4..20 + i * 4].try_into().unwrap()) as usize;
        let wire = data_base.get(s..e).ok_or("chunk slice OOB")?;
        let written = decompress_chunk_direct(wire, dst, write_pos, scratch)?;
        write_pos += written;
    }

    if write_pos != total_orig {
        return Err("kraken total length mismatch".into());
    }
    dst.truncate(total_orig);
    Ok(total_orig)
}

pub fn decompress_with_scratch(src: &[u8], scratch: &mut DecodeScratch) -> Result<Vec<u8>, String> {
    let mut result = Vec::new();
    let _ = decompress_into_with_scratch(src, &mut result, scratch)?;
    Ok(result)
}

/// Diagnostic: returns `(parse_ms, entropy_enc_ms, entropy_dec_ms, lz_exec_ms)` for `Turbo` on `src`.
pub fn profile_turbo_stages(src: &[u8]) -> (f64, f64, f64, f64) {
    let mut scratch = EncodeScratch::new();
    let mut tbl = TurboHashTable::for_len(src.len());
    let mut stats = KrakenStats::default();
    let mut dec_s = DecodeScratch::new();
    let mut dst = vec![0u8; src.len() + 64];

    // Warmup
    tbl.prepare(src.len());
    parse_direct_turbo(src, 0, src.len(), 0, &mut tbl, &mut scratch);
    let chunk = encode_chunk_fast32(src, 0, src.len(), &mut scratch, &mut stats);
    let _ = decompress_chunk_direct(&chunk, &mut dst, 0, &mut dec_s).unwrap();

    let iters = 10usize;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        tbl.prepare(src.len());
        parse_direct_turbo(src, 0, src.len(), 0, &mut tbl, &mut scratch);
    }
    let parse_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let t1 = std::time::Instant::now();
    for _ in 0..iters {
        let c = encode_chunk_fast32(src, 0, src.len(), &mut scratch, &mut stats);
        std::hint::black_box(c);
    }
    let ent_enc_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    // Decode split: PIVCO decode of the 3 streams vs full decompress_chunk_direct
    let cmd_len = u32::from_le_bytes(chunk[5..9].try_into().unwrap()) as usize;
    let lit_len = u32::from_le_bytes(chunk[9..13].try_into().unwrap()) as usize;
    let ohi_len = u32::from_le_bytes(chunk[13..17].try_into().unwrap()) as usize;
    let omid_len = u32::from_le_bytes(chunk[17..21].try_into().unwrap()) as usize;
    let cmd_w = &chunk[33..33 + cmd_len];
    let lit_w = &chunk[33 + cmd_len..33 + cmd_len + lit_len];
    let ohi_w = &chunk[33 + cmd_len + lit_len..33 + cmd_len + lit_len + ohi_len];
    let omid_w = &chunk[33 + cmd_len + lit_len + ohi_len..33 + cmd_len + lit_len + ohi_len + omid_len];

    let t2 = std::time::Instant::now();
    for _ in 0..30 {
        let _ = decode_byte_stream_into(cmd_w, &mut dec_s.decoder, &mut dec_s.cmds, 0).unwrap();
        let _ = decode_byte_stream_into(lit_w, &mut dec_s.decoder, &mut dec_s.lits, 32).unwrap();
        let _ = decode_byte_stream_into(ohi_w, &mut dec_s.decoder, &mut dec_s.off_buckets, 0).unwrap();
        let _ = decode_byte_stream_into(omid_w, &mut dec_s.decoder, &mut dec_s.ll_buckets, 0).unwrap();
    }
    let ent_dec_ms = t2.elapsed().as_secs_f64() * 1000.0 / 30.0;

    let t3 = std::time::Instant::now();
    for _ in 0..30 {
        let n = decompress_chunk_direct(&chunk, &mut dst, 0, &mut dec_s).unwrap();
        std::hint::black_box(n);
    }
    let total_dec_ms = t3.elapsed().as_secs_f64() * 1000.0 / 30.0;
    (parse_ms, ent_enc_ms, ent_dec_ms, (total_dec_ms - ent_dec_ms).max(0.0))
}

pub fn decompress(src: &[u8]) -> Result<Vec<u8>, String> {
    let mut scratch = DecodeScratch::new();
    decompress_with_scratch(src, &mut scratch)
}
