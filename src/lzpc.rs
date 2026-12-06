//! LZPC: High-speed Pareto-optimal lossless compression combining LZ77 + PIVCO wavelet-tree entropy coding.
//!
//! Round 8 Architecture (`MODE_FAST_LOG`):
//! - 256 KiB chunks with continuous 1 MiB sliding window across the frame.
//! - Unified **21-symbol Pow2 Log-Bucket Offsets** (`k = 0..=19` for `1..=1,048,575`, `k = 20` = `rep0`
//!   with 0 raw bits!):
//!   - `off_log` has only 21 symbols -> 5-level PIVCO-PH tree (2x faster encode & decode than 256-sym `off_hi`!)
//!   - Saves 2-5 bits/offset on short/medium distances AND 10-18 bits on every `rep0` match!
//!   - Unpacked branchlessly (`csel` for `rep0`) into a flat, directly addressable `off32: Vec<u32>` array
//!     while tracking `max_off` — when `max_off <= out_base`, ALL offset bounds checks are hoisted out
//!     of the entire chunk's LZ execution loop!
//! - ZXC-style 4-sequence batched LZ execution loop with single headroom check per 4 sequences.

use pivco::{ByteDecoder, ByteEncoder, ByteOptions};

use crate::kraken_lz::{self, DecodeScratch, EncodeScratch, KrakenOptions};
use crate::simd_copy::{copy_match_simd, wildcopy_16};

const MAGIC: [u8; 4] = *b"LZP8";
const MODE_KRAKEN: u8 = 0;
const MODE_FAST_LOG: u8 = 1;

const CHUNK_SIZE: usize = 256 * 1024;
const MAX_OFFSET: usize = (1 << 20) - 1; // 1 MiB sliding window
const MAX_FRAME_LEN: usize = (u32::MAX as usize) / 2;

const HASH_BITS: usize = 14; // 16,384 × u32 = 64 KiB (100% L1D-resident!)
const HASH_SIZE: usize = 1 << HASH_BITS;
const HASH_SHIFT: u32 = 64 - HASH_BITS as u32;

const PRIME5: u64 = 889_523_592_379;
const PRIME7: u64 = 582_958_181_504_546_27;

const REP0_SYM: u8 = 20;
const MAX_LOG_SYM: usize = 20;

const OFF_EBITS: [u8; 21] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 0,
];
const OFF_BASE: [u32; 21] = [
    1 << 0,
    1 << 1,
    1 << 2,
    1 << 3,
    1 << 4,
    1 << 5,
    1 << 6,
    1 << 7,
    1 << 8,
    1 << 9,
    1 << 10,
    1 << 11,
    1 << 12,
    1 << 13,
    1 << 14,
    1 << 15,
    1 << 16,
    1 << 17,
    1 << 18,
    1 << 19,
    0,
];
const OFF_MASK: [u64; 21] = [
    (1u64 << 0) - 1,
    (1u64 << 1) - 1,
    (1u64 << 2) - 1,
    (1u64 << 3) - 1,
    (1u64 << 4) - 1,
    (1u64 << 5) - 1,
    (1u64 << 6) - 1,
    (1u64 << 7) - 1,
    (1u64 << 8) - 1,
    (1u64 << 9) - 1,
    (1u64 << 10) - 1,
    (1u64 << 11) - 1,
    (1u64 << 12) - 1,
    (1u64 << 13) - 1,
    (1u64 << 14) - 1,
    (1u64 << 15) - 1,
    (1u64 << 16) - 1,
    (1u64 << 17) - 1,
    (1u64 << 18) - 1,
    (1u64 << 19) - 1,
    0,
];

/// LZPC compression presets spanning the speed/ratio Pareto frontier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    /// Fastest preset: 14-bit 7-byte rolling-pair hash + 1 MiB window + log-bucket offsets + PIVCO-PH.
    Turbo,
    /// Balanced fast preset: 14-bit 5-byte rolling-pair hash + free retained-cand lazy + log-bucket offsets + PIVCO-PH.
    Fast,
    /// High-ratio fast-decode preset: Kraken-FastOpt with PIVCO.
    Balanced,
    /// Dense preset: Kraken-Dense with PIVCO.
    Dense,
}

#[inline(always)]
fn hash5(v8: u64) -> usize {
    (((v8 << 24).wrapping_mul(PRIME5)) >> HASH_SHIFT) as usize
}

#[inline(always)]
fn hash7(v8: u64) -> usize {
    (((v8 << 8).wrapping_mul(PRIME7)) >> HASH_SHIFT) as usize
}

#[inline(always)]
unsafe fn match_len_fast(base: *const u8, mut a: usize, mut b: usize, limit: usize) -> usize {
    let start = b;
    while b + 8 <= limit {
        let va = unsafe { core::ptr::read_unaligned(base.add(a).cast::<u64>()) };
        let vb = unsafe { core::ptr::read_unaligned(base.add(b).cast::<u64>()) };
        let diff = va ^ vb;
        if diff != 0 {
            #[cfg(target_endian = "little")]
            let tz = (diff.trailing_zeros() >> 3) as usize;
            #[cfg(target_endian = "big")]
            let tz = (diff.leading_zeros() >> 3) as usize;
            return (b - start) + tz;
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
fn push_varlen(dst: &mut Vec<u8>, extra: usize) {
    if extra < 254 {
        dst.push(extra as u8);
    } else if extra - 254 <= 65_535 {
        dst.push(254);
        dst.extend_from_slice(&((extra - 254) as u16).to_le_bytes());
    } else {
        dst.push(255);
        dst.extend_from_slice(&(extra as u32).to_le_bytes());
    }
}

#[inline(always)]
fn read_varlen(src: &[u8], idx: &mut usize) -> Result<usize, String> {
    if *idx >= src.len() {
        return Err("lzpc varlen OOB".into());
    }
    let b = unsafe { *src.get_unchecked(*idx) };
    *idx += 1;
    if b < 254 {
        Ok(b as usize)
    } else if b == 254 {
        if *idx + 2 > src.len() {
            return Err("lzpc varlen u16 OOB".into());
        }
        let v = u16::from_le_bytes(unsafe {
            [*src.get_unchecked(*idx), *src.get_unchecked(*idx + 1)]
        }) as usize;
        *idx += 2;
        Ok(254 + v)
    } else {
        if *idx + 4 > src.len() {
            return Err("lzpc varlen u32 OOB".into());
        }
        let v = u32::from_le_bytes(unsafe {
            [
                *src.get_unchecked(*idx),
                *src.get_unchecked(*idx + 1),
                *src.get_unchecked(*idx + 2),
                *src.get_unchecked(*idx + 3),
            ]
        }) as usize;
        *idx += 4;
        Ok(v)
    }
}

#[inline]
fn looks_entropy_compressible(data: &[u8]) -> bool {
    let n = data.len();
    if n < 64 {
        return false;
    }
    if n <= 1024 {
        return true;
    }
    let mut counts = [0u16; 256];
    let step = n >> 9;
    let ptr = data.as_ptr();
    let mut i = 0usize;
    let mut samples = 0u32;
    while i < n && samples < 512 {
        let b = unsafe { *ptr.add(i) } as usize;
        counts[b] += 1;
        i += step;
        samples += 1;
    }
    let mut distinct = 0u32;
    let mut sum_sq = 0u32;
    for &c in &counts {
        if c > 0 {
            distinct += 1;
            let cu = c as u32;
            sum_sq += cu * cu;
        }
    }
    !(distinct >= 210 && sum_sq < 2000)
}

#[inline]
fn is_all_equal(data: &[u8]) -> bool {
    if data.is_empty() {
        return false;
    }
    let first = data[0];
    let word = u64::from_ne_bytes([first; 8]);
    let mut i = 0usize;
    let ptr = data.as_ptr();
    let n = data.len();
    while i + 8 <= n {
        if unsafe { core::ptr::read_unaligned(ptr.add(i).cast::<u64>()) } != word {
            return false;
        }
        i += 8;
    }
    while i < n {
        if unsafe { *ptr.add(i) } != first {
            return false;
        }
        i += 1;
    }
    true
}

#[inline]
fn encode_stream_pivco_gated(
    data: &[u8],
    min_save_pct: usize,
    enc: &mut ByteEncoder,
    out: &mut Vec<u8>,
) {
    out.clear();
    if data.len() < 64 || !looks_entropy_compressible(data) {
        out.push(0);
        out.extend_from_slice(data);
        return;
    }
    out.push(1);
    enc.compress_into(data, ByteOptions::ph().with_segment_blocks(0), out)
        .expect("pivco ph compress_into");
    let max_allowed = data.len() - (data.len() * min_save_pct) / 100;
    if out.len() >= max_allowed + 1 {
        out.clear();
        out.push(0);
        out.extend_from_slice(data);
    }
}

#[inline]
fn decode_stream_borrow_or_into<'a>(
    wire: &'a [u8],
    dec: &mut ByteDecoder,
    out: &'a mut Vec<u8>,
    slack: usize,
) -> Result<(&'a [u8], usize), String> {
    let (&mode, payload) = wire.split_first().ok_or("lzpc empty stream")?;
    match mode {
        0 => {
            if slack == 0 {
                Ok((payload, payload.len()))
            } else {
                let n = payload.len();
                out.clear();
                out.reserve(n + slack);
                unsafe {
                    core::ptr::copy_nonoverlapping(payload.as_ptr(), out.as_mut_ptr(), n);
                    core::ptr::write_bytes(out.as_mut_ptr().add(n), 0, slack);
                    out.set_len(n + slack);
                }
                Ok((&out[..], n))
            }
        }
        1 => {
            let n = pivco::decompressed_len(payload).map_err(|e| format!("pivco len: {e}"))?
                as usize;
            out.clear();
            out.reserve(n + slack);
            let dst_slice = unsafe { core::slice::from_raw_parts_mut(out.as_mut_ptr(), n) };
            dec.decompress_into(payload, dst_slice)
                .map_err(|e| format!("pivco dec: {e}"))?;
            unsafe {
                if slack > 0 {
                    core::ptr::write_bytes(out.as_mut_ptr().add(n), 0, slack);
                }
                out.set_len(n + slack);
            }
            Ok((&out[..], n))
        }
        _ => Err(format!("lzpc unknown stream mode {mode}")),
    }
}

/// Fast 4x-unrolled branchless log-bucket offset unpacker with `k == 20` (`rep0`) resolution.
/// Returns `max_off` (largest offset in the chunk) so the caller can hoist ALL offset bounds checks
/// when `max_off <= out_base`!
#[inline]
fn unpack_log_offsets(
    off_log: &[u8],
    off_raw: &[u8],
    out: &mut Vec<u32>,
) -> Result<usize, String> {
    let n = off_log.len();
    out.clear();
    if n == 0 {
        return Ok(0);
    }
    if off_raw.len() < 8 {
        return Err("lzpc truncated off_raw".into());
    }

    // Validate symbols and total bit budget in one fast linear pass
    let mut max_sym = 0u8;
    let mut total_bits = 0usize;
    for &b in off_log {
        max_sym = max_sym.max(b);
    }
    if usize::from(max_sym) > MAX_LOG_SYM {
        return Err("lzpc invalid off_log symbol".into());
    }
    for &b in off_log {
        total_bits += usize::from(unsafe { *OFF_EBITS.get_unchecked(b as usize) });
    }
    if (total_bits >> 3) + 8 > off_raw.len() {
        return Err("lzpc off_raw bit budget OOB".into());
    }

    out.reserve(n + 4);
    let raw_ptr = off_raw.as_ptr();
    let dst_ptr = out.as_mut_ptr();
    let log_ptr = off_log.as_ptr();

    let mut bit_pos = 0usize;
    let mut rep0 = 1u32;
    let mut max_off = 0u32;
    let mut i = 0usize;

    while i + 4 <= n {
        unsafe {
            let k0 = *log_ptr.add(i) as usize;
            let k1 = *log_ptr.add(i + 1) as usize;
            let k2 = *log_ptr.add(i + 2) as usize;
            let k3 = *log_ptr.add(i + 3) as usize;

            let eb0 = *OFF_EBITS.get_unchecked(k0) as usize;
            let eb1 = *OFF_EBITS.get_unchecked(k1) as usize;
            let eb2 = *OFF_EBITS.get_unchecked(k2) as usize;
            let eb3 = *OFF_EBITS.get_unchecked(k3) as usize;

            let bp0 = bit_pos;
            let bp1 = bp0 + eb0;
            let bp2 = bp1 + eb1;
            let bp3 = bp2 + eb2;
            bit_pos = bp3 + eb3;

            let w0 = raw_ptr.add(bp0 >> 3).cast::<u64>().read_unaligned().to_le();
            let w1 = raw_ptr.add(bp1 >> 3).cast::<u64>().read_unaligned().to_le();
            let w2 = raw_ptr.add(bp2 >> 3).cast::<u64>().read_unaligned().to_le();
            let w3 = raw_ptr.add(bp3 >> 3).cast::<u64>().read_unaligned().to_le();

            let r0 = ((w0 >> (bp0 & 7)) & *OFF_MASK.get_unchecked(k0)) as u32;
            let r1 = ((w1 >> (bp1 & 7)) & *OFF_MASK.get_unchecked(k1)) as u32;
            let r2 = ((w2 >> (bp2 & 7)) & *OFF_MASK.get_unchecked(k2)) as u32;
            let r3 = ((w3 >> (bp3 & 7)) & *OFF_MASK.get_unchecked(k3)) as u32;

            let b0 = *OFF_BASE.get_unchecked(k0);
            let b1 = *OFF_BASE.get_unchecked(k1);
            let b2 = *OFF_BASE.get_unchecked(k2);
            let b3 = *OFF_BASE.get_unchecked(k3);

            // Branchless `csel` rep0 resolution (b == 0 iff k == REP0_SYM)!
            let o0 = if b0 == 0 { rep0 } else { b0 | r0 };
            rep0 = o0;
            let o1 = if b1 == 0 { rep0 } else { b1 | r1 };
            rep0 = o1;
            let o2 = if b2 == 0 { rep0 } else { b2 | r2 };
            rep0 = o2;
            let o3 = if b3 == 0 { rep0 } else { b3 | r3 };
            rep0 = o3;

            *dst_ptr.add(i) = o0;
            *dst_ptr.add(i + 1) = o1;
            *dst_ptr.add(i + 2) = o2;
            *dst_ptr.add(i + 3) = o3;

            max_off = max_off.max(o0).max(o1).max(o2).max(o3);
        }
        i += 4;
    }

    while i < n {
        unsafe {
            let k = *log_ptr.add(i) as usize;
            let eb = *OFF_EBITS.get_unchecked(k) as usize;
            let w = raw_ptr.add(bit_pos >> 3).cast::<u64>().read_unaligned().to_le();
            let r = ((w >> (bit_pos & 7)) & *OFF_MASK.get_unchecked(k)) as u32;
            bit_pos += eb;
            let b = *OFF_BASE.get_unchecked(k);
            let o = if b == 0 { rep0 } else { b | r };
            rep0 = o;
            *dst_ptr.add(i) = o;
            max_off = max_off.max(o);
        }
        i += 1;
    }

    unsafe {
        out.set_len(n);
    }
    Ok(max_off as usize)
}

struct FastLogEncodeScratch {
    ht: Vec<u32>,
    epoch: u32,
    tokens: Vec<u8>,
    lits: Vec<u8>,
    off_log: Vec<u8>,
    off_raw: Vec<u8>,
    ll_ex: Vec<u8>,
    ml_ex: Vec<u8>,
    tok_wire: Vec<u8>,
    lit_wire: Vec<u8>,
    olog_wire: Vec<u8>,
    pivco_enc: ByteEncoder,
}

impl FastLogEncodeScratch {
    fn new() -> Self {
        Self {
            ht: vec![0u32; HASH_SIZE],
            epoch: 1,
            tokens: Vec::with_capacity(CHUNK_SIZE / 4 + 16),
            lits: Vec::with_capacity(CHUNK_SIZE + 64),
            off_log: Vec::with_capacity(CHUNK_SIZE / 4 + 16),
            off_raw: Vec::with_capacity(CHUNK_SIZE / 2 + 64),
            ll_ex: Vec::with_capacity(CHUNK_SIZE / 16),
            ml_ex: Vec::with_capacity(CHUNK_SIZE / 16),
            tok_wire: Vec::with_capacity(CHUNK_SIZE / 4),
            lit_wire: Vec::with_capacity(CHUNK_SIZE + 64),
            olog_wire: Vec::with_capacity(CHUNK_SIZE / 4),
            pivco_enc: ByteEncoder::new(),
        }
    }

    #[inline]
    fn begin_frame(&mut self, src_len: usize) -> u32 {
        assert!(src_len <= MAX_FRAME_LEN, "lzpc frame exceeds max supported length");
        let need = (src_len as u64) + 16;
        if (self.epoch as u64) + need >= (u32::MAX as u64) {
            self.ht.fill(0);
            self.epoch = 1;
        }
        let base = self.epoch;
        self.epoch = base.wrapping_add(src_len as u32 + 1);
        base
    }

    #[inline]
    fn prepare_chunk(&mut self, chunk_len: usize) {
        self.tokens.clear();
        self.lits.clear();
        self.off_log.clear();
        self.off_raw.clear();
        self.ll_ex.clear();
        self.ml_ex.clear();
        let max_seqs = chunk_len / 4 + 16;
        if self.tokens.capacity() < max_seqs {
            self.tokens.reserve(max_seqs);
        }
        if self.off_log.capacity() < max_seqs {
            self.off_log.reserve(max_seqs);
        }
        if self.off_raw.capacity() < max_seqs * 3 + 32 {
            self.off_raw.reserve(max_seqs * 3 + 32);
        }
        if self.lits.capacity() < chunk_len + 64 {
            self.lits.reserve(chunk_len + 64);
        }
    }
}

/// Zstd-inspired rolling adjacent-pair LZ77 parser emitting 21-symbol log-bucket offsets + bitpacked raw bits.
fn parse_chunk_rolling<const USE_HASH7: bool>(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    epoch: u32,
    s: &mut FastLogEncodeScratch,
) {
    let chunk_len = chunk_end - chunk_start;
    s.prepare_chunk(chunk_len);
    if chunk_len <= 16 {
        s.lits.extend_from_slice(&src[chunk_start..chunk_end]);
        return;
    }

    let base = src.as_ptr();
    let ht = s.ht.as_mut_ptr();
    let limit = chunk_end - 16;
    let match_limit = chunk_end - 4;
    let epoch_u = epoch as usize;

    let tok_base = s.tokens.as_mut_ptr();
    let lit_base = s.lits.as_mut_ptr();
    let olog_base = s.off_log.as_mut_ptr();
    let oraw_base = s.off_raw.as_mut_ptr();
    let mut n_tok = 0usize;
    let mut n_lit = 0usize;
    let mut raw_bytes = 0usize;
    let mut bit_acc = 0u64;
    let mut bit_cnt = 0u32;

    let mut anchor = chunk_start;
    let mut pos = chunk_start;
    if pos == 0 {
        unsafe {
            let v0 = core::ptr::read_unaligned(base.cast::<u64>());
            let h0 = if USE_HASH7 { hash7(v0) } else { hash5(v0) };
            *ht.add(h0) = epoch;
        }
        pos = 1;
    }

    let mut rep0 = 1usize;
    let skip_shift = if USE_HASH7 { 4u32 } else { 5u32 };

    while pos + 2 < limit {
        let mut misses = 0usize;
        let mut m_pos = 0usize;
        let mut m_cand = 0usize;
        let mut m_len = 0usize;

        while pos + 2 < limit {
            let p0 = pos;
            let p1 = pos + 1;

            let v0 = unsafe { core::ptr::read_unaligned(base.add(p0).cast::<u64>()) };
            let v1 = unsafe { core::ptr::read_unaligned(base.add(p1).cast::<u64>()) };
            let h0 = if USE_HASH7 { hash7(v0) } else { hash5(v0) };
            let h1 = if USE_HASH7 { hash7(v1) } else { hash5(v1) };

            let raw0 = unsafe { *ht.add(h0) };
            let raw1 = unsafe { *ht.add(h1) };
            unsafe {
                *ht.add(h0) = epoch + p0 as u32;
                *ht.add(h1) = epoch + p1 as u32;
            }

            // 1. Fast rep0 check at p1 (1 compare, 0 raw offset bits!)
            if rep0 <= p1 {
                let cr = p1 - rep0;
                if unsafe { core::ptr::read_unaligned(base.add(cr).cast::<u32>()) } == (v1 as u32) {
                    m_pos = p1;
                    m_cand = cr;
                    m_len = 4 + unsafe { match_len_fast(base, cr + 4, p1 + 4, match_limit) };
                    break;
                }
            }

            // 2. Check candidate at p0
            if raw0 >= epoch {
                let c0 = (raw0 as usize) - epoch_u;
                let off0 = p0 - c0;
                if off0 > 0
                    && off0 <= MAX_OFFSET
                    && unsafe { core::ptr::read_unaligned(base.add(c0).cast::<u32>()) }
                        == (v0 as u32)
                {
                    let ml0 = 4 + unsafe { match_len_fast(base, c0 + 4, p0 + 4, match_limit) };
                    let ok0 = ml0 >= 5 || off0 <= 65_535;
                    if ok0 {
                        m_pos = p0;
                        m_cand = c0;
                        m_len = ml0;
                        // FREE lazy-1 using the ALREADY-LOADED `raw1`!
                        if !USE_HASH7 && ml0 < 24 && raw1 >= epoch {
                            let c1 = (raw1 as usize) - epoch_u;
                            let off1 = p1 - c1;
                            if off1 > 0
                                && off1 <= MAX_OFFSET
                                && unsafe { core::ptr::read_unaligned(base.add(c1).cast::<u32>()) }
                                    == (v1 as u32)
                            {
                                let ml1 =
                                    4 + unsafe { match_len_fast(base, c1 + 4, p1 + 4, match_limit) };
                                if ml1 > ml0 + 1 {
                                    m_pos = p1;
                                    m_cand = c1;
                                    m_len = ml1;
                                }
                            }
                        }
                        break;
                    }
                }
            }

            // 3. Check candidate at p1
            if raw1 >= epoch {
                let c1 = (raw1 as usize) - epoch_u;
                let off1 = p1 - c1;
                if off1 > 0
                    && off1 <= MAX_OFFSET
                    && unsafe { core::ptr::read_unaligned(base.add(c1).cast::<u32>()) }
                        == (v1 as u32)
                {
                    let ml1 = 4 + unsafe { match_len_fast(base, c1 + 4, p1 + 4, match_limit) };
                    let ok1 = ml1 >= 5 || off1 <= 65_535;
                    if ok1 {
                        m_pos = p1;
                        m_cand = c1;
                        m_len = ml1;
                        break;
                    }
                }
            }

            misses += 2;
            pos += 2 + (misses >> skip_shift);
        }

        if m_len == 0 {
            break;
        }

        // Backward match extension
        let mut p = m_pos;
        let mut c = m_cand;
        unsafe {
            while p > anchor && c > 0 && *base.add(p - 1) == *base.add(c - 1) {
                p -= 1;
                c -= 1;
            }
        }
        let ml = m_len + (m_pos - p);
        let offset = p - c;
        let ll = p - anchor;

        if ll > 0 {
            unsafe {
                if ll <= 16 {
                    let v = core::ptr::read_unaligned(base.add(anchor).cast::<[u8; 16]>());
                    core::ptr::write_unaligned(lit_base.add(n_lit).cast::<[u8; 16]>(), v);
                } else {
                    core::ptr::copy_nonoverlapping(base.add(anchor), lit_base.add(n_lit), ll);
                }
            }
            n_lit += ll;
        }

        let ll_code = if ll < 15 {
            ll as u8
        } else {
            push_varlen(&mut s.ll_ex, ll - 15);
            15u8
        };
        let ml_m4 = ml - 4;
        let ml_code = if ml_m4 < 15 {
            ml_m4 as u8
        } else {
            push_varlen(&mut s.ml_ex, ml_m4 - 15);
            15u8
        };

        unsafe {
            *tok_base.add(n_tok) = (ll_code << 4) | ml_code;
            if offset == rep0 {
                *olog_base.add(n_tok) = REP0_SYM;
            } else {
                rep0 = offset;
                let o32 = offset as u32;
                let k = 31 - o32.leading_zeros();
                *olog_base.add(n_tok) = k as u8;
                let raw = (o32 & ((1u32 << k) - 1)) as u64;
                bit_acc |= raw << bit_cnt;
                bit_cnt += k;
                if bit_cnt >= 32 {
                    core::ptr::write_unaligned(
                        oraw_base.add(raw_bytes).cast::<u32>(),
                        (bit_acc as u32).to_le(),
                    );
                    raw_bytes += 4;
                    bit_acc >>= 32;
                    bit_cnt -= 32;
                }
            }
            n_tok += 1;
        }

        pos = p + ml;
        anchor = pos;
        if pos >= 2 && pos < limit {
            unsafe {
                let vp = core::ptr::read_unaligned(base.add(pos - 2).cast::<u64>());
                let hp = if USE_HASH7 { hash7(vp) } else { hash5(vp) };
                *ht.add(hp) = epoch + (pos - 2) as u32;
            }
        }
    }

    if anchor < chunk_end {
        let rem = chunk_end - anchor;
        unsafe {
            core::ptr::copy_nonoverlapping(base.add(anchor), lit_base.add(n_lit), rem);
        }
        n_lit += rem;
    }

    // Flush remaining bit_acc + 8 bytes zero padding for safe unaligned u64 reads during unpack
    unsafe {
        if bit_cnt > 0 {
            let nbytes = (bit_cnt as usize).div_ceil(8);
            let bytes = bit_acc.to_le_bytes();
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), oraw_base.add(raw_bytes), nbytes);
            raw_bytes += nbytes;
        }
        core::ptr::write_bytes(oraw_base.add(raw_bytes), 0, 8);
        raw_bytes += 8;

        s.tokens.set_len(n_tok);
        s.lits.set_len(n_lit);
        s.off_log.set_len(n_tok);
        s.off_raw.set_len(raw_bytes);
    }
}

fn encode_fast_log_chunk_into(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    epoch: u32,
    fast_mode: bool,
    s: &mut FastLogEncodeScratch,
    dst: &mut Vec<u8>,
) {
    let block = &src[chunk_start..chunk_end];

    if block.len() >= 16
        && block[0] == block[block.len() - 1]
        && block[0] == block[block.len() / 2]
        && is_all_equal(block)
    {
        dst.push(0x03);
        dst.extend_from_slice(&(block.len() as u32).to_le_bytes());
        dst.push(block[0]);
        return;
    }

    if fast_mode {
        parse_chunk_rolling::<false>(src, chunk_start, chunk_end, epoch, s);
    } else {
        parse_chunk_rolling::<true>(src, chunk_start, chunk_end, epoch, s);
    }

    if s.tokens.is_empty() || s.lits.len() > (block.len() * 63) / 64 {
        if looks_entropy_compressible(block) {
            encode_stream_pivco_gated(block, 2, &mut s.pivco_enc, &mut s.lit_wire);
            if s.lit_wire[0] == 1 && s.lit_wire.len() + 9 < block.len() + 5 {
                dst.push(0x02);
                dst.extend_from_slice(&(block.len() as u32).to_le_bytes());
                dst.extend_from_slice(&(s.lit_wire.len() as u32).to_le_bytes());
                dst.extend_from_slice(&s.lit_wire);
                return;
            }
        }
        dst.push(0x00);
        dst.extend_from_slice(&(block.len() as u32).to_le_bytes());
        dst.extend_from_slice(block);
        return;
    }

    encode_stream_pivco_gated(&s.tokens, 2, &mut s.pivco_enc, &mut s.tok_wire);
    encode_stream_pivco_gated(&s.lits, 2, &mut s.pivco_enc, &mut s.lit_wire);
    encode_stream_pivco_gated(&s.off_log, 2, &mut s.pivco_enc, &mut s.olog_wire);

    let header_len = 1 + 8 * 4;
    let total = header_len
        + s.tok_wire.len()
        + s.lit_wire.len()
        + s.olog_wire.len()
        + s.off_raw.len()
        + s.ll_ex.len()
        + s.ml_ex.len();

    if total >= block.len() + 5 {
        dst.push(0x00);
        dst.extend_from_slice(&(block.len() as u32).to_le_bytes());
        dst.extend_from_slice(block);
        return;
    }

    dst.reserve(total);
    dst.push(0x01);
    dst.extend_from_slice(&(block.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.tokens.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.tok_wire.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.lit_wire.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.olog_wire.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.off_raw.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.ll_ex.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.ml_ex.len() as u32).to_le_bytes());
    dst.extend_from_slice(&s.tok_wire);
    dst.extend_from_slice(&s.lit_wire);
    dst.extend_from_slice(&s.olog_wire);
    dst.extend_from_slice(&s.off_raw);
    dst.extend_from_slice(&s.ll_ex);
    dst.extend_from_slice(&s.ml_ex);
}

struct FastLogDecodeScratch {
    pivco_dec: ByteDecoder,
    tokens: Vec<u8>,
    lits: Vec<u8>,
    off_log: Vec<u8>,
    off32: Vec<u32>,
}

impl FastLogDecodeScratch {
    fn new() -> Self {
        Self {
            pivco_dec: ByteDecoder::new(),
            tokens: Vec::with_capacity(CHUNK_SIZE / 4),
            lits: Vec::with_capacity(CHUNK_SIZE + 32),
            off_log: Vec::with_capacity(CHUNK_SIZE / 4),
            off32: Vec::with_capacity(CHUNK_SIZE / 4),
        }
    }
}

/// Core Phase-2 LZ execution loop, const-generic on `HOISTED_OFF_OK`:
/// - When `HOISTED_OFF_OK == true` (`max_off <= out_base`): ZERO `off > cur_out` checks in the entire chunk!
/// - ZXC-style 4-sequence batched hot loop: proves headroom ONCE per 4 sequences, preloads 4 tokens & 4 offsets,
///   and handles inline escapes cleanly inside the batch!
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn execute_fast_log_lz<const HOISTED_OFF_OK: bool>(
    dst_ptr: *mut u8,
    out_base: usize,
    blen: usize,
    tokens: &[u8],
    lits: &[u8],
    lits_n: usize,
    off32: &[u32],
    ll_ex: &[u8],
    ml_ex: &[u8],
) -> Result<(), String> {
    let n_seqs = tokens.len();
    let lit_ptr = lits.as_ptr();
    let tok_ptr = tokens.as_ptr();
    let off_ptr = off32.as_ptr();

    let mut out_pos = out_base;
    let block_end = out_base + blen;
    let mut lit_pos = 0usize;
    let mut lle_i = 0usize;
    let mut mle_i = 0usize;
    let mut i = 0usize;

    // 4-sequence batched hot loop:
    // Each fast-path sequence consumes <= 14 lits and writes <= 30 bytes (14 + 16), plus 16B wildcopy slack.
    // So 4 sequences consume <= 56 lits (+16 slack = 72) and write <= 120 bytes (+16 slack = 136).
    if block_end >= out_pos + 144 && lits_n >= lit_pos + 80 {
        unsafe {
            let mut dst_p = dst_ptr.add(out_pos);
            let safe_dst_end = dst_ptr.add(block_end - 144);
            let mut lit_p = lit_ptr.add(lit_pos);
            let safe_lit_end = lit_ptr.add(lits_n - 80);
            let mut tok_p = tok_ptr;
            let tok_end4 = tok_ptr.add(n_seqs & !3);
            let mut off_p = off_ptr;

            while tok_p < tok_end4 && dst_p <= safe_dst_end && lit_p <= safe_lit_end {
                let t4 = core::ptr::read_unaligned(tok_p.cast::<u32>());
                tok_p = tok_p.add(4);
                let o0 = *off_p as usize;
                let o1 = *off_p.add(1) as usize;
                let o2 = *off_p.add(2) as usize;
                let o3 = *off_p.add(3) as usize;
                off_p = off_p.add(4);

                let mut w = t4;
                let offs = [o0, o1, o2, o3];
                let mut broke = false;

                for k in 0..4 {
                    let tok = (w & 0xFF) as u8;
                    w >>= 8;
                    let ll_code = (tok >> 4) as usize;
                    let ml_code = (tok & 0x0F) as usize;
                    let off = *offs.get_unchecked(k);

                    if ll_code < 15 && ml_code <= 12 {
                        let lv = core::ptr::read_unaligned(lit_p.cast::<[u8; 16]>());
                        core::ptr::write_unaligned(dst_p.cast::<[u8; 16]>(), lv);
                        lit_p = lit_p.add(ll_code);
                        dst_p = dst_p.add(ll_code);

                        if !HOISTED_OFF_OK {
                            let cur_out = dst_p.offset_from(dst_ptr) as usize;
                            if off == 0 || off > cur_out {
                                return Err("lzpc match offset OOB".into());
                            }
                        }
                        let ml = 4 + ml_code;
                        if off >= 16 {
                            let m0 = core::ptr::read_unaligned(dst_p.sub(off).cast::<[u8; 16]>());
                            core::ptr::write_unaligned(dst_p.cast::<[u8; 16]>(), m0);
                        } else {
                            copy_match_simd(dst_p, off, ml);
                        }
                        dst_p = dst_p.add(ml);
                    } else {
                        // Inline escape inside the batch!
                        let cur_lit = lit_p.offset_from(lit_ptr) as usize;
                        let cur_out = dst_p.offset_from(dst_ptr) as usize;
                        let ll = if ll_code < 15 {
                            ll_code
                        } else {
                            15 + read_varlen(ll_ex, &mut lle_i)?
                        };
                        if ll > 0 {
                            if cur_lit + ll > lits_n || cur_out + ll > block_end {
                                return Err("lzpc lit OOB".into());
                            }
                            wildcopy_16(dst_p, lit_p, ll);
                            lit_p = lit_p.add(ll);
                            dst_p = dst_p.add(ll);
                        }
                        let ml = if ml_code < 15 {
                            4 + ml_code
                        } else {
                            19 + read_varlen(ml_ex, &mut mle_i)?
                        };
                        let cur_out2 = dst_p.offset_from(dst_ptr) as usize;
                        if (!HOISTED_OFF_OK && (off == 0 || off > cur_out2))
                            || cur_out2 + ml > block_end
                        {
                            return Err("lzpc match OOB".into());
                        }
                        copy_match_simd(dst_p, off, ml);
                        dst_p = dst_p.add(ml);

                        // Re-verify remaining headroom before continuing the remaining items of this batch
                        if dst_p > safe_dst_end || lit_p > safe_lit_end {
                            tok_p = tok_p.sub(3 - k);
                            off_p = off_p.sub(3 - k);
                            broke = true;
                            break;
                        }
                    }
                }
                if broke {
                    break;
                }
            }

            out_pos = dst_p.offset_from(dst_ptr) as usize;
            lit_pos = lit_p.offset_from(lit_ptr) as usize;
            i = tok_p.offset_from(tok_ptr) as usize;
        }
    }

    // Checked tail sequences
    while i < n_seqs {
        let tok = unsafe { *tok_ptr.add(i) };
        let ll_code = (tok >> 4) as usize;
        let ml_code = (tok & 0x0F) as usize;
        let ll = if ll_code < 15 {
            ll_code
        } else {
            15 + read_varlen(ll_ex, &mut lle_i)?
        };
        if ll > 0 {
            if lit_pos + ll > lits_n || out_pos + ll > block_end {
                return Err("lzpc tail lit OOB".into());
            }
            unsafe {
                wildcopy_16(dst_ptr.add(out_pos), lit_ptr.add(lit_pos), ll);
            }
            lit_pos += ll;
            out_pos += ll;
        }
        let ml = if ml_code < 15 {
            4 + ml_code
        } else {
            19 + read_varlen(ml_ex, &mut mle_i)?
        };
        let off = unsafe { *off_ptr.add(i) as usize };
        if off == 0 || off > out_pos || out_pos + ml > block_end {
            return Err("lzpc tail match OOB".into());
        }
        unsafe {
            copy_match_simd(dst_ptr.add(out_pos), off, ml);
        }
        out_pos += ml;
        i += 1;
    }

    let rem = lits_n - lit_pos;
    if out_pos + rem != block_end {
        return Err("lzpc block tail mismatch".into());
    }
    if rem > 0 {
        unsafe {
            core::ptr::copy_nonoverlapping(lit_ptr.add(lit_pos), dst_ptr.add(out_pos), rem);
        }
    }
    Ok(())
}

fn decompress_fast_log_into(
    payload: &[u8],
    orig_len: usize,
    dst: &mut Vec<u8>,
    s: &mut FastLogDecodeScratch,
) -> Result<usize, String> {
    dst.clear();
    let total_cap = orig_len.checked_add(32).ok_or("lzpc orig_len overflow")?;
    dst.reserve(total_cap);
    let dst_ptr = dst.as_mut_ptr();

    let mut in_pos = 0usize;
    let mut out_base = 0usize;

    while out_base < orig_len {
        if in_pos >= payload.len() {
            return Err("lzpc truncated block stream".into());
        }
        let flag = payload[in_pos];
        in_pos += 1;

        match flag {
            0x00 => {
                if in_pos + 4 > payload.len() {
                    return Err("lzpc truncated raw block header".into());
                }
                let blen = u32::from_le_bytes(payload[in_pos..in_pos + 4].try_into().unwrap()) as usize;
                in_pos += 4;
                if in_pos + blen > payload.len() || out_base + blen > orig_len {
                    return Err("lzpc raw block OOB".into());
                }
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        payload.as_ptr().add(in_pos),
                        dst_ptr.add(out_base),
                        blen,
                    );
                }
                in_pos += blen;
                out_base += blen;
            }
            0x03 => {
                if in_pos + 5 > payload.len() {
                    return Err("lzpc truncated rle block header".into());
                }
                let blen = u32::from_le_bytes(payload[in_pos..in_pos + 4].try_into().unwrap()) as usize;
                let byte = payload[in_pos + 4];
                in_pos += 5;
                if out_base + blen > orig_len {
                    return Err("lzpc rle block OOB".into());
                }
                unsafe {
                    core::ptr::write_bytes(dst_ptr.add(out_base), byte, blen);
                }
                out_base += blen;
            }
            0x02 => {
                if in_pos + 8 > payload.len() {
                    return Err("lzpc truncated pivco-only block header".into());
                }
                let blen = u32::from_le_bytes(payload[in_pos..in_pos + 4].try_into().unwrap()) as usize;
                let wlen = u32::from_le_bytes(payload[in_pos + 4..in_pos + 8].try_into().unwrap()) as usize;
                in_pos += 8;
                if in_pos + wlen > payload.len() || out_base + blen > orig_len {
                    return Err("lzpc pivco-only block OOB".into());
                }
                let wire = &payload[in_pos..in_pos + wlen];
                in_pos += wlen;
                let (&mode, p) = wire.split_first().ok_or("lzpc empty pivco-only wire")?;
                match mode {
                    0 => {
                        if p.len() != blen {
                            return Err("lzpc pivco-only raw len mismatch".into());
                        }
                        unsafe {
                            core::ptr::copy_nonoverlapping(p.as_ptr(), dst_ptr.add(out_base), blen);
                        }
                    }
                    1 => {
                        let dec_len = pivco::decompressed_len(p)
                            .map_err(|e| format!("pivco len: {e}"))? as usize;
                        if dec_len != blen {
                            return Err("lzpc pivco-only len mismatch".into());
                        }
                        let dst_slice = unsafe {
                            core::slice::from_raw_parts_mut(dst_ptr.add(out_base), blen)
                        };
                        s.pivco_dec
                            .decompress_into(p, dst_slice)
                            .map_err(|e| format!("pivco dec: {e}"))?;
                    }
                    _ => return Err(format!("lzpc pivco-only unknown mode {mode}")),
                }
                out_base += blen;
            }
            0x01 => {
                if in_pos + 32 > payload.len() {
                    return Err("lzpc truncated fast_log block header".into());
                }
                let blen = u32::from_le_bytes(payload[in_pos..in_pos + 4].try_into().unwrap()) as usize;
                let n_seqs = u32::from_le_bytes(payload[in_pos + 4..in_pos + 8].try_into().unwrap()) as usize;
                let tok_len = u32::from_le_bytes(payload[in_pos + 8..in_pos + 12].try_into().unwrap()) as usize;
                let lit_len = u32::from_le_bytes(payload[in_pos + 12..in_pos + 16].try_into().unwrap()) as usize;
                let olog_len = u32::from_le_bytes(payload[in_pos + 16..in_pos + 20].try_into().unwrap()) as usize;
                let oraw_len = u32::from_le_bytes(payload[in_pos + 20..in_pos + 24].try_into().unwrap()) as usize;
                let lle_len = u32::from_le_bytes(payload[in_pos + 24..in_pos + 28].try_into().unwrap()) as usize;
                let mle_len = u32::from_le_bytes(payload[in_pos + 28..in_pos + 32].try_into().unwrap()) as usize;
                in_pos += 32;

                if out_base + blen > orig_len {
                    return Err("lzpc block exceeds orig_len".into());
                }
                let need = tok_len + lit_len + olog_len + oraw_len + lle_len + mle_len;
                if in_pos + need > payload.len() {
                    return Err("lzpc block payload OOB".into());
                }
                let tok_wire = &payload[in_pos..in_pos + tok_len];
                in_pos += tok_len;
                let lit_wire = &payload[in_pos..in_pos + lit_len];
                in_pos += lit_len;
                let olog_wire = &payload[in_pos..in_pos + olog_len];
                in_pos += olog_len;
                let off_raw = &payload[in_pos..in_pos + oraw_len];
                in_pos += oraw_len;
                let ll_ex = &payload[in_pos..in_pos + lle_len];
                in_pos += lle_len;
                let ml_ex = &payload[in_pos..in_pos + mle_len];
                in_pos += mle_len;

                let (tok_slice, n_tok) =
                    decode_stream_borrow_or_into(tok_wire, &mut s.pivco_dec, &mut s.tokens, 0)?;
                let (lit_slice, lits_n) =
                    decode_stream_borrow_or_into(lit_wire, &mut s.pivco_dec, &mut s.lits, 32)?;
                let (olog_slice, n_olog) =
                    decode_stream_borrow_or_into(olog_wire, &mut s.pivco_dec, &mut s.off_log, 0)?;
                if n_tok != n_seqs || n_olog != n_seqs {
                    return Err("lzpc stream count mismatch".into());
                }

                let max_off = unpack_log_offsets(&olog_slice[..n_seqs], off_raw, &mut s.off32)?;

                if max_off <= out_base {
                    execute_fast_log_lz::<true>(
                        dst_ptr,
                        out_base,
                        blen,
                        &tok_slice[..n_seqs],
                        lit_slice,
                        lits_n,
                        &s.off32,
                        ll_ex,
                        ml_ex,
                    )?;
                } else {
                    execute_fast_log_lz::<false>(
                        dst_ptr,
                        out_base,
                        blen,
                        &tok_slice[..n_seqs],
                        lit_slice,
                        lits_n,
                        &s.off32,
                        ll_ex,
                        ml_ex,
                    )?;
                }
                out_base += blen;
            }
            _ => return Err(format!("lzpc unknown block flag {flag}")),
        }
    }

    unsafe {
        dst.set_len(orig_len);
    }
    Ok(orig_len)
}

/// Reusable single-threaded LZPC encoder context (analogous to `ZSTD_CCtx`).
pub struct Encoder {
    fast_log: FastLogEncodeScratch,
    kraken: EncodeScratch,
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder {
    pub fn new() -> Self {
        Self {
            fast_log: FastLogEncodeScratch::new(),
            kraken: EncodeScratch::new(),
        }
    }

    /// Compress `src` directly into `dst`, returning bytes written.
    #[inline]
    pub fn compress_into(&mut self, src: &[u8], dst: &mut Vec<u8>, level: Level) -> usize {
        dst.clear();
        dst.extend_from_slice(&MAGIC);
        dst.extend_from_slice(&(src.len() as u64).to_le_bytes());
        match level {
            Level::Turbo | Level::Fast => {
                dst.push(MODE_FAST_LOG);
                let fast_mode = level == Level::Fast;
                let epoch = self.fast_log.begin_frame(src.len());
                let mut pos = 0usize;
                while pos < src.len() {
                    let end = (pos + CHUNK_SIZE).min(src.len());
                    encode_fast_log_chunk_into(
                        src,
                        pos,
                        end,
                        epoch,
                        fast_mode,
                        &mut self.fast_log,
                        dst,
                    );
                    pos = end;
                }
                dst.len()
            }
            Level::Balanced | Level::Dense => {
                dst.push(MODE_KRAKEN);
                let opts = if level == Level::Balanced {
                    KrakenOptions::fast_opt()
                } else {
                    KrakenOptions::dense()
                };
                let out = kraken_lz::compress_with_scratch(src, opts, &mut self.kraken);
                dst.extend_from_slice(&out);
                dst.len()
            }
        }
    }

    /// Compress `src` and return a newly allocated `Vec<u8>`.
    #[inline]
    pub fn compress(&mut self, src: &[u8], level: Level) -> Vec<u8> {
        let mut dst = Vec::with_capacity(src.len() + 64);
        self.compress_into(src, &mut dst, level);
        dst
    }
}

/// Reusable single-threaded LZPC decoder context (analogous to `ZSTD_DCtx`).
pub struct Decoder {
    fast_log: FastLogDecodeScratch,
    kraken: DecodeScratch,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    pub fn new() -> Self {
        Self {
            fast_log: FastLogDecodeScratch::new(),
            kraken: DecodeScratch::new(),
        }
    }

    /// Decompress `src` into `dst`, returning the number of decompressed bytes written.
    #[inline]
    pub fn decompress_into(&mut self, src: &[u8], dst: &mut Vec<u8>) -> Result<usize, String> {
        if src.len() < 13 || src[..4] != MAGIC {
            return Err("lzpc bad magic".into());
        }
        let orig_len = u64::from_le_bytes(src[4..12].try_into().unwrap()) as usize;
        let mode = src[12];
        let payload = &src[13..];
        match mode {
            MODE_FAST_LOG => decompress_fast_log_into(payload, orig_len, dst, &mut self.fast_log),
            MODE_KRAKEN => {
                let n = kraken_lz::decompress_into_with_scratch(payload, dst, &mut self.kraken)?;
                if n != orig_len {
                    dst.clear();
                    return Err("lzpc kraken orig_len mismatch".into());
                }
                Ok(n)
            }
            _ => Err(format!("lzpc unknown mode {mode}")),
        }
    }

    /// Decompress `src` into a newly allocated `Vec<u8>`.
    #[inline]
    pub fn decompress(&mut self, src: &[u8]) -> Result<Vec<u8>, String> {
        let mut dst = Vec::new();
        self.decompress_into(src, &mut dst)?;
        Ok(dst)
    }
}

/// One-shot convenience compress.
pub fn compress(src: &[u8], level: Level) -> Vec<u8> {
    let mut enc = Encoder::new();
    enc.compress(src, level)
}

/// One-shot convenience decompress.
pub fn decompress(src: &[u8]) -> Result<Vec<u8>, String> {
    let mut dec = Decoder::new();
    dec.decompress(src)
}

/// Profile exact stage latencies (in ms) for a single buffer (Parse, PivEnc, PivDec, Unpack, LzExec).
pub fn profile_stages(src: &[u8], fast_mode: bool) -> (f64, f64, f64, f64, f64) {
    use std::time::Instant;
    let mut es = FastLogEncodeScratch::new();
    let mut ds = FastLogDecodeScratch::new();
    let mut dst = vec![0u8; src.len() + 32];
    let mut parse_s = 0.0;
    let mut piv_enc_s = 0.0;
    let mut piv_dec_s = 0.0;
    let mut unpack_s = 0.0;
    let mut exec_s = 0.0;

    let iters = 8usize;
    for _ in 0..iters {
        let epoch = es.begin_frame(src.len());
        let mut pos = 0usize;
        while pos < src.len() {
            let end = (pos + CHUNK_SIZE).min(src.len());
            let t0 = Instant::now();
            if fast_mode {
                parse_chunk_rolling::<false>(src, pos, end, epoch, &mut es);
            } else {
                parse_chunk_rolling::<true>(src, pos, end, epoch, &mut es);
            }
            parse_s += t0.elapsed().as_secs_f64();

            let t1 = Instant::now();
            encode_stream_pivco_gated(&es.tokens, 2, &mut es.pivco_enc, &mut es.tok_wire);
            encode_stream_pivco_gated(&es.lits, 2, &mut es.pivco_enc, &mut es.lit_wire);
            encode_stream_pivco_gated(&es.off_log, 2, &mut es.pivco_enc, &mut es.olog_wire);
            piv_enc_s += t1.elapsed().as_secs_f64();

            let t2 = Instant::now();
            let (tok_s, n_tok) =
                decode_stream_borrow_or_into(&es.tok_wire, &mut ds.pivco_dec, &mut ds.tokens, 0).unwrap();
            let (lit_s, lits_n) =
                decode_stream_borrow_or_into(&es.lit_wire, &mut ds.pivco_dec, &mut ds.lits, 32).unwrap();
            let (olog_s, n_olog) =
                decode_stream_borrow_or_into(&es.olog_wire, &mut ds.pivco_dec, &mut ds.off_log, 0).unwrap();
            piv_dec_s += t2.elapsed().as_secs_f64();

            let t3 = Instant::now();
            let max_off = unpack_log_offsets(&olog_s[..n_olog], &es.off_raw, &mut ds.off32).unwrap();
            unpack_s += t3.elapsed().as_secs_f64();

            let t4 = Instant::now();
            if max_off <= pos {
                execute_fast_log_lz::<true>(
                    dst.as_mut_ptr(),
                    pos,
                    end - pos,
                    &tok_s[..n_tok],
                    lit_s,
                    lits_n,
                    &ds.off32,
                    &es.ll_ex,
                    &es.ml_ex,
                )
                .unwrap();
            } else {
                execute_fast_log_lz::<false>(
                    dst.as_mut_ptr(),
                    pos,
                    end - pos,
                    &tok_s[..n_tok],
                    lit_s,
                    lits_n,
                    &ds.off32,
                    &es.ll_ex,
                    &es.ml_ex,
                )
                .unwrap();
            }
            exec_s += t4.elapsed().as_secs_f64();
            pos = end;
        }
    }
    let f = 1000.0 / iters as f64;
    (parse_s * f, piv_enc_s * f, piv_dec_s * f, unpack_s * f, exec_s * f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lzpc_roundtrip_edge_cases() {
        let mut x = 7u64;
        let page64k: Vec<u8> = (0..65_536)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect();
        let rep64k = page64k.repeat(8);

        let payloads: Vec<(&str, Vec<u8>)> = vec![
            ("empty", vec![]),
            ("tiny", b"abc".to_vec()),
            ("small", b"hello world hello world!".to_vec()),
            ("all_zeros_300k", vec![0u8; 300_000]),
            ("rle_ab_300k", b"ab".repeat(150_000)),
            ("rle_abc_300k", b"abc".repeat(100_000)),
            ("rle_17_300k", b"0123456789abcdefg".repeat(18_000)),
            ("rep_64k_page_x8", rep64k.clone()),
        ];

        let mut enc = Encoder::new();
        let mut dec = Decoder::new();
        let mut cbuf = Vec::new();
        let mut dbuf = Vec::new();

        for (name, data) in payloads {
            for level in [Level::Turbo, Level::Fast, Level::Balanced] {
                let cn = enc.compress_into(&data, &mut cbuf, level);
                let dn = dec.decompress_into(&cbuf[..cn], &mut dbuf).unwrap_or_else(|e| {
                    panic!("lzpc {level:?} {name} decode failed: {e}")
                });
                assert_eq!(dn, data.len(), "len mismatch {level:?} {name}");
                assert_eq!(&dbuf[..dn], &data[..], "data mismatch {level:?} {name}");
            }
        }
        let zeros = vec![0u8; 300_000];
        let cn = enc.compress_into(&zeros, &mut cbuf, Level::Fast);
        assert!(cn < 32, "expected RLE block < 32 B, got {cn} B");

        let cn64 = enc.compress_into(&rep64k, &mut cbuf, Level::Fast);
        assert!(cn64 < 70_000, "expected 64K repeated page < 70 KB, got {cn64} B");

        let bad = [b'L', b'Z', b'P', b'8', 100, 0, 0, 0, 0, 0, 0, 0, 1, 0x00, 50, 0, 0, 0];
        assert!(dec.decompress_into(&bad, &mut dbuf).is_err());
        assert_eq!(dbuf.len(), 0);
    }
}
