//! LZPC: High-speed Pareto-optimal lossless compression combining LZ77 + PIVCO wavelet-tree entropy coding.
//!
//! Round 18 Architecture (`MODE_ALIGNED_V2`):
//! - **`Turbo` (`flag 0x04` — Direct Zero-Copy `u16` Offsets)**:
//!   - 32 KiB L1D-resident 13-bit `hash7` **unrolled 4-way batched** parser (zero stack arrays, 4x MLP!).
//!   - Emits raw interleaved `(offset - 1) as u16` offsets directly into the wire buffer:
//!     **ZERO `off_hi` PIVCO encode, ZERO `off_hi` PIVCO decode, ZERO `vzip`, 100% zero-copy borrow!**
//!   - Decodes via **2x-unrolled `execute_lz_u16_bytes`** (loads 2 tokens `u16` + 2 offsets `u32` in 2 loads,
//!     ZERO `off == 0` checks, ZERO post-64K offset checks!).
//! - **`Fast` (`flag 0x01` pure-near NEON `vzip` / `flag 0x05` adaptive `rep0`+1MiB `far`)**:
//!   - 64 KiB L1D-resident 14-bit `hash6` **unrolled 4-way batched** parser with FREE retained lazy-1.
//!   - Adaptive 64-seq `rep0` probe + `ml >= 24` far-offset gating keeps unstructured chunks (`dickens`,
//!     `mozilla`, `samba`, `sao`) on the **0.006 ms NEON `vzip` + 2x-unrolled `u16` decode** path!

use pivco::{ByteDecoder, ByteEncoder, ByteOptions};

use crate::kraken_lz::{self, DecodeScratch, EncodeScratch, KrakenOptions};
use crate::simd_copy::{copy_match_simd, copy_sub_literals_simd, wildcopy_16};

const MAGIC: [u8; 4] = *b"LZPD";
const MODE_KRAKEN: u8 = 0;
const MODE_ALIGNED: u8 = 1;

const CHUNK_SIZE: usize = 256 * 1024;
const MAX_PURE_NEAR_OFFSET: usize = 65_536; // (offset - 1) in 0..=65535 for flags 0x01 & 0x04!
const MAX_REP_NEAR_OFFSET: usize = 252 * 256; // 64,512 ((offset - 1) >> 8 in 0..=251 for flag 0x05)
const REP0_HI: u8 = 252;
const REP1_HI: u8 = 253;
const REP2_HI: u8 = 254;
const FAR_HI: u8 = 255;
const MAX_OFFSET: usize = (1 << 20) - 1; // 1 MiB sliding window for Fast
const MAX_FRAME_LEN: usize = ((u32::MAX as usize) / 2) - 64;

const TURBO_HASH_BITS: usize = 13; // 8,192 × u32 = 32 KiB (leaves 96 KiB L1D for src+lits!)
const TURBO_HASH_SIZE: usize = 1 << TURBO_HASH_BITS;
const TURBO_HASH_SHIFT: u32 = 64 - TURBO_HASH_BITS as u32;

const FAST_HASH_BITS: usize = 14; // 16,384 × u32 = 64 KiB (L1D-resident!)
const FAST_HASH_SIZE: usize = 1 << FAST_HASH_BITS;
const FAST_HASH_SHIFT: u32 = 64 - FAST_HASH_BITS as u32;

const PRIME5: u64 = 889_523_592_379;
const PRIME6: u64 = 227_718_039_650_203;
const PRIME7: u64 = 582_958_181_504_546_27;

/// LZPC compression presets spanning the speed/ratio Pareto frontier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    /// Ultra-fast decode preset (ZXC-class): zero-copy raw LZ (`flag 0x06`, off8/off16) + 4x NEON decode.
    Hyper,
    /// Higher-ratio zero-copy raw LZ (`flag 0x06`): 64 KiB `hash5` step=1 + lazy-1 (~10 GB/s dec, beats `zxc -3`!).
    HyperPlus,
    /// Fastest PIVCO preset: 32 KiB L1D unrolled 4-way `hash7` + zero-copy raw `u16` offsets + 2x decode.
    Turbo,
    /// Fast PIVCO preset: 64 KiB L1D unrolled 4-way `hash6` + free lazy-1 + 3-slot reps + PIVCO-PH.
    Fast,
    /// Balanced mid-tier preset: 2-way 128 KiB L1D `hash5` + lazy-1 + 3-slot reps + PIVCO-PH (~350-500 MiB/s enc, ~5 GB/s dec).
    Default,
    /// Compact fast-decode preset: NEON 16-way row hash + lazy2 + 3-slot reps + PIVCO-PH (~150+ MiB/s enc, ~4.5 GB/s dec).
    Compact,
    /// High-ratio preset: Kraken-FastOpt with PIVCO (beats `zstd -3` size by 6%+).
    Balanced,
    /// Dense preset: Kraken-Dense with PIVCO.
    Dense,
}

#[inline(always)]
fn hash5_fast(v8: u64) -> usize {
    (((v8 << 24).wrapping_mul(PRIME5)) >> FAST_HASH_SHIFT) as usize
}

#[inline(always)]
fn hash6_turbo(v8: u64) -> usize {
    (((v8 << 16).wrapping_mul(PRIME6)) >> TURBO_HASH_SHIFT) as usize
}

#[inline(always)]
fn hash6_fast(v8: u64) -> usize {
    (((v8 << 16).wrapping_mul(PRIME6)) >> FAST_HASH_SHIFT) as usize
}

#[inline(always)]
fn hash7_turbo(v8: u64) -> usize {
    (((v8 << 8).wrapping_mul(PRIME7)) >> TURBO_HASH_SHIFT) as usize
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
fn read_varlen(src: &[u8], idx: &mut usize) -> Result<usize, &'static str> {
    if *idx >= src.len() {
        return Err("lzpc varlen OOB");
    }
    let b = unsafe { *src.get_unchecked(*idx) };
    *idx += 1;
    if b < 254 {
        Ok(b as usize)
    } else if b == 254 {
        if *idx + 2 > src.len() {
            return Err("lzpc varlen u16 OOB");
        }
        let v = u16::from_le_bytes(unsafe {
            [*src.get_unchecked(*idx), *src.get_unchecked(*idx + 1)]
        }) as usize;
        *idx += 2;
        Ok(254 + v)
    } else {
        if *idx + 4 > src.len() {
            return Err("lzpc varlen u32 OOB");
        }
        let v = u32::from_le_bytes(unsafe {
            [
                *src.get_unchecked(*idx),
                *src.get_unchecked(*idx + 1),
                *src.get_unchecked(*idx + 2),
                *src.get_unchecked(*idx + 3),
            ]
        }) as usize;
        if v > CHUNK_SIZE {
            return Err("lzpc varlen exceeds chunk size");
        }
        *idx += 4;
        Ok(v)
    }
}

/// Exact Renyi-2 collision-entropy sum (`sum_i c_i^2` over 512 evenly spaced samples; higher = more compressible).
#[inline]
fn entropy_sum_sq(data: &[u8]) -> u32 {
    let n = data.len();
    if n < 64 {
        return 0;
    }
    let mut counts = [0u16; 256];
    let step = (n >> 9).max(1);
    let ptr = data.as_ptr();
    let mut i = 0usize;
    let mut samples = 0u32;
    while i < n && samples < 512 {
        let b = unsafe { *ptr.add(i) } as usize;
        counts[b] += 1;
        i += step;
        samples += 1;
    }
    let mut sum_sq = 0u32;
    for &c in &counts {
        let cu = c as u32;
        sum_sq += cu * cu;
    }
    sum_sq
}

/// Exact Renyi-2 collision-entropy pre-filter (`H_2 = -log2(sum p_i^2)` over 512 evenly spaced samples).
#[inline]
fn looks_entropy_compressible(data: &[u8], min_sum_sq: u32) -> bool {
    let n = data.len();
    if n < 64 {
        return false;
    }
    if n <= 1024 {
        return true;
    }
    entropy_sum_sq(data) >= min_sum_sq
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
    min_sum_sq: u32,
    enc: &mut ByteEncoder,
    out: &mut Vec<u8>,
) {
    out.clear();
    if data.len() < 64 || !looks_entropy_compressible(data, min_sum_sq) {
        out.push(0);
        out.extend_from_slice(data);
        return;
    }
    out.push(1);
    enc.compress_into(
        data,
        ByteOptions::ph()
            .with_block_size(32_768)
            .with_segment_blocks(0),
        out,
    )
    .expect("pivco ph compress_into");
    let max_allowed = data.len() - (data.len() * min_save_pct) / 100;
    if out.len() >= max_allowed + 1 {
        out.clear();
        out.push(0);
        out.extend_from_slice(data);
    }
}

/// 100% zero-copy borrow when raw (`mode == 0`), or sound PIVCO decode into pre-initialized scratch `out`.
#[inline]
fn decode_stream_borrow_or_into<'a>(
    wire: &'a [u8],
    max_len: usize,
    dec: &mut ByteDecoder,
    out: &'a mut Vec<u8>,
) -> Result<&'a [u8], String> {
    let (&mode, payload) = wire.split_first().ok_or("lzpc empty stream")?;
    match mode {
        0 => {
            if payload.len() > max_len {
                return Err("lzpc raw stream exceeds limit".into());
            }
            Ok(payload)
        }
        1 => {
            let n = pivco::decompressed_len(payload).map_err(|e| format!("pivco len: {e}"))?
                as usize;
            if n > max_len {
                return Err("lzpc pivco stream exceeds limit".into());
            }
            if out.len() < n {
                out.resize(n, 0);
            }
            dec.decompress_into(payload, &mut out[..n])
                .map_err(|e| format!("pivco dec: {e}"))?;
            Ok(&out[..n])
        }
        _ => Err(format!("lzpc unknown stream mode {mode}")),
    }
}

/// Ultra-fast NEON `vzip` for pure-near chunks (produces little-endian `u16` byte stream, ~0.006 ms/MiB!).
#[inline]
fn zip_near_offsets_bytes(off_lo: &[u8], off_hi: &[u8], out: &mut Vec<u8>) {
    let n = off_lo.len();
    debug_assert_eq!(n, off_hi.len());
    let need = n * 2 + 8;
    if out.len() < need {
        out.resize(need, 0);
    }
    let lo_ptr = off_lo.as_ptr();
    let hi_ptr = off_hi.as_ptr();
    let dst_u8 = out.as_mut_ptr();
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vld1q_u8, vst1q_u8, vzip1q_u8, vzip2q_u8};
        while i + 16 <= n {
            unsafe {
                let vlo = vld1q_u8(lo_ptr.add(i));
                let vhi = vld1q_u8(hi_ptr.add(i));
                let z0 = vzip1q_u8(vlo, vhi);
                let z1 = vzip2q_u8(vlo, vhi);
                vst1q_u8(dst_u8.add(i * 2), z0);
                vst1q_u8(dst_u8.add(i * 2 + 16), z1);
            }
            i += 16;
        }
    }

    while i < n {
        unsafe {
            *dst_u8.add(i * 2) = *lo_ptr.add(i);
            *dst_u8.add(i * 2 + 1) = *hi_ptr.add(i);
        }
        i += 1;
    }
}

/// Byte-aligned unpack for chunks with `rep0` (`254`) and/or `far` (`255`) offsets.
#[inline]
fn unpack_aligned_offsets_u32(
    off_hi: &[u8],
    off_lo: &[u8],
    far_offs: &[u8],
    out: &mut Vec<u32>,
) -> Result<usize, String> {
    let n = off_hi.len();
    if out.len() < n + 4 {
        out.resize(n + 4, 0);
    }
    let hi_ptr = off_hi.as_ptr();
    let lo_ptr = off_lo.as_ptr();
    let lo_len = off_lo.len();
    let far_ptr = far_offs.as_ptr();
    let far_len = far_offs.len();
    let dst_ptr = out.as_mut_ptr();

    let mut lo_i = 0usize;
    let mut far_i = 0usize;
    let mut rep0 = 1u32;
    let mut rep1 = 4u32;
    let mut rep2 = 8u32;
    let mut max_off = 0u32;

    if far_len == 0 {
        for i in 0..n {
            let hi = unsafe { *hi_ptr.add(i) };
            let o = if hi < REP0_HI {
                if lo_i >= lo_len {
                    return Err("lzpc off_lo OOB".into());
                }
                let lo = unsafe { *lo_ptr.add(lo_i) };
                lo_i += 1;
                let v = 1 + (((hi as u32) << 8) | (lo as u32));
                rep2 = rep1;
                rep1 = rep0;
                rep0 = v;
                v
            } else if hi == REP0_HI {
                rep0
            } else if hi == REP1_HI {
                let v = rep1;
                rep1 = rep0;
                rep0 = v;
                v
            } else if hi == REP2_HI {
                let v = rep2;
                rep2 = rep1;
                rep1 = rep0;
                rep0 = v;
                v
            } else {
                return Err("lzpc unexpected far marker".into());
            };
            unsafe {
                *dst_ptr.add(i) = o;
            }
            max_off = max_off.max(o);
        }
        if lo_i != lo_len {
            return Err("lzpc trailing offset bytes".into());
        }
        return Ok(max_off as usize);
    }

    for i in 0..n {
        let hi = unsafe { *hi_ptr.add(i) };
        let o = if hi < REP0_HI {
            if lo_i >= lo_len {
                return Err("lzpc off_lo OOB".into());
            }
            let lo = unsafe { *lo_ptr.add(lo_i) };
            lo_i += 1;
            let v = 1 + (((hi as u32) << 8) | (lo as u32));
            rep2 = rep1;
            rep1 = rep0;
            rep0 = v;
            v
        } else if hi == REP0_HI {
            rep0
        } else if hi == REP1_HI {
            let v = rep1;
            rep1 = rep0;
            rep0 = v;
            v
        } else if hi == REP2_HI {
            let v = rep2;
            rep2 = rep1;
            rep1 = rep0;
            rep0 = v;
            v
        } else {
            if far_i + 3 > far_len {
                return Err("lzpc far_offs OOB".into());
            }
            let v = unsafe {
                (*far_ptr.add(far_i) as u32)
                    | ((*far_ptr.add(far_i + 1) as u32) << 8)
                    | ((*far_ptr.add(far_i + 2) as u32) << 16)
            };
            if v == 0 {
                return Err("lzpc zero far offset".into());
            }
            far_i += 3;
            rep2 = rep1;
            rep1 = rep0;
            rep0 = v;
            v
        };
        unsafe {
            *dst_ptr.add(i) = o;
        }
        max_off = max_off.max(o);
    }
    if lo_i != lo_len || far_i != far_len {
        return Err("lzpc trailing offset bytes".into());
    }
    Ok(max_off as usize)
}

struct FastAlignedEncodeScratch {
    ht_turbo: Vec<u32>,
    ht_fast: Vec<u32>,
    epoch_turbo: u32,
    epoch_fast: u32,
    tokens: Vec<u8>,
    lits: Vec<u8>,
    off_hi: Vec<u8>,
    off_lo: Vec<u8>,
    off16_raw: Vec<u8>, // Turbo/Hyper direct LE u16 bytes (zero off_hi PIVCO, zero vzip!)
    hyper_seqs: Vec<u8>, // Hyper adaptive PAK LE u32 sequences: (ll8 << 24) | (ml8 << 16) | (off - 1)
    pak_ex: Vec<u8>,     // Hyper PAK extras (only for ll >= 255 or ml >= 259)
    far_offs: Vec<u8>,
    ll_ex: Vec<u8>,
    ml_ex: Vec<u8>,
    tok_wire: Vec<u8>,
    lit_wire: Vec<u8>,
    ohi_wire: Vec<u8>,
    pivco_enc: ByteEncoder,
    has_rep_or_far: bool,
}

impl FastAlignedEncodeScratch {
    fn new() -> Self {
        Self {
            ht_turbo: vec![0u32; TURBO_HASH_SIZE],
            ht_fast: vec![0u32; FAST_HASH_SIZE],
            epoch_turbo: 1,
            epoch_fast: 1,
            tokens: Vec::with_capacity(CHUNK_SIZE / 4 + 16),
            lits: Vec::with_capacity(CHUNK_SIZE + 64),
            off_hi: Vec::with_capacity(CHUNK_SIZE / 4 + 16),
            off_lo: Vec::with_capacity(CHUNK_SIZE / 4 + 16),
            off16_raw: Vec::with_capacity(CHUNK_SIZE / 2 + 32),
            hyper_seqs: Vec::with_capacity(CHUNK_SIZE + 64),
            pak_ex: Vec::with_capacity(4096),
            far_offs: Vec::with_capacity(4096),
            ll_ex: Vec::with_capacity(CHUNK_SIZE / 16),
            ml_ex: Vec::with_capacity(CHUNK_SIZE / 16),
            tok_wire: Vec::with_capacity(CHUNK_SIZE / 4),
            lit_wire: Vec::with_capacity(CHUNK_SIZE + 64),
            ohi_wire: Vec::with_capacity(CHUNK_SIZE / 4),
            pivco_enc: ByteEncoder::new(),
            has_rep_or_far: false,
        }
    }

    #[inline]
    fn begin_frame(&mut self, src_len: usize, fast_mode: bool) -> u32 {
        assert!(src_len <= MAX_FRAME_LEN, "lzpc frame exceeds max supported length");
        let need = (src_len as u64) + 16;
        if fast_mode {
            if (self.epoch_fast as u64) + need >= (u32::MAX as u64) {
                self.ht_fast.fill(0);
                self.epoch_fast = 1;
            }
            let base = self.epoch_fast;
            self.epoch_fast = base.wrapping_add(src_len as u32 + 1);
            base
        } else {
            if (self.epoch_turbo as u64) + need >= (u32::MAX as u64) {
                self.ht_turbo.fill(0);
                self.epoch_turbo = 1;
            }
            let base = self.epoch_turbo;
            self.epoch_turbo = base.wrapping_add(src_len as u32 + 1);
            base
        }
    }

    #[inline]
    fn prepare_chunk(&mut self, chunk_len: usize) {
        self.tokens.clear();
        self.lits.clear();
        self.off_hi.clear();
        self.off_lo.clear();
        self.off16_raw.clear();
        self.hyper_seqs.clear();
        self.pak_ex.clear();
        self.far_offs.clear();
        self.ll_ex.clear();
        self.ml_ex.clear();
        self.has_rep_or_far = false;
        let max_seqs = chunk_len / 4 + 16;
        if self.tokens.capacity() < max_seqs {
            self.tokens.reserve(max_seqs);
        }
        if self.off_hi.capacity() < max_seqs {
            self.off_hi.reserve(max_seqs);
        }
        if self.off_lo.capacity() < max_seqs {
            self.off_lo.reserve(max_seqs);
        }
        if self.off16_raw.capacity() < max_seqs * 2 {
            self.off16_raw.reserve(max_seqs * 2);
        }
        if self.hyper_seqs.capacity() < max_seqs * 4 {
            self.hyper_seqs.reserve(max_seqs * 4);
        }
        if self.lits.capacity() < chunk_len + 64 {
            self.lits.reserve(chunk_len + 64);
        }
    }
}

/// Ultra-fast dedicated `Turbo` parser:
/// - 32 KiB L1D-resident 13-bit `hash7` **unrolled 4-way batched** match finder (zero stack arrays!).
/// - Emits raw little-endian `(offset - 1) as u16` directly into `off16_raw` (flag `0x04`):
///   ZERO `off_hi` PIVCO encode, ZERO `off_hi` PIVCO decode, ZERO `vzip`, 100% zero-copy borrow!
fn parse_chunk_turbo(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    epoch: u32,
    s: &mut FastAlignedEncodeScratch,
) {
    let chunk_len = chunk_end - chunk_start;
    s.prepare_chunk(chunk_len);
    if chunk_len <= 24 {
        s.lits.extend_from_slice(&src[chunk_start..chunk_end]);
        return;
    }

    let base = src.as_ptr();
    let ht = s.ht_turbo.as_mut_ptr();
    let limit = chunk_end - 16;
    let match_limit = chunk_end - 4;
    let epoch_u = epoch as usize;

    let tok_base = s.tokens.as_mut_ptr();
    let lit_base = s.lits.as_mut_ptr();
    let off16_base = s.off16_raw.as_mut_ptr();
    let mut n_tok = 0usize;
    let mut n_lit = 0usize;

    let mut anchor = chunk_start;
    let mut pos = chunk_start;
    if pos == 0 {
        unsafe {
            let v0 = core::ptr::read_unaligned(base.cast::<u64>());
            *ht.add(hash7_turbo(v0)) = epoch;
        }
        pos = 1;
    }

    while pos + 4 < limit {
        let mut misses = 24usize; // starts at step = 3 (misses >> 3): 4 probes = 12 bytes/iter!
        let mut m_pos = 0usize;
        let mut m_cand = 0usize;

        while pos + 4 < limit {
            let step = misses >> 3;
            let p0 = pos;
            let p1 = pos + step;
            let p2 = p1 + step;
            let p3 = p2 + step;
            if p3 >= limit {
                break;
            }

            let v0 = unsafe { core::ptr::read_unaligned(base.add(p0).cast::<u64>()) };
            let v1 = unsafe { core::ptr::read_unaligned(base.add(p1).cast::<u64>()) };
            let v2 = unsafe { core::ptr::read_unaligned(base.add(p2).cast::<u64>()) };
            let v3 = unsafe { core::ptr::read_unaligned(base.add(p3).cast::<u64>()) };

            let h0 = hash7_turbo(v0);
            let h1 = hash7_turbo(v1);
            let h2 = hash7_turbo(v2);
            let h3 = hash7_turbo(v3);

            let r0 = unsafe { *ht.add(h0) };
            let r1 = unsafe { *ht.add(h1) };
            let r2 = unsafe { *ht.add(h2) };
            let r3 = unsafe { *ht.add(h3) };
            unsafe {
                *ht.add(h0) = epoch + p0 as u32;
                *ht.add(h1) = epoch + p1 as u32;
                *ht.add(h2) = epoch + p2 as u32;
                *ht.add(h3) = epoch + p3 as u32;
            }

            macro_rules! check_turbo {
                ($r:expr, $p:expr, $v:expr) => {
                    if $r >= epoch {
                        let c = ($r as usize) - epoch_u;
                        if c < $p
                            && $p - c <= MAX_PURE_NEAR_OFFSET
                            && unsafe { core::ptr::read_unaligned(base.add(c).cast::<u32>()).to_le() }
                                == ($v.to_le() as u32)
                        {
                            m_pos = $p;
                            m_cand = c;
                            break;
                        }
                    }
                };
            }

            check_turbo!(r0, p0, v0);
            check_turbo!(r1, p1, v1);
            check_turbo!(r2, p2, v2);
            check_turbo!(r3, p3, v3);

            misses += 8;
            pos = p3 + step;
        }

        if m_pos == 0 {
            break;
        }

        let mut p = m_pos;
        let mut c = m_cand;
        unsafe {
            while p > anchor && c > 0 && *base.add(p - 1) == *base.add(c - 1) {
                p -= 1;
                c -= 1;
            }
        }
        let ml = 4 + unsafe { match_len_fast(base, c + 4, p + 4, match_limit) };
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
            let om1 = ((offset - 1) as u16).to_le();
            core::ptr::write_unaligned(off16_base.add(n_tok * 2).cast::<u16>(), om1);
            n_tok += 1;
        }

        pos = p + ml;
        anchor = pos;
        if pos >= 2 && pos < limit {
            unsafe {
                let vp = core::ptr::read_unaligned(base.add(pos - 2).cast::<u64>());
                *ht.add(hash6_fast(vp)) = epoch + (pos - 2) as u32;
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

    unsafe {
        s.tokens.set_len(n_tok);
        s.lits.set_len(n_lit);
        s.off16_raw.set_len(n_tok * 2);
    }
}

/// Fast 64 KiB L1D-resident `hash6` **unrolled 4-way batched** parser with FREE retained lazy-1,
/// adaptive 64-seq `rep0` probe, and 1 MiB sliding window (far matches when `ml >= 24`).
fn parse_chunk_fast(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    epoch: u32,
    s: &mut FastAlignedEncodeScratch,
) {
    let chunk_len = chunk_end - chunk_start;
    s.prepare_chunk(chunk_len);
    if chunk_len <= 24 {
        s.lits.extend_from_slice(&src[chunk_start..chunk_end]);
        return;
    }

    let base = src.as_ptr();
    let ht = s.ht_fast.as_mut_ptr();
    let limit = chunk_end - 16;
    let match_limit = chunk_end - 4;
    let epoch_u = epoch as usize;

    let tok_base = s.tokens.as_mut_ptr();
    let lit_base = s.lits.as_mut_ptr();
    let ohi_base = s.off_hi.as_mut_ptr();
    let olo_base = s.off_lo.as_mut_ptr();
    let mut n_tok = 0usize;
    let mut n_lit = 0usize;
    let mut n_lo = 0usize;

    let mut anchor = chunk_start;
    let mut pos = chunk_start;
    if pos == 0 {
        unsafe {
            let v0 = core::ptr::read_unaligned(base.cast::<u64>());
            *ht.add(hash6_fast(v0)) = epoch;
        }
        pos = 1;
    }

    let mut rep0 = 1usize;
    let mut rep1 = 4usize;
    let mut rep2 = 8usize;
    let mut rep0_probe_hits = 0usize;
    let mut rep0_enabled = false;

    while pos + 4 < limit {
        let mut m_pos = 0usize;
        let mut m_cand = 0usize;
        let mut m_len = 0usize;

        if pos + 1 < limit && rep0 <= pos + 1 {
            let p1 = pos + 1;
            let cr = p1 - rep0;
            if unsafe {
                core::ptr::read_unaligned(base.add(cr).cast::<u32>())
                    == core::ptr::read_unaligned(base.add(p1).cast::<u32>())
            } {
                let ml = 4 + unsafe { match_len_fast(base, cr + 4, p1 + 4, match_limit) };
                if rep0 <= MAX_REP_NEAR_OFFSET || ml >= 32 {
                    m_pos = p1;
                    m_cand = cr;
                    m_len = ml;
                }
            }
        }

        if m_len == 0 {
            let mut misses = 32usize; // starts at step = 1 (misses >> 5)
            while pos + 4 < limit {
                let step = misses >> 5;
                let p0 = pos;
                let p1 = pos + step;
                let p2 = p1 + step;
                let p3 = p2 + step;
                if p3 >= limit {
                    break;
                }

                let v0 = unsafe { core::ptr::read_unaligned(base.add(p0).cast::<u64>()) };
                let v1 = unsafe { core::ptr::read_unaligned(base.add(p1).cast::<u64>()) };
                let v2 = unsafe { core::ptr::read_unaligned(base.add(p2).cast::<u64>()) };
                let v3 = unsafe { core::ptr::read_unaligned(base.add(p3).cast::<u64>()) };

                let h0 = hash6_fast(v0);
                let h1 = hash6_fast(v1);
                let h2 = hash6_fast(v2);
                let h3 = hash6_fast(v3);

                let r0 = unsafe { *ht.add(h0) };
                let r1 = unsafe { *ht.add(h1) };
                let r2 = unsafe { *ht.add(h2) };
                let r3 = unsafe { *ht.add(h3) };
                unsafe {
                    *ht.add(h0) = epoch + p0 as u32;
                    *ht.add(h1) = epoch + p1 as u32;
                    *ht.add(h2) = epoch + p2 as u32;
                    *ht.add(h3) = epoch + p3 as u32;
                }

                macro_rules! check_fast {
                    ($r:expr, $p:expr, $v:expr, $rn:expr, $pn:expr, $vn:expr) => {
                        if $r >= epoch {
                            let c = ($r as usize) - epoch_u;
                            if c < $p {
                                let off = $p - c;
                                if off <= MAX_OFFSET
                                    && unsafe { core::ptr::read_unaligned(base.add(c).cast::<u32>()).to_le() }
                                        == ($v.to_le() as u32)
                                {
                                    let ml = 4 + unsafe { match_len_fast(base, c + 4, $p + 4, match_limit) };
                                    if off <= MAX_REP_NEAR_OFFSET || ml >= 32 {
                                        m_pos = $p;
                                        m_cand = c;
                                        m_len = ml;
                                        if step == 1 && ml < 24 && $rn >= epoch {
                                            let cn = ($rn as usize) - epoch_u;
                                            if cn < $pn {
                                                let offn = $pn - cn;
                                                if offn <= MAX_OFFSET
                                                    && unsafe {
                                                        core::ptr::read_unaligned(base.add(cn).cast::<u32>()).to_le()
                                                    } == ($vn.to_le() as u32)
                                                {
                                                    let mln = 4 + unsafe {
                                                        match_len_fast(base, cn + 4, $pn + 4, match_limit)
                                                    };
                                                    let okn = offn <= MAX_REP_NEAR_OFFSET || mln >= 32;
                                                    if okn && mln > ml + 1 + usize::from(offn > MAX_REP_NEAR_OFFSET) * 3 {
                                                        m_pos = $pn;
                                                        m_cand = cn;
                                                        m_len = mln;
                                                    }
                                                }
                                            }
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                    };
                }

                check_fast!(r0, p0, v0, r1, p1, v1);
                check_fast!(r1, p1, v1, r2, p2, v2);
                check_fast!(r2, p2, v2, r3, p3, v3);
                if r3 >= epoch {
                    let c3 = (r3 as usize) - epoch_u;
                    if c3 < p3 {
                        let off3 = p3 - c3;
                        if off3 <= MAX_OFFSET
                            && unsafe { core::ptr::read_unaligned(base.add(c3).cast::<u32>()).to_le() }
                                == (v3.to_le() as u32)
                        {
                            let ml3 = 4 + unsafe { match_len_fast(base, c3 + 4, p3 + 4, match_limit) };
                            if off3 <= MAX_REP_NEAR_OFFSET || ml3 >= 32 {
                                m_pos = p3;
                                m_cand = c3;
                                m_len = ml3;
                                break;
                            }
                        }
                    }
                }

                misses += 4;
                pos = p3 + step;
            }
        }

        if m_len == 0 {
            break;
        }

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
            if n_tok < 64 {
                if offset == rep0 || offset == rep1 || offset == rep2 {
                    rep0_probe_hits += 1;
                }
                if n_tok == 63 {
                    rep0_enabled = rep0_probe_hits >= 8;
                }
            }
            if rep0_enabled && offset == rep0 {
                *ohi_base.add(n_tok) = REP0_HI;
                s.has_rep_or_far = true;
            } else if rep0_enabled && offset == rep1 {
                rep1 = rep0;
                rep0 = offset;
                *ohi_base.add(n_tok) = REP1_HI;
                s.has_rep_or_far = true;
            } else if rep0_enabled && offset == rep2 {
                rep2 = rep1;
                rep1 = rep0;
                rep0 = offset;
                *ohi_base.add(n_tok) = REP2_HI;
                s.has_rep_or_far = true;
            } else if offset <= MAX_REP_NEAR_OFFSET {
                rep2 = rep1;
                rep1 = rep0;
                rep0 = offset;
                let om1 = (offset - 1) as u16;
                *olo_base.add(n_lo) = (om1 & 0xFF) as u8;
                *ohi_base.add(n_tok) = (om1 >> 8) as u8;
                n_lo += 1;
            } else {
                rep2 = rep1;
                rep1 = rep0;
                rep0 = offset;
                *ohi_base.add(n_tok) = FAR_HI;
                let o32 = offset as u32;
                s.far_offs.push((o32 & 0xFF) as u8);
                s.far_offs.push(((o32 >> 8) & 0xFF) as u8);
                s.far_offs.push(((o32 >> 16) & 0xFF) as u8);
                s.has_rep_or_far = true;
            }
            n_tok += 1;
        }

        pos = p + ml;
        anchor = pos;
        if pos >= 2 && pos < limit {
            unsafe {
                let vp = core::ptr::read_unaligned(base.add(pos - 2).cast::<u64>());
                *ht.add(hash6_fast(vp)) = epoch + (pos - 2) as u32;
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

    unsafe {
        s.tokens.set_len(n_tok);
        s.lits.set_len(n_lit);
        s.off_hi.set_len(n_tok);
        s.off_lo.set_len(n_lo);
    }
}

fn encode_aligned_chunk_into(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    epoch: u32,
    fast_mode: bool,
    s: &mut FastAlignedEncodeScratch,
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

    if !fast_mode {
        // TURBO: flag 0x04 direct zero-copy raw u16 offsets (no off_hi PIVCO, no vzip!)
        parse_chunk_turbo(src, chunk_start, chunk_end, epoch, s);

        if s.tokens.is_empty() || s.lits.len() > (block.len() * 63) / 64 {
            if looks_entropy_compressible(block, 2600) {
                encode_stream_pivco_gated(block, 2, 2600, &mut s.pivco_enc, &mut s.lit_wire);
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

        encode_stream_pivco_gated(&s.tokens, 6, 3400, &mut s.pivco_enc, &mut s.tok_wire);
        encode_stream_pivco_gated(&s.lits, 6, 3400, &mut s.pivco_enc, &mut s.lit_wire);

        let header_len = 1 + 6 * 4;
        let total = header_len
            + s.tok_wire.len()
            + s.lit_wire.len()
            + s.off16_raw.len()
            + s.ll_ex.len()
            + s.ml_ex.len();

        if total >= block.len() + 5 {
            dst.push(0x00);
            dst.extend_from_slice(&(block.len() as u32).to_le_bytes());
            dst.extend_from_slice(block);
            return;
        }

        dst.reserve(total);
        dst.push(0x04);
        dst.extend_from_slice(&(block.len() as u32).to_le_bytes());
        dst.extend_from_slice(&(s.tokens.len() as u32).to_le_bytes());
        dst.extend_from_slice(&(s.tok_wire.len() as u32).to_le_bytes());
        dst.extend_from_slice(&(s.lit_wire.len() as u32).to_le_bytes());
        dst.extend_from_slice(&(s.ll_ex.len() as u32).to_le_bytes());
        dst.extend_from_slice(&(s.ml_ex.len() as u32).to_le_bytes());
        dst.extend_from_slice(&s.tok_wire);
        dst.extend_from_slice(&s.lit_wire);
        dst.extend_from_slice(&s.off16_raw);
        dst.extend_from_slice(&s.ll_ex);
        dst.extend_from_slice(&s.ml_ex);
        return;
    }

    // FAST: 64 KiB L1D hash6 + adaptive rep0/far + PIVCO-PH on tokens, lits, off_hi
    parse_chunk_fast(src, chunk_start, chunk_end, epoch, s);

    if s.tokens.is_empty() || s.lits.len() > (block.len() * 63) / 64 {
        if looks_entropy_compressible(block, 3200) {
            encode_stream_pivco_gated(block, 5, 3200, &mut s.pivco_enc, &mut s.lit_wire);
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

    encode_stream_pivco_gated(&s.tokens, 2, 2300, &mut s.pivco_enc, &mut s.tok_wire);
    encode_stream_pivco_gated(&s.lits, 2, 2300, &mut s.pivco_enc, &mut s.lit_wire);
    encode_stream_pivco_gated(&s.off_hi, 3, 2300, &mut s.pivco_enc, &mut s.ohi_wire);

    let header_len = 1 + 9 * 4;
    let total = header_len
        + s.tok_wire.len()
        + s.lit_wire.len()
        + s.ohi_wire.len()
        + s.off_lo.len()
        + s.far_offs.len()
        + s.ll_ex.len()
        + s.ml_ex.len();

    if total >= block.len() + 5 {
        dst.push(0x00);
        dst.extend_from_slice(&(block.len() as u32).to_le_bytes());
        dst.extend_from_slice(block);
        return;
    }

    dst.reserve(total);
    dst.push(if s.has_rep_or_far { 0x05 } else { 0x01 });
    dst.extend_from_slice(&(block.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.tokens.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.off_lo.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.tok_wire.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.lit_wire.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.ohi_wire.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.far_offs.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.ll_ex.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.ml_ex.len() as u32).to_le_bytes());
    dst.extend_from_slice(&s.tok_wire);
    dst.extend_from_slice(&s.lit_wire);
    dst.extend_from_slice(&s.ohi_wire);
    dst.extend_from_slice(&s.off_lo);
    dst.extend_from_slice(&s.far_offs);
    dst.extend_from_slice(&s.ll_ex);
    dst.extend_from_slice(&s.ml_ex);
}

/// Ultra-fast-decode `Hyper-SPL` parser (ZXC SPL-class):
/// - 32 KiB L1D-resident 13-bit `hash6` 4-way batched parser (`step = 2`, 8 bytes/iter).
/// - Requires `ml >= 5` so every 3-byte SPL sequence saves >= 2 bytes (fewer sequences = faster decode!).
/// - Emits raw zero-copy `tokens`, `off8`/`off16`, unified `extras` (`s.ll_ex`), and raw `lits`.
fn parse_chunk_hyper(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    epoch: u32,
    s: &mut FastAlignedEncodeScratch,
) -> (usize, usize) {
    let chunk_len = chunk_end - chunk_start;
    s.prepare_chunk(chunk_len);
    if chunk_len <= 24 {
        s.lits.extend_from_slice(&src[chunk_start..chunk_end]);
        return (0, 0);
    }

    let base = src.as_ptr();
    let ht = s.ht_turbo.as_mut_ptr();
    let limit = chunk_end - 16;
    let match_limit = chunk_end - 4;
    let epoch_u = epoch as usize;

    let tok_base = s.tokens.as_mut_ptr();
    let lit_base = s.lits.as_mut_ptr();
    let off16_base = s.off16_raw.as_mut_ptr();
    let seq_base = s.hyper_seqs.as_mut_ptr();
    let mut n_tok = 0usize;
    let mut n_lit = 0usize;
    let mut max_off = 0usize;
    let mut n_esc = 0usize;

    let mut anchor = chunk_start;
    let mut pos = chunk_start;
    if pos == 0 {
        unsafe {
            let v0 = core::ptr::read_unaligned(base.cast::<u64>());
            *ht.add(hash6_turbo(v0)) = epoch;
        }
        pos = 1;
    }

    while pos + 4 < limit {
        let mut misses = 16usize; // starts at step = 2 (misses >> 3)
        let mut m_pos = 0usize;
        let mut m_cand = 0usize;

        while pos + 4 < limit {
            let step = misses >> 3;
            let p0 = pos;
            let p1 = pos + step;
            let p2 = p1 + step;
            let p3 = p2 + step;
            if p3 >= limit {
                break;
            }

            let v0 = unsafe { core::ptr::read_unaligned(base.add(p0).cast::<u64>()) };
            let v1 = unsafe { core::ptr::read_unaligned(base.add(p1).cast::<u64>()) };
            let v2 = unsafe { core::ptr::read_unaligned(base.add(p2).cast::<u64>()) };
            let v3 = unsafe { core::ptr::read_unaligned(base.add(p3).cast::<u64>()) };

            let h0 = hash6_turbo(v0);
            let h1 = hash6_turbo(v1);
            let h2 = hash6_turbo(v2);
            let h3 = hash6_turbo(v3);

            let r0 = unsafe { *ht.add(h0) };
            let r1 = unsafe { *ht.add(h1) };
            let r2 = unsafe { *ht.add(h2) };
            let r3 = unsafe { *ht.add(h3) };
            unsafe {
                *ht.add(h0) = epoch + p0 as u32;
                *ht.add(h1) = epoch + p1 as u32;
                *ht.add(h2) = epoch + p2 as u32;
                *ht.add(h3) = epoch + p3 as u32;
            }

            macro_rules! check_hyper {
                ($r:expr, $p:expr, $v:expr) => {
                    if $r >= epoch {
                        let c = ($r as usize) - epoch_u;
                        if c < $p && $p - c <= MAX_PURE_NEAR_OFFSET {
                            let cv = unsafe {
                                core::ptr::read_unaligned(base.add(c).cast::<u64>()).to_le()
                            };
                            // Require >= 5-byte match (eliminates 1-byte-saving 4B matches!)
                            if ((cv ^ $v.to_le()) & 0x0000_00FF_FFFF_FFFFu64) == 0 {
                                m_pos = $p;
                                m_cand = c;
                                break;
                            }
                        }
                    }
                };
            }

            check_hyper!(r0, p0, v0);
            check_hyper!(r1, p1, v1);
            check_hyper!(r2, p2, v2);
            check_hyper!(r3, p3, v3);

            misses += 6;
            pos = p3 + step;
        }

        if m_pos == 0 {
            break;
        }

        let mut p = m_pos;
        let mut c = m_cand;
        unsafe {
            while p > anchor && c > 0 && *base.add(p - 1) == *base.add(c - 1) {
                p -= 1;
                c -= 1;
            }
        }
        let ml = 5 + unsafe { match_len_fast(base, c + 5, p + 5, match_limit) };
        let offset = p - c;
        let ll = p - anchor;
        if offset > max_off {
            max_off = offset;
        }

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
            push_varlen(&mut s.ll_ex, ml_m4 - 15);
            15u8
        };
        if ll >= 15 || ml_m4 >= 15 {
            n_esc += 1;
        }
        let pak_ll = if ll < 255 {
            ll as u32
        } else {
            push_varlen(&mut s.pak_ex, ll - 255);
            255u32
        };
        let pak_ml = if ml_m4 < 255 {
            ml_m4 as u32
        } else {
            push_varlen(&mut s.pak_ex, ml_m4 - 255);
            255u32
        };

        unsafe {
            *tok_base.add(n_tok) = (ll_code << 4) | ml_code;
            let om1_u16 = (offset - 1) as u16;
            core::ptr::write_unaligned(off16_base.add(n_tok * 2).cast::<u16>(), om1_u16.to_le());
            let word = ((pak_ll << 24) | (pak_ml << 16) | (om1_u16 as u32)).to_le();
            core::ptr::write_unaligned(seq_base.add(n_tok * 4).cast::<u32>(), word);
            n_tok += 1;
        }

        pos = p + ml;
        anchor = pos;
    }

    if anchor < chunk_end {
        let rem = chunk_end - anchor;
        unsafe {
            core::ptr::copy_nonoverlapping(base.add(anchor), lit_base.add(n_lit), rem);
        }
        n_lit += rem;
    }

    unsafe {
        s.tokens.set_len(n_tok);
        s.lits.set_len(n_lit);
        s.off16_raw.set_len(n_tok * 2);
        s.hyper_seqs.set_len(n_tok * 4);
    }
    (max_off, n_esc)
}

fn emit_hyper_adaptive_block(
    block: &[u8],
    max_off: usize,
    n_esc: usize,
    aggressive_pak: bool,
    s: &FastAlignedEncodeScratch,
    dst: &mut Vec<u8>,
) {
    let n_seqs = s.tokens.len();
    if n_seqs == 0 {
        dst.push(0x00);
        dst.extend_from_slice(&(block.len() as u32).to_le_bytes());
        dst.extend_from_slice(block);
        return;
    }

    let off8 = max_off <= 256;
    let off_bytes_len = if off8 { n_seqs } else { n_seqs * 2 };
    let spl_total = (2 + 4 * 4) + n_seqs + off_bytes_len + s.ll_ex.len() + s.lits.len();
    let pak_total = (1 + 4 * 4) + s.hyper_seqs.len() + s.pak_ex.len() + s.lits.len();

    // Hyper uses aggressive >5% PAK (17.4 GB/s dec); HyperPlus uses >18% PAK (39.5% size, beats zxc-3!).
    let esc_trigger = if aggressive_pak {
        n_esc * 20 > n_seqs
    } else {
        n_esc * 11 > n_seqs * 2
    };
    let use_pak = !off8 && esc_trigger && pak_total < (block.len() * 15) / 16;
    let chosen_total = if use_pak { pak_total } else { spl_total };

    // Skip LZ on nearly-incompressible chunks (< 6.25% savings) -> raw memcpy (35-60 GB/s decode!)
    if chosen_total >= (block.len() * 15) / 16 || chosen_total >= block.len() + 5 {
        dst.push(0x00);
        dst.extend_from_slice(&(block.len() as u32).to_le_bytes());
        dst.extend_from_slice(block);
        return;
    }

    if use_pak {
        dst.reserve(pak_total);
        dst.push(0x08);
        dst.extend_from_slice(&(block.len() as u32).to_le_bytes());
        dst.extend_from_slice(&(n_seqs as u32).to_le_bytes());
        dst.extend_from_slice(&(s.lits.len() as u32).to_le_bytes());
        dst.extend_from_slice(&(s.pak_ex.len() as u32).to_le_bytes());
        dst.extend_from_slice(&s.hyper_seqs);
        dst.extend_from_slice(&s.pak_ex);
        dst.extend_from_slice(&s.lits);
    } else {
        dst.reserve(spl_total);
        dst.push(0x06);
        dst.push(u8::from(off8));
        dst.extend_from_slice(&(block.len() as u32).to_le_bytes());
        dst.extend_from_slice(&(n_seqs as u32).to_le_bytes());
        dst.extend_from_slice(&(s.lits.len() as u32).to_le_bytes());
        dst.extend_from_slice(&(s.ll_ex.len() as u32).to_le_bytes());
        dst.extend_from_slice(&s.tokens);
        if off8 {
            for i in 0..n_seqs {
                dst.push(s.off16_raw[i * 2]);
            }
        } else {
            dst.extend_from_slice(&s.off16_raw);
        }
        dst.extend_from_slice(&s.ll_ex);
        dst.extend_from_slice(&s.lits);
    }
}

fn encode_hyper_chunk_into(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    epoch: u32,
    s: &mut FastAlignedEncodeScratch,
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

    let (max_off, n_esc) = parse_chunk_hyper(src, chunk_start, chunk_end, epoch, s);
    emit_hyper_adaptive_block(block, max_off, n_esc, true, s, dst);
}

#[cold]
#[inline(never)]
unsafe fn wildcopy_32_neon_tail(mut dst: *mut u8, mut src: *const u8, rem: usize) {
    unsafe {
        let end = dst.add(rem);
        while dst < end {
            copy16_fast(dst, src);
            copy16_fast(dst.add(16), src.add(16));
            src = src.add(32);
            dst = dst.add(32);
        }
    }
}

#[cold]
#[inline(never)]
unsafe fn copy_match_long_neon(dst: *mut u8, off: usize, rem: usize) {
    unsafe {
        let msrc = dst.sub(off);
        if off >= 32 {
            wildcopy_32_neon_tail(dst, msrc, rem);
        } else {
            wildcopy_16(dst, msrc, rem);
        }
    }
}

/// ZXC PAK-class SWAR 4x-unrolled zero-copy LZ execution loop (`flag 0x08`):
/// - Packs all 8 `(ll8, ml8)` bytes of 4 sequences into ONE `u64` and checks `!= 0xFF` in 4 ops!
/// - Uses NEON `copy16_fast` for `ll <= 16` and `ml <= 32`, and `wildcopy_32_neon_tail` for `ml > 32`!
/// - Zero `String` drop glue, zero entropy decoding, zero post-64K offset bounds checks!
/// # Safety
/// `dst_ptr` must be valid for writes in `out_base..out_base + blen + 32` and reads in `0..out_base`.
/// `seqs_bytes.len()` must be `>= n_seqs * 4`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn execute_hyper_pak(
    dst_ptr: *mut u8,
    out_base: usize,
    blen: usize,
    seqs_bytes: &[u8],
    n_seqs: usize,
    extras: &[u8],
    lits: &[u8],
) -> Result<(), &'static str> {
    let lits_n = lits.len();
    let seq_ptr = seqs_bytes.as_ptr();
    let lit_ptr = lits.as_ptr();

    let mut out_pos = out_base;
    let block_end = out_base + blen;
    let mut lit_pos = 0usize;
    let mut ex_i = 0usize;
    let mut i = 0usize;

    // 4 inline PAK sequences (ll <= 254, ml <= 258) consume <= 4*254 + 32 = 1048 lits (reserve 1088)
    // and write <= 4*(254 + 258) + 64 = 2112 dst bytes (reserve 2144).
    const DST_MARGIN_4X: usize = 2144;
    const LIT_MARGIN_4X: usize = 1088;

    macro_rules! run_pak_4x {
        ($check_off:expr, $stop_pos:expr) => {
            if n_seqs - i >= 4
                && block_end - out_pos >= DST_MARGIN_4X
                && lits_n - lit_pos >= LIT_MARGIN_4X
            {
                unsafe {
                    let mut dst_p = dst_ptr.add(out_pos);
                    let safe_dst_end = dst_ptr.add(block_end - DST_MARGIN_4X);
                    let stop_dst = dst_ptr.add($stop_pos);
                    let mut lit_p = lit_ptr.add(lit_pos);
                    let safe_lit_end = lit_ptr.add(lits_n - LIT_MARGIN_4X);
                    let mut sp = seq_ptr.add(i * 4);
                    let sp_end_4 = seq_ptr.add((n_seqs - 4) * 4);

                    macro_rules! fast_pak_seq {
                        ($s:expr) => {{
                            let s: u32 = $s;
                            let ll = (s >> 24) as usize;
                            let ml = 4 + (((s >> 16) & 0xFF) as usize);
                            let off = 1 + (s & 0xFFFF) as usize;

                            copy16_fast(dst_p, lit_p);
                            if ll > 16 {
                                copy16_fast(dst_p.add(16), lit_p.add(16));
                                if ll > 32 {
                                    wildcopy_32_neon_tail(dst_p.add(32), lit_p.add(32), ll - 32);
                                }
                            }
                            lit_p = lit_p.add(ll);
                            dst_p = dst_p.add(ll);

                            if $check_off {
                                let cur_out = dst_p.offset_from(dst_ptr) as usize;
                                if off > cur_out {
                                    return Err("lzpc pak match offset OOB");
                                }
                            }
                            if off >= 16 {
                                let msrc = dst_p.sub(off);
                                copy16_fast(dst_p, msrc);
                                if ml > 16 {
                                    copy16_fast(dst_p.add(16), msrc.add(16));
                                    if ml > 32 {
                                        copy_match_long_neon(dst_p.add(32), off, ml - 32);
                                    }
                                }
                            } else {
                                copy_match_overlap_cold(dst_p, off, ml, 512);
                            }
                            dst_p = dst_p.add(ml);
                        }};
                    }

                    while sp <= sp_end_4
                        && dst_p <= safe_dst_end
                        && lit_p <= safe_lit_end
                        && (!$check_off || dst_p < stop_dst)
                    {
                        let p01 = core::ptr::read_unaligned(sp.cast::<u64>()).to_le();
                        let p23 = core::ptr::read_unaligned(sp.add(8).cast::<u64>()).to_le();
                        // Pack all 8 (ll8, ml8) bytes of 4 sequences into ONE u64 and check none == 0xFF!
                        let hi01 = (p01 >> 16) & 0x0000_FFFF_0000_FFFFu64;
                        let hi23 = (p23 >> 16) & 0x0000_FFFF_0000_FFFFu64;
                        let packed_hm = hi01 | (hi23 << 16);
                        let has_255 = (((packed_hm & 0x7F7F_7F7F_7F7F_7F7F)
                            + 0x0101_0101_0101_0101)
                            & packed_hm
                            & 0x8080_8080_8080_8080)
                            != 0;

                        if !has_255 {
                            fast_pak_seq!(p01 as u32);
                            fast_pak_seq!((p01 >> 32) as u32);
                            fast_pak_seq!(p23 as u32);
                            fast_pak_seq!((p23 >> 32) as u32);
                            sp = sp.add(16);
                            continue;
                        }

                        // Rare escape (< 0.5%): process 1 sequence
                        let s = p01 as u32;
                        sp = sp.add(4);
                        let ll_c = (s >> 24) as usize;
                        let ml_c = ((s >> 16) & 0xFF) as usize;
                        let off = 1 + (s & 0xFFFF) as usize;
                        let cur_lit = lit_p.offset_from(lit_ptr) as usize;
                        let cur_out = dst_p.offset_from(dst_ptr) as usize;
                        let ll = if ll_c < 255 {
                            ll_c
                        } else {
                            255 + read_varlen(extras, &mut ex_i)?
                        };
                        if ll > 0 {
                            if ll > lits_n - cur_lit || ll > block_end - cur_out {
                                return Err("lzpc pak lit OOB");
                            }
                            if lits_n - cur_lit >= ll + 32 && block_end - cur_out >= ll + 32 {
                                wildcopy_16(dst_p, lit_p, ll);
                            } else {
                                core::ptr::copy_nonoverlapping(lit_p, dst_p, ll);
                            }
                            lit_p = lit_p.add(ll);
                            dst_p = dst_p.add(ll);
                        }
                        let cur_out2 = dst_p.offset_from(dst_ptr) as usize;
                        if $check_off && off > cur_out2 {
                            return Err("lzpc pak match offset OOB");
                        }
                        let ml = if ml_c < 255 {
                            4 + ml_c
                        } else {
                            259 + read_varlen(extras, &mut ex_i)?
                        };
                        let rem_dst = block_end - cur_out2;
                        if ml > rem_dst {
                            return Err("lzpc pak match OOB");
                        }
                        copy_match_overlap_cold(dst_p, off, ml, rem_dst);
                        dst_p = dst_p.add(ml);
                    }

                    out_pos = dst_p.offset_from(dst_ptr) as usize;
                    lit_pos = lit_p.offset_from(lit_ptr) as usize;
                    i = (sp.offset_from(seq_ptr) as usize) >> 2;
                }
            }
        };
    }

    if out_pos < 65_536 {
        run_pak_4x!(true, 65_536usize.min(block_end));
    }
    if out_pos >= 65_536 {
        run_pak_4x!(false, block_end);
    }

    // Checked 1x tail
    while i < n_seqs {
        let s = unsafe { core::ptr::read_unaligned(seq_ptr.add(i * 4).cast::<u32>()).to_le() };
        let ll_c = (s >> 24) as usize;
        let ml_c = ((s >> 16) & 0xFF) as usize;
        let off = 1 + (s & 0xFFFF) as usize;

        let ll = if ll_c < 255 {
            ll_c
        } else {
            255 + read_varlen(extras, &mut ex_i)?
        };
        if ll > 0 {
            if ll > lits_n - lit_pos || ll > block_end - out_pos {
                return Err("lzpc pak tail lit OOB");
            }
            unsafe {
                core::ptr::copy_nonoverlapping(lit_ptr.add(lit_pos), dst_ptr.add(out_pos), ll);
            }
            lit_pos += ll;
            out_pos += ll;
        }
        let ml = if ml_c < 255 {
            4 + ml_c
        } else {
            259 + read_varlen(extras, &mut ex_i)?
        };
        if off > out_pos || ml > block_end - out_pos {
            return Err("lzpc pak tail match OOB");
        }
        unsafe {
            copy_match_overlap_cold(dst_ptr.add(out_pos), off, ml, block_end - out_pos);
        }
        out_pos += ml;
        i += 1;
    }

    if ex_i != extras.len() {
        return Err("lzpc pak trailing extras bytes");
    }
    let rem = lits_n - lit_pos;
    if out_pos + rem != block_end {
        return Err("lzpc pak block tail mismatch");
    }
    if rem > 0 {
        unsafe {
            core::ptr::copy_nonoverlapping(lit_ptr.add(lit_pos), dst_ptr.add(out_pos), rem);
        }
    }
    Ok(())
}

#[cold]
#[inline(never)]
unsafe fn copy_match_overlap_cold(dst: *mut u8, off: usize, ml: usize, rem_dst: usize) {
    unsafe {
        if rem_dst >= ml + 32 {
            copy_match_simd(dst, off, ml);
        } else {
            for j in 0..ml {
                *dst.add(j) = *dst.add(j).sub(off);
            }
        }
    }
}

#[inline(always)]
unsafe fn copy16_fast(dst: *mut u8, src: *const u8) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::{vld1q_u8, vst1q_u8};
        vst1q_u8(dst, vld1q_u8(src));
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        core::ptr::copy_nonoverlapping(src, dst, 16);
    }
}

/// ZXC-class SWAR 4x-unrolled zero-copy LZ execution loop (`flag 0x06`, `Result<(), &'static str>`):
/// - ZERO `String` allocation / drop glue inside the hot loop!
/// - ONE SWAR check `(t4 & (t4 >> 1) & (t4 >> 2) & (t4 >> 3) & 0x1111_1111) == 0` verifies
///   ALL 8 nibbles of ALL 4 sequences have `ll < 15 && ml < 19` at once!
/// - Zero-branch NEON `vld1q_u8`/`vst1q_u8` 16B copies, zero post-threshold offset checks!
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn execute_hyper_spl<const OFF8: bool>(
    dst_ptr: *mut u8,
    out_base: usize,
    blen: usize,
    tokens: &[u8],
    offsets: &[u8],
    extras: &[u8],
    lits: &[u8],
) -> Result<(), &'static str> {
    let n_seqs = tokens.len();
    let lits_n = lits.len();
    let tok_ptr = tokens.as_ptr();
    let off_ptr = offsets.as_ptr();
    let lit_ptr = lits.as_ptr();
    let off_step: usize = if OFF8 { 1 } else { 2 };
    let off_span: usize = if OFF8 { 256 } else { 65_536 };

    let mut out_pos = out_base;
    let block_end = out_base + blen;
    let mut lit_pos = 0usize;
    let mut ex_i = 0usize;
    let mut i = 0usize;

    // 4 inline SPL sequences consume <= 4*14 + 16 = 72 B lits (reserve 80 B)
    // and write <= 4*(14 + 18) + 32 = 160 B dst (reserve 192 B).
    macro_rules! run_spl_4x {
        ($check_off:expr, $stop_pos:expr) => {
            if n_seqs - i >= 4 && block_end - out_pos >= 192 && lits_n - lit_pos >= 80 {
                unsafe {
                    let mut dst_p = dst_ptr.add(out_pos);
                    let safe_dst_end = dst_ptr.add(block_end - 192);
                    let stop_dst = dst_ptr.add($stop_pos);
                    let mut lit_p = lit_ptr.add(lit_pos);
                    let safe_lit_end = lit_ptr.add(lits_n - 80);
                    let mut tok_p = tok_ptr.add(i);
                    let tok_end_4 = tok_ptr.add(n_seqs - 4);
                    let mut off_p = off_ptr.add(i * off_step);

                    macro_rules! fast_seq {
                        ($ll:expr, $ml:expr, $off:expr) => {{
                            let ll = $ll;
                            let ml = 4 + $ml;
                            let off = $off;
                            copy16_fast(dst_p, lit_p);
                            lit_p = lit_p.add(ll);
                            dst_p = dst_p.add(ll);
                            if $check_off {
                                let cur_out = dst_p.offset_from(dst_ptr) as usize;
                                if off > cur_out {
                                    return Err("lzpc hyper match offset OOB");
                                }
                            }
                            if off >= 16 {
                                let msrc = dst_p.sub(off);
                                copy16_fast(dst_p, msrc);
                                if ml > 16 {
                                    copy16_fast(dst_p.add(16), msrc.add(16));
                                }
                            } else {
                                copy_match_overlap_cold(dst_p, off, ml, 64);
                            }
                            dst_p = dst_p.add(ml);
                        }};
                    }

                    while tok_p <= tok_end_4
                        && dst_p <= safe_dst_end
                        && lit_p <= safe_lit_end
                        && (!$check_off || dst_p < stop_dst)
                    {
                        let t4 = core::ptr::read_unaligned(tok_p.cast::<u32>()).to_le();
                        // SWAR check: true iff NO nibble in t4 is 0xF (all 4 ll < 15 && all 4 ml_c < 15)!
                        if (t4 & (t4 >> 1) & (t4 >> 2) & (t4 >> 3) & 0x1111_1111) == 0 {
                            let o4: u64 = if OFF8 {
                                let mut x =
                                    core::ptr::read_unaligned(off_p.cast::<u32>()).to_le() as u64;
                                x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFFu64;
                                (x | (x << 8)) & 0x00FF_00FF_00FF_00FFu64
                            } else {
                                core::ptr::read_unaligned(off_p.cast::<u64>()).to_le()
                            };

                            fast_seq!(((t4 >> 4) & 0xF) as usize, (t4 & 0xF) as usize, 1 + (o4 & 0xFFFF) as usize);
                            fast_seq!(((t4 >> 12) & 0xF) as usize, ((t4 >> 8) & 0xF) as usize, 1 + ((o4 >> 16) & 0xFFFF) as usize);
                            fast_seq!(((t4 >> 20) & 0xF) as usize, ((t4 >> 16) & 0xF) as usize, 1 + ((o4 >> 32) & 0xFFFF) as usize);
                            fast_seq!((t4 >> 28) as usize, ((t4 >> 24) & 0xF) as usize, 1 + (o4 >> 48) as usize);

                            tok_p = tok_p.add(4);
                            off_p = off_p.add(4 * off_step);
                            continue;
                        }

                        // Single-sequence escape handling (advances by 1)
                        let ll_c = ((t4 >> 4) & 0xF) as usize;
                        let ml_c = (t4 & 0xF) as usize;
                        let off = 1 + if OFF8 {
                            *off_p as usize
                        } else {
                            core::ptr::read_unaligned(off_p.cast::<u16>()).to_le() as usize
                        };
                        tok_p = tok_p.add(1);
                        off_p = off_p.add(off_step);

                        let ll = if ll_c < 15 {
                            copy16_fast(dst_p, lit_p);
                            ll_c
                        } else {
                            let v = read_varlen(extras, &mut ex_i)
                                .map_err(|_| "lzpc hyper varlen OOB")?;
                            let ll = 15 + v;
                            let cur_lit = lit_p.offset_from(lit_ptr) as usize;
                            let cur_out = dst_p.offset_from(dst_ptr) as usize;
                            if ll > lits_n - cur_lit || ll > block_end - cur_out {
                                return Err("lzpc hyper lit OOB");
                            }
                            if lits_n - cur_lit >= ll + 32 && block_end - cur_out >= ll + 32 {
                                wildcopy_16(dst_p, lit_p, ll);
                            } else {
                                core::ptr::copy_nonoverlapping(lit_p, dst_p, ll);
                            }
                            ll
                        };
                        lit_p = lit_p.add(ll);
                        dst_p = dst_p.add(ll);

                        let cur_out2 = dst_p.offset_from(dst_ptr) as usize;
                        if $check_off && off > cur_out2 {
                            return Err("lzpc hyper match offset OOB");
                        }
                        let ml = if ml_c < 15 {
                            4 + ml_c
                        } else {
                            let v = read_varlen(extras, &mut ex_i)
                                .map_err(|_| "lzpc hyper varlen OOB")?;
                            19 + v
                        };
                        let rem_dst = block_end - cur_out2;
                        if ml > rem_dst {
                            return Err("lzpc hyper match OOB");
                        }
                        if off >= 16 && rem_dst >= ml + 32 {
                            copy_match_simd(dst_p, off, ml);
                        } else {
                            copy_match_overlap_cold(dst_p, off, ml, rem_dst);
                        }
                        dst_p = dst_p.add(ml);
                    }

                    out_pos = dst_p.offset_from(dst_ptr) as usize;
                    lit_pos = lit_p.offset_from(lit_ptr) as usize;
                    i = tok_p.offset_from(tok_ptr) as usize;
                }
            }
        };
    }

    if out_pos < off_span {
        run_spl_4x!(true, off_span.min(block_end));
    }
    if out_pos >= off_span {
        run_spl_4x!(false, block_end);
    }

    // Phase C: Checked 1x tail
    while i < n_seqs {
        let tok = unsafe { *tok_ptr.add(i) };
        let ll_c = (tok >> 4) as usize;
        let ml_c = (tok & 0x0F) as usize;
        let ll = if ll_c < 15 {
            ll_c
        } else {
            15 + read_varlen(extras, &mut ex_i).map_err(|_| "lzpc hyper tail varlen OOB")?
        };
        if ll > 0 {
            if ll > lits_n - lit_pos || ll > block_end - out_pos {
                return Err("lzpc hyper tail lit OOB");
            }
            unsafe {
                core::ptr::copy_nonoverlapping(lit_ptr.add(lit_pos), dst_ptr.add(out_pos), ll);
            }
            lit_pos += ll;
            out_pos += ll;
        }
        let ml = if ml_c < 15 {
            4 + ml_c
        } else {
            19 + read_varlen(extras, &mut ex_i).map_err(|_| "lzpc hyper tail varlen OOB")?
        };
        let off = 1 + if OFF8 {
            unsafe { *off_ptr.add(i) as usize }
        } else {
            unsafe { core::ptr::read_unaligned(off_ptr.add(i * 2).cast::<u16>()).to_le() as usize }
        };
        if off > out_pos || ml > block_end - out_pos {
            return Err("lzpc hyper tail match OOB");
        }
        unsafe {
            copy_match_overlap_cold(dst_ptr.add(out_pos), off, ml, block_end - out_pos);
        }
        out_pos += ml;
        i += 1;
    }

    if ex_i != extras.len() {
        return Err("lzpc hyper trailing extras bytes");
    }
    let rem = lits_n - lit_pos;
    if out_pos + rem != block_end {
        return Err("lzpc hyper block tail mismatch");
    }
    if rem > 0 {
        unsafe {
            core::ptr::copy_nonoverlapping(lit_ptr.add(lit_pos), dst_ptr.add(out_pos), rem);
        }
    }
    Ok(())
}

struct FastAlignedDecodeScratch {
    pivco_dec: ByteDecoder,
    tokens: Vec<u8>,
    lits: Vec<u8>,
    off_hi: Vec<u8>,
    off16_bytes: Vec<u8>,
    off32: Vec<u32>,
}

impl FastAlignedDecodeScratch {
    fn new() -> Self {
        Self {
            pivco_dec: ByteDecoder::new(),
            tokens: vec![0u8; CHUNK_SIZE / 4 + 16],
            lits: vec![0u8; CHUNK_SIZE + 64],
            off_hi: vec![0u8; CHUNK_SIZE / 4 + 16],
            off16_bytes: vec![0u8; CHUNK_SIZE / 2 + 32],
            off32: vec![0u32; CHUNK_SIZE / 4 + 16],
        }
    }
}

/// 2x-unrolled pure-near `u16` execution loop operating directly on little-endian `off16_bytes`:
/// - Works zero-copy directly on wire bytes for `flag 0x04` OR NEON-zipped bytes for `flag 0x01`!
/// - `Result<(), &'static str>` (zero `String` drop glue in hot loop!) + NEON `copy16_fast` + `copy_match_overlap_cold`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn execute_lz_u16_bytes(
    dst_ptr: *mut u8,
    out_base: usize,
    blen: usize,
    tokens: &[u8],
    lits: &[u8],
    off16_bytes: &[u8],
    ll_ex: &[u8],
    ml_ex: &[u8],
) -> Result<(), &'static str> {
    let n_seqs = tokens.len();
    debug_assert!(off16_bytes.len() >= n_seqs * 2);
    let lits_n = lits.len();
    let lit_ptr = lits.as_ptr();
    let tok_ptr = tokens.as_ptr();
    let off_ptr = off16_bytes.as_ptr();

    let mut out_pos = out_base;
    let block_end = out_base + blen;
    let mut lit_pos = 0usize;
    let mut lle_i = 0usize;
    let mut mle_i = 0usize;
    let mut i = 0usize;

    // Phase A: Pre-64KiB (checks `off <= out_pos`)
    while i < n_seqs && out_pos < 65_536 && block_end - out_pos >= 40 && lits_n - lit_pos >= 16 {
        let tok = unsafe { *tok_ptr.add(i) };
        let ll_code = (tok >> 4) as usize;
        let ml_code = (tok & 0x0F) as usize;
        let off = 1 + unsafe { core::ptr::read_unaligned(off_ptr.add(i * 2).cast::<u16>()).to_le() as usize };

        if ll_code < 15 && ml_code <= 12 {
            unsafe {
                copy16_fast(dst_ptr.add(out_pos), lit_ptr.add(lit_pos));
            }
            lit_pos += ll_code;
            out_pos += ll_code;
            if off > out_pos {
                return Err("lzpc match offset OOB");
            }
            let ml = 4 + ml_code;
            unsafe {
                let d = dst_ptr.add(out_pos);
                if off >= 16 {
                    copy16_fast(d, d.sub(off));
                } else {
                    copy_match_overlap_cold(d, off, ml, block_end - out_pos);
                }
            }
            out_pos += ml;
            i += 1;
            continue;
        }

        let ll = if ll_code < 15 {
            ll_code
        } else {
            15 + read_varlen(ll_ex, &mut lle_i)?
        };
        if ll > 0 {
            if ll > lits_n - lit_pos || ll > block_end - out_pos {
                return Err("lzpc lit OOB");
            }
            unsafe {
                if lits_n - lit_pos >= ll + 32 && block_end - out_pos >= ll + 32 {
                    wildcopy_16(dst_ptr.add(out_pos), lit_ptr.add(lit_pos), ll);
                } else {
                    core::ptr::copy_nonoverlapping(lit_ptr.add(lit_pos), dst_ptr.add(out_pos), ll);
                }
            }
            lit_pos += ll;
            out_pos += ll;
        }
        let ml = if ml_code < 15 {
            4 + ml_code
        } else {
            19 + read_varlen(ml_ex, &mut mle_i)?
        };
        if off > out_pos || ml > block_end - out_pos {
            return Err("lzpc match OOB");
        }
        unsafe {
            copy_match_overlap_cold(dst_ptr.add(out_pos), off, ml, block_end - out_pos);
        }
        out_pos += ml;
        i += 1;
    }

    // Phase B (ULTRA-HOT 2x-UNROLLED SWAR LOOP after 64 KiB): ZERO OFFSET BOUNDS CHECKS!
    // 2 fast sequences (ll <= 14, ml <= 18) consume <= 28 lits (+16 slack = 44) and write <= 64 + 32 = 96 B (reserve 112 B).
    if out_pos >= 65_536 && n_seqs - i >= 2 && block_end - out_pos >= 112 && lits_n - lit_pos >= 44 {
        unsafe {
            let mut dst_p = dst_ptr.add(out_pos);
            let safe_dst_end = dst_ptr.add(block_end - 112);
            let mut lit_p = lit_ptr.add(lit_pos);
            let safe_lit_end = lit_ptr.add(lits_n - 44);
            let mut tok_p = tok_ptr.add(i);
            let tok_end_minus_1 = tok_ptr.add(n_seqs - 1);
            let mut off_p = off_ptr.add(i * 2);

            while tok_p < tok_end_minus_1 && dst_p <= safe_dst_end && lit_p <= safe_lit_end {
                let t2 = core::ptr::read_unaligned(tok_p.cast::<u16>()).to_le();
                let o2 = core::ptr::read_unaligned(off_p.cast::<u32>()).to_le();
                let t0 = (t2 & 0xFF) as usize;
                let t1 = (t2 >> 8) as usize;

                let ll0 = t0 >> 4;
                let ml0 = t0 & 0x0F;
                let ll1 = t1 >> 4;
                let ml1 = t1 & 0x0F;

                // SWAR check: true iff ALL 4 nibbles in t2 are < 15 (ll <= 14, ml <= 18)!
                if (t2 & (t2 >> 1) & (t2 >> 2) & (t2 >> 3) & 0x1111) == 0 {
                    // Sequence 0
                    copy16_fast(dst_p, lit_p);
                    lit_p = lit_p.add(ll0);
                    dst_p = dst_p.add(ll0);
                    let off0 = 1 + (o2 & 0xFFFF) as usize;
                    let mlen0 = 4 + ml0;
                    if off0 >= 16 {
                        let msrc = dst_p.sub(off0);
                        copy16_fast(dst_p, msrc);
                        if mlen0 > 16 {
                            copy16_fast(dst_p.add(16), msrc.add(16));
                        }
                    } else {
                        copy_match_overlap_cold(dst_p, off0, mlen0, 64);
                    }
                    dst_p = dst_p.add(mlen0);

                    // Sequence 1
                    copy16_fast(dst_p, lit_p);
                    lit_p = lit_p.add(ll1);
                    dst_p = dst_p.add(ll1);
                    let off1 = 1 + (o2 >> 16) as usize;
                    let mlen1 = 4 + ml1;
                    if off1 >= 16 {
                        let msrc = dst_p.sub(off1);
                        copy16_fast(dst_p, msrc);
                        if mlen1 > 16 {
                            copy16_fast(dst_p.add(16), msrc.add(16));
                        }
                    } else {
                        copy_match_overlap_cold(dst_p, off1, mlen1, 64);
                    }
                    dst_p = dst_p.add(mlen1);

                    tok_p = tok_p.add(2);
                    off_p = off_p.add(4);
                    continue;
                }

                // Single-sequence escape handling (advances by 1)
                tok_p = tok_p.add(1);
                off_p = off_p.add(2);
                let cur_lit = lit_p.offset_from(lit_ptr) as usize;
                let cur_out = dst_p.offset_from(dst_ptr) as usize;
                let ll = if ll0 < 15 {
                    ll0
                } else {
                    15 + read_varlen(ll_ex, &mut lle_i)?
                };
                if ll > 0 {
                    if ll > lits_n - cur_lit || ll > block_end - cur_out {
                        return Err("lzpc lit OOB");
                    }
                    if lits_n - cur_lit >= ll + 32 && block_end - cur_out >= ll + 32 {
                        wildcopy_16(dst_p, lit_p, ll);
                    } else {
                        core::ptr::copy_nonoverlapping(lit_p, dst_p, ll);
                    }
                    lit_p = lit_p.add(ll);
                    dst_p = dst_p.add(ll);
                }
                let ml = if ml0 < 15 {
                    4 + ml0
                } else {
                    19 + read_varlen(ml_ex, &mut mle_i)?
                };
                let off0 = 1 + (o2 & 0xFFFF) as usize;
                let cur_out2 = dst_p.offset_from(dst_ptr) as usize;
                let rem_dst = block_end - cur_out2;
                if ml > rem_dst {
                    return Err("lzpc match OOB");
                }
                if off0 >= 16 && rem_dst >= ml + 32 {
                    copy_match_simd(dst_p, off0, ml);
                } else {
                    copy_match_overlap_cold(dst_p, off0, ml, rem_dst);
                }
                dst_p = dst_p.add(ml);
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
            if ll > lits_n - lit_pos || ll > block_end - out_pos {
                return Err("lzpc tail lit OOB");
            }
            unsafe {
                core::ptr::copy_nonoverlapping(lit_ptr.add(lit_pos), dst_ptr.add(out_pos), ll);
            }
            lit_pos += ll;
            out_pos += ll;
        }
        let ml = if ml_code < 15 {
            4 + ml_code
        } else {
            19 + read_varlen(ml_ex, &mut mle_i)?
        };
        let off = 1 + unsafe { core::ptr::read_unaligned(off_ptr.add(i * 2).cast::<u16>()).to_le() as usize };
        if off > out_pos || ml > block_end - out_pos {
            return Err("lzpc tail match OOB");
        }
        unsafe {
            copy_match_overlap_cold(dst_ptr.add(out_pos), off, ml, block_end - out_pos);
        }
        out_pos += ml;
        i += 1;
    }

    if lle_i != ll_ex.len() || mle_i != ml_ex.len() {
        return Err("lzpc trailing varlen bytes");
    }
    let rem = lits_n - lit_pos;
    if out_pos + rem != block_end {
        return Err("lzpc block tail mismatch");
    }
    if rem > 0 {
        unsafe {
            core::ptr::copy_nonoverlapping(lit_ptr.add(lit_pos), dst_ptr.add(out_pos), rem);
        }
    }
    Ok(())
}

/// Tight raw-pointer `u32` execution loop (for chunks with `rep`/`far`), const-generic on `HOISTED_OFF_OK`.
/// Uses `Result<(), &'static str>` + NEON `copy16_fast` + `copy_match_overlap_cold`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn execute_lz_u32<const HOISTED_OFF_OK: bool>(
    dst_ptr: *mut u8,
    out_base: usize,
    blen: usize,
    tokens: &[u8],
    lits: &[u8],
    off32: &[u32],
    ll_ex: &[u8],
    ml_ex: &[u8],
) -> Result<(), &'static str> {
    let n_seqs = tokens.len();
    let lits_n = lits.len();
    let lit_ptr = lits.as_ptr();
    let tok_ptr = tokens.as_ptr();
    let off_ptr = off32.as_ptr();

    let mut out_pos = out_base;
    let block_end = out_base + blen;
    let mut lit_pos = 0usize;
    let mut lle_i = 0usize;
    let mut mle_i = 0usize;
    let mut i = 0usize;

    if HOISTED_OFF_OK && n_seqs >= 2 && block_end - out_pos >= 112 && lits_n - lit_pos >= 44 {
        unsafe {
            let mut dst_p = dst_ptr.add(out_pos);
            let safe_dst_end = dst_ptr.add(block_end - 112);
            let mut lit_p = lit_ptr.add(lit_pos);
            let safe_lit_end = lit_ptr.add(lits_n - 44);
            let mut tok_p = tok_ptr;
            let tok_end_minus_1 = tok_ptr.add(n_seqs - 1);
            let mut off_p = off_ptr;

            while tok_p < tok_end_minus_1 && dst_p <= safe_dst_end && lit_p <= safe_lit_end {
                let t2 = core::ptr::read_unaligned(tok_p.cast::<u16>()).to_le();
                let t0 = (t2 & 0xFF) as usize;
                let t1 = (t2 >> 8) as usize;
                let ll0 = t0 >> 4;
                let ml0 = t0 & 0x0F;
                let ll1 = t1 >> 4;
                let ml1 = t1 & 0x0F;

                if (t2 & (t2 >> 1) & (t2 >> 2) & (t2 >> 3) & 0x1111) == 0 {
                    let off0 = *off_p as usize;
                    let off1 = *off_p.add(1) as usize;

                    copy16_fast(dst_p, lit_p);
                    lit_p = lit_p.add(ll0);
                    dst_p = dst_p.add(ll0);
                    let mlen0 = 4 + ml0;
                    if off0 >= 16 {
                        let msrc = dst_p.sub(off0);
                        copy16_fast(dst_p, msrc);
                        if mlen0 > 16 {
                            copy16_fast(dst_p.add(16), msrc.add(16));
                        }
                    } else {
                        copy_match_overlap_cold(dst_p, off0, mlen0, 64);
                    }
                    dst_p = dst_p.add(mlen0);

                    copy16_fast(dst_p, lit_p);
                    lit_p = lit_p.add(ll1);
                    dst_p = dst_p.add(ll1);
                    let mlen1 = 4 + ml1;
                    if off1 >= 16 {
                        let msrc = dst_p.sub(off1);
                        copy16_fast(dst_p, msrc);
                        if mlen1 > 16 {
                            copy16_fast(dst_p.add(16), msrc.add(16));
                        }
                    } else {
                        copy_match_overlap_cold(dst_p, off1, mlen1, 64);
                    }
                    dst_p = dst_p.add(mlen1);

                    tok_p = tok_p.add(2);
                    off_p = off_p.add(2);
                    continue;
                }

                tok_p = tok_p.add(1);
                let off0 = *off_p as usize;
                off_p = off_p.add(1);
                let cur_lit = lit_p.offset_from(lit_ptr) as usize;
                let cur_out = dst_p.offset_from(dst_ptr) as usize;
                let ll = if ll0 < 15 {
                    ll0
                } else {
                    15 + read_varlen(ll_ex, &mut lle_i)?
                };
                if ll > 0 {
                    if ll > lits_n - cur_lit || ll > block_end - cur_out {
                        return Err("lzpc lit OOB");
                    }
                    if lits_n - cur_lit >= ll + 32 && block_end - cur_out >= ll + 32 {
                        wildcopy_16(dst_p, lit_p, ll);
                    } else {
                        core::ptr::copy_nonoverlapping(lit_p, dst_p, ll);
                    }
                    lit_p = lit_p.add(ll);
                    dst_p = dst_p.add(ll);
                }
                let ml = if ml0 < 15 {
                    4 + ml0
                } else {
                    19 + read_varlen(ml_ex, &mut mle_i)?
                };
                let cur_out2 = dst_p.offset_from(dst_ptr) as usize;
                let rem_dst = block_end - cur_out2;
                if ml > rem_dst {
                    return Err("lzpc match OOB");
                }
                if off0 >= 16 && rem_dst >= ml + 32 {
                    copy_match_simd(dst_p, off0, ml);
                } else {
                    copy_match_overlap_cold(dst_p, off0, ml, rem_dst);
                }
                dst_p = dst_p.add(ml);
            }

            out_pos = dst_p.offset_from(dst_ptr) as usize;
            lit_pos = lit_p.offset_from(lit_ptr) as usize;
            i = tok_p.offset_from(tok_ptr) as usize;
        }
    } else if !HOISTED_OFF_OK && block_end - out_pos >= 40 && lits_n - lit_pos >= 16 {
        unsafe {
            let mut dst_p = dst_ptr.add(out_pos);
            let safe_dst_end = dst_ptr.add(block_end - 40);
            let mut lit_p = lit_ptr.add(lit_pos);
            let safe_lit_end = lit_ptr.add(lits_n - 16);
            let mut tok_p = tok_ptr;
            let tok_end = tok_ptr.add(n_seqs);
            let mut off_p = off_ptr;

            while tok_p < tok_end && dst_p <= safe_dst_end && lit_p <= safe_lit_end {
                let tok = *tok_p;
                tok_p = tok_p.add(1);
                let ll_code = (tok >> 4) as usize;
                let ml_code = (tok & 0x0F) as usize;
                let off = *off_p as usize;
                off_p = off_p.add(1);

                if ll_code < 15 && ml_code <= 12 {
                    copy16_fast(dst_p, lit_p);
                    lit_p = lit_p.add(ll_code);
                    dst_p = dst_p.add(ll_code);

                    if !HOISTED_OFF_OK {
                        let cur_out = dst_p.offset_from(dst_ptr) as usize;
                        if off > cur_out {
                            return Err("lzpc match offset OOB");
                        }
                    }
                    let ml = 4 + ml_code;
                    if off >= 16 {
                        copy16_fast(dst_p, dst_p.sub(off));
                    } else {
                        copy_match_overlap_cold(dst_p, off, ml, 64);
                    }
                    dst_p = dst_p.add(ml);
                    continue;
                }

                let cur_lit = lit_p.offset_from(lit_ptr) as usize;
                let cur_out = dst_p.offset_from(dst_ptr) as usize;
                let ll = if ll_code < 15 {
                    ll_code
                } else {
                    15 + read_varlen(ll_ex, &mut lle_i)?
                };
                if ll > 0 {
                    if ll > lits_n - cur_lit || ll > block_end - cur_out {
                        return Err("lzpc lit OOB");
                    }
                    if lits_n - cur_lit >= ll + 32 && block_end - cur_out >= ll + 32 {
                        wildcopy_16(dst_p, lit_p, ll);
                    } else {
                        core::ptr::copy_nonoverlapping(lit_p, dst_p, ll);
                    }
                    lit_p = lit_p.add(ll);
                    dst_p = dst_p.add(ll);
                }
                let ml = if ml_code < 15 {
                    4 + ml_code
                } else {
                    19 + read_varlen(ml_ex, &mut mle_i)?
                };
                let cur_out2 = dst_p.offset_from(dst_ptr) as usize;
                let rem_dst = block_end - cur_out2;
                if (!HOISTED_OFF_OK && off > cur_out2) || ml > rem_dst {
                    return Err("lzpc match OOB");
                }
                copy_match_overlap_cold(dst_p, off, ml, rem_dst);
                dst_p = dst_p.add(ml);
            }

            out_pos = dst_p.offset_from(dst_ptr) as usize;
            lit_pos = lit_p.offset_from(lit_ptr) as usize;
            i = tok_p.offset_from(tok_ptr) as usize;
        }
    }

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
            if ll > lits_n - lit_pos || ll > block_end - out_pos {
                return Err("lzpc tail lit OOB");
            }
            unsafe {
                core::ptr::copy_nonoverlapping(lit_ptr.add(lit_pos), dst_ptr.add(out_pos), ll);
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
        if off == 0 || off > out_pos || ml > block_end - out_pos {
            return Err("lzpc tail match OOB");
        }
        unsafe {
            copy_match_overlap_cold(dst_ptr.add(out_pos), off, ml, block_end - out_pos);
        }
        out_pos += ml;
        i += 1;
    }

    if lle_i != ll_ex.len() || mle_i != ml_ex.len() {
        return Err("lzpc trailing varlen bytes");
    }
    let rem = lits_n - lit_pos;
    if out_pos + rem != block_end {
        return Err("lzpc block tail mismatch");
    }
    if rem > 0 {
        unsafe {
            core::ptr::copy_nonoverlapping(lit_ptr.add(lit_pos), dst_ptr.add(out_pos), rem);
        }
    }
    Ok(())
}

/// Decodes `flag 0x07`: `flag 0x05` with adaptive delta-coded (`sub`) literals reconstructed
/// via ARM64 NEON `vaddq_u8` (`copy_sub_literals_simd`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn execute_lz_u32_sub(
    dst_ptr: *mut u8,
    out_base: usize,
    blen: usize,
    tokens: &[u8],
    lits: &[u8],
    off32: &[u32],
    ll_ex: &[u8],
    ml_ex: &[u8],
) -> Result<(), &'static str> {
    let n_seqs = tokens.len();
    let lits_n = lits.len();
    let lit_ptr = lits.as_ptr();
    let tok_ptr = tokens.as_ptr();
    let off_ptr = off32.as_ptr();

    let mut out_pos = out_base;
    let block_end = out_base + blen;
    let mut lit_pos = 0usize;
    let mut lle_i = 0usize;
    let mut mle_i = 0usize;
    let mut rep0 = 1usize;

    for i in 0..n_seqs {
        let tok = unsafe { *tok_ptr.add(i) };
        let ll_code = (tok >> 4) as usize;
        let ml_code = (tok & 0x0F) as usize;
        let ll = if ll_code < 15 {
            ll_code
        } else {
            15 + read_varlen(ll_ex, &mut lle_i).map_err(|_| "lzpc sub ll varlen OOB")?
        };
        if ll > 0 {
            if ll > lits_n - lit_pos || ll > block_end - out_pos {
                return Err("lzpc sub lit OOB");
            }
            unsafe {
                let d = dst_ptr.add(out_pos);
                let l = lit_ptr.add(lit_pos);
                if out_pos >= rep0 {
                    if rep0 >= 16 && lits_n - lit_pos >= ll + 16 && block_end - out_pos >= ll + 16 {
                        copy_sub_literals_simd(d, l, rep0, ll);
                    } else {
                        for j in 0..ll {
                            *d.add(j) = (*l.add(j)).wrapping_add(*d.add(j).sub(rep0));
                        }
                    }
                } else {
                    core::ptr::copy_nonoverlapping(l, d, ll);
                }
            }
            lit_pos += ll;
            out_pos += ll;
        }
        let ml = if ml_code < 15 {
            4 + ml_code
        } else {
            19 + read_varlen(ml_ex, &mut mle_i).map_err(|_| "lzpc sub ml varlen OOB")?
        };
        let off = unsafe { *off_ptr.add(i) as usize };
        if off == 0 || off > out_pos || ml > block_end - out_pos {
            return Err("lzpc sub match OOB");
        }
        unsafe {
            let d = dst_ptr.add(out_pos);
            if block_end - out_pos >= ml + 32 {
                copy_match_simd(d, off, ml);
            } else {
                for j in 0..ml {
                    *d.add(j) = *d.add(j).sub(off);
                }
            }
        }
        out_pos += ml;
        rep0 = off;
    }

    if lle_i != ll_ex.len() || mle_i != ml_ex.len() {
        return Err("lzpc sub trailing varlen bytes");
    }
    let rem = lits_n - lit_pos;
    if out_pos + rem != block_end {
        return Err("lzpc sub block tail mismatch");
    }
    if rem > 0 {
        unsafe {
            let d = dst_ptr.add(out_pos);
            let l = lit_ptr.add(lit_pos);
            if out_pos >= rep0 {
                for j in 0..rem {
                    *d.add(j) = (*l.add(j)).wrapping_add(*d.add(j).sub(rep0));
                }
            } else {
                core::ptr::copy_nonoverlapping(l, d, rem);
            }
        }
    }
    Ok(())
}

fn decompress_aligned_into(
    payload: &[u8],
    orig_len: usize,
    dst: &mut Vec<u8>,
    s: &mut FastAlignedDecodeScratch,
) -> Result<usize, String> {
    if orig_len > MAX_FRAME_LEN {
        dst.clear();
        return Err("lzpc frame exceeds max supported length".into());
    }
    if orig_len > 0 && payload.is_empty() {
        dst.clear();
        return Err("lzpc empty payload for non-empty frame".into());
    }
    let total_need = orig_len.checked_add(32).ok_or("lzpc orig_len overflow")?;
    if dst.len() < total_need {
        dst.resize(total_need, 0);
    }

    let mut in_pos = 0usize;
    let mut out_base = 0usize;

    while out_base < orig_len {
        if in_pos >= payload.len() {
            dst.clear();
            return Err("lzpc truncated block stream".into());
        }
        let flag = payload[in_pos];
        in_pos += 1;

        let res: Result<(), String> = match flag {
            0x00 => (|| {
                if in_pos + 4 > payload.len() {
                    return Err("lzpc truncated raw block header".into());
                }
                let blen = u32::from_le_bytes(payload[in_pos..in_pos + 4].try_into().unwrap()) as usize;
                in_pos += 4;
                if blen > CHUNK_SIZE || in_pos + blen > payload.len() || out_base + blen > orig_len {
                    return Err("lzpc raw block OOB".into());
                }
                dst[out_base..out_base + blen].copy_from_slice(&payload[in_pos..in_pos + blen]);
                in_pos += blen;
                out_base += blen;
                Ok(())
            })(),
            0x03 => (|| {
                if in_pos + 5 > payload.len() {
                    return Err("lzpc truncated rle block header".into());
                }
                let blen = u32::from_le_bytes(payload[in_pos..in_pos + 4].try_into().unwrap()) as usize;
                let byte = payload[in_pos + 4];
                in_pos += 5;
                if blen > CHUNK_SIZE || out_base + blen > orig_len {
                    return Err("lzpc rle block OOB".into());
                }
                dst[out_base..out_base + blen].fill(byte);
                out_base += blen;
                Ok(())
            })(),
            0x02 => (|| {
                if in_pos + 8 > payload.len() {
                    return Err("lzpc truncated pivco-only block header".into());
                }
                let blen = u32::from_le_bytes(payload[in_pos..in_pos + 4].try_into().unwrap()) as usize;
                let wlen = u32::from_le_bytes(payload[in_pos + 4..in_pos + 8].try_into().unwrap()) as usize;
                in_pos += 8;
                if blen > CHUNK_SIZE || in_pos + wlen > payload.len() || out_base + blen > orig_len {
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
                        dst[out_base..out_base + blen].copy_from_slice(p);
                    }
                    1 => {
                        let dec_len = pivco::decompressed_len(p)
                            .map_err(|e| format!("pivco len: {e}"))? as usize;
                        if dec_len != blen {
                            return Err("lzpc pivco-only len mismatch".into());
                        }
                        s.pivco_dec
                            .decompress_into(p, &mut dst[out_base..out_base + blen])
                            .map_err(|e| format!("pivco dec: {e}"))?;
                    }
                    _ => return Err(format!("lzpc pivco-only unknown mode {mode}")),
                }
                out_base += blen;
                Ok(())
            })(),
            0x04 => (|| {
                // Direct zero-copy raw u16 offsets (Turbo fast path: zero off_hi PIVCO, zero vzip!)
                if in_pos + 24 > payload.len() {
                    return Err("lzpc truncated direct-u16 block header".into());
                }
                let blen = u32::from_le_bytes(payload[in_pos..in_pos + 4].try_into().unwrap()) as usize;
                let n_seqs = u32::from_le_bytes(payload[in_pos + 4..in_pos + 8].try_into().unwrap()) as usize;
                let tok_len = u32::from_le_bytes(payload[in_pos + 8..in_pos + 12].try_into().unwrap()) as usize;
                let lit_len = u32::from_le_bytes(payload[in_pos + 12..in_pos + 16].try_into().unwrap()) as usize;
                let lle_len = u32::from_le_bytes(payload[in_pos + 16..in_pos + 20].try_into().unwrap()) as usize;
                let mle_len = u32::from_le_bytes(payload[in_pos + 20..in_pos + 24].try_into().unwrap()) as usize;
                in_pos += 24;

                if blen > CHUNK_SIZE || n_seqs > blen / 4 || out_base + blen > orig_len {
                    return Err("lzpc direct-u16 block header bounds invalid".into());
                }
                let off_bytes_len = n_seqs * 2;
                let need = tok_len
                    .checked_add(lit_len)
                    .and_then(|v| v.checked_add(off_bytes_len))
                    .and_then(|v| v.checked_add(lle_len))
                    .and_then(|v| v.checked_add(mle_len))
                    .ok_or("lzpc direct-u16 header overflow")?;
                if need > payload.len() - in_pos {
                    return Err("lzpc direct-u16 payload OOB".into());
                }
                let tok_wire = &payload[in_pos..in_pos + tok_len];
                in_pos += tok_len;
                let lit_wire = &payload[in_pos..in_pos + lit_len];
                in_pos += lit_len;
                let off16_bytes = &payload[in_pos..in_pos + off_bytes_len];
                in_pos += off_bytes_len;
                let ll_ex = &payload[in_pos..in_pos + lle_len];
                in_pos += lle_len;
                let ml_ex = &payload[in_pos..in_pos + mle_len];
                in_pos += mle_len;

                let tok_slice =
                    decode_stream_borrow_or_into(tok_wire, n_seqs, &mut s.pivco_dec, &mut s.tokens)?;
                let lit_slice =
                    decode_stream_borrow_or_into(lit_wire, blen, &mut s.pivco_dec, &mut s.lits)?;
                if tok_slice.len() != n_seqs {
                    return Err("lzpc direct-u16 tok count mismatch".into());
                }

                execute_lz_u16_bytes(
                    dst.as_mut_ptr(),
                    out_base,
                    blen,
                    tok_slice,
                    lit_slice,
                    off16_bytes,
                    ll_ex,
                    ml_ex,
                )
                .map_err(String::from)?;
                out_base += blen;
                Ok(())
            })(),
            0x01 | 0x05 | 0x07 => (|| {
                let is_sub = flag == 0x07;
                let has_rep_or_far = flag != 0x01;
                if in_pos + 36 > payload.len() {
                    return Err("lzpc truncated aligned block header".into());
                }
                let blen = u32::from_le_bytes(payload[in_pos..in_pos + 4].try_into().unwrap()) as usize;
                let n_seqs = u32::from_le_bytes(payload[in_pos + 4..in_pos + 8].try_into().unwrap()) as usize;
                let n_lo = u32::from_le_bytes(payload[in_pos + 8..in_pos + 12].try_into().unwrap()) as usize;
                let tok_len = u32::from_le_bytes(payload[in_pos + 12..in_pos + 16].try_into().unwrap()) as usize;
                let lit_len = u32::from_le_bytes(payload[in_pos + 16..in_pos + 20].try_into().unwrap()) as usize;
                let ohi_len = u32::from_le_bytes(payload[in_pos + 20..in_pos + 24].try_into().unwrap()) as usize;
                let far_len = u32::from_le_bytes(payload[in_pos + 24..in_pos + 28].try_into().unwrap()) as usize;
                let lle_len = u32::from_le_bytes(payload[in_pos + 28..in_pos + 32].try_into().unwrap()) as usize;
                let mle_len = u32::from_le_bytes(payload[in_pos + 32..in_pos + 36].try_into().unwrap()) as usize;
                in_pos += 36;

                if blen > CHUNK_SIZE || n_seqs > blen / 4 || n_lo > n_seqs || out_base + blen > orig_len {
                    return Err("lzpc block header bounds invalid".into());
                }
                let need = tok_len
                    .checked_add(lit_len)
                    .and_then(|v| v.checked_add(ohi_len))
                    .and_then(|v| v.checked_add(n_lo))
                    .and_then(|v| v.checked_add(far_len))
                    .and_then(|v| v.checked_add(lle_len))
                    .and_then(|v| v.checked_add(mle_len))
                    .ok_or("lzpc block header overflow")?;
                if need > payload.len() - in_pos {
                    return Err("lzpc block payload OOB".into());
                }
                let tok_wire = &payload[in_pos..in_pos + tok_len];
                in_pos += tok_len;
                let lit_wire = &payload[in_pos..in_pos + lit_len];
                in_pos += lit_len;
                let ohi_wire = &payload[in_pos..in_pos + ohi_len];
                in_pos += ohi_len;
                let off_lo = &payload[in_pos..in_pos + n_lo];
                in_pos += n_lo;
                let far_offs = &payload[in_pos..in_pos + far_len];
                in_pos += far_len;
                let ll_ex = &payload[in_pos..in_pos + lle_len];
                in_pos += lle_len;
                let ml_ex = &payload[in_pos..in_pos + mle_len];
                in_pos += mle_len;

                let tok_slice =
                    decode_stream_borrow_or_into(tok_wire, n_seqs, &mut s.pivco_dec, &mut s.tokens)?;
                let lit_slice =
                    decode_stream_borrow_or_into(lit_wire, blen, &mut s.pivco_dec, &mut s.lits)?;
                let ohi_slice =
                    decode_stream_borrow_or_into(ohi_wire, n_seqs, &mut s.pivco_dec, &mut s.off_hi)?;
                if tok_slice.len() != n_seqs || ohi_slice.len() != n_seqs {
                    return Err("lzpc stream count mismatch".into());
                }

                if !has_rep_or_far {
                    if n_lo != n_seqs {
                        return Err("lzpc pure-near n_lo mismatch".into());
                    }
                    zip_near_offsets_bytes(off_lo, ohi_slice, &mut s.off16_bytes);
                    execute_lz_u16_bytes(
                        dst.as_mut_ptr(),
                        out_base,
                        blen,
                        tok_slice,
                        lit_slice,
                        &s.off16_bytes[..n_seqs * 2],
                        ll_ex,
                        ml_ex,
                    )
                    .map_err(String::from)?;
                } else {
                    let max_off = unpack_aligned_offsets_u32(
                        ohi_slice,
                        off_lo,
                        far_offs,
                        &mut s.off32,
                    )?;
                    if is_sub {
                        execute_lz_u32_sub(
                            dst.as_mut_ptr(),
                            out_base,
                            blen,
                            tok_slice,
                            lit_slice,
                            &s.off32[..n_seqs],
                            ll_ex,
                            ml_ex,
                        )
                        .map_err(String::from)?;
                    } else if max_off <= out_base {
                        execute_lz_u32::<true>(
                            dst.as_mut_ptr(),
                            out_base,
                            blen,
                            tok_slice,
                            lit_slice,
                            &s.off32[..n_seqs],
                            ll_ex,
                            ml_ex,
                        )
                        .map_err(String::from)?;
                    } else {
                        execute_lz_u32::<false>(
                            dst.as_mut_ptr(),
                            out_base,
                            blen,
                            tok_slice,
                            lit_slice,
                            &s.off32[..n_seqs],
                            ll_ex,
                            ml_ex,
                        )
                        .map_err(String::from)?;
                    }
                }
                out_base += blen;
                Ok(())
            })(),
            0x06 => (|| {
                // Hyper-SPL zero-copy raw LZ (ZXC-class SWAR 4x NEON decoder!)
                if in_pos + 17 > payload.len() {
                    return Err("lzpc truncated hyper block header".into());
                }
                let hflags = payload[in_pos];
                if hflags > 1 {
                    return Err("lzpc unknown hyper flags".into());
                }
                let off8 = hflags == 1;
                let blen = u32::from_le_bytes(payload[in_pos + 1..in_pos + 5].try_into().unwrap()) as usize;
                let n_seqs = u32::from_le_bytes(payload[in_pos + 5..in_pos + 9].try_into().unwrap()) as usize;
                let lit_len = u32::from_le_bytes(payload[in_pos + 9..in_pos + 13].try_into().unwrap()) as usize;
                let ex_len = u32::from_le_bytes(payload[in_pos + 13..in_pos + 17].try_into().unwrap()) as usize;
                in_pos += 17;

                if blen > CHUNK_SIZE || n_seqs > blen / 4 || lit_len > blen || out_base + blen > orig_len {
                    return Err("lzpc hyper block header bounds invalid".into());
                }
                let off_bytes_len = if off8 { n_seqs } else { n_seqs * 2 };
                let need = n_seqs
                    .checked_add(off_bytes_len)
                    .and_then(|v| v.checked_add(ex_len))
                    .and_then(|v| v.checked_add(lit_len))
                    .ok_or("lzpc hyper header overflow")?;
                if need > payload.len() - in_pos {
                    return Err("lzpc hyper payload OOB".into());
                }
                let tokens = &payload[in_pos..in_pos + n_seqs];
                in_pos += n_seqs;
                let offsets = &payload[in_pos..in_pos + off_bytes_len];
                in_pos += off_bytes_len;
                let extras = &payload[in_pos..in_pos + ex_len];
                in_pos += ex_len;
                let lits = &payload[in_pos..in_pos + lit_len];
                in_pos += lit_len;

                let r = if off8 {
                    execute_hyper_spl::<true>(dst.as_mut_ptr(), out_base, blen, tokens, offsets, extras, lits)
                } else {
                    execute_hyper_spl::<false>(dst.as_mut_ptr(), out_base, blen, tokens, offsets, extras, lits)
                };
                r.map_err(String::from)?;
                out_base += blen;
                Ok(())
            })(),
            0x08 => (|| {
                // Hyper-PAK zero-copy packed 32-bit LZ (ZXC PAK-class SWAR 4x NEON decoder!)
                if in_pos + 16 > payload.len() {
                    return Err("lzpc truncated pak block header".into());
                }
                let blen = u32::from_le_bytes(payload[in_pos..in_pos + 4].try_into().unwrap()) as usize;
                let n_seqs = u32::from_le_bytes(payload[in_pos + 4..in_pos + 8].try_into().unwrap()) as usize;
                let lit_len = u32::from_le_bytes(payload[in_pos + 8..in_pos + 12].try_into().unwrap()) as usize;
                let ex_len = u32::from_le_bytes(payload[in_pos + 12..in_pos + 16].try_into().unwrap()) as usize;
                in_pos += 16;

                if blen == 0 || blen > CHUNK_SIZE || n_seqs > blen / 4 || lit_len > blen || out_base + blen > orig_len {
                    return Err("lzpc pak block header bounds invalid".into());
                }
                let seq_bytes_len = n_seqs * 4;
                let need = seq_bytes_len
                    .checked_add(ex_len)
                    .and_then(|v| v.checked_add(lit_len))
                    .ok_or("lzpc pak header overflow")?;
                if need > payload.len() - in_pos {
                    return Err("lzpc pak payload OOB".into());
                }
                let seqs_bytes = &payload[in_pos..in_pos + seq_bytes_len];
                in_pos += seq_bytes_len;
                let extras = &payload[in_pos..in_pos + ex_len];
                in_pos += ex_len;
                let lits = &payload[in_pos..in_pos + lit_len];
                in_pos += lit_len;

                unsafe {
                    execute_hyper_pak(dst.as_mut_ptr(), out_base, blen, seqs_bytes, n_seqs, extras, lits)
                }
                .map_err(String::from)?;
                out_base += blen;
                Ok(())
            })(),
            _ => Err(format!("lzpc unknown block flag {flag}")),
        };
        if let Err(e) = res {
            dst.clear();
            return Err(e);
        }
    }

    if in_pos != payload.len() {
        dst.clear();
        return Err("lzpc trailing bytes in frame".into());
    }
    dst.truncate(orig_len);
    Ok(orig_len)
}

const COMPACT_ROW_BITS: usize = 13; // 8,192 rows × 16 ways = 131,072 entries (648 KiB L2-resident!)
const COMPACT_ROW_COUNT: usize = 1 << COMPACT_ROW_BITS;
const COMPACT_MAX_OFF: usize = (1 << 21) - 1; // 2 MiB sliding window

#[inline(always)]
fn hash4_row_tag(v4: u32) -> (usize, u8) {
    let h = v4.wrapping_mul(2_654_435_761);
    let row = (h >> (32 - COMPACT_ROW_BITS)) as usize;
    let tag = ((h >> 11) as u8) | 1; // non-zero 8-bit tag
    (row, tag)
}

#[inline(always)]
unsafe fn row_match_mask(tags_ptr: *const u8, tag: u8) -> u16 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::{
            vaddv_u8, vandq_u8, vceqq_u8, vdupq_n_u8, vget_high_u8, vget_low_u8, vld1q_u8,
        };
        const BIT_MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let v = vld1q_u8(tags_ptr);
        let eq = vceqq_u8(v, vdupq_n_u8(tag));
        let masked = vandq_u8(eq, vld1q_u8(BIT_MASK.as_ptr()));
        let lo = vaddv_u8(vget_low_u8(masked)) as u16;
        let hi = vaddv_u8(vget_high_u8(masked)) as u16;
        lo | (hi << 8)
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        let mut mask = 0u16;
        for j in 0..16 {
            if *tags_ptr.add(j) == tag {
                mask |= 1u16 << j;
            }
        }
        mask
    }
}

struct CompactScratch {
    tags: Vec<[u8; 16]>,
    pos: Vec<[u32; 16]>,
    head: Vec<u8>,
    epoch: u32,
}

impl CompactScratch {
    fn new() -> Self {
        Self {
            tags: Vec::new(),
            pos: Vec::new(),
            head: Vec::new(),
            epoch: 1,
        }
    }

    #[inline]
    fn begin_frame(&mut self, src_len: usize) -> u32 {
        assert!(src_len <= MAX_FRAME_LEN, "lzpc frame exceeds max supported length");
        if self.tags.is_empty() {
            self.tags.resize(COMPACT_ROW_COUNT, [0u8; 16]);
            self.pos.resize(COMPACT_ROW_COUNT, [0u32; 16]);
            self.head.resize(COMPACT_ROW_COUNT, 0);
        }
        let need = (src_len as u64) + 16;
        if (self.epoch as u64) + need >= (u32::MAX as u64) {
            self.tags.fill([0u8; 16]);
            self.pos.fill([0u32; 16]);
            self.head.fill(0);
            self.epoch = 1;
        }
        let base = self.epoch;
        self.epoch = base.wrapping_add(src_len as u32 + 1);
        base
    }
}

#[inline(always)]
fn compact_match_gain(ml: usize, off: usize, reps: [usize; 3]) -> isize {
    let cost_half: isize = if off == reps[0] {
        1 // ~0.5-1.0 byte (REP0_HI, PIVCO-compressed!)
    } else if off == reps[1] || off == reps[2] {
        2 // ~1.0 byte (REP1_HI / REP2_HI)
    } else if off <= 256 {
        4 // 2.0 bytes
    } else if off <= 8192 {
        5 // 2.5 bytes
    } else if off <= MAX_REP_NEAR_OFFSET {
        6 // 3.0 bytes
    } else {
        if ml < 6 {
            return -1;
        }
        9 // 4.5 bytes (FAR_HI + 3B)
    };
    (ml as isize) * 2 - cost_half
}

/// NEON 16-way tag-filtered row hash + lazy2 parser for `Level::Compact`:
/// - 648 KiB L2-resident 16-way row hash (`vceqq_u8` filters 16 candidates in 6 NEON ops!).
/// - 3-slot MTF repeat offsets (`rep0/rep1/rep2`) + 2 MiB sliding window + 2-step lazy matching.
/// - Emits `flag 0x05` / `flag 0x01` -> **zero new decoder code** and **~5 GB/s decode**!
fn parse_chunk_compact(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    epoch: u32,
    cs: &mut CompactScratch,
    s: &mut FastAlignedEncodeScratch,
) {
    let chunk_len = chunk_end - chunk_start;
    s.prepare_chunk(chunk_len);
    if chunk_len <= 24 {
        s.lits.extend_from_slice(&src[chunk_start..chunk_end]);
        return;
    }

    let base = src.as_ptr();
    let tags_ptr = cs.tags.as_mut_ptr();
    let pos_ptr = cs.pos.as_mut_ptr();
    let head_ptr = cs.head.as_mut_ptr();
    let limit = chunk_end - 16;
    let match_limit = chunk_end - 4;
    let epoch_u = epoch as usize;

    let tok_base = s.tokens.as_mut_ptr();
    let lit_base = s.lits.as_mut_ptr();
    let ohi_base = s.off_hi.as_mut_ptr();
    let olo_base = s.off_lo.as_mut_ptr();
    let mut n_tok = 0usize;
    let mut n_lit = 0usize;
    let mut n_lo = 0usize;
    let mut reps = [1usize, 4usize, 8usize];

    #[inline(always)]
    unsafe fn insert_pos(
        base: *const u8,
        tags_ptr: *mut [u8; 16],
        pos_ptr: *mut [u32; 16],
        head_ptr: *mut u8,
        p: usize,
        epoch: u32,
    ) {
        unsafe {
            let v4 = core::ptr::read_unaligned(base.add(p).cast::<u32>()).to_le();
            let (row, tag) = hash4_row_tag(v4);
            let h = *head_ptr.add(row);
            let slot = (h & 15) as usize;
            *head_ptr.add(row) = h.wrapping_add(1);
            (*tags_ptr.add(row))[slot] = tag;
            (*pos_ptr.add(row))[slot] = epoch + p as u32;
        }
    }

    #[inline(always)]
    unsafe fn find_best(
        base: *const u8,
        tags_ptr: *const [u8; 16],
        pos_ptr: *const [u32; 16],
        p: usize,
        match_limit: usize,
        epoch: u32,
        epoch_u: usize,
        reps: [usize; 3],
        check_reps: bool,
    ) -> (usize, usize, isize) {
        unsafe {
            let v4 = core::ptr::read_unaligned(base.add(p).cast::<u32>()).to_le();
            let mut best_len = 3usize;
            let mut best_off = 0usize;
            let mut best_gain = 0isize;

            // Check rep0, rep1, rep2 only near match boundary (saves 3 loads/byte on literal runs!)
            if check_reps {
                for &r in &reps {
                    if p >= r && r <= COMPACT_MAX_OFF {
                        let cr = p - r;
                        if core::ptr::read_unaligned(base.add(cr).cast::<u32>()).to_le() == v4 {
                            let ml = 4 + match_len_fast(base, cr + 4, p + 4, match_limit);
                            let g = compact_match_gain(ml, r, reps);
                            if g > best_gain {
                                best_len = ml;
                                best_off = r;
                                best_gain = g;
                                if ml >= 64 {
                                    return (best_len, best_off, best_gain);
                                }
                            }
                        }
                    }
                }
            }

            let (row, tag) = hash4_row_tag(v4);
            let mut mask = row_match_mask((*tags_ptr.add(row)).as_ptr(), tag);
            if mask != 0 {
                let row_pos = &*pos_ptr.add(row);
                let mut check_byte = *base.add(p + best_len);
                while mask != 0 {
                    let slot = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let cur = *row_pos.get_unchecked(slot);
                    if cur < epoch {
                        continue;
                    }
                    let c = (cur as usize) - epoch_u;
                    if c >= p {
                        continue;
                    }
                    let off = p - c;
                    if off > COMPACT_MAX_OFF {
                        continue;
                    }
                    if *base.add(c + best_len) == check_byte
                        && core::ptr::read_unaligned(base.add(c).cast::<u32>()).to_le() == v4
                    {
                        let ml = 4 + match_len_fast(base, c + 4, p + 4, match_limit);
                        let g = compact_match_gain(ml, off, reps);
                        if g > best_gain {
                            best_len = ml;
                            best_off = off;
                            best_gain = g;
                            if ml >= 64 || p + best_len >= match_limit {
                                break;
                            }
                            check_byte = *base.add(p + best_len);
                        }
                    }
                }
            }
            (best_len, best_off, best_gain)
        }
    }

    let mut anchor = chunk_start;
    let mut pos = chunk_start;
    if pos == 0 {
        unsafe { insert_pos(base, tags_ptr, pos_ptr, head_ptr, 0, epoch) };
        pos = 1;
    }

    let mut misses = 64usize;
    while pos < limit {
        let check_reps = pos <= anchor + 4;
        let (mut m_len, mut m_off, mut m_gain) =
            unsafe { find_best(base, tags_ptr, pos_ptr, pos, match_limit, epoch, epoch_u, reps, check_reps) };
        unsafe { insert_pos(base, tags_ptr, pos_ptr, head_ptr, pos, epoch) };

        if m_gain <= 0 {
            let step = (misses >> 6).min(3);
            pos += step;
            misses += 1;
            continue;
        }
        misses = 64;

        // Lazy-1 & Lazy-2: check p+1 (and p+2 when short) for a strictly better match!
        let mut m_pos = pos;
        if m_len < 48 && m_pos + 1 < limit {
            let p1 = m_pos + 1;
            let (l1, o1, g1) =
                unsafe { find_best(base, tags_ptr, pos_ptr, p1, match_limit, epoch, epoch_u, reps, p1 <= anchor + 4) };
            unsafe { insert_pos(base, tags_ptr, pos_ptr, head_ptr, p1, epoch) };
            if g1 > m_gain + 2 {
                m_pos = p1;
                m_len = l1;
                m_off = o1;
                m_gain = g1;
                if m_len < 48 && m_pos + 1 < limit {
                    let p2 = m_pos + 1;
                    let (l2, o2, g2) = unsafe {
                        find_best(base, tags_ptr, pos_ptr, p2, match_limit, epoch, epoch_u, reps, false)
                    };
                    unsafe { insert_pos(base, tags_ptr, pos_ptr, head_ptr, p2, epoch) };
                    if g2 > m_gain + 2 {
                        m_pos = p2;
                        m_len = l2;
                        m_off = o2;
                    }
                }
            } else if m_len < 16 && m_pos + 2 < limit {
                let p2 = m_pos + 2;
                let (l2, o2, g2) =
                    unsafe { find_best(base, tags_ptr, pos_ptr, p2, match_limit, epoch, epoch_u, reps, false) };
                if g2 > m_gain + 4 {
                    unsafe { insert_pos(base, tags_ptr, pos_ptr, head_ptr, p2, epoch) };
                    m_pos = p2;
                    m_len = l2;
                    m_off = o2;
                }
            }
        }

        let ll = m_pos - anchor;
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
        let ml_m4 = m_len - 4;
        let ml_code = if ml_m4 < 15 {
            ml_m4 as u8
        } else {
            push_varlen(&mut s.ml_ex, ml_m4 - 15);
            15u8
        };

        unsafe {
            *tok_base.add(n_tok) = (ll_code << 4) | ml_code;
            if m_off == reps[0] {
                *ohi_base.add(n_tok) = REP0_HI;
                s.has_rep_or_far = true;
            } else if m_off == reps[1] {
                reps[1] = reps[0];
                reps[0] = m_off;
                *ohi_base.add(n_tok) = REP1_HI;
                s.has_rep_or_far = true;
            } else if m_off == reps[2] {
                reps[2] = reps[1];
                reps[1] = reps[0];
                reps[0] = m_off;
                *ohi_base.add(n_tok) = REP2_HI;
                s.has_rep_or_far = true;
            } else if m_off <= MAX_REP_NEAR_OFFSET {
                reps[2] = reps[1];
                reps[1] = reps[0];
                reps[0] = m_off;
                let om1 = (m_off - 1) as u16;
                *olo_base.add(n_lo) = (om1 & 0xFF) as u8;
                *ohi_base.add(n_tok) = (om1 >> 8) as u8;
                n_lo += 1;
            } else {
                reps[2] = reps[1];
                reps[1] = reps[0];
                reps[0] = m_off;
                *ohi_base.add(n_tok) = FAR_HI;
                let o32 = m_off as u32;
                s.far_offs.push((o32 & 0xFF) as u8);
                s.far_offs.push(((o32 >> 8) & 0xFF) as u8);
                s.far_offs.push(((o32 >> 16) & 0xFF) as u8);
                s.has_rep_or_far = true;
            }
            n_tok += 1;
        }

        let next_pos = m_pos + m_len;
        // Insert interior positions (up to 4) so future row lookups find overlapping matches.
        let ins_end = (m_pos + m_len.min(4)).min(limit);
        let mut ip = m_pos + 1;
        while ip < ins_end {
            unsafe { insert_pos(base, tags_ptr, pos_ptr, head_ptr, ip, epoch) };
            ip += 1;
        }
        if next_pos >= 2 && next_pos < limit && next_pos - 2 >= ins_end {
            unsafe { insert_pos(base, tags_ptr, pos_ptr, head_ptr, next_pos - 2, epoch) };
        }
        pos = next_pos;
        anchor = next_pos;
    }

    if anchor < chunk_end {
        let rem = chunk_end - anchor;
        unsafe {
            core::ptr::copy_nonoverlapping(base.add(anchor), lit_base.add(n_lit), rem);
        }
        n_lit += rem;
    }

    unsafe {
        s.tokens.set_len(n_tok);
        s.lits.set_len(n_lit);
        s.off_hi.set_len(n_tok);
        s.off_lo.set_len(n_lo);
    }
}

fn encode_compact_chunk_into(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    epoch: u32,
    cs: &mut CompactScratch,
    s: &mut FastAlignedEncodeScratch,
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

    parse_chunk_compact(src, chunk_start, chunk_end, epoch, cs, s);

    if s.tokens.is_empty() || s.lits.len() > (block.len() * 63) / 64 {
        if looks_entropy_compressible(block, 1800) {
            encode_stream_pivco_gated(block, 1, 1800, &mut s.pivco_enc, &mut s.lit_wire);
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

    encode_stream_pivco_gated(&s.tokens, 1, 1800, &mut s.pivco_enc, &mut s.tok_wire);
    encode_stream_pivco_gated(&s.lits, 1, 1800, &mut s.pivco_enc, &mut s.lit_wire);
    encode_stream_pivco_gated(&s.off_hi, 1, 1800, &mut s.pivco_enc, &mut s.ohi_wire);

    let header_len = 1 + 9 * 4;
    let total = header_len
        + s.tok_wire.len()
        + s.lit_wire.len()
        + s.ohi_wire.len()
        + s.off_lo.len()
        + s.far_offs.len()
        + s.ll_ex.len()
        + s.ml_ex.len();

    if total >= block.len() + 5 {
        dst.push(0x00);
        dst.extend_from_slice(&(block.len() as u32).to_le_bytes());
        dst.extend_from_slice(block);
        return;
    }

    dst.reserve(total);
    dst.push(if s.has_rep_or_far { 0x05 } else { 0x01 });
    dst.extend_from_slice(&(block.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.tokens.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.off_lo.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.tok_wire.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.lit_wire.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.ohi_wire.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.far_offs.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.ll_ex.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.ml_ex.len() as u32).to_le_bytes());
    dst.extend_from_slice(&s.tok_wire);
    dst.extend_from_slice(&s.lit_wire);
    dst.extend_from_slice(&s.ohi_wire);
    dst.extend_from_slice(&s.off_lo);
    dst.extend_from_slice(&s.far_offs);
    dst.extend_from_slice(&s.ll_ex);
    dst.extend_from_slice(&s.ml_ex);
}

/// Higher-ratio `HyperPlus` parser (sits between `Hyper` and `Turbo`):
/// - 64 KiB L1D `hash5` 4-way batched parser (`step = 1` for first 32 misses) + free retained lazy-1.
/// - Emits the exact same zero-copy `flag 0x06` (`Hyper-SPL`) format -> ~10 GB/s decode, beats `zxc -3`!
fn parse_chunk_hyper_plus(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    epoch: u32,
    s: &mut FastAlignedEncodeScratch,
) -> (usize, usize) {
    let chunk_len = chunk_end - chunk_start;
    s.prepare_chunk(chunk_len);
    if chunk_len <= 24 {
        s.lits.extend_from_slice(&src[chunk_start..chunk_end]);
        return (0, 0);
    }

    let base = src.as_ptr();
    let ht = s.ht_fast.as_mut_ptr();
    let limit = chunk_end - 16;
    let match_limit = chunk_end - 4;
    let epoch_u = epoch as usize;

    let tok_base = s.tokens.as_mut_ptr();
    let lit_base = s.lits.as_mut_ptr();
    let off16_base = s.off16_raw.as_mut_ptr();
    let seq_base = s.hyper_seqs.as_mut_ptr();
    let mut n_tok = 0usize;
    let mut n_lit = 0usize;
    let mut max_off = 0usize;
    let mut n_esc = 0usize;

    let mut anchor = chunk_start;
    let mut pos = chunk_start;
    if pos == 0 {
        unsafe {
            let v0 = core::ptr::read_unaligned(base.cast::<u64>());
            *ht.add(hash5_fast(v0)) = epoch;
        }
        pos = 1;
    }

    while pos + 4 < limit {
        let mut misses = 32usize; // step = 1 for first 32 misses
        let mut m_pos = 0usize;
        let mut m_cand = 0usize;
        let mut m_len = 0usize;

        while pos + 4 < limit {
            let step = misses >> 5;
            let p0 = pos;
            let p1 = pos + step;
            let p2 = p1 + step;
            let p3 = p2 + step;
            if p3 >= limit {
                break;
            }

            let v0 = unsafe { core::ptr::read_unaligned(base.add(p0).cast::<u64>()) };
            let v1 = unsafe { core::ptr::read_unaligned(base.add(p1).cast::<u64>()) };
            let v2 = unsafe { core::ptr::read_unaligned(base.add(p2).cast::<u64>()) };
            let v3 = unsafe { core::ptr::read_unaligned(base.add(p3).cast::<u64>()) };

            let h0 = hash5_fast(v0);
            let h1 = hash5_fast(v1);
            let h2 = hash5_fast(v2);
            let h3 = hash5_fast(v3);

            let r0 = unsafe { *ht.add(h0) };
            let r1 = unsafe { *ht.add(h1) };
            let r2 = unsafe { *ht.add(h2) };
            let r3 = unsafe { *ht.add(h3) };
            unsafe {
                *ht.add(h0) = epoch + p0 as u32;
                *ht.add(h1) = epoch + p1 as u32;
                *ht.add(h2) = epoch + p2 as u32;
                *ht.add(h3) = epoch + p3 as u32;
            }

            macro_rules! check_hp {
                ($r:expr, $p:expr, $v:expr, $rn:expr, $pn:expr, $vn:expr) => {
                    if $r >= epoch {
                        let c = ($r as usize) - epoch_u;
                        if c < $p && $p - c <= MAX_PURE_NEAR_OFFSET {
                            let cv = unsafe {
                                core::ptr::read_unaligned(base.add(c).cast::<u64>()).to_le()
                            };
                            if ((cv ^ $v.to_le()) & 0x0000_00FF_FFFF_FFFFu64) == 0 {
                                let ml = 5 + unsafe { match_len_fast(base, c + 5, $p + 5, match_limit) };
                                m_pos = $p;
                                m_cand = c;
                                m_len = ml;
                                // Free retained lazy-1 using already-loaded $rn!
                                if step == 1 && ml < 24 && $rn >= epoch {
                                    let cn = ($rn as usize) - epoch_u;
                                    if cn < $pn && $pn - cn <= MAX_PURE_NEAR_OFFSET {
                                        let cvn = unsafe {
                                            core::ptr::read_unaligned(base.add(cn).cast::<u64>()).to_le()
                                        };
                                        if ((cvn ^ $vn.to_le()) & 0x0000_00FF_FFFF_FFFFu64) == 0 {
                                            let mln = 5 + unsafe {
                                                match_len_fast(base, cn + 5, $pn + 5, match_limit)
                                            };
                                            if mln > ml + 1 {
                                                m_pos = $pn;
                                                m_cand = cn;
                                                m_len = mln;
                                            }
                                        }
                                    }
                                }
                                break;
                            }
                        }
                    }
                };
            }

            check_hp!(r0, p0, v0, r1, p1, v1);
            check_hp!(r1, p1, v1, r2, p2, v2);
            check_hp!(r2, p2, v2, r3, p3, v3);
            if r3 >= epoch {
                let c3 = (r3 as usize) - epoch_u;
                if c3 < p3 && p3 - c3 <= MAX_PURE_NEAR_OFFSET {
                    let cv3 =
                        unsafe { core::ptr::read_unaligned(base.add(c3).cast::<u64>()).to_le() };
                    if ((cv3 ^ v3.to_le()) & 0x0000_00FF_FFFF_FFFFu64) == 0 {
                        m_pos = p3;
                        m_cand = c3;
                        m_len = 5 + unsafe { match_len_fast(base, c3 + 5, p3 + 5, match_limit) };
                        break;
                    }
                }
            }

            misses += 4;
            pos = p3 + step;
        }

        if m_len == 0 {
            break;
        }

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
        if offset > max_off {
            max_off = offset;
        }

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
            push_varlen(&mut s.ll_ex, ml_m4 - 15);
            15u8
        };
        if ll >= 15 || ml_m4 >= 15 {
            n_esc += 1;
        }
        let pak_ll = if ll < 255 {
            ll as u32
        } else {
            push_varlen(&mut s.pak_ex, ll - 255);
            255u32
        };
        let pak_ml = if ml_m4 < 255 {
            ml_m4 as u32
        } else {
            push_varlen(&mut s.pak_ex, ml_m4 - 255);
            255u32
        };

        unsafe {
            *tok_base.add(n_tok) = (ll_code << 4) | ml_code;
            let om1_u16 = (offset - 1) as u16;
            core::ptr::write_unaligned(off16_base.add(n_tok * 2).cast::<u16>(), om1_u16.to_le());
            let word = ((pak_ll << 24) | (pak_ml << 16) | (om1_u16 as u32)).to_le();
            core::ptr::write_unaligned(seq_base.add(n_tok * 4).cast::<u32>(), word);
            n_tok += 1;
        }

        pos = p + ml;
        anchor = pos;
        if pos >= 2 && pos < limit {
            unsafe {
                let vp = core::ptr::read_unaligned(base.add(pos - 2).cast::<u64>());
                *ht.add(hash5_fast(vp)) = epoch + (pos - 2) as u32;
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

    unsafe {
        s.tokens.set_len(n_tok);
        s.lits.set_len(n_lit);
        s.off16_raw.set_len(n_tok * 2);
        s.hyper_seqs.set_len(n_tok * 4);
    }
    (max_off, n_esc)
}

fn encode_hyper_plus_chunk_into(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    epoch: u32,
    s: &mut FastAlignedEncodeScratch,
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

    let (max_off, n_esc) = parse_chunk_hyper_plus(src, chunk_start, chunk_end, epoch, s);
    emit_hyper_adaptive_block(block, max_off, n_esc, false, s, dst);
}

struct DefaultScratch {
    ht2: Vec<[u32; 2]>, // 16,384 × 8 B = 128 KiB L1D-resident 2-way hash table
    epoch: u32,
}

impl DefaultScratch {
    fn new() -> Self {
        Self {
            ht2: Vec::new(),
            epoch: 1,
        }
    }

    #[inline]
    fn begin_frame(&mut self, src_len: usize) -> u32 {
        assert!(src_len <= MAX_FRAME_LEN, "lzpc frame exceeds max supported length");
        if self.ht2.is_empty() {
            self.ht2.resize(FAST_HASH_SIZE, [0u32; 2]);
        }
        let need = (src_len as u64) + 16;
        if (self.epoch as u64) + need >= (u32::MAX as u64) {
            self.ht2.fill([0u32; 2]);
            self.epoch = 1;
        }
        let base = self.epoch;
        self.epoch = base.wrapping_add(src_len as u32 + 1);
        base
    }
}

/// 2-way 128 KiB L1D `hash5` + lazy-1 + 3-slot rep parser (`Level::Default`, between `Fast` and `Compact`):
/// - ~350-500 MiB/s encode (4-5× faster than `Compact`), ~30.5-31% size (matches/beats `zstd -1`),
///   ~5 GB/s decode via existing `flag 0x05` / `flag 0x01`!
fn parse_chunk_default(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    epoch: u32,
    ds: &mut DefaultScratch,
    s: &mut FastAlignedEncodeScratch,
) {
    let chunk_len = chunk_end - chunk_start;
    s.prepare_chunk(chunk_len);
    if chunk_len <= 24 {
        s.lits.extend_from_slice(&src[chunk_start..chunk_end]);
        return;
    }

    let base = src.as_ptr();
    let ht2 = ds.ht2.as_mut_ptr();
    let limit = chunk_end - 16;
    let match_limit = chunk_end - 4;
    let epoch_u = epoch as usize;

    let tok_base = s.tokens.as_mut_ptr();
    let lit_base = s.lits.as_mut_ptr();
    let ohi_base = s.off_hi.as_mut_ptr();
    let olo_base = s.off_lo.as_mut_ptr();
    let mut n_tok = 0usize;
    let mut n_lit = 0usize;
    let mut n_lo = 0usize;
    let mut reps = [1usize, 4usize, 8usize];

    #[inline(always)]
    unsafe fn probe_and_insert(
        base: *const u8,
        ht2: *mut [u32; 2],
        p: usize,
        match_limit: usize,
        epoch: u32,
        epoch_u: usize,
        reps: [usize; 3],
        check_reps: bool,
    ) -> (usize, usize, isize) {
        unsafe {
            let v8 = core::ptr::read_unaligned(base.add(p).cast::<u64>());
            let v4 = v8.to_le() as u32;
            let h = hash5_fast(v8);
            let slot = &mut *ht2.add(h);
            let c0 = slot[0];
            let c1 = slot[1];
            slot[1] = c0;
            slot[0] = epoch + p as u32;

            let mut best_len = 0usize;
            let mut best_off = 0usize;
            let mut best_gain = 0isize;

            if check_reps {
                for &r in &reps {
                    if p >= r && r <= MAX_OFFSET {
                        let cr = p - r;
                        if core::ptr::read_unaligned(base.add(cr).cast::<u32>()).to_le() == v4 {
                            let ml = 4 + match_len_fast(base, cr + 4, p + 4, match_limit);
                            let g = compact_match_gain(ml, r, reps);
                            if g > best_gain {
                                best_len = ml;
                                best_off = r;
                                best_gain = g;
                            }
                        }
                    }
                }
            }

            for cur in [c0, c1] {
                if cur >= epoch {
                    let c = (cur as usize) - epoch_u;
                    if c < p {
                        let off = p - c;
                        if off <= MAX_OFFSET
                            && core::ptr::read_unaligned(base.add(c).cast::<u32>()).to_le() == v4
                        {
                            let ml = 4 + match_len_fast(base, c + 4, p + 4, match_limit);
                            let g = compact_match_gain(ml, off, reps);
                            if g > best_gain {
                                best_len = ml;
                                best_off = off;
                                best_gain = g;
                            }
                        }
                    }
                }
            }
            (best_len, best_off, best_gain)
        }
    }

    let mut anchor = chunk_start;
    let mut pos = chunk_start;
    if pos == 0 {
        unsafe {
            let v8 = core::ptr::read_unaligned(base.cast::<u64>());
            (*ht2.add(hash5_fast(v8)))[0] = epoch;
        }
        pos = 1;
    }

    let mut misses = 32usize;
    while pos < limit {
        let check_reps = pos <= anchor + 4;
        let (mut m_len, mut m_off, m_gain) =
            unsafe { probe_and_insert(base, ht2, pos, match_limit, epoch, epoch_u, reps, check_reps) };
        if m_gain <= 0 {
            let step = (misses >> 5).min(4);
            pos += step;
            misses += 1;
            continue;
        }
        misses = 32;

        // 1-step lazy match at pos + 1
        let mut m_pos = pos;
        if m_len < 24 && pos + 1 < limit {
            let (l1, o1, g1) =
                unsafe { probe_and_insert(base, ht2, pos + 1, match_limit, epoch, epoch_u, reps, pos + 1 <= anchor + 4) };
            if g1 > m_gain + 2 {
                m_pos = pos + 1;
                m_len = l1;
                m_off = o1;
            }
        }

        let ll = m_pos - anchor;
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
        let ml_m4 = m_len - 4;
        let ml_code = if ml_m4 < 15 {
            ml_m4 as u8
        } else {
            push_varlen(&mut s.ml_ex, ml_m4 - 15);
            15u8
        };

        unsafe {
            *tok_base.add(n_tok) = (ll_code << 4) | ml_code;
            if m_off == reps[0] {
                *ohi_base.add(n_tok) = REP0_HI;
                s.has_rep_or_far = true;
            } else if m_off == reps[1] {
                reps[1] = reps[0];
                reps[0] = m_off;
                *ohi_base.add(n_tok) = REP1_HI;
                s.has_rep_or_far = true;
            } else if m_off == reps[2] {
                reps[2] = reps[1];
                reps[1] = reps[0];
                reps[0] = m_off;
                *ohi_base.add(n_tok) = REP2_HI;
                s.has_rep_or_far = true;
            } else if m_off <= MAX_REP_NEAR_OFFSET {
                reps[2] = reps[1];
                reps[1] = reps[0];
                reps[0] = m_off;
                let om1 = (m_off - 1) as u16;
                *olo_base.add(n_lo) = (om1 & 0xFF) as u8;
                *ohi_base.add(n_tok) = (om1 >> 8) as u8;
                n_lo += 1;
            } else {
                reps[2] = reps[1];
                reps[1] = reps[0];
                reps[0] = m_off;
                *ohi_base.add(n_tok) = FAR_HI;
                let o32 = m_off as u32;
                s.far_offs.push((o32 & 0xFF) as u8);
                s.far_offs.push(((o32 >> 8) & 0xFF) as u8);
                s.far_offs.push(((o32 >> 16) & 0xFF) as u8);
                s.has_rep_or_far = true;
            }
            n_tok += 1;
        }

        pos = m_pos + m_len;
        anchor = pos;
        if pos >= 2 && pos < limit {
            unsafe {
                let vp = core::ptr::read_unaligned(base.add(pos - 2).cast::<u64>());
                let slot = &mut *ht2.add(hash5_fast(vp));
                slot[1] = slot[0];
                slot[0] = epoch + (pos - 2) as u32;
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

    unsafe {
        s.tokens.set_len(n_tok);
        s.lits.set_len(n_lit);
        s.off_hi.set_len(n_tok);
        s.off_lo.set_len(n_lo);
    }
}

fn encode_default_chunk_into(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    epoch: u32,
    ds: &mut DefaultScratch,
    s: &mut FastAlignedEncodeScratch,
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

    parse_chunk_default(src, chunk_start, chunk_end, epoch, ds, s);

    if s.tokens.is_empty() || s.lits.len() > (block.len() * 63) / 64 {
        if looks_entropy_compressible(block, 2200) {
            encode_stream_pivco_gated(block, 2, 2200, &mut s.pivco_enc, &mut s.lit_wire);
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

    encode_stream_pivco_gated(&s.tokens, 2, 2000, &mut s.pivco_enc, &mut s.tok_wire);
    encode_stream_pivco_gated(&s.lits, 2, 2000, &mut s.pivco_enc, &mut s.lit_wire);
    encode_stream_pivco_gated(&s.off_hi, 2, 2000, &mut s.pivco_enc, &mut s.ohi_wire);

    let header_len = 1 + 9 * 4;
    let total = header_len
        + s.tok_wire.len()
        + s.lit_wire.len()
        + s.ohi_wire.len()
        + s.off_lo.len()
        + s.far_offs.len()
        + s.ll_ex.len()
        + s.ml_ex.len();

    if total >= block.len() + 5 {
        dst.push(0x00);
        dst.extend_from_slice(&(block.len() as u32).to_le_bytes());
        dst.extend_from_slice(block);
        return;
    }

    dst.reserve(total);
    dst.push(if s.has_rep_or_far { 0x05 } else { 0x01 });
    dst.extend_from_slice(&(block.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.tokens.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.off_lo.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.tok_wire.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.lit_wire.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.ohi_wire.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.far_offs.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.ll_ex.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.ml_ex.len() as u32).to_le_bytes());
    dst.extend_from_slice(&s.tok_wire);
    dst.extend_from_slice(&s.lit_wire);
    dst.extend_from_slice(&s.ohi_wire);
    dst.extend_from_slice(&s.off_lo);
    dst.extend_from_slice(&s.far_offs);
    dst.extend_from_slice(&s.ll_ex);
    dst.extend_from_slice(&s.ml_ex);
}

/// Reusable single-threaded LZPC encoder context (analogous to `ZSTD_CCtx`).
pub struct Encoder {
    aligned: FastAlignedEncodeScratch,
    default: DefaultScratch,
    compact: CompactScratch,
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
            aligned: FastAlignedEncodeScratch::new(),
            default: DefaultScratch::new(),
            compact: CompactScratch::new(),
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
            Level::Hyper => {
                dst.push(MODE_ALIGNED);
                let epoch = self.aligned.begin_frame(src.len(), false);
                let mut pos = 0usize;
                while pos < src.len() {
                    let end = (pos + CHUNK_SIZE).min(src.len());
                    encode_hyper_chunk_into(src, pos, end, epoch, &mut self.aligned, dst);
                    pos = end;
                }
                dst.len()
            }
            Level::HyperPlus => {
                dst.push(MODE_ALIGNED);
                let epoch = self.aligned.begin_frame(src.len(), true);
                let mut pos = 0usize;
                while pos < src.len() {
                    let end = (pos + CHUNK_SIZE).min(src.len());
                    encode_hyper_plus_chunk_into(src, pos, end, epoch, &mut self.aligned, dst);
                    pos = end;
                }
                dst.len()
            }
            Level::Turbo | Level::Fast => {
                dst.push(MODE_ALIGNED);
                let fast_mode = level == Level::Fast;
                let epoch = self.aligned.begin_frame(src.len(), fast_mode);
                let mut pos = 0usize;
                while pos < src.len() {
                    let end = (pos + CHUNK_SIZE).min(src.len());
                    encode_aligned_chunk_into(
                        src,
                        pos,
                        end,
                        epoch,
                        fast_mode,
                        &mut self.aligned,
                        dst,
                    );
                    pos = end;
                }
                dst.len()
            }
            Level::Default => {
                dst.push(MODE_ALIGNED);
                let epoch = self.default.begin_frame(src.len());
                let mut pos = 0usize;
                while pos < src.len() {
                    let end = (pos + CHUNK_SIZE).min(src.len());
                    encode_default_chunk_into(
                        src,
                        pos,
                        end,
                        epoch,
                        &mut self.default,
                        &mut self.aligned,
                        dst,
                    );
                    pos = end;
                }
                dst.len()
            }
            Level::Compact => {
                dst.push(MODE_ALIGNED);
                let epoch = self.compact.begin_frame(src.len());
                let mut pos = 0usize;
                while pos < src.len() {
                    let end = (pos + CHUNK_SIZE).min(src.len());
                    encode_compact_chunk_into(
                        src,
                        pos,
                        end,
                        epoch,
                        &mut self.compact,
                        &mut self.aligned,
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
    aligned: FastAlignedDecodeScratch,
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
            aligned: FastAlignedDecodeScratch::new(),
            kraken: DecodeScratch::new(),
        }
    }

    /// Decompress `src` into `dst`, returning the number of decompressed bytes written.
    #[inline]
    pub fn decompress_into(&mut self, src: &[u8], dst: &mut Vec<u8>) -> Result<usize, String> {
        if src.len() < 13 || src[..4] != MAGIC {
            dst.clear();
            return Err("lzpc bad magic".into());
        }
        let orig_len_u64 = u64::from_le_bytes(src[4..12].try_into().unwrap());
        let orig_len = usize::try_from(orig_len_u64).map_err(|_| {
            dst.clear();
            "lzpc orig_len exceeds usize".to_string()
        })?;
        let mode = src[12];
        let payload = &src[13..];
        match mode {
            MODE_ALIGNED => decompress_aligned_into(payload, orig_len, dst, &mut self.aligned),
            MODE_KRAKEN => match kraken_lz::decompress_into_with_scratch(payload, dst, &mut self.kraken) {
                Ok(n) if n == orig_len => Ok(n),
                Ok(_) => {
                    dst.clear();
                    Err("lzpc kraken orig_len mismatch".into())
                }
                Err(e) => {
                    dst.clear();
                    Err(e)
                }
            },
            _ => {
                dst.clear();
                Err(format!("lzpc unknown mode {mode}"))
            }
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
    let mut es = FastAlignedEncodeScratch::new();
    let mut ds = FastAlignedDecodeScratch::new();
    let mut dst = vec![0u8; src.len() + 32];
    let mut parse_s = 0.0;
    let mut piv_enc_s = 0.0;
    let mut piv_dec_s = 0.0;
    let mut unpack_s = 0.0;
    let mut exec_s = 0.0;

    let iters = 8usize;
    for _ in 0..iters {
        let epoch = es.begin_frame(src.len(), fast_mode);
        let mut pos = 0usize;
        while pos < src.len() {
            let end = (pos + CHUNK_SIZE).min(src.len());
            let blen = end - pos;
            let t0 = Instant::now();
            if fast_mode {
                parse_chunk_fast(src, pos, end, epoch, &mut es);
            } else {
                parse_chunk_turbo(src, pos, end, epoch, &mut es);
            }
            parse_s += t0.elapsed().as_secs_f64();

            if !fast_mode {
                let t1 = Instant::now();
                encode_stream_pivco_gated(&es.tokens, 3, 2800, &mut es.pivco_enc, &mut es.tok_wire);
                encode_stream_pivco_gated(&es.lits, 2, 2600, &mut es.pivco_enc, &mut es.lit_wire);
                piv_enc_s += t1.elapsed().as_secs_f64();

                let t2 = Instant::now();
                let tok_s = decode_stream_borrow_or_into(&es.tok_wire, blen, &mut ds.pivco_dec, &mut ds.tokens).unwrap();
                let lit_s = decode_stream_borrow_or_into(&es.lit_wire, blen, &mut ds.pivco_dec, &mut ds.lits).unwrap();
                piv_dec_s += t2.elapsed().as_secs_f64();

                let t4 = Instant::now();
                execute_lz_u16_bytes(
                    dst.as_mut_ptr(),
                    pos,
                    blen,
                    tok_s,
                    lit_s,
                    &es.off16_raw,
                    &es.ll_ex,
                    &es.ml_ex,
                )
                .unwrap();
                exec_s += t4.elapsed().as_secs_f64();
            } else {
                let t1 = Instant::now();
                encode_stream_pivco_gated(&es.tokens, 2, 2300, &mut es.pivco_enc, &mut es.tok_wire);
                encode_stream_pivco_gated(&es.lits, 2, 2300, &mut es.pivco_enc, &mut es.lit_wire);
                encode_stream_pivco_gated(&es.off_hi, 3, 2300, &mut es.pivco_enc, &mut es.ohi_wire);
                piv_enc_s += t1.elapsed().as_secs_f64();

                let t2 = Instant::now();
                let tok_s = decode_stream_borrow_or_into(&es.tok_wire, blen, &mut ds.pivco_dec, &mut ds.tokens).unwrap();
                let lit_s = decode_stream_borrow_or_into(&es.lit_wire, blen, &mut ds.pivco_dec, &mut ds.lits).unwrap();
                let ohi_s = decode_stream_borrow_or_into(&es.ohi_wire, blen, &mut ds.pivco_dec, &mut ds.off_hi).unwrap();
                piv_dec_s += t2.elapsed().as_secs_f64();

                if !es.has_rep_or_far {
                    let t3 = Instant::now();
                    zip_near_offsets_bytes(&es.off_lo, ohi_s, &mut ds.off16_bytes);
                    unpack_s += t3.elapsed().as_secs_f64();

                    let t4 = Instant::now();
                    execute_lz_u16_bytes(
                        dst.as_mut_ptr(),
                        pos,
                        blen,
                        tok_s,
                        lit_s,
                        &ds.off16_bytes[..tok_s.len() * 2],
                        &es.ll_ex,
                        &es.ml_ex,
                    )
                    .unwrap();
                    exec_s += t4.elapsed().as_secs_f64();
                } else {
                    let t3 = Instant::now();
                    let max_off = unpack_aligned_offsets_u32(ohi_s, &es.off_lo, &es.far_offs, &mut ds.off32).unwrap();
                    unpack_s += t3.elapsed().as_secs_f64();

                    let t4 = Instant::now();
                    if max_off <= pos {
                        execute_lz_u32::<true>(
                            dst.as_mut_ptr(),
                            pos,
                            blen,
                            tok_s,
                            lit_s,
                            &ds.off32[..tok_s.len()],
                            &es.ll_ex,
                            &es.ml_ex,
                        )
                        .unwrap();
                    } else {
                        execute_lz_u32::<false>(
                            dst.as_mut_ptr(),
                            pos,
                            blen,
                            tok_s,
                            lit_s,
                            &ds.off32[..tok_s.len()],
                            &es.ll_ex,
                            &es.ml_ex,
                        )
                        .unwrap();
                    }
                    exec_s += t4.elapsed().as_secs_f64();
                }
            }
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
            for level in [
                Level::Hyper,
                Level::HyperPlus,
                Level::Turbo,
                Level::Fast,
                Level::Default,
                Level::Compact,
                Level::Balanced,
            ] {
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

        let cn64_t = enc.compress_into(&rep64k, &mut cbuf, Level::Turbo);
        assert!(cn64_t < 70_000, "expected Turbo 64K repeated page < 70 KB, got {cn64_t} B");

        let bad = [b'L', b'Z', b'P', b'D', 100, 0, 0, 0, 0, 0, 0, 0, 1, 0x00, 50, 0, 0, 0];
        assert!(dec.decompress_into(&bad, &mut dbuf).is_err());
        assert_eq!(dbuf.len(), 0);

        let bad_hyper = [
            b'L', b'Z', b'P', b'D', 64, 0, 0, 0, 0, 0, 0, 0, 1, 0x06, 0x00, 64, 0, 0, 0, 1, 0, 0,
            0, 10, 0, 0, 0, 0, 0, 0, 0,
        ];
        assert!(dec.decompress_into(&bad_hyper, &mut dbuf).is_err());
        assert_eq!(dbuf.len(), 0);
    }
}
