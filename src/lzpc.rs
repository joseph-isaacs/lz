//! LZPC: High-speed Pareto-optimal lossless compression combining LZ77 + PIVCO wavelet-tree entropy coding.
//!
//! Round 2 Architecture (`MODE_FAST16_REP`):
//! - 256 KiB chunks with continuous 64 KiB (`u16`) sliding window across the entire frame.
//! - L1D-resident 14-bit hash table (`u32` absolute offsets, single clear per frame).
//! - Joint token byte `(is_rep0 << 7) | (ll_code << 4) | ml_code`:
//!   - `is_rep0`: 100% branchless `csel` decode (`off_i += is_rep ^ 1`), saves 2 full bytes per rep0 match!
//!   - `ll_code`: 0..=6 inline, 7 = varlen in `ll_ex`.
//!   - `ml_code`: 0..=14 inline (`ml = 4 + ml_code`), 15 = varlen in `ml_ex`.
//! - PIVCO-PH entropy coding on `tokens`, `lits`, and `off_hi`, with raw `off_lo` recombined via
//!   ARM64 NEON `vzip1q_u8`/`vzip2q_u8` into a flat `u16` offset array.

use pivco::{ByteDecoder, ByteEncoder, ByteOptions};

use crate::kraken_lz::{self, DecodeScratch, EncodeScratch, KrakenOptions};
use crate::simd_copy::{copy_match_simd, wildcopy_16};

const MAGIC: [u8; 4] = *b"LZP2";
const MODE_KRAKEN: u8 = 0;
const MODE_FAST16_REP: u8 = 1;

const CHUNK_SIZE: usize = 256 * 1024;
const MAX_OFFSET: usize = 65_535;
const HASH_BITS: usize = 14;
const HASH_SIZE: usize = 1 << HASH_BITS;
const HASH_SHIFT: u32 = 32 - HASH_BITS as u32;
const HASH_MULT: u32 = 2_654_435_761; // Knuth golden ratio prime

/// LZPC compression presets spanning the speed/ratio Pareto frontier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    /// Fastest preset: 1-way L1D hash + branchless rep0 + PIVCO-PH.
    Turbo,
    /// Balanced fast preset: 2-way L1D hash + lazy-1 + branchless rep0 + PIVCO-PH.
    Fast,
    /// High-ratio fast-decode preset: Kraken-FastOpt with PIVCO.
    Balanced,
    /// Dense preset: Kraken-Dense with PIVCO.
    Dense,
}

#[inline(always)]
fn hash4(v: u32) -> usize {
    (v.wrapping_mul(HASH_MULT) >> HASH_SHIFT) as usize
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
fn push_varlen(dst: &mut Vec<u8>, mut extra: usize) {
    while extra >= 255 {
        dst.push(255);
        extra -= 255;
    }
    dst.push(extra as u8);
}

#[inline(always)]
fn read_varlen(src: &[u8], idx: &mut usize) -> Result<usize, String> {
    let mut sum = 0usize;
    loop {
        if *idx >= src.len() {
            return Err("lzpc varlen OOB".into());
        }
        let b = unsafe { *src.get_unchecked(*idx) };
        *idx += 1;
        sum += b as usize;
        if b < 255 {
            return Ok(sum);
        }
    }
}

/// Encode a byte stream using PIVCO-PH if it shrinks, otherwise store raw (1-byte mode prefix).
#[inline]
fn encode_stream_pivco_or_raw(data: &[u8], enc: &mut ByteEncoder, out: &mut Vec<u8>) {
    out.clear();
    if data.len() < 64 {
        out.push(0);
        out.extend_from_slice(data);
        return;
    }
    out.push(1);
    enc.compress_into(data, ByteOptions::ph().with_segment_blocks(0), out)
        .expect("pivco ph compress_into");
    if out.len() >= data.len() + 1 {
        out.clear();
        out.push(0);
        out.extend_from_slice(data);
    }
}

/// Decode a byte stream encoded by `encode_stream_pivco_or_raw`, ensuring `slack` extra zero bytes.
#[inline]
fn decode_stream_into(
    wire: &[u8],
    dec: &mut ByteDecoder,
    out: &mut Vec<u8>,
    slack: usize,
) -> Result<usize, String> {
    let (&mode, payload) = wire.split_first().ok_or("lzpc empty stream")?;
    match mode {
        0 => {
            let n = payload.len();
            out.clear();
            out.reserve(n + slack);
            unsafe {
                core::ptr::copy_nonoverlapping(payload.as_ptr(), out.as_mut_ptr(), n);
                if slack > 0 {
                    core::ptr::write_bytes(out.as_mut_ptr().add(n), 0, slack);
                }
                out.set_len(n + slack);
            }
            Ok(n)
        }
        1 => {
            let n = pivco::decompressed_len(payload).map_err(|e| format!("pivco len: {e}"))?
                as usize;
            out.clear();
            out.reserve(n + slack);
            unsafe {
                out.set_len(n + slack);
            }
            dec.decompress_into(payload, &mut out[..n])
                .map_err(|e| format!("pivco dec: {e}"))?;
            if slack > 0 {
                unsafe {
                    core::ptr::write_bytes(out.as_mut_ptr().add(n), 0, slack);
                }
            }
            Ok(n)
        }
        _ => Err(format!("lzpc unknown stream mode {mode}")),
    }
}

/// Interleave `off_lo` and `off_hi` byte arrays into a contiguous `Vec<u16>` of `(off - 1)` values,
/// plus 1 trailing dummy `0u16` so branchless speculative load on `rep0` is always in-bounds!
#[inline]
fn zip_offsets_u16(off_lo: &[u8], off_hi: &[u8], out: &mut Vec<u16>) {
    let n = off_lo.len();
    debug_assert_eq!(n, off_hi.len());
    out.clear();
    out.reserve(n + 2);
    unsafe {
        out.set_len(n + 1);
    }
    let lo_ptr = off_lo.as_ptr();
    let hi_ptr = off_hi.as_ptr();
    let dst_u8 = out.as_mut_ptr() as *mut u8;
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

    let dst_u16 = out.as_mut_ptr();
    while i < n {
        unsafe {
            *dst_u16.add(i) = u16::from_le_bytes([*lo_ptr.add(i), *hi_ptr.add(i)]);
        }
        i += 1;
    }
    unsafe {
        *dst_u16.add(n) = 0;
    }
}

struct Fast16EncodeScratch {
    ht1: Vec<u32>,
    ht2: Vec<[u32; 2]>,
    tokens: Vec<u8>,
    lits: Vec<u8>,
    off_hi: Vec<u8>,
    off_lo: Vec<u8>,
    ll_ex: Vec<u8>,
    ml_ex: Vec<u8>,
    tok_wire: Vec<u8>,
    lit_wire: Vec<u8>,
    ohi_wire: Vec<u8>,
    pivco_enc: ByteEncoder,
}

impl Fast16EncodeScratch {
    fn new() -> Self {
        Self {
            ht1: vec![u32::MAX; HASH_SIZE],
            ht2: vec![[u32::MAX; 2]; HASH_SIZE],
            tokens: Vec::with_capacity(CHUNK_SIZE / 4),
            lits: Vec::with_capacity(CHUNK_SIZE + 32),
            off_hi: Vec::with_capacity(CHUNK_SIZE / 4),
            off_lo: Vec::with_capacity(CHUNK_SIZE / 4),
            ll_ex: Vec::with_capacity(CHUNK_SIZE / 16),
            ml_ex: Vec::with_capacity(CHUNK_SIZE / 16),
            tok_wire: Vec::with_capacity(CHUNK_SIZE / 4),
            lit_wire: Vec::with_capacity(CHUNK_SIZE + 64),
            ohi_wire: Vec::with_capacity(CHUNK_SIZE / 4),
            pivco_enc: ByteEncoder::new(),
        }
    }

    #[inline]
    fn clear_streams(&mut self) {
        self.tokens.clear();
        self.lits.clear();
        self.off_hi.clear();
        self.off_lo.clear();
        self.ll_ex.clear();
        self.ml_ex.clear();
    }

    #[inline(always)]
    fn emit_seq(&mut self, lits_slice: &[u8], ml: usize, offset: usize, rep0: &mut usize) {
        let ll = lits_slice.len();
        if ll > 0 {
            let cur = self.lits.len();
            if ll <= 16 && cur + 16 <= self.lits.capacity() {
                unsafe {
                    let v = core::ptr::read_unaligned(lits_slice.as_ptr().cast::<[u8; 16]>());
                    core::ptr::write_unaligned(self.lits.as_mut_ptr().add(cur).cast::<[u8; 16]>(), v);
                    self.lits.set_len(cur + ll);
                }
            } else {
                self.lits.extend_from_slice(lits_slice);
            }
        }
        let ll_code = if ll < 7 {
            ll as u8
        } else {
            push_varlen(&mut self.ll_ex, ll - 7);
            7u8
        };
        let ml_m4 = ml - 4;
        let ml_code = if ml_m4 < 15 {
            ml_m4 as u8
        } else {
            push_varlen(&mut self.ml_ex, ml_m4 - 15);
            15u8
        };
        if offset == *rep0 {
            self.tokens.push(0x80u8 | (ll_code << 4) | ml_code);
        } else {
            *rep0 = offset;
            self.tokens.push((ll_code << 4) | ml_code);
            let om1 = (offset - 1) as u16;
            self.off_lo.push((om1 & 0xFF) as u8);
            self.off_hi.push((om1 >> 8) as u8);
        }
    }
}

/// Turbo 1-way L1D-resident LZ77 parser over `src[chunk_start..chunk_end]` with 64 KiB sliding window.
fn parse_chunk_turbo(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    s: &mut Fast16EncodeScratch,
) {
    s.clear_streams();
    let chunk_len = chunk_end - chunk_start;
    if chunk_len <= 16 {
        s.lits.extend_from_slice(&src[chunk_start..chunk_end]);
        return;
    }
    if s.lits.capacity() < chunk_len + 32 {
        s.lits.reserve(chunk_len + 32 - s.lits.len());
    }

    let base = src.as_ptr();
    let ht = s.ht1.as_mut_ptr();
    let limit = chunk_end - 12;
    let match_limit = chunk_end - 4;

    let mut rep0 = 1usize;
    let mut anchor = chunk_start;
    let mut pos = chunk_start;
    if pos == 0 {
        unsafe {
            let v0 = core::ptr::read_unaligned(base.cast::<u32>());
            *ht.add(hash4(v0)) = 0;
        }
        pos = 1;
    }

    while pos < limit {
        let mut misses = 1usize << 4; // 16: fast skip-ahead on incompressible runs!
        let mut m_pos = 0usize;
        let mut m_cand = 0usize;

        // Fast rep0 probe right at pos + 1
        if pos + 1 < limit && rep0 <= pos + 1 {
            let p1 = pos + 1;
            let c1 = p1 - rep0;
            if unsafe {
                core::ptr::read_unaligned(base.add(c1).cast::<u32>())
                    == core::ptr::read_unaligned(base.add(p1).cast::<u32>())
            } {
                m_pos = p1;
                m_cand = c1;
            }
        }

        if m_pos == 0 {
            while pos < limit {
                let v = unsafe { core::ptr::read_unaligned(base.add(pos).cast::<u32>()) };
                let h = hash4(v);
                let cand = unsafe { *ht.add(h) };
                unsafe { *ht.add(h) = pos as u32 };

                if cand != u32::MAX {
                    let c = cand as usize;
                    if c < pos
                        && pos - c <= MAX_OFFSET
                        && unsafe { core::ptr::read_unaligned(base.add(c).cast::<u32>()) } == v
                    {
                        m_pos = pos;
                        m_cand = c;
                        break;
                    }
                }
                misses += 1;
                pos += misses >> 4;
            }
        }

        if m_pos == 0 {
            break;
        }

        // Extend backward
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
        s.emit_seq(&src[anchor..p], ml, offset, &mut rep0);

        pos = p + ml;
        anchor = pos;
        if pos >= 2 && pos < limit {
            unsafe {
                let vp = core::ptr::read_unaligned(base.add(pos - 2).cast::<u32>());
                *ht.add(hash4(vp)) = (pos - 2) as u32;
            }
        }
    }

    if anchor < chunk_end {
        s.lits.extend_from_slice(&src[anchor..chunk_end]);
    }
}

/// Fast 2-way L1D-resident LZ77 parser with lazy-1 evaluation over `src[chunk_start..chunk_end]`.
fn parse_chunk_fast(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    s: &mut Fast16EncodeScratch,
) {
    s.clear_streams();
    let chunk_len = chunk_end - chunk_start;
    if chunk_len <= 16 {
        s.lits.extend_from_slice(&src[chunk_start..chunk_end]);
        return;
    }
    if s.lits.capacity() < chunk_len + 32 {
        s.lits.reserve(chunk_len + 32 - s.lits.len());
    }

    let base = src.as_ptr();
    let ht = s.ht2.as_mut_ptr();
    let limit = chunk_end - 12;
    let match_limit = chunk_end - 4;

    let mut rep0 = 1usize;
    let mut anchor = chunk_start;
    let mut pos = chunk_start;
    if pos == 0 {
        unsafe {
            let v0 = core::ptr::read_unaligned(base.cast::<u32>());
            (*ht.add(hash4(v0)))[0] = 0;
        }
        pos = 1;
    }

    #[inline(always)]
    unsafe fn probe2(
        base: *const u8,
        ht: *mut [u32; 2],
        pos: usize,
        match_limit: usize,
    ) -> (usize, usize) {
        let v = unsafe { core::ptr::read_unaligned(base.add(pos).cast::<u32>()) };
        let h = hash4(v);
        let slot = unsafe { &mut *ht.add(h) };
        let c0 = slot[0];
        let c1 = slot[1];
        slot[1] = c0;
        slot[0] = pos as u32;

        let mut best_len = 0usize;
        let mut best_cand = 0usize;
        if c0 != u32::MAX {
            let c = c0 as usize;
            if c < pos
                && pos - c <= MAX_OFFSET
                && unsafe { core::ptr::read_unaligned(base.add(c).cast::<u32>()) } == v
            {
                best_len = 4 + unsafe { match_len_fast(base, c + 4, pos + 4, match_limit) };
                best_cand = c;
            }
        }
        if c1 != u32::MAX && c1 != c0 {
            let c = c1 as usize;
            if c < pos
                && pos - c <= MAX_OFFSET
                && unsafe { core::ptr::read_unaligned(base.add(c).cast::<u32>()) } == v
            {
                let l1 = 4 + unsafe { match_len_fast(base, c + 4, pos + 4, match_limit) };
                if l1 > best_len {
                    best_len = l1;
                    best_cand = c;
                }
            }
        }
        (best_len, best_cand)
    }

    while pos < limit {
        let mut misses = 1usize << 5;
        let mut best_len = 0usize;
        let mut best_cand = 0usize;
        let mut best_pos = 0usize;

        // Fast rep0 probe right at pos + 1
        if pos + 1 < limit && rep0 <= pos + 1 {
            let p1 = pos + 1;
            let c1 = p1 - rep0;
            if unsafe {
                core::ptr::read_unaligned(base.add(c1).cast::<u32>())
                    == core::ptr::read_unaligned(base.add(p1).cast::<u32>())
            } {
                best_len = 4 + unsafe { match_len_fast(base, c1 + 4, p1 + 4, match_limit) };
                best_cand = c1;
                best_pos = p1;
            }
        }

        if best_len == 0 {
            while pos < limit {
                let (ml, cand) = unsafe { probe2(base, ht, pos, match_limit) };
                if ml >= 4 {
                    best_len = ml;
                    best_cand = cand;
                    best_pos = pos;
                    break;
                }
                misses += 1;
                pos += misses >> 5;
            }
        }

        if best_len == 0 {
            break;
        }

        // Lazy-1 check if match is short
        if best_len < 32 && best_pos + 1 < limit {
            let (ml1, cand1) = unsafe { probe2(base, ht, best_pos + 1, match_limit) };
            let cur_is_rep = (best_pos - best_cand) == rep0;
            let bonus = if cur_is_rep { 3 } else { 1 };
            if ml1 > best_len + bonus {
                best_len = ml1;
                best_cand = cand1;
                best_pos += 1;
            }
        }

        // Extend backward
        let mut p = best_pos;
        let mut c = best_cand;
        unsafe {
            while p > anchor && c > 0 && *base.add(p - 1) == *base.add(c - 1) {
                p -= 1;
                c -= 1;
            }
        }
        let ml = best_len + (best_pos - p);
        let offset = p - c;
        s.emit_seq(&src[anchor..p], ml, offset, &mut rep0);

        pos = p + ml;
        anchor = pos;
        if pos >= 2 && pos < limit {
            unsafe {
                let vp = core::ptr::read_unaligned(base.add(pos - 2).cast::<u32>());
                let slot = &mut *ht.add(hash4(vp));
                slot[1] = slot[0];
                slot[0] = (pos - 2) as u32;
            }
        }
    }

    if anchor < chunk_end {
        s.lits.extend_from_slice(&src[anchor..chunk_end]);
    }
}

fn encode_fast16_chunk_into(
    src: &[u8],
    chunk_start: usize,
    chunk_end: usize,
    fast_mode: bool,
    s: &mut Fast16EncodeScratch,
    dst: &mut Vec<u8>,
) {
    let block = &src[chunk_start..chunk_end];
    if fast_mode {
        parse_chunk_fast(src, chunk_start, chunk_end, s);
    } else {
        parse_chunk_turbo(src, chunk_start, chunk_end, s);
    }

    // Fast bailout on incompressible chunks
    if s.tokens.is_empty() || s.lits.len() > (block.len() * 63) / 64 {
        encode_stream_pivco_or_raw(block, &mut s.pivco_enc, &mut s.lit_wire);
        if s.lit_wire[0] == 1 && s.lit_wire.len() + 9 < block.len() + 5 {
            dst.push(0x02);
            dst.extend_from_slice(&(block.len() as u32).to_le_bytes());
            dst.extend_from_slice(&(s.lit_wire.len() as u32).to_le_bytes());
            dst.extend_from_slice(&s.lit_wire);
            return;
        }
        dst.push(0x00);
        dst.extend_from_slice(&(block.len() as u32).to_le_bytes());
        dst.extend_from_slice(block);
        return;
    }

    encode_stream_pivco_or_raw(&s.tokens, &mut s.pivco_enc, &mut s.tok_wire);
    encode_stream_pivco_or_raw(&s.lits, &mut s.pivco_enc, &mut s.lit_wire);
    encode_stream_pivco_or_raw(&s.off_hi, &mut s.pivco_enc, &mut s.ohi_wire);

    let header_len = 1 + 8 * 4;
    let total = header_len
        + s.tok_wire.len()
        + s.lit_wire.len()
        + s.ohi_wire.len()
        + s.off_lo.len()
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
    dst.extend_from_slice(&(s.off_lo.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.tok_wire.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.lit_wire.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.ohi_wire.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.ll_ex.len() as u32).to_le_bytes());
    dst.extend_from_slice(&(s.ml_ex.len() as u32).to_le_bytes());
    dst.extend_from_slice(&s.tok_wire);
    dst.extend_from_slice(&s.lit_wire);
    dst.extend_from_slice(&s.ohi_wire);
    dst.extend_from_slice(&s.off_lo);
    dst.extend_from_slice(&s.ll_ex);
    dst.extend_from_slice(&s.ml_ex);
}

struct Fast16DecodeScratch {
    pivco_dec: ByteDecoder,
    tokens: Vec<u8>,
    lits: Vec<u8>,
    off_hi: Vec<u8>,
    off16: Vec<u16>,
}

impl Fast16DecodeScratch {
    fn new() -> Self {
        Self {
            pivco_dec: ByteDecoder::new(),
            tokens: Vec::with_capacity(CHUNK_SIZE / 4),
            lits: Vec::with_capacity(CHUNK_SIZE + 32),
            off_hi: Vec::with_capacity(CHUNK_SIZE / 4),
            off16: Vec::with_capacity(CHUNK_SIZE / 4),
        }
    }
}

fn decompress_fast16_into(
    payload: &[u8],
    orig_len: usize,
    dst: &mut Vec<u8>,
    s: &mut Fast16DecodeScratch,
) -> Result<usize, String> {
    dst.clear();
    dst.reserve(orig_len + 32);
    unsafe {
        dst.set_len(orig_len + 32);
    }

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
                        dst.as_mut_ptr().add(out_base),
                        blen,
                    );
                }
                in_pos += blen;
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
                let dec_n = decode_stream_into(wire, &mut s.pivco_dec, &mut s.lits, 0)?;
                if dec_n != blen {
                    return Err("lzpc pivco-only len mismatch".into());
                }
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        s.lits.as_ptr(),
                        dst.as_mut_ptr().add(out_base),
                        blen,
                    );
                }
                out_base += blen;
            }
            0x01 => {
                if in_pos + 32 > payload.len() {
                    return Err("lzpc truncated fast16 block header".into());
                }
                let blen = u32::from_le_bytes(payload[in_pos..in_pos + 4].try_into().unwrap()) as usize;
                let n_seqs = u32::from_le_bytes(payload[in_pos + 4..in_pos + 8].try_into().unwrap()) as usize;
                let n_offs = u32::from_le_bytes(payload[in_pos + 8..in_pos + 12].try_into().unwrap()) as usize;
                let tok_len = u32::from_le_bytes(payload[in_pos + 12..in_pos + 16].try_into().unwrap()) as usize;
                let lit_len = u32::from_le_bytes(payload[in_pos + 16..in_pos + 20].try_into().unwrap()) as usize;
                let ohi_len = u32::from_le_bytes(payload[in_pos + 20..in_pos + 24].try_into().unwrap()) as usize;
                let lle_len = u32::from_le_bytes(payload[in_pos + 24..in_pos + 28].try_into().unwrap()) as usize;
                let mle_len = u32::from_le_bytes(payload[in_pos + 28..in_pos + 32].try_into().unwrap()) as usize;
                in_pos += 32;

                if out_base + blen > orig_len {
                    return Err("lzpc block exceeds orig_len".into());
                }
                let need = tok_len + lit_len + ohi_len + n_offs + lle_len + mle_len;
                if in_pos + need > payload.len() {
                    return Err("lzpc block payload OOB".into());
                }
                let tok_wire = &payload[in_pos..in_pos + tok_len];
                in_pos += tok_len;
                let lit_wire = &payload[in_pos..in_pos + lit_len];
                in_pos += lit_len;
                let ohi_wire = &payload[in_pos..in_pos + ohi_len];
                in_pos += ohi_len;
                let off_lo = &payload[in_pos..in_pos + n_offs];
                in_pos += n_offs;
                let ll_ex = &payload[in_pos..in_pos + lle_len];
                in_pos += lle_len;
                let ml_ex = &payload[in_pos..in_pos + mle_len];
                in_pos += mle_len;

                let n_tok = decode_stream_into(tok_wire, &mut s.pivco_dec, &mut s.tokens, 0)?;
                let lits_n = decode_stream_into(lit_wire, &mut s.pivco_dec, &mut s.lits, 32)?;
                let n_ohi = decode_stream_into(ohi_wire, &mut s.pivco_dec, &mut s.off_hi, 0)?;
                if n_tok != n_seqs || n_ohi != n_offs {
                    return Err("lzpc stream count mismatch".into());
                }

                zip_offsets_u16(off_lo, &s.off_hi[..n_offs], &mut s.off16);

                let dst_ptr = dst.as_mut_ptr();
                let lit_ptr = s.lits.as_ptr();
                let tok_ptr = s.tokens.as_ptr();
                let off_ptr = s.off16.as_ptr();

                let mut out_pos = out_base;
                let block_end = out_base + blen;
                let safe_out_end = block_end.saturating_sub(36);
                let safe_lit_end = lits_n.saturating_sub(16);
                let mut lit_pos = 0usize;
                let mut off_i = 0usize;
                let mut rep0 = 1usize;
                let mut lle_i = 0usize;
                let mut mle_i = 0usize;
                let mut i = 0usize;

                // Ultra-tight fast path: branchless 8B literal copy + branchless csel rep0 + 16B match copy!
                while i < n_seqs && out_pos <= safe_out_end && lit_pos <= safe_lit_end {
                    let tok = unsafe { *tok_ptr.add(i) };
                    let ll_code = ((tok >> 4) & 0x07) as usize;
                    let ml_code = (tok & 0x0F) as usize;
                    let is_rep = (tok >> 7) as usize;

                    if ll_code < 7 && ml_code < 15 {
                        // ll in 0..=6: single 8-byte unaligned load+store!
                        unsafe {
                            let lv = core::ptr::read_unaligned(lit_ptr.add(lit_pos).cast::<u64>());
                            core::ptr::write_unaligned(dst_ptr.add(out_pos).cast::<u64>(), lv);
                        }
                        lit_pos += ll_code;
                        out_pos += ll_code;

                        // Branchless rep0 resolution (speculative load from off16 + csel!)
                        if off_i > n_offs {
                            return Err("lzpc off_i OOB".into());
                        }
                        let cand_off = unsafe { *off_ptr.add(off_i) as usize } + 1;
                        let off = if is_rep != 0 { rep0 } else { cand_off };
                        rep0 = off;
                        off_i += is_rep ^ 1;

                        let ml = 4 + ml_code; // 4..=18
                        if off > out_pos {
                            return Err("lzpc match offset OOB".into());
                        }
                        unsafe {
                            let d = dst_ptr.add(out_pos);
                            if off >= 16 {
                                let m0 = core::ptr::read_unaligned(d.sub(off).cast::<[u8; 16]>());
                                core::ptr::write_unaligned(d.cast::<[u8; 16]>(), m0);
                                if ml > 16 {
                                    let m1 = core::ptr::read_unaligned(d.sub(off).add(16).cast::<u16>());
                                    core::ptr::write_unaligned(d.add(16).cast::<u16>(), m1);
                                }
                            } else {
                                copy_match_simd(d, off, ml);
                            }
                        }
                        out_pos += ml;
                        i += 1;
                        continue;
                    }

                    // Slow path: extended ll or ml
                    let ll = if ll_code < 7 {
                        ll_code
                    } else {
                        7 + read_varlen(ll_ex, &mut lle_i)?
                    };
                    if ll > 0 {
                        if lit_pos + ll > lits_n || out_pos + ll > block_end {
                            return Err("lzpc lit OOB".into());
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
                    let off = if is_rep != 0 {
                        rep0
                    } else {
                        if off_i >= n_offs {
                            return Err("lzpc off OOB".into());
                        }
                        let o = unsafe { *off_ptr.add(off_i) as usize } + 1;
                        off_i += 1;
                        rep0 = o;
                        o
                    };
                    if off > out_pos || out_pos + ml > block_end {
                        return Err("lzpc match OOB".into());
                    }
                    unsafe {
                        copy_match_simd(dst_ptr.add(out_pos), off, ml);
                    }
                    out_pos += ml;
                    i += 1;
                }

                // Tail sequences near end of block
                while i < n_seqs {
                    let tok = unsafe { *tok_ptr.add(i) };
                    let ll_code = ((tok >> 4) & 0x07) as usize;
                    let ml_code = (tok & 0x0F) as usize;
                    let is_rep = (tok >> 7) as usize;
                    let ll = if ll_code < 7 {
                        ll_code
                    } else {
                        7 + read_varlen(ll_ex, &mut lle_i)?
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
                    let off = if is_rep != 0 {
                        rep0
                    } else {
                        if off_i >= n_offs {
                            return Err("lzpc tail off OOB".into());
                        }
                        let o = unsafe { *off_ptr.add(off_i) as usize } + 1;
                        off_i += 1;
                        rep0 = o;
                        o
                    };
                    if off > out_pos || out_pos + ml > block_end {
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
                        core::ptr::copy_nonoverlapping(
                            lit_ptr.add(lit_pos),
                            dst_ptr.add(out_pos),
                            rem,
                        );
                    }
                }
                out_base = block_end;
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
    fast16: Fast16EncodeScratch,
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
            fast16: Fast16EncodeScratch::new(),
            kraken: EncodeScratch::new(),
        }
    }

    /// Compress `src` directly into `dst` (zero extra output allocation), returning bytes written.
    #[inline]
    pub fn compress_into(&mut self, src: &[u8], dst: &mut Vec<u8>, level: Level) -> usize {
        dst.clear();
        dst.extend_from_slice(&MAGIC);
        dst.extend_from_slice(&(src.len() as u64).to_le_bytes());
        match level {
            Level::Turbo | Level::Fast => {
                dst.push(MODE_FAST16_REP);
                let fast_mode = level == Level::Fast;
                if fast_mode {
                    self.fast16.ht2.fill([u32::MAX; 2]);
                } else {
                    self.fast16.ht1.fill(u32::MAX);
                }
                let mut pos = 0usize;
                while pos < src.len() {
                    let end = (pos + CHUNK_SIZE).min(src.len());
                    encode_fast16_chunk_into(src, pos, end, fast_mode, &mut self.fast16, dst);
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
    fast16: Fast16DecodeScratch,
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
            fast16: Fast16DecodeScratch::new(),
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
            MODE_FAST16_REP => decompress_fast16_into(payload, orig_len, dst, &mut self.fast16),
            MODE_KRAKEN => kraken_lz::decompress_into_with_scratch(payload, dst, &mut self.kraken),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lzpc_roundtrip_edge_cases() {
        let mut payloads: Vec<(&str, Vec<u8>)> = vec![
            ("empty", vec![]),
            ("tiny", b"abc".to_vec()),
            ("small", b"hello world hello world!".to_vec()),
            ("all_zeros_300k", vec![0u8; 300_000]),
            ("rle_ab_300k", b"ab".repeat(150_000)),
            ("rle_abc_300k", b"abc".repeat(100_000)),
            ("rle_7_300k", b"abcdefg".repeat(45_000)),
            ("rle_15_300k", b"0123456789abcde".repeat(20_000)),
        ];
        // Random incompressible 300 KiB
        let mut x = 0xdead_beef_cafe_babeu64;
        let rand: Vec<u8> = (0..300_000)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect();
        payloads.push(("incompressible_300k", rand));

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
    }
}
