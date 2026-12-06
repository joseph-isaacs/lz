//! Option 2: Bitmap-Split "Wavelet LZ" (Decoupling Control Flow from Copies).
//!
//! Replaces `lit_len` with a 1-bit `is_match` bitmap (0 = literal byte, 1 = match token)
//! compressed via PIVCO's exact Raw / Sparse / 32-lane static Bernoulli rANS bitmap codec
//! (by encoding a 2-symbol `{0, 1}` stream in `pivco`, which builds a 1-node wavelet tree).
//!
//! On decode, `is_match` is materialized as an LSB-first packed bitmask and scanned 64 bits
//! at a time with `trailing_zeros()` so consecutive literal runs copy in one `memcpy`, and
//! when `min_offset >= 16` every match is a branch-light 16-byte unaligned wildcopy.

use pivco::{ByteOptions, BytePredicate, EncodedBytes, PivcoOptions};

use crate::int_stream::{decode_u32_stream_into, encode_u32_stream_into};
use crate::lz_match::{MIN_MATCH, copy_match_fast, parse_lz77};

#[derive(Clone, Copy, Debug)]
pub struct WaveletLzOptions {
    /// Minimum match offset. Use `16` to guarantee branch-light 16B wildcopies (disables RLE),
    /// or `1` to allow RLE.
    pub min_offset: usize,
    pub byte_opts: ByteOptions,
    pub int_opts: PivcoOptions,
}

impl Default for WaveletLzOptions {
    fn default() -> Self {
        Self {
            min_offset: 16,
            byte_opts: ByteOptions::pha(),
            int_opts: PivcoOptions::pha(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WaveletLzBreakdown {
    pub is_match_bytes: usize,
    pub literals_bytes: usize,
    pub match_len_bytes: usize,
    pub offset_bytes: usize,
    pub num_tokens: usize,
    pub num_matches: usize,
    pub total_bytes: usize,
}

pub fn compress_with_stats(src: &[u8], opts: WaveletLzOptions) -> (Vec<u8>, WaveletLzBreakdown) {
    let parse = parse_lz77(src, opts.min_offset);
    let nseq = parse.sequences.len();

    let mut literals = Vec::with_capacity(src.len() / 2);
    let mut is_match = Vec::with_capacity(src.len() / 2 + nseq);
    let mut match_lens = Vec::with_capacity(nseq);
    let mut offsets = Vec::with_capacity(nseq);

    for s in &parse.sequences {
        let start = s.lit_start as usize;
        let len = s.lit_len as usize;
        literals.extend_from_slice(&src[start..start + len]);
        is_match.resize(is_match.len() + len, 0u8);
        is_match.push(1u8);
        match_lens.push(s.match_len - MIN_MATCH as u32);
        offsets.push(s.offset);
    }
    literals.extend_from_slice(&src[parse.tail_lit_start..parse.tail_lit_start + parse.tail_lit_len]);
    is_match.resize(is_match.len() + parse.tail_lit_len, 0u8);

    // 2-symbol `{0, 1}` stream in PIVCO => 1-node wavelet tree using PIVCO's exact
    // Raw / Sparse / 32-lane static Bernoulli rANS bitmap codec!
    let bm_comp = pivco::compress_bytes(&is_match, opts.byte_opts).expect("pivco bitmap encode");
    let lit_comp = pivco::compress_bytes(&literals, opts.byte_opts).expect("pivco literals encode");
    let mut ml_comp = Vec::new();
    encode_u32_stream_into(&match_lens, opts.int_opts, &mut ml_comp);
    let mut of_comp = Vec::new();
    encode_u32_stream_into(&offsets, opts.int_opts, &mut of_comp);

    // Header: orig_len (u64), bm_len (u32), lit_len (u32), ml_len (u32), of_len (u32)
    let total = 24 + bm_comp.len() + lit_comp.len() + ml_comp.len() + of_comp.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&(src.len() as u64).to_le_bytes());
    out.extend_from_slice(&(bm_comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&(lit_comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ml_comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&(of_comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&bm_comp);
    out.extend_from_slice(&lit_comp);
    out.extend_from_slice(&ml_comp);
    out.extend_from_slice(&of_comp);

    let stats = WaveletLzBreakdown {
        is_match_bytes: bm_comp.len(),
        literals_bytes: lit_comp.len(),
        match_len_bytes: ml_comp.len(),
        offset_bytes: of_comp.len(),
        num_tokens: is_match.len(),
        num_matches: nseq,
        total_bytes: out.len(),
    };
    (out, stats)
}

pub fn compress(src: &[u8], opts: WaveletLzOptions) -> Vec<u8> {
    compress_with_stats(src, opts).0
}

pub fn decompress(src: &[u8]) -> Result<Vec<u8>, String> {
    if src.len() < 24 {
        return Err("truncated wavelet_lz header".into());
    }
    let orig_len = u64::from_le_bytes(src[0..8].try_into().unwrap()) as usize;
    let bm_len = u32::from_le_bytes(src[8..12].try_into().unwrap()) as usize;
    let lit_len = u32::from_le_bytes(src[12..16].try_into().unwrap()) as usize;
    let ml_len = u32::from_le_bytes(src[16..20].try_into().unwrap()) as usize;
    let of_len = u32::from_le_bytes(src[20..24].try_into().unwrap()) as usize;

    let mut pos = 24;
    let bm_wire = src.get(pos..pos + bm_len).ok_or("truncated is_match")?;
    pos += bm_len;
    let lit_wire = src.get(pos..pos + lit_len).ok_or("truncated literals")?;
    pos += lit_len;
    let ml_wire = src.get(pos..pos + ml_len).ok_or("truncated match_lens")?;
    pos += ml_len;
    let of_wire = src.get(pos..pos + of_len).ok_or("truncated offsets")?;

    // Decode packed bitmask directly via PIVCO's predicate pushdown on the 1-node tree!
    let encoded_bm = EncodedBytes::from_bytes(bm_wire).map_err(|e| format!("bm parse: {e}"))?;
    let n_tokens = encoded_bm.len();
    let packed_bm = encoded_bm
        .evaluate_predicate(BytePredicate::Eq(1))
        .map_err(|e| format!("bm decode: {e}"))?;

    let literals = pivco::decompress_bytes(lit_wire).map_err(|e| format!("lit decode: {e}"))?;
    let mut match_lens = Vec::new();
    let mut offsets = Vec::new();
    decode_u32_stream_into(ml_wire, &mut match_lens)?;
    decode_u32_stream_into(of_wire, &mut offsets)?;

    if match_lens.len() != offsets.len() {
        return Err("mismatched ml/of lengths".into());
    }

    let mut out: Vec<u8> = Vec::with_capacity(orig_len + 16);
    #[allow(clippy::uninit_vec)]
    unsafe {
        out.set_len(orig_len + 16);
    }

    let dst_ptr = out.as_mut_ptr();
    let lit_ptr = literals.as_ptr();
    let mut out_pos = 0usize;
    let mut lit_pos = 0usize;
    let mut match_idx = 0usize;

    // Scan packed bitmask 64 bits at a time using trailing_zeros() to batch literal runs!
    let mut token_pos = 0usize;
    let full_words = packed_bm.len() / 8;

    for w_idx in 0..full_words {
        let mut word =
            u64::from_le_bytes(packed_bm[w_idx * 8..(w_idx + 1) * 8].try_into().unwrap());
        let word_bits = (n_tokens - token_pos).min(64);
        let mut bit_in_word = 0usize;

        while word != 0 {
            let tz = word.trailing_zeros() as usize;
            let ll = tz - bit_in_word;
            if ll > 0 {
                if lit_pos + ll > literals.len() || out_pos + ll > orig_len {
                    return Err("literal out of bounds".into());
                }
                unsafe {
                    core::ptr::copy_nonoverlapping(lit_ptr.add(lit_pos), dst_ptr.add(out_pos), ll);
                }
                lit_pos += ll;
                out_pos += ll;
            }
            if match_idx >= match_lens.len() {
                return Err("match count exceeded".into());
            }
            let ml = match_lens[match_idx] as usize + MIN_MATCH;
            let off = offsets[match_idx] as usize;
            match_idx += 1;
            if off == 0 || off > out_pos || out_pos + ml > orig_len {
                return Err("match out of bounds".into());
            }
            unsafe {
                copy_match_fast(dst_ptr, out_pos, off, ml);
            }
            out_pos += ml;

            bit_in_word = tz + 1;
            word &= word - 1; // clear lowest set bit
        }

        let rem_zeros = word_bits - bit_in_word;
        if rem_zeros > 0 {
            if lit_pos + rem_zeros > literals.len() || out_pos + rem_zeros > orig_len {
                return Err("trailing word literal out of bounds".into());
            }
            unsafe {
                core::ptr::copy_nonoverlapping(
                    lit_ptr.add(lit_pos),
                    dst_ptr.add(out_pos),
                    rem_zeros,
                );
            }
            lit_pos += rem_zeros;
            out_pos += rem_zeros;
        }
        token_pos += word_bits;
    }

    // Handle remaining < 64 tokens
    if token_pos < n_tokens {
        let mut tail_word = 0u64;
        for (i, &b) in packed_bm[full_words * 8..].iter().enumerate() {
            tail_word |= u64::from(b) << (i * 8);
        }
        let word_bits = n_tokens - token_pos;
        let mut bit_in_word = 0usize;
        while tail_word != 0 {
            let tz = tail_word.trailing_zeros() as usize;
            let ll = tz - bit_in_word;
            if ll > 0 {
                if lit_pos + ll > literals.len() || out_pos + ll > orig_len {
                    return Err("tail literal out of bounds".into());
                }
                unsafe {
                    core::ptr::copy_nonoverlapping(lit_ptr.add(lit_pos), dst_ptr.add(out_pos), ll);
                }
                lit_pos += ll;
                out_pos += ll;
            }
            if match_idx >= match_lens.len() {
                return Err("tail match count exceeded".into());
            }
            let ml = match_lens[match_idx] as usize + MIN_MATCH;
            let off = offsets[match_idx] as usize;
            match_idx += 1;
            if off == 0 || off > out_pos || out_pos + ml > orig_len {
                return Err("tail match out of bounds".into());
            }
            unsafe {
                copy_match_fast(dst_ptr, out_pos, off, ml);
            }
            out_pos += ml;
            bit_in_word = tz + 1;
            tail_word &= tail_word - 1;
        }
        let rem_zeros = word_bits - bit_in_word;
        if rem_zeros > 0 {
            if lit_pos + rem_zeros > literals.len() || out_pos + rem_zeros > orig_len {
                return Err("final literal out of bounds".into());
            }
            unsafe {
                core::ptr::copy_nonoverlapping(
                    lit_ptr.add(lit_pos),
                    dst_ptr.add(out_pos),
                    rem_zeros,
                );
            }
            lit_pos += rem_zeros;
            out_pos += rem_zeros;
        }
    }

    if out_pos != orig_len || lit_pos != literals.len() || match_idx != match_lens.len() {
        return Err(format!(
            "wavelet_lz length mismatch: out={out_pos}/{orig_len}, lit={lit_pos}/{}, match={match_idx}/{}",
            literals.len(),
            match_lens.len()
        ));
    }
    out.truncate(orig_len);
    Ok(out)
}
