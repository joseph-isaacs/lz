//! Option 1 (Baseline): Zstd-style 4-stream LZ77 + PIVCO entropy backend.
//!
//! Encodes:
//! - `literals` via `pivco::compress_bytes`
//! - `lit_lengths`, `match_lengths` (`ml - 4`), `offsets` via `Pow2-Bin + PIVCO` (`IntTree`).

use pivco::{ByteOptions, PivcoOptions};

use crate::int_stream::{decode_u32_stream_into, encode_u32_stream_into};
use crate::lz_match::{MIN_MATCH, copy_match_fast, parse_lz77};

#[derive(Clone, Copy, Debug)]
pub struct SeqLzOptions {
    pub min_offset: usize,
    pub byte_opts: ByteOptions,
    pub int_opts: PivcoOptions,
}

impl Default for SeqLzOptions {
    fn default() -> Self {
        Self {
            min_offset: 1,
            byte_opts: ByteOptions::pha(),
            int_opts: PivcoOptions::pha(),
        }
    }
}

/// Breakdown of compressed byte sizes across the 4 streams (useful for research analysis).
#[derive(Clone, Copy, Debug, Default)]
pub struct SeqLzBreakdown {
    pub literals_bytes: usize,
    pub lit_len_bytes: usize,
    pub match_len_bytes: usize,
    pub offset_bytes: usize,
    pub num_sequences: usize,
    pub total_bytes: usize,
}

pub fn compress_with_stats(src: &[u8], opts: SeqLzOptions) -> (Vec<u8>, SeqLzBreakdown) {
    let parse = parse_lz77(src, opts.min_offset);
    let nseq = parse.sequences.len();

    let mut literals = Vec::with_capacity(src.len() / 2);
    let mut lit_lens = Vec::with_capacity(nseq);
    let mut match_lens = Vec::with_capacity(nseq);
    let mut offsets = Vec::with_capacity(nseq);

    for s in &parse.sequences {
        let start = s.lit_start as usize;
        let len = s.lit_len as usize;
        literals.extend_from_slice(&src[start..start + len]);
        lit_lens.push(s.lit_len);
        match_lens.push(s.match_len - MIN_MATCH as u32);
        offsets.push(s.offset);
    }
    literals.extend_from_slice(&src[parse.tail_lit_start..parse.tail_lit_start + parse.tail_lit_len]);

    let lit_comp = pivco::compress_bytes(&literals, opts.byte_opts).expect("pivco literals encode");
    let mut ll_comp = Vec::new();
    encode_u32_stream_into(&lit_lens, opts.int_opts, &mut ll_comp);
    let mut ml_comp = Vec::new();
    encode_u32_stream_into(&match_lens, opts.int_opts, &mut ml_comp);
    let mut of_comp = Vec::new();
    encode_u32_stream_into(&offsets, opts.int_opts, &mut of_comp);

    // Header: orig_len (u64), lit_len (u32), ll_len (u32), ml_len (u32), of_len (u32)
    let total = 24 + lit_comp.len() + ll_comp.len() + ml_comp.len() + of_comp.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&(src.len() as u64).to_le_bytes());
    out.extend_from_slice(&(lit_comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ll_comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ml_comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&(of_comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&lit_comp);
    out.extend_from_slice(&ll_comp);
    out.extend_from_slice(&ml_comp);
    out.extend_from_slice(&of_comp);

    let stats = SeqLzBreakdown {
        literals_bytes: lit_comp.len(),
        lit_len_bytes: ll_comp.len(),
        match_len_bytes: ml_comp.len(),
        offset_bytes: of_comp.len(),
        num_sequences: nseq,
        total_bytes: out.len(),
    };
    (out, stats)
}

pub fn compress(src: &[u8], opts: SeqLzOptions) -> Vec<u8> {
    compress_with_stats(src, opts).0
}

pub fn decompress(src: &[u8]) -> Result<Vec<u8>, String> {
    if src.len() < 24 {
        return Err("truncated seq_lz header".into());
    }
    let orig_len = u64::from_le_bytes(src[0..8].try_into().unwrap()) as usize;
    let lit_len = u32::from_le_bytes(src[8..12].try_into().unwrap()) as usize;
    let ll_len = u32::from_le_bytes(src[12..16].try_into().unwrap()) as usize;
    let ml_len = u32::from_le_bytes(src[16..20].try_into().unwrap()) as usize;
    let of_len = u32::from_le_bytes(src[20..24].try_into().unwrap()) as usize;

    let mut pos = 24;
    let lit_wire = src.get(pos..pos + lit_len).ok_or("truncated literals")?;
    pos += lit_len;
    let ll_wire = src.get(pos..pos + ll_len).ok_or("truncated lit_lens")?;
    pos += ll_len;
    let ml_wire = src.get(pos..pos + ml_len).ok_or("truncated match_lens")?;
    pos += ml_len;
    let of_wire = src.get(pos..pos + of_len).ok_or("truncated offsets")?;

    let literals = pivco::decompress_bytes(lit_wire).map_err(|e| format!("lit decode: {e}"))?;
    let mut lit_lens = Vec::new();
    let mut match_lens = Vec::new();
    let mut offsets = Vec::new();
    decode_u32_stream_into(ll_wire, &mut lit_lens)?;
    decode_u32_stream_into(ml_wire, &mut match_lens)?;
    decode_u32_stream_into(of_wire, &mut offsets)?;

    let nseq = lit_lens.len();
    if match_lens.len() != nseq || offsets.len() != nseq {
        return Err("mismatched sequence stream lengths".into());
    }

    // Allocate +16 bytes slack for branch-light 16B wildcopies
    let mut out: Vec<u8> = Vec::with_capacity(orig_len + 16);
    #[allow(clippy::uninit_vec)]
    unsafe {
        out.set_len(orig_len + 16);
    }

    let mut out_pos = 0usize;
    let mut lit_pos = 0usize;
    let dst_ptr = out.as_mut_ptr();
    let lit_ptr = literals.as_ptr();

    for i in 0..nseq {
        let ll = lit_lens[i] as usize;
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
        let ml = match_lens[i] as usize + MIN_MATCH;
        let off = offsets[i] as usize;
        if off == 0 || off > out_pos || out_pos + ml > orig_len {
            return Err("match out of bounds".into());
        }
        unsafe {
            copy_match_fast(dst_ptr, out_pos, off, ml);
        }
        out_pos += ml;
    }

    let rem_lit = literals.len() - lit_pos;
    if out_pos + rem_lit != orig_len {
        return Err("decoded length mismatch".into());
    }
    if rem_lit > 0 {
        unsafe {
            core::ptr::copy_nonoverlapping(lit_ptr.add(lit_pos), dst_ptr.add(out_pos), rem_lit);
        }
    }
    out.truncate(orig_len);
    Ok(out)
}
