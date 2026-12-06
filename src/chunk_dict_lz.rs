//! Option 3B: Depth-1 Chunk-Dictionary LZ + PIVCO.
//!
//! - Builds an uncompressed L1-resident chunk dictionary (default 16 KiB) by selecting
//!   representative / frequent slices from the input.
//! - Constrains ALL LZ matches to reference ONLY the dictionary — zero chained back-references!
//! - Encodes `literals` via PIVCO Bytes and `(lit_lens, match_lens, dict_offsets)` via
//!   `Pow2-Bin + PIVCO` (`IntTree`).
//! - Decode has zero loop-carried copy dependencies: every match is an independent unaligned
//!   16-byte wildcopy from L1-resident dictionary memory.

use pivco::{ByteOptions, PivcoOptions};

use crate::int_stream::{decode_u32_stream_into, encode_u32_stream_into};

const MIN_MATCH: usize = 4;
const DICT_HASH_BITS: usize = 13;
const DICT_HASH_SIZE: usize = 1 << DICT_HASH_BITS;

#[derive(Clone, Copy, Debug)]
pub struct ChunkDictOptions {
    /// Uncompressed dictionary size in bytes (e.g. 8192, 16384, 32768).
    pub dict_size: usize,
    pub byte_opts: ByteOptions,
    pub int_opts: PivcoOptions,
}

impl Default for ChunkDictOptions {
    fn default() -> Self {
        Self {
            dict_size: 16 * 1024,
            byte_opts: ByteOptions::pha(),
            int_opts: PivcoOptions::pha(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ChunkDictBreakdown {
    pub dict_bytes: usize,
    pub literals_bytes: usize,
    pub lit_len_bytes: usize,
    pub match_len_bytes: usize,
    pub dict_off_bytes: usize,
    pub num_sequences: usize,
    pub total_bytes: usize,
}

#[inline(always)]
fn hash4(v: u32) -> usize {
    (v.wrapping_mul(2_654_435_761) >> (32 - DICT_HASH_BITS)) as usize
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
fn match_len_dict(dict: &[u8], mut dpos: usize, src: &[u8], mut spos: usize, max_len: usize) -> usize {
    let mut matched = 0usize;
    while matched + 8 <= max_len {
        let diff = read_u64_le(dict, dpos) ^ read_u64_le(src, spos);
        if diff != 0 {
            return matched + (diff.trailing_zeros() as usize >> 3);
        }
        dpos += 8;
        spos += 8;
        matched += 8;
    }
    while matched < max_len && dict[dpos] == src[spos] {
        dpos += 1;
        spos += 1;
        matched += 1;
    }
    matched
}

/// Builds an uncompressed dictionary of up to `target_size` bytes by scoring 32-byte windows
/// from an evenly-spaced sample using 4-byte trigram/quadgram popularity, then packing the
/// highest-value non-duplicate slices.
fn train_chunk_dict(src: &[u8], target_size: usize) -> Vec<u8> {
    if src.is_empty() || target_size == 0 {
        return Vec::new();
    }
    if src.len() <= target_size {
        return src.to_vec();
    }

    // Score 4-byte prefixes across a ~128 KiB sample
    let sample_step = (src.len() / (128 * 1024)).max(1);
    let mut freq = vec![0u32; DICT_HASH_SIZE];
    let mut pos = 0usize;
    while pos + 4 <= src.len() {
        let h = hash4(read_u32_le(src, pos));
        freq[h] = freq[h].saturating_add(1);
        pos += sample_step;
    }

    // Evaluate candidate 64-byte slices across the input
    const SLICE_LEN: usize = 64;
    let num_cands = (src.len() / SLICE_LEN).min(4096);
    let cand_stride = (src.len() - SLICE_LEN) / num_cands.max(1);

    let mut scored: Vec<(u64, usize)> = Vec::with_capacity(num_cands);
    for i in 0..num_cands {
        let start = i * cand_stride;
        let mut score = 0u64;
        let mut j = 0usize;
        while j + 4 <= SLICE_LEN {
            let h = hash4(read_u32_le(src, start + j));
            score += u64::from(freq[h]);
            j += 4;
        }
        scored.push((score, start));
    }
    scored.sort_unstable_by(|a, b| b.0.cmp(&a.0));

    // Greedily add top-scoring slices while skipping near-duplicates (same leading 8 bytes)
    let mut dict = Vec::with_capacity(target_size);
    let mut seen_prefix = vec![false; DICT_HASH_SIZE];
    for (_, start) in scored {
        if dict.len() >= target_size {
            break;
        }
        let h = hash4(read_u32_le(src, start));
        if seen_prefix[h] {
            continue;
        }
        seen_prefix[h] = true;
        let take = SLICE_LEN.min(target_size - dict.len());
        dict.extend_from_slice(&src[start..start + take]);
    }
    // Fill any remaining space with evenly spaced slices
    if dict.len() < target_size {
        let rem_slices = ((target_size - dict.len()) / SLICE_LEN).max(1);
        let stride = (src.len().saturating_sub(SLICE_LEN)) / rem_slices.max(1);
        for i in 0..rem_slices {
            if dict.len() >= target_size {
                break;
            }
            let start = (i * stride).min(src.len().saturating_sub(SLICE_LEN));
            let take = SLICE_LEN.min(target_size - dict.len()).min(src.len() - start);
            dict.extend_from_slice(&src[start..start + take]);
        }
    }
    dict
}

/// 4-way associative hash index over the dictionary for fast longest-match lookup.
struct DictIndex {
    slots: Vec<[u16; 4]>,
}

impl DictIndex {
    fn build(dict: &[u8]) -> Self {
        let mut slots = vec![[u16::MAX; 4]; DICT_HASH_SIZE];
        if dict.len() >= 4 {
            let limit = (dict.len() - 3).min(u16::MAX as usize);
            for pos in 0..limit {
                let h = hash4(read_u32_le(dict, pos));
                let bucket = &mut slots[h];
                // Shift right so newest/most-recent slots sit in 0..4
                bucket[3] = bucket[2];
                bucket[2] = bucket[1];
                bucket[1] = bucket[0];
                bucket[0] = pos as u16;
            }
        }
        Self { slots }
    }

    #[inline(always)]
    fn best_match(&self, dict: &[u8], src: &[u8], spos: usize) -> Option<(u32, u32)> {
        if spos + MIN_MATCH > src.len() || dict.len() < MIN_MATCH {
            return None;
        }
        let target4 = read_u32_le(src, spos);
        let bucket = &self.slots[hash4(target4)];
        let mut best_len = 0usize;
        let mut best_off = 0usize;
        let rem_src = src.len() - spos;

        for &cand in bucket {
            if cand == u16::MAX {
                break;
            }
            let dpos = cand as usize;
            if read_u32_le(dict, dpos) == target4 {
                let max_len = rem_src.min(dict.len() - dpos);
                let mlen = MIN_MATCH
                    + match_len_dict(
                        dict,
                        dpos + MIN_MATCH,
                        src,
                        spos + MIN_MATCH,
                        max_len - MIN_MATCH,
                    );
                if mlen > best_len {
                    best_len = mlen;
                    best_off = dpos;
                }
            }
        }
        if best_len >= MIN_MATCH {
            Some((best_off as u32, best_len as u32))
        } else {
            None
        }
    }
}

pub fn compress_with_stats(src: &[u8], opts: ChunkDictOptions) -> (Vec<u8>, ChunkDictBreakdown) {
    let dict = train_chunk_dict(src, opts.dict_size.min(u16::MAX as usize));
    let dict_idx = DictIndex::build(&dict);

    let mut literals = Vec::with_capacity(src.len() / 2);
    let mut lit_lens = Vec::with_capacity(src.len() / 16);
    let mut match_lens = Vec::with_capacity(src.len() / 16);
    let mut dict_offs = Vec::with_capacity(src.len() / 16);

    let mut anchor = 0usize;
    let mut pos = 0usize;
    while pos + MIN_MATCH <= src.len() {
        if let Some((doff, mlen)) = dict_idx.best_match(&dict, src, pos) {
            literals.extend_from_slice(&src[anchor..pos]);
            lit_lens.push((pos - anchor) as u32);
            match_lens.push(mlen - MIN_MATCH as u32);
            dict_offs.push(doff);
            pos += mlen as usize;
            anchor = pos;
        } else {
            pos += 1;
        }
    }
    literals.extend_from_slice(&src[anchor..]);

    // Compress dictionary itself with PIVCO bytes so wire size stays small!
    let dict_comp = pivco::compress_bytes(&dict, opts.byte_opts).expect("pivco dict encode");
    let lit_comp = pivco::compress_bytes(&literals, opts.byte_opts).expect("pivco lit encode");
    let mut ll_comp = Vec::new();
    encode_u32_stream_into(&lit_lens, opts.int_opts, &mut ll_comp);
    let mut ml_comp = Vec::new();
    encode_u32_stream_into(&match_lens, opts.int_opts, &mut ml_comp);
    let mut do_comp = Vec::new();
    encode_u32_stream_into(&dict_offs, opts.int_opts, &mut do_comp);

    // Header: orig_len (u64), dict_len (u32), lit_len (u32), ll_len (u32), ml_len (u32), do_len (u32)
    let total = 28 + dict_comp.len() + lit_comp.len() + ll_comp.len() + ml_comp.len() + do_comp.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&(src.len() as u64).to_le_bytes());
    out.extend_from_slice(&(dict_comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&(lit_comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ll_comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ml_comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&(do_comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&dict_comp);
    out.extend_from_slice(&lit_comp);
    out.extend_from_slice(&ll_comp);
    out.extend_from_slice(&ml_comp);
    out.extend_from_slice(&do_comp);

    let stats = ChunkDictBreakdown {
        dict_bytes: dict_comp.len(),
        literals_bytes: lit_comp.len(),
        lit_len_bytes: ll_comp.len(),
        match_len_bytes: ml_comp.len(),
        dict_off_bytes: do_comp.len(),
        num_sequences: lit_lens.len(),
        total_bytes: out.len(),
    };
    (out, stats)
}

pub fn compress(src: &[u8], opts: ChunkDictOptions) -> Vec<u8> {
    compress_with_stats(src, opts).0
}

pub fn decompress(src: &[u8]) -> Result<Vec<u8>, String> {
    if src.len() < 28 {
        return Err("truncated chunk_dict header".into());
    }
    let orig_len = u64::from_le_bytes(src[0..8].try_into().unwrap()) as usize;
    let dict_len = u32::from_le_bytes(src[8..12].try_into().unwrap()) as usize;
    let lit_len = u32::from_le_bytes(src[12..16].try_into().unwrap()) as usize;
    let ll_len = u32::from_le_bytes(src[16..20].try_into().unwrap()) as usize;
    let ml_len = u32::from_le_bytes(src[20..24].try_into().unwrap()) as usize;
    let do_len = u32::from_le_bytes(src[24..28].try_into().unwrap()) as usize;

    let mut pos = 28;
    let dict_wire = src.get(pos..pos + dict_len).ok_or("truncated dict")?;
    pos += dict_len;
    let lit_wire = src.get(pos..pos + lit_len).ok_or("truncated lit")?;
    pos += lit_len;
    let ll_wire = src.get(pos..pos + ll_len).ok_or("truncated ll")?;
    pos += ll_len;
    let ml_wire = src.get(pos..pos + ml_len).ok_or("truncated ml")?;
    pos += ml_len;
    let do_wire = src.get(pos..pos + do_len).ok_or("truncated do")?;

    let mut dict = pivco::decompress_bytes(dict_wire).map_err(|e| format!("dict decode: {e}"))?;
    let dict_real_len = dict.len();
    dict.resize(dict_real_len + 16, 0); // 16B slack for wildcopy reads

    let literals = pivco::decompress_bytes(lit_wire).map_err(|e| format!("lit decode: {e}"))?;
    let mut lit_lens = Vec::new();
    let mut match_lens = Vec::new();
    let mut dict_offs = Vec::new();
    decode_u32_stream_into(ll_wire, &mut lit_lens)?;
    decode_u32_stream_into(ml_wire, &mut match_lens)?;
    decode_u32_stream_into(do_wire, &mut dict_offs)?;

    let nseq = lit_lens.len();
    if match_lens.len() != nseq || dict_offs.len() != nseq {
        return Err("mismatched chunk_dict sequence lengths".into());
    }

    let mut out: Vec<u8> = Vec::with_capacity(orig_len + 16);
    #[allow(clippy::uninit_vec)]
    unsafe {
        out.set_len(orig_len + 16);
    }

    let dst_ptr = out.as_mut_ptr();
    let lit_ptr = literals.as_ptr();
    let dict_ptr = dict.as_ptr();
    let mut out_pos = 0usize;
    let mut lit_pos = 0usize;

    // Zero loop-carried copy dependencies! Every match reads from L1-resident `dict`.
    for i in 0..nseq {
        let ll = lit_lens[i] as usize;
        if ll > 0 {
            if lit_pos + ll > literals.len() || out_pos + ll > orig_len {
                return Err("chunk_dict literal OOB".into());
            }
            unsafe {
                core::ptr::copy_nonoverlapping(lit_ptr.add(lit_pos), dst_ptr.add(out_pos), ll);
            }
            lit_pos += ll;
            out_pos += ll;
        }
        let ml = match_lens[i] as usize + MIN_MATCH;
        let doff = dict_offs[i] as usize;
        if doff + ml > dict_real_len || out_pos + ml > orig_len {
            return Err("chunk_dict match OOB".into());
        }
        unsafe {
            let mut s = dict_ptr.add(doff);
            let mut d = dst_ptr.add(out_pos);
            let end = d.add(ml);
            while d < end {
                core::ptr::copy_nonoverlapping(s, d, 16);
                s = s.add(16);
                d = d.add(16);
            }
        }
        out_pos += ml;
    }

    let rem_lit = literals.len() - lit_pos;
    if out_pos + rem_lit != orig_len {
        return Err("chunk_dict length mismatch".into());
    }
    if rem_lit > 0 {
        unsafe {
            core::ptr::copy_nonoverlapping(lit_ptr.add(lit_pos), dst_ptr.add(out_pos), rem_lit);
        }
    }
    out.truncate(orig_len);
    Ok(out)
}
