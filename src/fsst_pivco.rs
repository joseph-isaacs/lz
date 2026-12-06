//! Option 3A: FSST-style 255-symbol static dictionary (<= 8 bytes/symbol) + PIVCO Bytes.
//!
//! - Trains a 255-entry symbol table (1..=8 byte substrings) on a sample using iterative
//!   greedy gain maximization (FSST-style).
//! - Encodes input into a `u8` stream of symbol codes (`0..=254` = dict symbol, `255` = escape)
//!   plus a small `escaped_literals` stream.
//! - Compresses `codes` with `pivco::compress_bytes` (exploiting the heavy skew of symbol IDs).
//! - Decodes `codes` via PIVCO SIMD, then expands each symbol with a single unaligned 8-byte
//!   store from an L1-resident 2 KiB table — zero loop-carried copy dependencies!

use std::collections::HashMap;

use pivco::ByteOptions;

const MAX_DICT_SYMS: usize = 255;
const ESCAPE_CODE: u8 = 255;
const MAX_SYM_LEN: usize = 8;
const SAMPLE_TARGET: usize = 32 * 1024;
const TRAIN_ROUNDS: usize = 5;

#[derive(Clone, Copy, Debug)]
pub struct FsstPivcoOptions {
    pub byte_opts: ByteOptions,
}

impl Default for FsstPivcoOptions {
    fn default() -> Self {
        Self {
            byte_opts: ByteOptions::pha(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FsstPivcoBreakdown {
    pub dict_bytes: usize,
    pub codes_bytes: usize,
    pub escaped_bytes: usize,
    pub num_codes: usize,
    pub num_escaped: usize,
    pub total_bytes: usize,
}

/// L1-resident decode table: 256 × 8 bytes = 2 KiB + 256 bytes lengths.
#[derive(Clone)]
struct SymbolTable {
    /// Each symbol packed little-endian into a `u64` (unused high bytes = 0).
    words: [u64; 256],
    /// Length of each symbol (`1..=8`, or `0` for unused/escape).
    lens: [u8; 256],
    count: usize,
}

impl SymbolTable {
    fn empty() -> Self {
        Self {
            words: [0; 256],
            lens: [0; 256],
            count: 0,
        }
    }

    fn from_symbols(syms: &[(u64, u8)]) -> Self {
        let mut t = Self::empty();
        let n = syms.len().min(MAX_DICT_SYMS);
        for (i, &(w, l)) in syms.iter().take(n).enumerate() {
            t.words[i] = w;
            t.lens[i] = l;
        }
        t.count = n;
        t
    }

    fn serialize_into(&self, out: &mut Vec<u8>) {
        out.push(self.count as u8);
        for i in 0..self.count {
            let l = self.lens[i];
            out.push(l);
            let bytes = self.words[i].to_le_bytes();
            out.extend_from_slice(&bytes[..l as usize]);
        }
    }

    fn deserialize(src: &[u8]) -> Result<(Self, usize), String> {
        if src.is_empty() {
            return Err("truncated fsst dict".into());
        }
        let count = src[0] as usize;
        if count > MAX_DICT_SYMS {
            return Err("invalid fsst dict count".into());
        }
        let mut t = Self::empty();
        t.count = count;
        let mut pos = 1usize;
        for i in 0..count {
            let l = *src.get(pos).ok_or("truncated sym len")?;
            pos += 1;
            if l == 0 || l as usize > MAX_SYM_LEN {
                return Err("invalid sym len".into());
            }
            let slice = src
                .get(pos..pos + l as usize)
                .ok_or("truncated sym bytes")?;
            pos += l as usize;
            let mut buf = [0u8; 8];
            buf[..l as usize].copy_from_slice(slice);
            t.words[i] = u64::from_le_bytes(buf);
            t.lens[i] = l;
        }
        Ok((t, pos))
    }
}

/// Fast encoder index over a `SymbolTable`:
/// - `first_byte[b]` gives a small range into `entries` sorted by descending length for longest-match.
/// - `single_byte[b]` gives direct O(1) code for 1-byte symbols (or `ESCAPE_CODE`).
struct EncoderIndex {
    single_byte: [u8; 256],
    /// Indexed by first 2 bytes `(b0, b1)` -> index into `long_syms` (sorted longest-first).
    /// Using a flat 256-bucket list indexed by `b0` is tiny (~2 KiB) and L1-resident.
    by_first_byte: [Vec<(u64, u64, u8, u8)>; 256], // (word, mask, len, code)
}

impl EncoderIndex {
    fn build(table: &SymbolTable) -> Self {
        let mut single_byte = [ESCAPE_CODE; 256];
        let mut by_first_byte: [Vec<(u64, u64, u8, u8)>; 256] =
            core::array::from_fn(|_| Vec::new());

        for code in 0..table.count {
            let l = table.lens[code];
            let w = table.words[code];
            let b0 = (w & 0xFF) as usize;
            if l == 1 {
                single_byte[b0] = code as u8;
            } else if l >= 2 {
                let mask = if l == 8 { u64::MAX } else { (1u64 << (l * 8)) - 1 };
                by_first_byte[b0].push((w, mask, l, code as u8));
            }
        }
        // Sort each bucket longest-first so first match is longest match
        for bucket in &mut by_first_byte {
            bucket.sort_unstable_by(|a, b| b.2.cmp(&a.2));
        }
        Self {
            single_byte,
            by_first_byte,
        }
    }

    #[inline(always)]
    fn find_longest(&self, src: &[u8], pos: usize) -> (u8, usize) {
        let rem = src.len() - pos;
        let b0 = src[pos];
        let bucket = &self.by_first_byte[b0 as usize];
        if !bucket.is_empty() && rem >= 2 {
            let word = if rem >= 8 {
                u64::from_le_bytes(src[pos..pos + 8].try_into().unwrap())
            } else {
                let mut buf = [0u8; 8];
                buf[..rem].copy_from_slice(&src[pos..]);
                u64::from_le_bytes(buf)
            };
            for &(sym_w, mask, l, code) in bucket {
                if (l as usize) <= rem && (word & mask) == sym_w {
                    return (code, l as usize);
                }
            }
        }
        let c1 = self.single_byte[b0 as usize];
        (c1, 1)
    }
}

fn build_sample(src: &[u8]) -> Vec<u8> {
    if src.len() <= SAMPLE_TARGET {
        return src.to_vec();
    }
    let num_slices = 64usize;
    let slice_len = SAMPLE_TARGET / num_slices;
    let stride = (src.len() - slice_len) / (num_slices - 1);
    let mut sample = Vec::with_capacity(SAMPLE_TARGET);
    for i in 0..num_slices {
        let start = i * stride;
        sample.extend_from_slice(&src[start..start + slice_len]);
    }
    sample
}

fn concat_sym(w1: u64, l1: u8, w2: u64, l2: u8) -> (u64, u8) {
    let combined = w1 | (w2 << (u32::from(l1) * 8));
    (combined, l1 + l2)
}

/// FSST-style iterative symbol table trainer.
fn train_table(src: &[u8]) -> SymbolTable {
    if src.is_empty() {
        return SymbolTable::empty();
    }
    let sample = build_sample(src);

    // Initialize with all distinct 1-byte symbols present in sample (up to 255)
    let mut byte_counts = [0u32; 256];
    for &b in &sample {
        byte_counts[b as usize] += 1;
    }
    let mut init_bytes: Vec<(u32, u8)> = byte_counts
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c > 0)
        .map(|(b, &c)| (c, b as u8))
        .collect();
    init_bytes.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let init_syms: Vec<(u64, u8)> = init_bytes
        .into_iter()
        .take(MAX_DICT_SYMS)
        .map(|(_, b)| (u64::from(b), 1u8))
        .collect();
    let mut table = SymbolTable::from_symbols(&init_syms);

    let mut count1 = [0u32; 256];
    let mut count2: HashMap<(u8, u8), u32> = HashMap::with_capacity(4096);

    for _round in 0..TRAIN_ROUNDS {
        let idx = EncoderIndex::build(&table);
        count1.fill(0);
        count2.clear();

        let mut pos = 0usize;
        let mut prev_code: Option<u8> = None;

        while pos < sample.len() {
            let (code, step) = idx.find_longest(&sample, pos);
            if code != ESCAPE_CODE {
                count1[code as usize] += 1;
                if let Some(p) = prev_code {
                    let l1 = table.lens[p as usize];
                    let l2 = table.lens[code as usize];
                    if (l1 as usize) + (l2 as usize) <= MAX_SYM_LEN {
                        *count2.entry((p, code)).or_insert(0) += 1;
                    }
                }
                prev_code = Some(code);
            } else {
                prev_code = None;
            }
            pos += step;
        }

        // Gather candidates: existing symbols + merged pairs + frequent single bytes
        let mut cands: HashMap<(u64, u8), u64> = HashMap::with_capacity(1024);

        // Existing symbols
        for c in 0..table.count {
            let cnt = u64::from(count1[c]);
            if cnt > 0 {
                let gain = cnt * u64::from(table.lens[c]);
                let key = (table.words[c], table.lens[c]);
                cands
                    .entry(key)
                    .and_modify(|g| *g = (*g).max(gain))
                    .or_insert(gain);
            }
        }
        // Merged pairs
        for (&(c1, c2), &cnt) in &count2 {
            if cnt >= 2 {
                let (w, l) = concat_sym(
                    table.words[c1 as usize],
                    table.lens[c1 as usize],
                    table.words[c2 as usize],
                    table.lens[c2 as usize],
                );
                let gain = u64::from(cnt) * u64::from(l);
                cands
                    .entry((w, l))
                    .and_modify(|g| *g = (*g).max(gain))
                    .or_insert(gain);
            }
        }
        // Always allow high-frequency 1-byte symbols to compete so escapes stay rare
        for (b, &cnt) in byte_counts.iter().enumerate() {
            if cnt > 0 {
                let key = (b as u64, 1u8);
                cands.entry(key).or_insert(u64::from(cnt));
            }
        }

        let mut ranked: Vec<((u64, u8), u64)> = cands.into_iter().collect();
        ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        let next_syms: Vec<(u64, u8)> = ranked
            .into_iter()
            .take(MAX_DICT_SYMS)
            .map(|(k, _)| k)
            .collect();
        table = SymbolTable::from_symbols(&next_syms);
    }

    table
}

pub fn compress_with_stats(src: &[u8], opts: FsstPivcoOptions) -> (Vec<u8>, FsstPivcoBreakdown) {
    let table = train_table(src);
    let idx = EncoderIndex::build(&table);

    let mut codes = Vec::with_capacity(src.len() / 2);
    let mut escaped = Vec::new();

    let mut pos = 0usize;
    while pos < src.len() {
        let (code, step) = idx.find_longest(src, pos);
        codes.push(code);
        if code == ESCAPE_CODE {
            escaped.push(src[pos]);
        }
        pos += step;
    }

    let mut dict_wire = Vec::new();
    table.serialize_into(&mut dict_wire);

    let codes_comp = pivco::compress_bytes(&codes, opts.byte_opts).expect("pivco codes encode");
    let escaped_comp = if escaped.is_empty() {
        Vec::new()
    } else {
        pivco::compress_bytes(&escaped, opts.byte_opts).expect("pivco escaped encode")
    };

    // Header: orig_len (u64), dict_len (u32), codes_len (u32), escaped_len (u32)
    let total = 20 + dict_wire.len() + codes_comp.len() + escaped_comp.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&(src.len() as u64).to_le_bytes());
    out.extend_from_slice(&(dict_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(codes_comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&(escaped_comp.len() as u32).to_le_bytes());
    out.extend_from_slice(&dict_wire);
    out.extend_from_slice(&codes_comp);
    out.extend_from_slice(&escaped_comp);

    let stats = FsstPivcoBreakdown {
        dict_bytes: dict_wire.len(),
        codes_bytes: codes_comp.len(),
        escaped_bytes: escaped_comp.len(),
        num_codes: codes.len(),
        num_escaped: escaped.len(),
        total_bytes: out.len(),
    };
    (out, stats)
}

pub fn compress(src: &[u8], opts: FsstPivcoOptions) -> Vec<u8> {
    compress_with_stats(src, opts).0
}

pub fn decompress(src: &[u8]) -> Result<Vec<u8>, String> {
    if src.len() < 20 {
        return Err("truncated fsst_pivco header".into());
    }
    let orig_len = u64::from_le_bytes(src[0..8].try_into().unwrap()) as usize;
    let dict_len = u32::from_le_bytes(src[8..12].try_into().unwrap()) as usize;
    let codes_len = u32::from_le_bytes(src[12..16].try_into().unwrap()) as usize;
    let escaped_len = u32::from_le_bytes(src[16..20].try_into().unwrap()) as usize;

    let mut pos = 20;
    let dict_wire = src.get(pos..pos + dict_len).ok_or("truncated dict")?;
    pos += dict_len;
    let codes_wire = src.get(pos..pos + codes_len).ok_or("truncated codes")?;
    pos += codes_len;
    let escaped_wire = src
        .get(pos..pos + escaped_len)
        .ok_or("truncated escaped")?;

    let (table, consumed) = SymbolTable::deserialize(dict_wire)?;
    if consumed != dict_len {
        return Err("dict length mismatch".into());
    }

    let codes = pivco::decompress_bytes(codes_wire).map_err(|e| format!("codes decode: {e}"))?;
    let escaped = if escaped_len == 0 {
        Vec::new()
    } else {
        pivco::decompress_bytes(escaped_wire).map_err(|e| format!("escaped decode: {e}"))?
    };

    // Allocate +8 bytes slack so every symbol expands via a single unaligned u64 store!
    let mut out: Vec<u8> = Vec::with_capacity(orig_len + 8);
    #[allow(clippy::uninit_vec)]
    unsafe {
        out.set_len(orig_len + 8);
    }

    let dst_ptr = out.as_mut_ptr();
    let mut out_pos = 0usize;
    let mut esc_pos = 0usize;

    if escaped.is_empty() {
        // Fast path: zero escapes, completely branchless unaligned 8-byte stores!
        for &c in &codes {
            let idx = c as usize;
            let len = table.lens[idx] as usize;
            if out_pos + len > orig_len {
                return Err("fsst_pivco output overflow".into());
            }
            unsafe {
                dst_ptr
                    .add(out_pos)
                    .cast::<u64>()
                    .write_unaligned(table.words[idx].to_le());
            }
            out_pos += len;
        }
    } else {
        for &c in &codes {
            if c == ESCAPE_CODE {
                if esc_pos >= escaped.len() || out_pos >= orig_len {
                    return Err("fsst_pivco escape overflow".into());
                }
                unsafe {
                    *dst_ptr.add(out_pos) = escaped[esc_pos];
                }
                esc_pos += 1;
                out_pos += 1;
            } else {
                let idx = c as usize;
                let len = table.lens[idx] as usize;
                if out_pos + len > orig_len {
                    return Err("fsst_pivco output overflow".into());
                }
                unsafe {
                    dst_ptr
                        .add(out_pos)
                        .cast::<u64>()
                        .write_unaligned(table.words[idx].to_le());
                }
                out_pos += len;
            }
        }
    }

    if out_pos != orig_len || esc_pos != escaped.len() {
        return Err(format!(
            "fsst_pivco length mismatch: out={out_pos}/{orig_len}, esc={esc_pos}/{}",
            escaped.len()
        ));
    }
    out.truncate(orig_len);
    Ok(out)
}
