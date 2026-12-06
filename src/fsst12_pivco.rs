//! Step 4: OptFSST12 + PIVCO — 12-bit 4,096-symbol Depth-1 Dictionary + DP Segmentation + PIVCO.
//!
//! Combines:
//! - **FSST12**: up to 4,096 symbols (`1..=8` bytes), with all 256 single bytes always present
//!   (zero escape byte, zero escape branches!).
//! - **OptFSST12 DP Segmentation**: dynamic-programming optimal parse minimizing symbol count
//!   over 1 KiB windows instead of greedy longest-match.
//! - **Frequency-Sorted IDs + 50-Symbol Log-Bucket PIVCO**: sorts symbols by descending
//!   frequency so hot symbols get tiny IDs, then compresses the `u16` ID stream with 100% SIMD
//!   `PIVCO-PH` + 4×-unrolled `u64` raw-bit unpack.
//! - **Branchless Zero-Chaining Expansion**: every symbol expands via a single unaligned `u64`
//!   store from an L1-resident 32 KiB table — zero loop-carried copy dependencies!

use std::collections::HashMap;

use pivco::ByteOptions;

use crate::kraken_lz::{BitWriter, decode_vals_log_bucket, encode_off_bucket};

const MAX_SYMS: usize = 4096;
const MAX_SYM_LEN: usize = 8;
const SAMPLE_TARGET: usize = 64 * 1024;
const TRAIN_ROUNDS: usize = 4;

struct Table12 {
    words: Vec<u64>,
    lens: Vec<u8>,
}

impl Table12 {
    fn from_symbols(syms: &[(u64, u8)]) -> Self {
        let n = syms.len().min(MAX_SYMS);
        let mut words = Vec::with_capacity(n);
        let mut lens = Vec::with_capacity(n);
        for &(w, l) in syms.iter().take(n) {
            words.push(w);
            lens.push(l);
        }
        Self { words, lens }
    }

    fn serialize_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.words.len() as u16).to_le_bytes());
        for i in 0..self.words.len() {
            let l = self.lens[i];
            out.push(l);
            let bytes = self.words[i].to_le_bytes();
            out.extend_from_slice(&bytes[..l as usize]);
        }
    }

    fn deserialize(src: &[u8]) -> Result<(Self, usize), String> {
        if src.len() < 2 {
            return Err("truncated fsst12 dict".into());
        }
        let count = u16::from_le_bytes(src[0..2].try_into().unwrap()) as usize;
        if count > MAX_SYMS {
            return Err("invalid fsst12 dict count".into());
        }
        let mut words = Vec::with_capacity(count);
        let mut lens = Vec::with_capacity(count);
        let mut pos = 2usize;
        for _ in 0..count {
            let l = *src.get(pos).ok_or("truncated fsst12 sym len")?;
            pos += 1;
            if l == 0 || l as usize > MAX_SYM_LEN {
                return Err("invalid fsst12 sym len".into());
            }
            let slice = src
                .get(pos..pos + l as usize)
                .ok_or("truncated fsst12 sym bytes")?;
            pos += l as usize;
            let mut buf = [0u8; 8];
            buf[..l as usize].copy_from_slice(slice);
            words.push(u64::from_le_bytes(buf));
            lens.push(l);
        }
        Ok((Self { words, lens }, pos))
    }
}

/// Fast 2-byte-prefix indexed encoder for 4,096 symbols (`65,536` tiny buckets).
struct Index12 {
    single_byte: [u16; 256],
    /// Flat CSR over 2-byte prefix `(b0 | b1 << 8)` -> `(word, mask, len, code)` sorted longest-first.
    offsets: Vec<u32>,
    entries: Vec<(u64, u64, u8, u16)>,
}

impl Index12 {
    fn build(table: &Table12) -> Self {
        let mut single_byte = [0u16; 256];
        let mut buckets: Vec<Vec<(u64, u64, u8, u16)>> = vec![Vec::new(); 65_536];

        for (code, (&w, &l)) in table.words.iter().zip(table.lens.iter()).enumerate() {
            if l == 1 {
                single_byte[(w & 0xFF) as usize] = code as u16;
            } else if l >= 2 {
                let p2 = (w & 0xFFFF) as usize;
                let mask = if l == 8 { u64::MAX } else { (1u64 << (l * 8)) - 1 };
                buckets[p2].push((w, mask, l, code as u16));
            }
        }

        let mut offsets = Vec::with_capacity(65_537);
        let mut entries = Vec::with_capacity(table.words.len());
        for b in &mut buckets {
            b.sort_unstable_by(|a, b| b.2.cmp(&a.2));
            offsets.push(entries.len() as u32);
            entries.extend_from_slice(b);
        }
        offsets.push(entries.len() as u32);

        Self {
            single_byte,
            offsets,
            entries,
        }
    }

    #[inline(always)]
    fn find_longest(&self, src: &[u8], pos: usize) -> (u16, usize) {
        let rem = src.len() - pos;
        if rem >= 2 {
            let p2 = usize::from(src[pos]) | (usize::from(src[pos + 1]) << 8);
            let s = self.offsets[p2] as usize;
            let e = self.offsets[p2 + 1] as usize;
            if s < e {
                let word = if rem >= 8 {
                    u64::from_le_bytes(src[pos..pos + 8].try_into().unwrap())
                } else {
                    let mut buf = [0u8; 8];
                    buf[..rem].copy_from_slice(&src[pos..]);
                    u64::from_le_bytes(buf)
                };
                for &(sw, mask, l, code) in &self.entries[s..e] {
                    if (l as usize) <= rem && (word & mask) == sw {
                        return (code, l as usize);
                    }
                }
            }
        }
        (self.single_byte[src[pos] as usize], 1)
    }

    /// Collects all matching symbols at `pos` for DP optimal segmentation.
    #[inline(always)]
    fn all_matches(&self, src: &[u8], pos: usize, out: &mut Vec<(u16, usize)>) {
        out.clear();
        out.push((self.single_byte[src[pos] as usize], 1));
        let rem = src.len() - pos;
        if rem >= 2 {
            let p2 = usize::from(src[pos]) | (usize::from(src[pos + 1]) << 8);
            let s = self.offsets[p2] as usize;
            let e = self.offsets[p2 + 1] as usize;
            if s < e {
                let word = if rem >= 8 {
                    u64::from_le_bytes(src[pos..pos + 8].try_into().unwrap())
                } else {
                    let mut buf = [0u8; 8];
                    buf[..rem].copy_from_slice(&src[pos..]);
                    u64::from_le_bytes(buf)
                };
                for &(sw, mask, l, code) in &self.entries[s..e] {
                    if (l as usize) <= rem && (word & mask) == sw {
                        out.push((code, l as usize));
                    }
                }
            }
        }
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

fn train_table12(src: &[u8]) -> Table12 {
    let sample = build_sample(src);
    // Start with all 256 single-byte symbols permanently present
    let mut init_syms: Vec<(u64, u8)> = (0..256).map(|b| (b as u64, 1u8)).collect();
    let mut table = Table12::from_symbols(&init_syms);

    let mut count1 = vec![0u32; MAX_SYMS];
    let mut count2: HashMap<(u16, u16), u32> = HashMap::with_capacity(16_384);

    for _round in 0..TRAIN_ROUNDS {
        let idx = Index12::build(&table);
        count1.fill(0);
        count2.clear();

        let mut pos = 0usize;
        let mut prev: Option<u16> = None;
        while pos < sample.len() {
            let (code, step) = idx.find_longest(&sample, pos);
            count1[code as usize] += 1;
            if let Some(p) = prev {
                let l1 = table.lens[p as usize];
                let l2 = table.lens[code as usize];
                if (l1 as usize) + (l2 as usize) <= MAX_SYM_LEN {
                    *count2.entry((p, code)).or_insert(0) += 1;
                }
            }
            prev = Some(code);
            pos += step;
        }

        let mut cands: HashMap<(u64, u8), u64> = HashMap::with_capacity(8192);
        for c in 0..table.words.len() {
            if table.lens[c] >= 2 && count1[c] > 0 {
                let gain = u64::from(count1[c]) * u64::from(table.lens[c]);
                let key = (table.words[c], table.lens[c]);
                cands
                    .entry(key)
                    .and_modify(|g| *g = (*g).max(gain))
                    .or_insert(gain);
            }
        }
        for (&(c1, c2), &cnt) in &count2 {
            if cnt >= 2 {
                let l1 = table.lens[c1 as usize];
                let l2 = table.lens[c2 as usize];
                let w = table.words[c1 as usize]
                    | (table.words[c2 as usize] << (u32::from(l1) * 8));
                let l = l1 + l2;
                let gain = u64::from(cnt) * u64::from(l);
                cands
                    .entry((w, l))
                    .and_modify(|g| *g = (*g).max(gain))
                    .or_insert(gain);
            }
        }

        let mut ranked: Vec<((u64, u8), u64)> = cands.into_iter().collect();
        ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1));

        init_syms.clear();
        for b in 0..256 {
            init_syms.push((b as u64, 1u8));
        }
        for (k, _) in ranked.into_iter().take(MAX_SYMS - 256) {
            init_syms.push(k);
        }
        table = Table12::from_symbols(&init_syms);
    }

    // Final frequency-sort pass so hot symbols get IDs `0..255` (tiny log-bucket costs!)
    let idx = Index12::build(&table);
    count1.fill(0);
    let mut pos = 0usize;
    while pos < sample.len() {
        let (code, step) = idx.find_longest(&sample, pos);
        count1[code as usize] += 1;
        pos += step;
    }
    let mut final_syms: Vec<(u32, u64, u8)> = (0..table.words.len())
        .map(|i| (count1[i], table.words[i], table.lens[i]))
        .collect();
    final_syms.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let sorted: Vec<(u64, u8)> = final_syms.into_iter().map(|(_, w, l)| (w, l)).collect();
    Table12::from_symbols(&sorted)
}

/// DP optimal segmentation (OptFSST12) over 1 KiB windows, minimizing symbol bit cost.
fn encode_dp(src: &[u8], idx: &Index12) -> Vec<u16> {
    const WIN: usize = 1024;
    let mut codes = Vec::with_capacity(src.len() / 3);
    let mut dp_cost = vec![u32::MAX; WIN + MAX_SYM_LEN + 1];
    let mut dp_prev = vec![0u16; WIN + MAX_SYM_LEN + 1];
    let mut dp_code = vec![0u16; WIN + MAX_SYM_LEN + 1];
    let mut cands = Vec::with_capacity(16);

    let mut start = 0usize;
    while start < src.len() {
        let win_len = (src.len() - start).min(WIN);
        for c in &mut dp_cost[..=win_len] {
            *c = u32::MAX;
        }
        dp_cost[0] = 0;

        for rel in 0..win_len {
            let base = dp_cost[rel];
            if base == u32::MAX {
                continue;
            }
            idx.all_matches(src, start + rel, &mut cands);
            for &(code, l) in &cands {
                let dst = rel + l;
                if dst > win_len {
                    continue;
                }
                // Approximate bit cost of `code` in frequency-sorted log-bucket order
                let (_, eb, _) = encode_off_bucket(u32::from(code));
                let cost = base + 5 + u32::from(eb);
                if cost < dp_cost[dst] {
                    dp_cost[dst] = cost;
                    dp_prev[dst] = rel as u16;
                    dp_code[dst] = code;
                }
            }
        }

        let mut path = Vec::new();
        let mut cur = win_len;
        while cur > 0 {
            path.push(dp_code[cur]);
            cur = dp_prev[cur] as usize;
        }
        path.reverse();
        codes.extend_from_slice(&path);
        start += win_len;
    }

    codes
}

pub fn compress(src: &[u8]) -> Vec<u8> {
    if src.is_empty() {
        let mut out = Vec::with_capacity(8);
        out.extend_from_slice(&0u64.to_le_bytes());
        return out;
    }

    let table = train_table12(src);
    let idx = Index12::build(&table);
    let codes = encode_dp(src, &idx);

    let mut dict_wire = Vec::new();
    table.serialize_into(&mut dict_wire);

    let mut buckets = Vec::with_capacity(codes.len());
    let mut bw = BitWriter::with_capacity(codes.len());
    for &c in &codes {
        let (b, eb, raw) = encode_off_bucket(u32::from(c));
        buckets.push(b);
        bw.write(raw, eb);
    }

    let b_wire = pivco::compress_bytes(&buckets, ByteOptions::ph()).expect("pivco fsst12 buckets");
    let raw_wire = bw.finish();

    // Header: orig_len (u64), dict_len (u32), b_len (u32), raw_len (u32) = 20 bytes
    let mut out = Vec::with_capacity(20 + dict_wire.len() + b_wire.len() + raw_wire.len());
    out.extend_from_slice(&(src.len() as u64).to_le_bytes());
    out.extend_from_slice(&(dict_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(b_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&(raw_wire.len() as u32).to_le_bytes());
    out.extend_from_slice(&dict_wire);
    out.extend_from_slice(&b_wire);
    out.extend_from_slice(&raw_wire);
    out
}

pub fn decompress(src: &[u8]) -> Result<Vec<u8>, String> {
    if src.len() < 8 {
        return Err("truncated fsst12 header".into());
    }
    let orig_len = u64::from_le_bytes(src[0..8].try_into().unwrap()) as usize;
    if orig_len == 0 {
        return Ok(Vec::new());
    }
    if src.len() < 20 {
        return Err("truncated fsst12 header".into());
    }
    let dict_len = u32::from_le_bytes(src[8..12].try_into().unwrap()) as usize;
    let b_len = u32::from_le_bytes(src[12..16].try_into().unwrap()) as usize;
    let raw_len = u32::from_le_bytes(src[16..20].try_into().unwrap()) as usize;

    let mut pos = 20;
    let dict_wire = src.get(pos..pos + dict_len).ok_or("truncated fsst12 dict")?;
    pos += dict_len;
    let b_wire = src.get(pos..pos + b_len).ok_or("truncated fsst12 buckets")?;
    pos += b_len;
    let raw_wire = src
        .get(pos..pos + raw_len)
        .ok_or("truncated fsst12 raw_bits")?;

    let (table, consumed) = Table12::deserialize(dict_wire)?;
    if consumed != dict_len {
        return Err("fsst12 dict len mismatch".into());
    }

    let buckets = pivco::decompress_bytes(b_wire).map_err(|e| format!("fsst12 buckets: {e}"))?;
    let mut ids = Vec::with_capacity(buckets.len());
    decode_vals_log_bucket(&buckets, raw_wire, 0, &mut ids)?;

    // Branchless zero-chaining expansion: 1 unaligned u64 store per symbol!
    let mut out: Vec<u8> = Vec::with_capacity(orig_len + 8);
    #[allow(clippy::uninit_vec)]
    unsafe {
        out.set_len(orig_len + 8);
    }

    let dst_ptr = out.as_mut_ptr();
    let words = table.words.as_ptr();
    let lens = table.lens.as_ptr();
    let n_syms = table.words.len();
    let mut out_pos = 0usize;

    for &id in &ids {
        let i = id as usize;
        if i >= n_syms {
            return Err("fsst12 sym id OOB".into());
        }
        let l = unsafe { *lens.add(i) } as usize;
        if out_pos + l > orig_len {
            return Err("fsst12 output overflow".into());
        }
        unsafe {
            dst_ptr
                .add(out_pos)
                .cast::<u64>()
                .write_unaligned((*words.add(i)).to_le());
        }
        out_pos += l;
    }

    if out_pos != orig_len {
        return Err(format!("fsst12 len mismatch: {out_pos}/{orig_len}"));
    }
    out.truncate(orig_len);
    Ok(out)
}
