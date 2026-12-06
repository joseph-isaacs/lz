// SPDX-License-Identifier: Apache-2.0

//! Mode A: Fast Small-Block Random-Access Superblock LZ + Hoisted Shared PIVCO Trees (v4).
//!
//! Solves BOTH small-block LZ penalties simultaneously:
//! 1. **Hoisted 16 KiB Shared Dictionary** in each 256 KiB Superblock header (warms up the window
//!    for every independent 16 KiB block).
//! 2. **Hoisted Shared PIVCO Trees** across all 16 blocks in each Superblock:
//!    concatenates `cmds`, `lits`, `off_buckets`, `ll_extra`, `ml_extra` into 1 `pivco` container
//!    per stream (with 4 KiB PIVCO sub-blocks), eliminating 75 duplicate tree headers per Superblock!
//!    - Full decode bulk-decodes each stream once per Superblock (near Mode B speed!).
//!    - Single-block `O(1)` random access uses `EncodedBytes::decode_range` to decode ONLY the
//!      target 16 KiB block's slice!

use pivco::{ByteOptions, EncodedBytes};

use crate::Result;
use crate::error::{lz_ensure, lz_ensure_eq, lz_err};

use super::kraken::{
    BitWriter, DecodeScratch, FastHashTable, KrakenLevel, MIN_MATCH, decode_offs_log_bucket,
    encode_off_bucket, execute_lz_streams, parse_range_fast, push_extra_len, read_extra_len,
};

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

fn decode_extra_bytes_to_u32(src: &[u8], add_const: u32, out: &mut Vec<u32>) -> Result<()> {
    out.clear();
    let mut idx = 0usize;
    while idx < src.len() {
        let v = read_extra_len(src, &mut idx)?;
        let val = u32::try_from(v)
            .ok()
            .and_then(|x| x.checked_add(add_const))
            .ok_or_else(|| lz_err!("superblock extra length overflow"))?;
        out.push(val);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct SuperblockOptions {
    pub block_size: usize,
    pub blocks_per_superblock: usize,
    pub dict_size: usize,
    pub level: KrakenLevel,
}

impl Default for SuperblockOptions {
    fn default() -> Self {
        Self {
            block_size: 16 * 1024,
            blocks_per_superblock: 16,
            dict_size: 16 * 1024,
            level: KrakenLevel::Fast,
        }
    }
}

#[inline]
fn hash6_fc(src: &[u8], pos: usize) -> usize {
    // 6-byte d-mer Fibonacci hash into 15-bit FastCOVER table (32,768 entries)
    let lo = u64::from(read_u32_le(src, pos));
    let hi = u64::from(u16::from_le_bytes([src[pos + 4], src[pos + 5]]));
    let v = lo | (hi << 32);
    ((v.wrapping_mul(0xCF1B_BCDC_BBA5_632B)) >> (64 - 15)) as usize
}

/// `FastCOVER` (Zstd `fastcover.c` algorithm): greedy Set Cover over 6-byte `d`-mers using
/// a 32K hash table, epoch partitioning, sliding-window deduplicated scoring, and
/// frequency zeroing after each selected `k`-segment.
fn build_superblock_dict(sb: &[u8], target_size: usize) -> Vec<u8> {
    const D: usize = 6;
    const K: usize = 128;
    const TABLE_SIZE: usize = 1 << 15;

    if target_size == 0 || sb.len() <= target_size || sb.len() < K + D {
        return Vec::new();
    }

    // 1. Count 6-mer frequencies across the superblock
    let mut freqs = vec![0u32; TABLE_SIZE];
    let max_dpos = sb.len() - D;
    for p in 0..=max_dpos {
        let h = hash6_fc(sb, p);
        freqs[h] = freqs[h].saturating_add(1);
    }

    // 2. Partition into epochs and run greedy Set Cover with sliding-window active counts
    let num_segs = (target_size / K).max(1);
    let epoch_size = ((sb.len() - K) / num_segs).max(1);
    let mut active = vec![0u16; TABLE_SIZE];
    let mut dict = Vec::with_capacity(target_size);

    for ep in 0..num_segs {
        if dict.len() >= target_size {
            break;
        }
        let ep_start = (ep * epoch_size).min(sb.len() - K);
        let ep_end = ((ep + 1) * epoch_size).min(sb.len() - K).max(ep_start + 1);

        // Initialize sliding window [ep_start .. ep_start + K - D]
        let win_dmers = K - D + 1;
        let mut score = 0u64;
        for j in 0..win_dmers {
            let h = hash6_fc(sb, ep_start + j);
            if active[h] == 0 {
                score += u64::from(freqs[h]);
            }
            active[h] += 1;
        }
        let mut best_score = score;
        let mut best_pos = ep_start;

        // Slide window across epoch (step = 2 for speed)
        let mut cur = ep_start;
        while cur + 2 < ep_end {
            for s in 0..2 {
                let out_h = hash6_fc(sb, cur + s);
                active[out_h] -= 1;
                if active[out_h] == 0 {
                    score -= u64::from(freqs[out_h]);
                }
                let in_h = hash6_fc(sb, cur + s + win_dmers);
                if active[in_h] == 0 {
                    score += u64::from(freqs[in_h]);
                }
                active[in_h] += 1;
            }
            cur += 2;
            if score > best_score {
                best_score = score;
                best_pos = cur;
            }
        }

        // Clear active counts for the final window position
        for j in 0..win_dmers {
            let h = hash6_fc(sb, cur + j);
            active[h] = 0;
        }

        // Emit best k-segment and zero out all its d-mer frequencies (Set Cover dedup!)
        let take = K.min(target_size - dict.len());
        dict.extend_from_slice(&sb[best_pos..best_pos + take]);
        for j in 0..win_dmers {
            let h = hash6_fc(sb, best_pos + j);
            freqs[h] = 0;
        }
    }

    dict
}

#[inline]
fn encode_sb_stream(data: &[u8]) -> Vec<u8> {
    if data.len() >= 32 {
        // 4 KiB PIVCO sub-blocks keep single-block `decode_range` super tight & fast!
        let opts = ByteOptions::ph().with_block_size(4096);
        if let Ok(comp) = pivco::compress_bytes(data, opts)
            && comp.len() + 1 < data.len()
        {
            let mut out = Vec::with_capacity(1 + comp.len());
            out.push(1u8);
            out.extend_from_slice(&comp);
            return out;
        }
    }
    let mut out = Vec::with_capacity(1 + data.len());
    out.push(0u8);
    out.extend_from_slice(data);
    out
}

#[inline]
fn decode_sb_stream_range(wire: &[u8], start: usize, end: usize, slack: usize) -> Result<Vec<u8>> {
    let (&mode, payload) = wire
        .split_first()
        .ok_or_else(|| lz_err!("empty sb stream"))?;
    lz_ensure!(start <= end, "invalid sb stream range: {start}..{end}");
    let len = end - start;
    let out_cap = len
        .checked_add(slack)
        .ok_or_else(|| lz_err!("sb stream range size overflow"))?;
    if len == 0 {
        return Ok(vec![0u8; slack]);
    }
    match mode {
        0 => {
            let slice = payload
                .get(start..end)
                .ok_or_else(|| lz_err!("raw sb range OOB"))?;
            let mut out = Vec::with_capacity(out_cap);
            out.extend_from_slice(slice);
            out.resize(out_cap, 0);
            Ok(out)
        }
        1 => {
            let enc = EncodedBytes::from_bytes(payload).map_err(|e| lz_err!("sb enc: {e}"))?;
            let mut out = enc
                .decode_range(start, end)
                .map_err(|e| lz_err!("sb range: {e}"))?;
            lz_ensure_eq!(out.len(), len, "sb decoded range length mismatch");
            if slack > 0 {
                out.resize(out_cap, 0);
            }
            Ok(out)
        }
        _ => Err(lz_err!("unknown sb stream mode {mode}")),
    }
}

#[inline]
fn decode_sb_stream_all(
    wire: &[u8],
    scratch: &mut DecodeScratch,
    out: &mut Vec<u8>,
    slack: usize,
) -> Result<usize> {
    let (&mode, payload) = wire
        .split_first()
        .ok_or_else(|| lz_err!("empty sb stream"))?;
    match mode {
        0 => {
            let out_cap = payload
                .len()
                .checked_add(slack)
                .ok_or_else(|| lz_err!("sb stream size overflow"))?;
            out.clear();
            out.reserve(out_cap);
            out.extend_from_slice(payload);
            out.resize(out_cap, 0);
            Ok(payload.len())
        }
        1 => {
            let dec_len = pivco::decompressed_len(payload).map_err(|e| lz_err!("sb len: {e}"))?;
            let out_cap = dec_len
                .checked_add(slack)
                .ok_or_else(|| lz_err!("sb stream size overflow"))?;
            out.clear();
            out.resize(out_cap, 0);
            scratch
                .decoder
                .decompress_into(payload, &mut out[..dec_len])
                .map_err(|e| lz_err!("sb decode: {e}"))?;
            Ok(dec_len)
        }
        _ => Err(lz_err!("unknown sb stream mode {mode}")),
    }
}

/// Per-block stream slice boundaries stored in the Superblock header (`28` bytes per block).
#[derive(Clone, Copy, Default)]
struct BlockMeta {
    orig_len: u32,
    cmd_end: u32,
    lit_end: u32,
    ob_end: u32,
    oraw_end: u32,
    lle_end: u32,
    mle_end: u32,
}

impl BlockMeta {
    const WIRE_SIZE: usize = 28;

    fn write_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.orig_len.to_le_bytes());
        out.extend_from_slice(&self.cmd_end.to_le_bytes());
        out.extend_from_slice(&self.lit_end.to_le_bytes());
        out.extend_from_slice(&self.ob_end.to_le_bytes());
        out.extend_from_slice(&self.oraw_end.to_le_bytes());
        out.extend_from_slice(&self.lle_end.to_le_bytes());
        out.extend_from_slice(&self.mle_end.to_le_bytes());
    }

    fn read_at(buf: &[u8], idx: usize) -> Self {
        let base = idx * Self::WIRE_SIZE;
        Self {
            orig_len: read_u32_le(buf, base),
            cmd_end: read_u32_le(buf, base + 4),
            lit_end: read_u32_le(buf, base + 8),
            ob_end: read_u32_le(buf, base + 12),
            oraw_end: read_u32_le(buf, base + 16),
            lle_end: read_u32_le(buf, base + 20),
            mle_end: read_u32_le(buf, base + 24),
        }
    }
}

#[must_use]
pub fn compress(src: &[u8], opts: SuperblockOptions) -> Vec<u8> {
    let block_size = opts.block_size.max(1024);
    let bpsb = opts.blocks_per_superblock.max(1);
    let sb_size = block_size.saturating_mul(bpsb);

    if src.is_empty() {
        let mut out = Vec::with_capacity(20);
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(block_size as u32).to_le_bytes());
        out.extend_from_slice(&(bpsb as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        return out;
    }

    let mut encoded_sbs: Vec<Vec<u8>> = Vec::new();
    let mut work_buf = Vec::new();
    let mut fast_tbl = FastHashTable::new();

    for sb in src.chunks(sb_size) {
        let mut dict = build_superblock_dict(sb, opts.dict_size);
        let dict_wire = if dict.is_empty() {
            Vec::new()
        } else if let Ok(wire) = pivco::compress_bytes(&dict, ByteOptions::ph()) {
            wire
        } else {
            dict.clear();
            Vec::new()
        };

        let mut sb_cmds = Vec::with_capacity(sb.len() / 8);
        let mut sb_lits = Vec::with_capacity(sb.len() / 2);
        let mut sb_ob = Vec::with_capacity(sb.len() / 16);
        let mut sb_oraw = Vec::with_capacity(sb.len() / 8);
        let mut sb_lit_extra = Vec::new();
        let mut sb_match_extra = Vec::new();
        let mut metas: Vec<BlockMeta> = Vec::with_capacity(bpsb);

        for blk in sb.chunks(block_size) {
            work_buf.clear();
            work_buf.reserve(dict.len() + blk.len());
            work_buf.extend_from_slice(&dict);
            work_buf.extend_from_slice(blk);

            fast_tbl.clear();
            if dict.len() >= 4 {
                for p in 0..dict.len() - 3 {
                    fast_tbl.insert(&work_buf, p);
                }
            }
            let (seqs, tail_anchor, _) =
                parse_range_fast(&work_buf, dict.len(), work_buf.len(), 0, &mut fast_tbl);

            let mut blk_oraw = BitWriter::with_capacity(seqs.len());
            let mut blk_has_offs = false;

            for s in &seqs {
                let ll = s.lit_len as usize;
                let ml = s.match_len as usize;
                let start = s.lit_start as usize;
                sb_lits.extend_from_slice(&work_buf[start..start + ll]);

                let ll_code = if ll < 3 {
                    ll as u8
                } else {
                    push_extra_len(&mut sb_lit_extra, ll - 3);
                    3u8
                };
                let ml_code = if ml < MIN_MATCH + 7 {
                    (ml - MIN_MATCH) as u8
                } else {
                    push_extra_len(&mut sb_match_extra, ml - (MIN_MATCH + 7));
                    7u8
                };
                sb_cmds.push(ll_code | (ml_code << 2) | (s.off_code << 5));

                if s.off_code == 7 {
                    blk_has_offs = true;
                    let (bucket, eb, raw) = encode_off_bucket(s.offset - 1);
                    sb_ob.push(bucket);
                    blk_oraw.write(raw, eb);
                }
            }
            sb_lits.extend_from_slice(&work_buf[tail_anchor..]);
            if blk_has_offs {
                sb_oraw.extend_from_slice(&blk_oraw.finish());
            }

            metas.push(BlockMeta {
                orig_len: blk.len() as u32,
                cmd_end: sb_cmds.len() as u32,
                lit_end: sb_lits.len() as u32,
                ob_end: sb_ob.len() as u32,
                oraw_end: sb_oraw.len() as u32,
                lle_end: sb_lit_extra.len() as u32,
                mle_end: sb_match_extra.len() as u32,
            });
        }

        // Compress each superblock stream ONCE with a single hoisted PIVCO tree!
        let cmd_wire = encode_sb_stream(&sb_cmds);
        let lit_wire = encode_sb_stream(&sb_lits);
        let ob_wire = encode_sb_stream(&sb_ob);
        let lle_wire = encode_sb_stream(&sb_lit_extra);
        let mle_wire = encode_sb_stream(&sb_match_extra);

        // Superblock layout:
        //   nblks (u32), dict_len (u32), 6 × stream_len (u32) = 32 bytes
        //   metas: [BlockMeta; nblks]
        //   dict_wire, cmd_wire, lit_wire, ob_wire, sb_oraw, lle_wire, mle_wire
        let total_sb = 32
            + metas.len() * BlockMeta::WIRE_SIZE
            + dict_wire.len()
            + cmd_wire.len()
            + lit_wire.len()
            + ob_wire.len()
            + sb_oraw.len()
            + lle_wire.len()
            + mle_wire.len();
        let mut sb_out = Vec::with_capacity(total_sb);
        sb_out.extend_from_slice(&(metas.len() as u32).to_le_bytes());
        sb_out.extend_from_slice(&(dict_wire.len() as u32).to_le_bytes());
        sb_out.extend_from_slice(&(cmd_wire.len() as u32).to_le_bytes());
        sb_out.extend_from_slice(&(lit_wire.len() as u32).to_le_bytes());
        sb_out.extend_from_slice(&(ob_wire.len() as u32).to_le_bytes());
        sb_out.extend_from_slice(&(sb_oraw.len() as u32).to_le_bytes());
        sb_out.extend_from_slice(&(lle_wire.len() as u32).to_le_bytes());
        sb_out.extend_from_slice(&(mle_wire.len() as u32).to_le_bytes());
        for m in &metas {
            m.write_into(&mut sb_out);
        }
        sb_out.extend_from_slice(&dict_wire);
        sb_out.extend_from_slice(&cmd_wire);
        sb_out.extend_from_slice(&lit_wire);
        sb_out.extend_from_slice(&ob_wire);
        sb_out.extend_from_slice(&sb_oraw);
        sb_out.extend_from_slice(&lle_wire);
        sb_out.extend_from_slice(&mle_wire);

        encoded_sbs.push(sb_out);
    }

    let nsbs = encoded_sbs.len();
    let total_payload: usize = encoded_sbs.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(20 + (nsbs + 1) * 4 + total_payload);
    out.extend_from_slice(&(src.len() as u64).to_le_bytes());
    out.extend_from_slice(&(block_size as u32).to_le_bytes());
    out.extend_from_slice(&(bpsb as u32).to_le_bytes());
    out.extend_from_slice(&(nsbs as u32).to_le_bytes());
    let mut soff = 0u32;
    out.extend_from_slice(&soff.to_le_bytes());
    for sb in &encoded_sbs {
        soff += sb.len() as u32;
        out.extend_from_slice(&soff.to_le_bytes());
    }
    for sb in &encoded_sbs {
        out.extend_from_slice(sb);
    }
    out
}

pub struct SuperblockReader<'a> {
    total_orig: usize,
    block_size: usize,
    blocks_per_superblock: usize,
    num_superblocks: usize,
    sb_offsets: &'a [u8],
    sb_data: &'a [u8],
}

struct ParsedSb<'a> {
    nblks: usize,
    meta_bytes: &'a [u8],
    dict_wire: &'a [u8],
    cmd_wire: &'a [u8],
    lit_wire: &'a [u8],
    ob_wire: &'a [u8],
    oraw_wire: &'a [u8],
    lle_wire: &'a [u8],
    mle_wire: &'a [u8],
}

fn parse_sb(sb: &[u8]) -> Result<ParsedSb<'_>> {
    lz_ensure!(sb.len() >= 32, "truncated superblock header");
    let nblks = read_u32_le(sb, 0) as usize;
    let dict_len = read_u32_le(sb, 4) as usize;
    let cmd_len = read_u32_le(sb, 8) as usize;
    let lit_len = read_u32_le(sb, 12) as usize;
    let ob_len = read_u32_le(sb, 16) as usize;
    let oraw_len = read_u32_le(sb, 20) as usize;
    let lle_len = read_u32_le(sb, 24) as usize;
    let mle_len = read_u32_le(sb, 28) as usize;

    let mut pos = 32usize;
    let mut take = |len: usize, label: &str| -> Result<&[u8]> {
        let end = pos
            .checked_add(len)
            .ok_or_else(|| lz_err!("superblock {label} offset overflow"))?;
        let slice = sb
            .get(pos..end)
            .ok_or_else(|| lz_err!("truncated sb {label}"))?;
        pos = end;
        Ok(slice)
    };

    let meta_len = nblks
        .checked_mul(BlockMeta::WIRE_SIZE)
        .ok_or_else(|| lz_err!("superblock meta_len overflow"))?;
    let meta_bytes = take(meta_len, "metas")?;
    let dict_wire = take(dict_len, "dict")?;
    let cmd_wire = take(cmd_len, "cmd")?;
    let lit_wire = take(lit_len, "lit")?;
    let ob_wire = take(ob_len, "ob")?;
    let oraw_wire = take(oraw_len, "oraw")?;
    let lle_wire = take(lle_len, "lle")?;
    let mle_wire = take(mle_len, "mle")?;

    Ok(ParsedSb {
        nblks,
        meta_bytes,
        dict_wire,
        cmd_wire,
        lit_wire,
        ob_wire,
        oraw_wire,
        lle_wire,
        mle_wire,
    })
}

fn validate_meta_monotonic(prev: BlockMeta, cur: BlockMeta) -> Result<()> {
    lz_ensure!(
        prev.cmd_end <= cur.cmd_end
            && prev.lit_end <= cur.lit_end
            && prev.ob_end <= cur.ob_end
            && prev.oraw_end <= cur.oraw_end
            && prev.lle_end <= cur.lle_end
            && prev.mle_end <= cur.mle_end,
        "non-monotonic superblock block metadata"
    );
    Ok(())
}

impl<'a> SuperblockReader<'a> {
    pub fn from_bytes(src: &'a [u8]) -> Result<Self> {
        lz_ensure!(src.len() >= 20, "truncated superblock archive");
        let total_orig_u64 = read_u64_le(src, 0);
        let total_orig = usize::try_from(total_orig_u64)
            .map_err(|_| lz_err!("superblock total_orig overflow"))?;
        let block_size = read_u32_le(src, 8) as usize;
        let blocks_per_superblock = read_u32_le(src, 12) as usize;
        let num_superblocks = read_u32_le(src, 16) as usize;

        lz_ensure!(block_size > 0, "superblock block_size must be non-zero");
        lz_ensure!(
            blocks_per_superblock > 0,
            "superblock blocks_per_superblock must be non-zero"
        );

        if total_orig == 0 {
            return Ok(Self {
                total_orig: 0,
                block_size,
                blocks_per_superblock,
                num_superblocks: 0,
                sb_offsets: &[],
                sb_data: &[],
            });
        }

        lz_ensure!(
            num_superblocks > 0,
            "non-empty superblock archive has zero superblocks"
        );
        let off_end = num_superblocks
            .checked_add(1)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(20))
            .ok_or_else(|| lz_err!("superblock seek table size overflow"))?;
        lz_ensure!(src.len() >= off_end, "truncated superblock seek table");

        let sb_offsets = &src[20..off_end];
        let sb_data = &src[off_end..];
        let mut prev_off = 0usize;
        for i in 0..=num_superblocks {
            let off = read_u32_le(sb_offsets, i * 4) as usize;
            lz_ensure!(
                off >= prev_off && off <= sb_data.len(),
                "invalid superblock offset at index {i}"
            );
            prev_off = off;
        }

        Ok(Self {
            total_orig,
            block_size,
            blocks_per_superblock,
            num_superblocks,
            sb_offsets,
            sb_data,
        })
    }

    #[must_use]
    pub fn num_blocks(&self) -> usize {
        if self.total_orig == 0 {
            0
        } else {
            self.total_orig.div_ceil(self.block_size)
        }
    }

    #[must_use]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    fn superblock_slice(&self, sb_idx: usize) -> Result<&'a [u8]> {
        lz_ensure!(sb_idx < self.num_superblocks, "superblock index OOB");
        let s = read_u32_le(self.sb_offsets, sb_idx * 4) as usize;
        let e = read_u32_le(self.sb_offsets, (sb_idx + 1) * 4) as usize;
        self.sb_data
            .get(s..e)
            .ok_or_else(|| lz_err!("sb slice OOB"))
    }

    /// True O(1) random access: uses `EncodedBytes::decode_range` on the hoisted PIVCO trees
    /// so ONLY the target 16 KiB block's slice is decoded!
    pub fn decompress_block_with_scratch(
        &self,
        global_block_idx: usize,
        scratch: &mut DecodeScratch,
    ) -> Result<Vec<u8>> {
        lz_ensure!(global_block_idx < self.num_blocks(), "block index OOB");
        let sb_idx = global_block_idx / self.blocks_per_superblock;
        let local_idx = global_block_idx % self.blocks_per_superblock;
        let sb = parse_sb(self.superblock_slice(sb_idx)?)?;
        lz_ensure!(local_idx < sb.nblks, "local block index OOB");

        let prev = if local_idx == 0 {
            BlockMeta::default()
        } else {
            BlockMeta::read_at(sb.meta_bytes, local_idx - 1)
        };
        let cur = BlockMeta::read_at(sb.meta_bytes, local_idx);
        validate_meta_monotonic(prev, cur)?;
        let orig_len = cur.orig_len as usize;
        lz_ensure!(
            orig_len <= self.block_size,
            "superblock block orig_len exceeds block_size"
        );

        let dict_len = if sb.dict_wire.is_empty() {
            0
        } else {
            pivco::decompressed_len(sb.dict_wire).map_err(|e| lz_err!("sb dict len: {e}"))?
        };
        let work_len = dict_len
            .checked_add(orig_len)
            .and_then(|n| n.checked_add(32))
            .ok_or_else(|| lz_err!("sb work buffer size overflow"))?;
        let mut work = Vec::new();
        work.try_reserve_exact(work_len)
            .map_err(|_| lz_err!("sb work buffer allocation failed"))?;
        work.resize(work_len, 0);
        if dict_len > 0 {
            scratch
                .decoder
                .decompress_into(sb.dict_wire, &mut work[..dict_len])
                .map_err(|e| lz_err!("sb dict decode: {e}"))?;
        }

        let cmds =
            decode_sb_stream_range(sb.cmd_wire, prev.cmd_end as usize, cur.cmd_end as usize, 0)?;
        let lits =
            decode_sb_stream_range(sb.lit_wire, prev.lit_end as usize, cur.lit_end as usize, 32)?;
        let lits_real = (cur.lit_end - prev.lit_end) as usize;
        let obs = decode_sb_stream_range(sb.ob_wire, prev.ob_end as usize, cur.ob_end as usize, 0)?;
        let oraw = sb
            .oraw_wire
            .get(prev.oraw_end as usize..cur.oraw_end as usize)
            .ok_or_else(|| lz_err!("oraw slice OOB"))?;
        decode_offs_log_bucket(&obs, oraw, &mut scratch.offs)?;
        let lle =
            decode_sb_stream_range(sb.lle_wire, prev.lle_end as usize, cur.lle_end as usize, 0)?;
        let mle =
            decode_sb_stream_range(sb.mle_wire, prev.mle_end as usize, cur.mle_end as usize, 0)?;
        decode_extra_bytes_to_u32(&lle, 3, &mut scratch.ll_vals)?;
        decode_extra_bytes_to_u32(&mle, (MIN_MATCH + 7) as u32, &mut scratch.ml_vals)?;

        execute_lz_streams(
            &cmds,
            &lits,
            lits_real,
            &scratch.offs,
            &scratch.ll_vals,
            &scratch.ml_vals,
            false,
            &mut work,
            dict_len,
            orig_len,
        )?;

        if dict_len > 0 {
            work.copy_within(dict_len..dict_len + orig_len, 0);
        }
        work.truncate(orig_len);
        Ok(work)
    }

    pub fn decompress_block(&self, global_block_idx: usize) -> Result<Vec<u8>> {
        let mut scratch = DecodeScratch::new();
        self.decompress_block_with_scratch(global_block_idx, &mut scratch)
    }

    /// Bulk-decodes all hoisted streams ONCE per Superblock (near Mode B full-decode speed!).
    pub fn decompress_all_with_scratch(&self, scratch: &mut DecodeScratch) -> Result<Vec<u8>> {
        if self.total_orig == 0 {
            return Ok(Vec::new());
        }
        let mut result = Vec::new();
        let initial_cap = self.total_orig.min(self.sb_data.len().saturating_mul(64));
        result
            .try_reserve(initial_cap)
            .map_err(|_| lz_err!("sb output allocation failed"))?;
        let mut work = Vec::new();
        let mut sb_cmds = Vec::new();
        let mut sb_lits = Vec::new();
        let mut sb_ob = Vec::new();
        let mut sb_lit_extra = Vec::new();
        let mut sb_match_extra = Vec::new();

        for sb_idx in 0..self.num_superblocks {
            let sb = parse_sb(self.superblock_slice(sb_idx)?)?;
            let dict_len = if sb.dict_wire.is_empty() {
                0
            } else {
                pivco::decompressed_len(sb.dict_wire).map_err(|e| lz_err!("sb dict len: {e}"))?
            };
            let need = dict_len
                .checked_add(self.block_size)
                .and_then(|n| n.checked_add(32))
                .ok_or_else(|| lz_err!("sb work buffer size overflow"))?;
            if work.len() < need {
                work.try_reserve(need - work.len())
                    .map_err(|_| lz_err!("sb work buffer allocation failed"))?;
                work.resize(need, 0);
            }
            if dict_len > 0 {
                scratch
                    .decoder
                    .decompress_into(sb.dict_wire, &mut work[..dict_len])
                    .map_err(|e| lz_err!("sb dict decode: {e}"))?;
            }

            // Bulk decode each hoisted stream ONCE for all 16 blocks!
            let _ = decode_sb_stream_all(sb.cmd_wire, scratch, &mut sb_cmds, 0)?;
            let lits_total = decode_sb_stream_all(sb.lit_wire, scratch, &mut sb_lits, 32)?;
            let _ = decode_sb_stream_all(sb.ob_wire, scratch, &mut sb_ob, 0)?;
            let _ = decode_sb_stream_all(sb.lle_wire, scratch, &mut sb_lit_extra, 0)?;
            let _ = decode_sb_stream_all(sb.mle_wire, scratch, &mut sb_match_extra, 0)?;

            let mut prev = BlockMeta::default();
            for i in 0..sb.nblks {
                let cur = BlockMeta::read_at(sb.meta_bytes, i);
                validate_meta_monotonic(prev, cur)?;
                let orig_len = cur.orig_len as usize;
                lz_ensure!(
                    orig_len <= self.block_size,
                    "superblock block orig_len exceeds block_size"
                );
                let new_total = result
                    .len()
                    .checked_add(orig_len)
                    .ok_or_else(|| lz_err!("superblock output size overflow"))?;
                lz_ensure!(
                    new_total <= self.total_orig,
                    "superblock output exceeds total_orig"
                );

                let oraw = sb
                    .oraw_wire
                    .get(prev.oraw_end as usize..cur.oraw_end as usize)
                    .ok_or_else(|| lz_err!("oraw slice OOB"))?;
                let ob_slice = sb_ob
                    .get(prev.ob_end as usize..cur.ob_end as usize)
                    .ok_or_else(|| lz_err!("ob slice OOB"))?;
                decode_offs_log_bucket(ob_slice, oraw, &mut scratch.offs)?;
                let lle_slice = sb_lit_extra
                    .get(prev.lle_end as usize..cur.lle_end as usize)
                    .ok_or_else(|| lz_err!("lle slice OOB"))?;
                decode_extra_bytes_to_u32(lle_slice, 3, &mut scratch.ll_vals)?;
                let mle_slice = sb_match_extra
                    .get(prev.mle_end as usize..cur.mle_end as usize)
                    .ok_or_else(|| lz_err!("mle slice OOB"))?;
                decode_extra_bytes_to_u32(mle_slice, (MIN_MATCH + 7) as u32, &mut scratch.ml_vals)?;
                let cmds_slice = sb_cmds
                    .get(prev.cmd_end as usize..cur.cmd_end as usize)
                    .ok_or_else(|| lz_err!("cmd slice OOB"))?;
                let lit_s = prev.lit_end as usize;
                let lit_e = cur.lit_end as usize;
                lz_ensure!(lit_e <= lits_total, "lit slice OOB");
                execute_lz_streams(
                    cmds_slice,
                    &sb_lits[lit_s..],
                    lit_e - lit_s,
                    &scratch.offs,
                    &scratch.ll_vals,
                    &scratch.ml_vals,
                    false,
                    &mut work,
                    dict_len,
                    orig_len,
                )?;
                result.extend_from_slice(&work[dict_len..dict_len + orig_len]);
                prev = cur;
            }
        }

        lz_ensure_eq!(
            result.len(),
            self.total_orig,
            "superblock total length mismatch"
        );
        Ok(result)
    }

    pub fn decompress_all(&self) -> Result<Vec<u8>> {
        let mut scratch = DecodeScratch::new();
        self.decompress_all_with_scratch(&mut scratch)
    }
}

pub fn decompress(src: &[u8]) -> Result<Vec<u8>> {
    SuperblockReader::from_bytes(src)?.decompress_all()
}
