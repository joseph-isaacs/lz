// SPDX-License-Identifier: Apache-2.0

//! **Merge 2: `WarpWave` LZ** — Unified **32-Lane GPU/CUDA Warp-Parallel + O(1) Random-Access +
//! Branchless SIMD** codec.
//!
//! Merges the strongest innovations from 3 prototypes:
//! 1. **Epoch-Wavefront Shared History** (from `striped_lz`): `N = 8 / 16 / 32` lockstep parallel
//!    lanes per epoch with zero data races, zero address translation (`dst[pos - offset]`), and
//!    1 barrier (`__syncwarp()`) per epoch.
//! 2. **Hoisted 16 KiB `FastCOVER` Dictionary** (from `superblock_lz`): trained once per 256 KiB
//!    Superblock and pre-populated right before byte 0 of every independent 64 KiB block —
//!    completely eliminating the Epoch-0 cold-start ratio drop while giving **O(1) 64 KiB random
//!    access**!
//! 3. **Branchless Fixed-Width Tokens + 3 Repeat Offsets** (from `lzsse_pivco` + `kraken_lz`):
//!    `cmd = (ll: 2b [0..=3]) | (ml_code: 4b [0=lit-only, 1..=15 -> 4..=18]) | (off_mode: 2b [rep0..2, new u16])`
//!    - **Zero `ll_extra` or `ml_extra` streams!**
//!    - Long matches (`> 18B`) automatically chain via `rep0` (`ll=0, ml=18, off_mode=0`) with
//!      zero offset bytes and zero branch divergence on CUDA warps!
//!    - All lanes in a block share **one** PIVCO-PH entropy backend (`cmds`, `lits`, `off_hi` + raw `off_lo`).

use pivco::{ByteDecoder, ByteOptions};

use crate::Result;
use crate::error::{lz_ensure, lz_ensure_eq, lz_err};

use super::simd_copy::{copy_match_simd, wildcopy_16};

const MIN_MATCH: usize = 4;
const MAX_MATCH_TOKEN: usize = 18;
const MAX_WIN: usize = 65_535;
const HASH_BITS: usize = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;
const INIT_REPS: [u16; 3] = [1, 4, 8];

#[derive(Clone, Copy, Debug)]
pub struct WarpWaveOptions {
    pub lanes: usize,
    pub block_size: usize,
    pub epoch_size: usize,
    pub blocks_per_superblock: usize,
    pub dict_size: usize,
}

impl WarpWaveOptions {
    /// 32-lane CUDA-warp-aligned `WarpWave` with 64 KiB independent RA blocks + 16 KiB `FastCOVER` dict.
    #[must_use]
    pub fn warp32() -> Self {
        Self {
            lanes: 32,
            block_size: 64 * 1024,
            epoch_size: 32 * 1024,
            blocks_per_superblock: 4,
            dict_size: 16 * 1024,
        }
    }

    /// 8-lane CPU-SIMD-aligned `WarpWave` with 64 KiB independent RA blocks + 16 KiB `FastCOVER` dict.
    #[must_use]
    pub fn simd8() -> Self {
        Self {
            lanes: 8,
            block_size: 64 * 1024,
            epoch_size: 32 * 1024,
            blocks_per_superblock: 4,
            dict_size: 16 * 1024,
        }
    }
}

#[inline]
fn read_u16_le(src: &[u8], pos: usize) -> u16 {
    u16::from_le_bytes([src[pos], src[pos + 1]])
}

#[inline]
fn read_u32_le(src: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes([src[pos], src[pos + 1], src[pos + 2], src[pos + 3]])
}

#[inline]
fn read_u64_le(src: &[u8], pos: usize) -> u64 {
    u64::from_le_bytes([
        src[pos],
        src[pos + 1],
        src[pos + 2],
        src[pos + 3],
        src[pos + 4],
        src[pos + 5],
        src[pos + 6],
        src[pos + 7],
    ])
}

#[inline]
fn hash4(v: u32) -> usize {
    (v.wrapping_mul(2_654_435_761) >> (32 - HASH_BITS)) as usize
}

#[inline]
fn match_len_at(src: &[u8], a: usize, b: usize, limit: usize) -> usize {
    if b >= limit {
        return 0;
    }
    let mut len = 0usize;
    let max_len = limit - b;
    while len + 8 <= max_len {
        let diff = read_u64_le(src, a + len) ^ read_u64_le(src, b + len);
        if diff != 0 {
            return len + (diff.trailing_zeros() >> 3) as usize;
        }
        len += 8;
    }
    while len < max_len && src[a + len] == src[b + len] {
        len += 1;
    }
    len
}

/// FastCOVER-lite 16 KiB dictionary trainer over a 256 KiB superblock.
fn train_fastcover_dict(sb_data: &[u8], dict_size: usize) -> Vec<u8> {
    const D_MER: usize = 6;
    const SEG_LEN: usize = 64;
    const F_BITS: usize = 13;
    if dict_size == 0 || sb_data.len() < SEG_LEN {
        return Vec::new();
    }
    if sb_data.len() <= dict_size {
        return sb_data.to_vec();
    }
    let mut freq = vec![0u16; 1 << F_BITS];
    let mut p = 0usize;
    while p + D_MER <= sb_data.len() {
        let h = ((read_u64_le(sb_data, p.min(sb_data.len() - 8)) & 0x0000_FFFF_FFFF_FFFF)
            .wrapping_mul(0xCF1B_BCDC_BBA5_632B)
            >> (64 - F_BITS)) as usize;
        freq[h] = freq[h].saturating_add(1);
        p += 4;
    }

    let n_segs = sb_data.len() / SEG_LEN;
    let mut scored: Vec<(u32, usize)> = Vec::with_capacity(n_segs);
    for si in 0..n_segs {
        let base = si * SEG_LEN;
        let mut sc = 0u32;
        let mut q = base;
        while q + D_MER <= base + SEG_LEN && q + 8 <= sb_data.len() {
            let h = ((read_u64_le(sb_data, q) & 0x0000_FFFF_FFFF_FFFF)
                .wrapping_mul(0xCF1B_BCDC_BBA5_632B)
                >> (64 - F_BITS)) as usize;
            let f = u32::from(freq[h]);
            if f > 1 {
                sc += f.min(32);
            }
            q += 4;
        }
        scored.push((sc, base));
    }
    scored.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

    let mut dict = Vec::with_capacity(dict_size);
    let mut used = vec![false; 1 << F_BITS];
    for &(_, base) in &scored {
        if dict.len() >= dict_size {
            break;
        }
        // Skip near-duplicate segments
        let mut dup = 0usize;
        let mut tot = 0usize;
        let mut q = base;
        while q + 8 <= base + SEG_LEN && q + 8 <= sb_data.len() {
            let h = ((read_u64_le(sb_data, q) & 0x0000_FFFF_FFFF_FFFF)
                .wrapping_mul(0xCF1B_BCDC_BBA5_632B)
                >> (64 - F_BITS)) as usize;
            if used[h] {
                dup += 1;
            }
            tot += 1;
            q += 8;
        }
        if tot > 0 && dup * 3 > tot * 2 {
            continue;
        }
        let take = (dict_size - dict.len()).min(SEG_LEN);
        dict.extend_from_slice(&sb_data[base..base + take]);
        let mut q = base;
        while q + 8 <= base + take && q + 8 <= sb_data.len() {
            let h = ((read_u64_le(sb_data, q) & 0x0000_FFFF_FFFF_FFFF)
                .wrapping_mul(0xCF1B_BCDC_BBA5_632B)
                >> (64 - F_BITS)) as usize;
            used[h] = true;
            q += 8;
        }
    }
    dict
}

struct HistoryHash {
    slots: Vec<[u32; 2]>,
}

impl HistoryHash {
    fn new() -> Self {
        Self {
            slots: vec![[u32::MAX; 2]; HASH_SIZE],
        }
    }

    fn clear(&mut self) {
        self.slots.fill([u32::MAX; 2]);
    }

    #[inline]
    fn insert(&mut self, buf: &[u8], pos: usize) {
        let h = hash4(read_u32_le(buf, pos));
        let s = &mut self.slots[h];
        s[1] = s[0];
        s[0] = pos as u32;
    }

    #[inline]
    fn probe_legal(
        &self,
        buf: &[u8],
        pos: usize,
        min_pos: usize,
        epoch_start: usize,
        lane_start: usize,
        lane_end: usize,
    ) -> Option<(usize, u16)> {
        let v = read_u32_le(buf, pos);
        let s = self.slots[hash4(v)];
        let mut best_len = 0usize;
        let mut best_off = 0u16;
        for &cand in &s {
            if cand == u32::MAX {
                break;
            }
            let c = cand as usize;
            if c >= min_pos && c < pos && (c < epoch_start || c >= lane_start) {
                let off = pos - c;
                let legal_limit = if c < epoch_start {
                    lane_end.min(pos + (epoch_start - c))
                } else {
                    lane_end
                };
                if off <= MAX_WIN && pos + 4 <= legal_limit && read_u32_le(buf, c) == v {
                    let mlen = 4 + match_len_at(buf, c + 4, pos + 4, legal_limit);
                    if mlen > best_len {
                        best_len = mlen;
                        best_off = off as u16;
                    }
                }
            }
        }
        (best_len >= MIN_MATCH).then_some((best_len, best_off))
    }
}

#[derive(Default)]
struct LaneOut {
    cmds: Vec<u8>,
    lits: Vec<u8>,
    off_hi: Vec<u8>,
    off_lo: Vec<u8>,
}

fn encode_lane_branchless(
    buf: &[u8],
    lane_start: usize,
    lane_end: usize,
    epoch_start: usize,
    shared_hist: &HistoryHash,
    local_ht: &mut [u32; 2048],
    out: &mut LaneOut,
) {
    out.cmds.clear();
    out.lits.clear();
    out.off_hi.clear();
    out.off_lo.clear();

    if lane_end <= lane_start {
        return;
    }
    let min_pos = lane_start.saturating_sub(MAX_WIN);
    if lane_end - lane_start <= 8 {
        out.lits.extend_from_slice(&buf[lane_start..lane_end]);
        return;
    }

    local_ht.fill(u32::MAX);
    let mut reps = INIT_REPS;
    let limit = lane_end - 4;
    let mut anchor = lane_start;
    let mut pos = lane_start;

    while pos < limit {
        let v = read_u32_le(buf, pos);
        let mut best_len = 0usize;
        let mut best_off = 0u16;
        let mut best_mode = 3u8;

        // 1. Check 3 repeat offsets
        for (ri, &r) in reps.iter().enumerate() {
            let off = r as usize;
            if off > 0 && pos >= off {
                let c = pos - off;
                if c >= min_pos && (c < epoch_start || c >= lane_start) {
                    let legal_limit = if c < epoch_start {
                        lane_end.min(pos + (epoch_start - c))
                    } else {
                        lane_end
                    };
                    if pos + 4 <= legal_limit && read_u32_le(buf, c) == v {
                        let mlen = 4 + match_len_at(buf, c + 4, pos + 4, legal_limit);
                        if mlen > best_len {
                            best_len = mlen;
                            best_off = r;
                            best_mode = ri as u8;
                        }
                    }
                }
            }
        }

        // 2. Intra-lane L1 hash
        let lh = (v.wrapping_mul(2_654_435_761) >> 21) as usize;
        let lc = local_ht[lh];
        local_ht[lh] = pos as u32;
        if lc != u32::MAX {
            let c = lc as usize;
            if c >= lane_start && c < pos && (pos - c) <= MAX_WIN && read_u32_le(buf, c) == v {
                let mlen = 4 + match_len_at(buf, c + 4, pos + 4, lane_end);
                if mlen > best_len + usize::from(best_mode < 3) {
                    best_len = mlen;
                    best_off = (pos - c) as u16;
                    best_mode = 3;
                }
            }
        }

        // 3. Shared read-only history (FastCOVER dict + prior epochs!)
        if let Some((hlen, hoff)) =
            shared_hist.probe_legal(buf, pos, min_pos, epoch_start, lane_start, lane_end)
            && hlen > best_len + usize::from(best_mode < 3)
        {
            best_len = hlen;
            best_off = hoff;
            best_mode = 3;
        }

        if best_len < MIN_MATCH {
            pos += 1;
            continue;
        }

        // Emit literals in branchless <= 3B chunks: (ll=3, ml=0, off_mode=0) = 0x03
        let mut lit_rem = pos - anchor;
        out.lits.extend_from_slice(&buf[anchor..pos]);
        while lit_rem > 3 {
            out.cmds.push(3u8); // ll=3, ml_code=0 (no match), off_mode=0
            lit_rem -= 3;
        }

        // Resolve repeat offset
        let mut off_mode = best_mode;
        if off_mode == 3 {
            if best_off == reps[0] {
                off_mode = 0;
            } else if best_off == reps[1] {
                off_mode = 1;
            } else if best_off == reps[2] {
                off_mode = 2;
            }
        }
        match off_mode {
            0 => {}
            1 => reps.swap(0, 1),
            2 => {
                let t = reps[2];
                reps[2] = reps[1];
                reps[1] = reps[0];
                reps[0] = t;
            }
            _ => {
                reps[2] = reps[1];
                reps[1] = reps[0];
                reps[0] = best_off;
                let o = best_off - 1;
                out.off_hi.push((o >> 8) as u8);
                out.off_lo.push((o & 0xFF) as u8);
            }
        }

        // Emit match in branchless <= 18B tokens (continuation tokens use rep0 = off_mode 0, ll = 0!)
        let mut m_rem = best_len;
        let first_m = m_rem.min(MAX_MATCH_TOKEN);
        let ml_code = (first_m - 3) as u8; // 1..=15
        out.cmds
            .push((lit_rem as u8) | (ml_code << 2) | (off_mode << 6));
        m_rem -= first_m;

        while m_rem >= MIN_MATCH {
            let chunk_m = m_rem.min(MAX_MATCH_TOKEN);
            let mc = (chunk_m - 3) as u8;
            out.cmds.push(mc << 2); // ll=0, ml=chunk_m, off_mode=0 (rep0!)
            m_rem -= chunk_m;
        }

        let consumed = best_len - m_rem;
        let end_pos = pos + consumed;
        if consumed <= 16 {
            for p in (pos + 1)..end_pos.min(limit) {
                let h = (read_u32_le(buf, p).wrapping_mul(2_654_435_761) >> 21) as usize;
                local_ht[h] = p as u32;
            }
        }
        pos = end_pos;
        anchor = pos;
    }

    out.lits.extend_from_slice(&buf[anchor..lane_end]);
}

#[inline]
fn encode_stream(data: &[u8]) -> Vec<u8> {
    if data.len() >= 32
        && let Ok(ph) = pivco::compress_bytes(data, ByteOptions::ph())
        && ph.len() + 1 < data.len()
    {
        let mut out = Vec::with_capacity(1 + ph.len());
        out.push(1);
        out.extend_from_slice(&ph);
        return out;
    }
    let mut out = Vec::with_capacity(1 + data.len());
    out.push(0);
    out.extend_from_slice(data);
    out
}

#[inline]
fn decode_stream_into(
    wire: &[u8],
    decoder: &mut ByteDecoder,
    out: &mut Vec<u8>,
    slack: usize,
) -> Result<usize> {
    let (&mode, payload) = wire
        .split_first()
        .ok_or_else(|| lz_err!("empty warpwave stream"))?;
    match mode {
        0 => {
            let out_cap = payload
                .len()
                .checked_add(slack)
                .ok_or_else(|| lz_err!("warpwave stream size overflow"))?;
            out.clear();
            out.reserve(out_cap);
            out.extend_from_slice(payload);
            if slack > 0 {
                out.resize(out_cap, 0);
            }
            Ok(payload.len())
        }
        1 => {
            let dec_len =
                pivco::decompressed_len(payload).map_err(|e| lz_err!("pivco len: {e}"))?;
            let out_cap = dec_len
                .checked_add(slack)
                .ok_or_else(|| lz_err!("warpwave stream size overflow"))?;
            out.clear();
            out.resize(out_cap, 0);
            decoder
                .decompress_into(payload, &mut out[..dec_len])
                .map_err(|e| lz_err!("pivco decode: {e}"))?;
            Ok(dec_len)
        }
        _ => Err(lz_err!("unknown warpwave stream mode {mode}")),
    }
}

#[must_use]
pub fn compress(src: &[u8], opts: WarpWaveOptions) -> Vec<u8> {
    let lanes = opts.lanes.clamp(1, 32);
    let max_epoch = lanes.saturating_mul(usize::from(u16::MAX));
    let block_size = opts.block_size.max(4096);
    let epoch_size = opts.epoch_size.clamp(lanes * 64, block_size.min(max_epoch));
    let block_size = block_size.min(epoch_size.saturating_mul(usize::from(u16::MAX)));
    let bps = opts.blocks_per_superblock.clamp(1, usize::from(u16::MAX));
    let sb_size = block_size.saturating_mul(bps);

    let mut sb_blobs: Vec<Vec<u8>> = Vec::new();
    let mut dict_hist = HistoryHash::new();
    let mut work_hist = HistoryHash::new();
    let mut local_ht = [u32::MAX; 2048];
    let mut lane_bufs: Vec<LaneOut> = (0..lanes).map(|_| LaneOut::default()).collect();
    let mut work_buf: Vec<u8> = Vec::with_capacity(opts.dict_size + block_size);

    let mut sb_start = 0usize;
    while sb_start < src.len() {
        let sb_end = (sb_start + sb_size).min(src.len());
        let sb_slice = &src[sb_start..sb_end];

        // Train 1 hoisted FastCOVER dictionary for the entire superblock (skip if single tiny block)
        let dict = if sb_slice.len() > block_size && opts.dict_size >= 1024 {
            train_fastcover_dict(sb_slice, opts.dict_size)
        } else {
            Vec::new()
        };
        let dict_len = dict.len();
        let dict_wire = if dict_len > 0 {
            super::kraken::compress(&dict, super::kraken::KrakenOptions::fast())
        } else {
            Vec::new()
        };

        // Pre-index dictionary once for all blocks in this superblock!
        dict_hist.clear();
        if dict_len >= 8 {
            let mut p = 0usize;
            while p + 4 <= dict_len {
                dict_hist.insert(&dict, p);
                p += 2;
            }
        }

        let mut blk_blobs: Vec<Vec<u8>> = Vec::new();
        let mut blk_off = 0usize;
        while blk_off < sb_slice.len() {
            let blk_end = (blk_off + block_size).min(sb_slice.len());
            let blk = &sb_slice[blk_off..blk_end];
            let blk_len = blk.len();

            // Build contiguous [dict | blk] buffer so all matches use 0-cost direct `pos - offset`!
            work_buf.clear();
            work_buf.extend_from_slice(&dict);
            work_buf.extend_from_slice(blk);

            // Reset work_hist from pre-indexed dict_hist (single memcpy!)
            work_hist.slots.copy_from_slice(&dict_hist.slots);

            let mut all_cmds = Vec::with_capacity(blk_len / 6);
            let mut all_lits = Vec::with_capacity(blk_len / 2);
            let mut all_off_hi = Vec::with_capacity(blk_len / 12);
            let mut all_off_lo = Vec::with_capacity(blk_len / 12);
            let mut meta: Vec<u16> = Vec::new();
            let mut num_epochs = 0u16;

            let mut ep_start = dict_len;
            let total_end = dict_len + blk_len;
            while ep_start < total_end {
                let ep_end = (ep_start + epoch_size).min(total_end);
                let ep_len = ep_end - ep_start;
                let base_lane = ep_len / lanes;
                let rem_lane = ep_len % lanes;

                let mut cur = ep_start;
                for l in 0..lanes {
                    let llen = base_lane + usize::from(l < rem_lane);
                    let l_end = cur + llen;
                    encode_lane_branchless(
                        &work_buf,
                        cur,
                        l_end,
                        ep_start,
                        &work_hist,
                        &mut local_ht,
                        &mut lane_bufs[l],
                    );
                    cur = l_end;
                }

                for lb in &lane_bufs {
                    meta.push(lb.cmds.len() as u16);
                    meta.push(lb.lits.len() as u16);
                    meta.push(lb.off_hi.len() as u16);
                    all_cmds.extend_from_slice(&lb.cmds);
                    all_lits.extend_from_slice(&lb.lits);
                    all_off_hi.extend_from_slice(&lb.off_hi);
                    all_off_lo.extend_from_slice(&lb.off_lo);
                }

                // Commit completed epoch into shared history for subsequent epochs in this block
                if ep_end < total_end {
                    let ins_lim = ep_end.saturating_sub(4);
                    let mut p = ep_start;
                    while p < ins_lim {
                        work_hist.insert(&work_buf, p);
                        p += 2;
                    }
                }

                num_epochs += 1;
                ep_start = ep_end;
            }

            let cmd_w = encode_stream(&all_cmds);
            let lit_w = encode_stream(&all_lits);
            let ohi_w = encode_stream(&all_off_hi);
            let olo_w = all_off_lo;

            let comp_len = 1
                + 4
                + 2
                + meta.len() * 2
                + 16
                + cmd_w.len()
                + lit_w.len()
                + ohi_w.len()
                + olo_w.len();

            let mut bblob = Vec::with_capacity(comp_len.min(blk_len + 5));
            if comp_len >= blk_len + 5 {
                bblob.push(0x80u8);
                bblob.extend_from_slice(&(blk_len as u32).to_le_bytes());
                bblob.extend_from_slice(blk);
            } else {
                bblob.push(0x00u8);
                bblob.extend_from_slice(&(blk_len as u32).to_le_bytes());
                bblob.extend_from_slice(&num_epochs.to_le_bytes());
                for &m in &meta {
                    bblob.extend_from_slice(&m.to_le_bytes());
                }
                bblob.extend_from_slice(&(cmd_w.len() as u32).to_le_bytes());
                bblob.extend_from_slice(&(lit_w.len() as u32).to_le_bytes());
                bblob.extend_from_slice(&(ohi_w.len() as u32).to_le_bytes());
                bblob.extend_from_slice(&(olo_w.len() as u32).to_le_bytes());
                bblob.extend_from_slice(&cmd_w);
                bblob.extend_from_slice(&lit_w);
                bblob.extend_from_slice(&ohi_w);
                bblob.extend_from_slice(&olo_w);
            }
            blk_blobs.push(bblob);
            blk_off = blk_end;
        }

        // Pack superblock: [dict_orig_len: u32][dict_wire_len: u32][n_blks: u16][blk_offs: (n_blks+1)*u32][dict_wire][blks...]
        let n_blks = blk_blobs.len();
        let blk_payload: usize = blk_blobs.iter().map(Vec::len).sum();
        let mut sb = Vec::with_capacity(10 + (n_blks + 1) * 4 + dict_wire.len() + blk_payload);
        sb.extend_from_slice(&(dict_len as u32).to_le_bytes());
        sb.extend_from_slice(&(dict_wire.len() as u32).to_le_bytes());
        sb.extend_from_slice(&(n_blks as u16).to_le_bytes());
        let mut off = 0u32;
        sb.extend_from_slice(&off.to_le_bytes());
        for b in &blk_blobs {
            off += b.len() as u32;
            sb.extend_from_slice(&off.to_le_bytes());
        }
        sb.extend_from_slice(&dict_wire);
        for b in &blk_blobs {
            sb.extend_from_slice(b);
        }
        sb_blobs.push(sb);
        sb_start = sb_end;
    }

    // Archive header: [total_orig: u64][lanes: u8][block_size: u32][epoch_size: u32][bps: u16][n_sbs: u32][sb_offs...]
    let n_sbs = sb_blobs.len();
    let total_sb_bytes: usize = sb_blobs.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(23 + (n_sbs + 1) * 4 + total_sb_bytes);
    out.extend_from_slice(&(src.len() as u64).to_le_bytes());
    out.push(lanes as u8);
    out.extend_from_slice(&(block_size as u32).to_le_bytes());
    out.extend_from_slice(&(epoch_size as u32).to_le_bytes());
    out.extend_from_slice(&(bps as u16).to_le_bytes());
    out.extend_from_slice(&(n_sbs as u32).to_le_bytes());
    let mut off = 0u32;
    out.extend_from_slice(&off.to_le_bytes());
    for sb in &sb_blobs {
        off += sb.len() as u32;
        out.extend_from_slice(&off.to_le_bytes());
    }
    for sb in &sb_blobs {
        out.extend_from_slice(sb);
    }
    out
}

#[derive(Clone, Copy, Default)]
struct WwLaneState {
    out_pos: usize,
    out_end: usize,
    cmd_i: usize,
    cmd_end: usize,
    lit_i: usize,
    lit_end: usize,
    off_i: usize,
    off_end: usize,
    reps: [u16; 3],
}

#[allow(clippy::too_many_arguments)]
fn decode_block_into(
    blk_wire: &[u8],
    lanes: usize,
    block_size: usize,
    epoch_size: usize,
    dict: &[u8],
    decoder: &mut ByteDecoder,
    cmds: &mut Vec<u8>,
    lits: &mut Vec<u8>,
    off_hi: &mut Vec<u8>,
    work_buf: &mut Vec<u8>,
) -> Result<usize> {
    lz_ensure!(blk_wire.len() >= 5, "truncated warpwave block");
    let flags = blk_wire[0];
    let blk_len = read_u32_le(blk_wire, 1) as usize;
    lz_ensure!(
        blk_len <= block_size,
        "warpwave block length exceeds block_size"
    );
    let dict_len = dict.len();

    let need = dict_len
        .checked_add(blk_len)
        .and_then(|n| n.checked_add(64))
        .ok_or_else(|| lz_err!("warpwave work_buf size overflow"))?;
    work_buf.clear();
    work_buf
        .try_reserve(need)
        .map_err(|_| lz_err!("warpwave work_buf allocation failed"))?;
    work_buf.extend_from_slice(dict);
    work_buf.resize(need, 0);

    if (flags & 0x80) != 0 {
        let raw_end = 5usize
            .checked_add(blk_len)
            .ok_or_else(|| lz_err!("warpwave raw block offset overflow"))?;
        let raw = blk_wire
            .get(5..raw_end)
            .ok_or_else(|| lz_err!("truncated raw warpwave block"))?;
        work_buf[dict_len..dict_len + blk_len].copy_from_slice(raw);
        return Ok(blk_len);
    }

    let ep_bytes = blk_wire
        .get(5..7)
        .ok_or_else(|| lz_err!("truncated ww num_epochs"))?;
    let num_epochs = usize::from(read_u16_le(ep_bytes, 0));
    let mut pos = 7usize;
    let meta_bytes = num_epochs
        .checked_mul(lanes)
        .and_then(|n| n.checked_mul(6))
        .ok_or_else(|| lz_err!("ww meta size overflow"))?;
    let meta_end = pos
        .checked_add(meta_bytes)
        .ok_or_else(|| lz_err!("ww meta offset overflow"))?;
    let meta_slice = blk_wire
        .get(pos..meta_end)
        .ok_or_else(|| lz_err!("truncated ww meta"))?;
    pos = meta_end;

    let lens_end = pos
        .checked_add(16)
        .ok_or_else(|| lz_err!("ww stream lens offset overflow"))?;
    let lens = blk_wire
        .get(pos..lens_end)
        .ok_or_else(|| lz_err!("truncated ww stream lens"))?;
    pos = lens_end;
    let cmd_len = read_u32_le(lens, 0) as usize;
    let lit_len = read_u32_le(lens, 4) as usize;
    let ohi_len = read_u32_le(lens, 8) as usize;
    let olo_len = read_u32_le(lens, 12) as usize;

    let mut take = |len: usize, label: &str| -> Result<&[u8]> {
        let end = pos
            .checked_add(len)
            .ok_or_else(|| lz_err!("ww {label} offset overflow"))?;
        let slice = blk_wire
            .get(pos..end)
            .ok_or_else(|| lz_err!("ww {label} OOB"))?;
        pos = end;
        Ok(slice)
    };

    let cmd_w = take(cmd_len, "cmd_w")?;
    let lit_w = take(lit_len, "lit_w")?;
    let ohi_w = take(ohi_len, "ohi_w")?;
    let olo_w = take(olo_len, "olo_w")?;

    let decoded_cmds_len = decode_stream_into(cmd_w, decoder, cmds, 0)?;
    let decoded_lits_len = decode_stream_into(lit_w, decoder, lits, 32)?;
    let decoded_off_hi_len = decode_stream_into(ohi_w, decoder, off_hi, 0)?;
    let max_offs = decoded_off_hi_len.min(olo_w.len());

    let dst_base = work_buf.as_mut_ptr();
    let lit_ptr = lits.as_ptr();
    let mut lane_states = [WwLaneState::default(); 32];

    let mut cmd_cur = 0usize;
    let mut lit_cur = 0usize;
    let mut off_cur = 0usize;
    let mut meta_idx = 0usize;
    let mut ep_write = dict_len;
    let total_end = dict_len + blk_len;

    for _ep in 0..num_epochs {
        let ep_len = (total_end - ep_write).min(epoch_size);
        let base_lane = ep_len / lanes;
        let rem_lane = ep_len % lanes;

        let mut out_cur = ep_write;
        let mut active = 0usize;
        for l in 0..lanes {
            let llen = base_lane + usize::from(l < rem_lane);
            let mut read_meta_u16 = || -> usize {
                let v = usize::from(read_u16_le(meta_slice, meta_idx));
                meta_idx += 2;
                v
            };
            let c_n = read_meta_u16();
            let l_n = read_meta_u16();
            let o_n = read_meta_u16();

            let next_cmd = cmd_cur
                .checked_add(c_n)
                .ok_or_else(|| lz_err!("ww cmd cursor overflow"))?;
            let next_lit = lit_cur
                .checked_add(l_n)
                .ok_or_else(|| lz_err!("ww lit cursor overflow"))?;
            let next_off = off_cur
                .checked_add(o_n)
                .ok_or_else(|| lz_err!("ww off cursor overflow"))?;

            lz_ensure!(next_cmd <= decoded_cmds_len, "ww lane cmd OOB");
            lz_ensure!(next_lit <= decoded_lits_len, "ww lane lit OOB");
            lz_ensure!(next_off <= max_offs, "ww lane off OOB");

            lane_states[l] = WwLaneState {
                out_pos: out_cur,
                out_end: out_cur + llen,
                cmd_i: cmd_cur,
                cmd_end: next_cmd,
                lit_i: lit_cur,
                lit_end: next_lit,
                off_i: off_cur,
                off_end: next_off,
                reps: INIT_REPS,
            };
            if c_n > 0 {
                active += 1;
            }
            out_cur += llen;
            cmd_cur = next_cmd;
            lit_cur = next_lit;
            off_cur = next_off;
        }

        // Branchless fixed-width striped execution across all `lanes`!
        while active > 0 {
            for st in &mut lane_states[..lanes] {
                if st.cmd_i >= st.cmd_end {
                    continue;
                }
                // SAFETY: `st.cmd_i < st.cmd_end <= cmds_len <= cmds.len()` verified above.
                let cmd = unsafe { *cmds.get_unchecked(st.cmd_i) };
                st.cmd_i += 1;
                if st.cmd_i == st.cmd_end {
                    active -= 1;
                }

                let ll = (cmd & 0x03) as usize;
                if ll > 0 {
                    lz_ensure!(
                        ll <= st.lit_end - st.lit_i && ll <= st.out_end - st.out_pos,
                        "ww lit OOB"
                    );
                    unsafe {
                        if st.out_end - st.out_pos >= ll + 16 {
                            wildcopy_16(dst_base.add(st.out_pos), lit_ptr.add(st.lit_i), ll);
                        } else {
                            core::ptr::copy_nonoverlapping(
                                lit_ptr.add(st.lit_i),
                                dst_base.add(st.out_pos),
                                ll,
                            );
                        }
                    }
                    st.lit_i += ll;
                    st.out_pos += ll;
                }

                let ml_code = ((cmd >> 2) & 0x0F) as usize;
                if ml_code > 0 {
                    let ml = ml_code + 3;
                    let off_mode = cmd >> 6;
                    let offset = match off_mode {
                        0 => st.reps[0] as usize,
                        1 => {
                            st.reps.swap(0, 1);
                            st.reps[0] as usize
                        }
                        2 => {
                            let t = st.reps[2];
                            st.reps[2] = st.reps[1];
                            st.reps[1] = st.reps[0];
                            st.reps[0] = t;
                            t as usize
                        }
                        _ => {
                            lz_ensure!(st.off_i < st.off_end, "ww offset OOB");
                            // SAFETY: `st.off_i < st.off_end <= max_offs <= min(off_hi.len(), olo_w.len())`.
                            let hi = u16::from(unsafe { *off_hi.get_unchecked(st.off_i) });
                            let lo = u16::from(unsafe { *olo_w.get_unchecked(st.off_i) });
                            st.off_i += 1;
                            let o = ((hi << 8) | lo)
                                .checked_add(1)
                                .ok_or_else(|| lz_err!("ww offset overflow"))?;
                            st.reps[2] = st.reps[1];
                            st.reps[1] = st.reps[0];
                            st.reps[0] = o;
                            o as usize
                        }
                    };
                    lz_ensure!(
                        offset > 0 && offset <= st.out_pos && ml <= st.out_end - st.out_pos,
                        "ww match OOB"
                    );
                    unsafe {
                        if st.out_end - st.out_pos >= ml + 16 {
                            copy_match_simd(dst_base.add(st.out_pos), offset, ml);
                        } else {
                            let mut d = dst_base.add(st.out_pos);
                            let mut s = d.sub(offset);
                            for _ in 0..ml {
                                *d = *s;
                                d = d.add(1);
                                s = s.add(1);
                            }
                        }
                    }
                    st.out_pos += ml;
                }
            }
        }

        for st in &lane_states[..lanes] {
            let rem = st.lit_end - st.lit_i;
            lz_ensure_eq!(rem, st.out_end - st.out_pos, "ww lane tail mismatch");
            if rem > 0 {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        lit_ptr.add(st.lit_i),
                        dst_base.add(st.out_pos),
                        rem,
                    );
                }
            }
        }

        ep_write += ep_len;
    }

    lz_ensure_eq!(ep_write, total_end, "ww block epoch length mismatch");
    Ok(blk_len)
}

/// Random-access reader for a `WarpWave` archive (O(1) single-block 64 KiB decode + full decode).
pub struct WarpWaveReader<'a> {
    src: &'a [u8],
    total_orig: usize,
    lanes: usize,
    block_size: usize,
    epoch_size: usize,
    bps: usize,
    n_sbs: usize,
    sb_data_base: usize,
}

impl<'a> WarpWaveReader<'a> {
    pub fn from_bytes(src: &'a [u8]) -> Result<Self> {
        lz_ensure!(src.len() >= 23, "truncated warpwave header");
        let total_orig_u64 = read_u64_le(src, 0);
        let total_orig =
            usize::try_from(total_orig_u64).map_err(|_| lz_err!("warpwave total_orig overflow"))?;
        let lanes = src[8] as usize;
        let block_size = read_u32_le(src, 9) as usize;
        let epoch_size = read_u32_le(src, 13) as usize;
        let bps = usize::from(read_u16_le(src, 17));
        let n_sbs = read_u32_le(src, 19) as usize;

        lz_ensure!(lanes > 0 && lanes <= 32, "invalid warpwave lane count");
        lz_ensure!(block_size > 0, "warpwave block_size must be non-zero");
        lz_ensure!(epoch_size > 0, "warpwave epoch_size must be non-zero");
        lz_ensure!(bps > 0, "warpwave blocks_per_superblock must be non-zero");

        let sb_data_base = n_sbs
            .checked_add(1)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(23))
            .ok_or_else(|| lz_err!("warpwave sb table size overflow"))?;
        lz_ensure!(src.len() >= sb_data_base, "truncated warpwave sb table");

        let payload_len = src.len() - sb_data_base;
        let mut prev_off = 0usize;
        for i in 0..=n_sbs {
            let off = read_u32_le(src, 23 + i * 4) as usize;
            lz_ensure!(
                off >= prev_off && off <= payload_len,
                "invalid warpwave superblock offset at index {i}"
            );
            prev_off = off;
        }

        Ok(Self {
            src,
            total_orig,
            lanes,
            block_size,
            epoch_size,
            bps,
            n_sbs,
            sb_data_base,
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

    fn sb_slice(&self, sb_idx: usize) -> Result<&'a [u8]> {
        lz_ensure!(sb_idx < self.n_sbs, "warpwave superblock index OOB");
        let s = read_u32_le(self.src, 23 + sb_idx * 4) as usize;
        let e = read_u32_le(self.src, 27 + sb_idx * 4) as usize;
        let start = self
            .sb_data_base
            .checked_add(s)
            .ok_or_else(|| lz_err!("warpwave sb slice offset overflow"))?;
        let end = self
            .sb_data_base
            .checked_add(e)
            .ok_or_else(|| lz_err!("warpwave sb slice offset overflow"))?;
        self.src
            .get(start..end)
            .ok_or_else(|| lz_err!("warpwave sb slice OOB"))
    }

    fn parse_sb_header(sb: &'a [u8]) -> Result<(usize, usize, usize, &'a [u8])> {
        lz_ensure!(sb.len() >= 10, "truncated ww sb");
        let dict_orig_len = read_u32_le(sb, 0) as usize;
        let dict_wire_len = read_u32_le(sb, 4) as usize;
        let n_blks = usize::from(read_u16_le(sb, 8));
        let tbl_end = n_blks
            .checked_add(1)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(10))
            .ok_or_else(|| lz_err!("ww sb block table size overflow"))?;
        let blk_base = tbl_end
            .checked_add(dict_wire_len)
            .ok_or_else(|| lz_err!("ww dict offset overflow"))?;
        lz_ensure!(blk_base <= sb.len(), "ww dict OOB");
        let dict_wire = &sb[tbl_end..blk_base];
        Ok((dict_orig_len, n_blks, blk_base, dict_wire))
    }

    fn sb_block_slice(sb: &'a [u8], blk_base: usize, bi: usize) -> Result<&'a [u8]> {
        let bs = read_u32_le(sb, 10 + bi * 4) as usize;
        let be = read_u32_le(sb, 14 + bi * 4) as usize;
        let start = blk_base
            .checked_add(bs)
            .ok_or_else(|| lz_err!("ww blk offset overflow"))?;
        let end = blk_base
            .checked_add(be)
            .ok_or_else(|| lz_err!("ww blk offset overflow"))?;
        sb.get(start..end).ok_or_else(|| lz_err!("ww blk OOB"))
    }

    /// O(1) random-access decode of a single independent 64 KiB block!
    pub fn decompress_block(&self, global_blk_idx: usize) -> Result<Vec<u8>> {
        lz_ensure!(global_blk_idx < self.num_blocks(), "ww block idx OOB");
        let sb_idx = global_blk_idx / self.bps;
        let local_blk = global_blk_idx % self.bps;
        let sb = self.sb_slice(sb_idx)?;
        let (dict_orig_len, n_blks, blk_base, dict_wire) = Self::parse_sb_header(sb)?;
        lz_ensure!(local_blk < n_blks, "ww block idx OOB");
        let dict = if dict_orig_len > 0 {
            let d = super::kraken::decompress(dict_wire)?;
            lz_ensure_eq!(d.len(), dict_orig_len, "ww dict length mismatch");
            d
        } else {
            Vec::new()
        };
        let blk_wire = Self::sb_block_slice(sb, blk_base, local_blk)?;

        let mut decoder = ByteDecoder::new();
        let mut cmds = Vec::new();
        let mut lits = Vec::new();
        let mut off_hi = Vec::new();
        let mut work_buf = Vec::new();
        let blk_len = decode_block_into(
            blk_wire,
            self.lanes,
            self.block_size,
            self.epoch_size,
            &dict,
            &mut decoder,
            &mut cmds,
            &mut lits,
            &mut off_hi,
            &mut work_buf,
        )?;
        Ok(work_buf[dict.len()..dict.len() + blk_len].to_vec())
    }

    pub fn decompress_all(&self) -> Result<Vec<u8>> {
        if self.total_orig == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        let initial_cap = self.total_orig.min(self.src.len().saturating_mul(64));
        out.try_reserve(initial_cap)
            .map_err(|_| lz_err!("warpwave output allocation failed"))?;
        let mut decoder = ByteDecoder::new();
        let mut cmds = Vec::new();
        let mut lits = Vec::new();
        let mut off_hi = Vec::new();
        let mut work_buf = Vec::new();

        for sb_idx in 0..self.n_sbs {
            let sb = self.sb_slice(sb_idx)?;
            let (dict_orig_len, n_blks, blk_base, dict_wire) = Self::parse_sb_header(sb)?;
            let dict = if dict_orig_len > 0 {
                let d = super::kraken::decompress(dict_wire)?;
                lz_ensure_eq!(d.len(), dict_orig_len, "ww dict length mismatch");
                d
            } else {
                Vec::new()
            };

            for bi in 0..n_blks {
                let blk_wire = Self::sb_block_slice(sb, blk_base, bi)?;
                let blk_len = decode_block_into(
                    blk_wire,
                    self.lanes,
                    self.block_size,
                    self.epoch_size,
                    &dict,
                    &mut decoder,
                    &mut cmds,
                    &mut lits,
                    &mut off_hi,
                    &mut work_buf,
                )?;
                let new_len = out
                    .len()
                    .checked_add(blk_len)
                    .ok_or_else(|| lz_err!("warpwave output size overflow"))?;
                lz_ensure!(
                    new_len <= self.total_orig,
                    "warpwave output exceeds total_orig"
                );
                out.extend_from_slice(&work_buf[dict.len()..dict.len() + blk_len]);
            }
        }
        lz_ensure_eq!(out.len(), self.total_orig, "warpwave total length mismatch");
        Ok(out)
    }
}

pub fn decompress(src: &[u8]) -> Result<Vec<u8>> {
    WarpWaveReader::from_bytes(src)?.decompress_all()
}
