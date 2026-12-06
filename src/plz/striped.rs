// SPDX-License-Identifier: Apache-2.0

//! Striped Multi-Lane LZ (`N = 8 / 16 / 32` lanes) with **Epoch-Wavefront Shared History**
//! and a **single shared PIVCO entropy backend**.
//!
//! Designed for both:
//! - **CPU ILP / SIMD**: `N` independent LZ decode cursors interleaved in lockstep, hiding
//!   L1/L2 load-to-store forwarding stalls.
//! - **GPU / CUDA Warp Parallelism (Vortex)**: `N = 32` lanes map 1-to-1 to a 32-thread CUDA warp.
//!
//! ### How Epoch-Wavefront Shared History Solves the Small-Window Ratio Loss
//! Naively slicing a 64 KiB block into 32 × 2 KiB independent lanes destroys compression ratio
//! because each lane only sees a 2 KiB window.
//!
//! Instead, we divide the stream into **Epochs** (e.g., 16 KiB or 32 KiB) and split each epoch
//! across `N` lanes:
//! - During epoch `e`, lane `k` may match against:
//!   1. Its **own already-emitted bytes** in epoch `e` (`lane_start..pos`), OR
//!   2. **Any byte from prior completed epochs** (`min_win..epoch_start`) — which is 100%
//!      **read-only** during epoch `e`!
//! - It NEVER references another lane's in-flight bytes (`epoch_start..lane_start`).
//! - Result: **zero data race**, **zero address translation** (standard `dst[pos - offset]`),
//!   1 single barrier (`__syncwarp()`) per epoch, and a full **64 KiB shared history window**!
//!
//! All `N` lanes share **one** PIVCO entropy backend (`cmds`, `lits`, `off_hi`) so there is
//! zero per-lane tree/header bloat.

use pivco::{ByteDecoder, ByteOptions};

use crate::Result;
use crate::error::{lz_ensure, lz_ensure_eq, lz_err};

use super::simd_copy::{copy_match_simd, wildcopy_16};

const MIN_MATCH: usize = 4;
const MAX_WIN: usize = 65_535;
const HASH_BITS: usize = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;
const INIT_REPS: [u16; 3] = [1, 4, 8];

#[derive(Clone, Copy, Debug)]
pub struct StripedOptions {
    /// Number of parallel striped lanes (typically 8, 16, or 32).
    pub lanes: usize,
    /// Bytes per wavefront epoch (e.g., 16 KiB or 32 KiB).
    pub epoch_size: usize,
    /// Bytes per PIVCO-compressed super-chunk (e.g., 64 KiB or 256 KiB).
    pub chunk_size: usize,
}

impl StripedOptions {
    #[must_use]
    pub fn lanes8() -> Self {
        Self {
            lanes: 8,
            epoch_size: 16 * 1024,
            chunk_size: 256 * 1024,
        }
    }

    #[must_use]
    pub fn lanes16() -> Self {
        Self {
            lanes: 16,
            epoch_size: 32 * 1024,
            chunk_size: 256 * 1024,
        }
    }

    #[must_use]
    pub fn lanes32() -> Self {
        Self {
            lanes: 32,
            epoch_size: 32 * 1024,
            chunk_size: 256 * 1024,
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

#[inline]
fn push_varlen(dst: &mut Vec<u8>, v: usize) {
    if v < 255 {
        dst.push(v as u8);
    } else {
        dst.push(255);
        dst.extend_from_slice(&((v - 255) as u16).to_le_bytes());
    }
}

#[inline]
fn read_varlen(src: &[u8], idx: &mut usize) -> Result<usize> {
    let b = *src.get(*idx).ok_or_else(|| lz_err!("striped varlen OOB"))?;
    *idx += 1;
    if b < 255 {
        Ok(usize::from(b))
    } else {
        let lo = *src
            .get(*idx)
            .ok_or_else(|| lz_err!("striped varlen u16 OOB"))?;
        let hi = *src
            .get(*idx + 1)
            .ok_or_else(|| lz_err!("striped varlen u16 OOB"))?;
        *idx += 2;
        Ok(255 + usize::from(u16::from_le_bytes([lo, hi])))
    }
}

/// 2-way 4B hash table storing recent positions (used for shared read-only epoch history + lane local).
struct HistoryHash {
    slots: Vec<[u32; 2]>,
}

impl HistoryHash {
    fn new() -> Self {
        Self {
            slots: vec![[u32::MAX; 2]; HASH_SIZE],
        }
    }

    #[inline]
    fn insert(&mut self, src: &[u8], pos: usize) {
        let h = hash4(read_u32_le(src, pos));
        let s = &mut self.slots[h];
        s[1] = s[0];
        s[0] = pos as u32;
    }

    #[inline]
    fn probe_legal(
        &self,
        src: &[u8],
        pos: usize,
        min_pos: usize,
        epoch_start: usize,
        lane_start: usize,
        limit: usize,
    ) -> Option<(usize, u16)> {
        let v = read_u32_le(src, pos);
        let s = self.slots[hash4(v)];
        let mut best_len = 0usize;
        let mut best_off = 0u16;
        for &cand in &s {
            if cand == u32::MAX {
                break;
            }
            let c = cand as usize;
            // Wavefront legality: either strictly before epoch_start (read-only history,
            // match MUST NOT cross epoch_start into another lane's in-flight slice!)
            // OR within this lane's own already-emitted prefix (lane_start..pos).
            if c >= min_pos && c < pos && (c < epoch_start || c >= lane_start) {
                let off = pos - c;
                let legal_limit = if c < epoch_start {
                    limit.min(pos + (epoch_start - c))
                } else {
                    limit
                };
                if off <= MAX_WIN && pos + 4 <= legal_limit && read_u32_le(src, c) == v {
                    let mlen = 4 + match_len_at(src, c + 4, pos + 4, legal_limit);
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
struct LaneStreams {
    cmds: Vec<u8>,
    lits: Vec<u8>,
    off_hi: Vec<u8>,
    off_lo: Vec<u8>,
    ll_extra: Vec<u8>,
    ml_extra: Vec<u8>,
}

/// Encode one lane `[lane_start..lane_end)` using read-only `shared_hist` (`0..epoch_start`)
/// plus a tiny L1 local hash table (`local_ht`) for intra-lane matches.
fn encode_lane(
    src: &[u8],
    lane_start: usize,
    lane_end: usize,
    epoch_start: usize,
    shared_hist: &HistoryHash,
    local_ht: &mut [u32; 2048],
    out: &mut LaneStreams,
) {
    out.cmds.clear();
    out.lits.clear();
    out.off_hi.clear();
    out.off_lo.clear();
    out.ll_extra.clear();
    out.ml_extra.clear();

    if lane_end <= lane_start {
        return;
    }
    let min_pos = lane_start.saturating_sub(MAX_WIN);
    if lane_end - lane_start <= 8 {
        out.lits.extend_from_slice(&src[lane_start..lane_end]);
        return;
    }

    local_ht.fill(u32::MAX);
    let mut reps = INIT_REPS;
    let limit = lane_end - 4;
    let mut anchor = lane_start;
    let mut pos = lane_start;

    while pos < limit {
        let v = read_u32_le(src, pos);
        let mut best_len = 0usize;
        let mut best_off = 0u16;
        let mut best_mode = 3u8; // 0..2 = rep, 3 = new

        // 1. Check 3 repeat offsets (legality: c < epoch_start [without crossing epoch_start] || c >= lane_start)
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
                    if pos + 4 <= legal_limit && read_u32_le(src, c) == v {
                        let mlen = 4 + match_len_at(src, c + 4, pos + 4, legal_limit);
                        if mlen > best_len {
                            best_len = mlen;
                            best_off = r;
                            best_mode = ri as u8;
                        }
                    }
                }
            }
        }

        // 2. Check intra-lane tiny L1 hash table
        let lh = (v.wrapping_mul(2_654_435_761) >> 21) as usize;
        let lc = local_ht[lh];
        local_ht[lh] = pos as u32;
        if lc != u32::MAX {
            let c = lc as usize;
            if c >= lane_start && c < pos && (pos - c) <= MAX_WIN && read_u32_le(src, c) == v {
                let mlen = 4 + match_len_at(src, c + 4, pos + 4, lane_end);
                if mlen > best_len + usize::from(best_mode < 3) {
                    best_len = mlen;
                    best_off = (pos - c) as u16;
                    best_mode = 3;
                }
            }
        }

        // 3. Check shared read-only prior-epoch history hash table
        if let Some((hlen, hoff)) =
            shared_hist.probe_legal(src, pos, min_pos, epoch_start, lane_start, lane_end)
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

        // Emit sequence: cmd = (ll_code: 3b) | (ml_code: 3b << 3) | (off_mode: 2b << 6)
        let ll = pos - anchor;
        out.lits.extend_from_slice(&src[anchor..pos]);
        let ll_code = if ll < 7 {
            ll as u8
        } else {
            push_varlen(&mut out.ll_extra, ll - 7);
            7u8
        };
        let ml_code = if best_len < MIN_MATCH + 7 {
            (best_len - MIN_MATCH) as u8
        } else {
            push_varlen(&mut out.ml_extra, best_len - (MIN_MATCH + 7));
            7u8
        };

        // Check if best_off matches a rep (even if found via hash)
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

        out.cmds.push(ll_code | (ml_code << 3) | (off_mode << 6));

        let end_pos = pos + best_len;
        if best_len <= 16 {
            for p in (pos + 1)..end_pos.min(limit) {
                let h = (read_u32_le(src, p).wrapping_mul(2_654_435_761) >> 21) as usize;
                local_ht[h] = p as u32;
            }
        }
        pos = end_pos;
        anchor = pos;
    }

    out.lits.extend_from_slice(&src[anchor..lane_end]);
}

#[inline]
fn encode_stream(data: &[u8]) -> Vec<u8> {
    if data.len() < 32 {
        let mut out = Vec::with_capacity(1 + data.len());
        out.push(0);
        out.extend_from_slice(data);
        return out;
    }
    if data.len() <= 8_192
        && let Some(h) = super::small_huff::encode(data)
        && h.len() + 1 < data.len()
    {
        let mut out = Vec::with_capacity(1 + h.len());
        out.push(2);
        out.extend_from_slice(&h);
        return out;
    }
    if let Ok(ph) = pivco::compress_bytes(data, ByteOptions::ph())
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
        .ok_or_else(|| lz_err!("empty striped stream"))?;
    match mode {
        0 => {
            let out_cap = payload
                .len()
                .checked_add(slack)
                .ok_or_else(|| lz_err!("striped stream size overflow"))?;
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
                .ok_or_else(|| lz_err!("striped stream size overflow"))?;
            out.clear();
            out.resize(out_cap, 0);
            decoder
                .decompress_into(payload, &mut out[..dec_len])
                .map_err(|e| lz_err!("pivco decode: {e}"))?;
            Ok(dec_len)
        }
        2 => super::small_huff::decode_into(payload, out, slack),
        _ => Err(lz_err!("unknown striped mode {mode}")),
    }
}

#[must_use]
pub fn compress(src: &[u8], opts: StripedOptions) -> Vec<u8> {
    let lanes = opts.lanes.clamp(1, 32);
    // Keep per-lane length <= u16::MAX so all per-lane metadata fields fit in u16.
    let max_epoch = lanes.saturating_mul(usize::from(u16::MAX));
    let epoch_size = opts.epoch_size.clamp(lanes * 64, max_epoch);
    let max_chunk = epoch_size.saturating_mul(usize::from(u16::MAX));
    let chunk_size = opts.chunk_size.clamp(epoch_size, max_chunk);

    let mut out = Vec::with_capacity(src.len() / 2 + 64);
    out.extend_from_slice(&(src.len() as u64).to_le_bytes());
    out.push(lanes as u8);
    out.extend_from_slice(&(epoch_size as u32).to_le_bytes());
    if src.is_empty() {
        return out;
    }

    let mut shared_hist = HistoryHash::new();
    let mut local_ht = [u32::MAX; 2048];
    let mut lane_bufs: Vec<LaneStreams> = (0..lanes).map(|_| LaneStreams::default()).collect();

    let mut chunk_start = 0usize;
    while chunk_start < src.len() {
        let chunk_end = (chunk_start + chunk_size).min(src.len());
        let chunk_len = chunk_end - chunk_start;

        // Gather all epochs inside this super-chunk into 1 shared set of streams!
        let mut all_cmds = Vec::with_capacity(chunk_len / 8);
        let mut all_lits = Vec::with_capacity(chunk_len / 2);
        let mut all_off_hi = Vec::with_capacity(chunk_len / 16);
        let mut all_off_lo = Vec::with_capacity(chunk_len / 16);
        let mut all_lit_extra = Vec::new();
        let mut all_match_extra = Vec::new();
        // Per-epoch, per-lane metadata: (cmd_count: u16, lit_len: u16, off_count: u16, ll_ex_len: u16, ml_ex_len: u16)
        let mut meta: Vec<u16> = Vec::new();
        let mut num_epochs = 0u16;

        let mut epoch_start = chunk_start;
        while epoch_start < chunk_end {
            let epoch_end = (epoch_start + epoch_size).min(chunk_end);
            let epoch_len = epoch_end - epoch_start;
            let base_lane = epoch_len / lanes;
            let rem_lane = epoch_len % lanes;

            let mut cur = epoch_start;
            for l in 0..lanes {
                let llen = base_lane + usize::from(l < rem_lane);
                let l_end = cur + llen;
                encode_lane(
                    src,
                    cur,
                    l_end,
                    epoch_start,
                    &shared_hist,
                    &mut local_ht,
                    &mut lane_bufs[l],
                );
                cur = l_end;
            }

            // Record lane counts & append lane streams in contiguous per-lane slices
            // (so CPU/GPU decoder gets exact direct pointers for all N lanes with zero scanning!)
            for lb in &lane_bufs {
                meta.push(lb.cmds.len() as u16);
                meta.push(lb.lits.len() as u16);
                meta.push(lb.off_hi.len() as u16);
                meta.push(lb.ll_extra.len() as u16);
                meta.push(lb.ml_extra.len() as u16);
                all_cmds.extend_from_slice(&lb.cmds);
                all_lits.extend_from_slice(&lb.lits);
                all_off_hi.extend_from_slice(&lb.off_hi);
                all_off_lo.extend_from_slice(&lb.off_lo);
                all_lit_extra.extend_from_slice(&lb.ll_extra);
                all_match_extra.extend_from_slice(&lb.ml_extra);
            }

            // Commit this completed epoch into the shared read-only history hash for future epochs!
            let ins_limit = epoch_end.saturating_sub(4);
            let mut p = epoch_start;
            while p < ins_limit {
                shared_hist.insert(src, p);
                p += 2; // step=2 keeps encode super fast while covering every 4B match within ±1B!
            }

            num_epochs += 1;
            epoch_start = epoch_end;
        }

        let cmd_w = encode_stream(&all_cmds);
        let lit_w = encode_stream(&all_lits);
        let ohi_w = encode_stream(&all_off_hi);
        let olo_w = all_off_lo; // raw low byte (uniform distribution -> zero encode/decode cost!)
        let lle_w = encode_stream(&all_lit_extra);
        let mle_w = encode_stream(&all_match_extra);

        let meta_bytes = meta.len() * 2;
        let comp_total = 1
            + 4
            + 2
            + meta_bytes
            + 24
            + cmd_w.len()
            + lit_w.len()
            + ohi_w.len()
            + olo_w.len()
            + lle_w.len()
            + mle_w.len();

        if comp_total >= chunk_len + 5 {
            out.push(0x80u8);
            out.extend_from_slice(&(chunk_len as u32).to_le_bytes());
            out.extend_from_slice(&src[chunk_start..chunk_end]);
        } else {
            out.push(0x00u8);
            out.extend_from_slice(&(chunk_len as u32).to_le_bytes());
            out.extend_from_slice(&num_epochs.to_le_bytes());
            for &m in &meta {
                out.extend_from_slice(&m.to_le_bytes());
            }
            out.extend_from_slice(&(cmd_w.len() as u32).to_le_bytes());
            out.extend_from_slice(&(lit_w.len() as u32).to_le_bytes());
            out.extend_from_slice(&(ohi_w.len() as u32).to_le_bytes());
            out.extend_from_slice(&(olo_w.len() as u32).to_le_bytes());
            out.extend_from_slice(&(lle_w.len() as u32).to_le_bytes());
            out.extend_from_slice(&(mle_w.len() as u32).to_le_bytes());
            out.extend_from_slice(&cmd_w);
            out.extend_from_slice(&lit_w);
            out.extend_from_slice(&ohi_w);
            out.extend_from_slice(&olo_w);
            out.extend_from_slice(&lle_w);
            out.extend_from_slice(&mle_w);
        }

        chunk_start = chunk_end;
    }

    out
}

#[derive(Clone, Copy, Default)]
struct LaneState {
    out_pos: usize,
    out_end: usize,
    cmd_i: usize,
    cmd_end: usize,
    lit_i: usize,
    lit_end: usize,
    off_i: usize,
    off_end: usize,
    lle_i: usize,
    mle_i: usize,
    reps: [u16; 3],
}

pub fn decompress(src: &[u8]) -> Result<Vec<u8>> {
    lz_ensure!(src.len() >= 13, "truncated striped archive");
    let total_orig_u64 = read_u64_le(src, 0);
    let total_orig =
        usize::try_from(total_orig_u64).map_err(|_| lz_err!("striped total_orig overflow"))?;
    let lanes = src[8] as usize;
    let epoch_size = read_u32_le(src, 9) as usize;
    if total_orig == 0 {
        return Ok(Vec::new());
    }
    lz_ensure!(lanes > 0 && lanes <= 32, "invalid lane count");
    lz_ensure!(epoch_size > 0, "striped epoch_size must be non-zero");

    let _ = total_orig
        .checked_add(64)
        .ok_or_else(|| lz_err!("striped output size overflow"))?;
    let mut dst = Vec::new();
    let initial_cap = total_orig
        .min(src.len().saturating_mul(64))
        .saturating_add(64);
    dst.try_reserve(initial_cap)
        .map_err(|_| lz_err!("striped output allocation failed"))?;

    let mut decoder = ByteDecoder::new();
    let mut cmds = Vec::new();
    let mut lits = Vec::new();
    let mut off_hi = Vec::new();
    let mut ll_extra = Vec::new();
    let mut ml_extra = Vec::new();

    let mut pos = 13usize;
    let mut chunk_write = 0usize;
    let mut lane_states = [LaneState::default(); 32];

    while chunk_write < total_orig {
        let flags = *src
            .get(pos)
            .ok_or_else(|| lz_err!("truncated striped chunk"))?;
        pos += 1;
        let chunk_len_end = pos
            .checked_add(4)
            .ok_or_else(|| lz_err!("striped offset overflow"))?;
        let chunk_len_bytes = src
            .get(pos..chunk_len_end)
            .ok_or_else(|| lz_err!("truncated striped chunk len"))?;
        let chunk_len = read_u32_le(chunk_len_bytes, 0) as usize;
        pos = chunk_len_end;

        lz_ensure!(chunk_len > 0, "striped zero chunk_len");
        let chunk_end = chunk_write
            .checked_add(chunk_len)
            .ok_or_else(|| lz_err!("striped chunk_end overflow"))?;
        lz_ensure!(chunk_end <= total_orig, "striped chunk exceeds total_orig");

        if (flags & 0x80) != 0 {
            let raw_end = pos
                .checked_add(chunk_len)
                .ok_or_else(|| lz_err!("striped raw chunk offset overflow"))?;
            let raw = src
                .get(pos..raw_end)
                .ok_or_else(|| lz_err!("truncated raw striped chunk"))?;
            let need = chunk_end
                .checked_add(64)
                .ok_or_else(|| lz_err!("striped output size overflow"))?;
            if dst.len() < need {
                dst.try_reserve(need - dst.len())
                    .map_err(|_| lz_err!("striped output allocation failed"))?;
                dst.resize(need, 0);
            }
            dst[chunk_write..chunk_end].copy_from_slice(raw);
            pos = raw_end;
            chunk_write = chunk_end;
            continue;
        }

        let ep_end_off = pos
            .checked_add(2)
            .ok_or_else(|| lz_err!("striped offset overflow"))?;
        let ep_bytes = src
            .get(pos..ep_end_off)
            .ok_or_else(|| lz_err!("truncated num_epochs"))?;
        let num_epochs = usize::from(read_u16_le(ep_bytes, 0));
        pos = ep_end_off;

        let meta_bytes = num_epochs
            .checked_mul(lanes)
            .and_then(|n| n.checked_mul(10))
            .ok_or_else(|| lz_err!("striped meta size overflow"))?;
        let meta_end = pos
            .checked_add(meta_bytes)
            .ok_or_else(|| lz_err!("striped meta offset overflow"))?;
        let meta_slice = src
            .get(pos..meta_end)
            .ok_or_else(|| lz_err!("truncated striped meta"))?;
        pos = meta_end;

        let need = chunk_end
            .checked_add(64)
            .ok_or_else(|| lz_err!("striped output size overflow"))?;
        if dst.len() < need {
            dst.try_reserve(need - dst.len())
                .map_err(|_| lz_err!("striped output allocation failed"))?;
            dst.resize(need, 0);
        }

        let stream_lens_end = pos
            .checked_add(24)
            .ok_or_else(|| lz_err!("striped stream lens offset overflow"))?;
        let lens_slice = src
            .get(pos..stream_lens_end)
            .ok_or_else(|| lz_err!("truncated striped stream lens"))?;
        pos = stream_lens_end;
        let cmd_len = read_u32_le(lens_slice, 0) as usize;
        let lit_len = read_u32_le(lens_slice, 4) as usize;
        let ohi_len = read_u32_le(lens_slice, 8) as usize;
        let olo_len = read_u32_le(lens_slice, 12) as usize;
        let lle_len = read_u32_le(lens_slice, 16) as usize;
        let mle_len = read_u32_le(lens_slice, 20) as usize;

        let mut take = |len: usize, label: &str| -> Result<&[u8]> {
            let end = pos
                .checked_add(len)
                .ok_or_else(|| lz_err!("striped {label} offset overflow"))?;
            let slice = src
                .get(pos..end)
                .ok_or_else(|| lz_err!("truncated {label}"))?;
            pos = end;
            Ok(slice)
        };

        let cmd_w = take(cmd_len, "cmd_w")?;
        let lit_w = take(lit_len, "lit_w")?;
        let ohi_w = take(ohi_len, "ohi_w")?;
        let olo_w = take(olo_len, "olo_w")?;
        let lle_w = take(lle_len, "lle_w")?;
        let mle_w = take(mle_len, "mle_w")?;

        let decoded_cmds_len = decode_stream_into(cmd_w, &mut decoder, &mut cmds, 0)?;
        let decoded_lits_len = decode_stream_into(lit_w, &mut decoder, &mut lits, 32)?;
        let decoded_off_hi_len = decode_stream_into(ohi_w, &mut decoder, &mut off_hi, 0)?;
        let _ = decode_stream_into(lle_w, &mut decoder, &mut ll_extra, 0)?;
        let _ = decode_stream_into(mle_w, &mut decoder, &mut ml_extra, 0)?;
        let max_offs = decoded_off_hi_len.min(olo_w.len());

        let dst_base = dst.as_mut_ptr();
        let lit_ptr = lits.as_ptr();

        let mut cmd_cur = 0usize;
        let mut lit_cur = 0usize;
        let mut off_cur = 0usize;
        let mut lle_cur = 0usize;
        let mut mle_cur = 0usize;
        let mut meta_idx = 0usize;
        let mut epoch_write = chunk_write;

        for _ep in 0..num_epochs {
            let epoch_len = (chunk_end - epoch_write).min(epoch_size);
            let base_lane = epoch_len / lanes;
            let rem_lane = epoch_len % lanes;

            let mut out_cur = epoch_write;
            let mut active = 0usize;
            for l in 0..lanes {
                let llen = base_lane + usize::from(l < rem_lane);
                let mut read_meta_u16 = || -> usize {
                    let v = usize::from(read_u16_le(meta_slice, meta_idx));
                    meta_idx += 2;
                    v
                };
                let cmd_count = read_meta_u16();
                let lit_count = read_meta_u16();
                let off_count = read_meta_u16();
                let lit_ex_count = read_meta_u16();
                let match_ex_count = read_meta_u16();

                let next_cmd = cmd_cur
                    .checked_add(cmd_count)
                    .ok_or_else(|| lz_err!("striped cmd cursor overflow"))?;
                let next_lit = lit_cur
                    .checked_add(lit_count)
                    .ok_or_else(|| lz_err!("striped lit cursor overflow"))?;
                let next_off = off_cur
                    .checked_add(off_count)
                    .ok_or_else(|| lz_err!("striped off cursor overflow"))?;
                let next_lit_ex = lle_cur
                    .checked_add(lit_ex_count)
                    .ok_or_else(|| lz_err!("striped lle cursor overflow"))?;
                let next_match_ex = mle_cur
                    .checked_add(match_ex_count)
                    .ok_or_else(|| lz_err!("striped mle cursor overflow"))?;

                lz_ensure!(next_cmd <= decoded_cmds_len, "striped lane cmd OOB");
                lz_ensure!(next_lit <= decoded_lits_len, "striped lane lit OOB");
                lz_ensure!(next_off <= max_offs, "striped lane off OOB");
                lz_ensure!(next_lit_ex <= ll_extra.len(), "striped lane lle OOB");
                lz_ensure!(next_match_ex <= ml_extra.len(), "striped lane mle OOB");

                lane_states[l] = LaneState {
                    out_pos: out_cur,
                    out_end: out_cur + llen,
                    cmd_i: cmd_cur,
                    cmd_end: next_cmd,
                    lit_i: lit_cur,
                    lit_end: next_lit,
                    off_i: off_cur,
                    off_end: next_off,
                    lle_i: lle_cur,
                    mle_i: mle_cur,
                    reps: INIT_REPS,
                };
                if cmd_count > 0 {
                    active += 1;
                }
                out_cur += llen;
                cmd_cur = next_cmd;
                lit_cur = next_lit;
                off_cur = next_off;
                lle_cur = next_lit_ex;
                mle_cur = next_match_ex;
            }

            // Lockstep striped execution across all `lanes`!
            // Every lane writes to a disjoint [out_pos..out_end) slice and reads only from
            // its own already-written prefix OR read-only prior epochs (< epoch_write).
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

                    let ll_code = (cmd & 0x07) as usize;
                    let ll = if ll_code < 7 {
                        ll_code
                    } else {
                        7 + read_varlen(&ll_extra, &mut st.lle_i)?
                    };

                    if ll > 0 {
                        lz_ensure!(
                            ll <= st.lit_end - st.lit_i && ll <= st.out_end - st.out_pos,
                            "striped lit OOB"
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

                    let ml_code = ((cmd >> 3) & 0x07) as usize;
                    let ml = if ml_code < 7 {
                        MIN_MATCH + ml_code
                    } else {
                        MIN_MATCH + 7 + read_varlen(&ml_extra, &mut st.mle_i)?
                    };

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
                            lz_ensure!(st.off_i < st.off_end, "striped offset OOB");
                            // SAFETY: `st.off_i < st.off_end <= max_offs <= min(off_hi.len(), olo_w.len())`.
                            let hi = u16::from(unsafe { *off_hi.get_unchecked(st.off_i) });
                            let lo = u16::from(unsafe { *olo_w.get_unchecked(st.off_i) });
                            st.off_i += 1;
                            let o = ((hi << 8) | lo)
                                .checked_add(1)
                                .ok_or_else(|| lz_err!("striped offset overflow"))?;
                            st.reps[2] = st.reps[1];
                            st.reps[1] = st.reps[0];
                            st.reps[0] = o;
                            o as usize
                        }
                    };

                    lz_ensure!(
                        offset > 0 && offset <= st.out_pos && ml <= st.out_end - st.out_pos,
                        "striped match OOB"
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

            // Copy tail literals for each lane (note: use exact copy_nonoverlapping so adjacent
            // lanes don't overwrite each other's first 16 bytes with wildcopy_16!)
            for st in &lane_states[..lanes] {
                let rem = st.lit_end - st.lit_i;
                lz_ensure_eq!(rem, st.out_end - st.out_pos, "striped lane tail mismatch");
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

            epoch_write += epoch_len;
        }

        lz_ensure_eq!(
            epoch_write,
            chunk_end,
            "striped chunk epoch length mismatch"
        );
        chunk_write = chunk_end;
    }

    dst.truncate(total_orig);
    Ok(dst)
}
