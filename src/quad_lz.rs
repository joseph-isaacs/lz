//! Paradigm 1: Quad-Stream Interleaved LZ (`quad_lz`).
//!
//! Splits each 256 KiB chunk into **4 independent 64 KiB LZ lanes** sharing ONE hoisted
//! `PIVCO-PH` tree per stream (`cmds`, `lits`, `off_buckets`), and **interleaves all 4 LZ
//! copy loops on a single core** (`step(lane0); step(lane1); step(lane2); step(lane3);`).
//!
//! Why: Breaks the single-stream serial `out_pos` + `rep` + L2/L3 cache-miss dependency
//! chain on wide 6–8-issue CPUs (Apple Silicon / Zen 4/5) while keeping 64 KiB random access
//! and trivial 4-core parallelism.

use pivco::ByteOptions;

use crate::kraken_lz::{
    BitWriter, DecodeScratch, FastHashTable, MIN_MATCH, decode_vals_log_bucket, encode_off_bucket,
    parse_range_fast,
};
use crate::simd_copy::{copy_match_simd, wildcopy_16};

const LANES: usize = 4;
const LANE_SIZE: usize = 64 * 1024;
const CHUNK_SIZE: usize = LANES * LANE_SIZE; // 256 KiB
const INIT_REPS: [u32; 7] = [1, 4, 8, 16, 32, 64, 128];

fn encode_stream_ph(data: &[u8]) -> Vec<u8> {
    if data.len() < 32 {
        let mut out = Vec::with_capacity(1 + data.len());
        out.push(0u8);
        out.extend_from_slice(data);
        return out;
    }
    let comp = pivco::compress_bytes(data, ByteOptions::ph()).expect("pivco ph");
    if comp.len() + 1 < data.len() {
        let mut out = Vec::with_capacity(1 + comp.len());
        out.push(1u8);
        out.extend_from_slice(&comp);
        out
    } else {
        let mut out = Vec::with_capacity(1 + data.len());
        out.push(0u8);
        out.extend_from_slice(data);
        out
    }
}

fn decode_stream_into(
    wire: &[u8],
    decoder: &mut pivco::ByteDecoder,
    out: &mut Vec<u8>,
    slack: usize,
) -> Result<usize, String> {
    let (&mode, payload) = wire.split_first().ok_or("empty quad stream")?;
    match mode {
        0 => {
            out.clear();
            out.reserve(payload.len() + slack);
            out.extend_from_slice(payload);
            if slack > 0 {
                out.resize(payload.len() + slack, 0);
            }
            Ok(payload.len())
        }
        1 => {
            let dec_len = pivco::decompressed_len(payload)
                .map_err(|e| format!("quad len: {e}"))? as usize;
            out.clear();
            out.resize(dec_len + slack, 0);
            decoder
                .decompress_into(payload, &mut out[..dec_len])
                .map_err(|e| format!("quad dec: {e}"))?;
            Ok(dec_len)
        }
        _ => Err("unknown quad stream mode".into()),
    }
}

#[derive(Clone, Copy, Default)]
struct LaneMeta {
    orig_len: u32,
    cmd_end: u32,
    lit_end: u32,
    ob_end: u32,
    ll_end: u32,
    ml_end: u32,
}

impl LaneMeta {
    const WIRE_SIZE: usize = 24;
    fn write_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.orig_len.to_le_bytes());
        out.extend_from_slice(&self.cmd_end.to_le_bytes());
        out.extend_from_slice(&self.lit_end.to_le_bytes());
        out.extend_from_slice(&self.ob_end.to_le_bytes());
        out.extend_from_slice(&self.ll_end.to_le_bytes());
        out.extend_from_slice(&self.ml_end.to_le_bytes());
    }
    fn read_at(buf: &[u8], i: usize) -> Self {
        let b = &buf[i * Self::WIRE_SIZE..(i + 1) * Self::WIRE_SIZE];
        Self {
            orig_len: u32::from_le_bytes(b[0..4].try_into().unwrap()),
            cmd_end: u32::from_le_bytes(b[4..8].try_into().unwrap()),
            lit_end: u32::from_le_bytes(b[8..12].try_into().unwrap()),
            ob_end: u32::from_le_bytes(b[12..16].try_into().unwrap()),
            ll_end: u32::from_le_bytes(b[16..20].try_into().unwrap()),
            ml_end: u32::from_le_bytes(b[20..24].try_into().unwrap()),
        }
    }
}

pub fn compress(src: &[u8]) -> Vec<u8> {
    if src.is_empty() {
        let mut out = Vec::with_capacity(12);
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        return out;
    }

    let mut fast_tbl = FastHashTable::new();
    let mut chunks_wire: Vec<Vec<u8>> = Vec::new();

    for chunk in src.chunks(CHUNK_SIZE) {
        let mut cmds = Vec::with_capacity(chunk.len() / 8);
        let mut lits = Vec::with_capacity(chunk.len() / 2);
        let mut ob = Vec::with_capacity(chunk.len() / 16);
        let mut ob_bw = BitWriter::with_capacity(chunk.len() / 8);
        let mut llb = Vec::new();
        let mut ll_bw = BitWriter::with_capacity(chunk.len() / 32);
        let mut mlb = Vec::new();
        let mut ml_bw = BitWriter::with_capacity(chunk.len() / 16);
        let mut metas = [LaneMeta::default(); LANES];

        let lane_len = chunk.len().div_ceil(LANES);
        for lane in 0..LANES {
            let ls = (lane * lane_len).min(chunk.len());
            let le = ((lane + 1) * lane_len).min(chunk.len());
            let slice = &chunk[ls..le];
            if !slice.is_empty() {
                fast_tbl.clear();
                let (seqs, tail_anchor, _) =
                    parse_range_fast(slice, 0, slice.len(), 0, &mut fast_tbl);
                for s in &seqs {
                    let ll = s.lit_len as usize;
                    let ml = s.match_len as usize;
                    let st = s.lit_start as usize;
                    lits.extend_from_slice(&slice[st..st + ll]);

                    let ll_c = if ll < 3 {
                        ll as u8
                    } else {
                        let (b, eb, raw) = encode_off_bucket((ll - 3) as u32);
                        llb.push(b);
                        ll_bw.write(raw, eb);
                        3u8
                    };
                    let ml_c = if ml < MIN_MATCH + 7 {
                        (ml - MIN_MATCH) as u8
                    } else {
                        let (b, eb, raw) = encode_off_bucket((ml - (MIN_MATCH + 7)) as u32);
                        mlb.push(b);
                        ml_bw.write(raw, eb);
                        7u8
                    };
                    cmds.push(ll_c | (ml_c << 2) | (s.off_code << 5));
                    if s.off_code == 7 {
                        let (b, eb, raw) = encode_off_bucket(s.offset - 1);
                        ob.push(b);
                        ob_bw.write(raw, eb);
                    }
                }
                lits.extend_from_slice(&slice[tail_anchor..]);
            }
            metas[lane] = LaneMeta {
                orig_len: slice.len() as u32,
                cmd_end: cmds.len() as u32,
                lit_end: lits.len() as u32,
                ob_end: ob.len() as u32,
                ll_end: llb.len() as u32,
                ml_end: mlb.len() as u32,
            };
        }

        let cmd_w = encode_stream_ph(&cmds);
        let lit_w = encode_stream_ph(&lits);
        let ob_w = encode_stream_ph(&ob);
        let oraw_w = if ob.is_empty() { Vec::new() } else { ob_bw.finish() };
        let llb_w = encode_stream_ph(&llb);
        let llraw_w = if llb.is_empty() { Vec::new() } else { ll_bw.finish() };
        let mlb_w = encode_stream_ph(&mlb);
        let mlraw_w = if mlb.is_empty() { Vec::new() } else { ml_bw.finish() };

        // Chunk header: 4 × LaneMeta (96B) + 8 × stream_len (32B) = 128B
        let total = 128
            + cmd_w.len()
            + lit_w.len()
            + ob_w.len()
            + oraw_w.len()
            + llb_w.len()
            + llraw_w.len()
            + mlb_w.len()
            + mlraw_w.len();
        let mut out = Vec::with_capacity(total);
        for m in &metas {
            m.write_into(&mut out);
        }
        out.extend_from_slice(&(cmd_w.len() as u32).to_le_bytes());
        out.extend_from_slice(&(lit_w.len() as u32).to_le_bytes());
        out.extend_from_slice(&(ob_w.len() as u32).to_le_bytes());
        out.extend_from_slice(&(oraw_w.len() as u32).to_le_bytes());
        out.extend_from_slice(&(llb_w.len() as u32).to_le_bytes());
        out.extend_from_slice(&(llraw_w.len() as u32).to_le_bytes());
        out.extend_from_slice(&(mlb_w.len() as u32).to_le_bytes());
        out.extend_from_slice(&(mlraw_w.len() as u32).to_le_bytes());
        out.extend_from_slice(&cmd_w);
        out.extend_from_slice(&lit_w);
        out.extend_from_slice(&ob_w);
        out.extend_from_slice(&oraw_w);
        out.extend_from_slice(&llb_w);
        out.extend_from_slice(&llraw_w);
        out.extend_from_slice(&mlb_w);
        out.extend_from_slice(&mlraw_w);
        chunks_wire.push(out);
    }

    let nchunks = chunks_wire.len();
    let payload: usize = chunks_wire.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(12 + (nchunks + 1) * 4 + payload);
    out.extend_from_slice(&(src.len() as u64).to_le_bytes());
    out.extend_from_slice(&(nchunks as u32).to_le_bytes());
    let mut off = 0u32;
    out.extend_from_slice(&off.to_le_bytes());
    for c in &chunks_wire {
        off += c.len() as u32;
        out.extend_from_slice(&off.to_le_bytes());
    }
    for c in &chunks_wire {
        out.extend_from_slice(c);
    }
    out
}

#[derive(Clone, Copy)]
struct LaneState {
    cmd_i: usize,
    cmd_end: usize,
    lit_i: usize,
    lit_end: usize,
    off_i: usize,
    ll_i: usize,
    ml_i: usize,
    out_pos: usize,
    out_start: usize,
    out_end: usize,
    reps: [u32; 7],
    mtf: u32,
}

impl LaneState {
    #[inline(always)]
    unsafe fn step_one(
        &mut self,
        cmds: *const u8,
        lits: *const u8,
        offs: *const u32,
        ll_vals: *const u32,
        ml_vals: *const u32,
        dst_base: *mut u8,
    ) -> Result<(), String> {
        unsafe {
            let cmd = *cmds.add(self.cmd_i);
            self.cmd_i += 1;

            let ll_c = (cmd & 0x03) as usize;
            let ll = if ll_c < 3 {
                ll_c
            } else {
                let v = *ll_vals.add(self.ll_i) as usize;
                self.ll_i += 1;
                v
            };

            if ll > 0 {
                if self.lit_i + ll > self.lit_end || self.out_pos + ll > self.out_end {
                    return Err("quad lit OOB".into());
                }
                wildcopy_16(dst_base.add(self.out_pos), lits.add(self.lit_i), ll);
                self.lit_i += ll;
                self.out_pos += ll;
            }

            let ml_c = ((cmd >> 2) & 0x07) as usize;
            let ml = if ml_c < 7 {
                MIN_MATCH + ml_c
            } else {
                let v = *ml_vals.add(self.ml_i) as usize;
                self.ml_i += 1;
                v
            };

            let oc = (cmd >> 5) as usize;
            let offset = if oc == 7 {
                let o = *offs.add(self.off_i);
                self.off_i += 1;
                let ev = ((self.mtf >> 24) & 0xF) as usize;
                *self.reps.get_unchecked_mut(ev) = o;
                self.mtf = ((self.mtf & 0x00FF_FFFF) << 4) | (ev as u32);
                o as usize
            } else if ll > 0 {
                let s4 = oc << 2;
                let ph = ((self.mtf >> s4) & 0xF) as usize;
                let o = *self.reps.get_unchecked(ph);
                if oc != 0 {
                    let lo = (1u32 << s4) - 1;
                    let hi = !((1u32 << (s4 + 4)) - 1);
                    self.mtf = (self.mtf & hi) | ((self.mtf & lo) << 4) | (ph as u32);
                }
                o as usize
            } else if oc < 6 {
                let idx = oc + 1;
                let s4 = idx << 2;
                let ph = ((self.mtf >> s4) & 0xF) as usize;
                let o = *self.reps.get_unchecked(ph);
                let lo = (1u32 << s4) - 1;
                let hi = !((1u32 << (s4 + 4)) - 1);
                self.mtf = (self.mtf & hi) | ((self.mtf & lo) << 4) | (ph as u32);
                o as usize
            } else {
                let o = (*self.reps.get_unchecked((self.mtf & 0xF) as usize))
                    .saturating_sub(1)
                    .max(1);
                let ev = ((self.mtf >> 24) & 0xF) as usize;
                *self.reps.get_unchecked_mut(ev) = o;
                self.mtf = ((self.mtf & 0x00FF_FFFF) << 4) | (ev as u32);
                o as usize
            };

            if offset == 0 || offset > (self.out_pos - self.out_start) || self.out_pos + ml > self.out_end {
                return Err("quad match OOB".into());
            }
            copy_match_simd(dst_base.add(self.out_pos), offset, ml);
            self.out_pos += ml;
            Ok(())
        }
    }
}

pub fn decompress_with_scratch(src: &[u8], scratch: &mut DecodeScratch) -> Result<Vec<u8>, String> {
    if src.len() < 12 {
        return Err("truncated quad archive".into());
    }
    let total_orig = u64::from_le_bytes(src[0..8].try_into().unwrap()) as usize;
    let nchunks = u32::from_le_bytes(src[8..12].try_into().unwrap()) as usize;
    if total_orig == 0 {
        return Ok(Vec::new());
    }
    let table_end = 12 + (nchunks + 1) * 4;
    let data_base = src.get(table_end..).ok_or("truncated quad table")?;

    // Each lane needs 32B slack so wildcopy_16 on lane k never overwrites lane k+1 during interleaving!
    // We decode each 256 KiB chunk into 4 non-overlapping 64 KiB + 32B lane slots, OR simply
    // interleave into 4 lane slices of `lane_buf` and copy? Even cleaner: write directly into
    // `result` with a 32B-spaced stride? No — lane k's wildcopy could touch `lane_{k+1}[0..15]`
    // while lane k+1 is running concurrently!
    // Fix: give each lane its own 64 KiB + 32B scratch slice (`lane_bufs[4]`) OR only wildcopy
    // up to `out_end - 16`! Using a single reusable `[u8; 4 * (65536 + 32)]` buffer in L2 is
    // 100% safe and zero-alloc, then 4 fast memcpy calls assemble the chunk!
    let mut lane_staging = vec![0u8; LANES * (LANE_SIZE + 64)];
    let mut result = Vec::with_capacity(total_orig);

    for ci in 0..nchunks {
        let cs = u32::from_le_bytes(src[12 + ci * 4..16 + ci * 4].try_into().unwrap()) as usize;
        let ce = u32::from_le_bytes(src[16 + ci * 4..20 + ci * 4].try_into().unwrap()) as usize;
        let cw = data_base.get(cs..ce).ok_or("quad chunk OOB")?;
        if cw.len() < 128 {
            return Err("truncated quad chunk".into());
        }

        let mut metas = [LaneMeta::default(); LANES];
        for i in 0..LANES {
            metas[i] = LaneMeta::read_at(cw, i);
        }
        let cmd_len = u32::from_le_bytes(cw[96..100].try_into().unwrap()) as usize;
        let lit_len = u32::from_le_bytes(cw[100..104].try_into().unwrap()) as usize;
        let ob_len = u32::from_le_bytes(cw[104..108].try_into().unwrap()) as usize;
        let oraw_len = u32::from_le_bytes(cw[108..112].try_into().unwrap()) as usize;
        let llb_len = u32::from_le_bytes(cw[112..116].try_into().unwrap()) as usize;
        let llraw_len = u32::from_le_bytes(cw[116..120].try_into().unwrap()) as usize;
        let mlb_len = u32::from_le_bytes(cw[120..124].try_into().unwrap()) as usize;
        let mlraw_len = u32::from_le_bytes(cw[124..128].try_into().unwrap()) as usize;

        let mut pos = 128;
        let cmd_w = cw.get(pos..pos + cmd_len).ok_or("quad cmd")?;
        pos += cmd_len;
        let lit_w = cw.get(pos..pos + lit_len).ok_or("quad lit")?;
        pos += lit_len;
        let ob_w = cw.get(pos..pos + ob_len).ok_or("quad ob")?;
        pos += ob_len;
        let oraw_w = cw.get(pos..pos + oraw_len).ok_or("quad oraw")?;
        pos += oraw_len;
        let llb_w = cw.get(pos..pos + llb_len).ok_or("quad llb")?;
        pos += llb_len;
        let llraw_w = cw.get(pos..pos + llraw_len).ok_or("quad llraw")?;
        pos += llraw_len;
        let mlb_w = cw.get(pos..pos + mlb_len).ok_or("quad mlb")?;
        pos += mlb_len;
        let mlraw_w = cw.get(pos..pos + mlraw_len).ok_or("quad mlraw")?;

        // Phase 1: Single bulk SIMD PIVCO decode for all 4 lanes at once!
        let _ = decode_stream_into(cmd_w, &mut scratch.decoder, &mut scratch.cmds, 0)?;
        let _ = decode_stream_into(lit_w, &mut scratch.decoder, &mut scratch.lits, 32)?;
        let n_ob = decode_stream_into(ob_w, &mut scratch.decoder, &mut scratch.off_buckets, 0)?;
        decode_vals_log_bucket(&scratch.off_buckets[..n_ob], oraw_w, 1, &mut scratch.offs)?;
        let n_ll = decode_stream_into(llb_w, &mut scratch.decoder, &mut scratch.ll_buckets, 0)?;
        decode_vals_log_bucket(&scratch.ll_buckets[..n_ll], llraw_w, 3, &mut scratch.ll_vals)?;
        let n_ml = decode_stream_into(mlb_w, &mut scratch.decoder, &mut scratch.ml_buckets, 0)?;
        decode_vals_log_bucket(
            &scratch.ml_buckets[..n_ml],
            mlraw_w,
            (MIN_MATCH + 7) as u32,
            &mut scratch.ml_vals,
        )?;

        let stride = LANE_SIZE + 64;
        let mut lanes = [LaneState {
            cmd_i: 0,
            cmd_end: 0,
            lit_i: 0,
            lit_end: 0,
            off_i: 0,
            ll_i: 0,
            ml_i: 0,
            out_pos: 0,
            out_start: 0,
            out_end: 0,
            reps: INIT_REPS,
            mtf: 0x0654_3210,
        }; LANES];

        let mut prev = LaneMeta::default();
        for k in 0..LANES {
            let cur = metas[k];
            let base = k * stride;
            lanes[k] = LaneState {
                cmd_i: prev.cmd_end as usize,
                cmd_end: cur.cmd_end as usize,
                lit_i: prev.lit_end as usize,
                lit_end: cur.lit_end as usize,
                off_i: prev.ob_end as usize,
                ll_i: prev.ll_end as usize,
                ml_i: prev.ml_end as usize,
                out_pos: base,
                out_start: base,
                out_end: base + cur.orig_len as usize,
                reps: INIT_REPS,
                mtf: 0x0654_3210,
            };
            prev = cur;
        }

        // Phase 2: Interleaved 4-lane lockstep LZ execution on 1 core!
        let cmds_p = scratch.cmds.as_ptr();
        let lits_p = scratch.lits.as_ptr();
        let offs_p = scratch.offs.as_ptr();
        let ll_p = scratch.ll_vals.as_ptr();
        let ml_p = scratch.ml_vals.as_ptr();
        let dst_p = lane_staging.as_mut_ptr();

        let min_cmds = lanes
            .iter()
            .map(|l| l.cmd_end - l.cmd_i)
            .min()
            .unwrap_or(0);
        for _ in 0..min_cmds {
            unsafe {
                lanes[0].step_one(cmds_p, lits_p, offs_p, ll_p, ml_p, dst_p)?;
                lanes[1].step_one(cmds_p, lits_p, offs_p, ll_p, ml_p, dst_p)?;
                lanes[2].step_one(cmds_p, lits_p, offs_p, ll_p, ml_p, dst_p)?;
                lanes[3].step_one(cmds_p, lits_p, offs_p, ll_p, ml_p, dst_p)?;
            }
        }

        // Drain remaining commands & trailing literals per lane
        for l in &mut lanes {
            while l.cmd_i < l.cmd_end {
                unsafe {
                    l.step_one(cmds_p, lits_p, offs_p, ll_p, ml_p, dst_p)?;
                }
            }
            let rem = l.lit_end - l.lit_i;
            if l.out_pos + rem != l.out_end {
                return Err("quad lane len mismatch".into());
            }
            if rem > 0 {
                unsafe {
                    wildcopy_16(dst_p.add(l.out_pos), lits_p.add(l.lit_i), rem);
                }
            }
            result.extend_from_slice(&lane_staging[l.out_start..l.out_end]);
        }
    }

    if result.len() != total_orig {
        return Err("quad total len mismatch".into());
    }
    Ok(result)
}

pub fn decompress(src: &[u8]) -> Result<Vec<u8>, String> {
    let mut scratch = DecodeScratch::new();
    decompress_with_scratch(src, &mut scratch)
}
