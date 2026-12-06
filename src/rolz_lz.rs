//! Paradigm 3: ROLZ (Reduced-Offset LZ77) + PIVCO (`rolz_lz`).
//!
//! Completely eliminates global 16–24 bit offsets and repeat-offset caches!
//! - Maintains a 16 KiB L1-resident per-context circular table indexed by `prev_byte`
//!   (`table[256][16]`).
//! - Every match offset is just a **4-bit recency index (`0..15`)** into `table[prev_byte]`,
//!   packed directly into the 1-byte command stream:
//!   * `cmd < 0x80`: literal run of length `cmd` (`1..=127` bytes).
//!   * `cmd >= 0x80`: match `0x80 | (ml_code << 4) | age` (`ml_code 0..6 => 3..9`, `7 => ml_extra`).
//! - **Only 2 main streams (`cmds` + `lits`) + tiny `ml_extra`** — zero offset stream!

use pivco::{ByteDecoder, ByteOptions};

use crate::kraken_lz::{BitWriter, decode_vals_log_bucket, encode_off_bucket};
use crate::simd_copy::copy_match_simd;

const MIN_MATCH: usize = 3;
const CTX_SLOTS: usize = 16;
const CTX_MASK: usize = CTX_SLOTS - 1;
const CHUNK_SIZE: usize = 256 * 1024;

#[inline(always)]
fn match_len_rolz(src: &[u8], mut a: usize, mut b: usize, limit: usize) -> usize {
    let start = b;
    while b + 8 <= limit {
        let va = u64::from_le_bytes(src[a..a + 8].try_into().unwrap());
        let vb = u64::from_le_bytes(src[b..b + 8].try_into().unwrap());
        let diff = va ^ vb;
        if diff != 0 {
            return (b - start) + (diff.trailing_zeros() as usize >> 3);
        }
        a += 8;
        b += 8;
    }
    while b < limit && src[a] == src[b] {
        a += 1;
        b += 1;
    }
    b - start
}

fn encode_stream(data: &[u8], allow_pha: bool) -> Vec<u8> {
    if data.len() < 32 {
        let mut out = Vec::with_capacity(1 + data.len());
        out.push(0u8);
        out.extend_from_slice(data);
        return out;
    }
    let ph = pivco::compress_bytes(data, ByteOptions::ph()).expect("rolz ph");
    let (mode, best) = if allow_pha && data.len() >= 1536 {
        let pha = pivco::compress_bytes(data, ByteOptions::pha()).expect("rolz pha");
        if pha.len() * 100 < ph.len() * 98 {
            (2u8, pha)
        } else {
            (1u8, ph)
        }
    } else {
        (1u8, ph)
    };
    if best.len() + 1 < data.len() {
        let mut out = Vec::with_capacity(1 + best.len());
        out.push(mode);
        out.extend_from_slice(&best);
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
    decoder: &mut ByteDecoder,
    out: &mut Vec<u8>,
) -> Result<usize, String> {
    let (&mode, payload) = wire.split_first().ok_or("empty rolz stream")?;
    match mode {
        0 => {
            out.clear();
            out.extend_from_slice(payload);
            Ok(payload.len())
        }
        1 | 2 => {
            let len = pivco::decompressed_len(payload).map_err(|e| format!("rolz len: {e}"))?
                as usize;
            out.clear();
            out.resize(len, 0);
            decoder
                .decompress_into(payload, &mut out[..len])
                .map_err(|e| format!("rolz dec: {e}"))?;
            Ok(len)
        }
        _ => Err("unknown rolz stream mode".into()),
    }
}

pub fn compress(src: &[u8], allow_pha: bool) -> Vec<u8> {
    if src.is_empty() {
        let mut out = Vec::with_capacity(12);
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        return out;
    }

    let mut table = vec![[u32::MAX; CTX_SLOTS]; 256];
    let mut head = [0u8; 256];
    let mut chunks: Vec<Vec<u8>> = Vec::new();

    for chunk in src.chunks(CHUNK_SIZE) {
        for row in &mut table {
            row.fill(u32::MAX);
        }
        head.fill(0);

        let len = chunk.len();
        let mut cmds = Vec::with_capacity(len / 6);
        let mut lits = Vec::with_capacity(len / 2);
        let mut mlb = Vec::new();
        let mut ml_bw = BitWriter::with_capacity(len / 16);

        let mut pos = 0usize;
        let mut pending_lits = 0usize;

        while pos < len {
            let ctx = if pos > 0 { chunk[pos - 1] as usize } else { 0 };
            let h = head[ctx] as usize;

            // Search all 16 context slots in newest-first order
            let mut best_len = 0usize;
            let mut best_age = 0usize;
            if pos + MIN_MATCH <= len {
                let row = &table[ctx];
                for age in 0..CTX_SLOTS {
                    let slot = h.wrapping_sub(1 + age) & CTX_MASK;
                    let cand = row[slot];
                    if cand == u32::MAX {
                        break;
                    }
                    let c = cand as usize;
                    if chunk[c] == chunk[pos]
                        && chunk[c + 1] == chunk[pos + 1]
                        && chunk[c + 2] == chunk[pos + 2]
                    {
                        let mlen = 3 + match_len_rolz(chunk, c + 3, pos + 3, len);
                        if mlen > best_len {
                            best_len = mlen;
                            best_age = age;
                        }
                    }
                }
            }

            // Record `pos` into `table[ctx]` (decoder performs the exact same insert at token start!)
            table[ctx][h & CTX_MASK] = pos as u32;
            head[ctx] = head[ctx].wrapping_add(1);

            if best_len >= MIN_MATCH {
                // Flush pending literals first
                while pending_lits > 0 {
                    let take = pending_lits.min(127);
                    cmds.push(take as u8);
                    pending_lits -= take;
                }

                let ml_code = if best_len < MIN_MATCH + 7 {
                    (best_len - MIN_MATCH) as u8
                } else {
                    let (b, eb, raw) = encode_off_bucket((best_len - (MIN_MATCH + 7)) as u32);
                    mlb.push(b);
                    ml_bw.write(raw, eb);
                    7u8
                };
                cmds.push(0x80 | (ml_code << 4) | (best_age as u8));
                pos += best_len;
            } else {
                lits.push(chunk[pos]);
                pending_lits += 1;
                pos += 1;
            }
        }

        while pending_lits > 0 {
            let take = pending_lits.min(127);
            cmds.push(take as u8);
            pending_lits -= take;
        }

        let cmd_w = encode_stream(&cmds, allow_pha);
        let lit_w = encode_stream(&lits, allow_pha);
        let mlb_w = encode_stream(&mlb, allow_pha);
        let mlraw_w = if mlb.is_empty() {
            Vec::new()
        } else {
            ml_bw.finish()
        };

        let mut c_out =
            Vec::with_capacity(20 + cmd_w.len() + lit_w.len() + mlb_w.len() + mlraw_w.len());
        c_out.extend_from_slice(&(len as u32).to_le_bytes());
        c_out.extend_from_slice(&(cmd_w.len() as u32).to_le_bytes());
        c_out.extend_from_slice(&(lit_w.len() as u32).to_le_bytes());
        c_out.extend_from_slice(&(mlb_w.len() as u32).to_le_bytes());
        c_out.extend_from_slice(&(mlraw_w.len() as u32).to_le_bytes());
        c_out.extend_from_slice(&cmd_w);
        c_out.extend_from_slice(&lit_w);
        c_out.extend_from_slice(&mlb_w);
        c_out.extend_from_slice(&mlraw_w);
        chunks.push(c_out);
    }

    let nchunks = chunks.len();
    let payload: usize = chunks.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(12 + (nchunks + 1) * 4 + payload);
    out.extend_from_slice(&(src.len() as u64).to_le_bytes());
    out.extend_from_slice(&(nchunks as u32).to_le_bytes());
    let mut off = 0u32;
    out.extend_from_slice(&off.to_le_bytes());
    for c in &chunks {
        off += c.len() as u32;
        out.extend_from_slice(&off.to_le_bytes());
    }
    for c in &chunks {
        out.extend_from_slice(c);
    }
    out
}

pub fn decompress(src: &[u8]) -> Result<Vec<u8>, String> {
    if src.len() < 12 {
        return Err("truncated rolz archive".into());
    }
    let total_orig = u64::from_le_bytes(src[0..8].try_into().unwrap()) as usize;
    let nchunks = u32::from_le_bytes(src[8..12].try_into().unwrap()) as usize;
    if total_orig == 0 {
        return Ok(Vec::new());
    }
    let table_end = 12 + (nchunks + 1) * 4;
    let data_base = src.get(table_end..).ok_or("truncated rolz table")?;

    let mut result: Vec<u8> = Vec::with_capacity(total_orig + 32);
    #[allow(clippy::uninit_vec)]
    unsafe {
        result.set_len(total_orig + 32);
    }

    let mut decoder = ByteDecoder::new();
    let mut cmds = Vec::new();
    let mut lits = Vec::new();
    let mut mlb = Vec::new();
    let mut ml_vals = Vec::new();
    let mut table = [[0u32; CTX_SLOTS]; 256];
    let mut head = [0u8; 256];
    let mut write_pos = 0usize;

    for ci in 0..nchunks {
        let cs = u32::from_le_bytes(src[12 + ci * 4..16 + ci * 4].try_into().unwrap()) as usize;
        let ce = u32::from_le_bytes(src[16 + ci * 4..20 + ci * 4].try_into().unwrap()) as usize;
        let cw = data_base.get(cs..ce).ok_or("rolz chunk OOB")?;
        if cw.len() < 20 {
            return Err("truncated rolz chunk".into());
        }
        let orig_len = u32::from_le_bytes(cw[0..4].try_into().unwrap()) as usize;
        let cmd_len = u32::from_le_bytes(cw[4..8].try_into().unwrap()) as usize;
        let lit_len = u32::from_le_bytes(cw[8..12].try_into().unwrap()) as usize;
        let mlb_len = u32::from_le_bytes(cw[12..16].try_into().unwrap()) as usize;
        let mlraw_len = u32::from_le_bytes(cw[16..20].try_into().unwrap()) as usize;

        let mut pos = 20;
        let cmd_w = cw.get(pos..pos + cmd_len).ok_or("rolz cmd")?;
        pos += cmd_len;
        let lit_w = cw.get(pos..pos + lit_len).ok_or("rolz lit")?;
        pos += lit_len;
        let mlb_w = cw.get(pos..pos + mlb_len).ok_or("rolz mlb")?;
        pos += mlb_len;
        let mlraw_w = cw.get(pos..pos + mlraw_len).ok_or("rolz mlraw")?;

        let n_cmds = decode_stream_into(cmd_w, &mut decoder, &mut cmds)?;
        let n_lits = decode_stream_into(lit_w, &mut decoder, &mut lits)?;
        let n_ml = decode_stream_into(mlb_w, &mut decoder, &mut mlb)?;
        decode_vals_log_bucket(&mlb[..n_ml], mlraw_w, (MIN_MATCH + 7) as u32, &mut ml_vals)?;

        head.fill(0);
        let dst_base = unsafe { result.as_mut_ptr().add(write_pos) };
        let lit_ptr = lits.as_ptr();
        let mut out_pos = 0usize;
        let mut lit_pos = 0usize;
        let mut ml_idx = 0usize;

        for &cmd in &cmds[..n_cmds] {
            if cmd < 0x80 {
                let ll = cmd as usize;
                if lit_pos + ll > n_lits || out_pos + ll > orig_len {
                    return Err("rolz lit OOB".into());
                }
                for _ in 0..ll {
                    let ctx = if out_pos > 0 {
                        unsafe { *dst_base.add(out_pos - 1) as usize }
                    } else {
                        0
                    };
                    let h = head[ctx] as usize;
                    table[ctx][h & CTX_MASK] = out_pos as u32;
                    head[ctx] = head[ctx].wrapping_add(1);
                    unsafe {
                        *dst_base.add(out_pos) = *lit_ptr.add(lit_pos);
                    }
                    lit_pos += 1;
                    out_pos += 1;
                }
            } else {
                let age = (cmd & 0x0F) as usize;
                let ml_code = ((cmd >> 4) & 0x07) as usize;
                let ml = if ml_code < 7 {
                    MIN_MATCH + ml_code
                } else {
                    if ml_idx >= n_ml {
                        return Err("rolz ml OOB".into());
                    }
                    let v = ml_vals[ml_idx] as usize;
                    ml_idx += 1;
                    v
                };
                let ctx = if out_pos > 0 {
                    unsafe { *dst_base.add(out_pos - 1) as usize }
                } else {
                    0
                };
                let h = head[ctx] as usize;
                let slot = h.wrapping_sub(1 + age) & CTX_MASK;
                let match_pos = table[ctx][slot] as usize;
                table[ctx][h & CTX_MASK] = out_pos as u32;
                head[ctx] = head[ctx].wrapping_add(1);

                let off = out_pos.saturating_sub(match_pos);
                if off == 0 || out_pos + ml > orig_len {
                    return Err("rolz match OOB".into());
                }
                unsafe {
                    copy_match_simd(dst_base.add(out_pos), off, ml);
                }
                out_pos += ml;
            }
        }

        if out_pos != orig_len {
            return Err("rolz chunk len mismatch".into());
        }
        write_pos += orig_len;
    }

    if write_pos != total_orig {
        return Err("rolz total len mismatch".into());
    }
    result.truncate(total_orig);
    Ok(result)
}
