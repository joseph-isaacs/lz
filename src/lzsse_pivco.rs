//! Paradigm 2: Branchless Fixed-Width SIMD LZ + Optional PIVCO (`lzsse_pivco`).
//!
//! Inspired by LZSSE, Oodle Selkie/Mermaid, and ZXC `PAK`:
//! - **Zero extra-length streams, zero repeat-offset state, zero varint branches!**
//! - Every token is a fixed **1-byte command** (`4b ll: 0..15`, `4b ml_code: 0..15`):
//!   * `ml_code == 0`: literal-only block of `ll + 1` bytes (`1..=16` bytes, no match, no offset!).
//!   * `ml_code in 1..=15`: `ll` literals (`0..=15`) + match of `ml = ml_code + 2` (`3..=17`)
//!     at a fixed **16-bit `u16` offset** (64 KiB window)!
//! - `cmds` and `lits` are entropy-coded with `PIVCO-PH` (or `Raw` Selkie-style via Lagrangian gate),
//!   while `offs` are a raw contiguous `[u16]` array (zero bit-unpacking!).
//! - Phase 2 runs a **completely flat, branch-minimal 16-byte unconditional wildcopy loop**.

use pivco::{ByteDecoder, ByteOptions};

use crate::simd_copy::copy_match_simd;

const HASH_BITS: usize = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;
const MAX_OFFSET: usize = 65_535;
const CHUNK_SIZE: usize = 256 * 1024;

#[inline(always)]
fn hash4(v: u32) -> usize {
    (v.wrapping_mul(2_654_435_761) >> (32 - HASH_BITS)) as usize
}

#[inline(always)]
fn read_u32_le(src: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes(src[pos..pos + 4].try_into().unwrap())
}

#[inline(always)]
fn match_len_17(src: &[u8], a: usize, b: usize, limit: usize) -> usize {
    let max_l = (limit - b).min(17);
    let mut l = 4usize;
    while l < max_l && src[a + l] == src[b + l] {
        l += 1;
    }
    l
}

fn encode_stream_opt(data: &[u8], use_pivco: bool) -> Vec<u8> {
    if !use_pivco || data.len() < 64 {
        let mut out = Vec::with_capacity(1 + data.len());
        out.push(0u8);
        out.extend_from_slice(data);
        return out;
    }
    let comp = pivco::compress_bytes(data, ByteOptions::ph()).expect("pivco ph");
    // Only enable PIVCO if it saves >= 5% (Selkie/Mermaid Lagrangian speed guard)
    if comp.len() * 100 < data.len() * 95 {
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

fn decode_stream_opt(
    wire: &[u8],
    decoder: &mut ByteDecoder,
    out: &mut Vec<u8>,
    slack: usize,
) -> Result<usize, String> {
    let (&mode, payload) = wire.split_first().ok_or("empty lzsse stream")?;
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
            let len = pivco::decompressed_len(payload).map_err(|e| format!("lzsse len: {e}"))?
                as usize;
            out.clear();
            out.resize(len + slack, 0);
            decoder
                .decompress_into(payload, &mut out[..len])
                .map_err(|e| format!("lzsse dec: {e}"))?;
            Ok(len)
        }
        _ => Err("unknown lzsse stream mode".into()),
    }
}

pub fn compress(src: &[u8], use_pivco: bool) -> Vec<u8> {
    if src.is_empty() {
        let mut out = Vec::with_capacity(12);
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        return out;
    }

    let mut table = vec![u32::MAX; HASH_SIZE];
    let mut chunks: Vec<Vec<u8>> = Vec::new();

    for chunk in src.chunks(CHUNK_SIZE) {
        table.fill(u32::MAX);
        let len = chunk.len();
        let mut cmds = Vec::with_capacity(len / 8);
        let mut lits = Vec::with_capacity(len / 2);
        let mut offs: Vec<u8> = Vec::with_capacity(len / 4);

        let limit = len.saturating_sub(4);
        let mut anchor = 0usize;
        let mut pos = 0usize;

        while pos < limit {
            let v4 = read_u32_le(chunk, pos);
            let h = hash4(v4);
            let prev = table[h];
            table[h] = pos as u32;

            if prev != u32::MAX {
                let c = prev as usize;
                let off = pos - c;
                if off > 0 && off <= MAX_OFFSET && read_u32_le(chunk, c) == v4 {
                    let mut mlen = match_len_17(chunk, c, pos, limit);
                    // Emit full 16-byte literal blocks while pending literals >= 16
                    while pos - anchor >= 16 {
                        cmds.push(15u8); // ml_code=0, ll=15 => 16 literals, no match
                        lits.extend_from_slice(&chunk[anchor..anchor + 16]);
                        anchor += 16;
                    }
                    let ll = pos - anchor;
                    lits.extend_from_slice(&chunk[anchor..pos]);
                    let ml_code = (mlen - 2) as u8; // 2..=15
                    cmds.push((ll as u8) | (ml_code << 4));
                    offs.extend_from_slice(&(off as u16).to_le_bytes());
                    pos += mlen;
                    anchor = pos;

                    // Keep chaining long matches up to 17 bytes at a time at the same offset!
                    while pos + 4 <= limit && read_u32_le(chunk, pos - off) == read_u32_le(chunk, pos) {
                        mlen = match_len_17(chunk, pos - off, pos, limit);
                        cmds.push(((mlen - 2) as u8) << 4); // ll=0
                        offs.extend_from_slice(&(off as u16).to_le_bytes());
                        pos += mlen;
                        anchor = pos;
                    }
                    continue;
                }
            }
            pos += 1;
        }

        // Flush remaining literals in <= 16B blocks
        while anchor < len {
            let take = (len - anchor).min(16);
            cmds.push((take - 1) as u8); // ml_code=0 => take literals
            lits.extend_from_slice(&chunk[anchor..anchor + take]);
            anchor += take;
        }

        let cmd_w = encode_stream_opt(&cmds, use_pivco);
        let lit_w = encode_stream_opt(&lits, use_pivco);
        // Offsets are stored raw u16 (zero decode latency!)
        let mut c_out = Vec::with_capacity(16 + cmd_w.len() + lit_w.len() + offs.len());
        c_out.extend_from_slice(&(len as u32).to_le_bytes());
        c_out.extend_from_slice(&(cmd_w.len() as u32).to_le_bytes());
        c_out.extend_from_slice(&(lit_w.len() as u32).to_le_bytes());
        c_out.extend_from_slice(&(offs.len() as u32).to_le_bytes());
        c_out.extend_from_slice(&cmd_w);
        c_out.extend_from_slice(&lit_w);
        c_out.extend_from_slice(&offs);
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
        return Err("truncated lzsse archive".into());
    }
    let total_orig = u64::from_le_bytes(src[0..8].try_into().unwrap()) as usize;
    let nchunks = u32::from_le_bytes(src[8..12].try_into().unwrap()) as usize;
    if total_orig == 0 {
        return Ok(Vec::new());
    }
    let table_end = 12 + (nchunks + 1) * 4;
    let data_base = src.get(table_end..).ok_or("truncated lzsse table")?;

    let mut result: Vec<u8> = Vec::with_capacity(total_orig + 32);
    #[allow(clippy::uninit_vec)]
    unsafe {
        result.set_len(total_orig + 32);
    }

    let mut decoder = ByteDecoder::new();
    let mut cmds = Vec::new();
    let mut lits = Vec::new();
    let mut write_pos = 0usize;

    for ci in 0..nchunks {
        let cs = u32::from_le_bytes(src[12 + ci * 4..16 + ci * 4].try_into().unwrap()) as usize;
        let ce = u32::from_le_bytes(src[16 + ci * 4..20 + ci * 4].try_into().unwrap()) as usize;
        let cw = data_base.get(cs..ce).ok_or("lzsse chunk OOB")?;
        if cw.len() < 16 {
            return Err("truncated lzsse chunk".into());
        }
        let orig_len = u32::from_le_bytes(cw[0..4].try_into().unwrap()) as usize;
        let cmd_len = u32::from_le_bytes(cw[4..8].try_into().unwrap()) as usize;
        let lit_len = u32::from_le_bytes(cw[8..12].try_into().unwrap()) as usize;
        let off_len = u32::from_le_bytes(cw[12..16].try_into().unwrap()) as usize;

        let mut pos = 16;
        let cmd_w = cw.get(pos..pos + cmd_len).ok_or("lzsse cmd")?;
        pos += cmd_len;
        let lit_w = cw.get(pos..pos + lit_len).ok_or("lzsse lit")?;
        pos += lit_len;
        let off_bytes = cw.get(pos..pos + off_len).ok_or("lzsse off")?;

        let n_cmds = decode_stream_opt(cmd_w, &mut decoder, &mut cmds, 0)?;
        let lits_real = decode_stream_opt(lit_w, &mut decoder, &mut lits, 32)?;

        let dst_ptr = result.as_mut_ptr();
        let lit_ptr = lits.as_ptr();
        let off_ptr = off_bytes.as_ptr();
        let mut out_pos = write_pos;
        let end_pos = write_pos + orig_len;
        let mut lit_pos = 0usize;
        let mut off_pos = 0usize;

        // Flat, branch-minimal 16B unconditional copy loop!
        for &cmd in &cmds[..n_cmds] {
            let ml_code = (cmd >> 4) as usize;
            let ll_raw = (cmd & 0x0F) as usize;
            if ml_code == 0 {
                let ll = ll_raw + 1;
                if lit_pos + ll > lits_real || out_pos + ll > end_pos {
                    return Err("lzsse lit-blk OOB".into());
                }
                unsafe {
                    core::ptr::copy_nonoverlapping(lit_ptr.add(lit_pos), dst_ptr.add(out_pos), 16);
                }
                lit_pos += ll;
                out_pos += ll;
            } else {
                if ll_raw > 0 {
                    if lit_pos + ll_raw > lits_real || out_pos + ll_raw > end_pos {
                        return Err("lzsse lit OOB".into());
                    }
                    unsafe {
                        core::ptr::copy_nonoverlapping(
                            lit_ptr.add(lit_pos),
                            dst_ptr.add(out_pos),
                            16,
                        );
                    }
                    lit_pos += ll_raw;
                    out_pos += ll_raw;
                }
                if off_pos + 2 > off_len {
                    return Err("lzsse off OOB".into());
                }
                let off =
                    unsafe { off_ptr.add(off_pos).cast::<u16>().read_unaligned().to_le() } as usize;
                off_pos += 2;
                let ml = ml_code + 2;
                if off == 0 || off > (out_pos - write_pos) || out_pos + ml > end_pos {
                    return Err("lzsse match OOB".into());
                }
                unsafe {
                    copy_match_simd(dst_ptr.add(out_pos), off, ml);
                }
                out_pos += ml;
            }
        }

        if out_pos != end_pos {
            return Err("lzsse chunk len mismatch".into());
        }
        write_pos = end_pos;
    }

    if write_pos != total_orig {
        return Err("lzsse total len mismatch".into());
    }
    result.truncate(total_orig);
    Ok(result)
}
