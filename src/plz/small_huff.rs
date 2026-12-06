// SPDX-License-Identifier: Apache-2.0

//! Ultra-compact 4-stream canonical Huffman coder (max 11-bit codes) for small streams (<= 16 KiB).
//!
//! Designed to eliminate multi-container wavelet-tree header overhead on 4 KiB – 16 KiB standalone
//! blocks:
//! - Compact nibble-packed code-length header (`min_sym..=max_sym`, 4 bits/symbol): ~16–55 bytes.
//! - 4 independent LSB-first bitstreams decoded in lockstep (4-way ILP, 4 KiB L1-resident LUT).
//! - Single-symbol RLE fast path (4 bytes total).

use crate::Result;
use crate::error::{lz_ensure, lz_ensure_eq, lz_err};

const MAX_BITS: usize = 11;
const TABLE_SIZE: usize = 1 << MAX_BITS;
const TABLE_MASK: usize = TABLE_SIZE - 1;

/// Build length-limited (<= `MAX_BITS`) canonical Huffman code lengths from symbol frequencies.
fn build_code_lengths(freq: &[u32; 256]) -> ([u8; 256], usize, usize, usize) {
    let mut syms = [(0u32, 0u8); 256];
    let mut n = 0usize;
    let mut min_sym = 255usize;
    let mut max_sym = 0usize;
    for (s, &f) in freq.iter().enumerate() {
        if f > 0 {
            syms[n] = (f, s as u8);
            n += 1;
            if s < min_sym {
                min_sym = s;
            }
            if s > max_sym {
                max_sym = s;
            }
        }
    }
    let mut lens = [0u8; 256];
    if n == 0 {
        return (lens, 0, 0, 0);
    }
    if n == 1 {
        lens[syms[0].1 as usize] = 1;
        return (lens, min_sym, max_sym, 1);
    }

    // Standard Huffman tree using two sorted queues (O(n log n), n <= 256).
    syms[..n].sort_unstable_by_key(|&(f, s)| (f, s));

    // Nodes 0..n are leaves; nodes n..2n-1 are internal nodes.
    let mut weight = [0u64; 512];
    let mut parent = [0u16; 512];
    for i in 0..n {
        weight[i] = u64::from(syms[i].0);
    }

    let mut leaf_i = 0usize;
    let mut int_i = n;
    let mut next_int = n;

    let pop_min =
        |leaf_i: &mut usize, int_i: &mut usize, next_int: usize, weight: &[u64; 512]| -> usize {
            let take_leaf = if *leaf_i < n && *int_i < next_int {
                weight[*leaf_i] <= weight[*int_i]
            } else {
                *leaf_i < n
            };
            if take_leaf {
                let idx = *leaf_i;
                *leaf_i += 1;
                idx
            } else {
                let idx = *int_i;
                *int_i += 1;
                idx
            }
        };

    for _ in 0..(n - 1) {
        let a = pop_min(&mut leaf_i, &mut int_i, next_int, &weight);
        let b = pop_min(&mut leaf_i, &mut int_i, next_int, &weight);
        weight[next_int] = weight[a] + weight[b];
        parent[a] = next_int as u16;
        parent[b] = next_int as u16;
        next_int += 1;
    }

    let root = next_int - 1;
    let mut depth = [0u8; 512];
    for i in (0..root).rev() {
        depth[i] = depth[parent[i] as usize] + 1;
    }

    // Extract leaf depths (sorted by ascending frequency -> descending depth).
    let mut leaf_depths = [0u8; 256];
    let mut overflow = false;
    for i in 0..n {
        let d = depth[i];
        if d as usize > MAX_BITS {
            leaf_depths[i] = MAX_BITS as u8;
            overflow = true;
        } else {
            leaf_depths[i] = d;
        }
    }

    if overflow {
        // Kraft-sum repair: target Kraft weight = TABLE_SIZE (1 << MAX_BITS).
        let mut kraft: i32 = 0;
        for &d in &leaf_depths[..n] {
            kraft += 1i32 << (MAX_BITS - d as usize);
        }
        // If kraft > TABLE_SIZE, lengthen the least-frequent symbols with depth < MAX_BITS.
        while kraft > TABLE_SIZE as i32 {
            // leaf_depths is ordered ascending frequency, so scan from 0..n
            for i in 0..n {
                if (leaf_depths[i] as usize) < MAX_BITS {
                    let old_w = 1i32 << (MAX_BITS - leaf_depths[i] as usize);
                    leaf_depths[i] += 1;
                    kraft -= old_w >> 1;
                    if kraft <= TABLE_SIZE as i32 {
                        break;
                    }
                }
            }
        }
        // If kraft < TABLE_SIZE, shorten the most-frequent symbols where it fits.
        while kraft < TABLE_SIZE as i32 {
            let mut changed = false;
            for i in (0..n).rev() {
                if leaf_depths[i] > 1 {
                    let add_w = 1i32 << (MAX_BITS - leaf_depths[i] as usize);
                    if kraft + add_w <= TABLE_SIZE as i32 {
                        leaf_depths[i] -= 1;
                        kraft += add_w;
                        changed = true;
                        if kraft == TABLE_SIZE as i32 {
                            break;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    for i in 0..n {
        lens[syms[i].1 as usize] = leaf_depths[i];
    }
    (lens, min_sym, max_sym, n)
}

#[inline]
fn bit_reverse(mut v: u32, bits: u8) -> u32 {
    let mut r = 0u32;
    for _ in 0..bits {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

fn build_canonical_enc_codes(lens: &[u8; 256]) -> [u16; 256] {
    let mut bl_count = [0u32; MAX_BITS + 1];
    for &l in lens {
        if l > 0 {
            bl_count[l as usize] += 1;
        }
    }
    let mut next_code = [0u32; MAX_BITS + 1];
    let mut code = 0u32;
    for bits in 1..=MAX_BITS {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    let mut rev_codes = [0u16; 256];
    for sym in 0..256 {
        let l = lens[sym];
        if l > 0 {
            let c = next_code[l as usize];
            next_code[l as usize] = c + 1;
            // Store bit-reversed so LSB-first bitstream matches directly on decode!
            rev_codes[sym] = bit_reverse(c, l) as u16;
        }
    }
    rev_codes
}

fn encode_stream_lsb(slice: &[u8], codes: &[u16; 256], lens: &[u8; 256], dst: &mut Vec<u8>) {
    let mut acc = 0u64;
    let mut bits = 0u32;
    for &b in slice {
        let l = u32::from(lens[b as usize]);
        acc |= u64::from(codes[b as usize]) << bits;
        bits += l;
        if bits >= 32 {
            dst.extend_from_slice(&(acc as u32).to_le_bytes());
            acc >>= 32;
            bits -= 32;
        }
    }
    while bits > 0 {
        dst.push(acc as u8);
        acc >>= 8;
        bits = bits.saturating_sub(8);
    }
}

/// Encode `data` (`1 <= data.len() <= 65_535`) with compact 4-stream canonical Huffman.
/// Returns `None` if `data` is empty or `> 65_535`.
#[must_use]
pub fn encode(data: &[u8]) -> Option<Vec<u8>> {
    let len = data.len();
    if len == 0 || len > 65_535 {
        return None;
    }

    let mut freq = [0u32; 256];
    for &b in data {
        freq[b as usize] += 1;
    }

    let (lens, min_sym, max_sym, n_active) = build_code_lengths(&freq);
    if n_active == 1 {
        // Submode 0: single-symbol RLE (4 bytes total!)
        let mut out = Vec::with_capacity(4);
        out.push(0u8);
        out.extend_from_slice(&(len as u16).to_le_bytes());
        out.push(min_sym as u8);
        return Some(out);
    }

    let codes = build_canonical_enc_codes(&lens);

    let q = len / 4;
    let mut s0 = Vec::with_capacity(q);
    let mut s1 = Vec::with_capacity(q);
    let mut s2 = Vec::with_capacity(q);
    let mut s3 = Vec::with_capacity(len - 3 * q);
    encode_stream_lsb(&data[0..q], &codes, &lens, &mut s0);
    encode_stream_lsb(&data[q..2 * q], &codes, &lens, &mut s1);
    encode_stream_lsb(&data[2 * q..3 * q], &codes, &lens, &mut s2);
    encode_stream_lsb(&data[3 * q..len], &codes, &lens, &mut s3);

    if s0.len() > 65_535 || s1.len() > 65_535 || s2.len() > 65_535 {
        return None;
    }

    let span = max_sym - min_sym + 1;
    let nib_bytes = span.div_ceil(2);
    let mut out = Vec::with_capacity(11 + nib_bytes + s0.len() + s1.len() + s2.len() + s3.len());
    // Submode 1: 4-stream canonical Huffman
    out.push(1u8);
    out.extend_from_slice(&(len as u16).to_le_bytes());
    out.push(min_sym as u8);
    out.push((span - 1) as u8);
    for i in (0..span).step_by(2) {
        let lo = lens[min_sym + i];
        let hi = if i + 1 < span {
            lens[min_sym + i + 1]
        } else {
            0
        };
        out.push(lo | (hi << 4));
    }
    out.extend_from_slice(&(s0.len() as u16).to_le_bytes());
    out.extend_from_slice(&(s1.len() as u16).to_le_bytes());
    out.extend_from_slice(&(s2.len() as u16).to_le_bytes());
    out.extend_from_slice(&s0);
    out.extend_from_slice(&s1);
    out.extend_from_slice(&s2);
    out.extend_from_slice(&s3);
    Some(out)
}

#[inline]
fn load_u64_padded(src: &[u8], pos: usize) -> u64 {
    if let Some(chunk) = src.get(pos..).and_then(|s| s.get(..8)) {
        u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ])
    } else if let Some(rem) = src.get(pos..) {
        let mut buf = [0u8; 8];
        buf[..rem.len()].copy_from_slice(rem);
        u64::from_le_bytes(buf)
    } else {
        0
    }
}

/// Decode compact 4-stream canonical Huffman payload into `out` (reserving `slack` trailing zeros).
pub fn decode_into(wire: &[u8], out: &mut Vec<u8>, slack: usize) -> Result<usize> {
    lz_ensure!(wire.len() >= 4, "truncated small_huff");
    let submode = wire[0];
    let orig_len = u16::from_le_bytes([wire[1], wire[2]]) as usize;
    lz_ensure!(orig_len > 0, "small_huff zero orig_len");
    let out_cap = orig_len
        .checked_add(slack)
        .ok_or_else(|| lz_err!("small_huff output size overflow"))?;
    if submode == 0 {
        let sym = wire[3];
        out.clear();
        out.resize(out_cap, 0);
        out[..orig_len].fill(sym);
        return Ok(orig_len);
    }
    lz_ensure!(
        submode == 1 && wire.len() >= 11,
        "invalid small_huff header"
    );
    let min_sym = wire[3] as usize;
    let span = wire[4] as usize + 1;
    lz_ensure!(min_sym + span <= 256, "small_huff sym range OOB");
    let nib_bytes = span.div_ceil(2);
    let hdr_end = 5 + nib_bytes + 6;
    lz_ensure!(wire.len() >= hdr_end, "truncated small_huff table");

    let mut lens = [0u8; 256];
    let mut bl_count = [0u32; MAX_BITS + 1];
    for i in 0..span {
        let byte = wire[5 + (i >> 1)];
        let l = if (i & 1) == 0 { byte & 0x0F } else { byte >> 4 };
        lz_ensure!(l as usize <= MAX_BITS, "small_huff invalid bitlen");
        lens[min_sym + i] = l;
        if l > 0 {
            bl_count[l as usize] += 1;
        }
    }

    // Validate exact Kraft sum so every entry in the direct LUT is populated and no code overflows.
    let mut kraft = 0u32;
    for bits in 1..=MAX_BITS {
        kraft = kraft
            .checked_add(bl_count[bits] << (MAX_BITS - bits))
            .ok_or_else(|| lz_err!("small_huff Kraft sum overflow"))?;
    }
    lz_ensure_eq!(
        kraft,
        TABLE_SIZE as u32,
        "small_huff invalid Kraft sum: expected {TABLE_SIZE}, got {kraft}"
    );

    let s_hdr = 5 + nib_bytes;
    let l0 = u16::from_le_bytes([wire[s_hdr], wire[s_hdr + 1]]) as usize;
    let l1 = u16::from_le_bytes([wire[s_hdr + 2], wire[s_hdr + 3]]) as usize;
    let l2 = u16::from_le_bytes([wire[s_hdr + 4], wire[s_hdr + 5]]) as usize;
    let s1_off = hdr_end
        .checked_add(l0)
        .ok_or_else(|| lz_err!("small_huff stream offset overflow"))?;
    let s2_off = s1_off
        .checked_add(l1)
        .ok_or_else(|| lz_err!("small_huff stream offset overflow"))?;
    let s3_off = s2_off
        .checked_add(l2)
        .ok_or_else(|| lz_err!("small_huff stream offset overflow"))?;
    lz_ensure!(s3_off <= wire.len(), "truncated small_huff streams");
    let st0 = &wire[hdr_end..s1_off];
    let st1 = &wire[s1_off..s2_off];
    let st2 = &wire[s2_off..s3_off];
    let st3 = &wire[s3_off..];

    // Build 11-bit direct LUT: entry = (sym << 4) | len
    let mut next_code = [0u32; MAX_BITS + 1];
    let mut code = 0u32;
    for bits in 1..=MAX_BITS {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }

    let mut lut = [0u16; TABLE_SIZE];
    for sym in min_sym..(min_sym + span) {
        let l = lens[sym];
        if l > 0 {
            let c = next_code[l as usize];
            next_code[l as usize] = c + 1;
            let rev = bit_reverse(c, l) as usize;
            let step = 1usize << l;
            let entry = ((sym as u16) << 4) | u16::from(l);
            let mut idx = rev;
            while idx < TABLE_SIZE {
                lut[idx] = entry;
                idx += step;
            }
        }
    }

    out.clear();
    out.resize(out_cap, 0);
    let q = orig_len / 4;

    let mut p0 = 0usize;
    let mut p1 = 0usize;
    let mut p2 = 0usize;
    let mut p3 = 0usize;
    let mut b0 = load_u64_padded(st0, 0);
    let mut b1 = load_u64_padded(st1, 0);
    let mut b2 = load_u64_padded(st2, 0);
    let mut b3 = load_u64_padded(st3, 0);
    let mut u0 = 0u32;
    let mut u1 = 0u32;
    let mut u2 = 0u32;
    let mut u3 = 0u32;

    let out_ptr = out.as_mut_ptr();
    let lut_ptr = lut.as_ptr();

    // 4-way interleaved decode loop!
    for i in 0..q {
        if u0 >= 48 {
            p0 += (u0 >> 3) as usize;
            u0 &= 7;
            b0 = load_u64_padded(st0, p0) >> u0;
        }
        if u1 >= 48 {
            p1 += (u1 >> 3) as usize;
            u1 &= 7;
            b1 = load_u64_padded(st1, p1) >> u1;
        }
        if u2 >= 48 {
            p2 += (u2 >> 3) as usize;
            u2 &= 7;
            b2 = load_u64_padded(st2, p2) >> u2;
        }
        if u3 >= 48 {
            p3 += (u3 >> 3) as usize;
            u3 &= 7;
            b3 = load_u64_padded(st3, p3) >> u3;
        }

        unsafe {
            let e0 = *lut_ptr.add((b0 as usize) & TABLE_MASK);
            let e1 = *lut_ptr.add((b1 as usize) & TABLE_MASK);
            let e2 = *lut_ptr.add((b2 as usize) & TABLE_MASK);
            let e3 = *lut_ptr.add((b3 as usize) & TABLE_MASK);

            *out_ptr.add(i) = (e0 >> 4) as u8;
            *out_ptr.add(q + i) = (e1 >> 4) as u8;
            *out_ptr.add(2 * q + i) = (e2 >> 4) as u8;
            *out_ptr.add(3 * q + i) = (e3 >> 4) as u8;

            let c0 = u32::from(e0 & 0x0F);
            let c1 = u32::from(e1 & 0x0F);
            let c2 = u32::from(e2 & 0x0F);
            let c3 = u32::from(e3 & 0x0F);

            b0 >>= c0;
            u0 += c0;
            b1 >>= c1;
            u1 += c1;
            b2 >>= c2;
            u2 += c2;
            b3 >>= c3;
            u3 += c3;
        }
    }

    // Finish 0..3 remainder bytes in stream 3
    for i in (4 * q)..orig_len {
        if u3 >= 48 {
            p3 += (u3 >> 3) as usize;
            u3 &= 7;
            b3 = load_u64_padded(st3, p3) >> u3;
        }
        unsafe {
            let e3 = *lut_ptr.add((b3 as usize) & TABLE_MASK);
            *out_ptr.add(i) = (e3 >> 4) as u8;
            let c3 = u32::from(e3 & 0x0F);
            b3 >>= c3;
            u3 += c3;
        }
    }

    // Verify none of the 4 bitstreams overran their byte slice (catches truncated streams).
    lz_ensure!(
        p0 + (u0 as usize).div_ceil(8) <= st0.len()
            && p1 + (u1 as usize).div_ceil(8) <= st1.len()
            && p2 + (u2 as usize).div_ceil(8) <= st2.len()
            && p3 + (u3 as usize).div_ceil(8) <= st3.len(),
        "truncated small_huff bitstream"
    );

    Ok(orig_len)
}
