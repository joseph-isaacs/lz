//! Fast 1-probe LZ4-style hash-table matcher with configurable `min_offset`.
//!
//! Shared by both `seq_lz` (Option 1) and `wavelet_lz` (Option 2) so we can compare
//! `(LL, ML, OF)` vs `is_match` bitmap entropy coding on the exact same LZ77 parse.

pub const MIN_MATCH: usize = 4;
pub const MAX_OFFSET: usize = 65_535;
const HASH_BITS: usize = 15;
const HASH_SIZE: usize = 1 << HASH_BITS;

/// A single LZ77 sequence: `lit_len` literals starting at `lit_start`, followed by a match
/// of length `match_len` (`>= MIN_MATCH`) at backward `offset` (`>= min_offset`).
#[derive(Clone, Copy, Debug)]
pub struct Sequence {
    pub lit_start: u32,
    pub lit_len: u32,
    pub offset: u32,
    pub match_len: u32,
}

#[derive(Debug, Default)]
pub struct LzParse {
    pub sequences: Vec<Sequence>,
    pub tail_lit_start: usize,
    pub tail_lit_len: usize,
}

#[inline(always)]
fn hash4(v: u32) -> usize {
    (v.wrapping_mul(2_654_435_761) >> (32 - HASH_BITS)) as usize
}

#[inline(always)]
fn read_u32_le(src: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes(src[pos..pos + 4].try_into().unwrap())
}

#[inline(always)]
fn read_u64_le(src: &[u8], pos: usize) -> u64 {
    u64::from_le_bytes(src[pos..pos + 8].try_into().unwrap())
}

/// Counts matching bytes starting at `a` and `b` up to `limit` (on `b`).
#[inline(always)]
fn match_length(src: &[u8], mut a: usize, mut b: usize, limit: usize) -> usize {
    let start = b;
    while b + 8 <= limit {
        let diff = read_u64_le(src, a) ^ read_u64_le(src, b);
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

/// Parses `src` into LZ77 sequences using a 1-probe LZ4-style hash table.
///
/// Setting `min_offset = 16` forbids tiny overlapping copies so the decoder can use
/// branch-light 16-byte unaligned wildcopies. Setting `min_offset = 1` enables full RLE.
pub fn parse_lz77(src: &[u8], min_offset: usize) -> LzParse {
    let min_offset = min_offset.max(1);
    let len = src.len();
    if len < 12 {
        return LzParse {
            sequences: Vec::new(),
            tail_lit_start: 0,
            tail_lit_len: len,
        };
    }

    let mut table = vec![u32::MAX; HASH_SIZE];
    let mut sequences = Vec::with_capacity(len / 16);
    let match_limit = len - 5; // keep at least 5 bytes at end for safe u32/wildcopy tail
    let mut anchor = 0usize;
    let mut pos = 0usize;

    while pos < match_limit {
        let mut step = 1usize;
        let mut search_match_nb = 1usize << 6;
        let mut candidate = 0usize;
        let mut found = false;

        loop {
            let h = hash4(read_u32_le(src, pos));
            let prev = table[h];
            table[h] = pos as u32;

            if prev != u32::MAX {
                let prev_usize = prev as usize;
                let offset = pos - prev_usize;
                if offset >= min_offset
                    && offset <= MAX_OFFSET
                    && read_u32_le(src, prev_usize) == read_u32_le(src, pos)
                {
                    candidate = prev_usize;
                    found = true;
                    break;
                }
            }

            let next_pos = pos + step;
            search_match_nb += 1;
            step = search_match_nb >> 6;
            if next_pos >= match_limit {
                pos = len;
                break;
            }
            pos = next_pos;
        }

        if !found {
            break;
        }

        // Extend match backward if possible (while staying >= anchor and respecting min_offset)
        while pos > anchor && candidate > 0 && src[pos - 1] == src[candidate - 1] {
            pos -= 1;
            candidate -= 1;
        }

        let offset = pos - candidate;
        let mlen = MIN_MATCH + match_length(src, candidate + MIN_MATCH, pos + MIN_MATCH, len - 5);

        sequences.push(Sequence {
            lit_start: anchor as u32,
            lit_len: (pos - anchor) as u32,
            offset: offset as u32,
            match_len: mlen as u32,
        });

        pos += mlen;
        anchor = pos;

        // Populate hash table for a couple positions near the end of the match
        if pos >= 2 && pos < match_limit {
            let h = hash4(read_u32_le(src, pos - 2));
            table[h] = (pos - 2) as u32;
        }
    }

    LzParse {
        sequences,
        tail_lit_start: anchor,
        tail_lit_len: len - anchor,
    }
}

/// Fast overlapping/non-overlapping LZ copy helper.
#[inline(always)]
pub unsafe fn copy_match_fast(dst: *mut u8, mut out_pos: usize, offset: usize, len: usize) {
    unsafe {
        if offset >= 16 {
            let mut src_ptr = dst.add(out_pos - offset);
            let mut dst_ptr = dst.add(out_pos);
            let end_ptr = dst_ptr.add(len);
            // Caller guarantees at least 16 bytes of scratch slack at end of `dst`
            while dst_ptr < end_ptr {
                core::ptr::copy_nonoverlapping(src_ptr, dst_ptr, 16);
                src_ptr = src_ptr.add(16);
                dst_ptr = dst_ptr.add(16);
            }
        } else if offset == 1 {
            let b = *dst.add(out_pos - 1);
            core::ptr::write_bytes(dst.add(out_pos), b, len);
        } else {
            let end = out_pos + len;
            while out_pos < end {
                *dst.add(out_pos) = *dst.add(out_pos - offset);
                out_pos += 1;
            }
        }
    }
}
