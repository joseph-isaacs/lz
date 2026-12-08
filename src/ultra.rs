// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! `PVLZ-Ultra` (`Level::Ultra`, block `mode = 14`):
//! - Software-pipelined Binary Search Tree (BST) matchfinder (up to `128 MiB` window,
//!   `MAX_LIVE = 8` concurrent descents with `prfm` prefetch) + `ht2` + `ht3` short match tables.
//! - Stratified incompressible fast-exit (`4 x 1 KiB` sample entropy + quick 4B hash probe).
//! - 2-pass iterative exact-price DP:
//!   - Pass 1: 1-path forward DP -> empirical symbol histograms & bit-lengths.
//!   - Pass 2: sorted 3-path arrival-state DP with fast-reject & slot pruning.
//! - Auto-selected literal modeling per `256 KiB` block:
//!   `Lit1`, `LitPos4`, `LitLam2`, `LitSubLam`, `LitPrev4`.
//! - Entropy coding via `PIVCO-PHA` (`ByteEncoder` / `ByteDecoder`).
//! - Register-resident `#[inline(never)]` NEON decode kernels with `select_unpredictable` LRU
//!   updates and two-phase `CHECK_OFF` elimination.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::inline_always,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use core::array;
use core::hint::select_unpredictable;
use core::mem;
use core::ptr;

use pivco::ByteDecoder;
use pivco::ByteEncoder;
use pivco::ByteOptions;
use pivco::JointEffort;
use pivco::decompressed_len as pivco_decompressed_len;

use crate::error::Result;
use crate::error::lz_ensure as pivco_ensure;
use crate::error::lz_err as pivco_err;

// ============================================================================
// Constants & Wire Format
// ============================================================================

/// Block size for `PVLZ-Ultra` (`256 KiB`).
pub(crate) const ULTRA_BLOCK_SIZE: usize = 256 * 1024;
/// PVLZ block mode byte for `PVLZ-Ultra`.
pub(crate) const PVLZ_MODE_ULTRA: u8 = 14;

const MIN_WIN_SIZE: usize = 1024 * 1024; // 1 MiB
const MAX_WIN_SIZE: usize = 128 * 1024 * 1024; // 128 MiB
const WIN_SAFETY_MARGIN: usize = 64;

const HASH4_BITS: u32 = 18;
const HASH4_SIZE: usize = 1 << HASH4_BITS;
const HASH3_BITS: u32 = 16;
const HASH3_SIZE: usize = 1 << HASH3_BITS;

const MAX_LIVE: usize = 8;
const BT_MAX_DEPTH: u32 = 32;
const BT_NICE_LEN: usize = 192;
const BT_FAST_SKIP_LEN: usize = 256;
const MAX_MATCHES_PER_POS: usize = 16;

const BIT_SHIFT: u32 = 4; // 1/16 bit fixed-point resolution
const BIT_ONE: u32 = 1 << BIT_SHIFT;
const INF_COST: u32 = u32::MAX / 4;
/// Slot pruning threshold in Pass 2: 7 bits (`112 / 16`) worse than slot 0.
const P2_PRUNE_DELTA: u32 = 112;

const LIT_MODE_1: u8 = 0;
const LIT_MODE_POS4: u8 = 1;
const LIT_MODE_LAM2: u8 = 2;
const LIT_MODE_SUBLAM: u8 = 3;
const LIT_MODE_PREV4: u8 = 4;

const STREAM_PIVCO_FLAG: u32 = 1 << 31;
const STREAM_LEN_MASK: u32 = !STREAM_PIVCO_FLAG;

// ============================================================================
// Lookup Tables (CMD, OFF, PREV_CTX_4, OVERLAP_SHUF_TAB)
// ============================================================================

/// Asymmetric 256-symbol `cmd` LUT (`r0, r1, r2` + `ll <= 6, ml <= 16`):
/// - `0..128`:   `new_off` (kind=0), `ll in 0..=6` (7=ovf), `ml in 2..=16` (17=ovf)
/// - `128..192`: `rep0`    (kind=1), `ll in 0..=2` (3=ovf), `ml in 2..=16` (17=ovf)
/// - `192..224`: `rep1`    (kind=2), `ll in 0..=2` (3=ovf), `ml in 2..=8`  (9=ovf)
/// - `224..256`: `rep2`    (kind=3), `ll in 0..=2` (3=ovf), `ml in 2..=8`  (9=ovf)
static CMD_LUT: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut c = 0usize;
    while c < 256 {
        let (kind, ll, ll_max, ml_c, ml_max_c) = if c < 128 {
            (0u64, (c >> 4) & 7, 7usize, c & 15, 15usize)
        } else if c < 192 {
            (1u64, ((c - 128) >> 4) & 3, 3usize, c & 15, 15usize)
        } else if c < 224 {
            (2u64, ((c - 192) >> 3) & 3, 3usize, c & 7, 7usize)
        } else {
            (3u64, ((c - 224) >> 3) & 3, 3usize, c & 7, 7usize)
        };
        let ml = ml_c + 2;
        let ll_ovf = if ll == ll_max { 1u64 << 62 } else { 0 };
        let ml_ovf = if ml_c == ml_max_c { 1u64 << 63 } else { 0 };
        let any_ovf = if ll == ll_max || ml_c == ml_max_c {
            1u64 << 61
        } else {
            0
        };
        t[c] = (ll as u64) | ((ml as u64) << 8) | (kind << 16) | any_ovf | ll_ovf | ml_ovf;
        c += 1;
    }
    t
};

#[inline(always)]
fn encode_cmd(ll: usize, ml: usize, off_kind: u8) -> (u8, usize, usize) {
    debug_assert!(ml >= 2);
    match off_kind {
        0 => {
            let lc = ll.min(7);
            let mc = (ml - 2).min(15);
            let cmd = ((lc << 4) | mc) as u8;
            (
                cmd,
                if ll >= 7 { ll - 7 } else { usize::MAX },
                if ml >= 17 { ml - 17 } else { usize::MAX },
            )
        }
        1 => {
            let lc = ll.min(3);
            let mc = (ml - 2).min(15);
            let cmd = (128 + (lc << 4) + mc) as u8;
            (
                cmd,
                if ll >= 3 { ll - 3 } else { usize::MAX },
                if ml >= 17 { ml - 17 } else { usize::MAX },
            )
        }
        2 => {
            let lc = ll.min(3);
            let mc = (ml - 2).min(7);
            let cmd = (192 + (lc << 3) + mc) as u8;
            (
                cmd,
                if ll >= 3 { ll - 3 } else { usize::MAX },
                if ml >= 9 { ml - 9 } else { usize::MAX },
            )
        }
        _ => {
            let lc = ll.min(3);
            let mc = (ml - 2).min(7);
            let cmd = (224 + (lc << 3) + mc) as u8;
            (
                cmd,
                if ll >= 3 { ll - 3 } else { usize::MAX },
                if ml >= 9 { ml - 9 } else { usize::MAX },
            )
        }
    }
}

/// 2-bit mantissa offset table (`oc in 0..=103`, covers `off in 1..=134_217_728`).
const MAX_OFF_CODES: usize = 104;

static OFF_TAB: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut oc = 0usize;
    while oc < 8 {
        t[oc] = (oc + 1) as u64;
        oc += 1;
    }
    while oc < MAX_OFF_CODES {
        let adj = oc - 8;
        let nb = (adj >> 2) + 1; // 1..=24
        let mant = adj & 3;
        let base = ((4 + mant) << nb) + 1;
        let mask = (1u64 << nb) - 1;
        t[oc] = (base as u64) | (mask << 28) | ((nb as u64) << 56);
        oc += 1;
    }
    t
};

#[inline(always)]
fn encode_off(off: usize) -> (u8, u32, u32) {
    debug_assert!((1..=MAX_WIN_SIZE).contains(&off));
    if off <= 8 {
        ((off - 1) as u8, 0, 0)
    } else {
        let v = off - 1;
        let msb = v.ilog2(); // 3..=26
        let nb = msb - 2; // 1..=24
        let mant = ((v >> nb) & 3) as u8;
        let oc = 8 + (((msb - 3) as u8) << 2) + mant;
        let extra = (v & ((1usize << nb) - 1)) as u32;
        (oc, extra, nb)
    }
}

#[inline(always)]
fn off_code_only(off: usize) -> u8 {
    if off <= 8 {
        (off - 1) as u8
    } else {
        let v = off - 1;
        let msb = v.ilog2();
        let nb = msb - 2;
        let mant = ((v >> nb) & 3) as u8;
        8 + (((msb - 3) as u8) << 2) + mant
    }
}

/// Static 4-context classifier on previous byte for `LitPrev4` (order-1 literal modeling).
static PREV_CTX_4: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        t[i] = if b <= 0x2F
            || matches!(
                b,
                b':' | b';' | b'=' | b'?' | b'@' | b'[' | b']' | b'{' | b'}' | b'|'
            ) {
            0
        } else if matches!(
            b,
            b'a' | b'e' | b'i' | b'o' | b'u' | b'r' | b's' | b't' | b'n' | b'l'
        ) {
            1
        } else if b.is_ascii_lowercase() || b.is_ascii_digit() {
            2
        } else {
            3
        };
        i += 1;
    }
    t
};

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[repr(align(16))]
struct OverlapTable([[u8; 16]; 16]);

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
static OVERLAP_SHUF_TAB: OverlapTable = {
    let mut t = [[0u8; 16]; 16];
    let mut off = 1usize;
    while off < 16 {
        let mut i = 0usize;
        while i < 16 {
            t[off][i] = (i % off) as u8;
            i += 1;
        }
        off += 1;
    }
    OverlapTable(t)
};

// ============================================================================
// Low-level Helpers (`no_std`)
// ============================================================================

/// `no_std`-compatible `log2(x)` for `x > 0.0` (accurate to `< 2e-5`).
#[inline]
fn fast_log2(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp = (((bits >> 52) & 0x7ff) as i32) - 1023;
    let mant = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    let u = (mant - 1.0) / (mant + 1.0);
    let u2 = u * u;
    let ln_m = 2.0 * u * (1.0 + u2 * (1.0 / 3.0 + u2 * (1.0 / 5.0 + u2 * (1.0 / 7.0))));
    f64::from(exp) + ln_m * core::f64::consts::LOG2_E
}

#[inline(always)]
unsafe fn read_u16_le(p: *const u8) -> u16 {
    unsafe { u16::from_le(p.cast::<u16>().read_unaligned()) }
}

#[inline(always)]
unsafe fn read_u32_le(p: *const u8) -> u32 {
    unsafe { u32::from_le(p.cast::<u32>().read_unaligned()) }
}

#[inline(always)]
unsafe fn read_u64_le(p: *const u8) -> u64 {
    unsafe { u64::from_le(p.cast::<u64>().read_unaligned()) }
}

#[inline(always)]
fn hash4_u32(v: u32) -> usize {
    (v.wrapping_mul(0x9E37_79B1) >> (32 - HASH4_BITS)) as usize
}

#[inline(always)]
fn hash3_u32(v: u32) -> usize {
    ((v & 0x00FF_FFFF).wrapping_mul(0x1E35_A7BD) >> (32 - HASH3_BITS)) as usize
}

#[inline(always)]
fn prefetch_read(p: *const u8) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{p}]",
            p = in(reg) p,
            options(nostack, preserves_flags, readonly)
        );
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = p;
}

#[inline(always)]
unsafe fn copy16_neon(dst: *mut u8, src: *const u8) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe {
        use core::arch::aarch64::vld1q_u8;
        use core::arch::aarch64::vst1q_u8;
        vst1q_u8(dst, vld1q_u8(src));
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    unsafe {
        dst.cast::<u128>()
            .write_unaligned(src.cast::<u128>().read_unaligned());
    }
}

#[inline(always)]
unsafe fn copy32_neon(dst: *mut u8, src: *const u8) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe {
        use core::arch::aarch64::vld1q_u8;
        use core::arch::aarch64::vst1q_u8;
        let a = vld1q_u8(src);
        let b = vld1q_u8(src.add(16));
        vst1q_u8(dst, a);
        vst1q_u8(dst.add(16), b);
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    unsafe {
        let a = src.cast::<u128>().read_unaligned();
        let b = src.add(16).cast::<u128>().read_unaligned();
        dst.cast::<u128>().write_unaligned(a);
        dst.add(16).cast::<u128>().write_unaligned(b);
    }
}

/// Fast `#[cold]` overlap copier (`off in 1..16`, caller guarantees `>= 32B` writable headroom
/// past `mp + ml`).
#[cold]
#[inline(never)]
unsafe fn copy_ultra_overlap_cold(mp: *mut u8, off: usize, ml: usize) {
    unsafe {
        let sp = mp.sub(off);
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::vdupq_n_u8;
            use core::arch::aarch64::vld1q_u8;
            use core::arch::aarch64::vqtbl1q_u8;
            use core::arch::aarch64::vst1q_u8;
            if off == 1 {
                let v = vdupq_n_u8(*sp);
                let mut k = 0usize;
                loop {
                    vst1q_u8(mp.add(k), v);
                    vst1q_u8(mp.add(k + 16), v);
                    k += 32;
                    if k >= ml {
                        break;
                    }
                }
            } else {
                let raw = vld1q_u8(sp);
                let shuf = vld1q_u8(OVERLAP_SHUF_TAB.0[off].as_ptr());
                let pat = vqtbl1q_u8(raw, shuf);
                let stride = 16 - (16 % off);
                let mut k = 0usize;
                loop {
                    vst1q_u8(mp.add(k), pat);
                    k += stride;
                    if k >= ml {
                        break;
                    }
                }
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        {
            for k in 0..ml {
                *mp.add(k) = *sp.add(k);
            }
        }
    }
}

/// Exact match copier that NEVER writes past `out_ptr + out_pos + ml`.
#[cold]
#[inline(never)]
unsafe fn copy_match_exact(out_ptr: *mut u8, out_pos: usize, off: usize, ml: usize) {
    unsafe {
        let dst = out_ptr.add(out_pos);
        let src = out_ptr.add(out_pos - off);
        if off >= ml {
            ptr::copy_nonoverlapping(src, dst, ml);
        } else if off == 1 {
            ptr::write_bytes(dst, *src, ml);
        } else {
            let mut copied = 0usize;
            while copied < ml {
                let chunk = (ml - copied).min(off);
                ptr::copy_nonoverlapping(src, dst.add(copied), chunk);
                copied += chunk;
            }
        }
    }
}

#[inline(always)]
fn common_prefix_len(input: &[u8], a: usize, b: usize, max_len: usize) -> usize {
    let mut n = 0usize;
    let pa = unsafe { input.as_ptr().add(a) };
    let pb = unsafe { input.as_ptr().add(b) };
    while n + 8 <= max_len {
        let diff = unsafe { read_u64_le(pa.add(n)) ^ read_u64_le(pb.add(n)) };
        if diff != 0 {
            return n + (diff.trailing_zeros() >> 3) as usize;
        }
        n += 8;
    }
    while n < max_len && unsafe { *pa.add(n) == *pb.add(n) } {
        n += 1;
    }
    n
}

fn push_overflow_len(rem: usize, buf: &mut Vec<u8>) {
    if rem < 254 {
        buf.push(rem as u8);
    } else if rem < 254 + 65536 {
        buf.push(254);
        buf.extend_from_slice(&((rem - 254) as u16).to_le_bytes());
    } else {
        buf.push(255);
        buf.extend_from_slice(&(rem as u32).to_le_bytes());
    }
}

#[cold]
#[inline(never)]
fn read_overflow_len(buf: &[u8], pos: &mut usize) -> Option<usize> {
    let b = *buf.get(*pos)?;
    *pos += 1;
    match b.cmp(&254) {
        core::cmp::Ordering::Less => Some(usize::from(b)),
        core::cmp::Ordering::Equal => {
            if *pos + 2 > buf.len() {
                return None;
            }
            let v = u16::from_le_bytes([buf[*pos], buf[*pos + 1]]) as usize;
            *pos += 2;
            Some(254 + v)
        }
        core::cmp::Ordering::Greater => {
            if *pos + 4 > buf.len() {
                return None;
            }
            let v = u32::from_le_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]])
                as usize;
            *pos += 4;
            Some(v)
        }
    }
}

struct BitWriter {
    buf: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            acc: 0,
            bits: 0,
        }
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.acc = 0;
        self.bits = 0;
    }

    #[inline(always)]
    fn write_bits(&mut self, val: u32, nb: u32) {
        self.acc |= u64::from(val) << self.bits;
        self.bits += nb;
        while self.bits >= 8 {
            self.buf.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.bits -= 8;
        }
    }

    fn finish(&mut self) -> &[u8] {
        if self.bits > 0 {
            self.buf.push((self.acc & 0xFF) as u8);
            self.acc = 0;
            self.bits = 0;
        }
        &self.buf
    }
}

// ============================================================================
// Incompressible Fast-Exit Check
// ============================================================================

fn is_incompressible_block(block: &[u8]) -> bool {
    if block.len() < 4096 {
        return false;
    }
    // 4 KiB stratified sample (4 x 1 KiB)
    let mut hist = [0u32; 256];
    let step = (block.len() - 1024) / 3;
    for s in 0..4 {
        let base = if s == 3 { block.len() - 1024 } else { s * step };
        for &b in &block[base..base + 1024] {
            hist[usize::from(b)] += 1;
        }
    }
    let total = 4096.0f64;
    let mut ent = 0.0f64;
    for &c in &hist {
        if c > 0 {
            let p = f64::from(c) / total;
            ent -= p * fast_log2(p);
        }
    }
    if ent < 7.6 {
        return false;
    }
    // Quick 4-byte hash probe on first 4 KiB (every 4th byte = 1024 probes)
    let mut local_ht = [0u32; 4096];
    let mut hits = 0usize;
    let mut p = 0usize;
    let limit = 4096 - 4;
    while p < limit {
        let v = unsafe { read_u32_le(block.as_ptr().add(p)) };
        let h = (v.wrapping_mul(0x9E37_79B1) >> 20) as usize;
        let prev = local_ht[h];
        local_ht[h] = (p + 1) as u32;
        if prev != 0 {
            let q = (prev - 1) as usize;
            if unsafe { read_u32_le(block.as_ptr().add(q)) } == v {
                hits += 1;
            }
        }
        p += 4;
    }
    hits < 20
}

// ============================================================================
// Software-Pipelined Binary Search Tree (BST) Matchfinder
// ============================================================================

#[derive(Clone, Copy, Default)]
struct Match {
    len: u32,
    dis: u32,
}

#[derive(Clone, Copy)]
struct BtSlot {
    active: bool,
    pos: usize,
    h4: u32,
    cur: u32,
    left_link: usize,
    right_link: usize,
    len_left: usize,
    len_right: usize,
    best_ml: usize,
    depth: u32,
    m_count: usize,
    matches: [Match; MAX_MATCHES_PER_POS],
}

impl Default for BtSlot {
    fn default() -> Self {
        Self {
            active: false,
            pos: 0,
            h4: 0,
            cur: 0,
            left_link: 0,
            right_link: 0,
            len_left: 0,
            len_right: 0,
            best_ml: 0,
            depth: 0,
            m_count: 0,
            matches: [Match::default(); MAX_MATCHES_PER_POS],
        }
    }
}

struct BtMatchFinder {
    win_cap: usize,
    win_mask: usize,
    bt_left: Vec<u32>,
    bt_right: Vec<u32>,
    hash4: Vec<u32>,
    ht3: Vec<u32>,
    ht2: Vec<u32>,
    match_arena: Vec<Match>,
    pos_span: Vec<(u32, u16)>,
}

impl BtMatchFinder {
    fn new(input_len: usize) -> Self {
        let win_cap = input_len
            .next_power_of_two()
            .clamp(MIN_WIN_SIZE, MAX_WIN_SIZE);
        Self {
            win_cap,
            win_mask: win_cap - 1,
            bt_left: vec![0u32; win_cap],
            bt_right: vec![0u32; win_cap],
            hash4: vec![0u32; HASH4_SIZE],
            ht3: vec![0u32; HASH3_SIZE],
            ht2: vec![0u32; 65536],
            match_arena: Vec::with_capacity(ULTRA_BLOCK_SIZE * 4),
            pos_span: vec![(0, 0); ULTRA_BLOCK_SIZE],
        }
    }

    fn reset(&mut self, input_len: usize) {
        let needed = input_len
            .next_power_of_two()
            .clamp(MIN_WIN_SIZE, MAX_WIN_SIZE);
        if needed != self.win_cap {
            self.win_cap = needed;
            self.win_mask = needed - 1;
            self.bt_left.resize(needed, 0);
            self.bt_right.resize(needed, 0);
        }
        self.bt_left.fill(0);
        self.bt_right.fill(0);
        self.hash4.fill(0);
        self.ht3.fill(0);
        self.ht2.fill(0);
    }

    #[inline(always)]
    fn write_link(&mut self, link: usize, val: u32) {
        let idx = link >> 1;
        if (link & 1) == 0 {
            unsafe { *self.bt_left.get_unchecked_mut(idx) = val };
        } else {
            unsafe { *self.bt_right.get_unchecked_mut(idx) = val };
        }
    }

    fn find_matches_block(&mut self, input: &[u8], block_start: usize, block_end: usize) {
        let blen = block_end - block_start;
        self.match_arena.clear();
        if self.pos_span.len() < blen {
            self.pos_span.resize(blen, (0, 0));
        }
        self.pos_span[..blen].fill((0, 0));

        let max_dis = self.win_cap - WIN_SAFETY_MARGIN;
        let win_mask = self.win_mask;
        let mut slots = [BtSlot::default(); MAX_LIVE];
        let mut live_count = 0usize;
        let mut next_pos = block_start;
        let mut fast_skip_until = block_start;
        let bt_limit = block_end.saturating_sub(3).max(block_start);

        loop {
            // 1. Refill empty slots (checking for hash4 collision with active slots)
            while live_count < MAX_LIVE && next_pos < bt_limit {
                if next_pos < fast_skip_until {
                    next_pos = fast_skip_until.min(bt_limit);
                    if next_pos >= bt_limit {
                        break;
                    }
                }
                let p = next_pos;
                let v4 = unsafe { read_u32_le(input.as_ptr().add(p)) };
                let h4 = hash4_u32(v4) as u32;

                let mut collision = false;
                for s in &slots {
                    if s.active && s.h4 == h4 {
                        collision = true;
                        break;
                    }
                }
                if collision {
                    break;
                }

                let Some(slot_idx) = slots.iter().position(|s| !s.active) else {
                    break;
                };
                let slot = &mut slots[slot_idx];
                slot.active = true;
                slot.pos = p;
                slot.h4 = h4;
                slot.m_count = 0;
                slot.best_ml = 1;

                // Direct ht2 lookup (ml = 2, dis <= 1024)
                let k2 = (v4 & 0xFFFF) as usize;
                let q2_enc = unsafe { *self.ht2.get_unchecked(k2) };
                unsafe { *self.ht2.get_unchecked_mut(k2) = (p + 1) as u32 };
                if q2_enc != 0 {
                    let q2 = (q2_enc - 1) as usize;
                    let d2 = p - q2;
                    if d2 <= 1024 && d2 > 0 {
                        let max_l = (block_end - p).min(4096);
                        let ml = 2 + common_prefix_len(input, p + 2, q2 + 2, max_l - 2);
                        slot.matches[0] = Match {
                            len: ml as u32,
                            dis: d2 as u32,
                        };
                        slot.m_count = 1;
                        slot.best_ml = ml;
                    }
                }

                // Direct ht3 lookup (ml = 3, dis <= 65535)
                let k3 = hash3_u32(v4);
                let q3_enc = unsafe { *self.ht3.get_unchecked(k3) };
                unsafe { *self.ht3.get_unchecked_mut(k3) = (p + 1) as u32 };
                if q3_enc != 0 {
                    let q3 = (q3_enc - 1) as usize;
                    let d3 = p - q3;
                    if d3 <= 65535
                        && d3 > 0
                        && (unsafe { read_u32_le(input.as_ptr().add(q3)) } ^ v4).trailing_zeros()
                            >= 24
                    {
                        let max_l = (block_end - p).min(4096);
                        let ml = 3 + common_prefix_len(input, p + 3, q3 + 3, max_l - 3);
                        if ml > slot.best_ml {
                            slot.matches[slot.m_count] = Match {
                                len: ml as u32,
                                dis: d3 as u32,
                            };
                            slot.m_count += 1;
                            slot.best_ml = ml;
                        }
                    }
                }

                // Initialize BST descent for hash4[h4]
                let cur = unsafe { *self.hash4.get_unchecked(h4 as usize) };
                unsafe { *self.hash4.get_unchecked_mut(h4 as usize) = (p + 1) as u32 };
                let p_slot = p & win_mask;
                slot.cur = cur;
                slot.left_link = p_slot << 1;
                slot.right_link = (p_slot << 1) | 1;
                slot.len_left = 0;
                slot.len_right = 0;
                slot.depth = 0;

                if cur != 0 {
                    let q = (cur - 1) as usize;
                    if p - q < max_dis {
                        unsafe {
                            prefetch_read(input.as_ptr().add(q));
                            prefetch_read(self.bt_left.as_ptr().add(q & win_mask).cast());
                            prefetch_read(self.bt_right.as_ptr().add(q & win_mask).cast());
                        }
                    }
                }

                live_count += 1;
                next_pos += 1;
            }

            if live_count == 0 {
                break;
            }

            // 2. Step every active slot by 1 BST level
            for s_idx in 0..MAX_LIVE {
                if !slots[s_idx].active {
                    continue;
                }
                let p = slots[s_idx].pos;
                let cur = slots[s_idx].cur;
                let done = if cur == 0 || slots[s_idx].depth >= BT_MAX_DEPTH {
                    self.write_link(slots[s_idx].left_link, 0);
                    self.write_link(slots[s_idx].right_link, 0);
                    true
                } else {
                    let q = (cur - 1) as usize;
                    let dis = p - q;
                    if dis >= max_dis {
                        self.write_link(slots[s_idx].left_link, 0);
                        self.write_link(slots[s_idx].right_link, 0);
                        true
                    } else {
                        let lcp = slots[s_idx].len_left.min(slots[s_idx].len_right);
                        let cmp_limit = (input.len() - p).min(4096);
                        let ml_full = if lcp < cmp_limit {
                            lcp + common_prefix_len(input, p + lcp, q + lcp, cmp_limit - lcp)
                        } else {
                            cmp_limit
                        };
                        let ml = ml_full.min(block_end - p);

                        if ml >= 4 && ml > slots[s_idx].best_ml {
                            let mc = slots[s_idx].m_count;
                            if mc < MAX_MATCHES_PER_POS {
                                slots[s_idx].matches[mc] = Match {
                                    len: ml as u32,
                                    dis: dis as u32,
                                };
                                slots[s_idx].m_count = mc + 1;
                            } else {
                                slots[s_idx].matches[MAX_MATCHES_PER_POS - 1] = Match {
                                    len: ml as u32,
                                    dis: dis as u32,
                                };
                            }
                            slots[s_idx].best_ml = ml;
                        }

                        let q_slot = q & win_mask;
                        if ml_full >= BT_NICE_LEN || p + ml_full >= input.len() {
                            let ql = unsafe { *self.bt_left.get_unchecked(q_slot) };
                            let qr = unsafe { *self.bt_right.get_unchecked(q_slot) };
                            self.write_link(slots[s_idx].left_link, ql);
                            self.write_link(slots[s_idx].right_link, qr);
                            true
                        } else {
                            let bp = unsafe { *input.get_unchecked(p + ml_full) };
                            let bq = unsafe { *input.get_unchecked(q + ml_full) };
                            let next_cur = if bq < bp {
                                self.write_link(slots[s_idx].left_link, cur);
                                slots[s_idx].left_link = (q_slot << 1) | 1;
                                slots[s_idx].len_left = ml_full.min(BT_NICE_LEN);
                                unsafe { *self.bt_right.get_unchecked(q_slot) }
                            } else {
                                self.write_link(slots[s_idx].right_link, cur);
                                slots[s_idx].right_link = q_slot << 1;
                                slots[s_idx].len_right = ml_full.min(BT_NICE_LEN);
                                unsafe { *self.bt_left.get_unchecked(q_slot) }
                            };
                            slots[s_idx].cur = next_cur;
                            slots[s_idx].depth += 1;

                            if next_cur != 0 {
                                let nq = (next_cur - 1) as usize;
                                if p - nq < max_dis {
                                    let nlcp = slots[s_idx].len_left.min(slots[s_idx].len_right);
                                    unsafe {
                                        prefetch_read(
                                            input.as_ptr().add((nq + nlcp).min(input.len() - 1)),
                                        );
                                        prefetch_read(
                                            self.bt_left.as_ptr().add(nq & win_mask).cast(),
                                        );
                                        prefetch_read(
                                            self.bt_right.as_ptr().add(nq & win_mask).cast(),
                                        );
                                    }
                                }
                            }
                            false
                        }
                    }
                };

                if done {
                    let mc = slots[s_idx].m_count;
                    if mc > 0 {
                        let start = self.match_arena.len() as u32;
                        self.match_arena
                            .extend_from_slice(&slots[s_idx].matches[..mc]);
                        self.pos_span[p - block_start] = (start, mc as u16);
                    }
                    if slots[s_idx].best_ml >= BT_FAST_SKIP_LEN {
                        fast_skip_until = fast_skip_until.max(p + slots[s_idx].best_ml);
                    }
                    slots[s_idx].active = false;
                    live_count -= 1;
                }
            }
        }

        // Handle last 3 positions (ht2 only)
        for p in bt_limit..block_end.saturating_sub(1) {
            let mut tmp = [Match::default(); 2];
            let mut mc = 0usize;
            let k2 = unsafe { read_u16_le(input.as_ptr().add(p)) } as usize;
            let q2_enc = self.ht2[k2];
            self.ht2[k2] = (p + 1) as u32;
            if q2_enc != 0 {
                let q2 = (q2_enc - 1) as usize;
                let d2 = p - q2;
                if d2 <= 1024 && d2 > 0 {
                    let ml = common_prefix_len(input, p, q2, block_end - p);
                    if ml >= 2 {
                        tmp[mc] = Match {
                            len: ml as u32,
                            dis: d2 as u32,
                        };
                        mc += 1;
                    }
                }
            }
            if mc > 0 {
                let start = self.match_arena.len() as u32;
                self.match_arena.extend_from_slice(&tmp[..mc]);
                self.pos_span[p - block_start] = (start, mc as u16);
            }
        }
    }

    #[inline(always)]
    fn matches_at(&self, rel: usize) -> &[Match] {
        let (start, count) = unsafe { *self.pos_span.get_unchecked(rel) };
        let s = start as usize;
        unsafe { self.match_arena.get_unchecked(s..s + usize::from(count)) }
    }
}

// ============================================================================
// Price Model (Exact Empirical Bit-Lengths)
// ============================================================================

#[derive(Clone)]
struct Prices {
    lit_cost: [u16; 256],
    cmd_cost: [u16; 256],
    off_total_cost: [u16; MAX_OFF_CODES],
    ex_ll_cost: [u16; 256],
    ex_ml_cost: [u16; 256],
    ll_penalty: [u32; 9],
}

impl Prices {
    fn initial() -> Self {
        let mut p = Self {
            lit_cost: [6 * BIT_ONE as u16; 256],
            cmd_cost: [0u16; 256],
            off_total_cost: [0u16; MAX_OFF_CODES],
            ex_ll_cost: [6 * BIT_ONE as u16; 256],
            ex_ml_cost: [6 * BIT_ONE as u16; 256],
            ll_penalty: [0; 9],
        };
        for c in 0..256 {
            let e = CMD_LUT[c];
            let ll = (e & 0xFF) as u32;
            let ml = ((e >> 8) & 0xFF) as u32;
            let kind = ((e >> 16) & 3) as u32;
            let base = match kind {
                0 => 6 * BIT_ONE,
                1 => 5 * BIT_ONE,
                _ => 7 * BIT_ONE,
            };
            p.cmd_cost[c] = (base + ll * 4 + (ml.saturating_sub(2) / 2) * 3) as u16;
        }
        for oc in 0..MAX_OFF_CODES {
            let nb = (OFF_TAB[oc] >> 56) as u32;
            p.off_total_cost[oc] = (5 * BIT_ONE + nb * BIT_ONE) as u16;
        }
        p.recompute_ll_penalty();
        p
    }

    fn from_histograms(
        lit_h: &[u32; 256],
        cmd_h: &[u32; 256],
        off_h: &[u32; MAX_OFF_CODES],
        ex_ll_h: &[u32; 256],
        ex_ml_h: &[u32; 256],
    ) -> Self {
        let mut p = Self {
            lit_cost: [0u16; 256],
            cmd_cost: [0u16; 256],
            off_total_cost: [0u16; MAX_OFF_CODES],
            ex_ll_cost: [0u16; 256],
            ex_ml_cost: [0u16; 256],
            ll_penalty: [0; 9],
        };
        Self::fill_sym_costs(lit_h, &mut p.lit_cost, 12 * BIT_ONE);
        Self::fill_sym_costs(cmd_h, &mut p.cmd_cost, 12 * BIT_ONE);
        Self::fill_sym_costs(ex_ll_h, &mut p.ex_ll_cost, 11 * BIT_ONE);
        Self::fill_sym_costs(ex_ml_h, &mut p.ex_ml_cost, 11 * BIT_ONE);

        let mut off_sym = [0u16; MAX_OFF_CODES];
        Self::fill_sym_costs(off_h, &mut off_sym, 11 * BIT_ONE);
        for oc in 0..MAX_OFF_CODES {
            let nb = (OFF_TAB[oc] >> 56) as u32;
            p.off_total_cost[oc] = off_sym[oc] + (nb * BIT_ONE) as u16;
        }
        p.recompute_ll_penalty();
        p
    }

    fn fill_sym_costs(hist: &[u32], out: &mut [u16], max_cost: u32) {
        let total: u64 = hist.iter().map(|&c| u64::from(c)).sum();
        if total == 0 {
            let def = (6 * BIT_ONE).min(max_cost) as u16;
            out.fill(def);
            return;
        }
        let total_f = (total as f64) + (hist.len() as f64) * 0.25;
        let log_total = fast_log2(total_f);
        for (i, &c) in hist.iter().enumerate() {
            let cf = if c == 0 { 0.25 } else { f64::from(c) + 0.25 };
            let bits = (log_total - fast_log2(cf)).max(0.25);
            let q = ((bits * f64::from(BIT_ONE) + 0.5) as u32).clamp(4, max_cost);
            out[i] = q as u16;
        }
    }

    fn recompute_ll_penalty(&mut self) {
        let mut base0 = 0u32;
        for mc in 0..8 {
            base0 += u32::from(self.cmd_cost[mc]);
        }
        base0 /= 8;
        self.ll_penalty[0] = 0;
        for l in 1..=7 {
            let mut sum = 0u32;
            for mc in 0..8 {
                sum += u32::from(self.cmd_cost[(l << 4) | mc]);
            }
            let avg = sum / 8;
            self.ll_penalty[l] = avg.saturating_sub(base0);
        }
        self.ll_penalty[8] = self.ll_penalty[7] + 4 * BIT_ONE;
    }

    #[inline(always)]
    fn overflow_len_cost(rem: usize, tab: &[u16; 256]) -> u32 {
        if rem < 254 {
            u32::from(unsafe { *tab.get_unchecked(rem) })
        } else if rem < 254 + 65536 {
            u32::from(tab[254]) + 16 * BIT_ONE
        } else {
            u32::from(tab[255]) + 32 * BIT_ONE
        }
    }

    #[inline(always)]
    fn precompute_ll(&self, ll: usize) -> (usize, u32, usize, usize, usize, u32) {
        let lc_new = ll.min(7);
        let ll_ex_new = if ll >= 7 {
            Self::overflow_len_cost(ll - 7, &self.ex_ll_cost)
        } else {
            0
        };
        let lc_rep = ll.min(3);
        let ll_ex_rep = if ll >= 3 {
            Self::overflow_len_cost(ll - 3, &self.ex_ll_cost)
        } else {
            0
        };
        (
            lc_new << 4,
            ll_ex_new,
            128 + (lc_rep << 4),
            192 + (lc_rep << 3),
            224 + (lc_rep << 3),
            ll_ex_rep,
        )
    }

    #[inline(always)]
    fn ml_cmd_cost_16(&self, cmd_base: usize, ml: usize) -> u32 {
        if ml < 17 {
            u32::from(unsafe { *self.cmd_cost.get_unchecked(cmd_base | (ml - 2)) })
        } else {
            u32::from(unsafe { *self.cmd_cost.get_unchecked(cmd_base | 15) })
                + Self::overflow_len_cost(ml - 17, &self.ex_ml_cost)
        }
    }

    #[inline(always)]
    fn ml_cmd_cost_8(&self, cmd_base: usize, ml: usize) -> u32 {
        if ml < 9 {
            u32::from(unsafe { *self.cmd_cost.get_unchecked(cmd_base | (ml - 2)) })
        } else {
            u32::from(unsafe { *self.cmd_cost.get_unchecked(cmd_base | 7) })
                + Self::overflow_len_cost(ml - 9, &self.ex_ml_cost)
        }
    }
}

// ============================================================================
// 2-Pass Optimal Parser (Pass 1: 1-Path, Pass 2: Sorted 3-Path Arrival-State DP)
// ============================================================================

#[derive(Clone, Copy)]
struct Seq {
    ll: u32,
    ml: u32,
    off_kind: u8,
    off: u32,
}

const OFF_KIND_LIT: u8 = 7;

#[inline(always)]
const fn pack_prev_meta(prev_pos: usize, prev_slot: usize, off_kind: u8) -> u32 {
    (prev_pos as u32) | ((prev_slot as u32) << 20) | ((off_kind as u32) << 22)
}

#[derive(Clone, Copy)]
struct DpState {
    cost: u32,
    lit_len: u32,
    r0: u32,
    r1: u32,
    r2: u32,
    /// Packed `prev_pos (0..20) | prev_slot (20..22) | off_kind (22..25)`.
    prev_meta: u32,
}

impl DpState {
    #[inline(always)]
    const fn prev_pos(self) -> usize {
        (self.prev_meta & 0x000F_FFFF) as usize
    }

    #[inline(always)]
    const fn prev_slot(self) -> usize {
        ((self.prev_meta >> 20) & 3) as usize
    }

    #[inline(always)]
    const fn off_kind(self) -> u8 {
        ((self.prev_meta >> 22) & 7) as u8
    }
}

impl Default for DpState {
    fn default() -> Self {
        Self {
            cost: INF_COST,
            lit_len: 0,
            r0: 1,
            r1: 4,
            r2: 8,
            prev_meta: pack_prev_meta(0, 0, OFF_KIND_LIT),
        }
    }
}

struct OptimalParser {
    dp1_eff: Vec<u32>,
    dp1: Vec<DpState>,
    /// L2-resident hot `eff` table (`3.1 MB` for `256 KiB` block) for O(1) fast-reject in Pass 2.
    dp3_eff: Vec<[u32; 3]>,
    dp3: Vec<[DpState; 3]>,
}

impl OptimalParser {
    fn new() -> Self {
        Self {
            dp1_eff: vec![INF_COST; ULTRA_BLOCK_SIZE + 1],
            dp1: vec![DpState::default(); ULTRA_BLOCK_SIZE + 1],
            dp3_eff: vec![[INF_COST; 3]; ULTRA_BLOCK_SIZE + 1],
            dp3: vec![[DpState::default(); 3]; ULTRA_BLOCK_SIZE + 1],
        }
    }

    /// Pass 1: fast 1-path forward DP with `skip_until` fast-forward.
    fn parse_pass1(
        &mut self,
        input: &[u8],
        block_start: usize,
        block_end: usize,
        mf: &BtMatchFinder,
        prices: &Prices,
        seqs_out: &mut Vec<Seq>,
    ) -> usize {
        let blen = block_end - block_start;
        self.dp1_eff[..=blen].fill(INF_COST);
        self.dp1_eff[0] = 0;
        self.dp1[0] = DpState {
            cost: 0,
            lit_len: 0,
            r0: 1,
            r1: 4,
            r2: 8,
            prev_meta: pack_prev_meta(0, 0, OFF_KIND_LIT),
        };

        let mut skip_until = 0usize;
        let mut p = 0usize;
        while p < blen {
            if p < skip_until {
                p += 1;
                continue;
            }
            if self.dp1_eff[p] >= INF_COST {
                p += 1;
                continue;
            }
            let st = self.dp1[p];
            let abs_p = block_start + p;
            let rem = blen - p;

            // 1. Literal transition p -> p + 1
            let lit_c = st.cost + u32::from(prices.lit_cost[usize::from(input[abs_p])]);
            let next_ll = st.lit_len + 1;
            let eff_lit = lit_c + prices.ll_penalty[(next_ll as usize).min(8)];
            if eff_lit < self.dp1_eff[p + 1] {
                self.dp1_eff[p + 1] = eff_lit;
                self.dp1[p + 1] = DpState {
                    cost: lit_c,
                    lit_len: next_ll,
                    r0: st.r0,
                    r1: st.r1,
                    r2: st.r2,
                    prev_meta: pack_prev_meta(p, 0, OFF_KIND_LIT),
                };
            }

            if rem < 2 {
                p += 1;
                continue;
            }

            let (cmd_new_b, ll_ex_new, cmd_r0_b, cmd_r1_b, cmd_r2_b, ll_ex_rep) =
                prices.precompute_ll(st.lit_len as usize);

            // 2. Check repeat offsets (r0, r1, r2)
            let reps = [st.r0 as usize, st.r1 as usize, st.r2 as usize];
            for (rk, &rdis) in reps.iter().enumerate() {
                if rdis >= 1
                    && rdis <= abs_p
                    && unsafe {
                        read_u16_le(input.as_ptr().add(abs_p))
                            == read_u16_le(input.as_ptr().add(abs_p - rdis))
                    }
                {
                    let max_l = rem.min(4096);
                    let ml = 2 + common_prefix_len(input, abs_p + 2, abs_p - rdis + 2, max_l - 2);
                    let (nr0, nr1, nr2, cmd_b) = match rk {
                        0 => (st.r0, st.r1, st.r2, cmd_r0_b),
                        1 => (st.r1, st.r0, st.r2, cmd_r1_b),
                        _ => (st.r2, st.r0, st.r1, cmd_r2_b),
                    };
                    let ok = (rk + 1) as u8;
                    let base_c = st.cost + ll_ex_rep;
                    let cand_lens: [usize; 3] = if rk == 0 {
                        if ml >= 4 {
                            [ml, ml - 1, 2]
                        } else if ml == 3 {
                            [3, 2, 0]
                        } else {
                            [2, 0, 0]
                        }
                    } else if ml >= 4 {
                        [ml, ml - 1, 0]
                    } else {
                        [ml, 0, 0]
                    };
                    for &l in &cand_lens {
                        if l == 0 {
                            break;
                        }
                        let mc = if rk == 0 {
                            prices.ml_cmd_cost_16(cmd_b, l)
                        } else {
                            prices.ml_cmd_cost_8(cmd_b, l)
                        };
                        let c = base_c + mc;
                        let dst_eff = unsafe { self.dp1_eff.get_unchecked_mut(p + l) };
                        if c < *dst_eff {
                            *dst_eff = c;
                            unsafe {
                                *self.dp1.get_unchecked_mut(p + l) = DpState {
                                    cost: c,
                                    lit_len: 0,
                                    r0: nr0,
                                    r1: nr1,
                                    r2: nr2,
                                    prev_meta: pack_prev_meta(p, 0, ok),
                                };
                            }
                        }
                    }
                    if ml >= BT_NICE_LEN {
                        skip_until = skip_until.max(p + ml);
                    }
                }
            }

            // 3. BST + ht2 + ht3 matches
            let matches = mf.matches_at(p);
            let mut prev_l = 1usize;
            for &m in matches {
                let ml = (m.len as usize).min(rem);
                if ml < 2 {
                    continue;
                }
                let dis = m.dis as usize;
                let off_c = u32::from(unsafe {
                    *prices
                        .off_total_cost
                        .get_unchecked(usize::from(off_code_only(dis)))
                });
                let base_c = st.cost + ll_ex_new + off_c;
                let mut try_len = |l: usize| {
                    let c = base_c + prices.ml_cmd_cost_16(cmd_new_b, l);
                    let dst_eff = unsafe { self.dp1_eff.get_unchecked_mut(p + l) };
                    if c < *dst_eff {
                        *dst_eff = c;
                        unsafe {
                            *self.dp1.get_unchecked_mut(p + l) = DpState {
                                cost: c,
                                lit_len: 0,
                                r0: dis as u32,
                                r1: st.r0,
                                r2: st.r1,
                                prev_meta: pack_prev_meta(p, 0, 0),
                            };
                        }
                    }
                };
                try_len(ml);
                if ml > prev_l + 1 && ml >= 4 {
                    try_len(ml - 1);
                    if ml > prev_l + 2 && ml >= 6 {
                        try_len(ml - 2);
                    }
                }
                if ml >= BT_NICE_LEN {
                    skip_until = skip_until.max(p + ml);
                }
                prev_l = ml;
            }

            p += 1;
        }

        // Backtrack Pass 1
        seqs_out.clear();
        let mut cur = blen;
        let mut trailing_lits = 0usize;
        let mut seen_match = false;
        while cur > 0 {
            let st = self.dp1[cur];
            let ok = st.off_kind();
            if ok == OFF_KIND_LIT {
                if !seen_match {
                    trailing_lits += 1;
                }
                cur = st.prev_pos();
            } else {
                seen_match = true;
                let prev = st.prev_pos();
                let ml = cur - prev;
                let ll = self.dp1[prev].lit_len as usize;
                seqs_out.push(Seq {
                    ll: ll as u32,
                    ml: ml as u32,
                    off_kind: ok,
                    off: st.r0,
                });
                cur = prev - ll;
            }
        }
        seqs_out.reverse();
        trailing_lits
    }

    /// Sorted 3-path insertion (`eff[0] <= eff[1] <= eff[2]`) with O(1) L2-resident fast-reject
    /// against `eff_slots[2]` before ever touching `dp3`.
    #[inline(always)]
    fn insert_3path(
        eff_slots: &mut [u32; 3],
        slots: &mut [DpState; 3],
        cand_eff: u32,
        cand: DpState,
    ) {
        if cand_eff >= eff_slots[2] {
            return;
        }

        let cand_is_lit = cand.lit_len > 0;
        for i in 0..3 {
            if eff_slots[i] < INF_COST
                && slots[i].r0 == cand.r0
                && (slots[i].lit_len > 0) == cand_is_lit
            {
                if cand_eff < eff_slots[i] {
                    eff_slots[i] = cand_eff;
                    slots[i] = cand;
                    let mut j = i;
                    while j > 0 && eff_slots[j] < eff_slots[j - 1] {
                        eff_slots.swap(j, j - 1);
                        slots.swap(j, j - 1);
                        j -= 1;
                    }
                }
                return;
            }
        }

        if cand_eff < eff_slots[0] {
            eff_slots[2] = eff_slots[1];
            eff_slots[1] = eff_slots[0];
            eff_slots[0] = cand_eff;
            slots[2] = slots[1];
            slots[1] = slots[0];
            slots[0] = cand;
        } else if cand_eff < eff_slots[1] {
            eff_slots[2] = eff_slots[1];
            eff_slots[1] = cand_eff;
            slots[2] = slots[1];
            slots[1] = cand;
        } else {
            eff_slots[2] = cand_eff;
            slots[2] = cand;
        }
    }

    /// Pass 2: sorted 3-path arrival-state DP with L2-resident fast-reject, slot pruning,
    /// lossless dominance skip on non-repeat matches, and `skip_until` fast-forward.
    fn parse_pass2_3path(
        &mut self,
        input: &[u8],
        block_start: usize,
        block_end: usize,
        mf: &BtMatchFinder,
        prices: &Prices,
        seqs_out: &mut Vec<Seq>,
    ) -> usize {
        let blen = block_end - block_start;
        self.dp3_eff[..=blen].fill([INF_COST; 3]);
        self.dp3_eff[0][0] = 0;
        self.dp3[0][0] = DpState {
            cost: 0,
            lit_len: 0,
            r0: 1,
            r1: 4,
            r2: 8,
            prev_meta: pack_prev_meta(0, 0, OFF_KIND_LIT),
        };

        let mut skip_until = 0usize;
        for p in 0..blen {
            if p < skip_until {
                continue;
            }
            let effs = self.dp3_eff[p];
            if effs[0] >= INF_COST {
                continue;
            }
            let states = self.dp3[p];
            let best_cost0 = states[0].cost;
            let best_ll0 = states[0].lit_len;
            let abs_p = block_start + p;
            let rem = blen - p;
            let lit_byte_cost = u32::from(prices.lit_cost[usize::from(input[abs_p])]);
            let matches = mf.matches_at(p);

            for s_idx in 0..3 {
                if effs[s_idx] >= INF_COST {
                    break;
                }
                let st = states[s_idx];
                // Prune slots > 7 bits worse than slot 0 (cannot recover via a future repcode).
                if s_idx >= 1 && st.cost > best_cost0 + P2_PRUNE_DELTA {
                    continue;
                }

                // 1. Literal transition
                let lit_c = st.cost + lit_byte_cost;
                let next_ll = st.lit_len + 1;
                let lit_eff = lit_c + prices.ll_penalty[(next_ll as usize).min(8)];
                let lit_cand = DpState {
                    cost: lit_c,
                    lit_len: next_ll,
                    r0: st.r0,
                    r1: st.r1,
                    r2: st.r2,
                    prev_meta: pack_prev_meta(p, s_idx, OFF_KIND_LIT),
                };
                Self::insert_3path(
                    &mut self.dp3_eff[p + 1],
                    &mut self.dp3[p + 1],
                    lit_eff,
                    lit_cand,
                );

                if rem < 2 {
                    continue;
                }

                let (cmd_new_b, ll_ex_new, cmd_r0_b, cmd_r1_b, cmd_r2_b, ll_ex_rep) =
                    prices.precompute_ll(st.lit_len as usize);

                // 2. Repeat offsets: check r0, r1, r2
                let reps = [st.r0 as usize, st.r1 as usize, st.r2 as usize];
                for rk in 0..3 {
                    let rdis = reps[rk];
                    if rdis >= 1
                        && rdis <= abs_p
                        && unsafe {
                            read_u16_le(input.as_ptr().add(abs_p))
                                == read_u16_le(input.as_ptr().add(abs_p - rdis))
                        }
                    {
                        let max_l = rem.min(4096);
                        let ml =
                            2 + common_prefix_len(input, abs_p + 2, abs_p - rdis + 2, max_l - 2);
                        let (nr0, nr1, nr2, cmd_b) = match rk {
                            0 => (st.r0, st.r1, st.r2, cmd_r0_b),
                            1 => (st.r1, st.r0, st.r2, cmd_r1_b),
                            _ => (st.r2, st.r0, st.r1, cmd_r2_b),
                        };
                        let ok = (rk + 1) as u8;
                        let base_c = st.cost + ll_ex_rep;
                        let cand_lens: [usize; 4] = if rk == 0 {
                            if ml >= 5 {
                                [ml, ml - 1, 3, 2]
                            } else if ml == 4 {
                                [4, 3, 2, 0]
                            } else if ml == 3 {
                                [3, 2, 0, 0]
                            } else {
                                [2, 0, 0, 0]
                            }
                        } else if ml >= 4 {
                            [ml, ml - 1, 2, 0]
                        } else if ml == 3 {
                            [3, 2, 0, 0]
                        } else {
                            [2, 0, 0, 0]
                        };
                        for &l in &cand_lens {
                            if l == 0 {
                                break;
                            }
                            let mc = if rk == 0 {
                                prices.ml_cmd_cost_16(cmd_b, l)
                            } else {
                                prices.ml_cmd_cost_8(cmd_b, l)
                            };
                            let c = base_c + mc;
                            let eff_slots = unsafe { self.dp3_eff.get_unchecked_mut(p + l) };
                            if c < eff_slots[2] {
                                let cand = DpState {
                                    cost: c,
                                    lit_len: 0,
                                    r0: nr0,
                                    r1: nr1,
                                    r2: nr2,
                                    prev_meta: pack_prev_meta(p, s_idx, ok),
                                };
                                Self::insert_3path(
                                    eff_slots,
                                    unsafe { self.dp3.get_unchecked_mut(p + l) },
                                    c,
                                    cand,
                                );
                            }
                        }
                        if ml >= BT_NICE_LEN {
                            skip_until = skip_until.max(p + ml);
                        }
                    }
                }

                // 3. BST + ht2 + ht3 matches
                // Lossless dominance check: if `st` has the same `lit_len` as slot 0 and
                // `st.cost >= states[0].cost`, every non-repeat match `(dis, l)` produces the
                // exact same `(r0 = dis, is_lit = false)` key at `>=` cost, so slot 0 strictly
                // dominates it.
                if s_idx >= 1 && st.lit_len == best_ll0 && st.cost >= best_cost0 {
                    continue;
                }

                let mut prev_l = 1usize;
                for &m in matches {
                    let ml = (m.len as usize).min(rem);
                    if ml < 2 {
                        continue;
                    }
                    let dis = m.dis as usize;
                    let off_c = u32::from(unsafe {
                        *prices
                            .off_total_cost
                            .get_unchecked(usize::from(off_code_only(dis)))
                    });
                    let base_c = st.cost + ll_ex_new + off_c;
                    let mut try_len3 = |l: usize| {
                        let c = base_c + prices.ml_cmd_cost_16(cmd_new_b, l);
                        let eff_slots = unsafe { self.dp3_eff.get_unchecked_mut(p + l) };
                        if c < eff_slots[2] {
                            let cand = DpState {
                                cost: c,
                                lit_len: 0,
                                r0: dis as u32,
                                r1: st.r0,
                                r2: st.r1,
                                prev_meta: pack_prev_meta(p, s_idx, 0),
                            };
                            Self::insert_3path(
                                eff_slots,
                                unsafe { self.dp3.get_unchecked_mut(p + l) },
                                c,
                                cand,
                            );
                        }
                    };
                    try_len3(ml);
                    if ml > prev_l + 1 {
                        if s_idx == 0 {
                            let lo = (prev_l + 1).max(2);
                            let hi = ml.min(8);
                            for l in lo..hi {
                                try_len3(l);
                            }
                        }
                        if ml > 8 && ml - 1 > prev_l {
                            try_len3(ml - 1);
                        }
                    }
                    if ml >= BT_NICE_LEN {
                        skip_until = skip_until.max(p + ml);
                    }
                    prev_l = ml;
                }
            }
        }

        // Pick best final state at `blen` (true cost, no ll_penalty since trailing literals pay no cmd)
        let mut best_slot = 0usize;
        let mut best_cost = INF_COST;
        for s_idx in 0..3 {
            if self.dp3_eff[blen][s_idx] < INF_COST && self.dp3[blen][s_idx].cost < best_cost {
                best_cost = self.dp3[blen][s_idx].cost;
                best_slot = s_idx;
            }
        }

        // Backtrack Pass 2
        seqs_out.clear();
        let mut cur_pos = blen;
        let mut cur_slot = best_slot;
        let mut trailing_lits = 0usize;
        let mut seen_match = false;
        while cur_pos > 0 {
            let st = self.dp3[cur_pos][cur_slot];
            let ok = st.off_kind();
            if ok == OFF_KIND_LIT {
                if !seen_match {
                    trailing_lits += 1;
                }
                cur_pos = st.prev_pos();
                cur_slot = st.prev_slot();
            } else {
                seen_match = true;
                let prev_pos = st.prev_pos();
                let prev_slot = st.prev_slot();
                let ml = cur_pos - prev_pos;
                let ll = self.dp3[prev_pos][prev_slot].lit_len as usize;
                seqs_out.push(Seq {
                    ll: ll as u32,
                    ml: ml as u32,
                    off_kind: ok,
                    off: st.r0,
                });
                let mut lp = prev_pos;
                let mut ls = prev_slot;
                for _ in 0..ll {
                    let lst = self.dp3[lp][ls];
                    debug_assert_eq!(lst.off_kind(), OFF_KIND_LIT);
                    lp = lst.prev_pos();
                    ls = lst.prev_slot();
                }
                cur_pos = lp;
                cur_slot = ls;
            }
        }
        seqs_out.reverse();
        trailing_lits
    }
}

// ============================================================================
// Stream Encoding & Literal Mode Auto-Selection (PIVCO-PHA)
// ============================================================================

fn pivco_opts() -> ByteOptions {
    ByteOptions::pha()
        .with_block_size(32_768)
        .with_segment_blocks(0)
        .with_joint_effort(JointEffort::Plain)
}

fn encode_stream_pivco(enc: &mut ByteEncoder, src: &[u8], tmp: &mut Vec<u8>, dst: &mut Vec<u8>) {
    if src.len() < 48 {
        dst.extend_from_slice(&(src.len() as u32).to_le_bytes());
        dst.extend_from_slice(src);
        return;
    }
    tmp.clear();
    if enc.compress_into(src, pivco_opts(), tmp).is_ok() && tmp.len() < src.len() {
        let hdr = (tmp.len() as u32) | STREAM_PIVCO_FLAG;
        dst.extend_from_slice(&hdr.to_le_bytes());
        dst.extend_from_slice(tmp);
    } else {
        dst.extend_from_slice(&(src.len() as u32).to_le_bytes());
        dst.extend_from_slice(src);
    }
}

fn estimate_shannon_bytes(streams: &[&[u8]]) -> usize {
    let mut total_bytes = 0usize;
    for &st in streams {
        if st.is_empty() {
            total_bytes += 4;
            continue;
        }
        let mut h = [0u32; 256];
        for &b in st {
            h[usize::from(b)] += 1;
        }
        let n = st.len() as f64;
        let mut bits = 0.0f64;
        let mut active = 0usize;
        for &c in &h {
            if c > 0 {
                active += 1;
                let p = f64::from(c) / n;
                bits -= f64::from(c) * fast_log2(p);
            }
        }
        let est = ((bits / 8.0) as usize) + 28 + active * 2;
        total_bytes += est.min(st.len()) + 4;
    }
    total_bytes
}

struct BlockHistograms {
    lit: [u32; 256],
    cmd: [u32; 256],
    off: [u32; MAX_OFF_CODES],
    ex_ll: [u32; 256],
    ex_ml: [u32; 256],
}

fn collect_histograms(
    input: &[u8],
    block_start: usize,
    seqs: &[Seq],
    trailing_lits: usize,
) -> BlockHistograms {
    let mut lit_h = [0u32; 256];
    let mut cmd_h = [0u32; 256];
    let mut off_h = [0u32; MAX_OFF_CODES];
    let mut ex_ll_h = [0u32; 256];
    let mut ex_ml_h = [0u32; 256];

    let mut pos = block_start;
    for s in seqs {
        let ll = s.ll as usize;
        let ml = s.ml as usize;
        for &b in &input[pos..pos + ll] {
            lit_h[usize::from(b)] += 1;
        }
        pos += ll + ml;
        let (cmd, ll_rem, ml_rem) = encode_cmd(ll, ml, s.off_kind);
        cmd_h[usize::from(cmd)] += 1;
        if ll_rem != usize::MAX {
            let b = if ll_rem < 254 {
                ll_rem
            } else if ll_rem < 254 + 65536 {
                254
            } else {
                255
            };
            ex_ll_h[b] += 1;
        }
        if ml_rem != usize::MAX {
            let b = if ml_rem < 254 {
                ml_rem
            } else if ml_rem < 254 + 65536 {
                254
            } else {
                255
            };
            ex_ml_h[b] += 1;
        }
        if s.off_kind == 0 {
            let oc = off_code_only(s.off as usize);
            off_h[usize::from(oc)] += 1;
        }
    }
    for &b in &input[pos..pos + trailing_lits] {
        lit_h[usize::from(b)] += 1;
    }
    BlockHistograms {
        lit: lit_h,
        cmd: cmd_h,
        off: off_h,
        ex_ll: ex_ll_h,
        ex_ml: ex_ml_h,
    }
}

// ============================================================================
// Reusable Encoder State
// ============================================================================

/// Lazily allocated scratch state for `LzPivcoLevel::Ultra` encoding.
pub(crate) struct UltraEncoderState {
    mf: BtMatchFinder,
    parser: OptimalParser,
    pivco_enc: ByteEncoder,
    prev_prices: Prices,
    seqs: Vec<Seq>,
    cmd_buf: Vec<u8>,
    off_code_buf: Vec<u8>,
    raw_bits: BitWriter,
    ex_ll_buf: Vec<u8>,
    ex_ml_buf: Vec<u8>,
    lit1: Vec<u8>,
    lit_pos4: [Vec<u8>; 4],
    lit_lam2: [Vec<u8>; 2],
    lit_sublam: [Vec<u8>; 2],
    lit_prev4: [Vec<u8>; 4],
    tmp_pivco: Vec<u8>,
    cand_lit_a: Vec<u8>,
    cand_lit_b: Vec<u8>,
    block_buf: Vec<u8>,
}

impl UltraEncoderState {
    pub(crate) fn new() -> Self {
        Self {
            mf: BtMatchFinder::new(MIN_WIN_SIZE),
            parser: OptimalParser::new(),
            pivco_enc: ByteEncoder::with_capacity(32_768),
            prev_prices: Prices::initial(),
            seqs: Vec::with_capacity(65536),
            cmd_buf: Vec::with_capacity(65536),
            off_code_buf: Vec::with_capacity(65536),
            raw_bits: BitWriter::new(131_072),
            ex_ll_buf: Vec::with_capacity(8192),
            ex_ml_buf: Vec::with_capacity(8192),
            lit1: Vec::with_capacity(ULTRA_BLOCK_SIZE),
            lit_pos4: array::from_fn(|_| Vec::with_capacity(ULTRA_BLOCK_SIZE / 4)),
            lit_lam2: array::from_fn(|_| Vec::with_capacity(ULTRA_BLOCK_SIZE / 2)),
            lit_sublam: array::from_fn(|_| Vec::with_capacity(ULTRA_BLOCK_SIZE / 2)),
            lit_prev4: array::from_fn(|_| Vec::with_capacity(ULTRA_BLOCK_SIZE / 4)),
            tmp_pivco: Vec::with_capacity(ULTRA_BLOCK_SIZE),
            cand_lit_a: Vec::with_capacity(ULTRA_BLOCK_SIZE),
            cand_lit_b: Vec::with_capacity(ULTRA_BLOCK_SIZE),
            block_buf: Vec::with_capacity(ULTRA_BLOCK_SIZE + 4096),
        }
    }

    fn compress_one_block(
        &mut self,
        input: &[u8],
        block_start: usize,
        block_end: usize,
        out: &mut Vec<u8>,
    ) {
        let blen = block_end - block_start;
        let block = &input[block_start..block_end];

        // 1. Incompressible fast-exit -> standard PVLZ mode = 0 raw block
        if is_incompressible_block(block) {
            out.push(0u8);
            out.extend_from_slice(&(blen as u32).to_le_bytes());
            out.extend_from_slice(block);
            return;
        }

        // 2. Software-Pipelined BST Matchfinder
        self.mf.find_matches_block(input, block_start, block_end);

        // 3. Pass 1: 1-Path Forward DP using previous block's prices
        let tl1 = self.parser.parse_pass1(
            input,
            block_start,
            block_end,
            &self.mf,
            &self.prev_prices,
            &mut self.seqs,
        );
        let h1 = collect_histograms(input, block_start, &self.seqs, tl1);
        let exact_prices = Prices::from_histograms(&h1.lit, &h1.cmd, &h1.off, &h1.ex_ll, &h1.ex_ml);

        // 4. Pass 2: Sorted 3-Path Arrival-State DP using exact Pass 1 prices
        let trailing_lits = self.parser.parse_pass2_3path(
            input,
            block_start,
            block_end,
            &self.mf,
            &exact_prices,
            &mut self.seqs,
        );

        let h2 = collect_histograms(input, block_start, &self.seqs, trailing_lits);
        self.prev_prices = Prices::from_histograms(&h2.lit, &h2.cmd, &h2.off, &h2.ex_ll, &h2.ex_ml);

        // 5. Materialize command, offset, overflow-len, and all 5 literal stream models
        self.cmd_buf.clear();
        self.off_code_buf.clear();
        self.raw_bits.clear();
        self.ex_ll_buf.clear();
        self.ex_ml_buf.clear();
        self.lit1.clear();
        for v in &mut self.lit_pos4 {
            v.clear();
        }
        for v in &mut self.lit_lam2 {
            v.clear();
        }
        for v in &mut self.lit_sublam {
            v.clear();
        }
        for v in &mut self.lit_prev4 {
            v.clear();
        }

        let mut pos = block_start;
        let mut r0 = 1usize;
        let mut r1 = 4usize;
        let mut r2 = 8usize;

        for &s in &self.seqs {
            let ll = s.ll as usize;
            let ml = s.ml as usize;
            for i in 0..ll {
                let b = input[pos + i];
                self.lit1.push(b);
                self.lit_pos4[(pos + i) & 3].push(b);
                if i == 0 {
                    self.lit_lam2[0].push(b);
                    let sub_b = if pos >= r0 {
                        b.wrapping_sub(input[pos - r0])
                    } else {
                        b
                    };
                    self.lit_sublam[0].push(sub_b);
                } else {
                    self.lit_lam2[1].push(b);
                    self.lit_sublam[1].push(b);
                }
                let prev_b = if pos + i > 0 { input[pos + i - 1] } else { 0 };
                self.lit_prev4[usize::from(PREV_CTX_4[usize::from(prev_b)])].push(b);
            }
            pos += ll + ml;

            let (cmd, ll_rem, ml_rem) = encode_cmd(ll, ml, s.off_kind);
            self.cmd_buf.push(cmd);
            if ll_rem != usize::MAX {
                push_overflow_len(ll_rem, &mut self.ex_ll_buf);
            }
            if ml_rem != usize::MAX {
                push_overflow_len(ml_rem, &mut self.ex_ml_buf);
            }
            match s.off_kind {
                0 => {
                    let off = s.off as usize;
                    let (oc, extra, nb) = encode_off(off);
                    self.off_code_buf.push(oc);
                    if nb > 0 {
                        self.raw_bits.write_bits(extra, nb);
                    }
                    r2 = r1;
                    r1 = r0;
                    r0 = off;
                }
                1 => {}
                2 => {
                    mem::swap(&mut r0, &mut r1);
                }
                _ => {
                    let tmp = r2;
                    r2 = r1;
                    r1 = r0;
                    r0 = tmp;
                }
            }
        }

        // Trailing literals
        for i in 0..trailing_lits {
            let b = input[pos + i];
            self.lit1.push(b);
            self.lit_pos4[(pos + i) & 3].push(b);
            if i == 0 {
                self.lit_lam2[0].push(b);
                let sub_b = if pos >= r0 {
                    b.wrapping_sub(input[pos - r0])
                } else {
                    b
                };
                self.lit_sublam[0].push(sub_b);
            } else {
                self.lit_lam2[1].push(b);
                self.lit_sublam[1].push(b);
            }
            let prev_b = if pos + i > 0 { input[pos + i - 1] } else { 0 };
            self.lit_prev4[usize::from(PREV_CTX_4[usize::from(prev_b)])].push(b);
        }

        // 6. Pick best literal model
        let est_pos4 = estimate_shannon_bytes(&[
            &self.lit_pos4[0],
            &self.lit_pos4[1],
            &self.lit_pos4[2],
            &self.lit_pos4[3],
        ]);
        let est_lam2 = estimate_shannon_bytes(&[&self.lit_lam2[0], &self.lit_lam2[1]]);
        let est_sublam = estimate_shannon_bytes(&[&self.lit_sublam[0], &self.lit_sublam[1]]);
        let est_prev4 = estimate_shannon_bytes(&[
            &self.lit_prev4[0],
            &self.lit_prev4[1],
            &self.lit_prev4[2],
            &self.lit_prev4[3],
        ]);

        let mut best_multi_mode = LIT_MODE_POS4;
        let mut best_multi_est = est_pos4;
        for (mode, est) in [
            (LIT_MODE_LAM2, est_lam2),
            (LIT_MODE_SUBLAM, est_sublam),
            (LIT_MODE_PREV4, est_prev4),
        ] {
            if est < best_multi_est {
                best_multi_est = est;
                best_multi_mode = mode;
            }
        }

        self.cand_lit_a.clear();
        encode_stream_pivco(
            &mut self.pivco_enc,
            &self.lit1,
            &mut self.tmp_pivco,
            &mut self.cand_lit_a,
        );

        self.cand_lit_b.clear();
        match best_multi_mode {
            LIT_MODE_POS4 => {
                for k in 0..4 {
                    encode_stream_pivco(
                        &mut self.pivco_enc,
                        &self.lit_pos4[k],
                        &mut self.tmp_pivco,
                        &mut self.cand_lit_b,
                    );
                }
            }
            LIT_MODE_LAM2 => {
                for k in 0..2 {
                    encode_stream_pivco(
                        &mut self.pivco_enc,
                        &self.lit_lam2[k],
                        &mut self.tmp_pivco,
                        &mut self.cand_lit_b,
                    );
                }
            }
            LIT_MODE_SUBLAM => {
                for k in 0..2 {
                    encode_stream_pivco(
                        &mut self.pivco_enc,
                        &self.lit_sublam[k],
                        &mut self.tmp_pivco,
                        &mut self.cand_lit_b,
                    );
                }
            }
            _ => {
                for k in 0..4 {
                    encode_stream_pivco(
                        &mut self.pivco_enc,
                        &self.lit_prev4[k],
                        &mut self.tmp_pivco,
                        &mut self.cand_lit_b,
                    );
                }
            }
        }

        let save_thresh = if best_multi_mode == LIT_MODE_PREV4 || best_multi_mode == LIT_MODE_POS4 {
            (self.cand_lit_a.len() / 64).max(128)
        } else {
            (self.cand_lit_a.len() / 128).max(64)
        };
        let (chosen_mode, use_b) = if self.cand_lit_b.len() + save_thresh < self.cand_lit_a.len() {
            (best_multi_mode, true)
        } else {
            (LIT_MODE_1, false)
        };

        // 7. Assemble compressed block payload
        self.block_buf.clear();
        self.block_buf.push(chosen_mode);
        self.block_buf
            .extend_from_slice(&(self.seqs.len() as u32).to_le_bytes());
        self.block_buf
            .extend_from_slice(&(trailing_lits as u32).to_le_bytes());

        encode_stream_pivco(
            &mut self.pivco_enc,
            &self.cmd_buf,
            &mut self.tmp_pivco,
            &mut self.block_buf,
        );
        encode_stream_pivco(
            &mut self.pivco_enc,
            &self.off_code_buf,
            &mut self.tmp_pivco,
            &mut self.block_buf,
        );
        let rb = self.raw_bits.finish();
        self.block_buf
            .extend_from_slice(&(rb.len() as u32).to_le_bytes());
        self.block_buf.extend_from_slice(rb);
        encode_stream_pivco(
            &mut self.pivco_enc,
            &self.ex_ll_buf,
            &mut self.tmp_pivco,
            &mut self.block_buf,
        );
        encode_stream_pivco(
            &mut self.pivco_enc,
            &self.ex_ml_buf,
            &mut self.tmp_pivco,
            &mut self.block_buf,
        );
        if use_b {
            self.block_buf.extend_from_slice(&self.cand_lit_b);
        } else {
            self.block_buf.extend_from_slice(&self.cand_lit_a);
        }

        // 8. Raw fallback if compressed block >= raw block
        if self.block_buf.len() >= blen {
            out.push(0u8);
            out.extend_from_slice(&(blen as u32).to_le_bytes());
            out.extend_from_slice(block);
        } else {
            out.push(PVLZ_MODE_ULTRA);
            out.extend_from_slice(&(blen as u32).to_le_bytes());
            out.extend_from_slice(&self.block_buf);
        }
    }
}

/// Encodes all `256 KiB` blocks of `input` into a `PVLZ` frame (caller already wrote the 16B header).
pub(crate) fn compress_pvlz_ultra_blocks(
    input: &[u8],
    multi: bool,
    state: &mut UltraEncoderState,
    out: &mut Vec<u8>,
) -> Result<()> {
    state.mf.reset(input.len());
    state.prev_prices = Prices::initial();

    if multi {
        let num_blocks = input.len().div_ceil(ULTRA_BLOCK_SIZE);
        out.extend_from_slice(&(num_blocks as u32).to_le_bytes());
        let table_pos = out.len();
        out.resize(table_pos + num_blocks * 4, 0);

        for b_idx in 0..num_blocks {
            let block_start = b_idx * ULTRA_BLOCK_SIZE;
            let block_end = (block_start + ULTRA_BLOCK_SIZE).min(input.len());
            let c_start = out.len();
            state.compress_one_block(input, block_start, block_end, out);
            let c_len = u32::try_from(out.len() - c_start)
                .map_err(|_| pivco_err!("PVLZ-Ultra block exceeds 4 GiB"))?;
            let slot = table_pos + b_idx * 4;
            out[slot..slot + 4].copy_from_slice(&c_len.to_le_bytes());
        }
    } else {
        state.compress_one_block(input, 0, input.len(), out);
    }
    Ok(())
}

// ============================================================================
// Reusable Decoder State & Register-Resident NEON Kernels
// ============================================================================

/// Lazily allocated scratch state for `PVLZ-Ultra` (`mode = 14`) decoding.
pub(crate) struct UltraDecoderState {
    cmd_buf: Vec<u8>,
    off_code_buf: Vec<u8>,
    off_vals_buf: Vec<u32>,
    raw_bits_buf: Vec<u8>,
    ex_ll_buf: Vec<u8>,
    ex_ml_buf: Vec<u8>,
    lit_bufs: [Vec<u8>; 4],
}

impl UltraDecoderState {
    pub(crate) fn new() -> Self {
        Self {
            cmd_buf: Vec::with_capacity(65536),
            off_code_buf: Vec::with_capacity(65536),
            off_vals_buf: Vec::with_capacity(65536 + 16),
            raw_bits_buf: Vec::with_capacity(131_072 + 16),
            ex_ll_buf: Vec::with_capacity(8192),
            ex_ml_buf: Vec::with_capacity(8192),
            lit_bufs: array::from_fn(|_| Vec::with_capacity(ULTRA_BLOCK_SIZE + 64)),
        }
    }
}

fn decode_stream_pivco(
    pivco_dec: &mut ByteDecoder,
    src: &[u8],
    pos: &mut usize,
    dst: &mut Vec<u8>,
    max_raw_len: usize,
    pad_zeros: usize,
) -> Result<usize> {
    pivco_ensure!(*pos + 4 <= src.len(), "PVLZ-Ultra truncated stream header");
    let hdr = u32::from_le_bytes([src[*pos], src[*pos + 1], src[*pos + 2], src[*pos + 3]]);
    *pos += 4;
    let is_pivco = (hdr & STREAM_PIVCO_FLAG) != 0;
    let slen = (hdr & STREAM_LEN_MASK) as usize;
    pivco_ensure!(
        slen <= src.len() - *pos,
        "PVLZ-Ultra truncated stream payload"
    );
    let payload = &src[*pos..*pos + slen];
    *pos += slen;

    let raw_len = if is_pivco {
        let dlen = pivco_decompressed_len(payload)?;
        pivco_ensure!(
            dlen <= max_raw_len,
            "PVLZ-Ultra stream exceeds block bound ({dlen} > {max_raw_len})"
        );
        let need = dlen + pad_zeros;
        if dst.len() < need {
            dst.resize(need, 0);
        }
        let n = pivco_dec.decompress_into(payload, &mut dst[..dlen])?;
        pivco_ensure!(n == dlen, "PVLZ-Ultra pivco length mismatch");
        if pad_zeros > 0 {
            dst[dlen..dlen + pad_zeros].fill(0);
        }
        dlen
    } else {
        pivco_ensure!(
            slen <= max_raw_len,
            "PVLZ-Ultra raw stream exceeds block bound ({slen} > {max_raw_len})"
        );
        let need = slen + pad_zeros;
        if dst.len() < need {
            dst.resize(need, 0);
        }
        dst[..slen].copy_from_slice(payload);
        if pad_zeros > 0 {
            dst[slen..slen + pad_zeros].fill(0);
        }
        slen
    };
    Ok(raw_len)
}

#[inline(always)]
fn update_lru_branchless(
    kind: usize,
    new_off: usize,
    r0: &mut usize,
    r1: &mut usize,
    r2: &mut usize,
) -> usize {
    let is_new = kind == 0;
    let is_r0 = kind == 1;
    let is_r1 = kind == 2;
    let off_01 = select_unpredictable(is_new, new_off, *r0);
    let off_23 = select_unpredictable(is_r1, *r1, *r2);
    let off = select_unpredictable(kind < 2, off_01, off_23);
    let next_r1 = select_unpredictable(is_r0, *r1, *r0);
    let next_r2 = select_unpredictable(is_r0 | is_r1, *r2, *r1);
    *r0 = off;
    *r1 = next_r1;
    *r2 = next_r2;
    off
}

struct Lit1Cursor {
    seq_idx: usize,
    out_pos: usize,
    lp: usize,
    oc_idx: usize,
    ex_ll_idx: usize,
    ex_ml_idx: usize,
    r0: usize,
    r1: usize,
    r2: usize,
}

/// Tiny, register-resident NEON inner loop for `LIT_MODE_1` (~85% of all blocks).
/// Handles both short (`ll <= 6, ml <= 16`) and common extended (`ll, ml < 255` 1-byte overflow)
/// sequences inline without cold function-call spills; only `off < 16` overlaps and rare `>= 255`
/// overflows leave the hot path.
#[inline(never)]
unsafe fn exec_ultra_lit1_fast<const CHECK_OFF: bool>(
    out_ptr: *mut u8,
    block_end: usize,
    max_off: usize,
    lit_ptr: *const u8,
    lit_len: usize,
    cmds_ptr: *const u8,
    cmd_len: usize,
    off_vals_ptr: *const u32,
    off_code_len: usize,
    ex_ll: &[u8],
    ex_ml: &[u8],
    cur: &mut Lit1Cursor,
) -> Result<()> {
    let mut seq_idx = cur.seq_idx;
    let mut out_pos = cur.out_pos;
    let mut lp = cur.lp;
    let mut oc_idx = cur.oc_idx;
    let mut ex_ll_idx = cur.ex_ll_idx;
    let mut ex_ml_idx = cur.ex_ml_idx;
    let mut r0 = cur.r0;
    let mut r1 = cur.r1;
    let mut r2 = cur.r2;
    let ex_ll_len = ex_ll.len();
    let ex_ml_len = ex_ml.len();
    let ex_ll_ptr = ex_ll.as_ptr();
    let ex_ml_ptr = ex_ml.as_ptr();

    while seq_idx < cmd_len
        && block_end.saturating_sub(out_pos) >= 64
        && lit_len.saturating_sub(lp) >= 32
        && oc_idx <= off_code_len
        && (!CHECK_OFF || out_pos < max_off)
    {
        let cmd = unsafe { *cmds_ptr.add(seq_idx) };
        seq_idx += 1;
        let entry = unsafe { *CMD_LUT.get_unchecked(usize::from(cmd)) };
        let mut ll = (entry & 0xFF) as usize;
        let mut ml = ((entry >> 8) & 0xFF) as usize;
        let kind = ((entry >> 16) & 3) as usize;

        let new_off = unsafe { *off_vals_ptr.add(oc_idx) } as usize;
        oc_idx += usize::from(kind == 0);
        let off = update_lru_branchless(kind, new_off, &mut r0, &mut r1, &mut r2);

        if (entry & (1u64 << 61)) == 0 {
            unsafe { copy16_neon(out_ptr.add(out_pos), lit_ptr.add(lp)) };
            lp += ll;
            out_pos += ll;
            if CHECK_OFF && off > out_pos {
                return Err(pivco_err!("PVLZ-Ultra match offset out of bounds"));
            }
            let sp = unsafe { out_ptr.add(out_pos - off) };
            if off >= 16 {
                unsafe { copy16_neon(out_ptr.add(out_pos), sp) };
            } else {
                unsafe { copy_ultra_overlap_cold(out_ptr.add(out_pos), off, ml) };
            }
            out_pos += ml;
            continue;
        }

        // Fast inline 1-byte varint decode (`b < 128` covers >99% of extended lengths).
        if (entry & (1u64 << 62)) != 0 {
            if ex_ll_idx < ex_ll_len {
                let b = unsafe { *ex_ll_ptr.add(ex_ll_idx) };
                if b < 128 {
                    ex_ll_idx += 1;
                    ll += usize::from(b);
                } else {
                    ll = read_overflow_len(ex_ll, &mut ex_ll_idx)
                        .and_then(|v| ll.checked_add(v))
                        .ok_or_else(|| pivco_err!("PVLZ-Ultra ex_ll overflow"))?;
                }
            } else {
                return Err(pivco_err!("PVLZ-Ultra ex_ll overflow"));
            }
        }
        if (entry & (1u64 << 63)) != 0 {
            if ex_ml_idx < ex_ml_len {
                let b = unsafe { *ex_ml_ptr.add(ex_ml_idx) };
                if b < 128 {
                    ex_ml_idx += 1;
                    ml += usize::from(b);
                } else {
                    ml = read_overflow_len(ex_ml, &mut ex_ml_idx)
                        .and_then(|v| ml.checked_add(v))
                        .ok_or_else(|| pivco_err!("PVLZ-Ultra ex_ml overflow"))?;
                }
            } else {
                return Err(pivco_err!("PVLZ-Ultra ex_ml overflow"));
            }
        }

        pivco_ensure!(
            ll <= block_end - out_pos && ll <= lit_len - lp,
            "PVLZ-Ultra literal bounds"
        );
        if ll > 0 {
            if ll <= 16 && block_end - out_pos >= 16 && lit_len - lp >= 16 {
                unsafe { copy16_neon(out_ptr.add(out_pos), lit_ptr.add(lp)) };
            } else if ll <= 32 && block_end - out_pos >= 32 && lit_len - lp >= 32 {
                unsafe { copy32_neon(out_ptr.add(out_pos), lit_ptr.add(lp)) };
            } else {
                unsafe { ptr::copy_nonoverlapping(lit_ptr.add(lp), out_ptr.add(out_pos), ll) };
            }
            lp += ll;
            out_pos += ll;
        }

        pivco_ensure!(
            ml <= block_end - out_pos && (!CHECK_OFF || off <= out_pos),
            "PVLZ-Ultra match bounds"
        );
        if off >= 32 && block_end - out_pos >= ml + 32 {
            unsafe {
                let mp = out_ptr.add(out_pos);
                let sp = mp.sub(off);
                copy32_neon(mp, sp);
                if ml > 32 {
                    let mut d = 32usize;
                    while d < ml {
                        copy32_neon(mp.add(d), sp.add(d));
                        d += 32;
                    }
                }
            }
        } else if off >= 16 && block_end - out_pos >= ml + 16 {
            unsafe {
                let mp = out_ptr.add(out_pos);
                let sp = mp.sub(off);
                copy16_neon(mp, sp);
                if ml > 16 {
                    let mut d = 16usize;
                    while d < ml {
                        copy16_neon(mp.add(d), sp.add(d));
                        d += 16;
                    }
                }
            }
        } else if off < 16 && block_end - out_pos >= ml + 32 {
            unsafe { copy_ultra_overlap_cold(out_ptr.add(out_pos), off, ml) };
        } else {
            unsafe { copy_match_exact(out_ptr, out_pos, off, ml) };
        }
        out_pos += ml;
    }

    cur.seq_idx = seq_idx;
    cur.out_pos = out_pos;
    cur.lp = lp;
    cur.oc_idx = oc_idx;
    cur.ex_ll_idx = ex_ll_idx;
    cur.ex_ml_idx = ex_ml_idx;
    cur.r0 = r0;
    cur.r1 = r1;
    cur.r2 = r2;
    Ok(())
}

/// Exact tail + trailing literals for `LIT_MODE_1`.
#[cold]
#[inline(never)]
unsafe fn exec_ultra_lit1_tail(
    out_ptr: *mut u8,
    block_end: usize,
    lit_ptr: *const u8,
    lit_len: usize,
    cmds_ptr: *const u8,
    cmd_len: usize,
    off_vals_ptr: *const u32,
    off_code_len: usize,
    ex_ll: &[u8],
    ex_ml: &[u8],
    trailing_lits: usize,
    cur: &mut Lit1Cursor,
) -> Result<usize> {
    let mut seq_idx = cur.seq_idx;
    let mut out_pos = cur.out_pos;
    let mut lp = cur.lp;
    let mut oc_idx = cur.oc_idx;
    let mut ex_ll_idx = cur.ex_ll_idx;
    let mut ex_ml_idx = cur.ex_ml_idx;
    let mut r0 = cur.r0;
    let mut r1 = cur.r1;
    let mut r2 = cur.r2;

    while seq_idx < cmd_len {
        let cmd = unsafe { *cmds_ptr.add(seq_idx) };
        seq_idx += 1;
        let entry = unsafe { *CMD_LUT.get_unchecked(usize::from(cmd)) };
        let mut ll = (entry & 0xFF) as usize;
        let mut ml = ((entry >> 8) & 0xFF) as usize;
        let kind = ((entry >> 16) & 3) as usize;

        if (entry & (1u64 << 61)) != 0 {
            if (entry & (1u64 << 62)) != 0 {
                ll = read_overflow_len(ex_ll, &mut ex_ll_idx)
                    .and_then(|v| ll.checked_add(v))
                    .ok_or_else(|| pivco_err!("PVLZ-Ultra ex_ll overflow"))?;
            }
            if (entry & (1u64 << 63)) != 0 {
                ml = read_overflow_len(ex_ml, &mut ex_ml_idx)
                    .and_then(|v| ml.checked_add(v))
                    .ok_or_else(|| pivco_err!("PVLZ-Ultra ex_ml overflow"))?;
            }
        }

        pivco_ensure!(
            ll <= block_end - out_pos && ll <= lit_len - lp,
            "PVLZ-Ultra tail literal bounds"
        );
        if ll > 0 {
            unsafe { ptr::copy_nonoverlapping(lit_ptr.add(lp), out_ptr.add(out_pos), ll) };
            lp += ll;
            out_pos += ll;
        }

        if kind == 0 {
            pivco_ensure!(oc_idx < off_code_len, "PVLZ-Ultra off_code underflow");
        }
        let new_off = unsafe { *off_vals_ptr.add(oc_idx) } as usize;
        oc_idx += usize::from(kind == 0);
        let off = update_lru_branchless(kind, new_off, &mut r0, &mut r1, &mut r2);

        pivco_ensure!(
            off >= 1 && off <= out_pos && ml <= block_end - out_pos,
            "PVLZ-Ultra tail match bounds"
        );
        unsafe { copy_match_exact(out_ptr, out_pos, off, ml) };
        out_pos += ml;
    }

    pivco_ensure!(
        trailing_lits == block_end - out_pos && trailing_lits <= lit_len - lp,
        "PVLZ-Ultra trailing lit bounds"
    );
    if trailing_lits > 0 {
        unsafe { ptr::copy_nonoverlapping(lit_ptr.add(lp), out_ptr.add(out_pos), trailing_lits) };
        out_pos += trailing_lits;
    }
    Ok(out_pos)
}

#[inline(always)]
unsafe fn copy_match_fast_or_exact(
    out_ptr: *mut u8,
    out_pos: usize,
    block_end: usize,
    off: usize,
    ml: usize,
) {
    if off >= 16 && ml <= 16 && block_end - out_pos >= 16 {
        unsafe { copy16_neon(out_ptr.add(out_pos), out_ptr.add(out_pos - off)) };
    } else if off >= 32 && block_end - out_pos >= ml + 32 {
        let mut d = 0usize;
        while d < ml {
            unsafe { copy32_neon(out_ptr.add(out_pos + d), out_ptr.add(out_pos - off + d)) };
            d += 32;
        }
    } else if off >= 16 && block_end - out_pos >= ml + 16 {
        let mut d = 0usize;
        while d < ml {
            unsafe { copy16_neon(out_ptr.add(out_pos + d), out_ptr.add(out_pos - off + d)) };
            d += 16;
        }
    } else if off < 16 && block_end - out_pos >= ml + 32 {
        unsafe { copy_ultra_overlap_cold(out_ptr.add(out_pos), off, ml) };
    } else {
        unsafe { copy_match_exact(out_ptr, out_pos, off, ml) };
    }
}

#[inline(never)]
unsafe fn exec_ultra_pos4(
    out_ptr: *mut u8,
    mut out_pos: usize,
    block_end: usize,
    lptrs: [*const u8; 4],
    lit_lens: [usize; 4],
    cmds: &[u8],
    off_vals_ptr: *const u32,
    off_code_len: usize,
    ex_ll: &[u8],
    ex_ml: &[u8],
    trailing_lits: usize,
) -> Result<usize> {
    let mut lp = [0usize; 4];
    let mut oc_idx = 0usize;
    let mut ex_ll_idx = 0usize;
    let mut ex_ml_idx = 0usize;
    let mut r0 = 1usize;
    let mut r1 = 4usize;
    let mut r2 = 8usize;

    for &cmd in cmds {
        let entry = unsafe { *CMD_LUT.get_unchecked(usize::from(cmd)) };
        let mut ll = (entry & 0xFF) as usize;
        let mut ml = ((entry >> 8) & 0xFF) as usize;
        let kind = ((entry >> 16) & 3) as usize;

        if (entry & (1u64 << 61)) != 0 {
            if (entry & (1u64 << 62)) != 0 {
                ll = read_overflow_len(ex_ll, &mut ex_ll_idx)
                    .and_then(|v| ll.checked_add(v))
                    .ok_or_else(|| pivco_err!("PVLZ-Ultra ex_ll overflow"))?;
            }
            if (entry & (1u64 << 63)) != 0 {
                ml = read_overflow_len(ex_ml, &mut ex_ml_idx)
                    .and_then(|v| ml.checked_add(v))
                    .ok_or_else(|| pivco_err!("PVLZ-Ultra ex_ml overflow"))?;
            }
        }

        pivco_ensure!(ll <= block_end - out_pos, "PVLZ-Ultra pos4 lit bounds");
        for _ in 0..ll {
            let ctx = out_pos & 3;
            pivco_ensure!(lp[ctx] < lit_lens[ctx], "PVLZ-Ultra pos4 lit underflow");
            unsafe { *out_ptr.add(out_pos) = *lptrs[ctx].add(lp[ctx]) };
            lp[ctx] += 1;
            out_pos += 1;
        }

        if kind == 0 {
            pivco_ensure!(oc_idx < off_code_len, "PVLZ-Ultra off_code underflow");
        }
        let new_off = unsafe { *off_vals_ptr.add(oc_idx) } as usize;
        oc_idx += usize::from(kind == 0);
        let off = update_lru_branchless(kind, new_off, &mut r0, &mut r1, &mut r2);

        pivco_ensure!(
            off >= 1 && off <= out_pos && ml <= block_end - out_pos,
            "PVLZ-Ultra pos4 match bounds"
        );
        unsafe { copy_match_fast_or_exact(out_ptr, out_pos, block_end, off, ml) };
        out_pos += ml;
    }

    pivco_ensure!(
        trailing_lits == block_end - out_pos,
        "PVLZ-Ultra pos4 trailing lit bounds"
    );
    for _ in 0..trailing_lits {
        let ctx = out_pos & 3;
        pivco_ensure!(
            lp[ctx] < lit_lens[ctx],
            "PVLZ-Ultra pos4 trailing underflow"
        );
        unsafe { *out_ptr.add(out_pos) = *lptrs[ctx].add(lp[ctx]) };
        lp[ctx] += 1;
        out_pos += 1;
    }
    Ok(out_pos)
}

#[inline(never)]
unsafe fn exec_ultra_lam2<const SUB_LAM: bool>(
    out_ptr: *mut u8,
    mut out_pos: usize,
    block_end: usize,
    lptr0: *const u8,
    lptr1: *const u8,
    lit_len0: usize,
    lit_len1: usize,
    cmds: &[u8],
    off_vals_ptr: *const u32,
    off_code_len: usize,
    ex_ll: &[u8],
    ex_ml: &[u8],
    trailing_lits: usize,
) -> Result<usize> {
    let mut lp0 = 0usize;
    let mut lp1 = 0usize;
    let mut oc_idx = 0usize;
    let mut ex_ll_idx = 0usize;
    let mut ex_ml_idx = 0usize;
    let mut r0 = 1usize;
    let mut r1 = 4usize;
    let mut r2 = 8usize;

    for &cmd in cmds {
        let entry = unsafe { *CMD_LUT.get_unchecked(usize::from(cmd)) };
        let mut ll = (entry & 0xFF) as usize;
        let mut ml = ((entry >> 8) & 0xFF) as usize;
        let kind = ((entry >> 16) & 3) as usize;

        if (entry & (1u64 << 61)) != 0 {
            if (entry & (1u64 << 62)) != 0 {
                ll = read_overflow_len(ex_ll, &mut ex_ll_idx)
                    .and_then(|v| ll.checked_add(v))
                    .ok_or_else(|| pivco_err!("PVLZ-Ultra ex_ll overflow"))?;
            }
            if (entry & (1u64 << 63)) != 0 {
                ml = read_overflow_len(ex_ml, &mut ex_ml_idx)
                    .and_then(|v| ml.checked_add(v))
                    .ok_or_else(|| pivco_err!("PVLZ-Ultra ex_ml overflow"))?;
            }
        }

        pivco_ensure!(ll <= block_end - out_pos, "PVLZ-Ultra lam2 lit bounds");
        if ll > 0 {
            pivco_ensure!(
                lp0 < lit_len0 && (ll - 1) <= lit_len1 - lp1,
                "PVLZ-Ultra lam2 lit underflow"
            );
            let raw_b = unsafe { *lptr0.add(lp0) };
            let b = if SUB_LAM && out_pos >= r0 {
                raw_b.wrapping_add(unsafe { *out_ptr.add(out_pos - r0) })
            } else {
                raw_b
            };
            unsafe { *out_ptr.add(out_pos) = b };
            lp0 += 1;
            out_pos += 1;
            let rem_l = ll - 1;
            if rem_l > 0 {
                if rem_l <= 16 && block_end - out_pos >= 16 {
                    unsafe { copy16_neon(out_ptr.add(out_pos), lptr1.add(lp1)) };
                } else {
                    unsafe {
                        ptr::copy_nonoverlapping(lptr1.add(lp1), out_ptr.add(out_pos), rem_l);
                    }
                }
                lp1 += rem_l;
                out_pos += rem_l;
            }
        }

        if kind == 0 {
            pivco_ensure!(oc_idx < off_code_len, "PVLZ-Ultra off_code underflow");
        }
        let new_off = unsafe { *off_vals_ptr.add(oc_idx) } as usize;
        oc_idx += usize::from(kind == 0);
        let off = update_lru_branchless(kind, new_off, &mut r0, &mut r1, &mut r2);

        pivco_ensure!(
            off >= 1 && off <= out_pos && ml <= block_end - out_pos,
            "PVLZ-Ultra lam2 match bounds"
        );
        unsafe { copy_match_fast_or_exact(out_ptr, out_pos, block_end, off, ml) };
        out_pos += ml;
    }

    pivco_ensure!(
        trailing_lits == block_end - out_pos,
        "PVLZ-Ultra lam2 trailing lit bounds"
    );
    if trailing_lits > 0 {
        pivco_ensure!(
            lp0 < lit_len0 && (trailing_lits - 1) <= lit_len1 - lp1,
            "PVLZ-Ultra lam2 trailing underflow"
        );
        let raw_b = unsafe { *lptr0.add(lp0) };
        let b = if SUB_LAM && out_pos >= r0 {
            raw_b.wrapping_add(unsafe { *out_ptr.add(out_pos - r0) })
        } else {
            raw_b
        };
        unsafe { *out_ptr.add(out_pos) = b };
        out_pos += 1;
        let rem_l = trailing_lits - 1;
        if rem_l > 0 {
            unsafe { ptr::copy_nonoverlapping(lptr1.add(lp1), out_ptr.add(out_pos), rem_l) };
            out_pos += rem_l;
        }
    }
    Ok(out_pos)
}

#[inline(never)]
unsafe fn exec_ultra_prev4(
    out_ptr: *mut u8,
    mut out_pos: usize,
    block_end: usize,
    lptrs: [*const u8; 4],
    lit_lens: [usize; 4],
    cmds: &[u8],
    off_vals_ptr: *const u32,
    off_code_len: usize,
    ex_ll: &[u8],
    ex_ml: &[u8],
    trailing_lits: usize,
) -> Result<usize> {
    let mut lp = [0usize; 4];
    let mut oc_idx = 0usize;
    let mut ex_ll_idx = 0usize;
    let mut ex_ml_idx = 0usize;
    let mut r0 = 1usize;
    let mut r1 = 4usize;
    let mut r2 = 8usize;

    for &cmd in cmds {
        let entry = unsafe { *CMD_LUT.get_unchecked(usize::from(cmd)) };
        let mut ll = (entry & 0xFF) as usize;
        let mut ml = ((entry >> 8) & 0xFF) as usize;
        let kind = ((entry >> 16) & 3) as usize;

        if (entry & (1u64 << 61)) != 0 {
            if (entry & (1u64 << 62)) != 0 {
                ll = read_overflow_len(ex_ll, &mut ex_ll_idx)
                    .and_then(|v| ll.checked_add(v))
                    .ok_or_else(|| pivco_err!("PVLZ-Ultra ex_ll overflow"))?;
            }
            if (entry & (1u64 << 63)) != 0 {
                ml = read_overflow_len(ex_ml, &mut ex_ml_idx)
                    .and_then(|v| ml.checked_add(v))
                    .ok_or_else(|| pivco_err!("PVLZ-Ultra ex_ml overflow"))?;
            }
        }

        pivco_ensure!(ll <= block_end - out_pos, "PVLZ-Ultra prev4 lit bounds");
        if ll > 0 {
            let mut prev_b = if out_pos > 0 {
                unsafe { *out_ptr.add(out_pos - 1) }
            } else {
                0
            };
            for _ in 0..ll {
                let ctx = usize::from(unsafe { *PREV_CTX_4.get_unchecked(usize::from(prev_b)) });
                pivco_ensure!(lp[ctx] < lit_lens[ctx], "PVLZ-Ultra prev4 lit underflow");
                let b = unsafe { *lptrs[ctx].add(lp[ctx]) };
                lp[ctx] += 1;
                unsafe { *out_ptr.add(out_pos) = b };
                out_pos += 1;
                prev_b = b;
            }
        }

        if kind == 0 {
            pivco_ensure!(oc_idx < off_code_len, "PVLZ-Ultra off_code underflow");
        }
        let new_off = unsafe { *off_vals_ptr.add(oc_idx) } as usize;
        oc_idx += usize::from(kind == 0);
        let off = update_lru_branchless(kind, new_off, &mut r0, &mut r1, &mut r2);

        pivco_ensure!(
            off >= 1 && off <= out_pos && ml <= block_end - out_pos,
            "PVLZ-Ultra prev4 match bounds"
        );
        unsafe { copy_match_fast_or_exact(out_ptr, out_pos, block_end, off, ml) };
        out_pos += ml;
    }

    pivco_ensure!(
        trailing_lits == block_end - out_pos,
        "PVLZ-Ultra prev4 trailing lit bounds"
    );
    if trailing_lits > 0 {
        let mut prev_b = if out_pos > 0 {
            unsafe { *out_ptr.add(out_pos - 1) }
        } else {
            0
        };
        for _ in 0..trailing_lits {
            let ctx = usize::from(PREV_CTX_4[usize::from(prev_b)]);
            pivco_ensure!(
                lp[ctx] < lit_lens[ctx],
                "PVLZ-Ultra prev4 trailing underflow"
            );
            let b = unsafe { *lptrs[ctx].add(lp[ctx]) };
            lp[ctx] += 1;
            unsafe { *out_ptr.add(out_pos) = b };
            out_pos += 1;
            prev_b = b;
        }
    }
    Ok(out_pos)
}

/// Decodes a single `PVLZ-Ultra` (`mode = 14`) block into `out[out_start..out_start + block_raw_len]`.
pub(crate) fn decode_pvlz_ultra_block(
    bwire: &[u8],
    block_raw_len: usize,
    state: &mut UltraDecoderState,
    byte_dec: &mut ByteDecoder,
    out: &mut [u8],
    out_start: usize,
) -> Result<usize> {
    pivco_ensure!(bwire.len() >= 14, "Truncated PVLZ-Ultra block header");
    let lit_mode = bwire[5];
    pivco_ensure!(lit_mode <= LIT_MODE_PREV4, "Unknown PVLZ-Ultra lit_mode");
    let num_seqs = u32::from_le_bytes([bwire[6], bwire[7], bwire[8], bwire[9]]) as usize;
    let trailing_lits = u32::from_le_bytes([bwire[10], bwire[11], bwire[12], bwire[13]]) as usize;

    // Bomb resistance: validate block size, sequence, and trailing literal counts before allocations.
    pivco_ensure!(
        block_raw_len <= ULTRA_BLOCK_SIZE
            && num_seqs <= block_raw_len / 2
            && trailing_lits <= block_raw_len,
        "PVLZ-Ultra header counts exceed block limit"
    );

    let mut s_pos = 14usize;
    let cmd_len =
        decode_stream_pivco(byte_dec, bwire, &mut s_pos, &mut state.cmd_buf, num_seqs, 0)?;
    pivco_ensure!(cmd_len == num_seqs, "PVLZ-Ultra cmd_len != num_seqs");

    let off_code_len = decode_stream_pivco(
        byte_dec,
        bwire,
        &mut s_pos,
        &mut state.off_code_buf,
        num_seqs,
        16,
    )?;

    // Raw bits stream (padded with 16 zero bytes for safe unaligned u64 reads)
    pivco_ensure!(
        s_pos + 4 <= bwire.len(),
        "Truncated PVLZ-Ultra raw_bits header"
    );
    let rb_len = u32::from_le_bytes([
        bwire[s_pos],
        bwire[s_pos + 1],
        bwire[s_pos + 2],
        bwire[s_pos + 3],
    ]) as usize;
    s_pos += 4;
    let max_rb_len = num_seqs.saturating_mul(3).saturating_add(4);
    pivco_ensure!(
        rb_len <= max_rb_len && rb_len <= bwire.len() - s_pos,
        "PVLZ-Ultra invalid raw_bits length"
    );
    let rb_ptr = if rb_len + 8 <= bwire.len() - s_pos {
        unsafe { bwire.as_ptr().add(s_pos) }
    } else {
        if state.raw_bits_buf.len() < rb_len + 16 {
            state.raw_bits_buf.resize(rb_len + 16, 0);
        }
        state.raw_bits_buf[..rb_len].copy_from_slice(&bwire[s_pos..s_pos + rb_len]);
        state.raw_bits_buf[rb_len..rb_len + 16].fill(0);
        state.raw_bits_buf.as_ptr()
    };
    s_pos += rb_len;

    let ex_ll_len = decode_stream_pivco(
        byte_dec,
        bwire,
        &mut s_pos,
        &mut state.ex_ll_buf,
        block_raw_len,
        0,
    )?;
    let ex_ml_len = decode_stream_pivco(
        byte_dec,
        bwire,
        &mut s_pos,
        &mut state.ex_ml_buf,
        block_raw_len,
        0,
    )?;

    let num_lit_streams = match lit_mode {
        LIT_MODE_1 => 1,
        LIT_MODE_LAM2 | LIT_MODE_SUBLAM => 2,
        _ => 4,
    };
    let mut lit_lens = [0usize; 4];
    let mut lit_sum = 0usize;
    for k in 0..num_lit_streams {
        lit_lens[k] = decode_stream_pivco(
            byte_dec,
            bwire,
            &mut s_pos,
            &mut state.lit_bufs[k],
            block_raw_len - lit_sum,
            32,
        )?;
        lit_sum += lit_lens[k];
    }
    pivco_ensure!(
        s_pos == bwire.len(),
        "Unexpected trailing bytes in PVLZ-Ultra block"
    );

    // Pre-validate all offset codes in one NEON pass and derive an upper bound on `max_off`.
    let max_oc = crate::simd::max_u8_slice(&state.off_code_buf[..off_code_len]);
    pivco_ensure!(
        usize::from(max_oc) < MAX_OFF_CODES,
        "PVLZ-Ultra invalid offset code"
    );
    let max_oe = OFF_TAB[usize::from(max_oc)];
    let max_off =
        ((max_oe & 0x0FFF_FFFF) as usize + (((max_oe >> 28) & 0x0FFF_FFFF) as usize)).max(8);

    // Batch-decode all new offsets into L1-resident `off_vals_buf` (branchless 4x unrolled).
    if state.off_vals_buf.len() < off_code_len + 16 {
        state.off_vals_buf.resize(off_code_len + 16, 1);
    }
    state.off_vals_buf[off_code_len..off_code_len + 16].fill(1);
    {
        let oc_ptr = state.off_code_buf.as_ptr();
        let ov_ptr = state.off_vals_buf.as_mut_ptr();
        let rb_bit_limit = rb_len * 8;
        let mut bit_pos = 0usize;
        let mut i = 0usize;
        while i + 4 <= off_code_len {
            // 4 offsets consume at most 4 * 27 = 108 bits (< 16-byte zero padding).
            pivco_ensure!(bit_pos <= rb_bit_limit, "PVLZ-Ultra raw_bits underflow");
            for k in 0..4usize {
                let oc = unsafe { *oc_ptr.add(i + k) };
                let oe = unsafe { *OFF_TAB.get_unchecked(usize::from(oc)) };
                let base = (oe & 0x0FFF_FFFF) as usize;
                let mask = ((oe >> 28) & 0x0FFF_FFFF) as usize;
                let nb = (oe >> 56) as usize;
                let word = unsafe { read_u64_le(rb_ptr.add(bit_pos >> 3)) };
                let ex = ((word >> (bit_pos & 7)) as usize) & mask;
                bit_pos += nb;
                unsafe { *ov_ptr.add(i + k) = (base + ex) as u32 };
            }
            i += 4;
        }
        while i < off_code_len {
            let oc = unsafe { *oc_ptr.add(i) };
            let oe = unsafe { *OFF_TAB.get_unchecked(usize::from(oc)) };
            let base = (oe & 0x0FFF_FFFF) as usize;
            let mask = ((oe >> 28) & 0x0FFF_FFFF) as usize;
            let nb = (oe >> 56) as usize;
            pivco_ensure!(
                bit_pos + nb <= rb_bit_limit,
                "PVLZ-Ultra raw_bits underflow"
            );
            let word = unsafe { read_u64_le(rb_ptr.add(bit_pos >> 3)) };
            let ex = ((word >> (bit_pos & 7)) as usize) & mask;
            bit_pos += nb;
            unsafe { *ov_ptr.add(i) = (base + ex) as u32 };
            i += 1;
        }
        pivco_ensure!(bit_pos <= rb_bit_limit, "PVLZ-Ultra raw_bits underflow");
    }

    let out_ptr = out.as_mut_ptr();
    let block_end = out_start + block_raw_len;
    let cmds = &state.cmd_buf[..cmd_len];
    let off_vals_ptr = state.off_vals_buf.as_ptr();
    let ex_ll = &state.ex_ll_buf[..ex_ll_len];
    let ex_ml = &state.ex_ml_buf[..ex_ml_len];

    let final_pos = match lit_mode {
        LIT_MODE_1 => {
            let mut cur = Lit1Cursor {
                seq_idx: 0,
                out_pos: out_start,
                lp: 0,
                oc_idx: 0,
                ex_ll_idx: 0,
                ex_ml_idx: 0,
                r0: 1,
                r1: 4,
                r2: 8,
            };
            let lit_ptr = state.lit_bufs[0].as_ptr();
            let lit_len = lit_lens[0];
            if cur.out_pos < max_off {
                unsafe {
                    exec_ultra_lit1_fast::<true>(
                        out_ptr,
                        block_end,
                        max_off,
                        lit_ptr,
                        lit_len,
                        cmds.as_ptr(),
                        cmd_len,
                        off_vals_ptr,
                        off_code_len,
                        ex_ll,
                        ex_ml,
                        &mut cur,
                    )?;
                }
                pivco_ensure!(cur.oc_idx <= off_code_len, "PVLZ-Ultra off_code underflow");
            }
            if cur.out_pos >= max_off {
                unsafe {
                    exec_ultra_lit1_fast::<false>(
                        out_ptr,
                        block_end,
                        max_off,
                        lit_ptr,
                        lit_len,
                        cmds.as_ptr(),
                        cmd_len,
                        off_vals_ptr,
                        off_code_len,
                        ex_ll,
                        ex_ml,
                        &mut cur,
                    )?;
                }
                pivco_ensure!(cur.oc_idx <= off_code_len, "PVLZ-Ultra off_code underflow");
            }
            unsafe {
                exec_ultra_lit1_tail(
                    out_ptr,
                    block_end,
                    lit_ptr,
                    lit_len,
                    cmds.as_ptr(),
                    cmd_len,
                    off_vals_ptr,
                    off_code_len,
                    ex_ll,
                    ex_ml,
                    trailing_lits,
                    &mut cur,
                )?
            }
        }
        LIT_MODE_POS4 => {
            let lptrs = [
                state.lit_bufs[0].as_ptr(),
                state.lit_bufs[1].as_ptr(),
                state.lit_bufs[2].as_ptr(),
                state.lit_bufs[3].as_ptr(),
            ];
            unsafe {
                exec_ultra_pos4(
                    out_ptr,
                    out_start,
                    block_end,
                    lptrs,
                    lit_lens,
                    cmds,
                    off_vals_ptr,
                    off_code_len,
                    ex_ll,
                    ex_ml,
                    trailing_lits,
                )?
            }
        }
        LIT_MODE_LAM2 => unsafe {
            exec_ultra_lam2::<false>(
                out_ptr,
                out_start,
                block_end,
                state.lit_bufs[0].as_ptr(),
                state.lit_bufs[1].as_ptr(),
                lit_lens[0],
                lit_lens[1],
                cmds,
                off_vals_ptr,
                off_code_len,
                ex_ll,
                ex_ml,
                trailing_lits,
            )?
        },
        LIT_MODE_SUBLAM => unsafe {
            exec_ultra_lam2::<true>(
                out_ptr,
                out_start,
                block_end,
                state.lit_bufs[0].as_ptr(),
                state.lit_bufs[1].as_ptr(),
                lit_lens[0],
                lit_lens[1],
                cmds,
                off_vals_ptr,
                off_code_len,
                ex_ll,
                ex_ml,
                trailing_lits,
            )?
        },
        _ => {
            let lptrs = [
                state.lit_bufs[0].as_ptr(),
                state.lit_bufs[1].as_ptr(),
                state.lit_bufs[2].as_ptr(),
                state.lit_bufs[3].as_ptr(),
            ];
            unsafe {
                exec_ultra_prev4(
                    out_ptr,
                    out_start,
                    block_end,
                    lptrs,
                    lit_lens,
                    cmds,
                    off_vals_ptr,
                    off_code_len,
                    ex_ll,
                    ex_ml,
                    trailing_lits,
                )?
            }
        }
    };

    pivco_ensure!(final_pos == block_end, "PVLZ-Ultra block end mismatch");
    Ok(block_raw_len)
}
