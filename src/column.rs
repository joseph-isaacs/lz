// SPDX-License-Identifier: Apache-2.0

//! Columnar LZ+PIVCO codec (`LzPivcoColumn`), shared dictionaries, and reusable encoder/decoder state.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::inline_always,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use core::sync::atomic::AtomicU64;
use core::sync::atomic::Ordering;

use pivco::ByteDecoder;
use pivco::ByteEncoder;
use pivco::ByteOptions;
use pivco::BytePredicate;
use pivco::EncodedBytes;
use pivco::MAX_BYTE_BLOCK_SIZE;
use pivco::PivcoTree;
use pivco::histogram;

use crate::error::Result;
use crate::error::lz_ensure;
use crate::error::lz_ensure_eq;
use crate::error::lz_err;
use crate::pvlz::shannon_lower_bound_bits;
use crate::simd::common_prefix_len_fast;
use crate::simd::copy_padded_to_out;
use crate::simd::copy_window_match;
use crate::simd::read_u32_le_ptr;
use crate::simd::read_u64_le_ptr;

#[inline(always)]
fn hash5_from_u64(cur8: u64) -> (usize, usize, u8) {
    // 4-byte hash for `short_tab` unlocks close 4-byte matches (`<= 8 KiB`) on prose/code/DLLs,
    // while keeping 5-byte hash + 8-bit tag for 16-way `DictBucket16`!
    let win_idx =
        ((cur8 as u32).wrapping_mul(0x9E37_79B1) >> (32 - WindowMatcher::SHORT_BITS)) as usize;
    let h5 = (cur8 & 0x0000_00FF_FFFF_FFFF).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let dict_idx = (h5 >> (64 - LzPivcoDict::BUCKET_BITS)) as usize;
    let tag8 = ((h5 >> 45) as u8) | 0x80;
    (win_idx, dict_idx, tag8)
}

#[inline(always)]
fn hash8_from_u64(cur8: u64) -> (usize, u16) {
    let h = (cur8 & 0x0000_FFFF_FFFF_FFFF).wrapping_mul(0xCF1B_BCDC_BFA5_635D);
    let idx = (h >> (64 - WindowMatcher::LONG_BITS)) as usize;
    let tag16 = (h >> 32) as u16;
    (idx, tag16)
}

/// Minimum LZ match length in bytes.
pub const MIN_MATCH: usize = 4;

/// Minimum byte length hashed in dictionary and short window tables.
const HASH_MATCH_MIN: usize = 5;

/// Maximum LZ offset supported by the `seq_of` 24-bit far escape (`16 MiB`).
pub const MAX_LZ_OFFSET: usize = 16 * 1024 * 1024;

/// Maximum offset covered by 2-byte medium page codes (`227..=254` -> `28 * 64 KiB = 1.75 MiB`).
const MAX_MED_OFFSET: usize = 28 * 65_536;

/// Default shared dictionary capacity (`32 KiB`).
pub const DEFAULT_DICT_SIZE: usize = 32_768;

/// Adaptive block size for general-purpose [`compress_bytes`] (`128 KiB`), fitting local
/// `PivcoTree`s per block while preserving a continuous `4 MiB` / `8 MiB` LZ77 window across blocks.
pub(crate) const PVLZ_BLOCK_SIZE: usize = 131_072;

/// Continuous LZ77 window size for `PVLZ` `Fast (L1)` and `Balanced (L3)` (`4 MiB`).
pub(crate) const PVLZ_WIN_FAST: usize = 4 * 1024 * 1024;

/// Continuous LZ77 window size for `PVLZ` `Optimal (L9)` (`8 MiB`).
pub(crate) const PVLZ_WIN_OPT: usize = 16 * 1024 * 1024 - 16;

/// Rolling `u32` position epoch span (`512 MiB`) before rebasing slice pointers.
pub(crate) const PVLZ_MAX_EPOCH_SPAN: usize = 512 * 1024 * 1024;

/// Maximum `of_code` in `PVLZ` v11 (`5 + 21 * 2 + 1 = 48`, 1-bit sub-bucketed offsets up to `16 MiB+`).
pub(crate) const PVLZ_MAX_OF_CODE: u8 = 48;

/// Slack bytes reserved at the tail of padded buffers for `16B`/`32B` wildcopies.
pub(crate) const WILDCOPY_SLACK: usize = 64;

/// Rows per checkpoint in `PerRow` and `PureLiteralsVar` indices.
const ROW_CHECKPOINT_STRIDE: usize = 32;

/// Maximum learned hot exact offsets encoded in columnar `seq_of` (`codes 3..=98`).
const MAX_HOT_OFFSETS: usize = 96;
const OF_NEAR_BASE: u8 = 3 + (MAX_HOT_OFFSETS as u8); // 99
const OF_MED_BASE: u8 = OF_NEAR_BASE + 128; // 227

/// Pair-histogram dimensions (`ll < 64`, `ml_m4 < 256` -> `16,384` slots).
const PAIR_LL_LIM: usize = 64;
const PAIR_ML_LIM: usize = 256;
const PAIR_TAB_SIZE: usize = PAIR_LL_LIM * PAIR_ML_LIM;

/// Magic header bytes for self-contained general-purpose [`compress_bytes`] frames.
pub(crate) const PVLZ_MAGIC: [u8; 4] = *b"PVLZ";
pub(crate) const PVLZ_VERSION: u8 = 3;

/// Magic header bytes for self-contained columnar [`LzPivcoColumn::to_bytes`] frames.
const LZPC_MAGIC: [u8; 4] = *b"LZPC";
const LZPC_VERSION: u8 = 2;

static NEXT_COLUMN_ID: AtomicU64 = AtomicU64::new(1);

/// Compression effort / Pareto gear for general-purpose [`crate::compress_bytes`] and [`LzPivcoOptions`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LzPivcoLevel {
    /// Ultra-fast `ZXC-1`-beating tier (`> 1.3 GB/s` enc, `> 15 GB/s` dec): `16 KiB` L1D `6B` hash,
    /// stride-`4+` skip, `>= 6B` matches, `8 KiB` incompressible bailout, `mode = 8` NEON PAK.
    Warp,
    /// `> 1 GB/s` single-threaded encode & `> 12 GB/s` decode (`64 KiB` L1D `5B` hash, zero-copy
    /// direct-to-output literals, aggressive miss skip + incompressible bailout, `mode = 8`).
    Hyper,
    /// `64 KiB` L1D `5B` hash + 1-step lazy + 4B packed sequences (`[ll:u8, ml_m5:u8, off_m32:u16]`,
    /// `off >= 32`) + optional `PIVCO-PH` d7 literals (`mode = 8/9`).
    Turbo,
    /// Optimal-parse `64 KiB` stateless `u16` offsets (`off - 1`), zero `rep[0..3]`, zero `raw_bits`,
    /// **raw** literals & tokens (`mode = 10`, zero entropy decode overhead -> `7-11 GB/s` decode at
    /// `ZXC-6`-class ratio and `3-6x` faster encode).
    Sprint,
    /// Stateless `64 KiB` `u16` offsets (`off - 1`), zero `rep[0..3]`, zero `raw_bits`, 2-way lazy
    /// matchfinder + `PIVCO-PH` d7 literals & tokens (`mode = 10`, `ZXC-6/7` class decode at 15x faster enc).
    Rapid,
    /// Price-aware Optimal-DP `64 KiB` stateless `u16` offsets + `PIVCO-PH` d7 literals & tokens
    /// (`mode = 10`, `ZXC-7`-class ratio at `~5.5-6.5 GB/s` decode).
    RapidOpt,
    /// Ultra-fast `doubleFast` + step-skipping greedy parser + `PH` bitmaps (`L1`).
    Fast,
    /// `doubleFast` `4B` short + `6B` `4 MiB` long dual-hash parser + `PHA` bitmaps (`L3`).
    #[default]
    Balanced,
    /// `64K × 16` NEON Tag Row-Hash + `6B` `8 MiB` long hash + `16K` `3B` short hash + `lazy2` parser + `PHA` (`L6`, `~55 MB/s` enc, `~4 GB/s` dec).
    High,
    /// Forward Arrival-State Optimal DP over `64K × 16` NEON Tag Row-Hash + `6B` `8 MiB` long hash + `16K` `3B` short hash + `PHA` (`L9`, beats `Zstd-9` geomean ratio at `~3.9 GB/s` dec).
    Optimal,
    /// `Zstd-19`-class tier (`mode = 14`): software-pipelined BST (`128 MiB` window) + `ht2`/`ht3`
    /// + 2-pass 3-path arrival-state DP + 5 auto-selected literal models + `PIVCO-PHA`.
    Ultra,
}

/// Configuration for [`LzPivcoColumn::encode`].
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LzPivcoOptions {
    /// Maximum shared dictionary size in bytes (`0..=32,768`).
    pub dict_size: usize,
    /// Rows per independent LZ reset (`0` = automatic pilot selection; `1` = per-row; `16..64` =
    /// micro-group; `usize::MAX` = full-stream continuous window).
    pub group_rows: usize,
    /// Restrict matches strictly to the immutable shared dictionary (`G = 1` write-only decode).
    pub dict_only: bool,
    /// Enable PIVCO `PHA` skewed-bitmap compression (`true`) or pure raw-bitmap `PH` (`false`).
    pub pha_enabled: bool,
    /// PIVCO byte block size (`1..=32,768`, or `0` for mode-tuned default).
    pub pivco_block_size: usize,
    /// Enable 1-step lazy match evaluation (`true` = higher ratio, `false` = fast greedy encode).
    pub lazy_matching: bool,
    /// Enable forward arrival-state optimal DP parsing (`L9` max compression ratio).
    pub optimal_parsing: bool,
}

impl Default for LzPivcoOptions {
    fn default() -> Self {
        Self::auto()
    }
}

impl LzPivcoOptions {
    /// Automatic 64-row pilot selector choosing between `PureLiterals`, independent `Row (PHA)`,
    /// and local-window `Group (16)`.
    #[must_use]
    pub const fn auto() -> Self {
        Self {
            dict_size: DEFAULT_DICT_SIZE,
            group_rows: 0,
            dict_only: true,
            pha_enabled: false,
            pivco_block_size: 2_048,
            lazy_matching: false,
            optimal_parsing: false,
        }
    }

    /// 100%-independent per-row Dict-LZ + PIVCO `PHA` (`G = 1`, `dict_only = true`).
    #[must_use]
    pub const fn row_pha() -> Self {
        Self {
            dict_size: DEFAULT_DICT_SIZE,
            group_rows: 1,
            dict_only: true,
            pha_enabled: true,
            pivco_block_size: 4_096,
            lazy_matching: true,
            optimal_parsing: false,
        }
    }

    /// Optimal-parsed 100%-independent per-row Dict-LZ + PIVCO `PHA` (`G = 1`, forward DP).
    #[must_use]
    pub const fn row_optimal() -> Self {
        Self {
            dict_size: DEFAULT_DICT_SIZE,
            group_rows: 1,
            dict_only: true,
            pha_enabled: true,
            pivco_block_size: 4_096,
            lazy_matching: true,
            optimal_parsing: true,
        }
    }

    /// Fast greedy 100%-independent per-row Dict-LZ + PIVCO `PH` (`G = 1`, `dict_only = true`).
    #[must_use]
    pub const fn row_fast() -> Self {
        Self {
            dict_size: DEFAULT_DICT_SIZE,
            group_rows: 1,
            dict_only: true,
            pha_enabled: false,
            pivco_block_size: 1_024,
            lazy_matching: false,
            optimal_parsing: false,
        }
    }

    /// 100%-independent per-row Dict-LZ + PIVCO `PH` (`G = 1`, sub-microsecond point lookups).
    #[must_use]
    pub const fn row_ph() -> Self {
        Self {
            dict_size: DEFAULT_DICT_SIZE,
            group_rows: 1,
            dict_only: true,
            pha_enabled: false,
            pivco_block_size: 1_024,
            lazy_matching: true,
            optimal_parsing: false,
        }
    }

    /// Micro-group cross-row LZ (`G` rows per reset) + shared dictionary + PIVCO `PHA`.
    #[must_use]
    pub const fn group_pha(group_rows: usize) -> Self {
        let block_size = if group_rows <= 128 { 4_096 } else { 16_384 };
        Self {
            dict_size: DEFAULT_DICT_SIZE,
            group_rows,
            dict_only: false,
            pha_enabled: true,
            pivco_block_size: block_size,
            lazy_matching: true,
            optimal_parsing: false,
        }
    }

    /// Optimal-parsed group/stream LZ (`G` rows per reset) + PIVCO `PHA`.
    #[must_use]
    pub const fn group_optimal(group_rows: usize) -> Self {
        let block_size = if group_rows <= 128 { 4_096 } else { 16_384 };
        Self {
            dict_size: DEFAULT_DICT_SIZE,
            group_rows,
            dict_only: false,
            pha_enabled: true,
            pivco_block_size: block_size,
            lazy_matching: true,
            optimal_parsing: true,
        }
    }

    /// Fast greedy micro-group cross-row LZ (`G` rows per reset) + PIVCO `PH`.
    #[must_use]
    pub const fn group_ph(group_rows: usize) -> Self {
        Self {
            dict_size: DEFAULT_DICT_SIZE,
            group_rows,
            dict_only: false,
            pha_enabled: false,
            pivco_block_size: 2_048,
            lazy_matching: false,
            optimal_parsing: false,
        }
    }

    fn lit_byte_opts(self) -> ByteOptions {
        let base = if self.pha_enabled {
            ByteOptions::pha()
        } else {
            ByteOptions::ph()
        };
        if self.pivco_block_size == 0 {
            base
        } else {
            base.with_block_size(self.pivco_block_size)
        }
    }

    fn seq_byte_opts(self) -> ByteOptions {
        if self.group_rows <= 1 {
            // `PerRow` sequence streams (`seq_of`, `tok`): raw 512B `PH` blocks (`64B` = 1 cache
            // line per bitmap, zero rANS bitmap decode on point lookups, <0.2% size delta!).
            return ByteOptions::ph().with_block_size(512);
        }
        if self.group_rows <= 128 {
            // Bounded random-access groups (`G16`, `G64`): raw 1 KiB `PH` sequence blocks
            // eliminate 32-lane rANS bitmap decode on random point lookups (<0.25% size delta!).
            return ByteOptions::ph().with_block_size(1_024);
        }
        let base = if self.pha_enabled {
            ByteOptions::pha()
        } else {
            ByteOptions::ph()
        };
        if self.pivco_block_size == 0 {
            base
        } else {
            base.with_block_size(self.pivco_block_size)
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ByteStream {
    Raw(Vec<u8>),
    Pivco(Box<EncodedBytes>),
}

impl ByteStream {
    fn encode_adaptive(
        data: &[u8],
        opts: ByteOptions,
        min_save_pct: usize,
        byte_enc: &mut ByteEncoder,
    ) -> Result<Self> {
        if data.is_empty() {
            return Ok(Self::Raw(Vec::new()));
        }
        // Pre-screen incompressible streams (e.g. random MACs/UUID hex) via fast histogram +
        // Shannon lower bound BEFORE building trees and running multi-level wavelet + rANS!
        if data.len() >= 256 {
            let counts = histogram(data);
            let lb_bits = shannon_lower_bound_bits(&counts, data.len());
            let min_possible_wire = 24 + (lb_bits as usize).div_ceil(8);
            if (min_possible_wire as u64) * 100 > (data.len() as u64) * (100 - min_save_pct as u64)
            {
                return Ok(Self::Raw(data.to_vec()));
            }
        }
        let _ = byte_enc;
        let enc = EncodedBytes::encode(data, opts)?;
        let enc_wire_est = 18
            + enc.tree().to_bytes().len()
            + enc.block_offsets().len() * 4
            + enc.compressed_bytes();
        if (enc_wire_est as u64) * 100 <= (data.len() as u64) * (100 - min_save_pct as u64) {
            Ok(Self::Pivco(Box::new(enc)))
        } else {
            Ok(Self::Raw(data.to_vec()))
        }
    }

    fn wire_bytes(&self) -> usize {
        match self {
            Self::Raw(v) => {
                if v.is_empty() {
                    1
                } else {
                    5 + v.len()
                }
            }
            Self::Pivco(enc) => {
                let eb_len = 18
                    + enc.tree().to_bytes().len()
                    + if enc.is_empty() {
                        0
                    } else {
                        enc.block_offsets().len() * 4 + enc.compressed_bytes()
                    };
                5 + eb_len
            }
        }
    }

    fn write_to(&self, out: &mut Vec<u8>) -> Result<()> {
        match self {
            Self::Raw(v) => {
                if v.is_empty() {
                    out.push(0);
                } else {
                    out.push(1);
                    out.extend_from_slice(&(v.len() as u32).to_le_bytes());
                    out.extend_from_slice(v);
                }
                Ok(())
            }
            Self::Pivco(enc) => {
                let eb = enc.to_bytes()?;
                out.push(2);
                out.extend_from_slice(&(eb.len() as u32).to_le_bytes());
                out.extend_from_slice(&eb);
                Ok(())
            }
        }
    }

    fn read_from(wire: &[u8], cur: &mut usize) -> Result<Self> {
        lz_ensure!(*cur < wire.len(), "Truncated ByteStream tag");
        let tag = wire[*cur];
        *cur += 1;
        match tag {
            0 => Ok(Self::Raw(Vec::new())),
            1 => {
                lz_ensure!(*cur + 4 <= wire.len(), "Truncated Raw ByteStream len");
                let n = u32::from_le_bytes([
                    wire[*cur],
                    wire[*cur + 1],
                    wire[*cur + 2],
                    wire[*cur + 3],
                ]) as usize;
                *cur += 4;
                lz_ensure!(*cur + n <= wire.len(), "Truncated Raw ByteStream payload");
                let v = wire[*cur..*cur + n].to_vec();
                *cur += n;
                Ok(Self::Raw(v))
            }
            2 => {
                lz_ensure!(*cur + 4 <= wire.len(), "Truncated Pivco ByteStream len");
                let n = u32::from_le_bytes([
                    wire[*cur],
                    wire[*cur + 1],
                    wire[*cur + 2],
                    wire[*cur + 3],
                ]) as usize;
                *cur += 4;
                lz_ensure!(*cur + n <= wire.len(), "Truncated Pivco ByteStream payload");
                let eb = EncodedBytes::from_bytes(&wire[*cur..*cur + n])?;
                *cur += n;
                Ok(Self::Pivco(Box::new(eb)))
            }
            _ => Err(lz_err!("Invalid ByteStream tag {tag}")),
        }
    }

    fn decode_range_with(
        &self,
        dec: &mut ByteDecoder,
        start: usize,
        end: usize,
        dst: &mut Vec<u8>,
    ) -> Result<()> {
        dst.clear();
        match self {
            Self::Raw(v) => {
                lz_ensure!(
                    start <= end && end <= v.len(),
                    "Raw ByteStream range {start}..{end} out of bounds for len {}",
                    v.len()
                );
                dst.extend_from_slice(&v[start..end]);
                Ok(())
            }
            Self::Pivco(enc) => {
                lz_ensure!(
                    start <= end && end <= enc.len(),
                    "Pivco ByteStream range {start}..{end} out of bounds for len {}",
                    enc.len()
                );
                if start == end {
                    return Ok(());
                }
                dst.resize(end - start, 0);
                enc.decode_range_into(start, end, dec, dst)
                    .map_err(crate::Error::from)
            }
        }
    }

    #[inline]
    fn get_byte(&self, idx: usize) -> Result<u8> {
        match self {
            Self::Raw(v) => v
                .get(idx)
                .copied()
                .ok_or_else(|| lz_err!("Raw ByteStream index {idx} out of bounds")),
            Self::Pivco(enc) => enc.get(idx).map_err(crate::Error::from),
        }
    }
}

/// Adaptive sequence length representation (`Fused` 1-stream joint codebook vs `Split` 2-stream).
#[derive(Clone, Debug, PartialEq, Eq)]
enum SeqLengths {
    Fused {
        /// Up to 254 `(ll, ml_minus_4)` pairs; indexed directly by `tok < 254`.
        codebook: Vec<(u8, u8)>,
        /// Padded 256-entry fast lookup table (`(ll as u16) | ((ml_m4 as u16) << 8)`).
        fast_lut: Box<[u16; 256]>,
        tok: ByteStream,
        /// Raw escape bytes (`tok == 254` -> `2B`, `tok == 255` -> `8B`).
        extra_tok: Vec<u8>,
    },
    Split {
        ll: ByteStream,
        ml: ByteStream,
        long_ll: Vec<(u32, u32)>,
        long_ml: Vec<(u32, u32)>,
    },
}

impl SeqLengths {
    fn wire_bytes(&self, has_et: bool) -> usize {
        match self {
            Self::Fused {
                codebook,
                tok,
                extra_tok,
                ..
            } => {
                2 + codebook.len() * 2
                    + tok.wire_bytes()
                    + if has_et { 4 + extra_tok.len() } else { 0 }
            }
            Self::Split {
                ll,
                ml,
                long_ll,
                long_ml,
            } => 1 + ll.wire_bytes() + ml.wire_bytes() + 8 + (long_ll.len() + long_ml.len()) * 8,
        }
    }

    fn has_extra_tok(&self) -> bool {
        matches!(self, Self::Fused { extra_tok, .. } if !extra_tok.is_empty())
    }
}

#[allow(clippy::struct_field_names)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RowCheckpoint {
    seq_base: u32,
    lit_base: u32,
    extra_of_base: u32,
    extra_tok_base: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GroupHeader {
    seq: u32,
    lit: u32,
    out: u32,
    extra_of: u32,
    extra_tok: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum IndexLayout {
    PureLiteralsFixed {
        row_len: u32,
        template: Vec<u8>,
        var_positions: Vec<u8>,
        var_runs: Vec<(u8, u8)>,
        raw_positions: Vec<u8>,
        raw_runs: Vec<(u8, u8)>,
        raw_var_bytes: Vec<u8>,
        head_detached: bool,
    },
    PureLiteralsVar {
        byte_checkpoints: Vec<u32>,
        row_lens: Vec<u8>,
        long_row_lens: Vec<(u32, u32)>,
    },
    PerRowCompact {
        checkpoints: Vec<RowCheckpoint>,
        row_meta: Vec<u8>,
        long_row_meta: Vec<(u32, u32, u32)>,
    },
    PerRowSplit {
        checkpoints: Vec<RowCheckpoint>,
        row_sc: Vec<u8>,
        row_lc: Vec<u8>,
        long_row_meta: Vec<(u32, u32, u32)>,
    },
    Grouped {
        group_rows: usize,
        groups: Vec<GroupHeader>,
        row_lens: ByteStream,
        long_row_lens: Vec<(u32, u32)>,
    },
}

fn build_var_runs(var_positions: &[u8]) -> Vec<(u8, u8)> {
    let mut runs: Vec<(u8, u8)> = Vec::new();
    for &p in var_positions {
        if let Some(last) = runs.last_mut()
            && last.0.saturating_add(last.1) == p
        {
            last.1 += 1;
            continue;
        }
        runs.push((p, 1));
    }
    runs
}

impl IndexLayout {
    fn wire_bytes(&self, has_eo: bool, has_et: bool) -> usize {
        let cp_stride_bytes = 8 + usize::from(has_eo) * 4 + usize::from(has_et) * 4;
        let grp_stride_bytes = 12 + usize::from(has_eo) * 4 + usize::from(has_et) * 4;
        match self {
            Self::PureLiteralsFixed {
                template,
                var_positions,
                raw_positions,
                raw_var_bytes,
                ..
            } => {
                if template.is_empty() {
                    5
                } else if raw_positions.is_empty() {
                    1 + 2 + 1 + template.len() + 2 + var_positions.len()
                } else {
                    1 + 2
                        + 1
                        + template.len()
                        + 2
                        + var_positions.len()
                        + 2
                        + raw_positions.len()
                        + 4
                        + raw_var_bytes.len()
                }
            }
            Self::PureLiteralsVar {
                byte_checkpoints,
                row_lens,
                long_row_lens,
            } => 1 + byte_checkpoints.len() * 4 + row_lens.len() + 4 + long_row_lens.len() * 8,
            Self::PerRowCompact {
                checkpoints,
                row_meta,
                long_row_meta,
            } => {
                1 + checkpoints.len() * cp_stride_bytes
                    + row_meta.len()
                    + 4
                    + long_row_meta.len() * 12
            }
            Self::PerRowSplit {
                checkpoints,
                row_sc,
                row_lc,
                long_row_meta,
            } => {
                1 + checkpoints.len() * cp_stride_bytes
                    + row_sc.len()
                    + row_lc.len()
                    + 4
                    + long_row_meta.len() * 12
            }
            Self::Grouped {
                groups,
                row_lens,
                long_row_lens,
                ..
            } => {
                1 + 8
                    + 4
                    + groups.len() * grp_stride_bytes
                    + row_lens.wire_bytes()
                    + 4
                    + long_row_lens.len() * 8
            }
        }
    }
}

/// 64-byte cache-line-aligned 16-way tag + 6th-byte disambiguated dictionary bucket.
#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct DictBucket16 {
    tags: [u8; 16],
    ext5: [u8; 16],
    pos: [u16; 16],
}

/// Pre-digested shared dictionary (`128 KiB` 16-way SIMD tag-filtered index).
#[derive(Clone)]
pub struct LzPivcoDict {
    bytes_padded: Vec<u8>,
    dict_len: usize,
    buckets: Box<[DictBucket16]>,
}

impl LzPivcoDict {
    const BUCKET_BITS: u32 = 11;
    const NUM_BUCKETS: usize = 1 << Self::BUCKET_BITS;

    /// Builds a pre-indexed [`LzPivcoDict`] from raw dictionary bytes (`<= 32,768` bytes).
    pub fn from_bytes(mut bytes: Vec<u8>) -> Result<Self> {
        let dict_len = bytes.len();
        lz_ensure!(
            dict_len <= DEFAULT_DICT_SIZE,
            "LzPivco dictionary length {dict_len} exceeds {DEFAULT_DICT_SIZE}"
        );
        bytes.resize(dict_len + WILDCOPY_SLACK, 0);
        if dict_len < HASH_MATCH_MIN {
            return Ok(Self {
                bytes_padded: bytes,
                dict_len,
                buckets: Vec::new().into_boxed_slice(),
            });
        }
        let mut buckets = vec![DictBucket16::default(); Self::NUM_BUCKETS].into_boxed_slice();
        let base_ptr = bytes.as_ptr();
        for pos in 0..=dict_len - HASH_MATCH_MIN {
            // SAFETY: `bytes` has length `dict_len + 64` (`pos + 8 <= dict_len + 59`).
            let cur8 = unsafe { read_u64_le_ptr(base_ptr.add(pos)) };
            let (_, b_idx, tag8) = hash5_from_u64(cur8);
            let b5 = if pos + 5 < dict_len {
                bytes[pos + 5]
            } else {
                0
            };
            let b = &mut buckets[b_idx];
            b.tags.copy_within(0..15, 1);
            b.ext5.copy_within(0..15, 1);
            b.pos.copy_within(0..15, 1);
            b.tags[0] = tag8;
            b.ext5[0] = b5;
            b.pos[0] = pos as u16;
        }
        Ok(Self {
            bytes_padded: bytes,
            dict_len,
            buckets,
        })
    }

    /// Trains and pre-indexes a shared dictionary up to `max_dict_bytes` from `rows`.
    pub fn train(rows: &[&[u8]], max_dict_bytes: usize) -> Result<Self> {
        Self::from_bytes(train_dictionary(rows, max_dict_bytes))
    }

    /// Raw dictionary bytes (excluding internal wild-copy tail padding).
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes_padded[..self.dict_len]
    }
}

// ============================================================================
// Multi-Gear Window Matchfinders (L1 Direct, L3 Dual-Hash 1.75M, L9 Chain + DP)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ShortEntry {
    epoch0: u16,
    epoch1: u16,
    pos0: u32,
    pos1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LongEntry {
    epoch: u16,
    tag16: u16,
    pos: u32,
}

struct WindowMatcher {
    /// 14-bit (`16,384`-entry) 2-way `5B` short hash table (`256 KiB` L2, fast epoch reset).
    short_tab: Vec<ShortEntry>,
    /// 15-bit (`32,768`-entry) `8B` long-range hash table (`256 KiB`, reaches `1.75 MiB`).
    long_tab: Vec<LongEntry>,
    /// Lazily initialized `64K` chain heads + `128K` ring prev pointers for `Optimal` (`L9`).
    chain_head_ep: Vec<u16>,
    chain_head_pos: Vec<u32>,
    chain_prev_ep: Vec<u16>,
    chain_prev_pos: Vec<u32>,
    epoch: u16,
}

impl WindowMatcher {
    const SHORT_BITS: u32 = 15;
    const SHORT_SIZE: usize = 1 << Self::SHORT_BITS;
    const LONG_BITS: u32 = 16;
    const LONG_SIZE: usize = 1 << Self::LONG_BITS;
    const CHAIN_HASH_BITS: u32 = 16;
    const CHAIN_HASH_SIZE: usize = 1 << Self::CHAIN_HASH_BITS;
    const CHAIN_RING_MASK: usize = (1 << 17) - 1; // 128 KiB window chain

    fn alloc_zeroed_vec<T: Copy>(len: usize) -> Vec<T> {
        let mut v = Vec::with_capacity(len);
        // SAFETY: `T` is a `#[repr(C)]` all-integer POD struct (`ShortEntry` / `LongEntry`)
        // for which the all-zero bit pattern is a valid value equal to `T::default()`.
        unsafe {
            std::ptr::write_bytes(v.as_mut_ptr(), 0, len);
            v.set_len(len);
        }
        v
    }

    fn new() -> Self {
        Self {
            short_tab: Vec::new(),
            long_tab: Vec::new(),
            chain_head_ep: Vec::new(),
            chain_head_pos: Vec::new(),
            chain_prev_ep: Vec::new(),
            chain_prev_pos: Vec::new(),
            epoch: 1,
        }
    }

    #[inline]
    fn reset_group(&mut self, use_long: bool, use_chain: bool) {
        if self.short_tab.is_empty() {
            self.short_tab = Self::alloc_zeroed_vec(Self::SHORT_SIZE);
        }
        if use_long && self.long_tab.is_empty() {
            self.long_tab = Self::alloc_zeroed_vec(Self::LONG_SIZE);
        }
        if use_chain && self.chain_head_ep.is_empty() {
            self.chain_head_ep = vec![0u16; Self::CHAIN_HASH_SIZE];
            self.chain_head_pos = vec![0u32; Self::CHAIN_HASH_SIZE];
            self.chain_prev_ep = vec![0u16; Self::CHAIN_RING_MASK + 1];
            self.chain_prev_pos = vec![0u32; Self::CHAIN_RING_MASK + 1];
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.short_tab.fill(ShortEntry::default());
            if !self.long_tab.is_empty() {
                self.long_tab.fill(LongEntry::default());
            }
            if !self.chain_head_ep.is_empty() {
                self.chain_head_ep.fill(0);
                self.chain_prev_ep.fill(0);
            }
            self.epoch = 1;
        }
    }

    #[inline(always)]
    fn insert_short(&mut self, h: usize, pos: usize) {
        let e = &mut self.short_tab[h];
        e.epoch1 = e.epoch0;
        e.pos1 = e.pos0;
        e.epoch0 = self.epoch;
        e.pos0 = pos as u32;
    }

    #[inline(always)]
    fn insert_long(&mut self, cur8: u64, pos: usize) {
        let (lh, tag16) = hash8_from_u64(cur8);
        self.long_tab[lh] = LongEntry {
            epoch: self.epoch,
            tag16,
            pos: pos as u32,
        };
    }

    #[inline(always)]
    fn insert_chain(&mut self, cur8: u64, pos: usize) {
        let ch = ((cur8 as u32).wrapping_mul(0x9E37_79B1) >> (32 - Self::CHAIN_HASH_BITS)) as usize;
        let slot = pos & Self::CHAIN_RING_MASK;
        self.chain_prev_ep[slot] = self.chain_head_ep[ch];
        self.chain_prev_pos[slot] = self.chain_head_pos[ch];
        self.chain_head_ep[ch] = self.epoch;
        self.chain_head_pos[ch] = pos as u32;
    }
}

#[derive(Clone, Copy, Default)]
struct OptNode {
    cost: u32,
    prev: u16,
    mlen: u16,
    v_off: u32,
    wire_off: u32,
    rep_idx: u8,
    lit_run: u16,
    rep: [u32; 3],
}

#[derive(Clone)]
pub(crate) struct PvlzCachedTree {
    pub(crate) tree: PivcoTree,
    pub(crate) lens: [u8; 256],
    pub(crate) wire_len: usize,
}

/// Reusable encoder workspace (analogous to `ZSTD_CCtx`).
pub struct LzPivcoEncoder {
    win: WindowMatcher,
    pub(crate) byte_enc: ByteEncoder,
    pub(crate) literals: Vec<u8>,
    pub(crate) raw_ll: Vec<u32>,
    pub(crate) raw_ml: Vec<u32>,
    /// `0..=2` for `rep[0..2]`, `3` for explicit offset stored at the same index in `raw_off`.
    pub(crate) raw_of_kind: Vec<u8>,
    pub(crate) raw_off: Vec<u32>,
    pub(crate) seq_of_buf: Vec<u8>,
    pub(crate) seq_tok_buf: Vec<u8>,
    pub(crate) ll_u8_buf: Vec<u8>,
    pub(crate) ml_u8_buf: Vec<u8>,
    pub(crate) group_buf: Vec<u8>,
    pub(crate) pair_counts: Vec<u32>,
    pub(crate) pair_to_tok: Vec<u8>,
    pub(crate) active_pairs: Vec<u16>,
    pub(crate) off_to_hot: Vec<u8>,
    opt_dp: Vec<OptNode>,
    opt_backtrack: Vec<(usize, CandidateMatch)>,
    pub(crate) stream_tmp: Vec<u8>,
    pub(crate) split_tmp: Vec<u8>,
    pub(crate) sub_literals: Vec<u8>,
    pub(crate) filter_buf: Vec<u8>,
    pub(crate) filt_cand_buf: Vec<u8>,
    pub(crate) filt_pilot_buf: Vec<u8>,
    pub(crate) raw_bits_buf: Vec<u8>,
    pub(crate) extra_len_buf: Vec<u8>,
    /// Cross-block `PivcoTree` repeat cache (`0 = lit`, `1 = tok`, `2 = of`) for `PVLZ`.
    pub(crate) pvlz_prev_trees: Box<[Option<PvlzCachedTree>; 3]>,
    /// Cross-block nibble `PivcoTree` repeat cache (`0 = ll_c`, `1 = ml_c`) for `PVLZ` `mode = 4`.
    pub(crate) pvlz_prev_nib_trees: Box<[Option<PvlzCachedTree>; 2]>,
    /// Reusable rollback snapshots (avoids per-block `23 KiB` heap `Box` alloc/free).
    pub(crate) saved_prev_trees: Box<[Option<PvlzCachedTree>; 3]>,
    pub(crate) saved_prev_nib: Box<[Option<PvlzCachedTree>; 2]>,
    pub(crate) iso_prev_trees: Box<[Option<PvlzCachedTree>; 3]>,
    pub(crate) iso_prev_nib: Box<[Option<PvlzCachedTree>; 2]>,
    pub(crate) pvlz_prev_was_litsub: bool,
    /// `128 KiB` L1D-resident rolling `u32` hash table (`32,768` entries) for `PVLZ` `Fast (L1)`.
    pub(crate) pvlz_l1_ht: Vec<u32>,
    /// `256 KiB` rolling 2-way `u32` `4B` short hash table (`32,768 x 2`) for `PVLZ` `Balanced (L3)`.
    pub(crate) pvlz_short_ht: Vec<u32>,
    /// Rolling `u32` long-range hash table (`65,536` 1-way for `L3`, `65,536 x 4` 4-way for `L9`).
    pub(crate) pvlz_long_ht: Vec<u32>,
    /// Zstd-9-style 16-way SIMD Tag Row-Hash (`32,768` rows × `16` slots = `524,288` entries) for `L9`.
    pub(crate) pvlz_row_tags: Vec<u8>,
    pub(crate) pvlz_row_head: Vec<u8>,
    pub(crate) pvlz_row_pos: Vec<u32>,
    pub(crate) ht_base: u32,
    /// Isolated scratch hash tables for `PVLZ` block pre-filter trials so continuous-window
    /// hash state (`pvlz_*_ht`, `ht_base`) is never contaminated across blocks.
    pub(crate) filt_l1_ht: Vec<u32>,
    pub(crate) filt_short_ht: Vec<u32>,
    pub(crate) filt_long_ht: Vec<u32>,
    pub(crate) filt_row_tags: Vec<u8>,
    pub(crate) filt_row_head: Vec<u8>,
    pub(crate) filt_row_pos: Vec<u32>,
    pub(crate) filt_ht_base: u32,
    pub(crate) pvlz_dp_rep2: Vec<u32>,
    pub(crate) pvlz_dp_rep3: Vec<u32>,
    pub(crate) pvlz_rapid_tok_wire: Vec<u8>,
    /// Lazily allocated `PVLZ-Ultra` (`mode = 14`) encoder state (`None` unless `Ultra` is used).
    pub(crate) ultra_enc: Option<Box<crate::ultra::UltraEncoderState>>,
}

impl Default for LzPivcoEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl LzPivcoEncoder {
    /// Creates a reusable [`LzPivcoEncoder`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            win: WindowMatcher::new(),
            byte_enc: ByteEncoder::with_capacity(MAX_BYTE_BLOCK_SIZE),
            literals: Vec::new(),
            raw_ll: Vec::new(),
            raw_ml: Vec::new(),
            raw_of_kind: Vec::new(),
            raw_off: Vec::new(),
            seq_of_buf: Vec::new(),
            seq_tok_buf: Vec::new(),
            ll_u8_buf: Vec::new(),
            ml_u8_buf: Vec::new(),
            group_buf: Vec::new(),
            pair_counts: vec![0u32; PAIR_TAB_SIZE],
            pair_to_tok: {
                let mut v = Vec::with_capacity(PAIR_TAB_SIZE);
                // SAFETY: `u8` has no invalid bit patterns; filling with `254` initializes all bytes.
                unsafe {
                    std::ptr::write_bytes(v.as_mut_ptr(), 254, PAIR_TAB_SIZE);
                    v.set_len(PAIR_TAB_SIZE);
                }
                v
            },
            active_pairs: Vec::with_capacity(512),
            off_to_hot: vec![0u8; 32_769],
            opt_dp: Vec::new(),
            opt_backtrack: Vec::new(),
            stream_tmp: Vec::new(),
            split_tmp: Vec::new(),
            sub_literals: Vec::new(),
            filter_buf: Vec::new(),
            filt_cand_buf: Vec::new(),
            filt_pilot_buf: Vec::new(),
            raw_bits_buf: Vec::new(),
            extra_len_buf: Vec::new(),
            pvlz_prev_trees: Box::new([None, None, None]),
            pvlz_prev_nib_trees: Box::new([None, None]),
            saved_prev_trees: Box::new([None, None, None]),
            saved_prev_nib: Box::new([None, None]),
            iso_prev_trees: Box::new([None, None, None]),
            iso_prev_nib: Box::new([None, None]),
            pvlz_prev_was_litsub: false,
            pvlz_l1_ht: Vec::new(),
            pvlz_short_ht: Vec::new(),
            pvlz_long_ht: Vec::new(),
            pvlz_row_tags: Vec::new(),
            pvlz_row_head: Vec::new(),
            pvlz_row_pos: Vec::new(),
            ht_base: 1,
            filt_l1_ht: Vec::new(),
            filt_short_ht: Vec::new(),
            filt_long_ht: Vec::new(),
            filt_row_tags: Vec::new(),
            filt_row_head: Vec::new(),
            filt_row_pos: Vec::new(),
            filt_ht_base: 1,
            pvlz_dp_rep2: Vec::new(),
            pvlz_dp_rep3: Vec::new(),
            pvlz_rapid_tok_wire: Vec::new(),
            ultra_enc: None,
        }
    }

    pub(crate) fn ultra_state_mut(&mut self) -> &mut crate::ultra::UltraEncoderState {
        self.ultra_enc
            .get_or_insert_with(|| Box::new(crate::ultra::UltraEncoderState::new()))
    }

    pub(crate) fn bump_pvlz_ht_base(&mut self, span_len: usize, level: LzPivcoLevel) -> u32 {
        match level {
            LzPivcoLevel::Warp | LzPivcoLevel::Hyper => {
                if self.pvlz_l1_ht.len() < 16_384 {
                    self.pvlz_l1_ht.resize(16_384, 0);
                }
            }
            LzPivcoLevel::Turbo | LzPivcoLevel::Rapid => {
                if self.pvlz_short_ht.len() < 131_072 {
                    self.pvlz_short_ht.resize(131_072, 0);
                }
            }
            LzPivcoLevel::Sprint | LzPivcoLevel::RapidOpt => {
                if self.pvlz_row_pos.len() < 1_048_576 {
                    self.pvlz_row_tags.resize(1_048_576, 0);
                    self.pvlz_row_head.resize(65_536, 0);
                    self.pvlz_row_pos.resize(1_048_576, 0);
                } else {
                    self.pvlz_row_tags[..1_048_576].fill(0);
                    self.pvlz_row_head[..65_536].fill(0);
                }
            }
            LzPivcoLevel::Fast => {
                if self.pvlz_l1_ht.len() < 65_536 {
                    self.pvlz_l1_ht.resize(65_536, 0);
                }
                if self.pvlz_long_ht.len() < 65_536 {
                    self.pvlz_long_ht.resize(65_536, 0);
                }
                if self.pvlz_row_tags.len() < 98_304 {
                    self.pvlz_row_tags.resize(98_304, 0);
                }
            }
            LzPivcoLevel::Balanced => {
                if self.pvlz_short_ht.len() < 131_072 {
                    self.pvlz_short_ht.resize(131_072, 0);
                }
                if self.pvlz_long_ht.len() < 131_072 {
                    self.pvlz_long_ht.resize(131_072, 0);
                }
                if self.pvlz_row_tags.len() < 262_144 {
                    self.pvlz_row_tags.resize(262_144, 0);
                }
            }
            LzPivcoLevel::High | LzPivcoLevel::Optimal | LzPivcoLevel::Ultra => {
                if self.pvlz_l1_ht.len() < 32_768 {
                    self.pvlz_l1_ht.resize(32_768, 0);
                }
                if self.pvlz_short_ht.len() < 131_073 {
                    self.pvlz_short_ht.resize(131_073, 0);
                }
                if self.pvlz_long_ht.len() < 262_144 {
                    self.pvlz_long_ht.resize(262_144, 0);
                }
                if self.pvlz_row_pos.len() < 1_048_576 {
                    self.pvlz_row_tags.resize(1_048_576, 0);
                    self.pvlz_row_head.resize(65_536, 0);
                    self.pvlz_row_pos.resize(1_048_576, 0);
                } else {
                    let tags_n = if matches!(level, LzPivcoLevel::High) {
                        524_288
                    } else {
                        1_048_576
                    };
                    self.pvlz_row_tags[..tags_n].fill(0);
                    self.pvlz_row_head[..32_768].fill(0);
                }
            }
        }
        let add = (span_len as u32).saturating_add(8);
        if let Some(next) = self.ht_base.checked_add(add) {
            let base = self.ht_base;
            self.ht_base = next;
            base
        } else {
            self.pvlz_l1_ht.fill(0);
            self.pvlz_short_ht.fill(0);
            self.pvlz_long_ht.fill(0);
            self.pvlz_row_tags.fill(0);
            self.pvlz_row_pos.fill(0);
            self.ht_base = add.saturating_add(1);
            1
        }
    }

    fn clear_raw(&mut self) {
        self.literals.clear();
        self.raw_ll.clear();
        self.raw_ml.clear();
        self.raw_of_kind.clear();
        self.raw_off.clear();
    }
}

struct RawSeqSink<'a> {
    literals: &'a mut Vec<u8>,
    raw_ll: &'a mut Vec<u32>,
    raw_ml: &'a mut Vec<u32>,
    raw_of_kind: &'a mut Vec<u8>,
    raw_off: &'a mut Vec<u32>,
    has_win_match: bool,
}

impl RawSeqSink<'_> {
    #[inline(always)]
    fn push_seq(&mut self, lit_slice: &[u8], m: CandidateMatch, rep: &mut [usize; 3]) {
        self.literals.extend_from_slice(lit_slice);
        self.raw_ll.push(lit_slice.len() as u32);
        self.raw_ml.push((m.len - MIN_MATCH) as u32);
        match m.rep_idx {
            Some(0) => {
                self.raw_of_kind.push(0);
                self.raw_off.push(0);
            }
            Some(1) => {
                rep.swap(0, 1);
                self.raw_of_kind.push(1);
                self.raw_off.push(0);
            }
            Some(2) => {
                let r = rep[2];
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = r;
                self.raw_of_kind.push(2);
                self.raw_off.push(0);
            }
            _ => {
                rep[2] = rep[1];
                rep[1] = rep[0];
                rep[0] = m.v_offset;
                self.raw_of_kind.push(3);
                self.raw_off.push(m.wire_offset as u32);
            }
        }
    }
}

/// Compressed string/binary column combining v8 3-stream LZ77 + dictionary + PIVCO SIMD streams,
/// column-wide LCP + fixed-width Template Projection, and an `OP-PHA` wavelet-spine pushdown index.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug)]
pub struct LzPivcoColumn {
    col_id: u64,
    num_rows: usize,
    total_bytes: usize,
    num_seqs: usize,
    total_lits: usize,
    dict_only: bool,
    has_win_match: bool,
    all_rows_gt_lcp: bool,
    common_prefix: Vec<u8>,
    lcp_padded: Vec<u8>,
    head_post_lcp: Option<Box<EncodedBytes>>,
    dict_padded: Vec<u8>,
    dict_len: usize,
    literals: ByteStream,
    lengths: SeqLengths,
    seq_of: ByteStream,
    /// Padded 96-entry LUT of learned exact hot offsets (`codes 3..=98`).
    hot_offsets: Box<[u32; MAX_HOT_OFFSETS]>,
    num_hot_offsets: usize,
    hot_u16: bool,
    extra_of: Vec<u8>,
    index: IndexLayout,
}

impl PartialEq for LzPivcoColumn {
    fn eq(&self, other: &Self) -> bool {
        self.num_rows == other.num_rows
            && self.total_bytes == other.total_bytes
            && self.num_seqs == other.num_seqs
            && self.total_lits == other.total_lits
            && self.dict_only == other.dict_only
            && self.has_win_match == other.has_win_match
            && self.all_rows_gt_lcp == other.all_rows_gt_lcp
            && self.common_prefix == other.common_prefix
            && self.head_post_lcp == other.head_post_lcp
            && self.dict() == other.dict()
            && self.literals == other.literals
            && self.lengths == other.lengths
            && self.seq_of == other.seq_of
            && self.hot_offsets[..self.num_hot_offsets]
                == other.hot_offsets[..other.num_hot_offsets]
            && self.extra_of == other.extra_of
            && self.index == other.index
    }
}

impl Eq for LzPivcoColumn {}

/// Reusable scratch buffers and group cache for [`LzPivcoColumn`] and [`crate::decompress_bytes_into`].
#[derive(Default)]
pub struct LzPivcoDecoder {
    pub(crate) lit_buf: Vec<u8>,
    pub(crate) tok_buf: Vec<u8>,
    pub(crate) ll_buf: Vec<u8>,
    pub(crate) ml_buf: Vec<u8>,
    pub(crate) of_buf: Vec<u8>,
    pub(crate) rlens_buf: Vec<u8>,
    pub(crate) group_scratch: Vec<u8>,
    pub(crate) filter_scratch: Vec<u8>,
    pub(crate) row_probe_buf: Vec<u8>,
    pub(crate) cand_rows_buf: Vec<usize>,
    pub(crate) lit_blk_done: Vec<bool>,
    pub(crate) of_blk_done: Vec<bool>,
    pub(crate) tok_blk_done: Vec<bool>,
    pub(crate) ml_blk_done: Vec<bool>,
    pub(crate) rlens_blk_done: Vec<bool>,
    pub(crate) grp_rlens_buf: Vec<u8>,
    pub(crate) cached_rlens_col: u64,
    pub(crate) cached_rlens_group: usize,
    pub(crate) cached_col_id: u64,
    pub(crate) cached_group: usize,
    pub(crate) cached_group_len: usize,
    pub(crate) pvlz_prev_trees: Box<[Option<PivcoTree>; 3]>,
    pub(crate) pvlz_prev_nib_trees: Box<[Option<PivcoTree>; 2]>,
    pub(crate) pvlz_iso_trees: Box<[Option<PivcoTree>; 3]>,
    pub(crate) pvlz_iso_nib_trees: Box<[Option<PivcoTree>; 2]>,
    pub(crate) byte_dec: ByteDecoder,
    /// Lazily allocated `PVLZ-Ultra` (`mode = 14`) decoder state (`None` unless `Ultra` is decoded).
    pub(crate) ultra_dec: Option<Box<crate::ultra::UltraDecoderState>>,
}

impl LzPivcoDecoder {
    /// Creates an empty reusable decoder workspace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn prepare_lazy_stream(
        stream: &ByteStream,
        total_len: usize,
        blk_done: &mut Vec<bool>,
        buf: &mut Vec<u8>,
    ) {
        let needed = total_len + WILDCOPY_SLACK;
        if buf.len() < needed {
            buf.resize(needed, 0);
        }
        let n_blocks = match stream {
            ByteStream::Raw(_) => usize::from(total_len > 0),
            ByteStream::Pivco(enc) => enc.num_blocks(),
        };
        blk_done.clear();
        blk_done.resize(n_blocks, false);
    }

    fn ensure_stream_range_decoded(
        dec: &mut ByteDecoder,
        stream: &ByteStream,
        total_len: usize,
        start: usize,
        end: usize,
        blk_done: &mut [bool],
        buf: &mut [u8],
    ) -> Result<()> {
        if start >= end || total_len == 0 {
            return Ok(());
        }
        match stream {
            ByteStream::Raw(v) => {
                lz_ensure_eq!(v.len(), total_len, "Raw stream length mismatch");
                if !blk_done[0] {
                    buf[..total_len].copy_from_slice(v);
                    blk_done[0] = true;
                }
                Ok(())
            }
            ByteStream::Pivco(enc) => {
                let bs = enc.block_size();
                let b0 = start / bs;
                let b1 = (end - 1) / bs;
                lz_ensure!(
                    b1 < enc.num_blocks(),
                    "Lazy PIVCO block index out of bounds"
                );
                for (b, done) in blk_done.iter_mut().enumerate().take(b1 + 1).skip(b0) {
                    if !*done {
                        let b_start = b * bs;
                        let b_len = (total_len - b_start).min(bs);
                        let view = enc.as_view();
                        let wire = view.block_payload(b);
                        if view.block_is_raw(b) {
                            lz_ensure!(wire.len() >= b_len, "Raw PIVCO block length mismatch");
                            buf[b_start..b_start + b_len].copy_from_slice(&wire[..b_len]);
                        } else {
                            dec.decode_block(
                                enc.tree(),
                                wire,
                                b_len,
                                &mut buf[b_start..b_start + b_len],
                            )?;
                        }
                        *done = true;
                    }
                }
                Ok(())
            }
        }
    }

    fn decode_stream_padded(
        dec: &mut ByteDecoder,
        stream: &ByteStream,
        len: usize,
        buf: &mut Vec<u8>,
    ) -> Result<()> {
        let needed = len + WILDCOPY_SLACK;
        if buf.len() < needed {
            buf.resize(needed, 0);
        }
        if len == 0 {
            return Ok(());
        }
        match stream {
            ByteStream::Raw(v) => {
                lz_ensure_eq!(v.len(), len, "Raw stream length mismatch");
                buf[..len].copy_from_slice(v);
                Ok(())
            }
            ByteStream::Pivco(enc) => {
                for b in 0..enc.num_blocks() {
                    let b_start = b * enc.block_size();
                    let b_len = (len - b_start).min(enc.block_size());
                    let view = enc.as_view();
                    let wire = view.block_payload(b);
                    if view.block_is_raw(b) {
                        lz_ensure!(wire.len() >= b_len, "Raw PIVCO block length mismatch");
                        buf[b_start..b_start + b_len].copy_from_slice(&wire[..b_len]);
                    } else {
                        dec.decode_block(
                            enc.tree(),
                            wire,
                            b_len,
                            &mut buf[b_start..b_start + b_len],
                        )?;
                    }
                }
                Ok(())
            }
        }
    }
}

// ============================================================================
// Offset & Token Branchless Primitives + Post-Parse Sequence Packing
// ============================================================================

#[inline(always)]
const fn of_extra_bytes(code: u8) -> usize {
    ((code >= OF_NEAR_BASE) as usize) + ((code >= OF_MED_BASE) as usize) + ((code == 255) as usize)
}

#[inline(always)]
const fn tok_extra_bytes(tok: u8) -> usize {
    if tok < 254 {
        0
    } else if tok == 254 {
        2
    } else {
        8
    }
}

#[inline]
fn sum_of_extra_bytes(codes: &[u8]) -> usize {
    let mut sum = 0usize;
    for &c in codes {
        sum += of_extra_bytes(c);
    }
    sum
}

#[inline]
fn sum_tok_extra_bytes(toks: &[u8]) -> usize {
    let mut sum = 0usize;
    for &t in toks {
        sum += tok_extra_bytes(t);
    }
    sum
}

#[inline(always)]
fn read_extra_offset(
    code: u8,
    hot_offsets: &[u32; MAX_HOT_OFFSETS],
    extra_of: &[u8],
    eo_pos: &mut usize,
) -> Result<usize> {
    if code < OF_NEAR_BASE {
        Ok(hot_offsets[usize::from(code - 3)] as usize)
    } else if code < OF_MED_BASE {
        let p = *eo_pos;
        lz_ensure!(p < extra_of.len(), "Truncated near extra_of");
        *eo_pos = p + 1;
        Ok(((usize::from(code - OF_NEAR_BASE) << 8) | usize::from(extra_of[p])) + 1)
    } else if code < 255 {
        let p = *eo_pos;
        lz_ensure!(p + 2 <= extra_of.len(), "Truncated medium extra_of");
        *eo_pos = p + 2;
        let lo16 = u16::from_le_bytes([extra_of[p], extra_of[p + 1]]);
        Ok(((usize::from(code - OF_MED_BASE) << 16) | usize::from(lo16)) + 1)
    } else {
        let p = *eo_pos;
        lz_ensure!(p + 3 <= extra_of.len(), "Truncated far extra_of");
        *eo_pos = p + 3;
        let v = u32::from(extra_of[p])
            | (u32::from(extra_of[p + 1]) << 8)
            | (u32::from(extra_of[p + 2]) << 16);
        Ok((v as usize) + 1)
    }
}

#[inline(always)]
fn resolve_window_offset_v5(
    rep: &mut [usize; 3],
    code: u8,
    hot_offsets: &[u32; MAX_HOT_OFFSETS],
    extra_of: &[u8],
    eo_pos: &mut usize,
) -> Result<usize> {
    match code {
        0 => Ok(rep[0]),
        1 => {
            rep.swap(0, 1);
            Ok(rep[0])
        }
        2 => {
            let r = rep[2];
            rep[2] = rep[1];
            rep[1] = rep[0];
            rep[0] = r;
            Ok(r)
        }
        c => {
            let off = read_extra_offset(c, hot_offsets, extra_of, eo_pos)?;
            rep[2] = rep[1];
            rep[1] = rep[0];
            rep[0] = off;
            Ok(off)
        }
    }
}

#[inline(always)]
fn resolve_dict_only_rel_v5(
    rep: &mut [usize; 3],
    cur_pos: usize,
    code: u8,
    hot_offsets: &[u32; MAX_HOT_OFFSETS],
    extra_of: &[u8],
    eo_pos: &mut usize,
) -> Result<usize> {
    match code {
        0 => rep[0]
            .checked_sub(cur_pos)
            .ok_or_else(|| lz_err!("Invalid dict_only rep0 offset")),
        1 => {
            rep.swap(0, 1);
            rep[0]
                .checked_sub(cur_pos)
                .ok_or_else(|| lz_err!("Invalid dict_only rep1 offset"))
        }
        2 => {
            let r = rep[2];
            rep[2] = rep[1];
            rep[1] = rep[0];
            rep[0] = r;
            r.checked_sub(cur_pos)
                .ok_or_else(|| lz_err!("Invalid dict_only rep2 offset"))
        }
        c => {
            let dict_rel = read_extra_offset(c, hot_offsets, extra_of, eo_pos)?;
            rep[2] = rep[1];
            rep[1] = rep[0];
            rep[0] = cur_pos + dict_rel;
            Ok(dict_rel)
        }
    }
}

#[inline(always)]
fn decode_fused_len(
    tok: u8,
    fast_lut: &[u16; 256],
    extra_tok: &[u8],
    et_pos: &mut usize,
) -> Result<(usize, usize)> {
    match tok.cmp(&254) {
        core::cmp::Ordering::Less => {
            let packed = fast_lut[usize::from(tok)];
            Ok((
                usize::from(packed & 0xFF),
                MIN_MATCH + usize::from(packed >> 8),
            ))
        }
        core::cmp::Ordering::Equal => {
            let p = *et_pos;
            lz_ensure!(p + 2 <= extra_tok.len(), "Truncated u8 extra_tok");
            *et_pos = p + 2;
            Ok((
                usize::from(extra_tok[p]),
                MIN_MATCH + usize::from(extra_tok[p + 1]),
            ))
        }
        core::cmp::Ordering::Greater => {
            let p = *et_pos;
            lz_ensure!(p + 8 <= extra_tok.len(), "Truncated u32 extra_tok");
            *et_pos = p + 8;
            let ll = u32::from_le_bytes([
                extra_tok[p],
                extra_tok[p + 1],
                extra_tok[p + 2],
                extra_tok[p + 3],
            ]) as usize;
            let ml = u32::from_le_bytes([
                extra_tok[p + 4],
                extra_tok[p + 5],
                extra_tok[p + 6],
                extra_tok[p + 7],
            ]) as usize;
            Ok((ll, MIN_MATCH + ml))
        }
    }
}

/// Builds self-financing `hot_offsets` (`<= 96` entries) and packs `raw_of_kind` + `raw_off` into
/// `seq_of_buf` + `extra_of` using a 1-cycle L1 table (`off_to_hot`) for all near/dict offsets!
fn pack_offsets_v5(
    raw_of_kind: &[u8],
    raw_off: &[u32],
    off_to_hot: &mut [u8],
    seq_of_buf: &mut Vec<u8>,
    extra_of: &mut Vec<u8>,
) -> (Box<[u32; MAX_HOT_OFFSETS]>, usize, bool) {
    const HT_BITS: u32 = 10;
    const HT_SIZE: usize = 1 << HT_BITS;
    const HT_MASK: usize = HT_SIZE - 1;

    let n = raw_of_kind.len();
    seq_of_buf.clear();
    seq_of_buf.reserve(n);
    extra_of.clear();

    let mut hot = Box::new([0u32; MAX_HOT_OFFSETS]);
    if n == 0 {
        return (hot, 0, true);
    }

    let mut ht_keys = [0u32; HT_SIZE];
    let mut ht_cnts = [0u32; HT_SIZE];
    let sample_step = (n / 8_192).max(1);

    let mut s_idx = 0usize;
    while s_idx < n {
        if raw_of_kind[s_idx] >= 3 {
            let off = raw_off[s_idx];
            let mut slot = ((off.wrapping_mul(0x9E37_79B1)) >> (32 - HT_BITS)) as usize;
            for _ in 0..6 {
                let k = ht_keys[slot];
                if k == 0 {
                    ht_keys[slot] = off;
                    ht_cnts[slot] = sample_step as u32;
                    break;
                } else if k == off {
                    ht_cnts[slot] += sample_step as u32;
                    break;
                }
                slot = (slot + 1) & HT_MASK;
            }
        }
        s_idx += sample_step;
    }

    let min_hot_savings = ((n as u32) / 512).max(6);
    let mut cands: Vec<(u32, u32)> = Vec::with_capacity(128);
    for slot in 0..HT_SIZE {
        let off = ht_keys[slot];
        if off == 0 {
            continue;
        }
        let cnt = ht_cnts[slot];
        let byte_savings = if off <= 32_768 {
            cnt
        } else if off <= (MAX_MED_OFFSET as u32) {
            cnt * 2
        } else {
            cnt * 3
        };
        if byte_savings >= min_hot_savings {
            cands.push((byte_savings, off));
        }
    }
    cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let num_hot = cands.len().min(MAX_HOT_OFFSETS);
    let mut hot_u16 = true;
    let mut has_far_hot = false;

    ht_keys.fill(0);
    for (idx, &(_, off)) in cands.iter().take(num_hot).enumerate() {
        hot[idx] = off;
        if off > u32::from(u16::MAX) {
            hot_u16 = false;
        }
        let code = (3 + idx) as u8;
        if (off as usize) <= 32_768 {
            off_to_hot[off as usize] = code;
        } else {
            has_far_hot = true;
            let mut slot = ((off.wrapping_mul(0x9E37_79B1)) >> (32 - HT_BITS)) as usize;
            loop {
                if ht_keys[slot] == 0 {
                    ht_keys[slot] = off;
                    ht_cnts[slot] = u32::from(code);
                    break;
                }
                slot = (slot + 1) & HT_MASK;
            }
        }
    }

    for i in 0..n {
        let kind = raw_of_kind[i];
        if kind < 3 {
            seq_of_buf.push(kind);
            continue;
        }
        let off = raw_off[i];
        if off <= 32_768 {
            let hc = off_to_hot[off as usize];
            if hc != 0 {
                seq_of_buf.push(hc);
            } else {
                let enc = off - 1;
                seq_of_buf.push(OF_NEAR_BASE + ((enc >> 8) as u8));
                extra_of.push((enc & 0xFF) as u8);
            }
        } else {
            let mut hot_code = 0u8;
            if has_far_hot {
                let mut slot = ((off.wrapping_mul(0x9E37_79B1)) >> (32 - HT_BITS)) as usize;
                loop {
                    let k = ht_keys[slot];
                    if k == off {
                        hot_code = ht_cnts[slot] as u8;
                        break;
                    } else if k == 0 {
                        break;
                    }
                    slot = (slot + 1) & HT_MASK;
                }
            }
            if hot_code != 0 {
                seq_of_buf.push(hot_code);
            } else if off <= (MAX_MED_OFFSET as u32) {
                let enc = off - 1;
                seq_of_buf.push(OF_MED_BASE + ((enc >> 16) as u8));
                extra_of.extend_from_slice(&(enc as u16).to_le_bytes());
            } else {
                let enc = off - 1;
                seq_of_buf.push(255);
                extra_of.extend_from_slice(&[enc as u8, (enc >> 8) as u8, (enc >> 16) as u8]);
            }
        }
    }

    for &(_, off) in cands.iter().take(num_hot) {
        if (off as usize) <= 32_768 {
            off_to_hot[off as usize] = 0;
        }
    }

    (hot, num_hot, hot_u16)
}

pub(crate) fn approx_entropy_bytes(counts: &[u32; 256], total: usize) -> usize {
    if total == 0 {
        return 0;
    }
    let tot_lg = i64::from((total as u64).ilog2());
    let mut bits_acc = 0u64;
    let mut distinct = 0usize;
    for &c in counts {
        if c > 0 {
            distinct += 1;
            let c_lg = i64::from(u64::from(c).ilog2());
            let b = (tot_lg - c_lg).clamp(1, 12) as u64;
            bits_acc += u64::from(c) * b;
        }
    }
    if distinct <= 1 {
        24
    } else {
        24 + distinct * 2 + (bits_acc as usize).div_ceil(8)
    }
}

/// Automatically selects and encodes either `SeqLengths::Fused` (1 PIVCO stream) or
/// `SeqLengths::Split` (2 PIVCO streams) based on empirical bit-cost on `raw_ll` & `raw_ml`.
fn build_seq_lengths_v5(enc: &mut LzPivcoEncoder, seq_bopts: ByteOptions) -> Result<SeqLengths> {
    let n = enc.raw_ll.len();
    if n == 0 {
        return Ok(SeqLengths::Fused {
            codebook: Vec::new(),
            fast_lut: Box::new([0u16; 256]),
            tok: ByteStream::Raw(Vec::new()),
            extra_tok: Vec::new(),
        });
    }

    let mut ll_hist = [0u32; 256];
    let mut ml_hist = [0u32; 256];
    let mut split_long_cnt = 0usize;
    let mut giant_esc_cnt = 0usize;

    for &key in &enc.active_pairs {
        enc.pair_counts[usize::from(key)] = 0;
        enc.pair_to_tok[usize::from(key)] = 254;
    }
    enc.active_pairs.clear();

    for i in 0..n {
        let ll = enc.raw_ll[i];
        let ml = enc.raw_ml[i];
        ll_hist[ll.min(255) as usize] += 1;
        ml_hist[ml.min(255) as usize] += 1;
        if ll >= 255 {
            split_long_cnt += 1;
        }
        if ml >= 255 {
            split_long_cnt += 1;
        }
        if ll >= 255 || ml >= 255 {
            giant_esc_cnt += 1;
        } else if (ll as usize) < PAIR_LL_LIM && (ml as usize) < PAIR_ML_LIM {
            let key = (((ll as usize) << 8) | (ml as usize)) as u16;
            if enc.pair_counts[usize::from(key)] == 0 {
                enc.active_pairs.push(key);
            }
            enc.pair_counts[usize::from(key)] += 1;
        }
    }

    // Rank candidate `(ll, ml)` pairs by frequency.
    let mut ranked: Vec<(u32, u16)> = enc
        .active_pairs
        .iter()
        .map(|&k| (enc.pair_counts[usize::from(k)], k))
        .filter(|&(c, _)| c >= 2 || n < 256)
        .collect();
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let cb_len = ranked.len().min(254);

    let mut tok_hist = [0u32; 256];
    let mut covered = 0usize;
    for (idx, &(cnt, _)) in ranked.iter().take(cb_len).enumerate() {
        tok_hist[idx] = cnt;
        covered += cnt as usize;
    }
    let small_esc_cnt = n.saturating_sub(covered + giant_esc_cnt);
    tok_hist[254] = small_esc_cnt as u32;
    tok_hist[255] = giant_esc_cnt as u32;

    let est_fused =
        2 + cb_len * 2 + approx_entropy_bytes(&tok_hist, n) + small_esc_cnt * 2 + giant_esc_cnt * 8;
    let est_split =
        approx_entropy_bytes(&ll_hist, n) + approx_entropy_bytes(&ml_hist, n) + split_long_cnt * 8;

    // Prefer `Fused` whenever it is smaller or within 1.5% + 64B (saves an entire PIVCO stream!).
    if est_fused <= est_split + (est_split / 64) + 64 {
        let mut codebook = Vec::with_capacity(cb_len);
        let mut fast_lut = Box::new([0u16; 256]);
        for (idx, &(_, key)) in ranked.iter().take(cb_len).enumerate() {
            let ll_b = (key >> 8) as u8;
            let ml_b = (key & 0xFF) as u8;
            codebook.push((ll_b, ml_b));
            fast_lut[idx] = u16::from(ll_b) | (u16::from(ml_b) << 8);
            enc.pair_to_tok[usize::from(key)] = idx as u8;
        }

        enc.seq_tok_buf.clear();
        enc.seq_tok_buf.reserve(n);
        let mut extra_tok = Vec::with_capacity(small_esc_cnt * 2 + giant_esc_cnt * 8);

        for i in 0..n {
            let ll = enc.raw_ll[i];
            let ml = enc.raw_ml[i];
            if ll >= 255 || ml >= 255 {
                enc.seq_tok_buf.push(255);
                extra_tok.extend_from_slice(&ll.to_le_bytes());
                extra_tok.extend_from_slice(&ml.to_le_bytes());
            } else if (ll as usize) < PAIR_LL_LIM {
                let key = ((ll as usize) << 8) | (ml as usize);
                let code = enc.pair_to_tok[key];
                enc.seq_tok_buf.push(code);
                if code == 254 {
                    extra_tok.push(ll as u8);
                    extra_tok.push(ml as u8);
                }
            } else {
                enc.seq_tok_buf.push(254);
                extra_tok.push(ll as u8);
                extra_tok.push(ml as u8);
            }
        }

        for &(_, key) in ranked.iter().take(cb_len) {
            enc.pair_to_tok[usize::from(key)] = 254;
        }

        let tok = ByteStream::encode_adaptive(&enc.seq_tok_buf, seq_bopts, 2, &mut enc.byte_enc)?;
        Ok(SeqLengths::Fused {
            codebook,
            fast_lut,
            tok,
            extra_tok,
        })
    } else {
        enc.ll_u8_buf.clear();
        enc.ml_u8_buf.clear();
        enc.ll_u8_buf.reserve(n);
        enc.ml_u8_buf.reserve(n);
        let mut long_ll = Vec::new();
        let mut long_ml = Vec::new();
        for i in 0..n {
            let ll = enc.raw_ll[i];
            let ml = enc.raw_ml[i];
            if ll >= 255 {
                enc.ll_u8_buf.push(255);
                long_ll.push((i as u32, ll));
            } else {
                enc.ll_u8_buf.push(ll as u8);
            }
            if ml >= 255 {
                enc.ml_u8_buf.push(255);
                long_ml.push((i as u32, ml));
            } else {
                enc.ml_u8_buf.push(ml as u8);
            }
        }
        let ll = ByteStream::encode_adaptive(&enc.ll_u8_buf, seq_bopts, 2, &mut enc.byte_enc)?;
        let ml = ByteStream::encode_adaptive(&enc.ml_u8_buf, seq_bopts, 2, &mut enc.byte_enc)?;
        Ok(SeqLengths::Split {
            ll,
            ml,
            long_ll,
            long_ml,
        })
    }
}

// ============================================================================
// Branchless SWAR Prefix Sums & Coalesced Memory Primitives
// ============================================================================

static PREFIX_MASK_64: [u8; 64] = {
    let mut m = [0u8; 64];
    let mut i = 0;
    while i < 32 {
        m[i] = 0xFF;
        i += 1;
    }
    m
};

#[inline]
fn has_ff_u64(w: u64) -> u64 {
    const M7F: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    const M01: u64 = 0x0101_0101_0101_0101;
    const M80: u64 = 0x8080_8080_8080_8080;
    ((w & M7F).wrapping_add(M01)) & w & M80
}

#[inline]
fn sum_u8_prefix_32<F>(
    slice: &[u8],
    base_idx: usize,
    rem: usize,
    mut overflow_fn: F,
) -> Result<usize>
where
    F: FnMut(u32) -> Result<usize>,
{
    const M_LO: u64 = 0x00FF_00FF_00FF_00FF;
    if rem == 0 {
        return Ok(0);
    }
    let mut acc = 0usize;
    let mut pos = 0usize;

    while pos + 32 <= rem {
        let s_ptr = unsafe { slice.as_ptr().add(pos) };
        let (w0, w1, w2, w3) = unsafe {
            (
                read_u64_le_ptr(s_ptr),
                read_u64_le_ptr(s_ptr.add(8)),
                read_u64_le_ptr(s_ptr.add(16)),
                read_u64_le_ptr(s_ptr.add(24)),
            )
        };
        if (has_ff_u64(w0) | has_ff_u64(w1) | has_ff_u64(w2) | has_ff_u64(w3)) == 0 {
            let p0 = (w0 & M_LO) + ((w0 >> 8) & M_LO);
            let p1 = (w1 & M_LO) + ((w1 >> 8) & M_LO);
            let p2 = (w2 & M_LO) + ((w2 >> 8) & M_LO);
            let p3 = (w3 & M_LO) + ((w3 >> 8) & M_LO);
            let sum16 = p0 + p1 + p2 + p3;
            acc += ((sum16.wrapping_mul(0x0001_0001_0001_0001)) >> 48) as usize;
            pos += 32;
        } else {
            break;
        }
    }

    let tail_rem = rem - pos;
    if tail_rem > 0 && slice.len() >= pos + 32 {
        let mask_ptr = unsafe { PREFIX_MASK_64.as_ptr().add(32 - tail_rem) };
        let s_ptr = unsafe { slice.as_ptr().add(pos) };
        let (w0, w1, w2, w3) = unsafe {
            (
                read_u64_le_ptr(s_ptr) & read_u64_le_ptr(mask_ptr),
                read_u64_le_ptr(s_ptr.add(8)) & read_u64_le_ptr(mask_ptr.add(8)),
                read_u64_le_ptr(s_ptr.add(16)) & read_u64_le_ptr(mask_ptr.add(16)),
                read_u64_le_ptr(s_ptr.add(24)) & read_u64_le_ptr(mask_ptr.add(24)),
            )
        };
        if (has_ff_u64(w0) | has_ff_u64(w1) | has_ff_u64(w2) | has_ff_u64(w3)) == 0 {
            let p0 = (w0 & M_LO) + ((w0 >> 8) & M_LO);
            let p1 = (w1 & M_LO) + ((w1 >> 8) & M_LO);
            let p2 = (w2 & M_LO) + ((w2 >> 8) & M_LO);
            let p3 = (w3 & M_LO) + ((w3 >> 8) & M_LO);
            let sum16 = p0 + p1 + p2 + p3;
            return Ok(acc + (((sum16.wrapping_mul(0x0001_0001_0001_0001)) >> 48) as usize));
        }
    }

    for i in pos..rem {
        let b = slice[i];
        acc += if b == 0xFF {
            overflow_fn((base_idx + i) as u32)?
        } else {
            usize::from(b)
        };
    }
    Ok(acc)
}

#[inline]
fn sum_compact_meta_32(
    slice: &[u8],
    base_row: usize,
    rem: usize,
    long_row_meta: &[(u32, u32, u32)],
) -> Result<(usize, usize)> {
    const M07: u64 = 0x0707_0707_0707_0707;
    const M1F: u64 = 0x1F1F_1F1F_1F1F_1F1F;
    const M_LO16: u64 = 0x00FF_00FF_00FF_00FF;
    if rem == 0 {
        return Ok((0, 0));
    }
    if rem <= 32 && slice.len() >= 32 {
        let mask_ptr = unsafe { PREFIX_MASK_64.as_ptr().add(32 - rem) };
        let s_ptr = slice.as_ptr();
        let (w0, w1, w2, w3) = unsafe {
            (
                read_u64_le_ptr(s_ptr) & read_u64_le_ptr(mask_ptr),
                read_u64_le_ptr(s_ptr.add(8)) & read_u64_le_ptr(mask_ptr.add(8)),
                read_u64_le_ptr(s_ptr.add(16)) & read_u64_le_ptr(mask_ptr.add(16)),
                read_u64_le_ptr(s_ptr.add(24)) & read_u64_le_ptr(mask_ptr.add(24)),
            )
        };
        if (has_ff_u64(w0) | has_ff_u64(w1) | has_ff_u64(w2) | has_ff_u64(w3)) == 0 {
            let sc4 = ((w0 >> 5) & M07) + ((w1 >> 5) & M07) + ((w2 >> 5) & M07) + ((w3 >> 5) & M07);
            let s_sum = (sc4.wrapping_mul(0x0101_0101_0101_0101) >> 56) as usize;
            let lc4 = (w0 & M1F) + (w1 & M1F) + (w2 & M1F) + (w3 & M1F);
            let lc16 = (lc4 & M_LO16) + ((lc4 >> 8) & M_LO16);
            let l_sum = (lc16.wrapping_mul(0x0001_0001_0001_0001) >> 48) as usize;
            return Ok((s_sum, l_sum));
        }
    }
    let mut s_acc = 0usize;
    let mut l_acc = 0usize;
    for i in 0..rem {
        let (sc, lc) = lookup_compact_meta(slice[i], (base_row + i) as u32, long_row_meta)?;
        s_acc += sc;
        l_acc += lc;
    }
    Ok((s_acc, l_acc))
}

#[inline]
fn compute_column_lcp(rows: &[&[u8]]) -> (Vec<u8>, Vec<u8>, bool) {
    let Some(&first) = rows.first() else {
        return (Vec::new(), vec![0u8; WILDCOPY_SLACK], false);
    };
    let mut lcp_len = first.len().min(255);
    for &r in &rows[1..] {
        lcp_len = lcp_len.min(r.len());
        if lcp_len == 0 {
            break;
        }
        let mut k = 0usize;
        while k + 8 <= lcp_len {
            let d = unsafe {
                read_u64_le_ptr(first.as_ptr().add(k)) ^ read_u64_le_ptr(r.as_ptr().add(k))
            };
            if d != 0 {
                lcp_len = k + (d.trailing_zeros() >> 3) as usize;
                break;
            }
            k += 8;
        }
        if k + 8 > lcp_len {
            while k < lcp_len {
                if first[k] != r[k] {
                    lcp_len = k;
                    break;
                }
                k += 1;
            }
        }
    }
    let common_prefix = first[..lcp_len].to_vec();
    let mut lcp_padded = common_prefix.clone();
    lcp_padded.resize(lcp_len + WILDCOPY_SLACK, 0);
    let all_rows_gt_lcp = rows.iter().all(|r| r.len() > lcp_len);
    (common_prefix, lcp_padded, all_rows_gt_lcp)
}

fn op_ph_head_opts() -> ByteOptions {
    let mut opts = ByteOptions::op_pha().with_block_size(2_048);
    opts.pha_enabled = false;
    opts
}

fn build_optional_head_index(
    rows: &[&[u8]],
    lcp_len: usize,
    byte_enc: &mut ByteEncoder,
) -> Result<Option<Box<EncodedBytes>>> {
    if rows.len() < 32 || rows.iter().all(|r| r.len() <= lcp_len) {
        return Ok(None);
    }
    // Pre-screen head-byte entropy on a `<= 256`-row sample (`< 0.5 µs`) BEFORE allocating
    // `rows.len()` bytes or running `O(N^2)` OrderPreserving Knuth-Yao DP!
    if rows.len() >= 256 {
        let s_step = (rows.len() / 256).max(1);
        let mut s_hist = [0u64; 256];
        let mut s_cnt = 0usize;
        for &r in rows.iter().step_by(s_step).take(256) {
            s_hist[usize::from(r.get(lcp_len).copied().unwrap_or(0))] += 1;
            s_cnt += 1;
        }
        let lb = shannon_lower_bound_bits(&s_hist, s_cnt);
        if lb > (s_cnt as u64) * 5 + 32 {
            return Ok(None);
        }
    }
    let head_bytes: Vec<u8> = rows
        .iter()
        .map(|r| r.get(lcp_len).copied().unwrap_or(0))
        .collect();
    let _ = byte_enc;
    let eb = EncodedBytes::encode(&head_bytes, op_ph_head_opts())?;
    let eb_wire =
        4 + 18 + eb.tree().to_bytes().len() + eb.block_offsets().len() * 4 + eb.compressed_bytes();
    if eb_wire <= (rows.len() * 5 / 8) + 96 {
        Ok(Some(Box::new(eb)))
    } else {
        Ok(None)
    }
}

#[inline(always)]
unsafe fn copy_small_exact(dst: *mut u8, src: *const u8, len: usize) {
    unsafe {
        match len {
            0 => {}
            1 => *dst = *src,
            2..=3 => {
                let a = src.cast::<u16>().read_unaligned();
                let b = src.add(len - 2).cast::<u16>().read_unaligned();
                dst.cast::<u16>().write_unaligned(a);
                dst.add(len - 2).cast::<u16>().write_unaligned(b);
            }
            4..=7 => {
                let a = src.cast::<u32>().read_unaligned();
                let b = src.add(len - 4).cast::<u32>().read_unaligned();
                dst.cast::<u32>().write_unaligned(a);
                dst.add(len - 4).cast::<u32>().write_unaligned(b);
            }
            8..=15 => {
                let a = src.cast::<u64>().read_unaligned();
                let b = src.add(len - 8).cast::<u64>().read_unaligned();
                dst.cast::<u64>().write_unaligned(a);
                dst.add(len - 8).cast::<u64>().write_unaligned(b);
            }
            16..=32 => {
                let a = src.cast::<u128>().read_unaligned();
                let b = src.add(len - 16).cast::<u128>().read_unaligned();
                dst.cast::<u128>().write_unaligned(a);
                dst.add(len - 16).cast::<u128>().write_unaligned(b);
            }
            _ => core::ptr::copy_nonoverlapping(src, dst, len),
        }
    }
}

#[inline]
fn head_index_wire_bytes(head: Option<&EncodedBytes>) -> usize {
    let Some(enc) = head else {
        return 0;
    };
    4 + 18
        + enc.tree().to_bytes().len()
        + if enc.is_empty() {
            0
        } else {
            enc.block_offsets().len() * 4 + enc.compressed_bytes()
        }
}

#[inline]
fn lookup_compact_meta(meta: u8, r_idx: u32, table: &[(u32, u32, u32)]) -> Result<(usize, usize)> {
    if meta == 0xFF {
        table
            .binary_search_by_key(&r_idx, |&(k, _, _)| k)
            .map(|pos| (table[pos].1 as usize, table[pos].2 as usize))
            .map_err(|_| lz_err!("Missing row_meta overflow entry for row {r_idx}"))
    } else {
        Ok((usize::from(meta >> 5), usize::from(meta & 0x1F)))
    }
}

#[inline]
fn lookup_split_meta(
    sc_b: u8,
    lc_b: u8,
    r_idx: u32,
    table: &[(u32, u32, u32)],
) -> Result<(usize, usize)> {
    if sc_b == 0xFF || lc_b == 0xFF {
        table
            .binary_search_by_key(&r_idx, |&(k, _, _)| k)
            .map(|pos| (table[pos].1 as usize, table[pos].2 as usize))
            .map_err(|_| lz_err!("Missing split row_meta overflow entry for row {r_idx}"))
    } else {
        Ok((usize::from(sc_b), usize::from(lc_b)))
    }
}

#[inline]
fn lookup_overflow(table: &[(u32, u32)], idx: u32) -> Result<usize> {
    table
        .binary_search_by_key(&idx, |&(k, _)| k)
        .map(|pos| table[pos].1 as usize)
        .map_err(|_| lz_err!("Missing overflow entry for index {idx}"))
}

#[must_use]
pub fn train_dictionary(rows: &[&[u8]], max_dict_bytes: usize) -> Vec<u8> {
    const FREQ_BITS: u32 = 15;
    const FREQ_LEN: usize = 1 << FREQ_BITS;
    const MAX_CANDS: usize = 384;

    let cap = max_dict_bytes.min(DEFAULT_DICT_SIZE);
    if cap < MIN_MATCH || rows.is_empty() {
        return Vec::new();
    }

    let mut gram_freq = vec![0u16; FREQ_LEN];
    let mut gram_tag = vec![0u16; FREQ_LEN];
    let max_samples = 512usize;
    let step = (rows.len() / max_samples).max(1);
    let mut raw_samples: Vec<&[u8]> = Vec::with_capacity(rows.len().min(max_samples));

    let mut i = 0usize;
    while i < rows.len() {
        let row = rows[i];
        if row.len() >= 6 {
            let p_step = if row.len() <= 192 { 1 } else { 2 };
            let mut p = 0usize;
            while p + 6 <= row.len() {
                let (h, tag) = hash_gram6_tagged(&row[p..p + 6], FREQ_BITS);
                if gram_freq[h] == 0 {
                    gram_tag[h] = tag;
                    gram_freq[h] = 1;
                } else if gram_tag[h] == tag {
                    gram_freq[h] = gram_freq[h].saturating_add(1);
                }
                p += p_step;
            }
            raw_samples.push(row);
        }
        i += step;
    }

    if raw_samples.is_empty() {
        return Vec::new();
    }

    let min_hits: u16 = if raw_samples.len() >= 192 { 3 } else { 2 };
    let scale = (rows.len() / raw_samples.len()).max(1) as u64;
    let gram_hits = |slice6: &[u8]| -> u16 {
        let (h, tag) = hash_gram6_tagged(slice6, FREQ_BITS);
        if gram_tag[h] == tag { gram_freq[h] } else { 0 }
    };

    let mut scored_cands: Vec<(u64, &[u8], bool)> = Vec::with_capacity(raw_samples.len() * 2);
    for (s_idx, &row) in raw_samples.iter().enumerate() {
        let mut lo = 0usize;
        while lo + 6 <= row.len() && gram_hits(&row[lo..lo + 6]) < min_hits {
            lo += 1;
        }
        let mut hi = row.len();
        while hi >= lo + 6 && gram_hits(&row[hi - 6..hi]) < min_hits {
            hi -= 1;
        }
        let trimmed = &row[lo..hi];
        if trimmed.len() < 6 {
            continue;
        }
        if s_idx % 2 == 0 && trimmed.len() <= 256 {
            let mut h_sum = 0u64;
            let mut p = 0usize;
            while p + 6 <= trimmed.len() {
                h_sum += u64::from(gram_hits(&trimmed[p..p + 6]));
                p += 2;
            }
            if (h_sum * scale * 8) >= (trimmed.len() as u64) * 9 {
                let prio = (h_sum * 20) / (trimmed.len() as u64 + 12);
                scored_cands.push((prio, trimmed, true));
            }
        }

        let mut pos = lo;
        while pos + 6 <= hi && scored_cands.len() < 1_536 {
            if gram_hits(&row[pos..pos + 6]) >= min_hits {
                let run_start = pos;
                let mut h_sum = 0u64;
                while pos + 6 <= hi && pos - run_start < 88 {
                    let gh = gram_hits(&row[pos..pos + 6]);
                    if gh < min_hits {
                        break;
                    }
                    if (pos - run_start).is_multiple_of(2) {
                        h_sum += u64::from(gh);
                    }
                    pos += 1;
                }
                let run_end = (pos + 6).min(hi);
                let seg = &row[run_start..run_end];
                if seg.len() >= 6
                    && seg.len() < trimmed.len()
                    && (h_sum * scale * 8) >= (seg.len() as u64) * 9
                {
                    let prio = (h_sum * 16) / (seg.len() as u64 + 12);
                    scored_cands.push((prio, seg, false));
                }
            } else {
                pos += 2;
            }
        }
    }

    if scored_cands.is_empty() {
        return Vec::new();
    }

    // Keep at most `MAX_CANDS` top-density unique spans so greedy cover finishes in `< 0.3 ms`!
    scored_cands.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
    if scored_cands.len() > MAX_CANDS {
        scored_cands.truncate(MAX_CANDS);
    }

    let mut covered = vec![false; FREQ_LEN];
    let mut used = vec![false; scored_cands.len()];
    let mut chosen: Vec<&[u8]> = Vec::new();
    let mut total_chosen = 0usize;
    let exemplar_budget = (cap / 3).clamp(512, 8_192);
    let mut exemplar_bytes = 0usize;

    while total_chosen < cap && chosen.len() < 256 {
        let mut best_idx = None;
        let mut best_density = 0u64;
        let mut best_saved = 0u64;

        for (c_idx, &(_, seg, is_ex)) in scored_cands.iter().enumerate() {
            if used[c_idx] || seg.len() < 6 {
                continue;
            }
            if is_ex && exemplar_bytes >= exemplar_budget && seg.len() > 64 {
                continue;
            }
            let mut hit_sum = 0u64;
            let mut p = 0usize;
            while p + 6 <= seg.len() {
                let (h, tag) = hash_gram6_tagged(&seg[p..p + 6], FREQ_BITS);
                if !covered[h] && gram_tag[h] == tag && gram_freq[h] >= min_hits {
                    hit_sum += u64::from(gram_freq[h]);
                }
                p += 2;
            }
            if hit_sum == 0 {
                used[c_idx] = true;
                continue;
            }
            let est_saved = (hit_sum * scale * 4) / 3;
            if est_saved * 2 < (seg.len() as u64) * 3 {
                continue;
            }
            let bonus = if is_ex && exemplar_bytes < exemplar_budget / 2 {
                20
            } else {
                16
            };
            let density = (hit_sum * bonus) / (seg.len() as u64 + 12);
            if density > best_density {
                best_density = density;
                best_saved = est_saved;
                best_idx = Some(c_idx);
            }
        }

        let Some(winner) = best_idx else {
            break;
        };
        let (_, seg, is_ex) = scored_cands[winner];
        if best_saved <= (seg.len() as u64) {
            break;
        }
        used[winner] = true;
        let take = seg.len().min(cap - total_chosen);
        let seg_slice = &seg[..take];
        let mut p = 0usize;
        while p + 6 <= seg_slice.len() {
            covered[hash_gram6(&seg_slice[p..p + 6], FREQ_BITS)] = true;
            p += 1;
        }
        chosen.push(seg_slice);
        total_chosen += take;
        if is_ex {
            exemplar_bytes += take;
        }
    }

    let mut dict: Vec<u8> = Vec::with_capacity(total_chosen);
    for seg in chosen.into_iter().rev() {
        let max_ov = dict.len().min(seg.len()).min(24);
        let mut ov = 0usize;
        for k in (4..=max_ov).rev() {
            if dict[dict.len() - k..] == seg[..k] {
                ov = k;
                break;
            }
        }
        dict.extend_from_slice(&seg[ov..]);
    }
    dict
}

#[inline]
fn hash_gram6(b: &[u8], bits: u32) -> usize {
    hash_gram6_tagged(b, bits).0
}

#[inline]
fn hash_gram6_tagged(b: &[u8], bits: u32) -> (usize, u16) {
    // SAFETY: Caller passes `&row[p..p + 6]` (`len == 6 >= 4`).
    let lo = u64::from(unsafe { read_u32_le_ptr(b.as_ptr()) });
    let hi = u64::from(u16::from_le_bytes([b[4], b[5]]));
    let v = (lo | (hi << 32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (((v >> (64 - bits)) as usize), ((v >> 32) as u16) | 1)
}

// ============================================================================
// SIMD Matchfinding & Forward Arrival-State Optimal DP Parser
// ============================================================================

pub(crate) fn estimate_lit_quarter_bits(rows: &[&[u8]]) -> isize {
    let mut counts = [0u32; 256];
    let mut total = 0u32;
    let step = (rows.len() / 256).max(1);
    let mut i = 0usize;
    while i < rows.len() && total < 4_096 {
        let row = rows[i];
        if row.len() <= 256 {
            for &b in row {
                counts[usize::from(b)] += 1;
            }
            total += row.len() as u32;
        } else {
            let b_step = (row.len() / 1_024).max(1);
            let mut k = 0usize;
            while k < row.len() {
                counts[usize::from(row[k])] += 1;
                total += 1;
                k += b_step;
            }
        }
        i += step;
    }
    if total < 64 {
        return 24;
    }
    let total_log_q = (total.ilog2() as isize) * 4
        + (((u64::from(total) << 2) >> total.ilog2()).saturating_sub(4) as isize);
    let mut weighted_qbits = 0i64;
    for &c in &counts {
        if c > 0 {
            let lg = c.ilog2();
            let c_log_q =
                (lg as isize) * 4 + (((u64::from(c) << 2) >> lg).saturating_sub(4) as isize);
            let sym_qbits = (total_log_q - c_log_q).clamp(4, 40);
            weighted_qbits += i64::from(c) * (sym_qbits as i64);
        }
    }
    ((weighted_qbits / i64::from(total)) as isize).clamp(8, 32)
}

#[derive(Clone, Copy)]
struct CandidateMatch {
    len: usize,
    v_offset: usize,
    wire_offset: usize,
    rep_idx: Option<u8>,
}

impl CandidateMatch {
    #[inline(always)]
    fn effective_gain(self, lit_qbits: isize) -> isize {
        if self.len < MIN_MATCH {
            return -100;
        }
        let saved_qbits = (self.len as isize) * lit_qbits;
        // v5 costs in quarter-bits: rep ~18, hot/near <=32K ~54, medium <=1.75M ~92, far ~128.
        let cost_qbits = if self.rep_idx.is_some() {
            18
        } else if self.wire_offset <= 4_096 {
            46
        } else if self.wire_offset <= 32_768 {
            58
        } else if self.wire_offset <= MAX_MED_OFFSET {
            92
        } else {
            128
        };
        saved_qbits - cost_qbits
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline(always)]
unsafe fn match_dict_bucket16_neon(b: &DictBucket16, tag8: u8, byte5: u8) -> (u64, u64) {
    use core::arch::aarch64::vandq_u8;
    use core::arch::aarch64::vceqq_u8;
    use core::arch::aarch64::vdupq_n_u8;
    use core::arch::aarch64::vget_lane_u64;
    use core::arch::aarch64::vld1q_u8;
    use core::arch::aarch64::vreinterpret_u64_u8;
    use core::arch::aarch64::vreinterpretq_u16_u8;
    use core::arch::aarch64::vshrn_n_u16;

    unsafe {
        let vtags = vld1q_u8(b.tags.as_ptr());
        let cm5 = vceqq_u8(vtags, vdupq_n_u8(tag8));
        let m5 = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(
            cm5,
        )))) & 0x1111_1111_1111_1111;
        if m5 == 0 {
            return (0, 0);
        }
        let vext = vld1q_u8(b.ext5.as_ptr());
        let cm6 = vandq_u8(cm5, vceqq_u8(vext, vdupq_n_u8(byte5)));
        let m6 = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(
            cm6,
        )))) & 0x1111_1111_1111_1111;
        (m6, m5 ^ m6)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn match_dict_bucket16_sse2(b: &DictBucket16, tag8: u8, byte5: u8) -> (u32, u32) {
    use core::arch::x86_64::_mm_and_si128;
    use core::arch::x86_64::_mm_cmpeq_epi8;
    use core::arch::x86_64::_mm_load_si128;
    use core::arch::x86_64::_mm_movemask_epi8;
    use core::arch::x86_64::_mm_set1_epi8;

    unsafe {
        let vtags = _mm_load_si128(b.tags.as_ptr().cast());
        let cm5 = _mm_cmpeq_epi8(vtags, _mm_set1_epi8(tag8 as i8));
        let m5 = _mm_movemask_epi8(cm5) as u32;
        if m5 == 0 {
            return (0, 0);
        }
        let vext = _mm_load_si128(b.ext5.as_ptr().cast());
        let cm6 = _mm_and_si128(cm5, _mm_cmpeq_epi8(vext, _mm_set1_epi8(byte5 as i8)));
        let m6 = _mm_movemask_epi8(cm6) as u32;
        (m6, m5 ^ m6)
    }
}

#[cfg(not(any(
    all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ),
    target_arch = "x86_64"
)))]
#[inline(always)]
fn match_dict_bucket16_portable(b: &DictBucket16, tag8: u8, byte5: u8) -> (u32, u32) {
    let mut m6 = 0u32;
    let mut m5_only = 0u32;
    for s in 0..16 {
        if b.tags[s] == tag8 {
            if b.ext5[s] == byte5 {
                m6 |= 1u32 << s;
            } else {
                m5_only |= 1u32 << s;
            }
        }
    }
    (m6, m5_only)
}

#[inline(always)]
fn probe_rep_at(
    group: &[u8],
    pos: usize,
    cur8: u64,
    dict: &LzPivcoDict,
    dict_only: bool,
    r_off: usize,
) -> usize {
    let dict_len = dict.dict_len;
    if r_off == 0 || r_off > MAX_LZ_OFFSET || r_off > pos + dict_len {
        return 0;
    }
    if r_off <= pos {
        if dict_only {
            0
        } else {
            let cand = pos - r_off;
            // SAFETY: `cand < pos` and `pos + 8 <= group.len()`.
            let diff = unsafe { cur8 ^ read_u64_le_ptr(group.as_ptr().add(cand)) };
            if (diff as u32) != 0 {
                0
            } else if diff != 0 {
                (diff.trailing_zeros() >> 3) as usize
            } else {
                8 + common_prefix_len_fast(&group[cand + 8..], &group[pos + 8..])
            }
        }
    } else {
        let dict_rel = r_off - pos;
        let dpos = dict_len - dict_rel;
        if dpos + MIN_MATCH > dict_len {
            0
        } else {
            let diff = unsafe { cur8 ^ read_u64_le_ptr(dict.bytes_padded.as_ptr().add(dpos)) };
            if (diff as u32) != 0 {
                0
            } else {
                let max_d = (dict_len - dpos).min(group.len() - pos);
                if diff != 0 {
                    ((diff.trailing_zeros() >> 3) as usize).min(max_d)
                } else if max_d <= 8 {
                    max_d
                } else {
                    8 + common_prefix_len_fast(
                        &dict.bytes_padded[dpos + 8..dict_len],
                        &group[pos + 8..],
                    )
                }
            }
        }
    }
}

#[inline(always)]
fn find_best_match_fast8(
    group: &[u8],
    pos: usize,
    cur8: u64,
    win_idx: usize,
    dict_idx: usize,
    tag8: u8,
    dict: &LzPivcoDict,
    win: &WindowMatcher,
    use_win: bool,
    use_long: bool,
    dict_only: bool,
    rep: &[usize; 3],
    misses: usize,
    lit_qbits: isize,
) -> Option<CandidateMatch> {
    const MIN_NET_QBITS: isize = 10;

    let g_ptr = group.as_ptr();
    let dict_ptr = dict.bytes_padded.as_ptr();
    let dict_len = dict.dict_len;
    let rem = group.len() - pos;
    let mut best: Option<CandidateMatch> = None;

    // 1. Probe repeat offsets (`rep[0..3]` right after a match; `rep[0]` on early misses).
    let max_rep = if misses < 2 {
        3
    } else {
        usize::from(misses < 6)
    };
    for (r_idx, &r_off) in rep.iter().enumerate().take(max_rep) {
        let mlen = probe_rep_at(group, pos, cur8, dict, dict_only, r_off);
        if mlen >= MIN_MATCH {
            let cand = CandidateMatch {
                len: mlen,
                v_offset: r_off,
                wire_offset: r_off,
                rep_idx: Some(r_idx as u8),
            };
            if best.is_none_or(|b| cand.effective_gain(lit_qbits) > b.effective_gain(lit_qbits)) {
                best = Some(cand);
                if mlen >= 32 {
                    return best;
                }
            }
        }
    }

    // 2. Probe `dfast` `8B` long-range table (`<= 1.75 MiB`) + `5B` 2-way short table!
    if use_win && pos >= MIN_MATCH {
        if use_long && !win.long_tab.is_empty() {
            let (lh, ltag) = hash8_from_u64(cur8);
            let le = win.long_tab[lh];
            if le.epoch == win.epoch && le.tag16 == ltag {
                let cur = le.pos as usize;
                let off = pos.wrapping_sub(cur);
                if (1..=MAX_LZ_OFFSET).contains(&off) && cur < pos {
                    let diff = unsafe { cur8 ^ read_u64_le_ptr(g_ptr.add(cur)) };
                    let tz = diff.trailing_zeros();
                    if tz >= 48 {
                        let mlen = if diff != 0 {
                            (tz >> 3) as usize
                        } else {
                            8 + common_prefix_len_fast(&group[cur + 8..], &group[pos + 8..])
                        };
                        let cand = CandidateMatch {
                            len: mlen,
                            v_offset: off,
                            wire_offset: off,
                            rep_idx: None,
                        };
                        let g = cand.effective_gain(lit_qbits);
                        if g >= MIN_NET_QBITS
                            && best.is_none_or(|b| g > b.effective_gain(lit_qbits))
                        {
                            best = Some(cand);
                            if mlen >= 64 {
                                return best;
                            }
                        }
                    }
                }
            }
        }

        let wb = win.short_tab[win_idx];
        for (ep, cpos_u32) in [(wb.epoch0, wb.pos0), (wb.epoch1, wb.pos1)] {
            if ep != win.epoch {
                break;
            }
            let cur = cpos_u32 as usize;
            if cur >= pos {
                continue;
            }
            let off = pos - cur;
            if off > MAX_LZ_OFFSET {
                continue;
            }
            let diff = unsafe { cur8 ^ read_u64_le_ptr(g_ptr.add(cur)) };
            let tz = diff.trailing_zeros();
            if tz >= 40 || (tz >= 32 && off <= 8_192) {
                let mlen = if diff != 0 {
                    (tz >> 3) as usize
                } else {
                    8 + common_prefix_len_fast(&group[cur + 8..], &group[pos + 8..])
                };
                let cand = CandidateMatch {
                    len: mlen,
                    v_offset: off,
                    wire_offset: off,
                    rep_idx: None,
                };
                let g = cand.effective_gain(lit_qbits);
                if g >= MIN_NET_QBITS && best.is_none_or(|b| g > b.effective_gain(lit_qbits)) {
                    best = Some(cand);
                    if mlen >= 64 {
                        return best;
                    }
                }
            }
        }
    }

    // 3. Probe 16-way SIMD `DictBucket16` unless window/rep already found a strong match (`>= 16B`).
    if best.is_some_and(|b| b.len >= 16 || (b.rep_idx.is_some() && b.len >= 10)) {
        return best;
    }
    if !dict.buckets.is_empty() && (dict_only || pos < MAX_LZ_OFFSET) {
        let b = &dict.buckets[dict_idx];
        let byte5 = (cur8 >> 40) as u8;

        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        {
            let (mut m6, mut m5_only) = unsafe { match_dict_bucket16_neon(b, tag8, byte5) };
            while m6 != 0 {
                let slot = (m6.trailing_zeros() >> 2) as usize;
                m6 &= m6 - 1;
                let dpos = usize::from(b.pos[slot]);
                let dict_rel = dict_len - dpos;
                let v_off = pos + dict_rel;
                let w_off = if dict_only { dict_rel } else { v_off };
                if w_off <= MAX_LZ_OFFSET {
                    let diff = unsafe { cur8 ^ read_u64_le_ptr(dict_ptr.add(dpos)) };
                    let tz = diff.trailing_zeros();
                    if tz >= 48 {
                        let max_d = dict_rel.min(rem);
                        let mlen = if diff != 0 {
                            ((tz >> 3) as usize).min(max_d)
                        } else if max_d <= 8 {
                            max_d
                        } else {
                            8 + common_prefix_len_fast(
                                &dict.bytes_padded[dpos + 8..dict_len],
                                &group[pos + 8..],
                            )
                        };
                        let cand = CandidateMatch {
                            len: mlen,
                            v_offset: v_off,
                            wire_offset: w_off,
                            rep_idx: None,
                        };
                        let g = cand.effective_gain(lit_qbits);
                        if g >= MIN_NET_QBITS
                            && best.is_none_or(|prev| g > prev.effective_gain(lit_qbits))
                        {
                            best = Some(cand);
                            if mlen >= 64 {
                                return best;
                            }
                        }
                    }
                }
            }
            if best.is_none() && 5 * lit_qbits - 50 >= MIN_NET_QBITS {
                while m5_only != 0 {
                    let slot = (m5_only.trailing_zeros() >> 2) as usize;
                    m5_only &= m5_only - 1;
                    let dpos = usize::from(b.pos[slot]);
                    let dict_rel = dict_len - dpos;
                    let v_off = pos + dict_rel;
                    let w_off = if dict_only { dict_rel } else { v_off };
                    if w_off <= MAX_LZ_OFFSET && dict_rel >= 5 {
                        let diff = unsafe { cur8 ^ read_u64_le_ptr(dict_ptr.add(dpos)) };
                        if diff.trailing_zeros() >= 40 {
                            let cand = CandidateMatch {
                                len: 5,
                                v_offset: v_off,
                                wire_offset: w_off,
                                rep_idx: None,
                            };
                            if cand.effective_gain(lit_qbits) >= MIN_NET_QBITS {
                                best = Some(cand);
                                break;
                            }
                        }
                    }
                }
            }
        }

        #[cfg(not(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )))]
        {
            #[cfg(target_arch = "x86_64")]
            let (mut m6, mut m5_only) = unsafe { match_dict_bucket16_sse2(b, tag8, byte5) };
            #[cfg(not(target_arch = "x86_64"))]
            let (mut m6, mut m5_only) = match_dict_bucket16_portable(b, tag8, byte5);

            while m6 != 0 {
                let slot = m6.trailing_zeros() as usize;
                m6 &= m6 - 1;
                let dpos = usize::from(b.pos[slot]);
                let dict_rel = dict_len - dpos;
                let v_off = pos + dict_rel;
                let w_off = if dict_only { dict_rel } else { v_off };
                if w_off <= MAX_LZ_OFFSET {
                    let diff = unsafe { cur8 ^ read_u64_le_ptr(dict_ptr.add(dpos)) };
                    let tz = diff.trailing_zeros();
                    if tz >= 48 {
                        let max_d = dict_rel.min(rem);
                        let mlen = if diff != 0 {
                            ((tz >> 3) as usize).min(max_d)
                        } else if max_d <= 8 {
                            max_d
                        } else {
                            8 + common_prefix_len_fast(
                                &dict.bytes_padded[dpos + 8..dict_len],
                                &group[pos + 8..],
                            )
                        };
                        let cand = CandidateMatch {
                            len: mlen,
                            v_offset: v_off,
                            wire_offset: w_off,
                            rep_idx: None,
                        };
                        let g = cand.effective_gain(lit_qbits);
                        if g >= MIN_NET_QBITS
                            && best.is_none_or(|prev| g > prev.effective_gain(lit_qbits))
                        {
                            best = Some(cand);
                            if mlen >= 64 {
                                return best;
                            }
                        }
                    }
                }
            }
            if best.is_none() && 5 * lit_qbits - 50 >= MIN_NET_QBITS {
                while m5_only != 0 {
                    let slot = m5_only.trailing_zeros() as usize;
                    m5_only &= m5_only - 1;
                    let dpos = usize::from(b.pos[slot]);
                    let dict_rel = dict_len - dpos;
                    let v_off = pos + dict_rel;
                    let w_off = if dict_only { dict_rel } else { v_off };
                    if w_off <= MAX_LZ_OFFSET && dict_rel >= 5 {
                        let diff = unsafe { cur8 ^ read_u64_le_ptr(dict_ptr.add(dpos)) };
                        if diff.trailing_zeros() >= 40 {
                            let cand = CandidateMatch {
                                len: 5,
                                v_offset: v_off,
                                wire_offset: w_off,
                                rep_idx: None,
                            };
                            if cand.effective_gain(lit_qbits) >= MIN_NET_QBITS {
                                best = Some(cand);
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    best.filter(|b| b.effective_gain(lit_qbits) >= MIN_NET_QBITS)
}

// ============================================================================

fn encode_group_lz(
    group: &[u8],
    dict: &LzPivcoDict,
    win: &mut WindowMatcher,
    dict_only: bool,
    lazy_matching: bool,
    use_long_hash: bool,
    lit_qbits: isize,
    sink: &mut RawSeqSink<'_>,
) {
    if group.len() < 8 {
        sink.literals.extend_from_slice(group);
        return;
    }
    let use_win = !dict_only && group.len() > 32;
    let use_long = use_win && use_long_hash && group.len() > 16_384;
    if use_win {
        win.reset_group(use_long, false);
    }

    let g_ptr = group.as_ptr();
    let fast_limit = group.len() - 8;
    let mut rep = [1usize, 4, 8];
    let mut anchor = 0usize;
    let mut pos = 0usize;
    let mut consecutive_misses = 0usize;

    while pos <= fast_limit {
        let cur8 = unsafe { read_u64_le_ptr(g_ptr.add(pos)) };
        let (win_idx, dict_idx, tag8) = hash5_from_u64(cur8);

        let Some(mut m) = find_best_match_fast8(
            group,
            pos,
            cur8,
            win_idx,
            dict_idx,
            tag8,
            dict,
            win,
            use_win,
            use_long,
            dict_only,
            &rep,
            consecutive_misses,
            lit_qbits,
        ) else {
            if use_win {
                win.insert_short(win_idx, pos);
                if use_long {
                    win.insert_long(cur8, pos);
                }
            }
            consecutive_misses += 1;
            pos += 1 + (consecutive_misses >> 3);
            continue;
        };

        consecutive_misses = 0;

        if lazy_matching && m.len < 14 && !(m.rep_idx.is_some() && m.len >= 6) && pos < fast_limit {
            if use_win {
                win.insert_short(win_idx, pos);
                if use_long {
                    win.insert_long(cur8, pos);
                }
            }
            let next8 = unsafe { read_u64_le_ptr(g_ptr.add(pos + 1)) };
            let (n_win, n_dict, n_tag) = hash5_from_u64(next8);
            if let Some(m_next) = find_best_match_fast8(
                group,
                pos + 1,
                next8,
                n_win,
                n_dict,
                n_tag,
                dict,
                win,
                use_win,
                use_long,
                dict_only,
                &rep,
                0,
                lit_qbits,
            ) && m_next.effective_gain(lit_qbits) > m.effective_gain(lit_qbits) + 10
            {
                pos += 1;
                m = m_next;
            }
        }

        if m.v_offset <= pos {
            sink.has_win_match = true;
        }

        sink.push_seq(&group[anchor..pos], m, &mut rep);

        let match_end = pos + m.len;
        if use_win && match_end <= fast_limit {
            let p8 = unsafe { read_u64_le_ptr(g_ptr.add(pos)) };
            let (wh0, _, _) = hash5_from_u64(p8);
            win.insert_short(wh0, pos);
            if use_long {
                win.insert_long(p8, pos);
            }
            if m.len >= 6 {
                let tail_p = match_end - 2;
                let t8 = unsafe { read_u64_le_ptr(g_ptr.add(tail_p)) };
                let (wh1, _, _) = hash5_from_u64(t8);
                win.insert_short(wh1, tail_p);
                if use_long {
                    win.insert_long(t8, tail_p);
                }
            }
        }

        pos = match_end;
        anchor = pos;
    }

    if anchor < group.len() {
        sink.literals.extend_from_slice(&group[anchor..]);
    }
}

#[inline(always)]
const fn opt_match_cost16(mlen: usize, wire_off: usize, is_rep: bool) -> u32 {
    // 1/16th bit cost model:
    // - `seq_tok` length code: ~5.5 bits (`88`) + tiny log bonus for long `mlen`
    // - `seq_of` offset: rep ~1.5 bits (`24`), near <= 4K ~8 bits (`128`), <= 32K ~11.5 bits (`184`),
    //   medium <= 1.75M ~19.5 bits (`312`), far > 1.75M ~28 bits (`448`).
    let tok_c: u32 = if mlen < 36 {
        84
    } else if mlen < 259 {
        104
    } else {
        192
    };
    let off_c: u32 = if is_rep {
        24
    } else if wire_off <= 4_096 {
        128
    } else if wire_off <= 32_768 {
        184
    } else if wire_off <= MAX_MED_OFFSET {
        312
    } else {
        448
    };
    tok_c + off_c
}

#[inline(always)]
const fn next_rep_arr(mut r: [u32; 3], v_off: u32, rep_idx: u8) -> [u32; 3] {
    match rep_idx {
        0 => r,
        1 => {
            r.swap(0, 1);
            r
        }
        2 => {
            let t = r[2];
            r[2] = r[1];
            r[1] = r[0];
            r[0] = t;
            r
        }
        _ => {
            r[2] = r[1];
            r[1] = r[0];
            r[0] = v_off;
            r
        }
    }
}

fn build_column_lit_price16(rows: &[&[u8]], lcp_len: usize, lit_qbits: isize) -> [u32; 256] {
    let mut b_counts = [0u32; 256];
    let step = (rows.len() / 256).max(1);
    let mut sample_tot = 0u32;
    let mut si = 0usize;
    while si < rows.len() && sample_tot < 8_192 {
        let row = rows[si];
        let body = row.get(lcp_len..).unwrap_or(&[]);
        let b_step = (body.len() / 64).max(1);
        let mut k = 0usize;
        while k < body.len() {
            b_counts[usize::from(body[k])] += 1;
            sample_tot += 1;
            k += b_step;
        }
        si += step;
    }
    let default_p16 = (lit_qbits.clamp(8, 32) as u32) * 4;
    let mut lit_price16 = [default_p16; 256];
    if sample_tot >= 32 {
        let tot_lg16 = (sample_tot.ilog2() * 16)
            + (((u64::from(sample_tot) << 4) >> sample_tot.ilog2()).saturating_sub(16) as u32);
        for b in 0..256 {
            let c = b_counts[b];
            if c > 0 {
                let lg = c.ilog2();
                let c_lg16 = (lg * 16) + (((u64::from(c) << 4) >> lg).saturating_sub(16) as u32);
                lit_price16[b] = tot_lg16.saturating_sub(c_lg16).clamp(16, 152);
            } else {
                lit_price16[b] = 144;
            }
        }
    }
    lit_price16
}

/// Fast `< 10 µs` analytical estimator for `PureLiteralsFixed` Template Projection so fixed-width
/// columns like `binary_packets` NEVER run a wasted `1.54 MiB` second encode when LZ already won!
fn should_try_pure_fixed(rows: &[&[u8]], col_wire: usize) -> bool {
    let num_rows = rows.len();
    let Some(&row0) = rows.first() else {
        return false;
    };
    let rlen = row0.len();
    if !(1..=256).contains(&rlen) || !rows.iter().all(|r| r.len() == rlen) {
        return false;
    }
    if num_rows < 64 {
        return true;
    }
    let s_step = (num_rows / 256).max(1);
    let mut varies = [false; 256];
    let mut pos_hist = vec![0u16; rlen * 256];
    let mut samp_n = 0usize;
    for &r in rows.iter().step_by(s_step).take(256) {
        for (j, &b) in r.iter().enumerate() {
            if b != row0[j] {
                varies[j] = true;
            }
            pos_hist[j * 256 + usize::from(b)] += 1;
        }
        samp_n += 1;
    }
    if samp_n < 32 {
        return true;
    }
    let mut raw_lanes = 0usize;
    let mut comp_counts = [0u64; 256];
    let mut comp_lanes = 0usize;
    for j in 0..rlen {
        if !varies[j] {
            continue;
        }
        let h = &pos_hist[j * 256..(j + 1) * 256];
        let mut distinct = 0usize;
        let mut max_c = 0u16;
        for &c in h {
            if c > 0 {
                distinct += 1;
                if c > max_c {
                    max_c = c;
                }
            }
        }
        if distinct >= 112 && usize::from(max_c) * 16 < samp_n {
            raw_lanes += 1;
        } else {
            comp_lanes += 1;
            for (sym, &c) in h.iter().enumerate() {
                comp_counts[sym] += u64::from(c);
            }
        }
    }
    let comp_samp_tot = samp_n * comp_lanes;
    let comp_bits = if comp_samp_tot > 0 {
        shannon_lower_bound_bits(&comp_counts, comp_samp_tot)
    } else {
        0
    };
    let est_comp_bytes =
        ((u128::from(comp_bits) * (num_rows as u128)) / (samp_n as u128 * 8)) as usize;
    let est_pure_wire = 32 + rlen + num_rows * raw_lanes + est_comp_bytes;
    est_pure_wire * 100 <= col_wire * 105 + 128
}

/// `L9` Forward Arrival-State Optimal DP Parser (`4 KiB` rolling windows, exact `rep[0..2]` per node).
#[expect(clippy::too_many_arguments)]
fn encode_group_optimal_dp(
    group: &[u8],
    dict: &LzPivcoDict,
    win: &mut WindowMatcher,
    opt_dp: &mut Vec<OptNode>,
    backtrack: &mut Vec<(usize, CandidateMatch)>,
    lit_price16: &[u32; 256],
    dict_only: bool,
    sink: &mut RawSeqSink<'_>,
) {
    const DP_WIN: usize = 4_096;
    const MAX_CHAIN_PROBES: usize = 8;

    if group.len() < 8 {
        sink.literals.extend_from_slice(group);
        return;
    }

    let use_win = !dict_only && group.len() > 24;
    let use_long = use_win && group.len() > 16_384;
    if use_win {
        win.reset_group(use_long, true);
    }

    if opt_dp.len() < DP_WIN + 1 {
        opt_dp.resize(DP_WIN + 1, OptNode::default());
    }

    let g_ptr = group.as_ptr();
    let dict_ptr = dict.bytes_padded.as_ptr();
    let dict_len = dict.dict_len;
    let fast_limit = group.len() - 8;

    let mut rep = [1usize, 4, 8];
    let mut anchor = 0usize;
    let mut w_start = 0usize;

    while w_start < group.len() {
        let w_end = (w_start + DP_WIN).min(group.len());
        let w_len = w_end - w_start;

        for node in &mut opt_dp[..=w_len] {
            node.cost = u32::MAX;
        }
        opt_dp[0] = OptNode {
            cost: 0,
            prev: 0,
            mlen: 0,
            v_off: 0,
            wire_off: 0,
            rep_idx: 255,
            lit_run: (w_start - anchor).min(u16::MAX as usize) as u16,
            rep: [rep[0] as u32, rep[1] as u32, rep[2] as u32],
        };

        let mut i = 0usize;
        while i < w_len {
            let pos = w_start + i;
            let cur_node = opt_dp[i];
            if cur_node.cost == u32::MAX {
                if use_win && pos <= fast_limit {
                    let c8 = unsafe { read_u64_le_ptr(g_ptr.add(pos)) };
                    win.insert_chain(c8, pos);
                    if use_long {
                        win.insert_long(c8, pos);
                    }
                }
                i += 1;
                continue;
            }

            // 1. Relax 1-byte literal transition `i -> i + 1`.
            let lit_pen = u32::from(cur_node.lit_run == 64 || cur_node.lit_run == 255) * 32;
            let next_lit_cost = cur_node.cost + lit_price16[usize::from(group[pos])] + lit_pen;
            if next_lit_cost < opt_dp[i + 1].cost {
                opt_dp[i + 1] = OptNode {
                    cost: next_lit_cost,
                    prev: i as u16,
                    mlen: 0,
                    v_off: 0,
                    wire_off: 0,
                    rep_idx: 255,
                    lit_run: cur_node.lit_run.saturating_add(1),
                    rep: cur_node.rep,
                };
            }

            if pos > fast_limit || i + MIN_MATCH > w_len {
                i += 1;
                continue;
            }

            let cur8 = unsafe { read_u64_le_ptr(g_ptr.add(pos)) };
            let w_rem = w_len - i;
            let node_rep = [
                cur_node.rep[0] as usize,
                cur_node.rep[1] as usize,
                cur_node.rep[2] as usize,
            ];

            // 2. Probe exact arrival `rep[0..3]` at `i`.
            let mut max_seen_len = MIN_MATCH - 1;

            for (r_idx, &r_off) in node_rep.iter().enumerate() {
                let r_mlen = probe_rep_at(group, pos, cur8, dict, dict_only, r_off).min(w_rem);
                if r_mlen >= MIN_MATCH {
                    let new_rep = next_rep_arr(cur_node.rep, r_off as u32, r_idx as u8);
                    for l in [MIN_MATCH, r_mlen.saturating_sub(1).max(MIN_MATCH), r_mlen] {
                        let mc = cur_node.cost + opt_match_cost16(l, r_off, true);
                        if mc < opt_dp[i + l].cost {
                            opt_dp[i + l] = OptNode {
                                cost: mc,
                                prev: i as u16,
                                mlen: l as u16,
                                v_off: r_off as u32,
                                wire_off: r_off as u32,
                                rep_idx: r_idx as u8,
                                lit_run: 0,
                                rep: new_rep,
                            };
                        }
                    }
                    max_seen_len = max_seen_len.max(r_mlen);
                }
            }

            if max_seen_len >= 36 {
                let jump = max_seen_len;
                for step_i in 0..jump {
                    let p = pos + step_i;
                    if use_win && p <= fast_limit {
                        let c8 = unsafe { read_u64_le_ptr(g_ptr.add(p)) };
                        win.insert_chain(c8, p);
                        if use_long {
                            win.insert_long(c8, p);
                        }
                    }
                }
                i += jump;
                continue;
            }

            let mut relax_explicit =
                |mlen_raw: usize, v_off: usize, wire_off: usize, prev_max: &mut usize| {
                    let mlen = mlen_raw.min(w_rem);
                    if mlen <= *prev_max && mlen < 8 {
                        return;
                    }
                    let new_rep = next_rep_arr(cur_node.rep, v_off as u32, 255);
                    let l_short = (*prev_max + 1).max(MIN_MATCH).min(mlen);
                    let l_penult = mlen.saturating_sub(1).max(l_short);
                    for l in [l_short, l_penult, mlen] {
                        if l == MIN_MATCH && wire_off > 8_192 {
                            continue;
                        }
                        let mc = cur_node.cost + opt_match_cost16(l, wire_off, false);
                        if mc < opt_dp[i + l].cost {
                            opt_dp[i + l] = OptNode {
                                cost: mc,
                                prev: i as u16,
                                mlen: l as u16,
                                v_off: v_off as u32,
                                wire_off: wire_off as u32,
                                rep_idx: 255,
                                lit_run: 0,
                                rep: new_rep,
                            };
                        }
                    }
                    if mlen > *prev_max {
                        *prev_max = mlen;
                    }
                };

            let mut best_exp_len = MIN_MATCH - 1;

            if use_win && pos >= MIN_MATCH {
                if use_long && !win.long_tab.is_empty() {
                    let (lh, ltag) = hash8_from_u64(cur8);
                    let le = win.long_tab[lh];
                    if le.epoch == win.epoch && le.tag16 == ltag {
                        let cur = le.pos as usize;
                        if cur < pos && pos - cur <= MAX_LZ_OFFSET {
                            let diff = unsafe { cur8 ^ read_u64_le_ptr(g_ptr.add(cur)) };
                            let tz = diff.trailing_zeros();
                            if tz >= 48 {
                                let mlen = if diff != 0 {
                                    (tz >> 3) as usize
                                } else {
                                    8 + common_prefix_len_fast(&group[cur + 8..], &group[pos + 8..])
                                };
                                let off = pos - cur;
                                relax_explicit(mlen, off, off, &mut best_exp_len);
                            }
                        }
                    }
                }

                let ch = ((cur8 as u32).wrapping_mul(0x9E37_79B1)
                    >> (32 - WindowMatcher::CHAIN_HASH_BITS)) as usize;
                let mut c_ep = win.chain_head_ep[ch];
                let mut c_pos = win.chain_head_pos[ch] as usize;
                let min_pos = pos.saturating_sub(WindowMatcher::CHAIN_RING_MASK);

                for _ in 0..MAX_CHAIN_PROBES {
                    if c_ep != win.epoch || c_pos >= pos || c_pos < min_pos {
                        break;
                    }
                    let off = pos - c_pos;
                    let diff = unsafe { cur8 ^ read_u64_le_ptr(g_ptr.add(c_pos)) };
                    let tz = diff.trailing_zeros();
                    if tz >= 40 || (tz >= 32 && off <= 8_192) {
                        let mlen = if diff != 0 {
                            (tz >> 3) as usize
                        } else {
                            8 + common_prefix_len_fast(&group[c_pos + 8..], &group[pos + 8..])
                        };
                        if mlen > best_exp_len {
                            relax_explicit(mlen, off, off, &mut best_exp_len);
                            if mlen >= 96 {
                                break;
                            }
                        }
                    }
                    let slot = c_pos & WindowMatcher::CHAIN_RING_MASK;
                    let next_ep = win.chain_prev_ep[slot];
                    let next_pos = win.chain_prev_pos[slot] as usize;
                    if next_pos >= c_pos {
                        break;
                    }
                    c_ep = next_ep;
                    c_pos = next_pos;
                }

                win.insert_chain(cur8, pos);
                if use_long {
                    win.insert_long(cur8, pos);
                }
            }

            // 4. Probe 16-way SIMD `DictBucket16`.
            if !dict.buckets.is_empty() && (dict_only || pos < MAX_LZ_OFFSET) && best_exp_len < 96 {
                let (_, dict_idx, tag8) = hash5_from_u64(cur8);
                let b = &dict.buckets[dict_idx];
                let byte5 = (cur8 >> 40) as u8;
                let rem_all = group.len() - pos;

                #[cfg(all(
                    target_arch = "aarch64",
                    target_feature = "neon",
                    target_endian = "little"
                ))]
                {
                    let (mut m6, mut m5_only) = unsafe { match_dict_bucket16_neon(b, tag8, byte5) };
                    while m6 != 0 {
                        let slot = (m6.trailing_zeros() >> 2) as usize;
                        m6 &= m6 - 1;
                        let dpos = usize::from(b.pos[slot]);
                        let dict_rel = dict_len - dpos;
                        let v_off = pos + dict_rel;
                        let w_off = if dict_only { dict_rel } else { v_off };
                        if w_off <= MAX_LZ_OFFSET {
                            let diff = unsafe { cur8 ^ read_u64_le_ptr(dict_ptr.add(dpos)) };
                            let tz = diff.trailing_zeros();
                            if tz >= 48 {
                                let max_d = dict_rel.min(rem_all);
                                let mlen = if diff != 0 {
                                    ((tz >> 3) as usize).min(max_d)
                                } else if max_d <= 8 {
                                    max_d
                                } else {
                                    8 + common_prefix_len_fast(
                                        &dict.bytes_padded[dpos + 8..dict_len],
                                        &group[pos + 8..],
                                    )
                                };
                                relax_explicit(mlen, v_off, w_off, &mut best_exp_len);
                            }
                        }
                    }
                    if best_exp_len < 5 {
                        while m5_only != 0 {
                            let slot = (m5_only.trailing_zeros() >> 2) as usize;
                            m5_only &= m5_only - 1;
                            let dpos = usize::from(b.pos[slot]);
                            let dict_rel = dict_len - dpos;
                            let v_off = pos + dict_rel;
                            let w_off = if dict_only { dict_rel } else { v_off };
                            if w_off <= MAX_LZ_OFFSET && dict_rel >= 5 {
                                let diff = unsafe { cur8 ^ read_u64_le_ptr(dict_ptr.add(dpos)) };
                                if diff.trailing_zeros() >= 40 {
                                    relax_explicit(5, v_off, w_off, &mut best_exp_len);
                                    break;
                                }
                            }
                        }
                    }
                }

                #[cfg(not(all(
                    target_arch = "aarch64",
                    target_feature = "neon",
                    target_endian = "little"
                )))]
                {
                    #[cfg(target_arch = "x86_64")]
                    let (mut m6, mut m5_only) = unsafe { match_dict_bucket16_sse2(b, tag8, byte5) };
                    #[cfg(not(target_arch = "x86_64"))]
                    let (mut m6, mut m5_only) = match_dict_bucket16_portable(b, tag8, byte5);

                    while m6 != 0 {
                        let slot = m6.trailing_zeros() as usize;
                        m6 &= m6 - 1;
                        let dpos = usize::from(b.pos[slot]);
                        let dict_rel = dict_len - dpos;
                        let v_off = pos + dict_rel;
                        let w_off = if dict_only { dict_rel } else { v_off };
                        if w_off <= MAX_LZ_OFFSET {
                            let diff = unsafe { cur8 ^ read_u64_le_ptr(dict_ptr.add(dpos)) };
                            let tz = diff.trailing_zeros();
                            if tz >= 48 {
                                let max_d = dict_rel.min(rem_all);
                                let mlen = if diff != 0 {
                                    ((tz >> 3) as usize).min(max_d)
                                } else if max_d <= 8 {
                                    max_d
                                } else {
                                    8 + common_prefix_len_fast(
                                        &dict.bytes_padded[dpos + 8..dict_len],
                                        &group[pos + 8..],
                                    )
                                };
                                relax_explicit(mlen, v_off, w_off, &mut best_exp_len);
                            }
                        }
                    }
                    if best_exp_len < 5 {
                        while m5_only != 0 {
                            let slot = m5_only.trailing_zeros() as usize;
                            m5_only &= m5_only - 1;
                            let dpos = usize::from(b.pos[slot]);
                            let dict_rel = dict_len - dpos;
                            let v_off = pos + dict_rel;
                            let w_off = if dict_only { dict_rel } else { v_off };
                            if w_off <= MAX_LZ_OFFSET && dict_rel >= 5 {
                                let diff = unsafe { cur8 ^ read_u64_le_ptr(dict_ptr.add(dpos)) };
                                if diff.trailing_zeros() >= 40 {
                                    relax_explicit(5, v_off, w_off, &mut best_exp_len);
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            if best_exp_len >= 24 {
                let jump = best_exp_len.min(w_rem);
                if use_win {
                    for step_i in 1..jump {
                        let p = pos + step_i;
                        if p <= fast_limit {
                            let c8 = unsafe { read_u64_le_ptr(g_ptr.add(p)) };
                            win.insert_chain(c8, p);
                            if use_long {
                                win.insert_long(c8, p);
                            }
                        }
                    }
                }
                i += jump;
            } else {
                i += 1;
            }
        }

        // Backtrack `[0 ..= w_len]` and emit exact non-overlapping sequences!
        backtrack.clear();
        let mut cur = w_len;
        while cur > 0 {
            let n = opt_dp[cur];
            if n.mlen == 0 {
                cur = n.prev as usize;
            } else {
                let start_i = n.prev as usize;
                let m = CandidateMatch {
                    len: n.mlen as usize,
                    v_offset: n.v_off as usize,
                    wire_offset: n.wire_off as usize,
                    rep_idx: (n.rep_idx < 3).then_some(n.rep_idx),
                };
                backtrack.push((w_start + start_i, m));
                cur = start_i;
            }
        }
        for &(m_pos, m) in backtrack.iter().rev() {
            if m.v_offset <= m_pos {
                sink.has_win_match = true;
            }
            sink.push_seq(&group[anchor..m_pos], m, &mut rep);
            anchor = m_pos + m.len;
        }

        w_start = w_end;
    }

    if anchor < group.len() {
        sink.literals.extend_from_slice(&group[anchor..]);
    }
}

// ============================================================================
// Columnar Encoder & Random-Access / Bulk Decoder (`LzPivcoColumn` v5)
// ============================================================================

impl LzPivcoColumn {
    /// Compresses a slice of byte/string rows using `opts`, automatically training a self-financing
    /// shared dictionary up to `opts.dict_size`.
    pub fn encode(rows: &[&[u8]], opts: LzPivcoOptions) -> Result<Self> {
        let cdict = LzPivcoDict::train(rows, opts.dict_size)?;
        let mut enc = LzPivcoEncoder::new();
        Self::encode_with_cdict(rows, &cdict, opts, &mut enc)
    }

    /// Compresses `rows` using raw `dict` bytes (`<= 32,768` bytes).
    pub fn encode_with_dict(rows: &[&[u8]], dict: Vec<u8>, opts: LzPivcoOptions) -> Result<Self> {
        let cdict = LzPivcoDict::from_bytes(dict)?;
        let mut enc = LzPivcoEncoder::new();
        Self::encode_with_cdict(rows, &cdict, opts, &mut enc)
    }

    /// Steady-state zero-reallocation encoder entry point using a pre-indexed [`LzPivcoDict`] and
    /// reusable [`LzPivcoEncoder`].
    pub fn encode_with_cdict(
        rows: &[&[u8]],
        cdict: &LzPivcoDict,
        mut opts: LzPivcoOptions,
        enc: &mut LzPivcoEncoder,
    ) -> Result<Self> {
        let num_rows = rows.len();
        let total_bytes: usize = rows.iter().map(|r| r.len()).sum();
        lz_ensure!(
            u32::try_from(num_rows).is_ok() && u32::try_from(total_bytes).is_ok(),
            "LzPivco column exceeds 4 GiB / u32::MAX rows"
        );
        let lit_qbits = estimate_lit_quarter_bits(rows);

        // `Auto` pilot (`group_rows == 0`): test 64 contiguous rows under `G = 1 (dict_only)` vs
        // `G = 16 (window + dict)` to detect local session bursts (`clustered_sessions`).
        if opts.group_rows == 0 {
            if num_rows <= 16 || total_bytes == 0 {
                opts.group_rows = 1;
                opts.dict_only = true;
            } else {
                let sample_n = num_rows.min(64);
                let sample = &rows[..sample_n];
                enc.clear_raw();
                {
                    let mut sink1 = RawSeqSink {
                        literals: &mut enc.literals,
                        raw_ll: &mut enc.raw_ll,
                        raw_ml: &mut enc.raw_ml,
                        raw_of_kind: &mut enc.raw_of_kind,
                        raw_off: &mut enc.raw_off,
                        has_win_match: false,
                    };
                    for &r in sample {
                        encode_group_lz(
                            r,
                            cdict,
                            &mut enc.win,
                            true,
                            false,
                            false,
                            lit_qbits,
                            &mut sink1,
                        );
                    }
                }
                let est_row = (enc.literals.len() as u64 * lit_qbits as u64) / 32
                    + (enc.raw_ll.len() as u64) * 2
                    + (sample_n as u64) * 2;

                enc.clear_raw();
                for chunk in sample.chunks(16) {
                    enc.group_buf.clear();
                    for &r in chunk {
                        enc.group_buf.extend_from_slice(r);
                    }
                    let mut sink16 = RawSeqSink {
                        literals: &mut enc.literals,
                        raw_ll: &mut enc.raw_ll,
                        raw_ml: &mut enc.raw_ml,
                        raw_of_kind: &mut enc.raw_of_kind,
                        raw_off: &mut enc.raw_off,
                        has_win_match: false,
                    };
                    encode_group_lz(
                        &enc.group_buf,
                        cdict,
                        &mut enc.win,
                        false,
                        false,
                        false,
                        lit_qbits,
                        &mut sink16,
                    );
                }
                let est_g16 = (enc.literals.len() as u64 * lit_qbits as u64) / 32
                    + (enc.raw_ll.len() as u64) * 2
                    + (sample_n as u64);

                if est_g16 * 100 < est_row * 86 {
                    opts.group_rows = 16;
                    opts.dict_only = false;
                    opts.pha_enabled = false;
                    opts.pivco_block_size = 2_048;
                } else {
                    opts.group_rows = 1;
                    opts.dict_only = true;
                }
            }
        }

        let group_rows = opts.group_rows.max(1);
        let dict_only = opts.dict_only && group_rows == 1;
        let lit_bopts = opts.lit_byte_opts();
        let seq_bopts = opts.seq_byte_opts();
        let (common_prefix, lcp_padded, all_rows_gt_lcp) = compute_column_lcp(rows);
        let lcp_len = common_prefix.len();

        enc.clear_raw();
        enc.literals.reserve(total_bytes / 2);
        enc.raw_ll.reserve(total_bytes / 16);
        enc.raw_ml.reserve(total_bytes / 16);
        enc.raw_of_kind.reserve(total_bytes / 16);
        enc.raw_off.reserve(total_bytes / 16);

        let mut has_win_match = false;
        let opt_lit_price16 = if opts.optimal_parsing {
            build_column_lit_price16(rows, lcp_len, lit_qbits)
        } else {
            [0u32; 256]
        };

        if group_rows == 1 {
            let mut checkpoints = Vec::with_capacity(num_rows.div_ceil(ROW_CHECKPOINT_STRIDE) + 1);
            let mut row_sc = Vec::with_capacity(num_rows);
            let mut row_lc = Vec::with_capacity(num_rows);
            let mut split_escapes = Vec::new();
            let mut compact_escape_cnt = 0usize;

            for (r_idx, &full_row) in rows.iter().enumerate() {
                if r_idx == 64 && num_rows >= 512 {
                    let sample_stripped: u64 =
                        rows[..64].iter().map(|r| (r.len() - lcp_len) as u64).sum();
                    if sample_stripped > 0 {
                        let amort_dict = (cdict.dict_len as u64 * 64) / (num_rows as u64);
                        let est_lz = amort_dict
                            + (enc.literals.len() as u64 * lit_qbits as u64) / 32
                            + (enc.raw_ll.len() as u64 * 3) / 2
                            + 72;
                        let est_pure = (sample_stripped * lit_qbits as u64) / 32 + 36;
                        if est_lz > est_pure {
                            return Self::encode_pure_literals(rows, total_bytes, lit_bopts, enc);
                        }
                    }
                }

                if r_idx % ROW_CHECKPOINT_STRIDE == 0 {
                    checkpoints.push(RowCheckpoint {
                        seq_base: enc.raw_ll.len() as u32,
                        lit_base: enc.literals.len() as u32,
                        extra_of_base: 0,
                        extra_tok_base: 0,
                    });
                }
                let row = &full_row[lcp_len..];
                let seq_before = enc.raw_ll.len();
                let lit_before = enc.literals.len();
                {
                    let mut sink = RawSeqSink {
                        literals: &mut enc.literals,
                        raw_ll: &mut enc.raw_ll,
                        raw_ml: &mut enc.raw_ml,
                        raw_of_kind: &mut enc.raw_of_kind,
                        raw_off: &mut enc.raw_off,
                        has_win_match,
                    };
                    if opts.optimal_parsing {
                        encode_group_optimal_dp(
                            row,
                            cdict,
                            &mut enc.win,
                            &mut enc.opt_dp,
                            &mut enc.opt_backtrack,
                            &opt_lit_price16,
                            dict_only,
                            &mut sink,
                        );
                    } else {
                        encode_group_lz(
                            row,
                            cdict,
                            &mut enc.win,
                            dict_only,
                            opts.lazy_matching,
                            false,
                            lit_qbits,
                            &mut sink,
                        );
                    }
                    has_win_match = sink.has_win_match;
                }

                let sc = enc.raw_ll.len() - seq_before;
                let lc = enc.literals.len() - lit_before;
                if sc >= 7 || lc >= 32 {
                    compact_escape_cnt += 1;
                }
                if sc >= 255 || lc >= 255 {
                    row_sc.push(if sc >= 255 { 0xFF } else { sc as u8 });
                    row_lc.push(if lc >= 255 { 0xFF } else { lc as u8 });
                    split_escapes.push((r_idx as u32, sc as u32, lc as u32));
                } else {
                    row_sc.push(sc as u8);
                    row_lc.push(lc as u8);
                }
            }

            let num_seqs = enc.raw_ll.len();
            let total_lits = enc.literals.len();

            checkpoints.push(RowCheckpoint {
                seq_base: num_seqs as u32,
                lit_base: total_lits as u32,
                extra_of_base: 0,
                extra_tok_base: 0,
            });

            let mut extra_of = Vec::new();
            let (hot_offsets, num_hot_offsets, hot_u16) = pack_offsets_v5(
                &enc.raw_of_kind,
                &enc.raw_off,
                &mut enc.off_to_hot,
                &mut enc.seq_of_buf,
                &mut extra_of,
            );
            let seq_of =
                ByteStream::encode_adaptive(&enc.seq_of_buf, seq_bopts, 2, &mut enc.byte_enc)?;
            let lengths = build_seq_lengths_v5(enc, seq_bopts)?;

            // Populate checkpoint `extra_of_base` and `extra_tok_base` in one O(num_seqs) pass!
            if !extra_of.is_empty() {
                let mut cur_eo = 0u32;
                let mut prev_s = 0usize;
                for cp in &mut checkpoints {
                    let s = cp.seq_base as usize;
                    cur_eo += sum_of_extra_bytes(&enc.seq_of_buf[prev_s..s]) as u32;
                    cp.extra_of_base = cur_eo;
                    prev_s = s;
                }
            }
            if lengths.has_extra_tok() {
                let mut cur_et = 0u32;
                let mut prev_s = 0usize;
                for cp in &mut checkpoints {
                    let s = cp.seq_base as usize;
                    cur_et += sum_tok_extra_bytes(&enc.seq_tok_buf[prev_s..s]) as u32;
                    cp.extra_tok_base = cur_et;
                    prev_s = s;
                }
            }

            let compact_bytes = num_rows + compact_escape_cnt * 12;
            let split_bytes = num_rows * 2 + split_escapes.len() * 12;
            let index = if compact_bytes <= split_bytes {
                let mut row_meta = Vec::with_capacity(num_rows);
                let mut long_row_meta = Vec::with_capacity(compact_escape_cnt);
                let mut sp_idx = 0usize;
                for r in 0..num_rows {
                    let (sc, lc) = if row_sc[r] == 0xFF || row_lc[r] == 0xFF {
                        let (_, s, l) = split_escapes[sp_idx];
                        sp_idx += 1;
                        (s as usize, l as usize)
                    } else {
                        (usize::from(row_sc[r]), usize::from(row_lc[r]))
                    };
                    if sc < 7 && lc < 32 {
                        row_meta.push(((sc as u8) << 5) | (lc as u8));
                    } else {
                        row_meta.push(0xFF);
                        long_row_meta.push((r as u32, sc as u32, lc as u32));
                    }
                }
                IndexLayout::PerRowCompact {
                    checkpoints,
                    row_meta,
                    long_row_meta,
                }
            } else {
                IndexLayout::PerRowSplit {
                    checkpoints,
                    row_sc,
                    row_lc,
                    long_row_meta: split_escapes,
                }
            };

            let literals =
                ByteStream::encode_adaptive(&enc.literals, lit_bopts, 2, &mut enc.byte_enc)?;
            let head_post_lcp = build_optional_head_index(rows, lcp_len, &mut enc.byte_enc)?;

            let mut dict_padded = cdict.as_bytes().to_vec();
            let dict_len = dict_padded.len();
            dict_padded.resize(dict_len + WILDCOPY_SLACK, 0);

            let col = Self {
                col_id: NEXT_COLUMN_ID.fetch_add(1, Ordering::Relaxed),
                num_rows,
                total_bytes,
                num_seqs,
                total_lits,
                dict_only,
                has_win_match,
                all_rows_gt_lcp,
                common_prefix,
                lcp_padded,
                head_post_lcp,
                dict_padded,
                dict_len,
                literals,
                lengths,
                seq_of,
                hot_offsets,
                num_hot_offsets,
                hot_u16,
                extra_of,
                index,
            };

            if total_bytes > 0 {
                let col_wire = col.compressed_size_with_dict();
                let stripped_bytes = total_bytes.saturating_sub(num_rows * lcp_len);
                let est_pure =
                    (stripped_bytes as u64 * lit_qbits as u64) / 32 + (num_rows as u64) + 32;
                if should_try_pure_fixed(rows, col_wire)
                    || (col_wire as u64) > est_pure + (est_pure / 16)
                {
                    let pure = Self::encode_pure_literals(rows, total_bytes, lit_bopts, enc)?;
                    if pure.compressed_size_with_dict() < col_wire {
                        return Ok(pure);
                    }
                }
            }

            Ok(col)
        } else {
            let num_groups = num_rows.div_ceil(group_rows);
            let mut groups = Vec::with_capacity(num_groups + 1);
            let mut row_lens_raw = Vec::with_capacity(num_rows);
            let mut long_row_lens = Vec::new();
            let mut out_cursor = 0usize;

            for (r_idx, &row) in rows.iter().enumerate() {
                if row.len() >= 255 {
                    row_lens_raw.push(255);
                    long_row_lens.push((r_idx as u32, row.len() as u32));
                } else {
                    row_lens_raw.push(row.len() as u8);
                }
            }

            let mut pilot_checked = false;
            let mut sampled_rows = 0usize;
            for chunk in rows.chunks(group_rows) {
                if !pilot_checked && sampled_rows >= 64 && num_rows >= 512 && group_rows <= 128 {
                    pilot_checked = true;
                    let sample_stripped: u64 = rows[..sampled_rows]
                        .iter()
                        .map(|r| r.len().saturating_sub(lcp_len) as u64)
                        .sum();
                    if sample_stripped > 0 {
                        let amort_dict =
                            (cdict.dict_len as u64 * (sampled_rows as u64)) / (num_rows as u64);
                        let est_lz = amort_dict
                            + (enc.literals.len() as u64 * lit_qbits as u64) / 32
                            + (enc.raw_ll.len() as u64 * 3) / 2
                            + 32;
                        let est_pure =
                            (sample_stripped * lit_qbits as u64) / 32 + (sampled_rows as u64);
                        if est_lz > est_pure {
                            return Self::encode_pure_literals(rows, total_bytes, lit_bopts, enc);
                        }
                    }
                }
                groups.push(GroupHeader {
                    seq: enc.raw_ll.len() as u32,
                    lit: enc.literals.len() as u32,
                    out: out_cursor as u32,
                    extra_of: 0,
                    extra_tok: 0,
                });
                enc.group_buf.clear();
                for &r in chunk {
                    enc.group_buf.extend_from_slice(r);
                }
                let mut sink = RawSeqSink {
                    literals: &mut enc.literals,
                    raw_ll: &mut enc.raw_ll,
                    raw_ml: &mut enc.raw_ml,
                    raw_of_kind: &mut enc.raw_of_kind,
                    raw_off: &mut enc.raw_off,
                    has_win_match,
                };
                if opts.optimal_parsing {
                    encode_group_optimal_dp(
                        &enc.group_buf,
                        cdict,
                        &mut enc.win,
                        &mut enc.opt_dp,
                        &mut enc.opt_backtrack,
                        &opt_lit_price16,
                        false,
                        &mut sink,
                    );
                } else {
                    encode_group_lz(
                        &enc.group_buf,
                        cdict,
                        &mut enc.win,
                        false,
                        opts.lazy_matching,
                        true,
                        lit_qbits,
                        &mut sink,
                    );
                }
                has_win_match = sink.has_win_match;
                out_cursor += enc.group_buf.len();
                sampled_rows += chunk.len();
            }
            groups.push(GroupHeader {
                seq: enc.raw_ll.len() as u32,
                lit: enc.literals.len() as u32,
                out: out_cursor as u32,
                extra_of: 0,
                extra_tok: 0,
            });

            let num_seqs = enc.raw_ll.len();
            let total_lits = enc.literals.len();

            let mut extra_of = Vec::new();
            let (hot_offsets, num_hot_offsets, hot_u16) = pack_offsets_v5(
                &enc.raw_of_kind,
                &enc.raw_off,
                &mut enc.off_to_hot,
                &mut enc.seq_of_buf,
                &mut extra_of,
            );
            let seq_of =
                ByteStream::encode_adaptive(&enc.seq_of_buf, seq_bopts, 2, &mut enc.byte_enc)?;
            let lengths = build_seq_lengths_v5(enc, seq_bopts)?;

            if !extra_of.is_empty() {
                let mut cur_eo = 0u32;
                let mut prev_s = 0usize;
                for gh in &mut groups {
                    let s = gh.seq as usize;
                    cur_eo += sum_of_extra_bytes(&enc.seq_of_buf[prev_s..s]) as u32;
                    gh.extra_of = cur_eo;
                    prev_s = s;
                }
            }
            if lengths.has_extra_tok() {
                let mut cur_et = 0u32;
                let mut prev_s = 0usize;
                for gh in &mut groups {
                    let s = gh.seq as usize;
                    cur_et += sum_tok_extra_bytes(&enc.seq_tok_buf[prev_s..s]) as u32;
                    gh.extra_tok = cur_et;
                    prev_s = s;
                }
            }

            let rlen_opts = ByteOptions::ph().with_block_size(512);
            let row_lens =
                ByteStream::encode_adaptive(&row_lens_raw, rlen_opts, 20, &mut enc.byte_enc)?;
            let index = IndexLayout::Grouped {
                group_rows,
                groups,
                row_lens,
                long_row_lens,
            };

            let mut dict_padded = cdict.as_bytes().to_vec();
            let dict_len = dict_padded.len();
            dict_padded.resize(dict_len + WILDCOPY_SLACK, 0);
            let head_post_lcp = build_optional_head_index(rows, lcp_len, &mut enc.byte_enc)?;
            let literals =
                ByteStream::encode_adaptive(&enc.literals, lit_bopts, 2, &mut enc.byte_enc)?;

            let col = Self {
                col_id: NEXT_COLUMN_ID.fetch_add(1, Ordering::Relaxed),
                num_rows,
                total_bytes,
                num_seqs,
                total_lits,
                dict_only: false,
                has_win_match,
                all_rows_gt_lcp,
                common_prefix,
                lcp_padded,
                head_post_lcp,
                dict_padded,
                dict_len,
                literals,
                lengths,
                seq_of,
                hot_offsets,
                num_hot_offsets,
                hot_u16,
                extra_of,
                index,
            };

            // For bounded random-access groups (`G <= 128`) on short fixed-width rows (e.g. UUIDv4),
            // switch to `PureLiteralsFixed` Template Projection if it is strictly smaller on wire!
            if group_rows <= 128 && total_bytes > 0 {
                let col_wire = col.compressed_size_with_dict();
                if should_try_pure_fixed(rows, col_wire) {
                    let pure = Self::encode_pure_literals(rows, total_bytes, lit_bopts, enc)?;
                    if pure.compressed_size_with_dict() < col_wire {
                        return Ok(pure);
                    }
                }
            }

            Ok(col)
        }
    }

    fn encode_pure_literals(
        rows: &[&[u8]],
        total_bytes: usize,
        lit_bopts: ByteOptions,
        enc: &mut LzPivcoEncoder,
    ) -> Result<Self> {
        let num_rows = rows.len();
        let (common_prefix, lcp_padded, all_rows_gt_lcp) = compute_column_lcp(rows);
        let lcp_len = common_prefix.len();
        enc.group_buf.clear();

        let fixed_len = rows.first().map(|r| r.len());
        let all_same_len = fixed_len.is_none_or(|fl| rows.iter().all(|r| r.len() == fl));

        let (index, head_post_lcp, total_lits) = if all_same_len {
            let rlen = fixed_len.unwrap_or(0);
            if num_rows >= 8 && (1..=256).contains(&rlen) {
                let row0 = rows[0];
                let mut varies = [false; 256];
                for &r in &rows[1..] {
                    let mut j = 0usize;
                    while j + 8 <= rlen {
                        let d = unsafe {
                            read_u64_le_ptr(row0.as_ptr().add(j))
                                ^ read_u64_le_ptr(r.as_ptr().add(j))
                        };
                        if d != 0 {
                            for b in 0..8 {
                                if ((d >> (b * 8)) & 0xFF) != 0 {
                                    varies[j + b] = true;
                                }
                            }
                        }
                        j += 8;
                    }
                    while j < rlen {
                        if r[j] != row0[j] {
                            varies[j] = true;
                        }
                        j += 1;
                    }
                }
                let n_invar = (0..rlen).filter(|&j| !varies[j]).count();
                if n_invar >= 2 {
                    let template = row0.to_vec();
                    // Strided per-lane entropy classification (`RawVar` >= 7.5b uniform vs `CompVar`):
                    let mut raw_lane = [false; 256];
                    if num_rows >= 256 {
                        let samp_step = (num_rows / 512).max(1);
                        let mut samp_n = 0usize;
                        let mut pos_hist = vec![0u16; rlen * 256];
                        for &r in rows.iter().step_by(samp_step).take(512) {
                            for (j, &b) in r.iter().enumerate() {
                                if varies[j] {
                                    pos_hist[j * 256 + usize::from(b)] += 1;
                                }
                            }
                            samp_n += 1;
                        }
                        if samp_n >= 256 {
                            for j in 0..rlen {
                                if !varies[j] {
                                    continue;
                                }
                                let h = &pos_hist[j * 256..(j + 1) * 256];
                                let mut distinct = 0usize;
                                let mut max_c = 0u16;
                                for &c in h {
                                    if c > 0 {
                                        distinct += 1;
                                        if c > max_c {
                                            max_c = c;
                                        }
                                    }
                                }
                                if distinct >= 160 && usize::from(max_c) * 20 < samp_n {
                                    raw_lane[j] = true;
                                }
                            }
                        }
                    }

                    let head_detached =
                        lcp_len < rlen && varies[lcp_len] && !raw_lane[lcp_len] && num_rows >= 32;
                    let head_opt = if head_detached {
                        let head_col: Vec<u8> = rows.iter().map(|r| r[lcp_len]).collect();
                        let eb = EncodedBytes::encode(&head_col, op_ph_head_opts())?;
                        Some(Box::new(eb))
                    } else {
                        None
                    };
                    let var_positions: Vec<u8> = (0..rlen)
                        .filter(|&j| varies[j] && !raw_lane[j] && (!head_detached || j != lcp_len))
                        .map(|j| j as u8)
                        .collect();
                    let raw_positions: Vec<u8> = (0..rlen)
                        .filter(|&j| varies[j] && raw_lane[j])
                        .map(|j| j as u8)
                        .collect();
                    let var_runs = build_var_runs(&var_positions);
                    let raw_runs = build_var_runs(&raw_positions);
                    let vlen = num_rows * var_positions.len();
                    enc.group_buf.resize(vlen, 0);
                    if !var_runs.is_empty() {
                        let g_ptr = enc.group_buf.as_mut_ptr();
                        let mut wp = 0usize;
                        for &r in rows {
                            let rp = r.as_ptr();
                            for &(off, len) in &var_runs {
                                let d = usize::from(off);
                                let l = usize::from(len);
                                unsafe {
                                    core::ptr::copy_nonoverlapping(rp.add(d), g_ptr.add(wp), l);
                                }
                                wp += l;
                            }
                        }
                    }
                    let rlen_raw = num_rows * raw_positions.len();
                    let mut raw_var_bytes = vec![0u8; rlen_raw];
                    if !raw_runs.is_empty() {
                        let rw_ptr = raw_var_bytes.as_mut_ptr();
                        let mut wp = 0usize;
                        for &r in rows {
                            let rp = r.as_ptr();
                            for &(off, len) in &raw_runs {
                                let d = usize::from(off);
                                let l = usize::from(len);
                                unsafe {
                                    core::ptr::copy_nonoverlapping(rp.add(d), rw_ptr.add(wp), l);
                                }
                                wp += l;
                            }
                        }
                    }
                    (
                        IndexLayout::PureLiteralsFixed {
                            row_len: rlen as u32,
                            template,
                            var_positions,
                            var_runs,
                            raw_positions,
                            raw_runs,
                            raw_var_bytes,
                            head_detached,
                        },
                        head_opt,
                        vlen,
                    )
                } else {
                    enc.group_buf.reserve(total_bytes);
                    for &r in rows {
                        enc.group_buf.extend_from_slice(r);
                    }
                    let head_opt = build_optional_head_index(rows, lcp_len, &mut enc.byte_enc)?;
                    (
                        IndexLayout::PureLiteralsFixed {
                            row_len: rlen as u32,
                            template: Vec::new(),
                            var_positions: Vec::new(),
                            var_runs: Vec::new(),
                            raw_positions: Vec::new(),
                            raw_runs: Vec::new(),
                            raw_var_bytes: Vec::new(),
                            head_detached: false,
                        },
                        head_opt,
                        total_bytes,
                    )
                }
            } else {
                enc.group_buf.reserve(total_bytes);
                for &r in rows {
                    enc.group_buf.extend_from_slice(r);
                }
                let head_opt = build_optional_head_index(rows, lcp_len, &mut enc.byte_enc)?;
                (
                    IndexLayout::PureLiteralsFixed {
                        row_len: rlen as u32,
                        template: Vec::new(),
                        var_positions: Vec::new(),
                        var_runs: Vec::new(),
                        raw_positions: Vec::new(),
                        raw_runs: Vec::new(),
                        raw_var_bytes: Vec::new(),
                        head_detached: false,
                    },
                    head_opt,
                    total_bytes,
                )
            }
        } else {
            enc.group_buf.reserve(total_bytes);
            let mut byte_checkpoints = Vec::with_capacity(num_rows.div_ceil(ROW_CHECKPOINT_STRIDE));
            let mut row_lens = Vec::with_capacity(num_rows);
            let mut long_row_lens = Vec::new();
            for (r_idx, &r) in rows.iter().enumerate() {
                if r_idx % ROW_CHECKPOINT_STRIDE == 0 {
                    byte_checkpoints.push(enc.group_buf.len() as u32);
                }
                enc.group_buf.extend_from_slice(r);
                if r.len() >= 255 {
                    row_lens.push(0xFF);
                    long_row_lens.push((r_idx as u32, r.len() as u32));
                } else {
                    row_lens.push(r.len() as u8);
                }
            }
            let head_opt = build_optional_head_index(rows, lcp_len, &mut enc.byte_enc)?;
            (
                IndexLayout::PureLiteralsVar {
                    byte_checkpoints,
                    row_lens,
                    long_row_lens,
                },
                head_opt,
                total_bytes,
            )
        };

        let pure_lits =
            ByteStream::encode_adaptive(&enc.group_buf, lit_bopts, 2, &mut enc.byte_enc)?;
        Ok(Self {
            col_id: NEXT_COLUMN_ID.fetch_add(1, Ordering::Relaxed),
            num_rows,
            total_bytes,
            num_seqs: 0,
            total_lits,
            dict_only: true,
            has_win_match: false,
            all_rows_gt_lcp,
            common_prefix,
            lcp_padded,
            head_post_lcp,
            dict_padded: vec![0u8; WILDCOPY_SLACK],
            dict_len: 0,
            literals: pure_lits,
            lengths: SeqLengths::Fused {
                codebook: Vec::new(),
                fast_lut: Box::new([0u16; 256]),
                tok: ByteStream::Raw(Vec::new()),
                extra_tok: Vec::new(),
            },
            seq_of: ByteStream::Raw(Vec::new()),
            hot_offsets: Box::new([0u32; MAX_HOT_OFFSETS]),
            num_hot_offsets: 0,
            hot_u16: true,
            extra_of: Vec::new(),
            index,
        })
    }

    /// Column-wide longest common prefix (`<= 255` bytes) shared by every row in the column.
    #[inline]
    #[must_use]
    pub fn common_prefix(&self) -> &[u8] {
        &self.common_prefix
    }

    /// Number of encoded rows.
    #[inline]
    #[must_use]
    pub const fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Total uncompressed bytes across all rows.
    #[inline]
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Number of LZ sequences emitted across the column.
    #[inline]
    #[must_use]
    pub const fn num_seqs(&self) -> usize {
        self.num_seqs
    }

    /// Shared dictionary bytes.
    #[inline]
    #[must_use]
    pub fn dict(&self) -> &[u8] {
        &self.dict_padded[..self.dict_len]
    }

    /// Exact serialized byte count of [`Self::to_bytes`], **including** the 25B `LZPC` header,
    /// shared dictionary, all PIVCO trees, hot-offset/codebook tables, side-arrays, and index.
    #[must_use]
    pub fn compressed_size_with_dict(&self) -> usize {
        self.dict_len + self.compressed_size_without_dict()
    }

    /// Exact serialized byte count of [`Self::to_bytes`] **excluding** the shared dictionary.
    #[must_use]
    pub fn compressed_size_without_dict(&self) -> usize {
        let hot_bytes = self.num_hot_offsets * if self.hot_u16 { 2 } else { 4 };
        let has_eo = !self.extra_of.is_empty();
        let has_et = self.lengths.has_extra_tok();
        let eo_bytes = if has_eo { 4 + self.extra_of.len() } else { 0 };
        let seq_bytes = if self.num_seqs > 0 {
            self.seq_of.wire_bytes() + self.lengths.wire_bytes(has_et)
        } else {
            0
        };
        26 + self.common_prefix.len()
            + head_index_wire_bytes(self.head_post_lcp.as_deref())
            + hot_bytes
            + eo_bytes
            + self.literals.wire_bytes()
            + seq_bytes
            + self.index.wire_bytes(has_eo, has_et)
    }

    /// Serializes this [`LzPivcoColumn`] into a self-contained `LZPC` binary wire buffer.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let has_eo = !self.extra_of.is_empty();
        let has_et = self.lengths.has_extra_tok();
        let has_head = self.head_post_lcp.is_some();
        let flags = u8::from(self.dict_only)
            | (u8::from(self.has_win_match) << 1)
            | (u8::from(self.hot_u16) << 2)
            | (u8::from(has_eo) << 3)
            | (u8::from(has_et) << 4)
            | (u8::from(has_head) << 5)
            | (u8::from(self.all_rows_gt_lcp) << 6);

        let mut out = Vec::with_capacity(self.compressed_size_with_dict());
        out.extend_from_slice(&LZPC_MAGIC);
        out.push(LZPC_VERSION);
        out.push(flags);
        out.push(self.num_hot_offsets as u8);
        out.push(self.common_prefix.len() as u8);
        out.extend_from_slice(&(self.dict_len as u16).to_le_bytes());
        out.extend_from_slice(&(self.num_rows as u32).to_le_bytes());
        out.extend_from_slice(&(self.total_bytes as u32).to_le_bytes());
        out.extend_from_slice(&(self.num_seqs as u32).to_le_bytes());
        out.extend_from_slice(&(self.total_lits as u32).to_le_bytes());

        out.extend_from_slice(&self.common_prefix);
        out.extend_from_slice(self.dict());
        if let Some(head_eb) = &self.head_post_lcp {
            let eb_bytes = head_eb.to_bytes()?;
            out.extend_from_slice(&(eb_bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(&eb_bytes);
        }
        for i in 0..self.num_hot_offsets {
            if self.hot_u16 {
                out.extend_from_slice(&(self.hot_offsets[i] as u16).to_le_bytes());
            } else {
                out.extend_from_slice(&self.hot_offsets[i].to_le_bytes());
            }
        }
        if has_eo {
            out.extend_from_slice(&(self.extra_of.len() as u32).to_le_bytes());
            out.extend_from_slice(&self.extra_of);
        }

        self.literals.write_to(&mut out)?;
        if self.num_seqs > 0 {
            self.seq_of.write_to(&mut out)?;
            match &self.lengths {
                SeqLengths::Fused {
                    codebook,
                    tok,
                    extra_tok,
                    ..
                } => {
                    out.push(0);
                    out.push(codebook.len() as u8);
                    for &(ll_b, ml_b) in codebook {
                        out.push(ll_b);
                        out.push(ml_b);
                    }
                    tok.write_to(&mut out)?;
                    if has_et {
                        out.extend_from_slice(&(extra_tok.len() as u32).to_le_bytes());
                        out.extend_from_slice(extra_tok);
                    }
                }
                SeqLengths::Split {
                    ll,
                    ml,
                    long_ll,
                    long_ml,
                } => {
                    out.push(1);
                    ll.write_to(&mut out)?;
                    ml.write_to(&mut out)?;
                    out.extend_from_slice(&(long_ll.len() as u32).to_le_bytes());
                    for &(idx, val) in long_ll {
                        out.extend_from_slice(&idx.to_le_bytes());
                        out.extend_from_slice(&val.to_le_bytes());
                    }
                    out.extend_from_slice(&(long_ml.len() as u32).to_le_bytes());
                    for &(idx, val) in long_ml {
                        out.extend_from_slice(&idx.to_le_bytes());
                        out.extend_from_slice(&val.to_le_bytes());
                    }
                }
            }
        }

        match &self.index {
            IndexLayout::PureLiteralsFixed {
                row_len,
                template,
                var_positions,
                raw_positions,
                raw_var_bytes,
                head_detached,
                ..
            } => {
                if template.is_empty() {
                    out.push(0);
                    out.extend_from_slice(&row_len.to_le_bytes());
                } else if raw_positions.is_empty() {
                    out.push(5);
                    out.extend_from_slice(&(*row_len as u16).to_le_bytes());
                    out.push(u8::from(*head_detached));
                    out.extend_from_slice(template);
                    out.extend_from_slice(&(var_positions.len() as u16).to_le_bytes());
                    out.extend_from_slice(var_positions);
                } else {
                    out.push(6);
                    out.extend_from_slice(&(*row_len as u16).to_le_bytes());
                    out.push(u8::from(*head_detached));
                    out.extend_from_slice(template);
                    out.extend_from_slice(&(var_positions.len() as u16).to_le_bytes());
                    out.extend_from_slice(var_positions);
                    out.extend_from_slice(&(raw_positions.len() as u16).to_le_bytes());
                    out.extend_from_slice(raw_positions);
                    out.extend_from_slice(&(raw_var_bytes.len() as u32).to_le_bytes());
                    out.extend_from_slice(raw_var_bytes);
                }
            }
            IndexLayout::PureLiteralsVar {
                byte_checkpoints,
                row_lens,
                long_row_lens,
            } => {
                out.push(1);
                for &cp in byte_checkpoints {
                    out.extend_from_slice(&cp.to_le_bytes());
                }
                out.extend_from_slice(row_lens);
                out.extend_from_slice(&(long_row_lens.len() as u32).to_le_bytes());
                for &(r, l) in long_row_lens {
                    out.extend_from_slice(&r.to_le_bytes());
                    out.extend_from_slice(&l.to_le_bytes());
                }
            }
            IndexLayout::PerRowCompact {
                checkpoints,
                row_meta,
                long_row_meta,
            } => {
                out.push(2);
                for cp in checkpoints {
                    out.extend_from_slice(&cp.seq_base.to_le_bytes());
                    out.extend_from_slice(&cp.lit_base.to_le_bytes());
                    if has_eo {
                        out.extend_from_slice(&cp.extra_of_base.to_le_bytes());
                    }
                    if has_et {
                        out.extend_from_slice(&cp.extra_tok_base.to_le_bytes());
                    }
                }
                out.extend_from_slice(row_meta);
                out.extend_from_slice(&(long_row_meta.len() as u32).to_le_bytes());
                for &(r, s, l) in long_row_meta {
                    out.extend_from_slice(&r.to_le_bytes());
                    out.extend_from_slice(&s.to_le_bytes());
                    out.extend_from_slice(&l.to_le_bytes());
                }
            }
            IndexLayout::PerRowSplit {
                checkpoints,
                row_sc,
                row_lc,
                long_row_meta,
            } => {
                out.push(3);
                for cp in checkpoints {
                    out.extend_from_slice(&cp.seq_base.to_le_bytes());
                    out.extend_from_slice(&cp.lit_base.to_le_bytes());
                    if has_eo {
                        out.extend_from_slice(&cp.extra_of_base.to_le_bytes());
                    }
                    if has_et {
                        out.extend_from_slice(&cp.extra_tok_base.to_le_bytes());
                    }
                }
                out.extend_from_slice(row_sc);
                out.extend_from_slice(row_lc);
                out.extend_from_slice(&(long_row_meta.len() as u32).to_le_bytes());
                for &(r, s, l) in long_row_meta {
                    out.extend_from_slice(&r.to_le_bytes());
                    out.extend_from_slice(&s.to_le_bytes());
                    out.extend_from_slice(&l.to_le_bytes());
                }
            }
            IndexLayout::Grouped {
                group_rows,
                groups,
                row_lens,
                long_row_lens,
            } => {
                out.push(4);
                out.extend_from_slice(&(*group_rows as u64).to_le_bytes());
                out.extend_from_slice(&(groups.len() as u32).to_le_bytes());
                for gh in groups {
                    out.extend_from_slice(&gh.seq.to_le_bytes());
                    out.extend_from_slice(&gh.lit.to_le_bytes());
                    out.extend_from_slice(&gh.out.to_le_bytes());
                    if has_eo {
                        out.extend_from_slice(&gh.extra_of.to_le_bytes());
                    }
                    if has_et {
                        out.extend_from_slice(&gh.extra_tok.to_le_bytes());
                    }
                }
                row_lens.write_to(&mut out)?;
                out.extend_from_slice(&(long_row_lens.len() as u32).to_le_bytes());
                for &(r, l) in long_row_lens {
                    out.extend_from_slice(&r.to_le_bytes());
                    out.extend_from_slice(&l.to_le_bytes());
                }
            }
        }
        Ok(out)
    }

    /// Deserializes and validates an [`LzPivcoColumn`] produced by [`Self::to_bytes`].
    pub fn from_bytes(wire: &[u8]) -> Result<Self> {
        let read_u32 = |w: &[u8], c: &mut usize| -> Result<u32> {
            lz_ensure!(*c + 4 <= w.len(), "Truncated LZPC u32");
            let v = u32::from_le_bytes([w[*c], w[*c + 1], w[*c + 2], w[*c + 3]]);
            *c += 4;
            Ok(v)
        };

        lz_ensure!(wire.len() >= 26, "Truncated LZPC header");
        lz_ensure!(wire[..4] == LZPC_MAGIC, "Invalid LZPC magic");
        lz_ensure_eq!(wire[4], LZPC_VERSION, "Unsupported LZPC version");
        let flags = wire[5];
        let dict_only = (flags & 1) != 0;
        let has_win_match = (flags & 2) != 0;
        let hot_u16 = (flags & 4) != 0;
        let has_eo = (flags & 8) != 0;
        let has_et = (flags & 16) != 0;
        let has_head = (flags & 32) != 0;
        let all_rows_gt_lcp = (flags & 64) != 0;
        let num_hot_offsets = usize::from(wire[6]);
        lz_ensure!(
            num_hot_offsets <= MAX_HOT_OFFSETS,
            "Invalid LZPC num_hot_offsets"
        );
        let lcp_len = usize::from(wire[7]);
        let dict_len = usize::from(u16::from_le_bytes([wire[8], wire[9]]));
        lz_ensure!(dict_len <= DEFAULT_DICT_SIZE, "Invalid LZPC dict_len");
        let mut cur = 10usize;
        let num_rows = read_u32(wire, &mut cur)? as usize;
        let total_bytes = read_u32(wire, &mut cur)? as usize;
        let num_seqs = read_u32(wire, &mut cur)? as usize;
        let total_lits = read_u32(wire, &mut cur)? as usize;

        lz_ensure!(cur + lcp_len <= wire.len(), "Truncated LZPC common_prefix");
        let common_prefix = wire[cur..cur + lcp_len].to_vec();
        let mut lcp_padded = common_prefix.clone();
        lcp_padded.resize(lcp_len + WILDCOPY_SLACK, 0);
        cur += lcp_len;

        lz_ensure!(cur + dict_len <= wire.len(), "Truncated LZPC dict");
        let mut dict_padded = Vec::with_capacity(dict_len + WILDCOPY_SLACK);
        dict_padded.extend_from_slice(&wire[cur..cur + dict_len]);
        dict_padded.resize(dict_len + WILDCOPY_SLACK, 0);
        cur += dict_len;

        let head_post_lcp = if has_head {
            let n = read_u32(wire, &mut cur)? as usize;
            lz_ensure!(cur + n <= wire.len(), "Truncated LZPC head_post_lcp");
            let eb = EncodedBytes::from_bytes(&wire[cur..cur + n])?;
            lz_ensure_eq!(eb.len(), num_rows, "LZPC head_post_lcp length mismatch");
            cur += n;
            Some(Box::new(eb))
        } else {
            None
        };

        let mut hot_offsets = Box::new([0u32; MAX_HOT_OFFSETS]);
        if hot_u16 {
            lz_ensure!(
                cur + num_hot_offsets * 2 <= wire.len(),
                "Truncated LZPC hot u16"
            );
            for slot in hot_offsets.iter_mut().take(num_hot_offsets) {
                *slot = u32::from(u16::from_le_bytes([wire[cur], wire[cur + 1]]));
                cur += 2;
            }
        } else {
            lz_ensure!(
                cur + num_hot_offsets * 4 <= wire.len(),
                "Truncated LZPC hot u32"
            );
            for slot in hot_offsets.iter_mut().take(num_hot_offsets) {
                *slot = read_u32(wire, &mut cur)?;
            }
        }

        let extra_of = if has_eo {
            let n = read_u32(wire, &mut cur)? as usize;
            lz_ensure!(cur + n <= wire.len(), "Truncated LZPC extra_of");
            let v = wire[cur..cur + n].to_vec();
            cur += n;
            v
        } else {
            Vec::new()
        };

        let literals = ByteStream::read_from(wire, &mut cur)?;
        let (seq_of, lengths) = if num_seqs > 0 {
            let so = ByteStream::read_from(wire, &mut cur)?;
            lz_ensure!(cur < wire.len(), "Truncated LZPC SeqLengths tag");
            let ltag = wire[cur];
            cur += 1;
            let sl = match ltag {
                0 => {
                    lz_ensure!(cur < wire.len(), "Truncated LZPC codebook len");
                    let cb_len = usize::from(wire[cur]);
                    cur += 1;
                    lz_ensure!(
                        cb_len <= 254 && cur + cb_len * 2 <= wire.len(),
                        "Truncated LZPC codebook"
                    );
                    let mut codebook = Vec::with_capacity(cb_len);
                    let mut fast_lut = Box::new([0u16; 256]);
                    for idx in 0..cb_len {
                        let ll_b = wire[cur];
                        let ml_b = wire[cur + 1];
                        codebook.push((ll_b, ml_b));
                        fast_lut[idx] = u16::from(ll_b) | (u16::from(ml_b) << 8);
                        cur += 2;
                    }
                    let tok = ByteStream::read_from(wire, &mut cur)?;
                    let extra_tok = if has_et {
                        let n = read_u32(wire, &mut cur)? as usize;
                        lz_ensure!(cur + n <= wire.len(), "Truncated LZPC extra_tok");
                        let v = wire[cur..cur + n].to_vec();
                        cur += n;
                        v
                    } else {
                        Vec::new()
                    };
                    SeqLengths::Fused {
                        codebook,
                        fast_lut,
                        tok,
                        extra_tok,
                    }
                }
                1 => {
                    let ll = ByteStream::read_from(wire, &mut cur)?;
                    let ml = ByteStream::read_from(wire, &mut cur)?;
                    let n_ll = read_u32(wire, &mut cur)? as usize;
                    lz_ensure!(cur + n_ll * 8 <= wire.len(), "Truncated LZPC long_ll");
                    let mut long_ll = Vec::with_capacity(n_ll);
                    for _ in 0..n_ll {
                        long_ll.push((read_u32(wire, &mut cur)?, read_u32(wire, &mut cur)?));
                    }
                    let n_ml = read_u32(wire, &mut cur)? as usize;
                    lz_ensure!(cur + n_ml * 8 <= wire.len(), "Truncated LZPC long_ml");
                    let mut long_ml = Vec::with_capacity(n_ml);
                    for _ in 0..n_ml {
                        long_ml.push((read_u32(wire, &mut cur)?, read_u32(wire, &mut cur)?));
                    }
                    SeqLengths::Split {
                        ll,
                        ml,
                        long_ll,
                        long_ml,
                    }
                }
                _ => return Err(lz_err!("Invalid LZPC SeqLengths tag {ltag}")),
            };
            (so, sl)
        } else {
            (
                ByteStream::Raw(Vec::new()),
                SeqLengths::Fused {
                    codebook: Vec::new(),
                    fast_lut: Box::new([0u16; 256]),
                    tok: ByteStream::Raw(Vec::new()),
                    extra_tok: Vec::new(),
                },
            )
        };

        lz_ensure!(cur < wire.len(), "Truncated LZPC IndexLayout tag");
        let itag = wire[cur];
        cur += 1;
        let read_checkpoints = |w: &[u8], c: &mut usize| -> Result<Vec<RowCheckpoint>> {
            let n_cp = num_rows.div_ceil(ROW_CHECKPOINT_STRIDE) + 1;
            let mut cps = Vec::with_capacity(n_cp);
            for _ in 0..n_cp {
                let seq_base = read_u32(w, c)?;
                let lit_base = read_u32(w, c)?;
                let extra_of_base = if has_eo { read_u32(w, c)? } else { 0 };
                let extra_tok_base = if has_et { read_u32(w, c)? } else { 0 };
                cps.push(RowCheckpoint {
                    seq_base,
                    lit_base,
                    extra_of_base,
                    extra_tok_base,
                });
            }
            Ok(cps)
        };

        let index = match itag {
            0 => IndexLayout::PureLiteralsFixed {
                row_len: read_u32(wire, &mut cur)?,
                template: Vec::new(),
                var_positions: Vec::new(),
                var_runs: Vec::new(),
                raw_positions: Vec::new(),
                raw_runs: Vec::new(),
                raw_var_bytes: Vec::new(),
                head_detached: false,
            },
            5 | 6 => {
                lz_ensure!(
                    cur + 3 <= wire.len(),
                    "Truncated projected PureLiteralsFixed"
                );
                let rlen = usize::from(u16::from_le_bytes([wire[cur], wire[cur + 1]]));
                let head_detached = wire[cur + 2] != 0;
                cur += 3;
                lz_ensure!(
                    (1..=256).contains(&rlen) && cur + rlen + 2 <= wire.len(),
                    "Invalid projected PureLiteralsFixed row_len"
                );
                let template = wire[cur..cur + rlen].to_vec();
                cur += rlen;
                let vp_len = usize::from(u16::from_le_bytes([wire[cur], wire[cur + 1]]));
                cur += 2;
                lz_ensure!(
                    vp_len <= rlen && cur + vp_len <= wire.len(),
                    "Invalid projected PureLiteralsFixed var_positions"
                );
                let var_positions = wire[cur..cur + vp_len].to_vec();
                cur += vp_len;
                for &p in &var_positions {
                    lz_ensure!(usize::from(p) < rlen, "var_position >= row_len");
                }
                let (raw_positions, raw_var_bytes) = if itag == 6 {
                    lz_ensure!(cur + 2 <= wire.len(), "Truncated raw_positions len");
                    let rp_len = usize::from(u16::from_le_bytes([wire[cur], wire[cur + 1]]));
                    cur += 2;
                    lz_ensure!(
                        rp_len <= rlen && cur + rp_len + 4 <= wire.len(),
                        "Invalid projected PureLiteralsFixed raw_positions"
                    );
                    let rp = wire[cur..cur + rp_len].to_vec();
                    cur += rp_len;
                    for &p in &rp {
                        lz_ensure!(usize::from(p) < rlen, "raw_position >= row_len");
                    }
                    let rv_len = read_u32(wire, &mut cur)? as usize;
                    lz_ensure!(
                        rv_len == num_rows * rp_len && cur + rv_len <= wire.len(),
                        "Invalid raw_var_bytes length"
                    );
                    let rv = wire[cur..cur + rv_len].to_vec();
                    cur += rv_len;
                    (rp, rv)
                } else {
                    (Vec::new(), Vec::new())
                };
                if head_detached {
                    lz_ensure!(
                        lcp_len < rlen && head_post_lcp.is_some(),
                        "Detached head_post_lcp missing or out of bounds"
                    );
                }
                let var_runs = build_var_runs(&var_positions);
                let raw_runs = build_var_runs(&raw_positions);
                IndexLayout::PureLiteralsFixed {
                    row_len: rlen as u32,
                    template,
                    var_positions,
                    var_runs,
                    raw_positions,
                    raw_runs,
                    raw_var_bytes,
                    head_detached,
                }
            }
            1 => {
                let n_cp = num_rows.div_ceil(ROW_CHECKPOINT_STRIDE);
                lz_ensure!(
                    cur + n_cp * 4 + num_rows <= wire.len(),
                    "Truncated PureLiteralsVar"
                );
                let mut byte_checkpoints = Vec::with_capacity(n_cp);
                for _ in 0..n_cp {
                    byte_checkpoints.push(read_u32(wire, &mut cur)?);
                }
                let row_lens = wire[cur..cur + num_rows].to_vec();
                cur += num_rows;
                let n_ovf = read_u32(wire, &mut cur)? as usize;
                lz_ensure!(
                    cur + n_ovf * 8 <= wire.len(),
                    "Truncated PureLiteralsVar ovf"
                );
                let mut long_row_lens = Vec::with_capacity(n_ovf);
                for _ in 0..n_ovf {
                    long_row_lens.push((read_u32(wire, &mut cur)?, read_u32(wire, &mut cur)?));
                }
                IndexLayout::PureLiteralsVar {
                    byte_checkpoints,
                    row_lens,
                    long_row_lens,
                }
            }
            2 => {
                let checkpoints = read_checkpoints(wire, &mut cur)?;
                lz_ensure!(
                    cur + num_rows <= wire.len(),
                    "Truncated PerRowCompact row_meta"
                );
                let row_meta = wire[cur..cur + num_rows].to_vec();
                cur += num_rows;
                let n_ovf = read_u32(wire, &mut cur)? as usize;
                lz_ensure!(
                    cur + n_ovf * 12 <= wire.len(),
                    "Truncated PerRowCompact ovf"
                );
                let mut long_row_meta = Vec::with_capacity(n_ovf);
                for _ in 0..n_ovf {
                    long_row_meta.push((
                        read_u32(wire, &mut cur)?,
                        read_u32(wire, &mut cur)?,
                        read_u32(wire, &mut cur)?,
                    ));
                }
                IndexLayout::PerRowCompact {
                    checkpoints,
                    row_meta,
                    long_row_meta,
                }
            }
            3 => {
                let checkpoints = read_checkpoints(wire, &mut cur)?;
                lz_ensure!(cur + num_rows * 2 <= wire.len(), "Truncated PerRowSplit");
                let row_sc = wire[cur..cur + num_rows].to_vec();
                cur += num_rows;
                let row_lc = wire[cur..cur + num_rows].to_vec();
                cur += num_rows;
                let n_ovf = read_u32(wire, &mut cur)? as usize;
                lz_ensure!(cur + n_ovf * 12 <= wire.len(), "Truncated PerRowSplit ovf");
                let mut long_row_meta = Vec::with_capacity(n_ovf);
                for _ in 0..n_ovf {
                    long_row_meta.push((
                        read_u32(wire, &mut cur)?,
                        read_u32(wire, &mut cur)?,
                        read_u32(wire, &mut cur)?,
                    ));
                }
                IndexLayout::PerRowSplit {
                    checkpoints,
                    row_sc,
                    row_lc,
                    long_row_meta,
                }
            }
            4 => {
                lz_ensure!(cur + 8 <= wire.len(), "Truncated Grouped group_rows");
                let gr_u64 = u64::from_le_bytes([
                    wire[cur],
                    wire[cur + 1],
                    wire[cur + 2],
                    wire[cur + 3],
                    wire[cur + 4],
                    wire[cur + 5],
                    wire[cur + 6],
                    wire[cur + 7],
                ]);
                cur += 8;
                let group_rows = usize::try_from(gr_u64).unwrap_or(usize::MAX).max(1);
                let n_grp = read_u32(wire, &mut cur)? as usize;
                let expected_grps = if num_rows == 0 {
                    1
                } else {
                    num_rows.div_ceil(group_rows) + 1
                };
                lz_ensure_eq!(n_grp, expected_grps, "Invalid Grouped header count");
                let mut groups = Vec::with_capacity(n_grp);
                for _ in 0..n_grp {
                    let seq = read_u32(wire, &mut cur)?;
                    let lit = read_u32(wire, &mut cur)?;
                    let out_b = read_u32(wire, &mut cur)?;
                    let extra_of_b = if has_eo { read_u32(wire, &mut cur)? } else { 0 };
                    let extra_tok_b = if has_et { read_u32(wire, &mut cur)? } else { 0 };
                    groups.push(GroupHeader {
                        seq,
                        lit,
                        out: out_b,
                        extra_of: extra_of_b,
                        extra_tok: extra_tok_b,
                    });
                }
                let row_lens = ByteStream::read_from(wire, &mut cur)?;
                let n_ovf = read_u32(wire, &mut cur)? as usize;
                lz_ensure!(
                    cur + n_ovf * 8 <= wire.len(),
                    "Truncated Grouped long_row_lens"
                );
                let mut long_row_lens = Vec::with_capacity(n_ovf);
                for _ in 0..n_ovf {
                    long_row_lens.push((read_u32(wire, &mut cur)?, read_u32(wire, &mut cur)?));
                }
                IndexLayout::Grouped {
                    group_rows,
                    groups,
                    row_lens,
                    long_row_lens,
                }
            }
            _ => return Err(lz_err!("Invalid LZPC IndexLayout tag {itag}")),
        };

        lz_ensure_eq!(cur, wire.len(), "Trailing bytes in LZPC wire buffer");

        Ok(Self {
            col_id: NEXT_COLUMN_ID.fetch_add(1, Ordering::Relaxed),
            num_rows,
            total_bytes,
            num_seqs,
            total_lits,
            dict_only,
            has_win_match,
            all_rows_gt_lcp,
            common_prefix,
            lcp_padded,
            head_post_lcp,
            dict_padded,
            dict_len,
            literals,
            lengths,
            seq_of,
            hot_offsets,
            num_hot_offsets,
            hot_u16,
            extra_of,
            index,
        })
    }

    /// Decodes all concatenated row bytes into `out[..self.total_bytes()]`.
    pub fn decode_all_bytes_into(&self, dec: &mut LzPivcoDecoder, out: &mut [u8]) -> Result<()> {
        lz_ensure!(
            out.len() >= self.total_bytes,
            "Output buffer too small ({} < {})",
            out.len(),
            self.total_bytes
        );
        if self.total_bytes == 0 {
            return Ok(());
        }

        if let IndexLayout::PureLiteralsFixed {
            row_len,
            template,
            var_positions,
            var_runs,
            raw_positions,
            raw_runs,
            raw_var_bytes,
            head_detached,
        } = &self.index
        {
            if template.is_empty() {
                match &self.literals {
                    ByteStream::Raw(v) => out[..self.total_bytes].copy_from_slice(v),
                    ByteStream::Pivco(enc) => enc.decode_into(&mut out[..self.total_bytes])?,
                }
                return Ok(());
            }
            let rlen = *row_len as usize;
            let vstride = var_positions.len();
            let rstride = raw_positions.len();
            let lcp_len = self.common_prefix.len();
            LzPivcoDecoder::decode_stream_padded(
                &mut dec.byte_dec,
                &self.literals,
                self.total_lits,
                &mut dec.lit_buf,
            )?;
            if *head_detached {
                let head_eb = self
                    .head_post_lcp
                    .as_ref()
                    .ok_or_else(|| lz_err!("Missing detached head_post_lcp"))?;
                if dec.tok_buf.len() < self.num_rows + WILDCOPY_SLACK {
                    dec.tok_buf.resize(self.num_rows + WILDCOPY_SLACK, 0);
                }
                head_eb.decode_into(&mut dec.tok_buf[..self.num_rows])?;
            }
            let mut tmpl_pad = [0u8; 320];
            tmpl_pad[..rlen].copy_from_slice(template);
            let out_ptr = out.as_mut_ptr();
            let lit_ptr = dec.lit_buf.as_ptr();
            let raw_ptr = raw_var_bytes.as_ptr();
            for r in 0..self.num_rows {
                let dst_base = r * rlen;
                unsafe {
                    copy_small_exact(out_ptr.add(dst_base), tmpl_pad.as_ptr(), rlen);
                    if *head_detached {
                        *out_ptr.add(dst_base + lcp_len) = *dec.tok_buf.get_unchecked(r);
                    }
                    let mut src_pos = r * vstride;
                    for &(off, len) in var_runs {
                        let l = usize::from(len);
                        copy_small_exact(
                            out_ptr.add(dst_base + usize::from(off)),
                            lit_ptr.add(src_pos),
                            l,
                        );
                        src_pos += l;
                    }
                    if rstride > 0 {
                        let mut r_pos = r * rstride;
                        for &(off, len) in raw_runs {
                            let l = usize::from(len);
                            copy_small_exact(
                                out_ptr.add(dst_base + usize::from(off)),
                                raw_ptr.add(r_pos),
                                l,
                            );
                            r_pos += l;
                        }
                    }
                }
            }
            return Ok(());
        }

        if matches!(self.index, IndexLayout::PureLiteralsVar { .. }) {
            match &self.literals {
                ByteStream::Raw(v) => out[..self.total_bytes].copy_from_slice(v),
                ByteStream::Pivco(enc) => enc.decode_into(&mut out[..self.total_bytes])?,
            }
            return Ok(());
        }

        LzPivcoDecoder::decode_stream_padded(
            &mut dec.byte_dec,
            &self.literals,
            self.total_lits,
            &mut dec.lit_buf,
        )?;
        LzPivcoDecoder::decode_stream_padded(
            &mut dec.byte_dec,
            &self.seq_of,
            self.num_seqs,
            &mut dec.of_buf,
        )?;

        match &self.lengths {
            SeqLengths::Fused {
                fast_lut,
                tok,
                extra_tok,
                ..
            } => {
                LzPivcoDecoder::decode_stream_padded(
                    &mut dec.byte_dec,
                    tok,
                    self.num_seqs,
                    &mut dec.tok_buf,
                )?;
                let mut eo_pos = 0usize;
                let mut et_pos = 0usize;

                match &self.index {
                    IndexLayout::PureLiteralsFixed { .. } | IndexLayout::PureLiteralsVar { .. } => {
                        unreachable!()
                    }
                    IndexLayout::PerRowCompact {
                        row_meta,
                        long_row_meta,
                        ..
                    } => {
                        let lcp_len = self.common_prefix.len();
                        let mut seq_pos = 0usize;
                        let mut lit_pos = 0usize;
                        let mut out_pos = 0usize;
                        let mut meta_ovf = 0usize;
                        for r in 0..self.num_rows {
                            if lcp_len > 0 {
                                copy_padded_to_out(out, out_pos, &self.lcp_padded, 0, lcp_len);
                                out_pos += lcp_len;
                            }
                            let m = row_meta[r];
                            let (sc, lc) = if m == 0xFF {
                                let &(_, s_cnt, l_cnt) = long_row_meta
                                    .get(meta_ovf)
                                    .ok_or_else(|| lz_err!("Truncated long_row_meta"))?;
                                meta_ovf += 1;
                                (s_cnt as usize, l_cnt as usize)
                            } else {
                                (usize::from(m >> 5), usize::from(m & 0x1F))
                            };
                            out_pos += exec_fused_span(
                                &self.dict_padded,
                                self.dict_len,
                                self.dict_only,
                                &dec.lit_buf,
                                lit_pos,
                                lc,
                                &dec.tok_buf[seq_pos..seq_pos + sc],
                                fast_lut,
                                extra_tok,
                                &mut et_pos,
                                &dec.of_buf[seq_pos..seq_pos + sc],
                                &self.hot_offsets,
                                &self.extra_of,
                                &mut eo_pos,
                                out,
                                out_pos,
                            )?;
                            seq_pos += sc;
                            lit_pos += lc;
                        }
                        lz_ensure_eq!(out_pos, self.total_bytes, "Decoded total_bytes mismatch");
                    }
                    IndexLayout::PerRowSplit {
                        row_sc,
                        row_lc,
                        long_row_meta,
                        ..
                    } => {
                        let lcp_len = self.common_prefix.len();
                        let mut seq_pos = 0usize;
                        let mut lit_pos = 0usize;
                        let mut out_pos = 0usize;
                        let mut meta_ovf = 0usize;
                        for r in 0..self.num_rows {
                            if lcp_len > 0 {
                                copy_padded_to_out(out, out_pos, &self.lcp_padded, 0, lcp_len);
                                out_pos += lcp_len;
                            }
                            let sb = row_sc[r];
                            let lb = row_lc[r];
                            let (sc, lc) = if sb == 0xFF || lb == 0xFF {
                                let &(_, s_cnt, l_cnt) = long_row_meta
                                    .get(meta_ovf)
                                    .ok_or_else(|| lz_err!("Truncated split long_row_meta"))?;
                                meta_ovf += 1;
                                (s_cnt as usize, l_cnt as usize)
                            } else {
                                (usize::from(sb), usize::from(lb))
                            };
                            out_pos += exec_fused_span(
                                &self.dict_padded,
                                self.dict_len,
                                self.dict_only,
                                &dec.lit_buf,
                                lit_pos,
                                lc,
                                &dec.tok_buf[seq_pos..seq_pos + sc],
                                fast_lut,
                                extra_tok,
                                &mut et_pos,
                                &dec.of_buf[seq_pos..seq_pos + sc],
                                &self.hot_offsets,
                                &self.extra_of,
                                &mut eo_pos,
                                out,
                                out_pos,
                            )?;
                            seq_pos += sc;
                            lit_pos += lc;
                        }
                        lz_ensure_eq!(out_pos, self.total_bytes, "Decoded total_bytes mismatch");
                    }
                    IndexLayout::Grouped { groups, .. } => {
                        for g in 0..groups.len().saturating_sub(1) {
                            let h0 = groups[g];
                            let h1 = groups[g + 1];
                            let s0 = h0.seq as usize;
                            let s1 = h1.seq as usize;
                            let l0 = h0.lit as usize;
                            let lc = (h1.lit as usize) - l0;
                            let out_start = h0.out as usize;
                            let out_end = h1.out as usize;
                            let written = exec_fused_span(
                                &self.dict_padded,
                                self.dict_len,
                                false,
                                &dec.lit_buf,
                                l0,
                                lc,
                                &dec.tok_buf[s0..s1],
                                fast_lut,
                                extra_tok,
                                &mut et_pos,
                                &dec.of_buf[s0..s1],
                                &self.hot_offsets,
                                &self.extra_of,
                                &mut eo_pos,
                                out,
                                out_start,
                            )?;
                            lz_ensure_eq!(
                                written,
                                out_end - out_start,
                                "Group decoded length mismatch"
                            );
                        }
                    }
                }
            }
            SeqLengths::Split {
                ll,
                ml,
                long_ll,
                long_ml,
            } => {
                LzPivcoDecoder::decode_stream_padded(
                    &mut dec.byte_dec,
                    ll,
                    self.num_seqs,
                    &mut dec.ll_buf,
                )?;
                LzPivcoDecoder::decode_stream_padded(
                    &mut dec.byte_dec,
                    ml,
                    self.num_seqs,
                    &mut dec.ml_buf,
                )?;
                let mut eo_pos = 0usize;
                let mut ll_ovf = 0usize;
                let mut ml_ovf = 0usize;

                match &self.index {
                    IndexLayout::PureLiteralsFixed { .. } | IndexLayout::PureLiteralsVar { .. } => {
                        unreachable!()
                    }
                    IndexLayout::PerRowCompact {
                        row_meta,
                        long_row_meta,
                        ..
                    } => {
                        let lcp_len = self.common_prefix.len();
                        let mut seq_pos = 0usize;
                        let mut lit_pos = 0usize;
                        let mut out_pos = 0usize;
                        let mut meta_ovf = 0usize;
                        for r in 0..self.num_rows {
                            if lcp_len > 0 {
                                copy_padded_to_out(out, out_pos, &self.lcp_padded, 0, lcp_len);
                                out_pos += lcp_len;
                            }
                            let m = row_meta[r];
                            let (sc, lc) = if m == 0xFF {
                                let &(_, s_cnt, l_cnt) = long_row_meta
                                    .get(meta_ovf)
                                    .ok_or_else(|| lz_err!("Truncated long_row_meta"))?;
                                meta_ovf += 1;
                                (s_cnt as usize, l_cnt as usize)
                            } else {
                                (usize::from(m >> 5), usize::from(m & 0x1F))
                            };
                            out_pos += exec_split_span(
                                &self.dict_padded,
                                self.dict_len,
                                self.dict_only,
                                &dec.lit_buf,
                                lit_pos,
                                lc,
                                &dec.ll_buf[seq_pos..seq_pos + sc],
                                &dec.ml_buf[seq_pos..seq_pos + sc],
                                seq_pos,
                                long_ll,
                                &mut ll_ovf,
                                long_ml,
                                &mut ml_ovf,
                                &dec.of_buf[seq_pos..seq_pos + sc],
                                &self.hot_offsets,
                                &self.extra_of,
                                &mut eo_pos,
                                out,
                                out_pos,
                            )?;
                            seq_pos += sc;
                            lit_pos += lc;
                        }
                        lz_ensure_eq!(out_pos, self.total_bytes, "Decoded total_bytes mismatch");
                    }
                    IndexLayout::PerRowSplit {
                        row_sc,
                        row_lc,
                        long_row_meta,
                        ..
                    } => {
                        let lcp_len = self.common_prefix.len();
                        let mut seq_pos = 0usize;
                        let mut lit_pos = 0usize;
                        let mut out_pos = 0usize;
                        let mut meta_ovf = 0usize;
                        for r in 0..self.num_rows {
                            if lcp_len > 0 {
                                copy_padded_to_out(out, out_pos, &self.lcp_padded, 0, lcp_len);
                                out_pos += lcp_len;
                            }
                            let sb = row_sc[r];
                            let lb = row_lc[r];
                            let (sc, lc) = if sb == 0xFF || lb == 0xFF {
                                let &(_, s_cnt, l_cnt) = long_row_meta
                                    .get(meta_ovf)
                                    .ok_or_else(|| lz_err!("Truncated split long_row_meta"))?;
                                meta_ovf += 1;
                                (s_cnt as usize, l_cnt as usize)
                            } else {
                                (usize::from(sb), usize::from(lb))
                            };
                            out_pos += exec_split_span(
                                &self.dict_padded,
                                self.dict_len,
                                self.dict_only,
                                &dec.lit_buf,
                                lit_pos,
                                lc,
                                &dec.ll_buf[seq_pos..seq_pos + sc],
                                &dec.ml_buf[seq_pos..seq_pos + sc],
                                seq_pos,
                                long_ll,
                                &mut ll_ovf,
                                long_ml,
                                &mut ml_ovf,
                                &dec.of_buf[seq_pos..seq_pos + sc],
                                &self.hot_offsets,
                                &self.extra_of,
                                &mut eo_pos,
                                out,
                                out_pos,
                            )?;
                            seq_pos += sc;
                            lit_pos += lc;
                        }
                        lz_ensure_eq!(out_pos, self.total_bytes, "Decoded total_bytes mismatch");
                    }
                    IndexLayout::Grouped { groups, .. } => {
                        for g in 0..groups.len().saturating_sub(1) {
                            let h0 = groups[g];
                            let h1 = groups[g + 1];
                            let s0 = h0.seq as usize;
                            let s1 = h1.seq as usize;
                            let l0 = h0.lit as usize;
                            let lc = (h1.lit as usize) - l0;
                            let out_start = h0.out as usize;
                            let out_end = h1.out as usize;
                            let written = exec_split_span(
                                &self.dict_padded,
                                self.dict_len,
                                false,
                                &dec.lit_buf,
                                l0,
                                lc,
                                &dec.ll_buf[s0..s1],
                                &dec.ml_buf[s0..s1],
                                s0,
                                long_ll,
                                &mut ll_ovf,
                                long_ml,
                                &mut ml_ovf,
                                &dec.of_buf[s0..s1],
                                &self.hot_offsets,
                                &self.extra_of,
                                &mut eo_pos,
                                out,
                                out_start,
                            )?;
                            lz_ensure_eq!(
                                written,
                                out_end - out_start,
                                "Group decoded length mismatch"
                            );
                        }
                    }
                }
            }
        }

        Ok(())
    }

    fn resolve_per_row_span(
        &self,
        row_idx: usize,
    ) -> Result<(RowCheckpoint, RowCheckpoint, usize, usize, usize, usize)> {
        let cp_idx = row_idx / ROW_CHECKPOINT_STRIDE;
        let base_row = cp_idx * ROW_CHECKPOINT_STRIDE;
        let rem = row_idx - base_row;

        match &self.index {
            IndexLayout::PerRowCompact {
                checkpoints,
                row_meta,
                long_row_meta,
            } => {
                let cp = checkpoints[cp_idx];
                let cp_next = checkpoints[cp_idx + 1];
                let (s_add, l_add) =
                    sum_compact_meta_32(&row_meta[base_row..], base_row, rem, long_row_meta)?;
                let (sc, lc) =
                    lookup_compact_meta(row_meta[row_idx], row_idx as u32, long_row_meta)?;
                Ok((
                    cp,
                    cp_next,
                    cp.seq_base as usize + s_add,
                    sc,
                    cp.lit_base as usize + l_add,
                    lc,
                ))
            }
            IndexLayout::PerRowSplit {
                checkpoints,
                row_sc,
                row_lc,
                long_row_meta,
            } => {
                let cp = checkpoints[cp_idx];
                let cp_next = checkpoints[cp_idx + 1];
                let s_add = sum_u8_prefix_32(&row_sc[base_row..], base_row, rem, |r| {
                    lookup_split_meta(0xFF, 0, r, long_row_meta).map(|(s, _)| s)
                })?;
                let l_add = sum_u8_prefix_32(&row_lc[base_row..], base_row, rem, |r| {
                    lookup_split_meta(0, 0xFF, r, long_row_meta).map(|(_, l)| l)
                })?;
                let (sc, lc) = lookup_split_meta(
                    row_sc[row_idx],
                    row_lc[row_idx],
                    row_idx as u32,
                    long_row_meta,
                )?;
                Ok((
                    cp,
                    cp_next,
                    cp.seq_base as usize + s_add,
                    sc,
                    cp.lit_base as usize + l_add,
                    lc,
                ))
            }
            _ => unreachable!(),
        }
    }

    /// Random-access point read of a single row `row_idx` into `dst`.
    pub fn get_row_into(
        &self,
        row_idx: usize,
        dec: &mut LzPivcoDecoder,
        dst: &mut Vec<u8>,
    ) -> Result<()> {
        lz_ensure!(
            row_idx < self.num_rows,
            "Row index {row_idx} out of bounds for {} rows",
            self.num_rows
        );
        dst.clear();

        match &self.index {
            IndexLayout::PureLiteralsFixed {
                row_len,
                template,
                var_positions,
                var_runs,
                raw_positions,
                raw_runs,
                raw_var_bytes,
                head_detached,
            } => {
                let rlen = *row_len as usize;
                if template.is_empty() {
                    let b0 = row_idx * rlen;
                    return self
                        .literals
                        .decode_range_with(&mut dec.byte_dec, b0, b0 + rlen, dst);
                }
                dst.extend_from_slice(template);
                if *head_detached {
                    let hb = self
                        .head_post_lcp
                        .as_ref()
                        .ok_or_else(|| lz_err!("Missing detached head_post_lcp"))?
                        .get(row_idx)?;
                    dst[self.common_prefix.len()] = hb;
                }
                let vstride = var_positions.len();
                if vstride > 0 {
                    let b0 = row_idx * vstride;
                    self.literals.decode_range_with(
                        &mut dec.byte_dec,
                        b0,
                        b0 + vstride,
                        &mut dec.lit_buf,
                    )?;
                    let dst_ptr = dst.as_mut_ptr();
                    let lit_ptr = dec.lit_buf.as_ptr();
                    let mut src_pos = 0usize;
                    for &(off, len) in var_runs {
                        let l = usize::from(len);
                        unsafe {
                            copy_small_exact(
                                dst_ptr.add(usize::from(off)),
                                lit_ptr.add(src_pos),
                                l,
                            );
                        }
                        src_pos += l;
                    }
                }
                let rstride = raw_positions.len();
                if rstride > 0 {
                    let dst_ptr = dst.as_mut_ptr();
                    let raw_ptr = raw_var_bytes.as_ptr();
                    let mut r_pos = row_idx * rstride;
                    for &(off, len) in raw_runs {
                        let l = usize::from(len);
                        unsafe {
                            copy_small_exact(dst_ptr.add(usize::from(off)), raw_ptr.add(r_pos), l);
                        }
                        r_pos += l;
                    }
                }
                Ok(())
            }
            IndexLayout::PureLiteralsVar {
                byte_checkpoints,
                row_lens,
                long_row_lens,
            } => {
                let cp_idx = row_idx / ROW_CHECKPOINT_STRIDE;
                let base_row = cp_idx * ROW_CHECKPOINT_STRIDE;
                let rem = row_idx - base_row;
                let off_add = sum_u8_prefix_32(&row_lens[base_row..], base_row, rem, |r| {
                    lookup_overflow(long_row_lens, r)
                })?;
                let b0 = (byte_checkpoints[cp_idx] as usize) + off_add;
                let rl = row_lens[row_idx];
                let rlen = if rl == 0xFF {
                    lookup_overflow(long_row_lens, row_idx as u32)?
                } else {
                    usize::from(rl)
                };
                self.literals
                    .decode_range_with(&mut dec.byte_dec, b0, b0 + rlen, dst)
            }
            IndexLayout::PerRowCompact { .. } | IndexLayout::PerRowSplit { .. } => {
                let lcp_len = self.common_prefix.len();
                let (cp, cp_next, seq_start, sc, lit_start, lc) =
                    self.resolve_per_row_span(row_idx)?;
                if sc == 0 {
                    dst.reserve(lcp_len + lc);
                    dst.extend_from_slice(&self.common_prefix);
                    if lc > 0 {
                        self.literals.decode_range_with(
                            &mut dec.byte_dec,
                            lit_start,
                            lit_start + lc,
                            &mut dec.lit_buf,
                        )?;
                        dst.extend_from_slice(&dec.lit_buf);
                    }
                    return Ok(());
                }

                self.literals.decode_range_with(
                    &mut dec.byte_dec,
                    lit_start,
                    lit_start + lc,
                    &mut dec.lit_buf,
                )?;
                dec.lit_buf.resize(lc + WILDCOPY_SLACK, 0);

                let (of_slice_off, mut eo_pos) = if cp_next.extra_of_base == cp.extra_of_base {
                    self.seq_of.decode_range_with(
                        &mut dec.byte_dec,
                        seq_start,
                        seq_start + sc,
                        &mut dec.of_buf,
                    )?;
                    (0usize, cp.extra_of_base as usize)
                } else {
                    let cp_s = cp.seq_base as usize;
                    self.seq_of.decode_range_with(
                        &mut dec.byte_dec,
                        cp_s,
                        seq_start + sc,
                        &mut dec.of_buf,
                    )?;
                    let pref = seq_start - cp_s;
                    let eo = (cp.extra_of_base as usize) + sum_of_extra_bytes(&dec.of_buf[..pref]);
                    (pref, eo)
                };

                match &self.lengths {
                    SeqLengths::Fused {
                        fast_lut,
                        tok,
                        extra_tok,
                        ..
                    } => {
                        let (tok_slice_off, mut et_pos) =
                            if cp_next.extra_tok_base == cp.extra_tok_base {
                                tok.decode_range_with(
                                    &mut dec.byte_dec,
                                    seq_start,
                                    seq_start + sc,
                                    &mut dec.tok_buf,
                                )?;
                                (0usize, cp.extra_tok_base as usize)
                            } else {
                                let cp_s = cp.seq_base as usize;
                                tok.decode_range_with(
                                    &mut dec.byte_dec,
                                    cp_s,
                                    seq_start + sc,
                                    &mut dec.tok_buf,
                                )?;
                                let pref = seq_start - cp_s;
                                let et = (cp.extra_tok_base as usize)
                                    + sum_tok_extra_bytes(&dec.tok_buf[..pref]);
                                (pref, et)
                            };

                        let mut max_out = lc;
                        let mut probe_et = et_pos;
                        for i in 0..sc {
                            let (_, mlen) = decode_fused_len(
                                dec.tok_buf[tok_slice_off + i],
                                fast_lut,
                                extra_tok,
                                &mut probe_et,
                            )?;
                            max_out += mlen;
                        }
                        dst.resize(lcp_len + max_out + WILDCOPY_SLACK, 0);
                        if lcp_len > 0 {
                            copy_padded_to_out(dst, 0, &self.lcp_padded, 0, lcp_len);
                        }
                        let written = exec_fused_span(
                            &self.dict_padded,
                            self.dict_len,
                            self.dict_only,
                            &dec.lit_buf,
                            0,
                            lc,
                            &dec.tok_buf[tok_slice_off..tok_slice_off + sc],
                            fast_lut,
                            extra_tok,
                            &mut et_pos,
                            &dec.of_buf[of_slice_off..of_slice_off + sc],
                            &self.hot_offsets,
                            &self.extra_of,
                            &mut eo_pos,
                            dst,
                            lcp_len,
                        )?;
                        dst.truncate(lcp_len + written);
                        Ok(())
                    }
                    SeqLengths::Split {
                        ll,
                        ml,
                        long_ll,
                        long_ml,
                    } => {
                        ll.decode_range_with(
                            &mut dec.byte_dec,
                            seq_start,
                            seq_start + sc,
                            &mut dec.ll_buf,
                        )?;
                        ml.decode_range_with(
                            &mut dec.byte_dec,
                            seq_start,
                            seq_start + sc,
                            &mut dec.ml_buf,
                        )?;
                        let mut ll_ovf = if long_ll.is_empty() {
                            0
                        } else {
                            long_ll.partition_point(|&(idx, _)| (idx as usize) < seq_start)
                        };
                        let mut ml_ovf = if long_ml.is_empty() {
                            0
                        } else {
                            long_ml.partition_point(|&(idx, _)| (idx as usize) < seq_start)
                        };
                        let mut max_out = lc;
                        let mut ml_cur = ml_ovf;
                        for i in 0..sc {
                            max_out += MIN_MATCH
                                + if dec.ml_buf[i] == 255 {
                                    let v = long_ml.get(ml_cur).map_or(0, |&(_, m)| m as usize);
                                    ml_cur += 1;
                                    v
                                } else {
                                    usize::from(dec.ml_buf[i])
                                };
                        }
                        dst.resize(lcp_len + max_out + WILDCOPY_SLACK, 0);
                        if lcp_len > 0 {
                            copy_padded_to_out(dst, 0, &self.lcp_padded, 0, lcp_len);
                        }
                        let written = exec_split_span(
                            &self.dict_padded,
                            self.dict_len,
                            self.dict_only,
                            &dec.lit_buf,
                            0,
                            lc,
                            &dec.ll_buf[..sc],
                            &dec.ml_buf[..sc],
                            seq_start,
                            long_ll,
                            &mut ll_ovf,
                            long_ml,
                            &mut ml_ovf,
                            &dec.of_buf[of_slice_off..of_slice_off + sc],
                            &self.hot_offsets,
                            &self.extra_of,
                            &mut eo_pos,
                            dst,
                            lcp_len,
                        )?;
                        dst.truncate(lcp_len + written);
                        Ok(())
                    }
                }
            }
            IndexLayout::Grouped {
                group_rows,
                groups,
                row_lens,
                long_row_lens,
            } => {
                let g_idx = row_idx / *group_rows;
                let first_row = g_idx * *group_rows;
                let end_row = first_row.saturating_add(*group_rows).min(self.num_rows);
                let rem = row_idx - first_row;

                let (row_off, target_len) = match row_lens {
                    ByteStream::Raw(raw_rl) => {
                        let r_off =
                            sum_u8_prefix_32(&raw_rl[first_row..end_row], first_row, rem, |r| {
                                lookup_overflow(long_row_lens, r)
                            })?;
                        let trl = raw_rl[row_idx];
                        let tlen = if trl == 255 {
                            lookup_overflow(long_row_lens, row_idx as u32)?
                        } else {
                            usize::from(trl)
                        };
                        (r_off, tlen)
                    }
                    ByteStream::Pivco(_) => {
                        if dec.cached_rlens_col != self.col_id || dec.cached_rlens_group != g_idx {
                            row_lens.decode_range_with(
                                &mut dec.byte_dec,
                                first_row,
                                end_row,
                                &mut dec.grp_rlens_buf,
                            )?;
                            dec.cached_rlens_col = self.col_id;
                            dec.cached_rlens_group = g_idx;
                        }
                        let r_off = sum_u8_prefix_32(&dec.grp_rlens_buf, first_row, rem, |r| {
                            lookup_overflow(long_row_lens, r)
                        })?;
                        let trl = dec.grp_rlens_buf[rem];
                        let tlen = if trl == 255 {
                            lookup_overflow(long_row_lens, row_idx as u32)?
                        } else {
                            usize::from(trl)
                        };
                        (r_off, tlen)
                    }
                };

                if target_len == 0 {
                    return Ok(());
                }
                let need_out = row_off + target_len;

                let same_group_miss = dec.cached_col_id == self.col_id && dec.cached_group == g_idx;
                if same_group_miss && need_out <= dec.cached_group_len {
                    dst.extend_from_slice(&dec.group_scratch[row_off..need_out]);
                    return Ok(());
                }

                let h0 = groups[g_idx];
                let h1 = groups[g_idx + 1];
                let group_out_len = (h1.out - h0.out) as usize;
                // First hit in `g_idx`: early-exit at `need_out` (fast random point lookup!).
                // Second miss in the SAME `g_idx`: materialize full `group_out_len` once so
                // sequential/clustered row scans never re-decode `O(G^2)` prefixes!
                let decode_goal = if same_group_miss {
                    group_out_len
                } else {
                    need_out
                };
                let s0 = h0.seq as usize;
                let s1 = h1.seq as usize;
                let l0 = h0.lit as usize;
                let l1 = h1.lit as usize;
                dec.group_scratch.resize(group_out_len + WILDCOPY_SLACK, 0);

                let mut eo_pos = h0.extra_of as usize;
                let written = match &self.lengths {
                    SeqLengths::Fused {
                        fast_lut,
                        tok,
                        extra_tok,
                        ..
                    } => {
                        tok.decode_range_with(&mut dec.byte_dec, s0, s1, &mut dec.tok_buf)?;
                        let s_cnt = s1 - s0;
                        let mut s_need = s_cnt;
                        let mut lit_need = l1 - l0;
                        if decode_goal < group_out_len {
                            let mut et_scan = h0.extra_tok as usize;
                            let mut out_acc = 0usize;
                            let mut lit_acc = 0usize;
                            for k in 0..s_cnt {
                                let (ll_k, ml_k) = decode_fused_len(
                                    dec.tok_buf[k],
                                    fast_lut,
                                    extra_tok,
                                    &mut et_scan,
                                )?;
                                if out_acc + ll_k >= decode_goal {
                                    s_need = k;
                                    lit_need = lit_acc + (decode_goal - out_acc);
                                    break;
                                }
                                if out_acc + ll_k + ml_k >= decode_goal {
                                    s_need = k + 1;
                                    lit_need = lit_acc + ll_k;
                                    break;
                                }
                                lit_acc += ll_k;
                                out_acc += ll_k + ml_k;
                            }
                            if s_need == s_cnt && out_acc < decode_goal {
                                lit_need = (lit_acc + (decode_goal - out_acc)).min(l1 - l0);
                            }
                        }

                        if lit_need > 0 {
                            self.literals.decode_range_with(
                                &mut dec.byte_dec,
                                l0,
                                l0 + lit_need,
                                &mut dec.lit_buf,
                            )?;
                        } else {
                            dec.lit_buf.clear();
                        }
                        dec.lit_buf.resize(lit_need + WILDCOPY_SLACK, 0);

                        if s_need > 0 {
                            self.seq_of.decode_range_with(
                                &mut dec.byte_dec,
                                s0,
                                s0 + s_need,
                                &mut dec.of_buf,
                            )?;
                        } else {
                            dec.of_buf.clear();
                        }

                        let mut et_pos = h0.extra_tok as usize;
                        exec_fused_span(
                            &self.dict_padded,
                            self.dict_len,
                            false,
                            &dec.lit_buf,
                            0,
                            lit_need,
                            &dec.tok_buf[..s_need],
                            fast_lut,
                            extra_tok,
                            &mut et_pos,
                            &dec.of_buf[..s_need],
                            &self.hot_offsets,
                            &self.extra_of,
                            &mut eo_pos,
                            &mut dec.group_scratch,
                            0,
                        )?
                    }
                    SeqLengths::Split {
                        ll,
                        ml,
                        long_ll,
                        long_ml,
                    } => {
                        self.literals.decode_range_with(
                            &mut dec.byte_dec,
                            l0,
                            l1,
                            &mut dec.lit_buf,
                        )?;
                        dec.lit_buf.resize((l1 - l0) + WILDCOPY_SLACK, 0);
                        self.seq_of.decode_range_with(
                            &mut dec.byte_dec,
                            s0,
                            s1,
                            &mut dec.of_buf,
                        )?;
                        ll.decode_range_with(&mut dec.byte_dec, s0, s1, &mut dec.ll_buf)?;
                        ml.decode_range_with(&mut dec.byte_dec, s0, s1, &mut dec.ml_buf)?;
                        let mut ll_ovf = if long_ll.is_empty() {
                            0
                        } else {
                            long_ll.partition_point(|&(idx, _)| (idx as usize) < s0)
                        };
                        let mut ml_ovf = if long_ml.is_empty() {
                            0
                        } else {
                            long_ml.partition_point(|&(idx, _)| (idx as usize) < s0)
                        };
                        exec_split_span(
                            &self.dict_padded,
                            self.dict_len,
                            false,
                            &dec.lit_buf,
                            0,
                            l1 - l0,
                            &dec.ll_buf[..s1 - s0],
                            &dec.ml_buf[..s1 - s0],
                            s0,
                            long_ll,
                            &mut ll_ovf,
                            long_ml,
                            &mut ml_ovf,
                            &dec.of_buf[..s1 - s0],
                            &self.hot_offsets,
                            &self.extra_of,
                            &mut eo_pos,
                            &mut dec.group_scratch,
                            0,
                        )?
                    }
                };

                lz_ensure!(
                    written >= need_out && written <= group_out_len,
                    "Prefix group length out of bounds"
                );
                dec.cached_col_id = self.col_id;
                dec.cached_group = g_idx;
                dec.cached_group_len = written;

                dst.extend_from_slice(&dec.group_scratch[row_off..need_out]);
                Ok(())
            }
        }
    }

    /// Selective gather (e.g. Vortex filter mask pushdown): decodes `sorted_rows` into `out_bytes`.
    pub fn decode_selected_into(
        &self,
        sorted_rows: &[usize],
        dec: &mut LzPivcoDecoder,
        out_bytes: &mut Vec<u8>,
    ) -> Result<()> {
        out_bytes.clear();
        if sorted_rows.is_empty() {
            return Ok(());
        }
        for &r in sorted_rows {
            lz_ensure!(
                r < self.num_rows,
                "Selected row index {r} out of bounds for {} rows",
                self.num_rows
            );
        }

        if sorted_rows.len() <= 8 {
            let est = ((self.total_bytes as u64 * sorted_rows.len() as u64)
                / (self.num_rows.max(1) as u64)) as usize;
            out_bytes.reserve(est + 512);
            let mut row_tmp = core::mem::take(&mut dec.row_probe_buf);
            for &r in sorted_rows {
                self.get_row_into(r, dec, &mut row_tmp)?;
                out_bytes.extend_from_slice(&row_tmp);
            }
            dec.row_probe_buf = row_tmp;
            return Ok(());
        }

        // Block-lazy PIVCO stream preparation: ONLY PIVCO blocks actually touched by `sorted_rows`
        // are decoded! Contiguous range filters (`rows[5000..5400]`) touch only 1–2 blocks!
        LzPivcoDecoder::prepare_lazy_stream(
            &self.literals,
            self.total_lits,
            &mut dec.lit_blk_done,
            &mut dec.lit_buf,
        );

        if let IndexLayout::PureLiteralsFixed {
            row_len,
            template,
            var_positions,
            var_runs,
            raw_positions,
            raw_runs,
            raw_var_bytes,
            head_detached,
        } = &self.index
        {
            let rlen = *row_len as usize;
            out_bytes.reserve(sorted_rows.len() * rlen + WILDCOPY_SLACK);
            if template.is_empty() {
                for &r in sorted_rows {
                    let b0 = r * rlen;
                    let b1 = b0 + rlen;
                    LzPivcoDecoder::ensure_stream_range_decoded(
                        &mut dec.byte_dec,
                        &self.literals,
                        self.total_lits,
                        b0,
                        b1,
                        &mut dec.lit_blk_done,
                        &mut dec.lit_buf,
                    )?;
                    out_bytes.extend_from_slice(&dec.lit_buf[b0..b1]);
                }
                return Ok(());
            }
            let vstride = var_positions.len();
            let rstride = raw_positions.len();
            let lcp_len = self.common_prefix.len();
            if *head_detached {
                let head_eb = self
                    .head_post_lcp
                    .as_ref()
                    .ok_or_else(|| lz_err!("Missing detached head_post_lcp"))?;
                let head_stream = ByteStream::Pivco(head_eb.clone());
                LzPivcoDecoder::prepare_lazy_stream(
                    &head_stream,
                    self.num_rows,
                    &mut dec.tok_blk_done,
                    &mut dec.tok_buf,
                );
                for &r in sorted_rows {
                    LzPivcoDecoder::ensure_stream_range_decoded(
                        &mut dec.byte_dec,
                        &head_stream,
                        self.num_rows,
                        r,
                        r + 1,
                        &mut dec.tok_blk_done,
                        &mut dec.tok_buf,
                    )?;
                }
            }
            let raw_ptr = raw_var_bytes.as_ptr();
            for &r in sorted_rows {
                let dst_base = out_bytes.len();
                out_bytes.extend_from_slice(template);
                let out_ptr = out_bytes.as_mut_ptr();
                if *head_detached {
                    out_bytes[dst_base + lcp_len] = dec.tok_buf[r];
                }
                if vstride > 0 {
                    let b0 = r * vstride;
                    let b1 = b0 + vstride;
                    LzPivcoDecoder::ensure_stream_range_decoded(
                        &mut dec.byte_dec,
                        &self.literals,
                        self.total_lits,
                        b0,
                        b1,
                        &mut dec.lit_blk_done,
                        &mut dec.lit_buf,
                    )?;
                    let lit_ptr = dec.lit_buf.as_ptr();
                    let mut src_pos = b0;
                    for &(off, len) in var_runs {
                        let l = usize::from(len);
                        unsafe {
                            copy_small_exact(
                                out_ptr.add(dst_base + usize::from(off)),
                                lit_ptr.add(src_pos),
                                l,
                            );
                        }
                        src_pos += l;
                    }
                }
                if rstride > 0 {
                    let mut r_pos = r * rstride;
                    for &(off, len) in raw_runs {
                        let l = usize::from(len);
                        unsafe {
                            copy_small_exact(
                                out_ptr.add(dst_base + usize::from(off)),
                                raw_ptr.add(r_pos),
                                l,
                            );
                        }
                        r_pos += l;
                    }
                }
            }
            return Ok(());
        }

        if let IndexLayout::PureLiteralsVar {
            byte_checkpoints,
            row_lens,
            long_row_lens,
        } = &self.index
        {
            let est = ((self.total_bytes as u64 * sorted_rows.len() as u64)
                / (self.num_rows.max(1) as u64)) as usize;
            out_bytes.reserve(est + 512);
            for &row_idx in sorted_rows {
                let cp_idx = row_idx / ROW_CHECKPOINT_STRIDE;
                let base_row = cp_idx * ROW_CHECKPOINT_STRIDE;
                let rem = row_idx - base_row;
                let off_add = sum_u8_prefix_32(&row_lens[base_row..], base_row, rem, |r| {
                    lookup_overflow(long_row_lens, r)
                })?;
                let b0 = (byte_checkpoints[cp_idx] as usize) + off_add;
                let rl = row_lens[row_idx];
                let rlen = if rl == 0xFF {
                    lookup_overflow(long_row_lens, row_idx as u32)?
                } else {
                    usize::from(rl)
                };
                LzPivcoDecoder::ensure_stream_range_decoded(
                    &mut dec.byte_dec,
                    &self.literals,
                    self.total_lits,
                    b0,
                    b0 + rlen,
                    &mut dec.lit_blk_done,
                    &mut dec.lit_buf,
                )?;
                out_bytes.extend_from_slice(&dec.lit_buf[b0..b0 + rlen]);
            }
            return Ok(());
        }
        LzPivcoDecoder::prepare_lazy_stream(
            &self.seq_of,
            self.num_seqs,
            &mut dec.of_blk_done,
            &mut dec.of_buf,
        );
        match &self.lengths {
            SeqLengths::Fused { tok, .. } => {
                LzPivcoDecoder::prepare_lazy_stream(
                    tok,
                    self.num_seqs,
                    &mut dec.tok_blk_done,
                    &mut dec.tok_buf,
                );
            }
            SeqLengths::Split { ll, ml, .. } => {
                LzPivcoDecoder::prepare_lazy_stream(
                    ll,
                    self.num_seqs,
                    &mut dec.tok_blk_done,
                    &mut dec.ll_buf,
                );
                LzPivcoDecoder::prepare_lazy_stream(
                    ml,
                    self.num_seqs,
                    &mut dec.ml_blk_done,
                    &mut dec.ml_buf,
                );
            }
        }

        let est = ((self.total_bytes as u64 * sorted_rows.len() as u64)
            / (self.num_rows.max(1) as u64)) as usize;
        out_bytes.reserve(est + 1024 + WILDCOPY_SLACK);

        match &self.index {
            IndexLayout::PureLiteralsFixed { .. } | IndexLayout::PureLiteralsVar { .. } => {
                unreachable!()
            }
            IndexLayout::PerRowCompact { .. } | IndexLayout::PerRowSplit { .. } => {
                let lcp_len = self.common_prefix.len();
                let mut cur_eo_seq = 0usize;
                let mut cur_eo_val = 0usize;
                let mut cur_et_seq = 0usize;
                let mut cur_et_val = 0usize;

                for &row_idx in sorted_rows {
                    let (cp, cp_next, s0, sc, l0, lc) = self.resolve_per_row_span(row_idx)?;
                    LzPivcoDecoder::ensure_stream_range_decoded(
                        &mut dec.byte_dec,
                        &self.literals,
                        self.total_lits,
                        l0,
                        l0 + lc,
                        &mut dec.lit_blk_done,
                        &mut dec.lit_buf,
                    )?;

                    let of_decode_start = if cp_next.extra_of_base == cp.extra_of_base {
                        s0
                    } else if s0 >= cur_eo_seq && s0 - cur_eo_seq <= 32 {
                        cur_eo_seq
                    } else {
                        cp.seq_base as usize
                    };
                    LzPivcoDecoder::ensure_stream_range_decoded(
                        &mut dec.byte_dec,
                        &self.seq_of,
                        self.num_seqs,
                        of_decode_start,
                        s0 + sc,
                        &mut dec.of_blk_done,
                        &mut dec.of_buf,
                    )?;

                    let mut eo_pos = if cp_next.extra_of_base == cp.extra_of_base {
                        cur_eo_val = cp.extra_of_base as usize;
                        cur_eo_val
                    } else if s0 >= cur_eo_seq && s0 - cur_eo_seq <= 32 {
                        cur_eo_val += sum_of_extra_bytes(&dec.of_buf[cur_eo_seq..s0]);
                        cur_eo_val
                    } else {
                        let cp_s = cp.seq_base as usize;
                        cur_eo_val =
                            (cp.extra_of_base as usize) + sum_of_extra_bytes(&dec.of_buf[cp_s..s0]);
                        cur_eo_val
                    };

                    match &self.lengths {
                        SeqLengths::Fused {
                            fast_lut,
                            tok,
                            extra_tok,
                            ..
                        } => {
                            let tok_decode_start = if cp_next.extra_tok_base == cp.extra_tok_base {
                                s0
                            } else if s0 >= cur_et_seq && s0 - cur_et_seq <= 32 {
                                cur_et_seq
                            } else {
                                cp.seq_base as usize
                            };
                            LzPivcoDecoder::ensure_stream_range_decoded(
                                &mut dec.byte_dec,
                                tok,
                                self.num_seqs,
                                tok_decode_start,
                                s0 + sc,
                                &mut dec.tok_blk_done,
                                &mut dec.tok_buf,
                            )?;

                            let mut et_pos = if cp_next.extra_tok_base == cp.extra_tok_base {
                                cur_et_val = cp.extra_tok_base as usize;
                                cur_et_val
                            } else if s0 >= cur_et_seq && s0 - cur_et_seq <= 32 {
                                cur_et_val += sum_tok_extra_bytes(&dec.tok_buf[cur_et_seq..s0]);
                                cur_et_val
                            } else {
                                let cp_s = cp.seq_base as usize;
                                cur_et_val = (cp.extra_tok_base as usize)
                                    + sum_tok_extra_bytes(&dec.tok_buf[cp_s..s0]);
                                cur_et_val
                            };

                            let mut max_out = lc;
                            let mut probe_et = et_pos;
                            for s in s0..s0 + sc {
                                let (_, mlen) = decode_fused_len(
                                    dec.tok_buf[s],
                                    fast_lut,
                                    extra_tok,
                                    &mut probe_et,
                                )?;
                                max_out += mlen;
                            }
                            let cur_out = out_bytes.len();
                            out_bytes.resize(cur_out + lcp_len + max_out + WILDCOPY_SLACK, 0);
                            if lcp_len > 0 {
                                copy_padded_to_out(
                                    out_bytes,
                                    cur_out,
                                    &self.lcp_padded,
                                    0,
                                    lcp_len,
                                );
                            }
                            let written = exec_fused_span(
                                &self.dict_padded,
                                self.dict_len,
                                self.dict_only,
                                &dec.lit_buf,
                                l0,
                                lc,
                                &dec.tok_buf[s0..s0 + sc],
                                fast_lut,
                                extra_tok,
                                &mut et_pos,
                                &dec.of_buf[s0..s0 + sc],
                                &self.hot_offsets,
                                &self.extra_of,
                                &mut eo_pos,
                                out_bytes,
                                cur_out + lcp_len,
                            )?;
                            out_bytes.truncate(cur_out + lcp_len + written);
                            cur_eo_seq = s0 + sc;
                            cur_eo_val = eo_pos;
                            cur_et_seq = s0 + sc;
                            cur_et_val = et_pos;
                        }
                        SeqLengths::Split {
                            ll,
                            ml,
                            long_ll,
                            long_ml,
                        } => {
                            LzPivcoDecoder::ensure_stream_range_decoded(
                                &mut dec.byte_dec,
                                ll,
                                self.num_seqs,
                                s0,
                                s0 + sc,
                                &mut dec.tok_blk_done,
                                &mut dec.ll_buf,
                            )?;
                            LzPivcoDecoder::ensure_stream_range_decoded(
                                &mut dec.byte_dec,
                                ml,
                                self.num_seqs,
                                s0,
                                s0 + sc,
                                &mut dec.ml_blk_done,
                                &mut dec.ml_buf,
                            )?;

                            let mut ll_ovf = if long_ll.is_empty() {
                                0
                            } else {
                                long_ll.partition_point(|&(idx, _)| (idx as usize) < s0)
                            };
                            let mut ml_ovf = if long_ml.is_empty() {
                                0
                            } else {
                                long_ml.partition_point(|&(idx, _)| (idx as usize) < s0)
                            };
                            let mut max_out = lc;
                            let mut ml_cur = ml_ovf;
                            for s in s0..s0 + sc {
                                max_out += MIN_MATCH
                                    + if dec.ml_buf[s] == 255 {
                                        let v = long_ml.get(ml_cur).map_or(0, |&(_, m)| m as usize);
                                        ml_cur += 1;
                                        v
                                    } else {
                                        usize::from(dec.ml_buf[s])
                                    };
                            }
                            let cur_out = out_bytes.len();
                            out_bytes.resize(cur_out + lcp_len + max_out + WILDCOPY_SLACK, 0);
                            if lcp_len > 0 {
                                copy_padded_to_out(
                                    out_bytes,
                                    cur_out,
                                    &self.lcp_padded,
                                    0,
                                    lcp_len,
                                );
                            }
                            let written = exec_split_span(
                                &self.dict_padded,
                                self.dict_len,
                                self.dict_only,
                                &dec.lit_buf,
                                l0,
                                lc,
                                &dec.ll_buf[s0..s0 + sc],
                                &dec.ml_buf[s0..s0 + sc],
                                s0,
                                long_ll,
                                &mut ll_ovf,
                                long_ml,
                                &mut ml_ovf,
                                &dec.of_buf[s0..s0 + sc],
                                &self.hot_offsets,
                                &self.extra_of,
                                &mut eo_pos,
                                out_bytes,
                                cur_out + lcp_len,
                            )?;
                            out_bytes.truncate(cur_out + lcp_len + written);
                            cur_eo_seq = s0 + sc;
                            cur_eo_val = eo_pos;
                        }
                    }
                }
            }
            IndexLayout::Grouped {
                group_rows,
                groups,
                row_lens,
                long_row_lens,
            } => {
                LzPivcoDecoder::prepare_lazy_stream(
                    row_lens,
                    self.num_rows,
                    &mut dec.rlens_blk_done,
                    &mut dec.rlens_buf,
                );
                let mut active_group = usize::MAX;
                let mut cursor_row = 0usize;
                let mut cursor_off = 0usize;

                for &row_idx in sorted_rows {
                    let g_idx = row_idx / *group_rows;
                    let first_row = g_idx * *group_rows;
                    let end_row = first_row.saturating_add(*group_rows).min(self.num_rows);
                    if g_idx != active_group {
                        LzPivcoDecoder::ensure_stream_range_decoded(
                            &mut dec.byte_dec,
                            row_lens,
                            self.num_rows,
                            first_row,
                            end_row,
                            &mut dec.rlens_blk_done,
                            &mut dec.rlens_buf,
                        )?;
                        let h0 = groups[g_idx];
                        let h1 = groups[g_idx + 1];
                        let group_out_len = (h1.out - h0.out) as usize;
                        let s0 = h0.seq as usize;
                        let s1 = h1.seq as usize;
                        let l0 = h0.lit as usize;
                        let l1 = h1.lit as usize;
                        let lc = l1 - l0;

                        LzPivcoDecoder::ensure_stream_range_decoded(
                            &mut dec.byte_dec,
                            &self.literals,
                            self.total_lits,
                            l0,
                            l1,
                            &mut dec.lit_blk_done,
                            &mut dec.lit_buf,
                        )?;
                        LzPivcoDecoder::ensure_stream_range_decoded(
                            &mut dec.byte_dec,
                            &self.seq_of,
                            self.num_seqs,
                            s0,
                            s1,
                            &mut dec.of_blk_done,
                            &mut dec.of_buf,
                        )?;

                        dec.group_scratch.resize(group_out_len + WILDCOPY_SLACK, 0);
                        let mut eo_pos = h0.extra_of as usize;
                        let written = match &self.lengths {
                            SeqLengths::Fused {
                                fast_lut,
                                tok,
                                extra_tok,
                                ..
                            } => {
                                LzPivcoDecoder::ensure_stream_range_decoded(
                                    &mut dec.byte_dec,
                                    tok,
                                    self.num_seqs,
                                    s0,
                                    s1,
                                    &mut dec.tok_blk_done,
                                    &mut dec.tok_buf,
                                )?;
                                let mut et_pos = h0.extra_tok as usize;
                                exec_fused_span(
                                    &self.dict_padded,
                                    self.dict_len,
                                    false,
                                    &dec.lit_buf,
                                    l0,
                                    lc,
                                    &dec.tok_buf[s0..s1],
                                    fast_lut,
                                    extra_tok,
                                    &mut et_pos,
                                    &dec.of_buf[s0..s1],
                                    &self.hot_offsets,
                                    &self.extra_of,
                                    &mut eo_pos,
                                    &mut dec.group_scratch,
                                    0,
                                )?
                            }
                            SeqLengths::Split {
                                ll,
                                ml,
                                long_ll,
                                long_ml,
                            } => {
                                LzPivcoDecoder::ensure_stream_range_decoded(
                                    &mut dec.byte_dec,
                                    ll,
                                    self.num_seqs,
                                    s0,
                                    s1,
                                    &mut dec.tok_blk_done,
                                    &mut dec.ll_buf,
                                )?;
                                LzPivcoDecoder::ensure_stream_range_decoded(
                                    &mut dec.byte_dec,
                                    ml,
                                    self.num_seqs,
                                    s0,
                                    s1,
                                    &mut dec.ml_blk_done,
                                    &mut dec.ml_buf,
                                )?;
                                let mut ll_ovf = if long_ll.is_empty() {
                                    0
                                } else {
                                    long_ll.partition_point(|&(idx, _)| (idx as usize) < s0)
                                };
                                let mut ml_ovf = if long_ml.is_empty() {
                                    0
                                } else {
                                    long_ml.partition_point(|&(idx, _)| (idx as usize) < s0)
                                };
                                exec_split_span(
                                    &self.dict_padded,
                                    self.dict_len,
                                    false,
                                    &dec.lit_buf,
                                    l0,
                                    lc,
                                    &dec.ll_buf[s0..s1],
                                    &dec.ml_buf[s0..s1],
                                    s0,
                                    long_ll,
                                    &mut ll_ovf,
                                    long_ml,
                                    &mut ml_ovf,
                                    &dec.of_buf[s0..s1],
                                    &self.hot_offsets,
                                    &self.extra_of,
                                    &mut eo_pos,
                                    &mut dec.group_scratch,
                                    0,
                                )?
                            }
                        };
                        lz_ensure_eq!(written, group_out_len, "Selective group length mismatch");
                        active_group = g_idx;
                        cursor_row = first_row;
                        cursor_off = 0;
                    }
                    if row_idx < cursor_row {
                        cursor_row = first_row;
                        cursor_off = 0;
                    }
                    while cursor_row < row_idx {
                        let rl = dec.rlens_buf[cursor_row];
                        cursor_off += if rl == 255 {
                            lookup_overflow(long_row_lens, cursor_row as u32)?
                        } else {
                            usize::from(rl)
                        };
                        cursor_row += 1;
                    }
                    let target_rl = dec.rlens_buf[row_idx];
                    let target_len = if target_rl == 255 {
                        lookup_overflow(long_row_lens, row_idx as u32)?
                    } else {
                        usize::from(target_rl)
                    };
                    out_bytes
                        .extend_from_slice(&dec.group_scratch[cursor_off..cursor_off + target_len]);
                }
            }
        }
        Ok(())
    }

    /// Compressed-domain point prefix check (`rows[row_idx].starts_with(prefix)`), short-circuiting
    /// via `common_prefix`, fixed-length template bytes, and `OP-PHA` `head_post_lcp` before
    /// touching LZ or literal blocks.
    pub fn row_starts_with(
        &self,
        row_idx: usize,
        prefix: &[u8],
        dec: &mut LzPivcoDecoder,
    ) -> Result<bool> {
        lz_ensure!(
            row_idx < self.num_rows,
            "Row index {row_idx} out of bounds for {} rows",
            self.num_rows
        );
        if prefix.is_empty() {
            return Ok(true);
        }
        let lcp_len = self.common_prefix.len();
        let cmp_lcp = prefix.len().min(lcp_len);
        if prefix[..cmp_lcp] != self.common_prefix[..cmp_lcp] {
            return Ok(false);
        }
        if prefix.len() <= lcp_len {
            return Ok(true);
        }

        if let IndexLayout::PureLiteralsFixed {
            row_len,
            template,
            raw_positions,
            raw_var_bytes,
            ..
        } = &self.index
        {
            let rlen = *row_len as usize;
            if prefix.len() > rlen {
                return Ok(false);
            }
            if !template.is_empty() && !raw_positions.is_empty() {
                let rstride = raw_positions.len();
                let r_base = row_idx * rstride;
                for (ri, &rp_u8) in raw_positions.iter().enumerate() {
                    let rp = usize::from(rp_u8);
                    if rp >= prefix.len() {
                        break;
                    }
                    if raw_var_bytes[r_base + ri] != prefix[rp] {
                        return Ok(false);
                    }
                }
            }
        } else if let IndexLayout::PureLiteralsVar {
            row_lens,
            long_row_lens,
            ..
        } = &self.index
        {
            let rl = row_lens[row_idx];
            let rlen = if rl == 0xFF {
                lookup_overflow(long_row_lens, row_idx as u32)?
            } else {
                usize::from(rl)
            };
            if prefix.len() > rlen {
                return Ok(false);
            }
        } else if let IndexLayout::Grouped {
            row_lens,
            long_row_lens,
            ..
        } = &self.index
        {
            let rl = row_lens.get_byte(row_idx)?;
            let rlen = if rl == 0xFF {
                lookup_overflow(long_row_lens, row_idx as u32)?
            } else {
                usize::from(rl)
            };
            if prefix.len() > rlen {
                return Ok(false);
            }
        }

        if let Some(head_eb) = &self.head_post_lcp {
            let hb = head_eb.get(row_idx)?;
            if self.all_rows_gt_lcp {
                if hb != prefix[lcp_len] {
                    return Ok(false);
                }
                if prefix.len() == lcp_len + 1 {
                    return Ok(true);
                }
            } else if prefix[lcp_len] != 0 && hb != prefix[lcp_len] {
                return Ok(false);
            }
        }

        // Zero-literal-decode Sequence-0 short-circuit for `PerRow` (`dict_only` hot match)!
        if self.dict_only
            && matches!(
                self.index,
                IndexLayout::PerRowCompact { .. } | IndexLayout::PerRowSplit { .. }
            )
            && let SeqLengths::Fused { fast_lut, tok, .. } = &self.lengths
        {
            let (cp, cp_next, seq_start, sc, _, _) = self.resolve_per_row_span(row_idx)?;
            if sc > 0
                && cp_next.extra_of_base == cp.extra_of_base
                && cp_next.extra_tok_base == cp.extra_tok_base
            {
                let t0 = tok.get_byte(seq_start)?;
                let oc0 = self.seq_of.get_byte(seq_start)?;
                if t0 < 254 && (3..OF_NEAR_BASE).contains(&oc0) {
                    let packed = fast_lut[usize::from(t0)];
                    let ll0 = usize::from(packed & 0xFF);
                    let ml0 = MIN_MATCH + usize::from(packed >> 8);
                    if ll0 == 0 {
                        let dict_rel = self.hot_offsets[usize::from(oc0 - 3)] as usize;
                        if dict_rel <= self.dict_len {
                            let dpos = self.dict_len - dict_rel;
                            let rem_pfx = &prefix[lcp_len..];
                            let cmp_n = ml0.min(rem_pfx.len());
                            if self.dict_padded[dpos..dpos + cmp_n] != rem_pfx[..cmp_n] {
                                return Ok(false);
                            }
                            if ml0 >= rem_pfx.len() {
                                return Ok(true);
                            }
                        }
                    }
                }
            }
        }

        let mut row_tmp = core::mem::take(&mut dec.row_probe_buf);
        let res = self.get_row_into(row_idx, dec, &mut row_tmp);
        let matched = res.map(|()| row_tmp.starts_with(prefix));
        dec.row_probe_buf = row_tmp;
        matched
    }

    /// Compressed-domain point equality check (`rows[row_idx] == needle`), rejecting length,
    /// `common_prefix`, template invariants, and `head_post_lcp` mismatches before row decode.
    pub fn row_equals(
        &self,
        row_idx: usize,
        needle: &[u8],
        dec: &mut LzPivcoDecoder,
    ) -> Result<bool> {
        lz_ensure!(
            row_idx < self.num_rows,
            "Row index {row_idx} out of bounds for {} rows",
            self.num_rows
        );
        let lcp_len = self.common_prefix.len();
        if needle.len() < lcp_len || needle[..lcp_len] != self.common_prefix[..] {
            return Ok(false);
        }

        match &self.index {
            IndexLayout::PureLiteralsFixed {
                row_len,
                template,
                var_positions,
                raw_positions,
                raw_var_bytes,
                head_detached,
                ..
            } => {
                let rlen = *row_len as usize;
                if needle.len() != rlen {
                    return Ok(false);
                }
                if !template.is_empty() {
                    if !raw_positions.is_empty() {
                        let rstride = raw_positions.len();
                        let r_base = row_idx * rstride;
                        for (ri, &rp_u8) in raw_positions.iter().enumerate() {
                            if raw_var_bytes[r_base + ri] != needle[usize::from(rp_u8)] {
                                return Ok(false);
                            }
                        }
                        if var_positions.is_empty() && !*head_detached {
                            return Ok(true);
                        }
                    } else if var_positions.is_empty() && !*head_detached {
                        return Ok(needle == template.as_slice());
                    }
                }
            }
            IndexLayout::PureLiteralsVar {
                row_lens,
                long_row_lens,
                ..
            } => {
                let rl = row_lens[row_idx];
                let rlen = if rl == 0xFF {
                    lookup_overflow(long_row_lens, row_idx as u32)?
                } else {
                    usize::from(rl)
                };
                if needle.len() != rlen {
                    return Ok(false);
                }
            }
            IndexLayout::PerRowCompact {
                row_meta,
                long_row_meta,
                ..
            } => {
                let (sc, lc) =
                    lookup_compact_meta(row_meta[row_idx], row_idx as u32, long_row_meta)?;
                if sc == 0 && lcp_len + lc != needle.len() {
                    return Ok(false);
                }
                if lcp_len + lc + sc * MIN_MATCH > needle.len() {
                    return Ok(false);
                }
            }
            IndexLayout::PerRowSplit {
                row_sc,
                row_lc,
                long_row_meta,
                ..
            } => {
                let (sc, lc) = lookup_split_meta(
                    row_sc[row_idx],
                    row_lc[row_idx],
                    row_idx as u32,
                    long_row_meta,
                )?;
                if sc == 0 && lcp_len + lc != needle.len() {
                    return Ok(false);
                }
                if lcp_len + lc + sc * MIN_MATCH > needle.len() {
                    return Ok(false);
                }
            }
            IndexLayout::Grouped {
                row_lens,
                long_row_lens,
                ..
            } => {
                let rl = row_lens.get_byte(row_idx)?;
                let rlen = if rl == 0xFF {
                    lookup_overflow(long_row_lens, row_idx as u32)?
                } else {
                    usize::from(rl)
                };
                if needle.len() != rlen {
                    return Ok(false);
                }
            }
        }

        if needle.len() > lcp_len
            && let Some(head_eb) = &self.head_post_lcp
        {
            let hb = head_eb.get(row_idx)?;
            if self.all_rows_gt_lcp || needle[lcp_len] != 0 {
                if hb != needle[lcp_len] {
                    return Ok(false);
                }
                if needle.len() == lcp_len + 1
                    && matches!(
                        &self.index,
                        IndexLayout::PureLiteralsFixed { row_len, .. } if *row_len as usize == needle.len()
                    )
                {
                    return Ok(true);
                }
            }
        }

        // Zero-literal-decode Sequence-0 reject for `PerRow` equality misses!
        if self.dict_only
            && needle.len() > lcp_len
            && matches!(
                self.index,
                IndexLayout::PerRowCompact { .. } | IndexLayout::PerRowSplit { .. }
            )
            && let SeqLengths::Fused { fast_lut, tok, .. } = &self.lengths
        {
            let (cp, cp_next, seq_start, sc, _, _) = self.resolve_per_row_span(row_idx)?;
            if sc > 0
                && cp_next.extra_of_base == cp.extra_of_base
                && cp_next.extra_tok_base == cp.extra_tok_base
            {
                let t0 = tok.get_byte(seq_start)?;
                let oc0 = self.seq_of.get_byte(seq_start)?;
                if t0 < 254 && (3..OF_NEAR_BASE).contains(&oc0) {
                    let packed = fast_lut[usize::from(t0)];
                    let ll0 = usize::from(packed & 0xFF);
                    let ml0 = MIN_MATCH + usize::from(packed >> 8);
                    if ll0 == 0 {
                        let dict_rel = self.hot_offsets[usize::from(oc0 - 3)] as usize;
                        if dict_rel <= self.dict_len {
                            let dpos = self.dict_len - dict_rel;
                            let rem_n = &needle[lcp_len..];
                            if ml0 > rem_n.len()
                                || self.dict_padded[dpos..dpos + ml0] != rem_n[..ml0]
                            {
                                return Ok(false);
                            }
                        }
                    }
                }
            }
        }

        let mut row_tmp = core::mem::take(&mut dec.row_probe_buf);
        let res = self.get_row_into(row_idx, dec, &mut row_tmp);
        let matched = res.map(|()| row_tmp.as_slice() == needle);
        dec.row_probe_buf = row_tmp;
        matched
    }

    fn verify_prefix_candidates(
        &self,
        cands: &[usize],
        prefix: &[u8],
        dec: &mut LzPivcoDecoder,
        out_rows: &mut Vec<usize>,
    ) -> Result<()> {
        if cands.is_empty() {
            return Ok(());
        }
        if cands.len() <= 8 {
            let mut row_tmp = core::mem::take(&mut dec.row_probe_buf);
            for &r in cands {
                self.get_row_into(r, dec, &mut row_tmp)?;
                if row_tmp.starts_with(prefix) {
                    out_rows.push(r);
                }
            }
            dec.row_probe_buf = row_tmp;
            return Ok(());
        }

        if let IndexLayout::PureLiteralsFixed {
            row_len,
            template,
            var_positions,
            raw_positions,
            raw_var_bytes,
            head_detached,
            ..
        } = &self.index
        {
            let rlen = *row_len as usize;
            if prefix.len() > rlen {
                return Ok(());
            }
            if !template.is_empty() {
                let lcp_len = self.common_prefix.len();
                let vstride = var_positions.len();
                let rstride = raw_positions.len();
                let mut vp_checks: Vec<(usize, u8)> = Vec::new();
                for (vp_idx, &p_u8) in var_positions.iter().enumerate() {
                    let p = usize::from(p_u8);
                    if p < prefix.len() {
                        vp_checks.push((vp_idx, prefix[p]));
                    }
                }
                let mut rp_checks: Vec<(usize, u8)> = Vec::new();
                for (rp_idx, &p_u8) in raw_positions.iter().enumerate() {
                    let p = usize::from(p_u8);
                    if p < prefix.len() {
                        rp_checks.push((rp_idx, prefix[p]));
                    }
                }
                for (j, &pb) in prefix.iter().enumerate().skip(lcp_len) {
                    if *head_detached && j == lcp_len {
                        continue;
                    }
                    if var_positions.binary_search(&(j as u8)).is_err()
                        && raw_positions.binary_search(&(j as u8)).is_err()
                        && template[j] != pb
                    {
                        return Ok(());
                    }
                }
                if vp_checks.is_empty() && rp_checks.is_empty() {
                    out_rows.extend_from_slice(cands);
                    return Ok(());
                }
                if vp_checks.is_empty() {
                    for &r in cands {
                        let rbase = r * rstride;
                        if rp_checks
                            .iter()
                            .all(|&(ri, exp)| raw_var_bytes[rbase + ri] == exp)
                        {
                            out_rows.push(r);
                        }
                    }
                    return Ok(());
                }
                let min_vp = vp_checks[0].0;
                let max_vp = vp_checks[vp_checks.len() - 1].0 + 1;
                LzPivcoDecoder::prepare_lazy_stream(
                    &self.literals,
                    self.total_lits,
                    &mut dec.lit_blk_done,
                    &mut dec.lit_buf,
                );
                for &r in cands {
                    if rstride > 0 {
                        let rbase = r * rstride;
                        if !rp_checks
                            .iter()
                            .all(|&(ri, exp)| raw_var_bytes[rbase + ri] == exp)
                        {
                            continue;
                        }
                    }
                    let base = r * vstride;
                    LzPivcoDecoder::ensure_stream_range_decoded(
                        &mut dec.byte_dec,
                        &self.literals,
                        self.total_lits,
                        base + min_vp,
                        base + max_vp,
                        &mut dec.lit_blk_done,
                        &mut dec.lit_buf,
                    )?;
                    if vp_checks
                        .iter()
                        .all(|&(vi, exp)| dec.lit_buf[base + vi] == exp)
                    {
                        out_rows.push(r);
                    }
                }
                return Ok(());
            }
        }

        // General block-lazy verification across surviving candidates:
        let mut row_tmp = core::mem::take(&mut dec.row_probe_buf);
        if matches!(
            self.index,
            IndexLayout::PerRowCompact { .. } | IndexLayout::PerRowSplit { .. }
        ) {
            let lcp_len = self.common_prefix.len();
            let need_suffix = &prefix[lcp_len..];
            LzPivcoDecoder::prepare_lazy_stream(
                &self.literals,
                self.total_lits,
                &mut dec.lit_blk_done,
                &mut dec.lit_buf,
            );
            LzPivcoDecoder::prepare_lazy_stream(
                &self.seq_of,
                self.num_seqs,
                &mut dec.of_blk_done,
                &mut dec.of_buf,
            );
            match &self.lengths {
                SeqLengths::Fused { tok, .. } => {
                    LzPivcoDecoder::prepare_lazy_stream(
                        tok,
                        self.num_seqs,
                        &mut dec.tok_blk_done,
                        &mut dec.tok_buf,
                    );
                }
                SeqLengths::Split { ll, ml, .. } => {
                    LzPivcoDecoder::prepare_lazy_stream(
                        ll,
                        self.num_seqs,
                        &mut dec.tok_blk_done,
                        &mut dec.ll_buf,
                    );
                    LzPivcoDecoder::prepare_lazy_stream(
                        ml,
                        self.num_seqs,
                        &mut dec.ml_blk_done,
                        &mut dec.ml_buf,
                    );
                }
            }
            let mut cur_eo_seq = 0usize;
            let mut cur_eo_val = 0usize;
            let mut cur_et_seq = 0usize;
            let mut cur_et_val = 0usize;

            for &row_idx in cands {
                let (cp, cp_next, s0, sc, l0, lc) = self.resolve_per_row_span(row_idx)?;
                if sc == 0 {
                    if lc >= need_suffix.len() {
                        LzPivcoDecoder::ensure_stream_range_decoded(
                            &mut dec.byte_dec,
                            &self.literals,
                            self.total_lits,
                            l0,
                            l0 + need_suffix.len(),
                            &mut dec.lit_blk_done,
                            &mut dec.lit_buf,
                        )?;
                        if &dec.lit_buf[l0..l0 + need_suffix.len()] == need_suffix {
                            out_rows.push(row_idx);
                        }
                    }
                    continue;
                }
                let of_decode_start = if cp_next.extra_of_base == cp.extra_of_base {
                    s0
                } else if s0 >= cur_eo_seq && s0 - cur_eo_seq <= 32 {
                    cur_eo_seq
                } else {
                    cp.seq_base as usize
                };
                LzPivcoDecoder::ensure_stream_range_decoded(
                    &mut dec.byte_dec,
                    &self.seq_of,
                    self.num_seqs,
                    of_decode_start,
                    s0 + sc,
                    &mut dec.of_blk_done,
                    &mut dec.of_buf,
                )?;
                let mut eo_pos = if cp_next.extra_of_base == cp.extra_of_base {
                    cur_eo_val = cp.extra_of_base as usize;
                    cur_eo_val
                } else if s0 >= cur_eo_seq && s0 - cur_eo_seq <= 32 {
                    cur_eo_val += sum_of_extra_bytes(&dec.of_buf[cur_eo_seq..s0]);
                    cur_eo_val
                } else {
                    let cp_s = cp.seq_base as usize;
                    cur_eo_val =
                        (cp.extra_of_base as usize) + sum_of_extra_bytes(&dec.of_buf[cp_s..s0]);
                    cur_eo_val
                };
                match &self.lengths {
                    SeqLengths::Fused {
                        fast_lut,
                        tok,
                        extra_tok,
                        ..
                    } => {
                        let tok_decode_start = if cp_next.extra_tok_base == cp.extra_tok_base {
                            s0
                        } else if s0 >= cur_et_seq && s0 - cur_et_seq <= 32 {
                            cur_et_seq
                        } else {
                            cp.seq_base as usize
                        };
                        LzPivcoDecoder::ensure_stream_range_decoded(
                            &mut dec.byte_dec,
                            tok,
                            self.num_seqs,
                            tok_decode_start,
                            s0 + sc,
                            &mut dec.tok_blk_done,
                            &mut dec.tok_buf,
                        )?;
                        let mut et_pos = if cp_next.extra_tok_base == cp.extra_tok_base {
                            cur_et_val = cp.extra_tok_base as usize;
                            cur_et_val
                        } else if s0 >= cur_et_seq && s0 - cur_et_seq <= 32 {
                            cur_et_val += sum_tok_extra_bytes(&dec.tok_buf[cur_et_seq..s0]);
                            cur_et_val
                        } else {
                            let cp_s = cp.seq_base as usize;
                            cur_et_val = (cp.extra_tok_base as usize)
                                + sum_tok_extra_bytes(&dec.tok_buf[cp_s..s0]);
                            cur_et_val
                        };

                        // Streaming zero-output-write prefix compare for `dict_only` rows:
                        // skips decoding `self.literals` whenever dictionary matches cover or reject `need_suffix`!
                        if self.dict_only {
                            let saved_eo = eo_pos;
                            let saved_et = et_pos;
                            let mut rep = [1usize, 4, 8];
                            let mut cur_pos = 0usize;
                            let mut lit_rel = 0usize;
                            let mut matched = true;
                            for s in s0..s0 + sc {
                                if cur_pos >= need_suffix.len() {
                                    break;
                                }
                                let (ll, mlen) = decode_fused_len(
                                    dec.tok_buf[s],
                                    fast_lut,
                                    extra_tok,
                                    &mut et_pos,
                                )?;
                                if ll > 0 {
                                    let cmp_ll = ll.min(need_suffix.len() - cur_pos);
                                    LzPivcoDecoder::ensure_stream_range_decoded(
                                        &mut dec.byte_dec,
                                        &self.literals,
                                        self.total_lits,
                                        l0 + lit_rel,
                                        l0 + lit_rel + cmp_ll,
                                        &mut dec.lit_blk_done,
                                        &mut dec.lit_buf,
                                    )?;
                                    if dec.lit_buf[l0 + lit_rel..l0 + lit_rel + cmp_ll]
                                        != need_suffix[cur_pos..cur_pos + cmp_ll]
                                    {
                                        matched = false;
                                        break;
                                    }
                                    lit_rel += ll;
                                    cur_pos += ll;
                                    if cur_pos >= need_suffix.len() {
                                        break;
                                    }
                                }
                                let dict_rel = resolve_dict_only_rel_v5(
                                    &mut rep,
                                    cur_pos,
                                    dec.of_buf[s],
                                    &self.hot_offsets,
                                    &self.extra_of,
                                    &mut eo_pos,
                                )?;
                                let dpos = self.dict_len - dict_rel;
                                let cmp_ml = mlen.min(need_suffix.len() - cur_pos);
                                if self.dict_padded[dpos..dpos + cmp_ml]
                                    != need_suffix[cur_pos..cur_pos + cmp_ml]
                                {
                                    matched = false;
                                    break;
                                }
                                cur_pos += mlen;
                            }
                            if matched && cur_pos < need_suffix.len() {
                                let rem_need = need_suffix.len() - cur_pos;
                                if lc - lit_rel < rem_need {
                                    matched = false;
                                } else {
                                    LzPivcoDecoder::ensure_stream_range_decoded(
                                        &mut dec.byte_dec,
                                        &self.literals,
                                        self.total_lits,
                                        l0 + lit_rel,
                                        l0 + lit_rel + rem_need,
                                        &mut dec.lit_blk_done,
                                        &mut dec.lit_buf,
                                    )?;
                                    if dec.lit_buf[l0 + lit_rel..l0 + lit_rel + rem_need]
                                        != need_suffix[cur_pos..]
                                    {
                                        matched = false;
                                    }
                                }
                            }
                            if matched {
                                out_rows.push(row_idx);
                            }
                            cur_eo_seq = s0;
                            cur_eo_val = saved_eo;
                            cur_et_seq = s0;
                            cur_et_val = saved_et;
                            continue;
                        }

                        LzPivcoDecoder::ensure_stream_range_decoded(
                            &mut dec.byte_dec,
                            &self.literals,
                            self.total_lits,
                            l0,
                            l0 + lc,
                            &mut dec.lit_blk_done,
                            &mut dec.lit_buf,
                        )?;
                        let mut max_out = lc;
                        let mut probe_et = et_pos;
                        for s in s0..s0 + sc {
                            let (_, mlen) = decode_fused_len(
                                dec.tok_buf[s],
                                fast_lut,
                                extra_tok,
                                &mut probe_et,
                            )?;
                            max_out += mlen;
                        }
                        if max_out < need_suffix.len() {
                            cur_eo_seq = s0;
                            cur_et_seq = s0;
                            continue;
                        }
                        row_tmp.resize(max_out + WILDCOPY_SLACK, 0);
                        let written = exec_fused_span(
                            &self.dict_padded,
                            self.dict_len,
                            self.dict_only,
                            &dec.lit_buf,
                            l0,
                            lc,
                            &dec.tok_buf[s0..s0 + sc],
                            fast_lut,
                            extra_tok,
                            &mut et_pos,
                            &dec.of_buf[s0..s0 + sc],
                            &self.hot_offsets,
                            &self.extra_of,
                            &mut eo_pos,
                            &mut row_tmp,
                            0,
                        )?;
                        if row_tmp[..written].starts_with(need_suffix) {
                            out_rows.push(row_idx);
                        }
                        cur_eo_seq = s0 + sc;
                        cur_eo_val = eo_pos;
                        cur_et_seq = s0 + sc;
                        cur_et_val = et_pos;
                    }
                    SeqLengths::Split { .. } => {
                        self.get_row_into(row_idx, dec, &mut row_tmp)?;
                        if row_tmp.starts_with(prefix) {
                            out_rows.push(row_idx);
                        }
                    }
                }
            }
            dec.row_probe_buf = row_tmp;
            return Ok(());
        }

        // Block-lazy group cursor verification for `IndexLayout::Grouped` (decodes each touched
        // PIVCO block and LZ group AT MOST ONCE across all candidates!):
        if let IndexLayout::Grouped {
            group_rows,
            groups,
            row_lens,
            long_row_lens,
        } = &self.index
        {
            dec.row_probe_buf = row_tmp;
            LzPivcoDecoder::prepare_lazy_stream(
                &self.literals,
                self.total_lits,
                &mut dec.lit_blk_done,
                &mut dec.lit_buf,
            );
            LzPivcoDecoder::prepare_lazy_stream(
                &self.seq_of,
                self.num_seqs,
                &mut dec.of_blk_done,
                &mut dec.of_buf,
            );
            LzPivcoDecoder::prepare_lazy_stream(
                row_lens,
                self.num_rows,
                &mut dec.rlens_blk_done,
                &mut dec.rlens_buf,
            );
            match &self.lengths {
                SeqLengths::Fused { tok, .. } => {
                    LzPivcoDecoder::prepare_lazy_stream(
                        tok,
                        self.num_seqs,
                        &mut dec.tok_blk_done,
                        &mut dec.tok_buf,
                    );
                }
                SeqLengths::Split { ll, ml, .. } => {
                    LzPivcoDecoder::prepare_lazy_stream(
                        ll,
                        self.num_seqs,
                        &mut dec.tok_blk_done,
                        &mut dec.ll_buf,
                    );
                    LzPivcoDecoder::prepare_lazy_stream(
                        ml,
                        self.num_seqs,
                        &mut dec.ml_blk_done,
                        &mut dec.ml_buf,
                    );
                }
            }

            let mut active_g = usize::MAX;
            let mut cur_r = 0usize;
            let mut cur_off = 0usize;
            for &row_idx in cands {
                let g_idx = row_idx / *group_rows;
                let first_row = g_idx * *group_rows;
                let end_row = first_row.saturating_add(*group_rows).min(self.num_rows);
                LzPivcoDecoder::ensure_stream_range_decoded(
                    &mut dec.byte_dec,
                    row_lens,
                    self.num_rows,
                    first_row,
                    end_row,
                    &mut dec.rlens_blk_done,
                    &mut dec.rlens_buf,
                )?;
                let rl_b = dec.rlens_buf[row_idx];
                let rlen = if rl_b == 0xFF {
                    lookup_overflow(long_row_lens, row_idx as u32)?
                } else {
                    usize::from(rl_b)
                };
                if rlen < prefix.len() {
                    continue;
                }

                if g_idx != active_g {
                    let h0 = groups[g_idx];
                    let h1 = groups[g_idx + 1];
                    let group_out_len = (h1.out - h0.out) as usize;
                    let s0 = h0.seq as usize;
                    let s1 = h1.seq as usize;
                    let l0 = h0.lit as usize;
                    let l1 = h1.lit as usize;
                    LzPivcoDecoder::ensure_stream_range_decoded(
                        &mut dec.byte_dec,
                        &self.literals,
                        self.total_lits,
                        l0,
                        l1,
                        &mut dec.lit_blk_done,
                        &mut dec.lit_buf,
                    )?;
                    LzPivcoDecoder::ensure_stream_range_decoded(
                        &mut dec.byte_dec,
                        &self.seq_of,
                        self.num_seqs,
                        s0,
                        s1,
                        &mut dec.of_blk_done,
                        &mut dec.of_buf,
                    )?;
                    dec.group_scratch.resize(group_out_len + WILDCOPY_SLACK, 0);
                    let mut eo_pos = h0.extra_of as usize;
                    let written = match &self.lengths {
                        SeqLengths::Fused {
                            fast_lut,
                            tok,
                            extra_tok,
                            ..
                        } => {
                            LzPivcoDecoder::ensure_stream_range_decoded(
                                &mut dec.byte_dec,
                                tok,
                                self.num_seqs,
                                s0,
                                s1,
                                &mut dec.tok_blk_done,
                                &mut dec.tok_buf,
                            )?;
                            let mut et_pos = h0.extra_tok as usize;
                            exec_fused_span(
                                &self.dict_padded,
                                self.dict_len,
                                false,
                                &dec.lit_buf,
                                l0,
                                l1 - l0,
                                &dec.tok_buf[s0..s1],
                                fast_lut,
                                extra_tok,
                                &mut et_pos,
                                &dec.of_buf[s0..s1],
                                &self.hot_offsets,
                                &self.extra_of,
                                &mut eo_pos,
                                &mut dec.group_scratch,
                                0,
                            )?
                        }
                        SeqLengths::Split {
                            ll,
                            ml,
                            long_ll,
                            long_ml,
                        } => {
                            LzPivcoDecoder::ensure_stream_range_decoded(
                                &mut dec.byte_dec,
                                ll,
                                self.num_seqs,
                                s0,
                                s1,
                                &mut dec.tok_blk_done,
                                &mut dec.ll_buf,
                            )?;
                            LzPivcoDecoder::ensure_stream_range_decoded(
                                &mut dec.byte_dec,
                                ml,
                                self.num_seqs,
                                s0,
                                s1,
                                &mut dec.ml_blk_done,
                                &mut dec.ml_buf,
                            )?;
                            let mut ll_ovf = if long_ll.is_empty() {
                                0
                            } else {
                                long_ll.partition_point(|&(idx, _)| (idx as usize) < s0)
                            };
                            let mut ml_ovf = if long_ml.is_empty() {
                                0
                            } else {
                                long_ml.partition_point(|&(idx, _)| (idx as usize) < s0)
                            };
                            exec_split_span(
                                &self.dict_padded,
                                self.dict_len,
                                false,
                                &dec.lit_buf,
                                l0,
                                l1 - l0,
                                &dec.ll_buf[s0..s1],
                                &dec.ml_buf[s0..s1],
                                s0,
                                long_ll,
                                &mut ll_ovf,
                                long_ml,
                                &mut ml_ovf,
                                &dec.of_buf[s0..s1],
                                &self.hot_offsets,
                                &self.extra_of,
                                &mut eo_pos,
                                &mut dec.group_scratch,
                                0,
                            )?
                        }
                    };
                    lz_ensure_eq!(written, group_out_len, "Grouped prefix verify mismatch");
                    dec.cached_col_id = self.col_id;
                    dec.cached_group = g_idx;
                    dec.cached_group_len = written;
                    active_g = g_idx;
                    cur_r = first_row;
                    cur_off = 0;
                }

                let step_rows = row_idx - cur_r;
                if step_rows > 0 {
                    cur_off += sum_u8_prefix_32(&dec.rlens_buf[cur_r..], cur_r, step_rows, |r| {
                        lookup_overflow(long_row_lens, r)
                    })?;
                    cur_r = row_idx;
                }
                if dec.group_scratch[cur_off..cur_off + prefix.len()] == *prefix {
                    out_rows.push(row_idx);
                }
            }
            return Ok(());
        }

        for &r in cands {
            self.get_row_into(r, dec, &mut row_tmp)?;
            if row_tmp.starts_with(prefix) {
                out_rows.push(r);
            }
        }
        dec.row_probe_buf = row_tmp;
        Ok(())
    }

    /// Evaluates `row.starts_with(prefix)` across **all** rows in the column using `common_prefix`
    /// and SIMD `OP-PHA` wavelet-spine predicate pushdown (`EncodedBytes::evaluate_predicate`)
    /// before lazily verifying surviving candidates.
    pub fn filter_starts_with(
        &self,
        prefix: &[u8],
        dec: &mut LzPivcoDecoder,
        out_rows: &mut Vec<usize>,
    ) -> Result<()> {
        out_rows.clear();
        if self.num_rows == 0 {
            return Ok(());
        }
        if prefix.is_empty() {
            out_rows.extend(0..self.num_rows);
            return Ok(());
        }

        let lcp_len = self.common_prefix.len();
        let cmp_lcp = prefix.len().min(lcp_len);
        if prefix[..cmp_lcp] != self.common_prefix[..cmp_lcp] {
            return Ok(());
        }
        if prefix.len() <= lcp_len {
            out_rows.extend(0..self.num_rows);
            return Ok(());
        }

        if let IndexLayout::PureLiteralsFixed { row_len, .. } = &self.index
            && prefix.len() > *row_len as usize
        {
            return Ok(());
        }

        if let Some(head_eb) = &self.head_post_lcp
            && (self.all_rows_gt_lcp || prefix[lcp_len] != 0)
        {
            let mask = head_eb.evaluate_predicate(BytePredicate::Eq(prefix[lcp_len]))?;
            let mut cands = core::mem::take(&mut dec.cand_rows_buf);
            cands.clear();
            let (words, tail) = mask.as_chunks::<8>();
            for (wi, chunk) in words.iter().enumerate() {
                let mut w = u64::from_le_bytes(*chunk);
                let base = wi * 64;
                while w != 0 {
                    let b = w.trailing_zeros() as usize;
                    w &= w - 1;
                    cands.push(base + b);
                }
            }
            if !tail.is_empty() {
                let mut w = 0u64;
                for (bi, &tb) in tail.iter().enumerate() {
                    w |= u64::from(tb) << (bi * 8);
                }
                let base = words.len() * 64;
                while w != 0 {
                    let b = w.trailing_zeros() as usize;
                    w &= w - 1;
                    if base + b < self.num_rows {
                        cands.push(base + b);
                    }
                }
            }

            if prefix.len() == lcp_len + 1 && self.all_rows_gt_lcp {
                out_rows.extend_from_slice(&cands);
                dec.cand_rows_buf = cands;
                return Ok(());
            }
            let res = self.verify_prefix_candidates(&cands, prefix, dec, out_rows);
            dec.cand_rows_buf = cands;
            return res;
        }

        let mut cands = core::mem::take(&mut dec.cand_rows_buf);
        cands.clear();
        cands.extend(0..self.num_rows);
        let res = self.verify_prefix_candidates(&cands, prefix, dec, out_rows);
        dec.cand_rows_buf = cands;
        res
    }

    /// Evaluates lexicographic range `lower_inc <= row < upper_exc` across all rows using `OP-PHA`
    /// order-preserving wavelet-spine range pushdown (`Gte` / `Lte`) when bounds share
    /// `common_prefix`.
    pub fn filter_range(
        &self,
        lower_inc: &[u8],
        upper_exc: &[u8],
        dec: &mut LzPivcoDecoder,
        out_rows: &mut Vec<usize>,
    ) -> Result<()> {
        out_rows.clear();
        if self.num_rows == 0 || lower_inc >= upper_exc {
            return Ok(());
        }
        let lcp_len = self.common_prefix.len();
        if lower_inc.len() > lcp_len
            && upper_exc.len() > lcp_len
            && lower_inc[..lcp_len] == self.common_prefix[..]
            && upper_exc[..lcp_len] == self.common_prefix[..]
            && self.all_rows_gt_lcp
            && let Some(head_eb) = &self.head_post_lcp
        {
            let lo_b = lower_inc[lcp_len];
            let hi_b = upper_exc[lcp_len];
            let m_ge = head_eb.evaluate_predicate(BytePredicate::Gte(lo_b))?;
            let m_le = head_eb.evaluate_predicate(BytePredicate::Lte(hi_b))?;
            let mut cands = core::mem::take(&mut dec.cand_rows_buf);
            cands.clear();
            for (bi, (&a, &b)) in m_ge.iter().zip(m_le.iter()).enumerate() {
                let mut m = a & b;
                let base = bi * 8;
                while m != 0 {
                    let bit = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if base + bit < self.num_rows {
                        cands.push(base + bit);
                    }
                }
            }
            if lower_inc.len() == lcp_len + 1 && upper_exc.len() == lcp_len + 1 && lo_b < hi_b {
                // Exact check: rows with `hb < hi_b` strictly satisfy `lower_inc <= row < upper_exc`!
                let m_lt = head_eb.evaluate_predicate(BytePredicate::Lt(hi_b))?;
                for (bi, (&a, &b)) in m_ge.iter().zip(m_lt.iter()).enumerate() {
                    let mut m = a & b;
                    let base = bi * 8;
                    while m != 0 {
                        let bit = m.trailing_zeros() as usize;
                        m &= m - 1;
                        if base + bit < self.num_rows {
                            out_rows.push(base + bit);
                        }
                    }
                }
                dec.cand_rows_buf = cands;
                return Ok(());
            }
            let mut row_tmp = core::mem::take(&mut dec.row_probe_buf);
            for &r in &cands {
                self.get_row_into(r, dec, &mut row_tmp)?;
                if row_tmp.as_slice() >= lower_inc && row_tmp.as_slice() < upper_exc {
                    out_rows.push(r);
                }
            }
            dec.row_probe_buf = row_tmp;
            dec.cand_rows_buf = cands;
            return Ok(());
        }

        let mut row_tmp = core::mem::take(&mut dec.row_probe_buf);
        for r in 0..self.num_rows {
            self.get_row_into(r, dec, &mut row_tmp)?;
            if row_tmp.as_slice() >= lower_inc && row_tmp.as_slice() < upper_exc {
                out_rows.push(r);
            }
        }
        dec.row_probe_buf = row_tmp;
        Ok(())
    }
}

#[inline(always)]
fn exec_fused_span(
    dict_padded: &[u8],
    dict_len: usize,
    dict_only: bool,
    full_lits_padded: &[u8],
    lit_start: usize,
    lit_total: usize,
    toks: &[u8],
    fast_lut: &[u16; 256],
    extra_tok: &[u8],
    et_pos: &mut usize,
    of_codes: &[u8],
    hot_offsets: &[u32; MAX_HOT_OFFSETS],
    extra_of: &[u8],
    eo_pos: &mut usize,
    out: &mut [u8],
    out_start: usize,
) -> Result<usize> {
    let mut rep = [1usize, 4, 8];
    let mut lit_rel = 0usize;
    let mut group_pos = 0usize;
    let sc = toks.len();

    if dict_only {
        for i in 0..sc {
            let tok = toks[i];
            let oc = of_codes[i];
            if tok < 254
                && lit_rel + 16 <= lit_total
                && out_start + group_pos + 32 <= out.len()
                && (oc < OF_NEAR_BASE || *eo_pos + 3 <= extra_of.len())
            {
                let packed = fast_lut[usize::from(tok)];
                let lit_len = usize::from(packed & 0xFF);
                let match_len = MIN_MATCH + usize::from(packed >> 8);
                if lit_len <= 16 && match_len <= 16 {
                    // Unconditional 16B literal copy (avoids unpredictable `lit_len == 0` branch!)
                    unsafe {
                        let lp = full_lits_padded.as_ptr().add(lit_start + lit_rel);
                        let op = out.as_mut_ptr().add(out_start + group_pos);
                        op.cast::<u128>()
                            .write_unaligned(lp.cast::<u128>().read_unaligned());
                    }
                    lit_rel += lit_len;
                    group_pos += lit_len;

                    let dict_rel = resolve_dict_only_rel_v5(
                        &mut rep,
                        group_pos,
                        of_codes[i],
                        hot_offsets,
                        extra_of,
                        eo_pos,
                    )?;
                    if dict_rel >= match_len && dict_rel <= dict_len {
                        let dpos = dict_len - dict_rel;
                        unsafe {
                            let dp = dict_padded.as_ptr().add(dpos);
                            let mp = out.as_mut_ptr().add(out_start + group_pos);
                            mp.cast::<u128>()
                                .write_unaligned(dp.cast::<u128>().read_unaligned());
                        }
                        group_pos += match_len;
                        continue;
                    }
                    return Err(lz_err!("Fused dict-only fast bounds exceeded"));
                }
            }

            let (lit_len, match_len) = decode_fused_len(tok, fast_lut, extra_tok, et_pos)?;
            if lit_len > 0 {
                lz_ensure!(
                    lit_rel + lit_len <= lit_total && out_start + group_pos + lit_len <= out.len(),
                    "Fused literal bounds exceeded"
                );
                copy_padded_to_out(
                    out,
                    out_start + group_pos,
                    full_lits_padded,
                    lit_start + lit_rel,
                    lit_len,
                );
                lit_rel += lit_len;
                group_pos += lit_len;
            }
            let dict_rel = resolve_dict_only_rel_v5(
                &mut rep,
                group_pos,
                of_codes[i],
                hot_offsets,
                extra_of,
                eo_pos,
            )?;
            lz_ensure!(
                dict_rel <= dict_len && out_start + group_pos + match_len <= out.len(),
                "Fused dict-only match bounds exceeded"
            );
            let dpos = dict_len - dict_rel;
            lz_ensure!(
                dpos + match_len <= dict_len,
                "Fused dict match out of bounds"
            );
            copy_padded_to_out(out, out_start + group_pos, dict_padded, dpos, match_len);
            group_pos += match_len;
        }
    } else {
        lz_ensure_eq!(of_codes.len(), sc, "Fused of_codes length mismatch");
        let mut i = 0usize;

        // Zero-bounds-check raw-pointer interior fast loop supporting BOTH in-group window
        // matches AND shared-dictionary matches (`dict_len >= 0`)!
        {
            let safe_out_end = out.len().saturating_sub(64);
            let safe_lit_end = lit_total.saturating_sub(32);
            let eo_len = extra_of.len();
            let et_len = extra_tok.len();

            let tok_ptr = toks.as_ptr();
            let of_ptr = of_codes.as_ptr();
            let lit_base_ptr = full_lits_padded.as_ptr();
            let dict_ptr = dict_padded.as_ptr();
            let eo_ptr = extra_of.as_ptr();
            let et_ptr = extra_tok.as_ptr();
            let out_base_ptr = out.as_mut_ptr();
            let mut eo = *eo_pos;
            let mut et = *et_pos;

            while i < sc && lit_rel <= safe_lit_end && out_start + group_pos <= safe_out_end {
                unsafe {
                    let tok = *tok_ptr.add(i);
                    let oc = *of_ptr.add(i);
                    if tok == 255
                        || (tok == 254 && et + 2 > et_len)
                        || (oc >= OF_NEAR_BASE && eo + 4 > eo_len)
                    {
                        break;
                    }
                    let (lit_len, match_len) = if tok < 254 {
                        let p = *fast_lut.get_unchecked(usize::from(tok));
                        (usize::from(p & 0xFF), MIN_MATCH + usize::from(p >> 8))
                    } else {
                        let ll = usize::from(*et_ptr.add(et));
                        let ml = MIN_MATCH + usize::from(*et_ptr.add(et + 1));
                        if ll > 32 || ml > 32 {
                            break;
                        }
                        et += 2;
                        (ll, ml)
                    };
                    if lit_len > 32 || match_len > 32 {
                        break;
                    }

                    let off = match oc {
                        0 => rep[0],
                        1 => {
                            rep.swap(0, 1);
                            rep[0]
                        }
                        2 => {
                            let r = rep[2];
                            rep[2] = rep[1];
                            rep[1] = rep[0];
                            rep[0] = r;
                            r
                        }
                        c => {
                            let resolved = if c < OF_NEAR_BASE {
                                *hot_offsets.get_unchecked(usize::from(c - 3)) as usize
                            } else if c < OF_MED_BASE {
                                let lo = usize::from(*eo_ptr.add(eo));
                                eo += 1;
                                ((usize::from(c - OF_NEAR_BASE) << 8) | lo) + 1
                            } else if c < 255 {
                                let lo16 = eo_ptr.add(eo).cast::<u16>().read_unaligned().to_le();
                                eo += 2;
                                ((usize::from(c - OF_MED_BASE) << 16) | usize::from(lo16)) + 1
                            } else {
                                let raw4 = eo_ptr.add(eo).cast::<u32>().read_unaligned().to_le();
                                eo += 3;
                                ((raw4 & 0x00FF_FFFF) as usize) + 1
                            };
                            rep[2] = rep[1];
                            rep[1] = rep[0];
                            rep[0] = resolved;
                            resolved
                        }
                    };

                    i += 1;

                    let lp = lit_base_ptr.add(lit_start + lit_rel);
                    let op = out_base_ptr.add(out_start + group_pos);
                    op.cast::<u128>()
                        .write_unaligned(lp.cast::<u128>().read_unaligned());
                    if lit_len > 16 {
                        op.add(16)
                            .cast::<u128>()
                            .write_unaligned(lp.add(16).cast::<u128>().read_unaligned());
                    }
                    lit_rel += lit_len;
                    group_pos += lit_len;

                    if off == 0 || off > group_pos + dict_len {
                        *eo_pos = eo;
                        *et_pos = et;
                        return Err(lz_err!("Invalid fused stream LZ offset"));
                    }

                    let mp = out_base_ptr.add(out_start + group_pos);
                    if off <= group_pos {
                        let sp = mp.sub(off);
                        if match_len <= 16 && off >= match_len {
                            let v = sp.cast::<u128>().read_unaligned();
                            mp.cast::<u128>().write_unaligned(v);
                        } else if off >= 16 {
                            mp.cast::<u128>()
                                .write_unaligned(sp.cast::<u128>().read_unaligned());
                            mp.add(16)
                                .cast::<u128>()
                                .write_unaligned(sp.add(16).cast::<u128>().read_unaligned());
                        } else {
                            copy_window_match(out, out_start + group_pos, off, match_len);
                        }
                    } else {
                        let dict_rel = off - group_pos;
                        if dict_rel < match_len {
                            *eo_pos = eo;
                            *et_pos = et;
                            return Err(lz_err!("Fused dict match crosses boundary"));
                        }
                        let dp = dict_ptr.add(dict_len - dict_rel);
                        mp.cast::<u128>()
                            .write_unaligned(dp.cast::<u128>().read_unaligned());
                        if match_len > 16 {
                            mp.add(16)
                                .cast::<u128>()
                                .write_unaligned(dp.add(16).cast::<u128>().read_unaligned());
                        }
                    }
                    group_pos += match_len;
                }
            }
            *eo_pos = eo;
            *et_pos = et;
        }

        while i < sc {
            let tok = toks[i];
            let oc = of_codes[i];
            i += 1;
            if tok < 254
                && lit_rel + 16 <= lit_total
                && out_start + group_pos + 32 <= out.len()
                && (oc < OF_NEAR_BASE || *eo_pos + 3 <= extra_of.len())
            {
                let packed = fast_lut[usize::from(tok)];
                let lit_len = usize::from(packed & 0xFF);
                let match_len = MIN_MATCH + usize::from(packed >> 8);
                let off = match oc {
                    0 => rep[0],
                    1 => {
                        rep.swap(0, 1);
                        rep[0]
                    }
                    2 => {
                        let r = rep[2];
                        rep[2] = rep[1];
                        rep[1] = rep[0];
                        rep[0] = r;
                        r
                    }
                    c => {
                        let resolved = if c < OF_NEAR_BASE {
                            hot_offsets[usize::from(c - 3)] as usize
                        } else if c < OF_MED_BASE {
                            let p = *eo_pos;
                            *eo_pos = p + 1;
                            ((usize::from(c - OF_NEAR_BASE) << 8) | usize::from(extra_of[p])) + 1
                        } else if c < 255 {
                            let p = *eo_pos;
                            *eo_pos = p + 2;
                            let lo16 = u16::from_le_bytes([extra_of[p], extra_of[p + 1]]);
                            ((usize::from(c - OF_MED_BASE) << 16) | usize::from(lo16)) + 1
                        } else {
                            let p = *eo_pos;
                            *eo_pos = p + 3;
                            (u32::from(extra_of[p])
                                | (u32::from(extra_of[p + 1]) << 8)
                                | (u32::from(extra_of[p + 2]) << 16))
                                as usize
                                + 1
                        };
                        rep[2] = rep[1];
                        rep[1] = rep[0];
                        rep[0] = resolved;
                        resolved
                    }
                };
                if lit_len <= 16
                    && match_len <= 16
                    && off >= match_len
                    && off <= group_pos + lit_len
                {
                    unsafe {
                        let lp = full_lits_padded.as_ptr().add(lit_start + lit_rel);
                        let op = out.as_mut_ptr().add(out_start + group_pos);
                        op.cast::<u128>()
                            .write_unaligned(lp.cast::<u128>().read_unaligned());
                        lit_rel += lit_len;
                        group_pos += lit_len;
                        let mp = out.as_mut_ptr().add(out_start + group_pos);
                        let sp = mp.sub(off);
                        let mv = sp.cast::<u128>().read_unaligned();
                        mp.cast::<u128>().write_unaligned(mv);
                        group_pos += match_len;
                    }
                    continue;
                }
                if lit_len > 0 {
                    lz_ensure!(
                        lit_rel + lit_len <= lit_total
                            && out_start + group_pos + lit_len <= out.len(),
                        "Fused literal bounds exceeded"
                    );
                    copy_padded_to_out(
                        out,
                        out_start + group_pos,
                        full_lits_padded,
                        lit_start + lit_rel,
                        lit_len,
                    );
                    lit_rel += lit_len;
                    group_pos += lit_len;
                }
                let abs_out = out_start + group_pos;
                lz_ensure!(
                    abs_out + match_len <= out.len(),
                    "Fused match output bounds exceeded"
                );
                if off > group_pos {
                    let dict_rel = off - group_pos;
                    lz_ensure!(dict_rel <= dict_len, "Fused dict offset out of bounds");
                    let dpos = dict_len - dict_rel;
                    lz_ensure!(
                        dpos + match_len <= dict_len,
                        "Fused dict match out of bounds"
                    );
                    copy_padded_to_out(out, abs_out, dict_padded, dpos, match_len);
                } else {
                    lz_ensure!(off >= 1, "Invalid zero LZ offset");
                    copy_window_match(out, abs_out, off, match_len);
                }
                group_pos += match_len;
                continue;
            }

            let (lit_len, match_len) = decode_fused_len(tok, fast_lut, extra_tok, et_pos)?;
            let off = resolve_window_offset_v5(&mut rep, oc, hot_offsets, extra_of, eo_pos)?;
            if lit_len > 0 {
                lz_ensure!(
                    lit_rel + lit_len <= lit_total && out_start + group_pos + lit_len <= out.len(),
                    "Fused literal bounds exceeded"
                );
                copy_padded_to_out(
                    out,
                    out_start + group_pos,
                    full_lits_padded,
                    lit_start + lit_rel,
                    lit_len,
                );
                lit_rel += lit_len;
                group_pos += lit_len;
            }
            let abs_out = out_start + group_pos;
            lz_ensure!(
                abs_out + match_len <= out.len(),
                "Fused match output bounds exceeded"
            );
            if off > group_pos {
                let dict_rel = off - group_pos;
                lz_ensure!(dict_rel <= dict_len, "Fused dict offset out of bounds");
                let dpos = dict_len - dict_rel;
                lz_ensure!(
                    dpos + match_len <= dict_len,
                    "Fused dict match out of bounds"
                );
                copy_padded_to_out(out, abs_out, dict_padded, dpos, match_len);
            } else {
                lz_ensure!(off >= 1, "Invalid zero LZ offset");
                copy_window_match(out, abs_out, off, match_len);
            }
            group_pos += match_len;
        }
    }

    let rem_lits = lit_total - lit_rel;
    if rem_lits > 0 {
        lz_ensure!(
            out_start + group_pos + rem_lits <= out.len(),
            "Fused trailing literal bounds exceeded"
        );
        copy_padded_to_out(
            out,
            out_start + group_pos,
            full_lits_padded,
            lit_start + lit_rel,
            rem_lits,
        );
        group_pos += rem_lits;
    }
    Ok(group_pos)
}

#[inline(always)]
fn exec_split_span(
    dict_padded: &[u8],
    dict_len: usize,
    dict_only: bool,
    full_lits_padded: &[u8],
    lit_start: usize,
    lit_total: usize,
    lls: &[u8],
    mls: &[u8],
    base_seq: usize,
    long_ll: &[(u32, u32)],
    ll_ovf: &mut usize,
    long_ml: &[(u32, u32)],
    ml_ovf: &mut usize,
    of_codes: &[u8],
    hot_offsets: &[u32; MAX_HOT_OFFSETS],
    extra_of: &[u8],
    eo_pos: &mut usize,
    out: &mut [u8],
    out_start: usize,
) -> Result<usize> {
    let mut rep = [1usize, 4, 8];
    let mut lit_rel = 0usize;
    let mut group_pos = 0usize;
    let sc = lls.len();

    for i in 0..sc {
        let ll_b = lls[i];
        let ml_b = mls[i];
        let oc = of_codes[i];
        if !dict_only
            && ll_b <= 16
            && ml_b <= 12
            && lit_rel + 16 <= lit_total
            && out_start + group_pos + 32 <= out.len()
            && (oc < OF_NEAR_BASE || *eo_pos + 3 <= extra_of.len())
        {
            let lit_len = usize::from(ll_b);
            let match_len = MIN_MATCH + usize::from(ml_b);
            let off = match of_codes[i] {
                0 => rep[0],
                1 => {
                    rep.swap(0, 1);
                    rep[0]
                }
                2 => {
                    let r = rep[2];
                    rep[2] = rep[1];
                    rep[1] = rep[0];
                    rep[0] = r;
                    r
                }
                c => {
                    let resolved = if c < OF_NEAR_BASE {
                        hot_offsets[usize::from(c - 3)] as usize
                    } else if c < OF_MED_BASE {
                        let p = *eo_pos;
                        *eo_pos = p + 1;
                        ((usize::from(c - OF_NEAR_BASE) << 8) | usize::from(extra_of[p])) + 1
                    } else if c < 255 {
                        let p = *eo_pos;
                        *eo_pos = p + 2;
                        let lo16 = u16::from_le_bytes([extra_of[p], extra_of[p + 1]]);
                        ((usize::from(c - OF_MED_BASE) << 16) | usize::from(lo16)) + 1
                    } else {
                        let p = *eo_pos;
                        *eo_pos = p + 3;
                        (u32::from(extra_of[p])
                            | (u32::from(extra_of[p + 1]) << 8)
                            | (u32::from(extra_of[p + 2]) << 16)) as usize
                            + 1
                    };
                    rep[2] = rep[1];
                    rep[1] = rep[0];
                    rep[0] = resolved;
                    resolved
                }
            };
            if off >= match_len && off <= group_pos + lit_len {
                unsafe {
                    let lp = full_lits_padded.as_ptr().add(lit_start + lit_rel);
                    let op = out.as_mut_ptr().add(out_start + group_pos);
                    op.cast::<u128>()
                        .write_unaligned(lp.cast::<u128>().read_unaligned());
                    lit_rel += lit_len;
                    group_pos += lit_len;
                    let mp = out.as_mut_ptr().add(out_start + group_pos);
                    let sp = mp.sub(off);
                    let mv = sp.cast::<u128>().read_unaligned();
                    mp.cast::<u128>().write_unaligned(mv);
                    group_pos += match_len;
                }
                continue;
            }
            if lit_len > 0 {
                copy_padded_to_out(
                    out,
                    out_start + group_pos,
                    full_lits_padded,
                    lit_start + lit_rel,
                    lit_len,
                );
                lit_rel += lit_len;
                group_pos += lit_len;
            }
            let abs_out = out_start + group_pos;
            if off > group_pos {
                let dict_rel = off - group_pos;
                lz_ensure!(dict_rel <= dict_len, "Split dict offset out of bounds");
                let dpos = dict_len - dict_rel;
                lz_ensure!(
                    dpos + match_len <= dict_len,
                    "Split dict match out of bounds"
                );
                copy_padded_to_out(out, abs_out, dict_padded, dpos, match_len);
            } else {
                lz_ensure!(off >= 1, "Invalid zero LZ offset");
                copy_window_match(out, abs_out, off, match_len);
            }
            group_pos += match_len;
            continue;
        }

        let global_s = (base_seq + i) as u32;
        let lit_len = if lls[i] == 255 {
            while *ll_ovf < long_ll.len() && long_ll[*ll_ovf].0 < global_s {
                *ll_ovf += 1;
            }
            let &(idx, v) = long_ll
                .get(*ll_ovf)
                .ok_or_else(|| lz_err!("Truncated split long_ll"))?;
            lz_ensure_eq!(idx, global_s, "Split long_ll index mismatch");
            *ll_ovf += 1;
            v as usize
        } else {
            usize::from(lls[i])
        };
        let match_len = MIN_MATCH
            + if mls[i] == 255 {
                while *ml_ovf < long_ml.len() && long_ml[*ml_ovf].0 < global_s {
                    *ml_ovf += 1;
                }
                let &(idx, v) = long_ml
                    .get(*ml_ovf)
                    .ok_or_else(|| lz_err!("Truncated split long_ml"))?;
                lz_ensure_eq!(idx, global_s, "Split long_ml index mismatch");
                *ml_ovf += 1;
                v as usize
            } else {
                usize::from(mls[i])
            };

        if lit_len > 0 {
            lz_ensure!(
                lit_rel + lit_len <= lit_total && out_start + group_pos + lit_len <= out.len(),
                "Split literal bounds exceeded"
            );
            copy_padded_to_out(
                out,
                out_start + group_pos,
                full_lits_padded,
                lit_start + lit_rel,
                lit_len,
            );
            lit_rel += lit_len;
            group_pos += lit_len;
        }

        if dict_only {
            let dict_rel = resolve_dict_only_rel_v5(
                &mut rep,
                group_pos,
                of_codes[i],
                hot_offsets,
                extra_of,
                eo_pos,
            )?;
            lz_ensure!(
                dict_rel <= dict_len && out_start + group_pos + match_len <= out.len(),
                "Split dict-only match bounds exceeded"
            );
            let dpos = dict_len - dict_rel;
            lz_ensure!(
                dpos + match_len <= dict_len,
                "Split dict match out of bounds"
            );
            copy_padded_to_out(out, out_start + group_pos, dict_padded, dpos, match_len);
        } else {
            let off =
                resolve_window_offset_v5(&mut rep, of_codes[i], hot_offsets, extra_of, eo_pos)?;
            let abs_out = out_start + group_pos;
            lz_ensure!(
                abs_out + match_len <= out.len(),
                "Split match output bounds exceeded"
            );
            if off > group_pos {
                let dict_rel = off - group_pos;
                lz_ensure!(dict_rel <= dict_len, "Split dict offset out of bounds");
                let dpos = dict_len - dict_rel;
                lz_ensure!(
                    dpos + match_len <= dict_len,
                    "Split dict match out of bounds"
                );
                copy_padded_to_out(out, abs_out, dict_padded, dpos, match_len);
            } else {
                lz_ensure!(off >= 1, "Invalid zero LZ offset");
                copy_window_match(out, abs_out, off, match_len);
            }
        }
        group_pos += match_len;
    }

    let rem_lits = lit_total - lit_rel;
    if rem_lits > 0 {
        lz_ensure!(
            out_start + group_pos + rem_lits <= out.len(),
            "Split trailing literal bounds exceeded"
        );
        copy_padded_to_out(
            out,
            out_start + group_pos,
            full_lits_padded,
            lit_start + lit_rel,
            rem_lits,
        );
        group_pos += rem_lits;
    }
    Ok(group_pos)
}

/// Ergonomic alias for [`LzPivcoLevel`].
pub type Level = LzPivcoLevel;
/// Ergonomic alias for [`LzPivcoOptions`].
pub type Options = LzPivcoOptions;
/// Ergonomic alias for [`LzPivcoDict`].
pub type Dict = LzPivcoDict;
/// Ergonomic alias for [`LzPivcoColumn`].
pub type Column = LzPivcoColumn;
/// Ergonomic alias for [`LzPivcoEncoder`].
pub type ColumnEncoder = LzPivcoEncoder;
/// Ergonomic alias for [`LzPivcoDecoder`].
pub type ColumnDecoder = LzPivcoDecoder;
