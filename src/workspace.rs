// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Shared `PVLZ` configuration tiers, constants, and reusable encoder/decoder workspaces.

use pivco::ByteDecoder;
use pivco::ByteEncoder;
use pivco::MAX_BYTE_BLOCK_SIZE;
use pivco::PivcoTree;

/// Adaptive block size for general-purpose `PVLZ` streams (`128 KiB`), fitting local
/// `PivcoTree`s per block while preserving a continuous `4 MiB` / `16 MiB` LZ77 window across
/// blocks.
pub(crate) const PVLZ_BLOCK_SIZE: usize = 131_072;

/// Continuous LZ77 window size for `PVLZ` `Fast (L1)` and `Balanced (L3)` (`4 MiB`).
pub(crate) const PVLZ_WIN_FAST: usize = 4 * 1024 * 1024;

/// Continuous LZ77 window size for `PVLZ` `High (L6)` and `Optimal (L9)` (`16 MiB - 16`).
pub(crate) const PVLZ_WIN_OPT: usize = 16 * 1024 * 1024 - 16;

/// Rolling `u32` position epoch span (`512 MiB`) before rebasing slice pointers.
pub(crate) const PVLZ_MAX_EPOCH_SPAN: usize = 512 * 1024 * 1024;

/// Maximum `of_code` in `PVLZ` v11 (`5 + 21 * 2 + 1 = 48`, 1-bit sub-bucketed offsets up to
/// `16 MiB+`).
pub(crate) const PVLZ_MAX_OF_CODE: u8 = 48;

/// Magic header bytes for self-contained general-purpose `PVLZ` frames.
pub(crate) const PVLZ_MAGIC: [u8; 4] = *b"PVLZ";

/// Current wire format version for `PVLZ` frames.
pub(crate) const PVLZ_VERSION: u8 = 3;

/// Pair-histogram table size (`64 * 256 = 16,384` slots).
const PAIR_TAB_SIZE: usize = 64 * 256;

/// Compression effort / Pareto gear for general-purpose [`crate::compress`] and
/// [`crate::compress_with`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Level {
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
    /// `64K × 16` NEON Tag Row-Hash + `6B` `8 MiB` long hash + `16K` `3B` short hash + `lazy2`
    /// parser + `PHA` (`L6`, `~55 MB/s` enc, `~4 GB/s` dec).
    High,
    /// Forward Arrival-State Optimal DP over `64K × 16` NEON Tag Row-Hash + `6B` `8 MiB` long hash
    /// + `16K` `3B` short hash + `PHA` (`L9`, beats `Zstd-9` geomean ratio at `~3.9 GB/s` dec).
    Optimal,
    /// `Zstd-19`-class tier (`mode = 14`): software-pipelined BST (`128 MiB` window) + `ht2`/`ht3`
    /// + 2-pass 3-path arrival-state DP + 5 auto-selected literal models + `PIVCO-PHA`.
    Ultra,
}

#[derive(Clone)]
pub(crate) struct PvlzCachedTree {
    pub(crate) tree: PivcoTree,
    pub(crate) lens: [u8; 256],
    pub(crate) wire_len: usize,
}

/// Reusable encoder workspace (analogous to `ZSTD_CCtx`).
pub struct Encoder {
    pub(crate) byte_enc: ByteEncoder,
    pub(crate) literals: Vec<u8>,
    pub(crate) raw_ll: Vec<u32>,
    pub(crate) raw_ml: Vec<u32>,
    pub(crate) raw_off: Vec<u32>,
    pub(crate) seq_of_buf: Vec<u8>,
    pub(crate) seq_tok_buf: Vec<u8>,
    pub(crate) ll_u8_buf: Vec<u8>,
    pub(crate) ml_u8_buf: Vec<u8>,
    pub(crate) pair_counts: Vec<u32>,
    pub(crate) active_pairs: Vec<u16>,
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

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder {
    /// Creates a new reusable [`Encoder`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            byte_enc: ByteEncoder::with_capacity(MAX_BYTE_BLOCK_SIZE),
            literals: Vec::new(),
            raw_ll: Vec::new(),
            raw_ml: Vec::new(),
            raw_off: Vec::new(),
            seq_of_buf: Vec::new(),
            seq_tok_buf: Vec::new(),
            ll_u8_buf: Vec::new(),
            ml_u8_buf: Vec::new(),
            pair_counts: vec![0u32; PAIR_TAB_SIZE],
            active_pairs: Vec::with_capacity(512),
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

    pub(crate) fn bump_pvlz_ht_base(&mut self, span_len: usize, level: Level) -> u32 {
        match level {
            Level::Warp | Level::Hyper => {
                if self.pvlz_l1_ht.len() < 16_384 {
                    self.pvlz_l1_ht.resize(16_384, 0);
                }
            }
            Level::Turbo | Level::Rapid => {
                if self.pvlz_short_ht.len() < 131_072 {
                    self.pvlz_short_ht.resize(131_072, 0);
                }
            }
            Level::Sprint | Level::RapidOpt => {
                if self.pvlz_row_pos.len() < 1_048_576 {
                    self.pvlz_row_tags.resize(1_048_576, 0);
                    self.pvlz_row_head.resize(65_536, 0);
                    self.pvlz_row_pos.resize(1_048_576, 0);
                } else {
                    self.pvlz_row_tags[..1_048_576].fill(0);
                    self.pvlz_row_head[..65_536].fill(0);
                }
            }
            Level::Fast => {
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
            Level::Balanced => {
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
            Level::High | Level::Optimal | Level::Ultra => {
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
                    let tags_n = if matches!(level, Level::High) {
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
}

/// Reusable scratch buffers for [`crate::decompress_into`].
#[derive(Default)]
pub struct Decoder {
    pub(crate) lit_buf: Vec<u8>,
    pub(crate) tok_buf: Vec<u8>,
    pub(crate) ll_buf: Vec<u8>,
    pub(crate) ml_buf: Vec<u8>,
    pub(crate) of_buf: Vec<u8>,
    pub(crate) filter_scratch: Vec<u8>,
    pub(crate) pvlz_prev_trees: Box<[Option<PivcoTree>; 3]>,
    pub(crate) pvlz_prev_nib_trees: Box<[Option<PivcoTree>; 2]>,
    pub(crate) pvlz_iso_trees: Box<[Option<PivcoTree>; 3]>,
    pub(crate) pvlz_iso_nib_trees: Box<[Option<PivcoTree>; 2]>,
    pub(crate) byte_dec: ByteDecoder,
    /// Lazily allocated `PVLZ-Ultra` (`mode = 14`) decoder state (`None` unless `Ultra` is decoded).
    pub(crate) ultra_dec: Option<Box<crate::ultra::UltraDecoderState>>,
}

impl Decoder {
    /// Creates a new reusable [`Decoder`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Fast approximate entropy-coded byte size of a histogram `counts` over `total` symbols.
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
