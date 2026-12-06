// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! High-performance `LZ77` / `PVLZ` / columnar `LZ` / 4 KiB random-access `RLZ` compression
//! engine backed by [`pivco`] (PIVCO-Huffman wavelet-tree entropy coding).
//!
//! # Architecture
//!
//! - **General-purpose byte stream (`PVLZ`)**: 11 Pareto-optimal compression tiers
//!   ([`Level::Warp`] through [`Level::Ultra`]) spanning `> 15 GB/s` raw NEON PAK decode
//!   (`Warp`/`Hyper`/`Turbo`), stateless `64 KiB` `u16` offset modes (`Rapid`/`Sprint`/`RapidOpt`),
//!   NEON `ColLZ-Batch16` (`Fast`/`Balanced`), `16 MiB` continuous-window optimal DP with
//!   `PIVCO-PHA`, `litsub`, and reversible pre-filters (`High`/`Optimal`), and `128 MiB`
//!   pipelined-BST 2-pass 3-path DP (`Ultra`).
//! - **Columnar block codec ([`mod@column`])**: [`Column`] (`LzPivcoColumn`) with column-wide LCP
//!   stripping, shared trained dictionaries ([`Dict`] / [`train_dictionary`]), `OP-PHA`
//!   compressed-domain prefix/range filtering, and block-lazy random row access.
//! - **4 KiB random-access Relative Lempel-Ziv ([`rlz`])**: [`RlzArchive`] with a shared
//!   `<= 64 KiB` read-only reference dictionary ([`RlzDict`]) and `O(1)` per-page offset directory
//!   for independent `4 KiB` page decompression in [`RlzMode::RawPak`] or [`RlzMode::PivcoPh`].
//! - **Composable zero-copy transforms ([`transform`])**: standalone reversible block pre-filters
//!   ([`transform::Prefilter`]) and stateless `64 KiB` 6-stream LZ splitting/execution
//!   ([`transform::split_into`], [`transform::execute`], [`transform::execute_with`]) for custom
//!   per-stream entropy coding and zero-copy borrowed raw slices.
//!
//! # Quick Start
//!
//! ## General-purpose byte compression (`PVLZ`)
//!
//! ```
//! use lz::{Level, compress, decompress};
//!
//! let data = b"hello world! ".repeat(1024);
//! let wire = compress(&data, Level::Balanced)?;
//! let roundtrip = decompress(&wire)?;
//! assert_eq!(roundtrip, data);
//! # Ok::<(), lz::Error>(())
//! ```
//!
//! ## 4 KiB random-access Relative Lempel-Ziv (`RLZ`)
//!
//! ```
//! use lz::rlz::{PAGE_SIZE, RlzArchive, RlzMode};
//!
//! let data = b"{\"event\":\"click\",\"ok\":true}\n".repeat(1000);
//! let archive = RlzArchive::compress(&data, RlzMode::PivcoPh)?;
//! let page_2 = archive.decompress_page(2)?;
//! assert_eq!(page_2, &data[2 * PAGE_SIZE..3 * PAGE_SIZE]);
//! # Ok::<(), lz::Error>(())
//! ```
//!
//! ## Columnar compression with random row access
//!
//! ```
//! use lz::column::{Column, ColumnDecoder, Options};
//!
//! let rows: Vec<&[u8]> = vec![
//!     b"https://example.com/api/v1/users/1001",
//!     b"https://example.com/api/v1/users/1002",
//!     b"https://example.com/api/v1/users/1003",
//! ];
//! let col = Column::encode(&rows, Options::default())?;
//! let mut dec = ColumnDecoder::new();
//! let mut buf = Vec::new();
//! col.get_row_into(1, &mut dec, &mut buf)?;
//! assert_eq!(buf.as_slice(), rows[1]);
//! # Ok::<(), lz::Error>(())
//! ```

pub mod column;
pub mod error;
pub mod flat;
mod matchfinder;
mod pak;
mod prefilter;
mod pvlz;
mod rapid;
pub mod rlz;
mod simd;
pub mod stage_prof;
pub mod transform;
mod ultra;

pub use column::Column;
pub use column::ColumnDecoder;
pub use column::ColumnEncoder;
pub use column::DEFAULT_DICT_SIZE;
pub use column::Dict;
pub use column::Level;
pub use column::LzPivcoColumn;
pub use column::LzPivcoDecoder;
pub use column::LzPivcoDict;
pub use column::LzPivcoEncoder;
pub use column::LzPivcoLevel;
pub use column::LzPivcoOptions;
pub use column::MAX_LZ_OFFSET;
pub use column::MIN_MATCH;
pub use column::Options;
pub use column::train_dictionary;
pub use error::Error;
pub use error::Result;
pub use pvlz::compress;
pub use pvlz::compress_bytes;
pub use pvlz::compress_bytes_with;
pub use pvlz::compress_bytes_with_checksum;
pub use pvlz::compress_with;
pub use pvlz::compress_with_checksum;
pub use pvlz::decompress;
pub use pvlz::decompress_bytes;
pub use pvlz::decompress_bytes_into;
pub use pvlz::decompress_into;
pub use pvlz::decompressed_len;
pub use rlz::RlzArchive;
pub use rlz::RlzDict;
pub use rlz::RlzMode;
pub use rlz::RlzOptions;
pub use rlz::RlzScratch;

#[cfg(test)]
mod tests;
