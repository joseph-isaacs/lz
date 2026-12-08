// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Modular, high-performance LZ compression library backed by [`pivco`].
//!
//! Provides the 11-tier `PVLZ` general-purpose byte-stream engine (`Warp`, `Hyper`, `Turbo`,
//! `Sprint`, `Rapid`, `RapidOpt`, `Fast`, `Balanced`, `High`, `Optimal`, `Ultra`), reversible block
//! pre-filters ([`Prefilter`]), a zero-copy pluggable LZ77 transform ([`transform`]), and 4 KiB
//! random-access Relative Lempel-Ziv ([`rlz`]).
//!
//! # Quick Start
//!
//! ```
//! use lz::{Level, compress, decompress};
//!
//! let data = b"hello world! ".repeat(64);
//! let wire = compress(&data, Level::Balanced)?;
//! let roundtrip = decompress(&wire)?;
//! assert_eq!(roundtrip, data);
//! # Ok::<(), lz::Error>(())
//! ```

pub mod error;
mod matchfinder;
mod pak;
pub mod prefilter;
mod pvlz;
mod rapid;
pub mod rlz;
#[allow(dead_code)]
pub(crate) mod simd;
pub mod stage_prof;
pub mod transform;
mod ultra;
mod workspace;

#[cfg(test)]
mod tests;

pub use error::Error;
pub use error::Result;
pub use prefilter::Prefilter;
pub use rlz::RlzArchive;
pub use rlz::RlzDict;
pub use rlz::RlzMode;
pub use rlz::RlzOptions;
pub use rlz::RlzScratch;
pub use workspace::Decoder;
pub use workspace::Encoder;
pub use workspace::Level;

/// Minimum LZ match length in bytes.
pub const MIN_MATCH: usize = 4;

/// Trailing scratch/output slack required by SIMD wildcopy loops.
pub(crate) const WILDCOPY_SLACK: usize = 64;

/// Compresses `src` into a newly allocated self-contained `PVLZ` frame.
pub fn compress(src: &[u8], level: Level) -> Result<Vec<u8>> {
    pvlz::compress_bytes(src, level)
}

/// Compresses `src` into `out` as a self-contained `PVLZ` frame using a reusable [`Encoder`].
pub fn compress_with(src: &[u8], level: Level, enc: &mut Encoder, out: &mut Vec<u8>) -> Result<()> {
    pvlz::compress_bytes_with(src, level, enc, out)
}

/// Compresses `src` into `out` as a self-contained `PVLZ` frame with an opt-in trailing 64-bit
/// content checksum verified automatically on decode, using a reusable [`Encoder`].
pub fn compress_with_checksum(
    src: &[u8],
    level: Level,
    enc: &mut Encoder,
    out: &mut Vec<u8>,
) -> Result<()> {
    pvlz::compress_bytes_with_checksum(src, level, enc, out)
}

/// Inspects and validates the uncompressed byte length recorded in a `PVLZ` frame header.
pub fn decompressed_len(wire: &[u8]) -> Result<usize> {
    pvlz::decompressed_len(wire)
}

/// Decompresses a self-contained `PVLZ` frame into a newly allocated `Vec<u8>`.
pub fn decompress(wire: &[u8]) -> Result<Vec<u8>> {
    pvlz::decompress_bytes(wire)
}

/// Decompresses a `PVLZ` frame into `dst` using a reusable [`Decoder`], returning the bytes written.
pub fn decompress_into(wire: &[u8], dec: &mut Decoder, dst: &mut [u8]) -> Result<usize> {
    pvlz::decompress_bytes_into(wire, dec, dst)
}
