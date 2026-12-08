// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Modular, high-performance LZ compression library backed by [`pivco`].
//!
//! This initial scaffold defines the core public API, error types, CI/sanitizer/property-test
//! harness, and benchmark suite using a self-describing **identity** framing codec. Subsequent
//! stacked PRs layer in SIMD kernels, reversible pre-filters, zero-copy pluggable transforms,
//! `PVLZ`, `PVLZ-Ultra`, and 4 KiB random-access `RLZ`.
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
pub mod prefilter;
mod rapid;
#[allow(dead_code)]
pub(crate) mod simd;
pub mod transform;

pub use error::Error;
pub use error::Result;
pub use prefilter::Prefilter;

/// Minimum LZ match length in bytes.
pub const MIN_MATCH: usize = 4;

/// Trailing scratch/output slack required by SIMD wildcopy loops.
pub(crate) const WILDCOPY_SLACK: usize = 64;

use error::{lz_ensure, lz_ensure_eq, lz_err};

/// Frame magic for the identity scaffold format (`"LZ00"`).
const IDENTITY_MAGIC: [u8; 4] = *b"LZ00";
const HEADER_LEN: usize = 12;

/// Compression level / speed-vs-ratio tier.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Level {
    /// Fastest decode / encode tier.
    Fast,
    /// Default balanced tier.
    #[default]
    Balanced,
    /// Higher compression ratio tier.
    High,
    /// Maximum compression ratio tier.
    Optimal,
}

/// Reusable encoder workspace.
#[derive(Clone, Debug, Default)]
pub struct Encoder {
    _priv: (),
}

impl Encoder {
    /// Creates a new reusable [`Encoder`].
    #[must_use]
    pub const fn new() -> Self {
        Self { _priv: () }
    }
}

/// Reusable decoder workspace.
#[derive(Clone, Debug, Default)]
pub struct Decoder {
    _priv: (),
}

impl Decoder {
    /// Creates a new reusable [`Decoder`].
    #[must_use]
    pub const fn new() -> Self {
        Self { _priv: () }
    }
}

/// Compresses `src` into a newly allocated buffer.
///
/// In this scaffold PR, this writes a self-describing identity frame (`magic + len + payload`).
pub fn compress(src: &[u8], level: Level) -> Result<Vec<u8>> {
    let mut enc = Encoder::new();
    let mut out = Vec::new();
    compress_with(src, level, &mut enc, &mut out)?;
    Ok(out)
}

/// Compresses `src` into `out` using a reusable [`Encoder`].
///
/// Leaves `out` unchanged if memory reservation fails.
pub fn compress_with(
    src: &[u8],
    _level: Level,
    _enc: &mut Encoder,
    out: &mut Vec<u8>,
) -> Result<()> {
    let total = HEADER_LEN
        .checked_add(src.len())
        .ok_or_else(|| lz_err!("compressed frame length overflow"))?;
    if total > out.capacity() {
        out.try_reserve(total - out.len())
            .map_err(|_| lz_err!("failed to allocate compressed output buffer"))?;
    }
    out.clear();
    out.extend_from_slice(&IDENTITY_MAGIC);
    out.extend_from_slice(&(src.len() as u64).to_le_bytes());
    out.extend_from_slice(src);
    Ok(())
}

/// Inspects and validates the uncompressed byte length recorded in a compressed frame.
pub fn decompressed_len(wire: &[u8]) -> Result<usize> {
    lz_ensure!(wire.len() >= HEADER_LEN, "truncated LZ frame header");
    lz_ensure!(wire[..4] == IDENTITY_MAGIC, "invalid LZ frame magic");
    let raw_len = u64::from_le_bytes([
        wire[4], wire[5], wire[6], wire[7], wire[8], wire[9], wire[10], wire[11],
    ]);
    let raw_len =
        usize::try_from(raw_len).map_err(|_| lz_err!("decompressed length exceeds usize"))?;
    let expected_wire = HEADER_LEN
        .checked_add(raw_len)
        .ok_or_else(|| lz_err!("frame length overflow"))?;
    lz_ensure_eq!(
        wire.len(),
        expected_wire,
        "frame length mismatch: expected {expected_wire}, got {}",
        wire.len()
    );
    Ok(raw_len)
}

/// Decompresses `wire` into a newly allocated `Vec<u8>`.
pub fn decompress(wire: &[u8]) -> Result<Vec<u8>> {
    let raw_len = decompressed_len(wire)?;
    let mut dec = Decoder::new();
    let mut out = Vec::new();
    out.try_reserve_exact(raw_len)
        .map_err(|_| lz_err!("failed to allocate decompressed output buffer"))?;
    out.resize(raw_len, 0);
    let written = decompress_into(wire, &mut dec, &mut out)?;
    debug_assert_eq!(written, raw_len);
    Ok(out)
}

/// Decompresses `wire` into `dst` using a reusable [`Decoder`], returning the bytes written.
pub fn decompress_into(wire: &[u8], _dec: &mut Decoder, dst: &mut [u8]) -> Result<usize> {
    let raw_len = decompressed_len(wire)?;
    lz_ensure!(
        dst.len() >= raw_len,
        "destination buffer too small: need {raw_len}, got {}",
        dst.len()
    );
    dst[..raw_len].copy_from_slice(&wire[HEADER_LEN..]);
    Ok(raw_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_literal_wire_fixture() {
        let expected_wire: &[u8] = &[
            b'L', b'Z', b'0', b'0', // magic
            5, 0, 0, 0, 0, 0, 0, 0, // 8-byte little-endian raw length = 5
            b'h', b'e', b'l', b'l', b'o',
        ];
        let encoded = compress(b"hello", Level::Balanced).expect("compress fixture");
        assert_eq!(encoded.as_slice(), expected_wire);
        assert_eq!(decompressed_len(expected_wire).expect("len"), 5);
        assert_eq!(decompress(expected_wire).expect("decompress"), b"hello");
    }

    #[test]
    fn identity_roundtrip_all_levels_and_sizes() {
        let mut enc = Encoder::new();
        let mut dec = Decoder::new();
        let mut wire = Vec::new();
        let payloads: &[&[u8]] = &[b"", b"a", b"hello world", &[0x5Au8; 4096]];

        for &level in &[Level::Fast, Level::Balanced, Level::High, Level::Optimal] {
            for &payload in payloads {
                compress_with(payload, level, &mut enc, &mut wire)
                    .expect("compress_with must succeed");
                assert_eq!(
                    decompressed_len(&wire).expect("decompressed_len must succeed"),
                    payload.len()
                );

                let owned = decompress(&wire).expect("decompress must succeed");
                assert_eq!(owned.as_slice(), payload);

                let mut out = vec![0xAAu8; payload.len() + 16];
                let n = decompress_into(&wire, &mut dec, &mut out)
                    .expect("decompress_into must succeed");
                assert_eq!(n, payload.len());
                assert_eq!(&out[..n], payload);
                assert!(out[n..].iter().all(|&b| b == 0xAA));
            }
        }
    }

    #[test]
    fn identity_rejects_malformed_and_truncated_frames() {
        let wire = compress(b"abcdef", Level::default()).expect("compress");
        assert!(decompress(&[]).is_err());
        assert!(decompress(b"BAD!00000000").is_err());
        assert!(decompressed_len(&wire[..wire.len() - 1]).is_err());
        assert!(decompress(&wire[..wire.len() - 1]).is_err());

        let mut extra = wire.clone();
        extra.push(0);
        assert!(decompressed_len(&extra).is_err());
        assert!(decompress(&extra).is_err());

        let mut oom_bomb = Vec::from(IDENTITY_MAGIC);
        oom_bomb.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(decompressed_len(&oom_bomb).is_err());
        assert!(decompress(&oom_bomb).is_err());

        let mut dec = Decoder::new();
        let mut too_small = [0u8; 3];
        assert!(decompress_into(&wire, &mut dec, &mut too_small).is_err());
    }
}
