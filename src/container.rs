//! Unified Two-Mode `PLZ1` Container API.
//!
//! Wraps both modes behind a single self-describing frame header (`PLZ1` + mode byte):
//! - **Mode A (`Mode::RandomAccess`)**: 4–64 KiB independent blocks grouped into 256 KiB
//!   Superblocks with hoisted dictionary + hoisted PIVCO trees and `O(1)` single-block decode.
//! - **Mode B (`Mode::Fast` / `Mode::Dense`)**: Kraken/Leviathan-inspired 256 KiB chunks with
//!   joint `cmd_stream`, 7 repeat offsets + `lrl0-rep0` shift, adaptive `sub` literals,
//!   4 MiB sliding window (or independent Seek Chunks), and `BT4` Forward DP optimal parsing.

use crate::kraken_lz::{self, DecodeScratch, KrakenOptions};
use crate::superblock_lz::{self, SuperblockOptions, SuperblockReader};

pub const MAGIC: [u8; 4] = *b"PLZ1";

#[derive(Clone, Copy, Debug)]
pub enum Mode {
    /// Mode A: Fast small-block random access (default 16 KiB blocks, 16 KiB hoisted dict).
    RandomAccess(SuperblockOptions),
    /// Mode B (Fast): Dual-hash + lazy + PIVCO-PH (beats `zstd -3` in ratio & speed).
    Fast,
    /// Mode B (Fast Seekable): Independent 256 KiB Seek Chunks for parallel decode.
    FastSeekable,
    /// Mode B (Dense): `BT4` + Forward DP + `sub` literals (approaches/beats `zstd -12`).
    Dense,
}

impl Mode {
    pub fn random_access_16k() -> Self {
        Self::RandomAccess(SuperblockOptions::default())
    }
}

/// Compresses `src` into a self-describing `PLZ1` container.
pub fn compress(src: &[u8], mode: Mode) -> Vec<u8> {
    let (mode_byte, payload) = match mode {
        Mode::RandomAccess(opts) => (0u8, superblock_lz::compress(src, opts)),
        Mode::Fast => (1u8, kraken_lz::compress(src, KrakenOptions::fast())),
        Mode::FastSeekable => (1u8, kraken_lz::compress(src, KrakenOptions::fast_seekable())),
        Mode::Dense => (1u8, kraken_lz::compress(src, KrakenOptions::dense())),
    };
    let mut out = Vec::with_capacity(5 + payload.len());
    out.extend_from_slice(&MAGIC);
    out.push(mode_byte);
    out.extend_from_slice(&payload);
    out
}

/// Decompresses any `PLZ1` container (Mode A or Mode B) using a reusable `DecodeScratch`.
pub fn decompress_with_scratch(wire: &[u8], scratch: &mut DecodeScratch) -> Result<Vec<u8>, String> {
    if wire.len() < 5 || wire[0..4] != MAGIC {
        return Err("invalid PLZ1 magic".into());
    }
    let payload = &wire[5..];
    match wire[4] {
        0 => SuperblockReader::from_bytes(payload)?.decompress_all_with_scratch(scratch),
        1 => kraken_lz::decompress_with_scratch(payload, scratch),
        m => Err(format!("unknown PLZ1 mode {m}")),
    }
}

/// Decompresses any `PLZ1` container.
pub fn decompress(wire: &[u8]) -> Result<Vec<u8>, String> {
    let mut scratch = DecodeScratch::new();
    decompress_with_scratch(wire, &mut scratch)
}

/// Opens a Mode A (`RandomAccess`) `PLZ1` container for `O(1)` single-block random access.
pub fn open_random_access(wire: &[u8]) -> Result<SuperblockReader<'_>, String> {
    if wire.len() < 5 || wire[0..4] != MAGIC {
        return Err("invalid PLZ1 magic".into());
    }
    if wire[4] != 0 {
        return Err("PLZ1 archive is not Mode A (RandomAccess)".into());
    }
    SuperblockReader::from_bytes(&wire[5..])
}
