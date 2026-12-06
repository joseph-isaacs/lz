// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Unified `PLZ1` two-mode LZ77 + `pivco` compression framework and experimental multi-lane
//! engines.
//!
//! - [`container`]: Self-describing `PLZ1` container dispatching between Mode A ([`superblock`])
//!   and Mode B ([`kraken`]).
//! - [`kraken`]: Mode B — Kraken/Leviathan-inspired 256 KiB chunk codec with joint packed
//!   `cmd_stream`, 7 repeat offsets + `lrl0-rep0` shift, adaptive `raw`/`sub`/`lam` literals,
//!   50-symbol log-bucket offsets, `Turbo`/`Fast`/`FastOpt`/`Dense`/`Beam4` parsers, and
//!   parallel seekable chunks.
//! - [`superblock`]: Mode A — 4–64 KiB small-block random access grouped into superblocks with
//!   hoisted shared dictionary and hoisted `pivco` trees for `O(1)` single-block decode.
//! - [`warpwave`]: 8-lane and 32-lane `WarpWave` with hoisted `FastCOVER` dictionary, branchless
//!   execution, and `O(1)` random-access blocks.
//! - [`striped`]: 8/16/32-lane striped multi-lane LZ with epoch-wavefront shared history.
//! - [`small_huff`]: 6-stream 11-bit canonical Huffman codec.
//! - [`simd_copy`]: Portable + NEON + `x86_64` wildcopy, overlap tiling, and `sub`-literal SIMD
//!   helpers.

pub mod container;
pub mod kraken;
pub mod simd_copy;
pub mod small_huff;
pub mod striped;
pub mod superblock;
pub mod warpwave;

pub use container::{
    MAGIC as PLZ1_MAGIC, Mode as PlzMode, compress, decompress, decompress_with_scratch,
    open_random_access,
};

#[cfg(test)]
mod tests {
    use core::fmt::Write as _;

    use super::*;

    fn test_payloads() -> Vec<(&'static str, Vec<u8>)> {
        let (zeros_len, rle_reps, n_urls, n_json, rand_len) = if cfg!(miri) {
            (256, 64, 16, 16, 256)
        } else {
            (4096, 2048, 500, 400, 8192)
        };
        let mut urls = String::new();
        for i in 0..n_urls {
            let _ = writeln!(
                urls,
                "https://www.example.com/api/v2/users/{}/profile?utm_source=google&lang=en",
                i % 37
            );
        }
        let mut json = String::new();
        for i in 0..n_json {
            let _ = writeln!(
                json,
                "{{\"id\":{i},\"status\":\"ok\",\"region\":\"us-east-1\",\"latency_ms\":{}}}",
                (i * 17) % 250
            );
        }
        let mut payloads = vec![
            ("empty", Vec::new()),
            ("tiny", b"abc".to_vec()),
            ("all_zeros", vec![0u8; zeros_len]),
            ("rle_pattern", b"ab".repeat(rle_reps)),
            ("urls", urls.into_bytes()),
            ("json", json.into_bytes()),
        ];
        let mut x = 0x1234_5678_9abc_def0u64;
        let rand_bytes: Vec<u8> = (0..rand_len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect();
        payloads.push(("incompressible", rand_bytes));
        payloads
    }

    #[test]
    fn plz_kraken_and_container_roundtrip() {
        let kraken_modes: &[(&str, kraken::KrakenOptions)] = if cfg!(miri) {
            &[
                ("kraken_turbo", kraken::KrakenOptions::turbo()),
                ("kraken_fast", kraken::KrakenOptions::fast()),
            ]
        } else {
            &[
                ("kraken_turbo", kraken::KrakenOptions::turbo()),
                ("kraken_fast", kraken::KrakenOptions::fast()),
                ("kraken_fast_opt", kraken::KrakenOptions::fast_opt()),
                ("kraken_dense", kraken::KrakenOptions::dense()),
                ("kraken_beam4", kraken::KrakenOptions::beam4()),
            ]
        };

        for (name, data) in test_payloads() {
            for &(tag, opts) in kraken_modes {
                let c = kraken::compress(&data, opts);
                let d = kraken::decompress(&c).expect("kraken decompress must succeed");
                assert_eq!(d, data, "{tag} mismatch on {name}");
            }

            if !cfg!(miri) {
                let cp = kraken::compress_parallel(&data, kraken::KrakenOptions::fast_seekable());
                let dp = kraken::decompress(&cp).expect("kraken_parallel decompress must succeed");
                assert_eq!(dp, data, "kraken_parallel mismatch on {name}");
            }

            let container_modes: &[container::Mode] = if cfg!(miri) {
                &[
                    container::Mode::RandomAccess(superblock::SuperblockOptions {
                        block_size: 512,
                        blocks_per_superblock: 2,
                        dict_size: 256,
                        level: kraken::KrakenLevel::Fast,
                    }),
                    container::Mode::Fast,
                ]
            } else {
                &[
                    container::Mode::random_access_16k(),
                    container::Mode::Fast,
                    container::Mode::FastSeekable,
                    container::Mode::Dense,
                ]
            };
            for &mode in container_modes {
                let c = container::compress(&data, mode);
                let d = container::decompress(&c).expect("PLZ1 decompress must succeed");
                assert_eq!(d, data, "PLZ1 mismatch on {name}");
            }
        }
    }

    #[test]
    fn plz_superblock_warpwave_striped_and_small_huff_roundtrip() {
        let sb_opts = if cfg!(miri) {
            superblock::SuperblockOptions {
                block_size: 512,
                blocks_per_superblock: 2,
                dict_size: 256,
                level: kraken::KrakenLevel::Fast,
            }
        } else {
            superblock::SuperblockOptions {
                block_size: 4096,
                blocks_per_superblock: 4,
                dict_size: 4096,
                level: kraken::KrakenLevel::Fast,
            }
        };

        for (name, data) in test_payloads() {
            let c = superblock::compress(&data, sb_opts);
            let reader = superblock::SuperblockReader::from_bytes(&c)
                .expect("superblock parse must succeed");
            let d = reader
                .decompress_all()
                .expect("superblock decompress_all must succeed");
            assert_eq!(d, data, "superblock all mismatch on {name}");
            for bi in 0..reader.num_blocks() {
                let blk = reader
                    .decompress_block(bi)
                    .expect("superblock decompress_block must succeed");
                let start = bi * reader.block_size();
                let end = (start + reader.block_size()).min(data.len());
                assert_eq!(
                    blk,
                    &data[start..end],
                    "superblock blk {bi} mismatch on {name}"
                );
            }

            let striped_modes: &[(&str, striped::StripedOptions)] = if cfg!(miri) {
                &[("striped_8", striped::StripedOptions::lanes8())]
            } else {
                &[
                    ("striped_8", striped::StripedOptions::lanes8()),
                    ("striped_16", striped::StripedOptions::lanes16()),
                    ("striped_32", striped::StripedOptions::lanes32()),
                ]
            };
            for &(tag, opts) in striped_modes {
                let c = striped::compress(&data, opts);
                let d = striped::decompress(&c).expect("striped decompress must succeed");
                assert_eq!(d, data, "{tag} mismatch on {name}");
            }

            let ww_modes: &[(&str, warpwave::WarpWaveOptions)] = if cfg!(miri) {
                &[(
                    "warpwave_8",
                    warpwave::WarpWaveOptions {
                        lanes: 8,
                        block_size: 1024,
                        epoch_size: 512,
                        blocks_per_superblock: 2,
                        dict_size: 256,
                    },
                )]
            } else {
                &[
                    ("warpwave_32", warpwave::WarpWaveOptions::warp32()),
                    ("warpwave_8", warpwave::WarpWaveOptions::simd8()),
                ]
            };
            for &(tag, opts) in ww_modes {
                let c = warpwave::compress(&data, opts);
                let reader =
                    warpwave::WarpWaveReader::from_bytes(&c).expect("warpwave parse must succeed");
                let d = reader
                    .decompress_all()
                    .expect("warpwave decompress_all must succeed");
                assert_eq!(d, data, "{tag} all mismatch on {name}");
                for bi in 0..reader.num_blocks() {
                    let blk = reader
                        .decompress_block(bi)
                        .expect("warpwave decompress_block must succeed");
                    let start = bi * reader.block_size();
                    let end = (start + reader.block_size()).min(data.len());
                    assert_eq!(blk, &data[start..end], "{tag} blk {bi} mismatch on {name}");
                }
            }

            if let Some(encoded) = small_huff::encode(&data) {
                let mut out = Vec::new();
                let n = small_huff::decode_into(&encoded, &mut out, 16)
                    .expect("small_huff decode must succeed");
                assert_eq!(n, data.len());
                assert_eq!(&out[..n], data.as_slice(), "small_huff mismatch on {name}");
            }
        }
    }

    #[test]
    fn plz_rejects_malformed_and_truncated_wire_inputs() {
        let sample = b"hello world! ".repeat(64);
        let valid_plz = container::compress(&sample, container::Mode::Fast);
        let valid_sb = superblock::compress(&sample, superblock::SuperblockOptions::default());
        let valid_ww = warpwave::compress(&sample, warpwave::WarpWaveOptions::simd8());
        let valid_striped = striped::compress(&sample, striped::StripedOptions::lanes8());

        for bad in [
            &b""[..],
            b"BAD!",
            b"PLZ1\xFF",
            &valid_plz[..valid_plz.len() / 2],
        ] {
            assert!(container::decompress(bad).is_err());
            assert!(kraken::decompress(bad).is_err());
        }
        assert!(container::open_random_access(&valid_plz).is_err());

        for cut in [0, 4, 12, valid_sb.len() / 2] {
            if let Ok(r) = superblock::SuperblockReader::from_bytes(&valid_sb[..cut]) {
                let _ = r.decompress_all();
                let _ = r.decompress_block(0);
            }
        }
        if let Ok(r) = superblock::SuperblockReader::from_bytes(&valid_sb) {
            assert!(r.decompress_block(r.num_blocks()).is_err());
        }

        for cut in [0, 4, 12, valid_ww.len() / 2] {
            if let Ok(r) = warpwave::WarpWaveReader::from_bytes(&valid_ww[..cut]) {
                let _ = r.decompress_all();
                let _ = r.decompress_block(0);
            }
        }
        if let Ok(r) = warpwave::WarpWaveReader::from_bytes(&valid_ww) {
            assert!(r.decompress_block(r.num_blocks()).is_err());
        }

        for cut in [0, 4, 12, valid_striped.len() / 2] {
            assert!(striped::decompress(&valid_striped[..cut]).is_err());
        }

        let mut out = Vec::new();
        assert!(small_huff::decode_into(&[], &mut out, 0).is_err());
        assert!(small_huff::decode_into(&[0u8; 8], &mut out, 0).is_err());
    }
}
