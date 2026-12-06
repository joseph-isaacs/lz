//! Research prototypes combining PIVCO wavelet-tree entropy coding with LZ77 and
//! depth-1 dictionary compression.
//!
//! - [`seq_lz`]: Option 1 — LZ77 `(lit_len, match_len, offset)` + PIVCO entropy backend.
//! - [`wavelet_lz`]: Option 2 — Bitmap-split "Wavelet LZ" (`is_match` bitmap via PIVCO + `ml`/`of`).
//! - [`fsst_pivco`]: Option 3A — 255-symbol FSST-style static dictionary (<= 8B) + PIVCO Bytes.
//! - [`chunk_dict_lz`]: Option 3B — Depth-1 chunk dictionary (4–32 KiB, zero chaining) + PIVCO.

pub mod chunk_dict_lz;
pub mod container;
pub mod fsst12_pivco;
pub mod fsst_pivco;
pub mod int_stream;
pub mod kraken_lz;
pub mod lz_match;
pub mod lzpc;
pub mod lzsse_pivco;
pub mod quad_lz;
pub mod rolz_lz;
pub mod seq_lz;
pub mod simd_copy;
pub mod small_huff;
pub mod striped_lz;
pub mod superblock_lz;
pub mod warpwave_lz;
pub mod wavelet_lz;

#[cfg(test)]
mod tests {
    use super::*;

    fn test_payloads() -> Vec<(&'static str, Vec<u8>)> {
        let mut payloads = vec![
            ("empty", Vec::new()),
            ("tiny", b"abc".to_vec()),
            ("all_zeros", vec![0u8; 4096]),
            ("rle_pattern", b"ab".repeat(2048)),
            (
                "urls",
                (0..500)
                    .map(|i| {
                        format!(
                            "https://www.example.com/api/v2/users/{}/profile?utm_source=google&lang=en\n",
                            i % 37
                        )
                    })
                    .collect::<String>()
                    .into_bytes(),
            ),
            (
                "json",
                (0..400)
                    .map(|i| {
                        format!(
                            "{{\"id\":{i},\"status\":\"ok\",\"region\":\"us-east-1\",\"latency_ms\":{}}}\n",
                            (i * 17) % 250
                        )
                    })
                    .collect::<String>()
                    .into_bytes(),
            ),
        ];
        // Pseudo-random incompressible bytes
        let mut x = 0x1234_5678_9abc_def0u64;
        let rand_bytes: Vec<u8> = (0..8192)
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
    fn roundtrip_all_codecs() {
        for (name, data) in test_payloads() {
            // Option 1: SeqLZ (min_offset = 1 and 16)
            for min_off in [1, 16] {
                let opts = seq_lz::SeqLzOptions {
                    min_offset: min_off,
                    ..Default::default()
                };
                let c = seq_lz::compress(&data, opts);
                let d = seq_lz::decompress(&c).unwrap_or_else(|e| panic!("seq_lz({min_off}) {name}: {e}"));
                assert_eq!(d, data, "seq_lz({min_off}) mismatch on {name}");
            }

            // Option 2: WaveletLZ (min_offset = 1 and 16)
            for min_off in [1, 16] {
                let opts = wavelet_lz::WaveletLzOptions {
                    min_offset: min_off,
                    ..Default::default()
                };
                let c = wavelet_lz::compress(&data, opts);
                let d = wavelet_lz::decompress(&c)
                    .unwrap_or_else(|e| panic!("wavelet_lz({min_off}) {name}: {e}"));
                assert_eq!(d, data, "wavelet_lz({min_off}) mismatch on {name}");
            }

            // Option 3A: FSST + PIVCO
            let c = fsst_pivco::compress(&data, fsst_pivco::FsstPivcoOptions::default());
            let d = fsst_pivco::decompress(&c)
                .unwrap_or_else(|e| panic!("fsst_pivco {name}: {e}"));
            assert_eq!(d, data, "fsst_pivco mismatch on {name}");

            // Option 3B: ChunkDictLZ
            let c = chunk_dict_lz::compress(&data, chunk_dict_lz::ChunkDictOptions::default());
            let d = chunk_dict_lz::decompress(&c)
                .unwrap_or_else(|e| panic!("chunk_dict_lz {name}: {e}"));
            assert_eq!(d, data, "chunk_dict_lz mismatch on {name}");

            // Mode B: Kraken-PIVCO (Turbo, Fast, FastOpt, Dense)
            for (tag, opts) in [
                ("kraken_turbo", kraken_lz::KrakenOptions::turbo()),
                ("kraken_fast", kraken_lz::KrakenOptions::fast()),
                ("kraken_fast_opt", kraken_lz::KrakenOptions::fast_opt()),
                ("kraken_dense", kraken_lz::KrakenOptions::dense()),
            ] {
                let c = kraken_lz::compress(&data, opts);
                let d = kraken_lz::decompress(&c)
                    .unwrap_or_else(|e| panic!("{tag} {name}: {e}"));
                assert_eq!(d, data, "{tag} mismatch on {name}");
            }

            // Multi-threaded parallel chunk encoder roundtrip
            let cp = kraken_lz::compress_parallel(&data, kraken_lz::KrakenOptions::fast_seekable());
            let dp = kraken_lz::decompress(&cp)
                .unwrap_or_else(|e| panic!("kraken_parallel {name}: {e}"));
            assert_eq!(dp, data, "kraken_parallel mismatch on {name}");

            // Mode A: Superblock 16 KiB Random-Access (full + single-block random access)
            let sb_opts = superblock_lz::SuperblockOptions {
                block_size: 4096,
                blocks_per_superblock: 4,
                dict_size: 4096,
                level: kraken_lz::KrakenLevel::Fast,
            };
            let c = superblock_lz::compress(&data, sb_opts);
            let reader = superblock_lz::SuperblockReader::from_bytes(&c)
                .unwrap_or_else(|e| panic!("superblock reader {name}: {e}"));
            let d = reader
                .decompress_all()
                .unwrap_or_else(|e| panic!("superblock all {name}: {e}"));
            assert_eq!(d, data, "superblock all mismatch on {name}");

            for bi in 0..reader.num_blocks() {
                let blk = reader
                    .decompress_block(bi)
                    .unwrap_or_else(|e| panic!("superblock blk {bi} {name}: {e}"));
                let start = bi * reader.block_size();
                let end = (start + reader.block_size()).min(data.len());
                assert_eq!(blk, &data[start..end], "superblock blk {bi} mismatch on {name}");
            }
            // OptFSST12 + PIVCO
            let c = fsst12_pivco::compress(&data);
            let d = fsst12_pivco::decompress(&c)
                .unwrap_or_else(|e| panic!("fsst12_pivco {name}: {e}"));
            assert_eq!(d, data, "fsst12_pivco mismatch on {name}");

            // Paradigm 1: Quad-Stream Interleaved LZ
            let c = quad_lz::compress(&data);
            let d = quad_lz::decompress(&c).unwrap_or_else(|e| panic!("quad_lz {name}: {e}"));
            assert_eq!(d, data, "quad_lz mismatch on {name}");

            // Paradigm 2: Branchless Fixed-Width SIMD LZ (Selkie raw & Mermaid PIVCO)
            for use_pivco in [false, true] {
                let c = lzsse_pivco::compress(&data, use_pivco);
                let d = lzsse_pivco::decompress(&c)
                    .unwrap_or_else(|e| panic!("lzsse_pivco({use_pivco}) {name}: {e}"));
                assert_eq!(d, data, "lzsse_pivco({use_pivco}) mismatch on {name}");
            }

            // Paradigm 3: ROLZ + PIVCO
            let c = rolz_lz::compress(&data, true);
            let d = rolz_lz::decompress(&c).unwrap_or_else(|e| panic!("rolz_lz {name}: {e}"));
            assert_eq!(d, data, "rolz_lz mismatch on {name}");

            // Paradigm 4: K=4 Braided Beam DP Leviathan-PIVCO
            let c = kraken_lz::compress(&data, kraken_lz::KrakenOptions::beam4());
            let d = kraken_lz::decompress(&c).unwrap_or_else(|e| panic!("beam4 {name}: {e}"));
            assert_eq!(d, data, "beam4 mismatch on {name}");

            // Striped Multi-Lane LZ (8 / 16 / 32 lanes with Epoch-Wavefront Shared History)
            for (tag, opts) in [
                ("striped_8", striped_lz::StripedOptions::lanes8()),
                ("striped_16", striped_lz::StripedOptions::lanes16()),
                ("striped_32", striped_lz::StripedOptions::lanes32()),
            ] {
                let c = striped_lz::compress(&data, opts);
                let d = striped_lz::decompress(&c).unwrap_or_else(|e| panic!("{tag} {name}: {e}"));
                assert_eq!(d, data, "{tag} mismatch on {name}");
            }

            // Merge 2: WarpWave (32-lane & 8-lane + Hoisted FastCOVER Dict + Branchless + O(1) RA)
            for (tag, opts) in [
                ("warpwave_32", warpwave_lz::WarpWaveOptions::warp32()),
                ("warpwave_8", warpwave_lz::WarpWaveOptions::simd8()),
            ] {
                let c = warpwave_lz::compress(&data, opts);
                let reader = warpwave_lz::WarpWaveReader::from_bytes(&c)
                    .unwrap_or_else(|e| panic!("{tag} reader {name}: {e}"));
                let d = reader
                    .decompress_all()
                    .unwrap_or_else(|e| panic!("{tag} all {name}: {e}"));
                assert_eq!(d, data, "{tag} all mismatch on {name}");
                for bi in 0..reader.num_blocks() {
                    let blk = reader
                        .decompress_block(bi)
                        .unwrap_or_else(|e| panic!("{tag} blk {bi} {name}: {e}"));
                    let start = bi * reader.block_size();
                    let end = (start + reader.block_size()).min(data.len());
                    assert_eq!(blk, &data[start..end], "{tag} blk {bi} mismatch on {name}");
                }
            }

            // Unified PLZ1 two-mode container
            for mode in [
                container::Mode::random_access_16k(),
                container::Mode::Fast,
                container::Mode::FastSeekable,
                container::Mode::Dense,
            ] {
                let c = container::compress(&data, mode);
                let d = container::decompress(&c)
                    .unwrap_or_else(|e| panic!("PLZ1 {mode:?} {name}: {e}"));
                assert_eq!(d, data, "PLZ1 {mode:?} mismatch on {name}");
            }
        }
    }
}
