# `lz`

High-performance `LZ77` / `PVLZ` / columnar `LZ` / 4 KiB random-access `RLZ` compression engine in Rust, backed by [`pivco`](https://crates.io/crates/pivco) (PIVCO-Huffman wavelet-tree entropy coding).

## Highlights

- **11 Pareto-Optimal `PVLZ` Byte-Stream Tiers (`Level::Warp` → `Level::Ultra`)**: spans `> 14 GB/s` raw NEON PAK decode through `16 MiB` optimal-DP `PIVCO-PHA` + `litsub` + reversible pre-filters (`T2d`, `E8/E9` BCJ, stride transpose, `BF16` stride-2 split) up to `128 MiB` pipelined-BST 2-pass 3-path DP (`Level::Ultra`), with opt-in 64-bit content checksums (`compress_with_checksum`).
- **Columnar Block Codec (`lz::column`)**: column-wide LCP stripping, self-financing trained shared dictionaries (`train_dictionary` / `Dict`), `OP-PHA` compressed-domain prefix/range predicate pushdown, and block-lazy random row access (`Column::get_row_into`, `decode_selected_into`).
- **4 KiB Random-Access Relative Lempel-Ziv (`lz::rlz`)**: eliminates the LZ77 backward dependency chain via a shared `<= 64 KiB` read-only reference dictionary (`RlzDict`) and `O(1)` per-page directory, decoding any 4 KiB page independently in `~0.54–1.02 µs` (`4.0–7.6 GB/s` random access).
- **Composable Zero-Copy Transforms (`lz::transform`)**: standalone reversible block pre-filters (`Prefilter`) and stateless `64 KiB` 6-stream LZ splitting/execution (`split_into`, `execute`, `execute_with`) for per-stream custom coding and zero-copy borrowed raw slices.

## `PVLZ` Compression Tiers

8-corpus general-purpose suite (`calgary.all`, `large.all`, `canterbury.all`, `enwik8_25mb`, `silesia.all`, `simdjson_mix.json`, `gharchive_25mb.ndjson`, `logs_mix.all` — `294.0 MB` total, Apple M3 Max, single core, `-C target-cpu=native`):

| Tier | Mode / Window | Entropy | GM8 Ratio | GM8 Enc (MB/s) | GM8 Dec (MB/s) | Pooled Ratio |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `Level::Warp` | `mode = 8` NEON PAK (`6B` hash, `256 KiB` blocks) | none | `2.113x` | `876` | `13,879` | `1.799x` |
| `Level::Hyper` | `mode = 8` NEON PAK (`5B` hash, `512 KiB` blocks) | none | `2.276x` | `672` | `12,547` | `1.924x` |
| `Level::Turbo` | `mode = 13` NEON PAK-5 (`off >= 1`, `512 KiB` blocks) | none | `2.590x` | `350` | `10,135` | `2.185x` |
| `Level::Rapid` | `mode = 10` stateless `u16` 2-way lazy (`64 KiB`) | `PIVCO-PH` (d7) | `3.452x` | `331` | `6,864` | `2.753x` |
| `Level::Sprint` | `mode = 10` NEON tag row-hash DP (`64 KiB`) | none | `3.581x` | `73` | `9,380` | `2.870x` |
| `Level::RapidOpt` | `mode = 10` price-aware row-hash DP (`64 KiB`) | `PIVCO-PH` (d7) | `4.207x` | `43` | `8,322` | `3.248x` |
| `Level::Fast` | `mode = 12` `ColLZ-Batch16` `doubleFast` (`4 MiB`) | `PIVCO-PH` | `4.136x` | `455` | `4,282` | `3.093x` |
| `Level::Balanced` | `mode = 12` `ColLZ-Batch16` 2-way lazy (`4 MiB`) | `PIVCO-PHA` | `4.543x` | `233` | `4,781` | `3.379x` |
| `Level::High` | `V7` `32K×16` NEON row-hash `lazy2` (`4 MiB`) | `PIVCO-PHA` + `litsub` | `5.149x` | `79` | `4,195` | `3.764x` |
| `Level::Optimal` | `V7` `32K×32` NEON row-hash optimal DP (`16 MiB`) | `PIVCO-PHA` + `litsub` + split trees | `5.708x` | `20` | `4,151` | `4.086x` |
| `Level::Ultra` | `mode = 14` pipelined BST 2-pass 3-path DP (`128 MiB`) | `PIVCO-PHA` + 5 literal models | `6.092x` | `3.1` | `2,802` | `4.408x` |

## Quick Start

```rust
use lz::{Level, compress, decompress};

let input = b"the quick brown fox jumps over the lazy dog\n".repeat(512);
let compressed = compress(&input, Level::Balanced)?;
let decompressed = decompress(&compressed)?;
assert_eq!(decompressed, input);
```

4 KiB random-access RLZ:

```rust
use lz::rlz::{PAGE_SIZE, RlzArchive, RlzMode};

let archive = RlzArchive::compress(&input, RlzMode::PivcoPh)?;
let page0 = archive.decompress_page(0)?;
assert_eq!(page0, &input[..PAGE_SIZE.min(input.len())]);
```

## Module Layout

- `src/lib.rs` — Public API re-exports and crate documentation.
- `src/error.rs` — Standalone `Error` / `Result` types with `From<pivco::Error>`.
- `src/pvlz.rs` — Top-level `PVLZ` byte stream encode/decode, opt-in 64-bit checksums, entropy substreams, `ColLZ-Batch16` (`mode = 12`), and `V7` execution.
- `src/ultra.rs` — `PVLZ-Ultra` (`mode = 14`): software-pipelined BST (`128 MiB` window), 2-pass 3-path DP, 5 auto-selected literal models, and 4× branchless offset unpacker.
- `src/matchfinder.rs` — Continuous-window matchfinders (`Fast`, `Balanced`, `High`, `Optimal`), optimal DP, and sequence sinks.
- `src/pak.rs` — Zero-entropy NEON PAK-LZ77 modes (`Warp`, `Hyper`, `Turbo` — `mode = 8 / 13`).
- `src/rapid.rs` — Stateless `64 KiB` `u16`-offset modes (`Rapid`, `Sprint`, `RapidOpt` — `mode = 10`).
- `src/prefilter.rs` — Reversible pre-filters (`T2d`, `E8/E9` BCJ, stride transpose, stride-2 `BF16` split).
- `src/simd.rs` — NEON / x86_64 / portable wildcopies, overlap tiling, and tag-match kernels.
- `src/column.rs` — Columnar block codec (`Column` / `ColumnEncoder` / `ColumnDecoder`), shared dictionaries (`Dict`, `train_dictionary`), and reusable encoder/decoder state.
- `src/rlz.rs` — 4 KiB random-access Relative Lempel-Ziv (`RlzDict`, `RlzArchive`, `RlzOptions`, `RlzMode`, `RlzScratch`).
- `src/stage_prof.rs` — Optional per-stage nanosecond counters (`--features stage-prof`).
- `src/transform.rs` — Composable zero-copy LZ77 stream-splitting (`split_into`, `execute`, `execute_with`) and reversible block pre-filters (`Prefilter`).

## Benchmarks

The unpublished `lz-bench` workspace member provides 4 reproducible benchmark suites. Pass `--files <path>...` or `--dir <path>` (or set `LZ_BENCH_DIR`) for real-corpus benchmarks (with corpus manifest hashes, randomized run order, persistent ZXC/Zstd contexts, and both GeoMean and Byte-Pooled reporting). When comparing native builds across Rust and C rivals, set both `CFLAGS="-O3 -mcpu=native"` and `RUSTFLAGS="-C target-cpu=native"`:

```bash
# Suite 1: Pure LZ transform (lz::transform, +28B framing) vs LZ4 & ZXC (persistent ctx)
cargo run --release -p lz-bench --bin transform_vs_lz -- --files /path/to/corpora/*

# Suite 2: Pluggable Stage-3 entropy matrix on identical LzStreams
cargo run --release -p lz-bench --bin inner_matrix -- --files /path/to/corpora/*

# Suite 3: End-to-end 3D Pareto frontier across all 11 PVLZ levels vs ZXC (1..7), Zstd (-5..19), & LZ4
CFLAGS="-O3 -mcpu=native" RUSTFLAGS="-C target-cpu=native" \
  cargo run --release -p lz-bench --bin pareto_3d -- --iters 5 --files /path/to/corpora/*

# Suite 4: 4 KiB random-access decode (lz::rlz + lz::column) vs 4 KiB-blocked LZ4 & Zstd
cargo run --release -p lz-bench --bin random_access_4k -- --files /path/to/corpora/*
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
