# `lz`

High-performance `LZ77` / `PVLZ` / columnar `LZ` / 4 KiB random-access `RLZ` compression engine in Rust, backed by [`pivco`](https://crates.io/crates/pivco) (PIVCO-Huffman wavelet-tree entropy coding).

## Highlights

- **10 Pareto-Optimal `PVLZ` Byte-Stream Tiers (`Level::Warp` → `Level::Optimal`)**: spans `> 15 GB/s` raw NEON PAK decode through `16 MiB` optimal-DP `PIVCO-PHA` + `litsub` + reversible pre-filters (`T2d`, `E8/E9` BCJ, stride transpose, `BF16` stride-2 split).
- **Columnar Block Codec (`lz::column`)**: column-wide LCP stripping, self-financing trained shared dictionaries (`train_dictionary` / `Dict`), `OP-PHA` compressed-domain prefix/range predicate pushdown, and block-lazy random row access (`Column::get_row_into`, `decode_selected_into`).
- **4 KiB Random-Access Relative Lempel-Ziv (`lz::rlz`)**: eliminates the LZ77 backward dependency chain via a shared `<= 64 KiB` read-only reference dictionary (`RlzDict`) and `O(1)` per-page directory, decoding any 4 KiB page independently in `~0.54–1.02 µs` (`4.0–7.6 GB/s` random access).
- **Composable Zero-Copy Transforms (`lz::transform`)**: standalone reversible block pre-filters (`Prefilter`) and stateless `64 KiB` 6-stream LZ splitting/execution (`split_into`, `execute`, `execute_with`) for per-stream custom coding and zero-copy borrowed raw slices.

## `PVLZ` Compression Tiers

9-corpus geometric mean on Apple Silicon (NEON, single core, `-C target-cpu=native`):

| Tier | Mode / Window | Entropy | Ratio | Enc (MB/s) | Dec (MB/s) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `Level::Warp` | `mode = 8` NEON PAK (`6B` 16K hash, `64 KiB`) | none | `1.903x` | `1,372` | `15,022` |
| `Level::Hyper` | `mode = 8` NEON PAK (`5B` 16K hash, `64 KiB`) | none | `2.078x` | `941` | `12,792` |
| `Level::Turbo` | `mode = 13` NEON PAK-5 (`off >= 1`, `64 KiB`) | none | `2.333x` | `501` | `10,087` |
| `Level::Rapid` | `mode = 10` stateless `u16` 2-way lazy (`64 KiB`) | `PIVCO-PH` (d7) | `3.137x` | `354` | `5,904` |
| `Level::Sprint` | `mode = 10` NEON tag row-hash DP (`64 KiB`) | none | `3.241x` | `84` | `7,399` |
| `Level::RapidOpt` | `mode = 10` price-aware row-hash DP (`64 KiB`) | `PIVCO-PH` (d7) | `3.740x` | `54` | `6,940` |
| `Level::Fast` | `mode = 12` `ColLZ-Batch16` `doubleFast` (`4 MiB`) | `PIVCO-PH` | `3.685x` | `474` | `3,999` |
| `Level::Balanced` | `mode = 12` `ColLZ-Batch16` 2-way lazy (`4 MiB`) | `PIVCO-PHA` | `4.009x` | `276` | `4,330` |
| `Level::High` | `V7` `32K×16` NEON row-hash `lazy2` (`4 MiB`) | `PIVCO-PHA` + `litsub` | `4.481x` | `88` | `3,662` |
| `Level::Optimal` | `V7` `32K×32` NEON row-hash optimal DP (`16 MiB`) | `PIVCO-PHA` + `litsub` + split trees | `4.841x` | `25` | `3,260` |

## `PIVCO-RLZ` 4 KiB Random-Access Modes

5-corpus geometric mean (`calgary.all`, `enwik8_25mb`, `simdjson_mix.json`, `gharchive_25mb.ndjson`, `logs_mix.all`):

| Mode | Wire Magic | Ratio | Enc (MB/s) | Full Dec (MB/s) | 4 KiB Random Access |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `RlzMode::RawPak` | `RLZP` | `1.86x` | `327` | `7,809` | `542 ns/pg (7.55 GB/s)` |
| `RlzMode::PivcoPh` | `RLZH` | `2.33x` | `286` | `3,843` | `1,021 ns/pg (4.01 GB/s)` |

## Experimental: Flat `LZ` (`lz::flat`)

A research prototype for decoding **one** stream on many cores. It has no repeat offsets,
fixed-width `(ll4, ml4)` control bytes with per-segment prefix sums, and a bounded *reference
height*: the encoder rewrites matches (encode-time chain flattening) so that the decoder needs only
`max_height + 1` parallel rounds over all segments. Matches still reach back across the whole
stream (`16 MiB` window). `lz::flat::compress` uses a simple built-in parser;
`lz::flat::compress_sequences` flattens any external parse. The format is not stable; see the
module docs and `cargo run --release -p lz-bench --bin flat_bench` for measurements.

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
- `src/flat.rs` — Experimental flat `LZ`: no repeat offsets, bounded reference height, segment-parallel decode of one stream.
- `src/pvlz.rs` — Top-level `PVLZ` byte stream encode/decode, entropy substreams, `ColLZ-Batch16` (`mode = 12`), and `V7` execution.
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

The unpublished `lz-bench` workspace member provides 5 reproducible benchmark suites. By default each suite runs on 6 built-in deterministic corpora (`ndjson_events`, `apache_logs`, `prose_text`, `code_tokens`, `binary_bf16`, `random_noise`); pass `--dir <path>` (or set `LZ_BENCH_DIR`) to benchmark external corpora such as Silesia or Canterbury:

```bash
# Suite 1: Pure LZ transform (lz::transform) vs LZ4 & ZXC + zero-copy execute_with overhead
cargo run --release -p lz-bench --bin transform_vs_lz

# Suite 2: Pluggable Stage-3 entropy matrix on identical LzStreams (raw, pivco-ph, pivco-pha, hybrid-zero-copy, zstd-3)
cargo run --release -p lz-bench --bin inner_matrix

# Suite 3: End-to-end 3D Pareto frontier across all 10 PVLZ levels vs Zstd (1,3,6,9,15) & LZ4
cargo run --release -p lz-bench --bin pareto_3d

# Suite 4: 4 KiB random-access decode (lz::rlz + lz::column) vs 4 KiB-blocked LZ4 & Zstd (with/without 64 KiB dict)
cargo run --release -p lz-bench --bin random_access_4k

# Suite 5: Flat LZ (lz::flat) vs PVLZ Balanced/High, Zstd and ZXC, incl. multi-threaded decode of one stream
cargo run --release -p lz-bench --bin flat_bench -- --dir /path/to/silesia --threads 4
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
