# `lz`

Modular, high-performance LZ77 compression library backed by [`pivco`](https://crates.io/crates/pivco).

## Status

This repository is being built up in small, reviewable stacked PRs:

1. **Scaffold & Identity Codec** (this PR): Crate API, strict Clippy/MSRV lints, Hegel property tests, ASan/Miri CI, release automation, and `lz-bench` baseline harness.
2. **SIMD Kernels & Reversible Pre-filters**: NEON/`x86_64`/portable wildcopy + `T2d`, `E8/E9`, and stride-transpose pre-filters.
3. **Zero-Copy Pluggable Transform (`lz::transform`) & `Rapid`**: Stateless 64 KiB 6-stream LZ split/execute for custom per-stream entropy coding.
4. **`PAK` & `PVLZ` Byte Stream Engine**: 10 Pareto-optimal tiers (`Warp` through `Optimal`).
5. **`PVLZ-Ultra` & Checksums**: 128 MiB BST 2-pass DP tier and opt-in 64-bit checksums.
6. **4 KiB Random-Access `RLZ`**: Shared dictionary + `O(1)` page decompression.

## Quick Start

```rust
use lz::{Level, compress, decompress};

let data = b"hello world! ".repeat(64);
let wire = compress(&data, Level::Balanced)?;
assert_eq!(decompress(&wire)?, data);
```

## Development

```sh
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --release
cargo run --release -p lz-bench --bin identity_baseline
```
