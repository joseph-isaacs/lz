# Next-Gen `lz` + `pivco` Research Dump & Roadmap

This `[DO NOT MERGE]` branch stages the remaining high-value prototypes and architectural blueprints from the `zstd-explore` / `misa77` / Oodle research wave that are **not** yet integrated into `lz` `src/`.

## 1. Included Runnable Prototypes (`examples/`)

### A. `examples/proto_rlz_hybrid.rs` — Hybrid 4 KiB Random-Access RLZ (`Hybrid-RLZ-PIVCO` & `Hybrid-RLZ-PAK`)
- **Measured (5-corpus GM5, Apple M3 Max 1-core):**
  - **`Hybrid-RLZ-PIVCO`:** **`3.21x` GM5** (`+38%` vs pure `RLZ-PH` `2.33x` in `src/rlz.rs`), `211.6 MB/s` enc, `4,033 MB/s` full dec, **`~956–1,005 ns / 4 KiB page` (`4.1–4.3 GB/s` random access)** (`logs_mix` `5.54x` @ `845 ns/pg`, `gharchive` `4.53x` @ `940 ns/pg`, `simdjson` `3.09x` @ `890 ns/pg`).
  - **`Hybrid-RLZ-PAK`:** **`2.62x` GM5** at **`663–686 ns / 4 KiB page` (`6.0–6.2 GB/s` RA)**.
- **How to graduate into `src/rlz.rs`:** Add `RlzMode::HybridPak` and `RlzMode::HybridPivco` using the unified `64 KiB` virtual window (`0..60 KiB` shared dict + `60..64 KiB` intra-page local LZ).

### B. `examples/proto_mode14_entropy.rs` — Zero-Branch NEON Split-Offset + 4 KiB Adaptive Delta (`Mode14-Deep`)
- **Measured (8-corpus GM8 & Byte-Pooled, 294.0 MB, Apple M3 Max 1-core):**
  - **`Mode14-Deep`:** **`4.959x` GM8 / `3.602x` Pooled** at **`4,916 MB/s` GM8 / `4,088 MB/s` Pooled decode** (`9.7 GB/s` on `logs_mix`, `2.76x` on FP32 via per-cell 4 KiB adaptive delta stride).
  - Fastest pooled entropy-coded decode achieved so far.

---

## 2. Clean Uncontended 8-Corpus Reference Scorecard (294.0 MB, NO BF16, Apple M3 Max 1-Core)

| Codec | GM8 Ratio | GM8 Enc | GM8 Dec | Pooled Ratio | Pooled Enc | Pooled Dec |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `PVLZ-Optimal` | `5.708x` | `20.4` | `4,151` | `4.086x` | `19.2` | `3,160` |
| `Zstd-15` | `5.672x` | `13.2` | `2,456` | `4.082x` | `9.9` | `2,111` |
| `PVLZ-Ultra` | `6.092x` | `3.1` | `2,802` | `4.408x` | `2.7` | `2,138` |
| `Zstd-19` | `6.245x` | `5.0` | `2,136` | `4.408x` | `4.1` | `1,795` |
| `misa77-13` *(NEON asm)* | `6.005x` | `2.5` | `6,829` | `4.393x` | `2.1` | `5,834` |

---

## 3. Ranked Next-Gen Blueprints

1. **Bet #1 — `PVLZ-UltraFast` (Target: `5.85–6.10x` GM8 at `5.5–6.4 GB/s` decode):**
   - Wire `src/ultra.rs`'s pipelined BST (`16 MiB` window) + 2-pass exact-price DP directly into `Mode14`'s zero-branch wire format (`ll <= 15`, `ml <= 32`, `min_dis = 32`, 1 repeat slot, NEON split-byte offset merge) + 4× unrolled ARM64 cmd kernel + `32–64 KiB` `PIVCO` chunks (auto-bypassing high-entropy `o2l`/`o3l`).
2. **Bet #2 — `Hybrid-RLZ-V2` (Target: `3.75–4.15x` GM5 at `~1.15 µs / 4 KiB` RA, `>25 GB/s` skip):**
   - Replace uniform stride dict sampling in `proto_rlz_hybrid.rs` with FastCover frequency-sorted dict training (`0 ns` decode cost), 2-level `u16` virtual window (`48 KiB` corpus + `12 KiB` stripe + `4 KiB` local), `PIVCO`-coded `off_hi` + `ml >= 4`, and compressed-domain predicate pushdown via `PivcoTree::is_order_preserving()`.
3. **Bet #3 — `PVLZ-Max` (Target: `6.55–6.85x` GM8 at `1.6–2.2 GB/s` decode):**
   - `512 KiB` blocks + learned 4–8-cluster order-1 literal LUT (64–96 B wire header) + match-only `ROLZ-Lite` 4096-entry context-offset cache (zero per-literal cost) + per-cell 4 KiB adaptive delta + x86/ARM64 call filter.

---

## 4. Optional `spiraldb/pivco` Micro-Optimization (12 lines)
If desired later in `spiraldb/pivco` (`src/bytes.rs`), exposing `ByteEncoder::encode_block_trusted` unlocks unchecked bounded LUT mapping when the caller already built the `PivcoTree` from the exact same slice:
```rust
pub fn encode_block_trusted(
    &mut self,
    tree: &PivcoTree,
    symbols: &[u8],
    pha_enabled: bool,
    out: &mut Vec<u8>,
) -> Result<()> {
    self.encode_block_inner(tree, symbols, pha_enabled, true, out)
}
```
