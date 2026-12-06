# Next-Gen LZ Research Base & Two-Mode Architecture Blueprint

**Goal:** Design an open-source LZ codec that **beats Zstd overall** (better ratio *and* 2–4× faster decode), **improves on ZXC** (especially in high-ratio `< 30%` Silesia territory and small-block random access), and supports **clean small-block random access** via a **two-mode architecture**.

---

## Research Index

| # | Document | Core Topics |
| :--- | :--- | :--- |
| 01 | [`01-oodle-kraken-leviathan.md`](01-oodle-kraken-leviathan.md) | Oodle Kraken, Leviathan, Mermaid, Selkie, Hydra — decoupled 2-phase decode, `sub`/`lam` literals, 3 vs. 7 repeat offsets, 6-stream 11-bit Huffman, Lagrangian $J = \text{Bytes} + \lambda \cdot \text{Time}$. |
| 02 | [`02-zxc-zstd-and-pareto.md`](02-zxc-zstd-and-pareto.md) | `hellobertrand/zxc` (v7 PivCo-Huffman, `PAK`/`SPL`, `SEK` seek blocks), Zstd RFC 8878 bottlenecks (serial FSE sequences, 4-stream Huffman), LZ4/Lizard/LZSSE/Brotli/Kraken Pareto targets. |
| 03 | [`03-parsing-and-ratio-tricks.md`](03-parsing-and-ratio-tricks.md) | Match finders (1-probe, dual-hash, SIMD 16/32-way row hash, BT4, LDM), optimal parsing (forward DP, beam/multi-arrival, 2-pass cost refinement), joint command bytes, repeat offsets, `sub` literals. |
| 04 | [`04-simd-decode-and-pivco.md`](04-simd-decode-and-pivco.md) | Deep audit of `pivco` SIMD kernels (`VPEXPANDB`, `SABD`+`vqtbl2q`, `Pow2-Bin`, `bitmap_rans`), entropy backend comparison, L1-tiled wildcopy, `pshufb`/`vqtbl1q_u8` overlap shuffles, branchless repcodes. |
| 05 | [`05-random-access-and-modes.md`](05-random-access-and-modes.md) | Small-block random access (4–64 KiB), Superblock hoisted dictionaries + hoisted entropy tables, seek tables, Depth-1 dict LZ vs. full LZ77, dual-mode container & symmetric multithreading. |
| 06 | [`06-empirical-findings-and-novel-techniques.md`](06-empirical-findings-and-novel-techniques.md) | Empirical v1→v6 progression vs. `zstd -3/-12`, genuinely new techniques (hoisted-tree Superblocks via `decode_range`, decoupled 50-symbol log-bucket + 4×-unrolled unpack, Lagrangian `PH`/`PHA` gating), and untapped frontiers. |
| 07 | [`07-parallel-and-gdeflate-lz.md`](07-parallel-and-gdeflate-lz.md) | DirectStorage GDeflate (32-stream interleaved DEFLATE, 64 KiB tiles), nvCOMP & `dietGPU`, CPU interleaved multi-stream LZ ($N=2$ x86 / $N=4$ ARM64) vs. decoupled software prefetching (`prefetch(dst - offs[i+8])`). |
| 08 | [`08-dictionaries-and-fsst12.md`](08-dictionaries-and-fsst12.md) | Zstd COVER & FastCOVER (greedy Set Cover + frequency zeroing, 10× faster, 1.5–2× over naive slice sampling), FSST12 & OptFSST12 (4,096 symbols + DP segmentation = +17% ratio & 1.2× faster decode), Vortex DFA `LIKE` pushdown. |
| 09 | [`09-leviathan-bitknit-and-beam-dp.md`](09-leviathan-bitknit-and-beam-dp.md) | Oodle Leviathan's 6 literal modes (`raw`, `sub`, `lam`, `o1` 16-stream high-nibble, `sub_and_3`, `sub_and_f`), BitKnit's nibble-packed `uint32_t mtf_state` & slot-2 insertion, and Charles Bloom's $K=4$ braided beam DP. |
| 10 | [`10-simd-entropy-and-htscodecs.md`](10-simd-entropy-and-htscodecs.md) | `htscodecs` vectorized `32x16` rANS on ARM64 NEON (`vqtbl1q_u8` 16-entry LUT renorm!), AVX2 (`permutevar8x32`), and AVX-512 (`vpexpandw`), Downfall/GDS gather workaround, 6-stream Huffman, and hybrid per-stream entropy recipe. |
| 11 | [`11-lzpc-pareto-learnings-and-roadmap.md`](11-lzpc-pareto-learnings-and-roadmap.md) | Empirical learnings from Rounds 0–20 + `Hyper` + `Compact` + 6 Codex audits: 5-tier LZPC family, quantified wins, proven dead-ends (do not repeat), next ratio/speed breakthroughs, and safety/fairness audit checklist. |

---

## The Open-Source Pareto Gap We Are Targeting

Synthesizing Track 1 & Track 2 on `silesia.tar` (single-threaded):

| Codec | Silesia Ratio | Decode Speed | Limitation |
| :--- | :---: | :---: | :--- |
| `LZ4` (default) | ~47.3% (2.11×) | ~4–5 GB/s | Low ratio, no entropy coding |
| `ZXC -3` (v7, PivCo) | ~46.7% (2.14×) | **~11.0 GB/s** (M3) | Fast tier; ratio ceiling |
| `ZXC -7` (v7, PivCo) | ~33.1% (3.02×) | **~5.8 GB/s** (M3) | Bottoms out at ~33% (no rep-offsets, no `sub`-literals, no joint cmd) |
| `Zstd -1` | ~34.5% (2.90×) | ~1.4–2.0 GB/s | Serial 1-stream FSE sequences + 4-stream Huffman cap |
| `Zstd -3 / -12` | **31.2% / 27.3%** | ~1.26–1.33 GB/s | Same serial FSE bottleneck; single-threaded decode; 128 KiB non-seekable blocks |
| `Oodle Kraken` (prop.) | **24.0–28.2%** | ~1.4–2.5+ GB/s | Proprietary |
| `Oodle Leviathan` (prop.) | **~22–24%** | ~0.9–1.7 GB/s | Proprietary |

**The Gap:** *No open-source codec currently breaks **2.5–5+ GB/s decode** at **< 27–30% Silesia ratio** while also supporting **O(1) 4–64 KiB random access**.*

---

## Proposed Two-Mode Architecture

A **shared container & seek-table layer** (supporting optional per-superblock mode switching, like Oodle Hydra) dispatching to **two clean, specialized inner decoders**:

### Shared Container Layer
- **Seekable Superblock Index (`SEK`):** Fixed-stride 4-byte offsets per block (0.02–0.1% overhead) enabling $O(1)$ random access and symmetric multithreaded encode & decode.
- **Modular Byte-in/Byte-out Entropy Layer:** Selectable per stream (`Raw`, `RLE`, `PIVCO-PH`, `PIVCO-PHA`, `6-stream 11-bit Huffman`) via Lagrangian cost $J = \text{Bytes} + \lambda \cdot \text{DecodeTime}$.
  - *Critical `pivco` finding (Track 4):* On ARM64/AVX2, `pivco`'s `PHA` falls back to scalar rANS, whereas `PH` runs full 64B/step NEON `SABD+vqtbl2q` / AVX2 `PSHUFB` / AVX-512 `VPEXPANDB`. Use `PH` on fast paths and only enable `PHA`/rANS when node size $\ge 1,152$ symbols and ratio gain exceeds $\lambda$.

---

### Mode A: Fast & Small-Block Random Access (Beats ZXC / LZ4 / Zstd-fast / BGZF)
- **Block Granularity:** Independent **4 KiB, 16 KiB, 32 KiB, or 64 KiB** blocks.
- **Superblock Shared Context (solves the small-block ratio cliff):**
  - Group $K$ small blocks into a **256 KiB–1 MiB Superblock**.
  - Hoist **one shared uncompressed dictionary** (16–64 KiB, compressed once) and **shared PIVCO trees** into the superblock header.
  - Each small block runs full intra-block LZ77 *plus* Depth-1 matches into the shared dictionary → $O(1)$ random access and linear multi-core decode with ~0.15% table overhead instead of 2.5–12.5%.
- **Stream Layout:** Decoupled `is_match` / compact `cmd` + `literals` + `offsets` + `lengths`, 3 repeat offsets (branchless 128-bit shuffle update), `PIVCO-PH` literals, 16B unconditional wildcopy + `vqtbl1q`/`pshufb` overlap shuffle (`offset < 16`).
- **Target:** **4–10+ GB/s decode**, $O(1)$ 4–64 KiB random access, **2.5–4× better ratio** than naive 4–16 KiB Zstd/LZ4 blocks.

---

### Mode B: Dense / High-Ratio (Beats Zstd -3..-19 in BOTH Ratio and Speed; Approaches Kraken/Leviathan)
- **Chunk Granularity:** Independent **128 KiB–256 KiB Seek Chunks** (Oodle `seekChunkLen` style) for symmetric parallel encode & decode, with optional sliding window for archival mode.
- **5 High-Leverage Upgrades Over Zstd & ZXC:**
  1. **Joint Packed Command Byte (`cmd_stream`)** — Packs small `LRL` (0–3), small `ML` (2–15), and `rep` slot into 1 byte, entropy-coded in bulk via PIVCO / 6-stream Huffman. Captures `LRL×ML×rep` joint correlation *and* replaces 3 serial FSE decodes per sequence with 1 parallel SIMD decode.
  2. **7 Repeat Offsets + `lrl0-rep0` Exclusion** (Leviathan-style) — Shrinks offset streams dramatically on structured text, JSON, logs, binaries, and tables (in our prototype, offsets were **50–65%** of compressed size!).
  3. **Adaptive Literal Modes per Chunk (`raw` vs. `sub` vs. `lam`)** — `sub` (`(lit - dst[pos - rep0]) mod 256`) decoded via SIMD `vaddq_u8`/`vpaddb` crushes binary/numeric/struct data; `raw` keeps plain text fast; `lam` (literal-after-match) splits out the first mismatch byte.
  4. **Decoupled Offset Split** — `Pow2-Bin` (PIVCO 1-pass SIMD raw bits on AVX-512, or Kraken high/low split) decoded in L1 tiles (`256–1,024` sequences) ahead of the copy loop.
  5. **Encoder Match Finder & Parser Tiers:**
     - Fast tier: SIMD 16-way tag-filtered row hash (`ZSTD_row` style) + `lazy2`.
     - Ultra tier: Binary-tree (`BT4`) + **Forward DP optimal parser** with state-propagated repeat offsets, match-length reductions, Lagrangian space-speed cost $J = \text{Bytes} + \lambda \cdot \text{Time}$, and 2-pass cost-model refinement.
- **Target:** **< 27% on Silesia** (beating `zstd -12`'s 27.3%) at **2.5–4+ GB/s decode** (2–3× faster than Zstd).

---

## Recommended Implementation Roadmap

1. **Step 1 (Biggest Immediate Ratio Win):** Add **3-slot & 7-slot repeat offsets + `lrl0-rep0` shift** and **joint packed `cmd_stream`** to our prototype in `/Users/joeisaacs/git/lz` and benchmark against `zstd -1/-3/-12` and `lz4`.
2. **Step 2 (Mode B Literal & Copy Upgrades):** Implement **adaptive `sub` literals** (SIMD `vaddq_u8` / `vpaddb`), **`vqtbl1q_u8` / `pshufb` overlap copy** (`offset < 16` without RLE loss), and **L1-tiled decoupled execution**.
3. **Step 3 (Match Finder & Parser):** Upgrade 1-probe hash to **SIMD 16-way tag-filtered row hash + `lazy2`** (fast encode) and **Forward DP optimal parser** with Lagrangian cost (ultra encode).
4. **Step 4 (Mode A Small-Block Random Access):** Implement the **Superblock container** (4–64 KiB blocks + hoisted dictionary + hoisted PIVCO trees + 4B/block seek table) and benchmark random-access latency + ratio vs. seekable Zstd.
5. **Step 5 (Entropy Polish):** Benchmark `PIVCO-PH` vs. `PIVCO-PHA` vs. **6-stream 11-bit Huffman** (with Fabian Giesen's Variant-4 branchless refill) per stream so the Lagrangian selector always picks the fastest entropy coder for each stream.
