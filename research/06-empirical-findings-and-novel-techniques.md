# Empirical Findings, Novel Techniques & Untapped Frontiers (v1 → v6)

This document records what we discovered experimentally across 6 prototype iterations (`v1`–`v6`) in `/Users/joeisaacs/git/lz`, what proved **genuinely new or differentiated** compared to Zstd, ZXC, Oodle Kraken/Leviathan, and raw PIVCO, and which unexplored techniques have the highest remaining upside.

---

## 1. Progression Summary (v1 → v6 on Apple Silicon ARM64, 2 MiB Slices)

| Dataset | `zstd -3` | `zstd -12` | Early `SeqLZ` | `ModeB Fast (v6)` | `ModeB Dense (v6)` | `ModeA SB-16K (v6)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hits.URL` | 10.42× / 2,060 | 14.40× / 3,215 | 7.75× / 2,378 | **11.40× / 2,289** | **★ 14.47× / 3,534** | 6.00× / 1,517 *(44 µs RA)* |
| `hits.Title` | 13.13× / 2,800 | 16.92× / 4,558 | 8.02× / 2,845 | **14.06× / 3,432** | **15.39× / 4,289** | 6.74× / 2,054 *(33 µs RA)* |
| `ref.json_api.json` | 8.57× / 2,351 | 9.04× / 3,136 | 6.95× / 3,957 | **8.60× / 3,068** | **8.73× / 3,228** | 5.19× / 2,628 *(33 µs RA)* |
| `ref.log_apache.log` | 10.50× / 3,538 | 13.50× / 5,081 | 7.83× / 3,609 | **11.44× / 4,573** | **★ 13.52× / 5,724** | 5.62× / 2,999 *(29 µs RA)* |
| `silesia.xml` | 6.94× / 2,391 | 8.49× / 3,291 | 4.98× / 1,687 | **7.42×** / 2,293 | **★ 8.57×** / 2,591 | 5.04× / 1,632 *(31 µs RA)* |
| `silesia.dickens` | 2.80× / 1,203 | 3.13× / 1,352 | — | **2.85× / 1,318** | **★ 3.27×** / 1,164 | 2.38× / 918 *(43 µs RA)* |
| `silesia.sao` *(binary)* | 1.32× / 847 | 1.39× / 1,187 | — | **1.36× / 1,110** | **★ 1.44×** / 1,143 | 1.31× / 1,007 *(43 µs RA)* |

*`★` = beats `zstd -12` in compression ratio (and on `hits.URL` & `ref.log_apache.log`, in decode speed too).*

---

## 2. What Is Genuinely New / Differentiated vs. Existing Codecs

### 2.1 Breaking the ZXC v7 Ratio Ceiling (PIVCO + Oodle Fusion)
- **Prior art:** `hellobertrand/zxc` v7 adopted `PivCo-Huffman` for ultra-fast LZ decoding (5.8–14.6 GB/s on Apple Silicon), but bottoms out at ~33% on Silesia (~`zstd -1`) because it lacks repeat offsets, joint command tokens, and optimal `BT4` parsing. Meanwhile `zstd` reaches ~27% on Silesia but is bottlenecked by serial 1-stream FSE sequences.
- **What we proved:** Pairing **PIVCO (`PH`/`PHA`)** with **Oodle's decoupled joint `cmd_stream` + 7 repeat offsets (`lrl0-rep0` shift) + `BT4` Forward DP + 50-symbol log-bucket extras** breaks straight past `zstd -12` on 5 of 7 datasets while decoding at **3.2–5.7 GB/s** on structured text/logs/URLs (faster than `zstd -12`).

### 2.2 Hoisted-Tree + Hoisted-Dict Superblocks via `EncodedBytes::decode_range`
- **Prior art:**
  - `zstd --seekable` / BGZF make every 16 KiB block standalone, paying repeated entropy table headers (2–12% tax) and a cold sliding window.
  - `zstd Repeat_Mode` shares entropy tables across blocks, *but* creates a sequential dependency chain that breaks random access.
- **Our technique (`src/superblock_lz.rs`):** Concatenate all 16 small blocks' streams (`cmds`, `lits`, `off_buckets`, `ll_extra`, `ml_extra`) into **one shared `pivco::EncodedBytes` per stream per 256 KiB Superblock** (with 4 KiB PIVCO sub-blocks) alongside one hoisted 16 KiB shared dictionary:
  - **Bulk full decode** decodes each stream **once per Superblock** (jumping Mode A full decode by +40–75% to **1.5–4.0 GB/s**).
  - **Single-block $O(1)$ random access** calls `EncodedBytes::decode_range(start, end)` to decode *only* the 1–2 tiny PIVCO sub-blocks covering the target 16 KiB block (**20–44 µs** latency, **+17% better ratio** than standalone 16 KiB blocks).
  - This is uniquely enabled by PIVCO's block-indexed wavelet-tree format — traditional Huffman/FSE streams cannot slice-decode arbitrary sub-ranges without per-block resets.

### 2.3 Decoupled 50-Symbol Log-Bucket + 4×-Unrolled `u64` Unpack (Beating Both `IntTree` and Kraken Byte-Split on ARM64)
- **Empirical finding across v1 → v6:**
  - `v1` (`pivco::IntTree` `Pow2-Bin`): compact, *but* `pivco` lacks a NEON SIMD `Pow2-Bin` kernel, so scalar bit-reading bottlenecked ARM64 decode.
  - `v2` (Kraken `off_lo`/`off_mid`/`off_top` byte split): +50–80% faster NEON decode, *but* wasted 2–4 bits/offset on small/medium offsets (`dickens` offsets were 69% of file size).
  - `v3`–`v6` (**50-symbol log-bucket via PIVCO Bytes + separate LSB-first `raw_bits` unpacked via 4×-unrolled branchless `u64` loads**): applied to **offsets, `ll_extra`, AND `ml_extra`**!
    - 100% NEON SIMD entropy decode on the 50-symbol bucket stream (tiny PIVCO tree!).
    - Pre-decodes all three integer streams into flat `u32` scratch arrays (`offs`, `ll_vals`, `ml_vals`) with constants (`+1`, `+3`, `+10`) pre-added, removing ALL bit-IO and varint branches from the Phase 2 LZ copy loop!

### 2.4 Hardware-Aware Lagrangian `PH` vs. `PHA` Gating
- Auditing `pivco` revealed that its 32-lane rANS only has an AVX-512 SIMD kernel, falling back to scalar on ARM64 NEON and AVX2.
- Gating `PHA` per stream (always `PH` in `Fast`; `PHA` only when it beats `PH` by `>= 1–3%` in `Dense`) recovered **+35–50% decode speed** on Apple Silicon with negligible ratio loss.

### 2.5 Two Empirical Surprises That Reversed Textbook Assumptions
1. **Bitmap-Split `WaveletLZ` (`is_match` + `tzcnt`) beat `SeqLZ` (`lit_len`):** On dense-match inputs, decoding PIVCO's 1-node `is_match` bitmap via `evaluate_predicate(Eq(1))` + 64-bit `trailing_zeros()` was **+10–21% faster** than decoding a `lit_len` integer stream and even *smaller* on `silesia.xml` and `ref.csv_numeric.csv`.
2. **Depth-1 Dictionary LZ (`FSST+PIVCO` vs. `ChunkDict16K`):** Discrete skewed symbol IDs (`0..=254` via FSST + PIVCO: **2–8 GB/s decode**, 1.5–3.4× over raw PIVCO) decisively beat raw `(byte_offset, len)` slices into a 16 KiB buffer because arbitrary 14-bit byte offsets destroy entropy coding.

---

## 3. Untapped Techniques & Next Research Frontiers

Techniques we have **not** yet implemented that could push this architecture even further past `zstd -12` and toward Oodle Leviathan / Vortex-native perfection:

### A. Leviathan-Grade Literal Modeling (`lam`, `o1`, and `pos & 3` Masked `sub`)
- Our `sub` literal mode (`(byte - dst[pos - rep0])`) only fired on binary `sao` because plain text/URLs/Titles don't benefit from raw subtraction.
- **`lam` (Literal-After-Match):** Separate the *very first* literal byte immediately following a match into its own stream (`lam_lits`). Because that byte *broke* the match (it is guaranteed `!= dst[pos - rep0]`) and in structured text/JSON/HTML is overwhelmingly a delimiter (`"`, `,`, `&`, `/`, `=`, `<`, `\n`), splitting `lam` from regular literals gives a major ratio win on `hits.Title`, `hits.URL`, and `ref.json_api.json` with minimal decode cost.
- **Positional / Stride-Masked `sub` (`sub_and_3`):** Split literals into 4 sub-streams by `pos & 3` (or `pos & 1`) for 32-bit/16-bit numeric/float/RGBA/parquet columns — decoded in bulk in Phase 1 with zero per-byte adaptive arithmetic coding.

### B. Hybrid Entropy: 6-Stream 11-Bit Huffman Alongside PIVCO
- PIVCO `PH` crushes 6-stream Huffman when symbol entropy is low-to-medium (`<= 5` bits/sym, e.g. `cmd_stream`, `off_buckets`, skewed ASCII) because flat subtrees collapse levels.
- When literal entropy is **high (`6.5–7.8` bits/sym**, e.g. `silesia.sao`, `silesia.mozilla`), PIVCO walks 7–8 tree levels (multiple L1 passes), whereas **Fabian Giesen's 6-stream 11-bit Huffman (2×3-stream GPR split + Variant-4 branchless refill)** touches each byte **once**.
- Making `mode = 3` (6-stream Huffman) selectable per stream under the Lagrangian cost model gives the fastest decoder on *every* entropy regime.

### C. NEON SIMD `Pow2-Bin` & NEON/AVX2 SIMD rANS in `pivco`
- Adding a NEON `vqtbl1q_u8` / `vshlq` 1-pass `Pow2-Bin` kernel and an 8/16-lane AVX2/NEON rANS kernel to `pivco` would eliminate the scalar rANS penalty on non-AVX-512 CPUs, unlocking `PHA`'s sub-1-bit-per-symbol compression at full SIMD speed.

### D. Multi-Arrival (Beam) Forward DP + Fast Medium-Tier Encoder (`ZSTD_row` + Lazy `BT4`)
- **Ratio:** Keeping $K = 2\text{–}4$ distinct `(cost, rep0)` arrival states per DP position (Charles Bloom's beam/multi-arrival DP) closes the remaining gap on `hits.Title` and `ref.json_api.json` where `rep0` choices interact across 2–3 matches.
- **Encode speed:** Currently `Dense` (`BT4` + full DP) runs at `~2–4 MB/s` while `Fast` runs at `~55–200 MB/s`. Adding a **Medium tier (`-5..-8`)** using our SIMD 32-way tag-filtered row hash + `lazy2` (no DP) will fill the `40–100 MB/s` encode sweet spot, and chunk-level `rayon` multithreading will scale both encode and Seek-Chunk decode linearly across cores.

### E. Columnar / Vortex-Native 1024–4096-Symbol Depth-1 Dictionary + PIVCO
- For Vortex string columns needing **per-row `take()`** and **`Eq`/`StartsWith` predicate pushdown** (not just 16 KiB block random access):
  - Extend `fsst_pivco` from 255 symbols (`<= 8` B) to a **1,024–4,096 symbol static dictionary (`1..=32` B)** indexed by skewed `u16` symbol IDs compressed with `pivco::IntTree` (`Pow2-Bin`).
  - Keeps 100% independent zero-chaining expansion (no LZ back-references!) while capturing full URL prefixes, JSON keys, and HTML tags that 8-byte FSST misses.
