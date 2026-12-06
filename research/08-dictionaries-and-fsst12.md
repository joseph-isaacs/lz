# Technical Research Report: Dictionary Training (COVER/FastCOVER), FSST/FSST12 + Entropy Coding, and Grammar / Columnar String Compression

---

## 1. Zstd COVER & FastCOVER Dictionary Training

### 1.1 Foundational Principle
Zstandard's dictionary builder is derived from **Liao, Petri, Moffat, & Wirth (WWW 2016)**, *"Effective Construction of Relative Lempel-Ziv Dictionaries"*. COVER frames dictionary construction as a **greedy Set Cover optimization problem**: select fixed-length **$k$-segments** from the training corpus that maximize the total corpus frequency of distinct **$d$-mers** ($d \in \{6, 8\}$) they cover.

### 1.2 Exact COVER Algorithm (`facebook/zstd`: `lib/dictBuilder/cover.c`)
1. **Corpus Concatenation & Suffix Array Construction**: Sorts all suffix positions by their leading $d$ bytes (~11× raw training corpus RAM).
2. **Exact $d$-mer Frequency Table**: Assigns each unique $d$-mer an ID and computes exact corpus-wide counts `freqs[dmerId]`.
3. **Epoch Division (`COVER_computeEpochs`)**: Divides corpus into sequential epochs and iterates round-robin so selected segments span the entire corpus.
4. **Sliding-Window Scoring (`COVER_selectSegment`)**: Tracks active $d$-mers inside a width-$k$ window, counting each $d$-mer's frequency only once per window.
5. **Frequency Zeroing (Deduplication)**: Once `bestSegment` is selected, COVER **zeroes out** the frequencies of every $d$-mer inside it so subsequent epochs strictly maximize *new* pattern coverage.
6. **Finalization**: Packs segments (with optional `shrinkDict` pruning) + precomputed entropy tables.

### 1.3 FastCOVER (`lib/dictBuilder/fastcover.c`)
- **Drops the suffix array**: Replaces exact $d$-mer sorting with a direct hash into a $2^f$ frequency table (default `f = 20` → 4 MiB) + position skipping (`accel`).
- **Same epoch + sliding-window + frequency-zeroing loop.**
- **Result**: **~10× faster**, bounded memory, within **< 1–2%** ratio of exact COVER.

### 1.4 Why COVER Beats Naive Slice Sampling on 4–16 KiB Small Blocks
- Frequency zeroing guarantees near-zero redundancy across the dictionary, packing maximum unique high-frequency $d$-mers into 16–112 KiB.
- On 4–16 KiB structured payloads (JSON, logs, RocksDB pages), a shared COVER dictionary cuts compressed size by **40%–70%+** (**2×–5×** better ratio than un-dictionaried Zstd) and **1.5×–2×** over naive slice sampling under tight dictionary budgets.

---

## 2. FSST, FSST12, OptFSST12 & Hybrid Entropy Coding (PivCo-Huffman / PHA)

### 2.1 Base FSST (FSST8 — Boncz, Neumann, Leis, PVLDB 2020)
- Up to **255 multi-byte symbols** (1–8 bytes) mapped to 1-byte codes `0..254`; `255` = escape + 1 raw byte.
- **2.0–3.0+ GB/s** decode, $O(1)$ per-string random access, compressed-domain equality.

### 2.2 FSST12 & OptFSST12 (`cwida/fsst`, VLDB ADMS `arXiv:2607.11271`)
- **12-bit codes** packed 2 per 3 bytes → **4,096 symbols** (`0..255` = all single bytes, zero escape byte!; `256..4095` = 3,840 learned multi-byte symbols up to 8 bytes).
- **OptFSST / OptFSST12** replaces greedy longest-match with **DP optimal string segmentation** + conflict-aware pruning:
  - **OptFSST (8-bit):** **+7.3% avg** ratio improvement (peak **+47.7%**).
  - **OptFSST12 (12-bit):** **+17.0% avg** ratio improvement (peak **+91.5%**) AND **1.2× faster decode** than baseline FSST12.

### 2.3 Layering PivCo-Huffman / PHA on FSST12
- Captures the strong first-order skew of 12-bit symbol IDs (bridging much of the ratio gap to Zstd) while keeping **4.3–15.3 GB/s** SIMD entropy decode, shifting random access from per-string to 4–64 KiB SIMD blocks.

---

## 3. Grammar Compression (Re-Pair), LZ-End & Columnar Formats

- **Re-Pair / LZ-End:** Strong theoretical random access ($O(\log N)$ / polylog), but pointer-chasing caps throughput at single-digit/tens of MB/s vs. GB/s for FSST/Vortex.
- **BtrBlocks (SIGMOD 2023):** Cascading lightweight encodings (Dict, RLE, BitPacking, FSST) → **2.2×–4× faster** scans than Parquet+Zstd at matching ratio.
- **DuckDB (`DICT_FSST`):** Deduplicates inter-row values via local dictionary, then FSST-compresses the unique dictionary strings (late materialization).
- **Vortex (`vortex-fsst`):** **100×–200× faster `take()`** than Parquet; compiles `StartsWith` (`prefix%`, up to 253B) and `LIKE` (`%needle%`, up to 254B) into a **DFA executing directly on compressed FSST bytes**.

---

## Key Sources & References
1. Liao, Petri, Moffat, Wirth (WWW 2016) — *Effective Construction of Relative Lempel-Ziv Dictionaries*
2. Facebook Zstd `cover.c` / `fastcover.c`: https://github.com/facebook/zstd/tree/dev/lib/dictBuilder
3. Boncz, Neumann, Leis (PVLDB 2020) — *FSST* & `libfsst12`: https://github.com/cwida/fsst
4. OptFSST / OptFSST12: https://arxiv.org/abs/2607.11271
5. Marcin Żukowski (2026) — *PivCo-Huffman*: https://arxiv.org/abs/2606.05765
6. BtrBlocks (SIGMOD 2023): https://github.com/maxi-k/btrblocks
7. Vortex (`vortex-fsst`): https://vortex.dev | https://docs.rs/vortex-fsst
