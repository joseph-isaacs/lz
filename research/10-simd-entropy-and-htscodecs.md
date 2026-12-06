# Next-Gen SIMD Entropy Coders: `htscodecs` Vectorized rANS, Multi-Stream tANS/FSE, 6-Stream Huffman, and PivCo-Huffman

---

## 1. James Bonfield's `htscodecs` Vectorized rANS (`4x16` & `32x16`)

### 1.1 Architectural Foundation: `4x16` vs `32x16`
James Bonfield's `htscodecs` (the entropy-coding engine behind CRAM 3.1 / HTSlib) evolved from scalar 4-way 8-bit rANS (`4x8`) to 16-bit renormalization (`4x16`) and then 32-way SIMD-interleaved 16-bit rANS (`32x16`, enabled via `RANS_ORDER_X32`):

* **16-bit Renormalization (`x16`):** Keeps each 32-bit state $x \in [2^{15}, 2^{31})$ (with `RANS_BYTE_L = 1 << 15` / `1 << 16`) and emits/consumes 16-bit words rather than 8-bit bytes. Because a single symbol step reduces $x$ by at most a factor of `TOTFREQ` ($2^{12}$), renormalization triggers **at most once per symbol**. This collapses the serial `while` loop into a single branchless conditional `if`, which is mandatory for lockstep SIMD execution.
* **Precision & Table Scale (`TF_SHIFT`):**
  * **Order-0 (`O0`):** Uses `TF_SHIFT = 12` (`TOTFREQ = 4096`), giving a 4096-entry cumulative-frequency lookup table (fits comfortably in L1d cache).
  * **Order-1 (`O1`):** Uses `TF_SHIFT_O1 = 9` (`512`) or `12` (`4096`) depending on configuration, trading slight precision for much smaller 256-context tables and better L1/L2 cache hit rates.
* **32-Way Interleaving (`32x16`):** Maintains 32 independent 32-bit rANS states (`32 × 4 = 128` bytes of state), mapping cleanly to:
  * **ARM64 NEON:** `8 × 128-bit` (`uint32x4_t`) vectors
  * **x86 AVX2:** `4 × 256-bit` (`__m256i`) vectors
  * **x86 AVX-512:** `2 × 512-bit` (`__m512i`) vectors

### 1.2 Exact SIMD Renormalization Tricks (Without Hardware Scatter/Gather)
The hardest part of vectorizing rANS decoding is **variable-rate renormalization**: in any SIMD group of $W$ lanes, only a subset of lanes satisfy $x_i < L$ and need to pull a 16-bit word from the *contiguous* compressed byte stream.

| ISA | Source File | Vector Width | Renormalization Trick (Contiguous Stream → Sparse Lanes) |
| :--- | :--- | :---: | :--- |
| **ARM64 NEON** | `rANS_static32x16pr_neon.c` | 4 lanes (`uint32x4_t` × 8) | 1. Compare `state < L` → 4-lane mask.<br>2. Collapse 4-lane mask into a 4-bit integer `m` (weighted horizontal sum `vaddvq_u32` with `{1, 2, 4, 8}`).<br>3. Load 4 contiguous `uint16_t` words from `ptr`.<br>4. Index a **16-entry byte-shuffle LUT** with `m` and execute `vqtbl1q_u8` (`TBL`) to expand the needed 16-bit words into the exact lanes needing refill.<br>5. Shift old states `<< 16`, OR in the expanded words, blend via `vbslq_u32`, and advance `ptr += 2 * popcnt(m)`. |
| **x86 AVX2** | `rANS_static32x16pr_avx2.c` | 8 lanes (`__m256i` × 4) | 1. Compare `state < L` → 8-lane mask.<br>2. Extract 8-bit bitmask `m = _mm256_movemask_ps(...)`.<br>3. Load 8 contiguous `uint16_t` words and zero-extend to 32-bit (`_mm256_cvtepu16_epi32`).<br>4. Index a **256-entry permutation LUT** (`permute[m]`) and run `_mm256_permutevar8x32_epi32` to align each loaded 16-bit word to its active lane.<br>5. Shift+OR and blend (`_mm256_blendv_epi8`), then advance `ptr += 2 * popcnt(m)`. |
| **x86 AVX-512** | `rANS_static32x16pr_avx512.c` | 16 lanes (`__m512i` × 2) | 1. Compare `state < L` directly into a 16-bit opmask register `k`.<br>2. Use native **`_mm512_maskz_expandloadu_epi16`** (`vpexpandw`) / `vpexpandd` to load and scatter-expand *only* the `popcnt(k)` words from `ptr` into active lanes in a single instruction—eliminating the 256-entry permutation LUT.<br>3. Advance `ptr += 2 * _mm_popcnt_u32(k)`. |

#### The Intel Downfall (GDS) & AMD Zen 4 Gather Workaround
In rANS decoding, mapping `state & (TOTFREQ - 1)` to `(symbol, freq, bias)` requires an indexed table lookup. After Intel's **Downfall / GDS** microcode mitigation (CVE-2022-40982), `vpgatherdd` slowed down by **2–3×**; AMD Zen 4 also exhibits slow AVX-512 gathers. `htscodecs` replaced hardware gathers by default with **simulated scalar loads + vector pack/permute** (leaving native gathers opt-in via `-DUSE_GATHER`).

### 1.3 Concrete Throughput Benchmarks (`htscodecs` / CRAM 3.1)
Intel Xeon Gold 6242 @ 2.80 GHz (1 MB blocks, *Bioinformatics* 2022):

| Variant | Order / Transforms | Compressed Size (MB) | Encode (MB/s) | Decode (MB/s) |
| :--- | :--- | :---: | :---: | :---: |
| `rANS4x8` | O0 (scalar 4-way 8-bit) | 9.91 | 405 | 624 |
| `rANS4x16` | O0 (scalar 4-way 16-bit) | 9.90 | 426 | 797 |
| **`rANS32x16-AVX2`** | **O0 (32-way SIMD)** | **9.92** | **709** | **1,949** |
| `rANS4x8` | O1 (scalar) | 9.14 | 291 | 408 |
| `rANS4x16` | O1 (scalar) | 9.14 | 304 | 608 |
| **`rANS32x16-AVX2`** | **O1 (32-way SIMD)** | **9.16** | **430** | **1,484** |
| `rANS32x16-AVX512` | O0 + PACK + RLE | 9.17 | 627 | 1,302 |
| `rANS32x16-AVX512` | O1 + PACK + RLE | 8.26 | 533 | 1,078 |

### 1.4 State & Header Overhead
* **Initial State Overhead:** `32 × 4 = 128 bytes` (inefficient on `< 2–4 KB`, shines at **≥ 16–64 KB**).
* **Frequency Table Overhead:** Order-0: ~50–400 bytes; Order-1: several KB (worthwhile on ≥ 32–64 KB with strong Markov correlation).

---

## 2. Multi-Stream tANS/FSE vs 6-Stream 11-Bit Huffman vs PivCo-Huffman (`PH` / `PHA`)

### 2.1 6-Stream 11-Bit Huffman (Fabian Giesen's 2×3-Stream GPR-Optimal Layout)
* **11-Bit Code Limit (4 KiB LUT):** Fits inside L1d and decodes **5 symbols per 64-bit refill** (`5 × 11 = 55 ≤ 56` bits).
* **2×3-Stream Layout:** Fits x86-64's 16 GPRs without spilling. Hits **1.83 cycles/symbol** on Skylake, **3.07–3.25 GB/s** on Zen 4, and even faster on Apple Silicon (31 GPRs).

### 2.2 Multi-Stream tANS / FSE
* 2-stream & 4-stream hit **~1.0–1.8 GB/s** scalar; 8-stream spills GPRs on x86-64. Best for small-alphabet LZ side streams (`K <= 64`, 8–9 bit L1-resident tables).

### 2.3 PivCo-Huffman (`PH` and `PHA`, Marcin Żukowski, arXiv:2606.05765, June 2026)
Apple M4 / NEON benchmarks vs `huf0_x2`:
* **Flat distributions:** `20–24 GB/s` (4.1–4.8× `huf0_x2`).
* **Heavily skewed (`proba80`):** `PH` `15.3 GB/s`, `PHA` `5.9 GB/s` (+32% ratio).
* **Real text & high-entropy:** `4.1–4.9 GB/s` (2.0–3.2× `huf0_x2`).

---

## 3. Practical Recipe: Hybrid Per-Stream Entropy Layer for a Modern LZ Codec

1. **RLE / Constant:** $K = 1$ or $> 50\%$ RLE shrink ($p_{\max} > 0.90$) → `> 20 GB/s`.
2. **Raw:** $N < 64$ B or $H_0 > 7.85$ b/sym.
3. **2/4-Stream FSE / tANS:** Small-alphabet side streams ($K \le 64$, $H_0 < 4.5$, $N \ge 256$ B).
4. **PivCo-`PH` / `PHA`:** Default ultra-fast literal/command stream on NEON & AVX-512 ($N \ge 4$ KB).
5. **6-Stream 11-Bit Huffman (`2×3`):** Medium blocks ($512\text{ B} \le N < 4\text{ KB}$) or high-entropy dense text on AVX2-only CPUs.
6. **SIMD `32x16` rANS (O0 / O1):** Archival/high-ratio tiers ($N \ge 16$ KB for O0, $N \ge 64$ KB for O1 with strong byte-to-byte correlation).

---

## Sources & References
1. `samtools/htscodecs`: https://github.com/samtools/htscodecs
2. James K. Bonfield (2022), *CRAM 3.1*, *Bioinformatics*: https://pubmed.ncbi.nlm.nih.gov/35136922/
3. Fabian Giesen (*The ryg blog*): https://fgiesen.wordpress.com/2021/08/30/entropy-coding-in-oodle-data-huffman-coding/
4. Marcin Żukowski (June 2026), *PivCo-Huffman*: https://arxiv.org/abs/2606.05765
5. Charles Bloom (*cbloom rants*): http://cbloomrants.blogspot.com/
6. Yann Collet — Finite State Entropy (FSE): https://github.com/Cyan4973/FiniteStateEntropy
