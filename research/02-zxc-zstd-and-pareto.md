# Modern Fast LZ Codecs & Pareto Frontier Research Report

---

## 1. ZXC Compression Codec (`hellobertrand/zxc`)

### Overview & Philosophy
- **Repository & Author:** [`github.com/hellobertrand/zxc`](https://github.com/hellobertrand/zxc) / [`libzxc.org`](https://libzxc.org) — pure C17, zero external dependencies, BSD 3-Clause license, with official bindings for Rust, Python (buffer protocol + GIL release), Node.js, Go, and WASM.
- **Design Target:** Asymmetric **Write-Once, Read-Many (WORM)** compression (game assets, application bundles, firmware images, columnar analytics / ClickHouse, ML datasets). ZXC intentionally spends heavier CPU at build/encode time (optimal parsing, Lagrangian section-mode selection, match tuning) to produce a wire format engineered for extreme single-threaded decode throughput on modern out-of-order CPUs (especially ARM64/NEON and x86_64 AVX2/AVX-512).

### Wire Format & Block Architecture
- **Block Size:** Configurable power-of-two blocks from **4 KiB to 2 MiB** (`2^code`, codes 12–21).
  - **Default:** **512 KiB** (balances cold-start match history overhead against L2/L3 cache residency; 256 KiB recommended for streaming/cache-tight multi-threaded workloads).
- **Block Layouts (Format v7+):**
  - **`PAK` (Packed Sequences):** Emitted by fast levels (`-1`, `-2`). Uses 3 sections (raw literals + fixed-word packed sequences) for minimal decode overhead.
  - **`SPL` (Split Streams):** Emitted by levels `-3` through `-7`. Separates streams into **4 independent sections** (*Literals*, *Tokens*, *Offsets*, *Extras*), allowing bulk SIMD decoding of each stream before sequence reconstruction. *(Earlier format versions used `GLO`/`GHI`/`NUM` identifiers; `NUM` was removed to keep ZXC a pure LZ byte codec and leave numeric/delta/shuffle transforms to the caller.)*
  - **`RAW`:** Uncompressed fallback if compression expands data.
- **Descriptor Economy & Prefix Varints:**
  - Section headers omit redundant sizes by inferring them as residues, cutting metadata overhead by ~2–3% per block.
  - Replaces traditional VByte/LEB128 (which has serial continuation-bit dependencies) with **prefix varints**, where leading bits immediately determine byte length branchlessly.

### Entropy Coding & SIMD Techniques
- **PivCo-Huffman (Format v7):** ZXC adopted **PivCo-Huffman** (*PIVoted COding*, introduced by Marcin Żukowski, June 2026, `arXiv:2606.05765`). Instead of a serial bit-by-bit Huffman bitstream with loop-carried dependencies, PivCo draws on wavelet-tree layouts—transposing code bits by tree level into per-node partition bitmaps. The decoder processes blocks via **data-parallel SIMD partition/merge primitives** (NEON, SSE/AVX2/AVX-512), vastly outpacing traditional multi-stream Huffman decoders (`Huff0`).
- **Lagrangian Mode Selection:** Each section dynamically picks between `RAW`, `RLE`, `PivCo-Huffman`, or `shared-table Huffman` using a Lagrangian cost model that balances compressed size against decode-time CPU penalty.
- **Hand-Written SIMD Inner Loops:** Targets ARM64/NEON, ARMv7/v8, x86_64 (AVX2/AVX-512), RISC-V, and POWER. Pre-reads sequences into registers, minimizes branches, and uses wide 32-byte SIMD copy paths for literals and match history.

### Random Access, Integrity & Memory Features
- **Seekable Archives (`SEK` block, `-S` flag):** Appends an optional seek table indexed in groups of 64 blocks, giving **$O(1)$ random access** and independent parallel block decoding without holding the full table in RAM.
- **Per-Block Checksums:** Optional **rapidhash** 32-bit checksums seeded with each block's position, allowing instant integrity verification of random-access reads without scanning the whole archive.
- **In-Place Decompression:** Supported with ~1% buffer overhead (useful for embedded/firmware updates).

### Benchmarks (Silesia Corpus `silesia.tar`, Single-Threaded `lzbench` on Apple M3 / ARM64)
*(Reported on `libzxc.org`; ratio = compressed size / original size, lower is better.)*

| Codec & Level | Ratio (%) | Ratio (×) | Encode (MB/s) | Decode (MB/s) | Comparison vs. Baseline |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`zxc -1`** (Fast) | **61.76%** | 1.62× | ~982 | **14,646** | **2.35× faster decode** & smaller than `lz4 --fast -1` |
| `lz4 --fast -1` | 61.90% | 1.62× | — | 6,237 | Baseline |
| **`zxc -3`** (Default) | **46.65%** | 2.14× | ~290 | **11,006** | **2.23× faster decode** & smaller than `lz4` default |
| `lz4` (Default) | 47.32% | 2.11× | — | 4,937 | Baseline |
| **`zxc -6`** (High) | **36.28%** | 2.76× | — | **7,780** | **1.68× faster decode** & smaller than `lz4hc` |
| `lz4hc` | 36.75% | 2.72× | — | 4,629 | Baseline |
| **`zxc -7`** (Ultra) | **33.09%** | 3.02× | ~11.2 | **5,773** | **2.93× faster decode** & smaller than `zstd -1` |
| `zstd -1` | 34.53% | 2.90× | — | 1,971 | Baseline |

*(Note: ZXC's largest decode multiplier appears on wide-issue ARM64 cores like Apple Silicon / Graviton / Axion; on x86_64 it still posts +30% to >2× decode speed advantages at equivalent ratios, though encode speed at `-7` drops to ~11 MB/s due to optimal parsing.)*

---

## 2. Zstandard (`zstd`, RFC 8878) Architecture & Bottlenecks

### Core Format Architecture
- **128 KiB Block Cap:** Frames consist of blocks with a hard maximum uncompressed size of **128 KiB** ($2^{17}$ bytes) (capped by `min(windowSize, 128 KiB)`). Blocks share a sliding match window across block boundaries within a frame (so blocks are *not* independently decodable unless split into separate frames).
- **4-Stream Huffman Literals (`Huff0`):**
  - Unmatched literal bytes are separated from sequences and compressed with canonical Huffman coding, capped at **11-bit maximum code length** (bounded table size of $2^{11} = 2048$ entries).
  - For blocks large enough to amortize header overhead, literals are split into **4 independent bitstreams** preceded by a 6-byte jump table (three 2-byte compressed sizes), enabling 4-way ILP (`HUF_decompress4X1` / `HUF_decompress4X2`).
  - Huffman weight headers themselves are FSE-compressed.
- **Serial Single-Stream FSE Sequences (LL / ML / OF):**
  - Sequences are `(Literals_Length, Match_Length, Offset)` triplets.
  - All three symbol streams are interleaved into **one backward bitstream** using Finite State Entropy (tANS) with bounded accuracy logs:
    - **Literals Length (LL):** max table log = **9** (512 states, 36 symbols)
    - **Match Length (ML):** max table log = **9** (512 states, 53 symbols)
    - **Offset Code (OF):** max table log = **8** (256 states, up to 32 symbols)
  - Because all three FSE states read from a single bitstream in lockstep, **sequence entropy decoding is strictly serial** (1-stream).
- **3 Repeat Offsets:**
  - Maintains a 3-entry recent-offset cache initialized to `{1, 4, 8}` (or loaded from a dictionary).
  - Special offset codes `1, 2, 3` reference `rep0, rep1, rep2`, with a special rule when `LL == 0`: code `1` means `rep1`, code `2` means `rep2`, code `3` means `rep0 - 1` (avoiding redundant `rep0` immediately after a match).
- **Seekable Format:**
  - Container convention built on top of standard frames: splits input into independent frames (e.g. 4 KiB–128 KiB or larger) and appends a trailing **Skippable Frame** containing a seek table of `(compressed_size, decompressed_size)` entries. Enables random access, at the cost of resetting the sliding window and FSE/Huffman tables at every frame boundary.
- **Dictionary Mode:**
  - Pre-trained dictionaries (`--train`, COVER algorithm) bundle a raw history prefix + pre-populated Huffman/FSE entropy tables + initial repeat offsets. Dramatically improves ratio on small payloads (< 4–16 KiB) or small seekable frames.

### Where Zstd Spends Decode Cycles (Profiling & Microarchitectural Bottlenecks)
Profiling `zstd` typically highlights two dominant hot spots: **`HUF_decompress4X2` / `4X1`** (literal entropy decoding) and **`ZSTD_decompressSequences`** (FSE sequence decode + LZ77 copy loop).

1. **Serial FSE Sequence Decoding (Critical Latency Chain):**
   - Unlike literals (4-stream), sequence FSE decoding is **single-stream**: for every sequence, the CPU must perform 3 FSE state table lookups (`LL`, `ML`, `OF`), read variable extra bits from the shared bit container, update all 3 states, and refill the bit container.
   - This creates a tight loop-carried dependency chain on bit-container position + state indices. On highly compressible text/JSON/code (high sequence density, short matches), **entropy decoding dominates CPU cycles**.
2. **Repeat-Offset Data Dependency:**
   - Resolving a sequence's actual match offset depends on the exact `rep0/rep1/rep2` state left by the *immediately preceding* sequence (plus the `LL == 0` conditional branch). This prevents batching or vectorizing offset resolution across multiple sequences.
3. **Huffman 4-Stream Ceiling (`HUF_decompress4X2`):**
   - Even with 4 interleaved streams, each stream still has a serial bit-consume → table-lookup → bit-shift dependency chain. Compared to SIMD bit-plane/wavelet decoders like **PivCo-Huffman** (in ZXC) or Oodle's multi-stream/SIMD Huffman, `Huff0` hits an IPC ceiling around ~1.5–2.5 GB/s per core for literal-heavy blocks.
4. **Sequence Execution Copy Loop (`ZSTD_decompressSequences`):**
   - **Short & Overlapping Matches (`offset < matchLength`):** Offsets of 1–7 bytes prevent wide 16/32-byte SIMD wild copies and require specialized overlap/RLE expansion paths, causing branch mispredictions and store-to-load forwarding stalls.
   - **Cache Misses on Large Windows:** Long-distance back-references (multi-MB windows) miss L1/L2 caches and stall on memory latency.

### Where Zstd Leaves Speed or Ratio on the Table
- **Decode Speed Left on the Table (vs. ZXC / Oodle Kraken):**
  - Single-stream FSE for sequences caps decode throughput at ~1.3–2.0 GB/s on Silesia, whereas ZXC hits 5.8–11+ GB/s by splitting streams, eliminating serial FSE, and using SIMD PivCo-Huffman.
  - Tightly coupled repeat-offset updates prevent out-of-order/SIMD sequence batching.
  - 128 KiB block cap limits per-block entropy amortization and forces more frequent header/table reloads on large files (though it helps L2 cache residency).
- **Compression Ratio Left on the Table (vs. Oodle Kraken / Brotli):**
  - As Charles Bloom (`cbloom`) noted, Zstd's `rep0` / `LL == 0` exclusion and fixed single-context FSE tables leave ~2–4% ratio on the table compared to Oodle Kraken's optimal parsers (Kraken Opt2 hits **23.9%** on Silesia vs. Zstd-12's **27.3%**, at roughly identical ~1.3 GB/s decode speed).
  - No built-in static dictionary / context-modeled literals (unlike Brotli's static dictionary and context-dependent Huffman trees for UTF-8/text).
  - Seekable format pays a ratio penalty because frames cannot share match history across frame boundaries unless using a shared static dictionary.

---

## 3. Other Modern Fast LZ Codecs & Pareto Frontier Benchmarks

### Codec Profiles
| Codec | Author / Origin | Core Technique | Strengths / Tradeoffs |
| :--- | :--- | :--- | :--- |
| **LZ4 / LZ4HC** | Yann Collet | Byte-aligned token `(4b LL, 4b ML)` + 16-bit offset (64 KiB window), no entropy coding | Gold standard for raw symmetric speed (~675–780 MB/s enc, ~3.9–5.0 GB/s dec); modest ~2.1× ratio (HC reaches ~2.7×). |
| **Lizard** (ex-LZ5) | Przemysław Skibiński (`inikep`) | 4 level families: `10–19` (`fastLZ4`), `20–29` (`LIZv1` w/ 24-bit offsets & repeat offset), `30–39` (`fastLZ4+Huff`), `40–49` (`LIZv1+Huff`) | Bridges LZ4 and Zstd; very fast decode (2–3+ GB/s) with better ratio than LZ4, though level 40+ encoding slows significantly. |
| **LZSSE** (`2/4/8`) | Conor Stokes | x86 SSE4.1 branchless SIMD decoder decoding up to 32 matches/iter (`LZSSE2` text-focused, `LZSSE8` general-purpose) | Matches or beats LZ4 decode speed (3–5+ GB/s on x86) with slightly tighter ratio on text; x86-specific, slower optimal-parse encoder. |
| **Density** | Centaurean | Operates on **4-byte (`U32`) quanta** instead of bytes; 3 tiers: **Chameleon** (1 dict, 0 pred), **Cheetah** (2 dict, 1 pred), **Lion** (2 dict, 5 pred) | Ultra-fast symmetric throughput (800–1,000+ MB/s+ encode & decode), but weaker ratio on unaligned/byte-level patterns and small files. |
| **Brotli** | Google (Alakuijala et al.) | LZ77 + 120 KiB static dictionary + context-modeled canonical Huffman + 2nd-order context modeling | Exceptional text/web density (beats Zstd on HTML/JS/text), but slow decode (~425–500 MB/s) and very slow high-level encode. |
| **Oodle Kraken** | RAD Game Tools (Charles Bloom, Fabian Giesen) | Multi-mode LZ + SIMD/multi-stream tANS & Huffman + optimal parsing (proprietary) | **Pareto gold standard** in the ~24–30% ratio band: matches Zstd decode speed (~1.3–1.4 GB/s) while beating Zstd ratio by 3–4 percentage points. |

### Concrete Silesia Corpus Reference Benchmarks (Pareto Frontier Targets)
*Compiled from standard `lzbench` / TurboBench / Oodle / `libzxc.org` single-threaded Silesia (`silesia.tar`, ~202 MiB / 212 MB) evaluations.*

#### A. Standard x86_64 Reference Tier (Silesia Corpus, Single-Threaded)

| Tier | Codec & Level | Ratio (%) | Ratio (×) | Encode (MB/s) | Decode (MB/s) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Ultra-Fast** | `Density Chameleon` | ~55–60% | ~1.7–1.8× | ~900+ | ~900–2,000+ |
| **Ultra-Fast** | `LZ4` (default) | ~47.3% | ~2.11× | ~675–780 | ~3,850–4,970 |
| **Fast SIMD LZ** | `LZSSE8` | ~43–47% | ~2.1–2.3× | ~400–600 | ~2,500–5,000 |
| **Fast Hybrid** | `Lizard 10–20` | ~41–45% | ~2.2–2.4× | ~500–600 | ~2,000–3,000 |
| **Balanced Fast** | `Zstd --fast=1..4` | ~41–47% | ~2.14–2.44× | ~545–665 | ~1,850–2,050 |
| **Balanced** | `Zstd -1` | **34.5%** | **2.90×** | ~510–602 | ~1,363–1,850 |
| **Balanced** | `Brotli -1` | ~34.7–37.0% | ~2.70–2.88× | ~290–395 | ~425–430 |
| **Dense** | `Zstd -3` (default) | **31.2%** | **3.21×** | ~353 | ~1,262 |
| **Dense** | `Zstd -6` | **28.9%** | **3.46×** | ~137 | ~1,285 |
| **Dense** | `Zstd -12` | **27.3%** | **3.66×** | ~44 | ~1,333 |
| **Pareto Gold (Prop.)** | `Oodle Kraken 2 (VFast)` | **29.8%** | **3.36×** | ~208 | ~1,377 |
| **Pareto Gold (Prop.)** | `Oodle Kraken 3 (Fast)` | **28.2%** | **3.55×** | ~96 | ~1,413 |
| **Pareto Gold (Prop.)** | `Oodle Kraken 5 (Opt1)` | **24.8%** | **4.03×** | ~5.0 | ~1,272 |
| **Pareto Gold (Prop.)** | `Oodle Kraken 6 (Opt2)` | **23.9%** | **4.18×** | ~2.2 | ~1,313 |

#### B. Concrete Target Numbers to Beat
To push the open-source Pareto frontier beyond **LZ4**, **Zstd**, and **ZXC**, target these milestones on `silesia.tar` (single-threaded):
1. **LZ4-Ratio Tier (~47% / 2.1×):** Beat **>5 GB/s decode on x86_64** (>11 GB/s on Apple Silicon) with **>300–700 MB/s encode** (ZXC `-3` currently sets the decode bar here at 46.65% / 11 GB/s on M3).
2. **Zstd-1 / LZ4HC Tier (~33–35% / 2.9–3.0×):** Beat **>3–5 GB/s decode** (2–3× Zstd-1's ~1.4–2.0 GB/s) while keeping encode practical (>100–300 MB/s for general use, or <20 MB/s if strictly asymmetric WORM like ZXC `-7`).
3. **Zstd-3..12 / Kraken Tier (~25–30% / 3.3–4.0×):** Beat **>2.0–3.0 GB/s decode** (currently *no* open-source codec breaks 2 GB/s at <30% ratio on Silesia—Zstd sits at ~1.3 GB/s and ZXC bottoms out at ~33.1%). Combining **split streams + SIMD PivCo-Huffman (or PivCo-Huffman+ANS / PHA) + decoupled/batchable sequence representation + optional optimal parsing** is the clearest architectural path to breaking this frontier.

---

## Key Sources
- ZXC Repository & Whitepaper: `https://github.com/hellobertrand/zxc`
- ZXC Documentation & Benchmarks: `https://libzxc.org`
- PivCo-Huffman Paper (Marcin Żukowski, June 2026): `https://arxiv.org/abs/2606.05765`
- Zstandard Specification (RFC 8878): `https://www.rfc-editor.org/rfc/rfc8878`
- Zstandard Repository & Seekable Format: `https://github.com/facebook/zstd`
- Charles Bloom's Compression Blog (Kraken / Zstd / FSE / Huffman / Repeat Offsets): `https://cbloomrants.blogspot.com`
- `lzbench` Benchmarking Suite: `https://github.com/inikep/lzbench`
- `TurboBench` Pareto Benchmarking Suite: `https://github.com/powturbo/TurboBench`
- Lizard Codec: `https://github.com/inikep/lizard`
- LZSSE Codec: `https://github.com/ConorStokes/LZSSE`
- Density Codec: `https://github.com/g1mv/density` (formerly `centaurean/density`)
- Silesia Corpus: `http://sun.aei.polsl.pl/~sdeor/index.php?page=silesia`
