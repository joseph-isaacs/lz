# Research Report: Small-Block Random Access in LZ Compression & Two-Mode Codec Architecture

---

## 1. Small-Block Random Access (4 KiB – 64 KiB Independent Blocks)

### 1.1 Why Naive Small Blocks Destroy LZ Compression Ratio

Splitting a stream into independent small blocks (4 KiB, 16 KiB, 32 KiB, 64 KiB) hits three compounding compression penalties:

1. **Cold Sliding Window (Truncated LZ77 History):**
   - Standard LZ77 relies on a sliding history window (typically 128 KiB–8 MiB+ in Zstd/Kraken). In an independent 4 KiB block, the maximum back-reference distance is capped at 4,095 bytes; the first ~1–2 KiB have almost no history at all.
   - Repetitions that span across block boundaries (common in logs, JSON, columnar tables, executables, and game assets) are completely invisible to naive independent blocks.
2. **Repeated Entropy Table & Framing Tax:**
   - Every independent Zstd-style block must serialize its own framing and statistical models before emitting payload bytes:
     - **Block header:** 3–4 bytes.
     - **Literals section header:** 2–5 bytes.
     - **Huffman tree weights:** tens to ~250+ bytes (even when FSE-compressed).
     - **FSE distribution tables (LL, ML, OF):** ~50–500+ bytes total for normalized probability distributions.
   - Combined, a single block's metadata + entropy table tax is typically **100–600+ bytes**.
3. **Coarse Probability Estimation:**
   - Entropy coders (Huffman, FSE/tANS) need sufficient symbol counts to estimate accurate symbol frequencies without overfitting or quantization loss. A 4 KiB block often contains only a few hundred LZ sequences, forcing coarse FSE table normalization or fallback to raw/default tables.

#### Concrete Block-Size Tradeoff Matrix (Zstd-class LZ+Entropy Codec)

| Block Size | Typical Header + Entropy Table Tax | Metadata Overhead % | Raw Compression Ratio (No Dict) | Random-Access Read Amplification |
| :--- | :--- | :--- | :--- | :--- |
| **4 KiB** | ~100–500 B | **2.5% – 12.5%+** | **Severe degradation** (often 1.0×–1.1× on small structured payloads; can expand) | Lowest (1 OS page) |
| **16 KiB** | ~150–600 B | **1.0% – 3.7%** | **Moderate degradation** (noticeable loss vs. streaming) | Very low |
| **32 KiB** | ~175–700 B | **0.5% – 2.1%** | **Moderate-to-Good** (matches DEFLATE's 32 KiB window) | Low |
| **64 KiB** | ~200–800 B | **0.3% – 1.2%** | **Good** (sweet spot for standalone blocks; BGZF max block size) | Moderate |

*Reference point from BGZF (64 KiB independent DEFLATE blocks):* File size grows only **1%–4%** on short-record genomic data (BAM/VCF), but **10%–20%** on text/XML with long-range repetition compared to monolithic Gzip.

---

### 1.2 Proven Solutions for Small-Block Random Access

#### A. Shared Chunk / Frame-Level Uncompressed Dictionaries
Instead of starting every 4–64 KiB block with an empty window, a **shared static dictionary** is attached at the archive, chunk, or superblock level and pre-loaded as a prefix buffer before each block is decoded:
- **Zstd Dictionary Mode (`zstd --train` / `ZSTD_compress_usingDict`):**
  - Pre-trains a dictionary (typically 32 KiB–112 KiB) containing both raw prefix history *and* pre-computed Huffman/FSE entropy tables.
  - **Concrete impact:** On 4 KiB–16 KiB structured payloads (JSON, logs, DB pages in RocksDB/ScyllaDB/RavenDB), dictionary compression delivers **2×–5× better compression ratios** (100%–400%+ space savings) compared to dictionary-less small blocks, often achieving **2.5×–6×** total ratio on 4–16 KiB records.
  - Because blocks only depend on the immutable shared dictionary (not on each other), **random access and parallel decode remain $O(1)$**.
- **Oodle Shared Dictionary (`OodleNetwork` / preloaded LZ dictionary contexts):**
  - Oodle supports external trained dictionaries for small packets/blocks and preloaded dictionary contexts across independent quantums (`seekChunkLen`).
- **Columnar / Chunk-Level Dictionaries (Parquet, Vortex, BtrBlocks):**
  - **Parquet** applies dictionary encoding + page-level Zstd/Snappy inside rigid Row Groups / Column Chunks / Pages, which penalizes point lookups due to page header traversal and full-page decompression.
  - **Vortex** (LF AI & Data) splits columns into fine-grained, dynamically encoded **chunks** with cascading pluggable encodings (dictionary, RLE, delta, bit-packing) and zero-copy Arrow layouts, achieving orders-of-magnitude faster random access on object storage while matching or beating Parquet+Zstd ratios.
  - **Self-contained Per-Superblock Dictionary Pattern (for general-purpose LZ):** Group $K$ small blocks (e.g., 16 × 16 KiB = 256 KiB or 64 × 4 KiB = 256 KiB) into a **Superblock**. Extract or train a compact shared dictionary (e.g., 16–64 KiB, compressed once in the superblock header) and compress all $K$ blocks independently against it. This requires **zero out-of-band dictionary management** while recovering cross-block LZ matches.

#### B. Shared Entropy Tables Across Blocks (Treeless Blocks & PivCo-Huffman)
Even with a shared LZ dictionary, re-emitting Huffman/FSE tables every 4–16 KiB wastes 1–10% of the bitstream:
- **Zstd Treeless / `Repeat_Mode` (RFC 8878):** Allows subsequent blocks to reuse the previous block's Huffman/FSE tables. However, in standard Zstd this creates a *sequential* dependency chain across blocks, breaking random access unless tables are hoisted into a shared frame/superblock header or dictionary.
- **Hoisted Superblock Entropy Tables (Segment-Shared Trees):** Store one set of entropy tables (literals + sequence tables) in the superblock/segment header, shared read-only by all $K$ independent blocks within that segment.
  - Example: 400 bytes of entropy tables amortized across 16 × 16 KiB blocks = **0.15% overhead** instead of 2.4%.
  - Blocks can optionally flag a local override if a single block's distribution diverges sharply.
- **PivCo-Huffman (Marcin Żukowski, 2026; arXiv:2606.05765):**
  - Replaces sequential bit-by-bit Huffman decoding with a **wavelet-tree-inspired block layout** using per-node partition bitmaps processed by SIMD primitives (AVX-512 / ARM NEON), plus flat-subtree fast paths (`flat_dN_unpack` / `scatter_flat_D`) for equal-length code subtrees.
  - **Throughput:** **4–24 GB/s** single-core decode throughput (far faster than Huff0 and Oodle Huffman).
  - **PivCo-Huffman + ANS (PHA):** Selectively applies ANS/FSE only to highly skewed partition bitmaps, approaching full tANS compression ratios while keeping SIMD-parallel block throughput.
  - Sharing the PivCo tree topology / segment trees across multiple small blocks in a superblock eliminates per-block tree-header overhead and makes 4–16 KiB random-access decoding memory-bandwidth bound.

#### C. Seek Tables & Frame Indexes
To jump directly to block $i$ without scanning from byte 0:
- **Zstd Seekable Format (`zstd_seekable_compression_format.md`):**
  - Appends a seek table inside a standard Zstd skippable frame (`0x184D2A5E`) at EOF.
  - **Fixed overhead:** **17 bytes** (8 B skippable header + 9 B footer: 4 B `Number_Of_Frames` + 1 B `Seek_Table_Descriptor` + 4 B magic `0x8F92EAB1`).
  - **Per-frame overhead:** **8 bytes** (`Compressed_Size` + `Decompressed_Size`), or **12 bytes** with per-frame 32-bit checksum.
  - At 16 KiB blocks, 8 B/frame is **0.05%** index overhead; at 4 KiB blocks, **0.20%**.
  - *Optimization for fixed-size blocks:* If uncompressed block size is fixed (e.g., 16 KiB) and stored once in the header, each seek entry only needs `Compressed_Size` (2–4 bytes, or prefix-summed 32-bit offsets), cutting index overhead in half (**2–4 B/block**).
- **BGZF (Blocked GNU Zip Format):**
  - Strictly caps blocks at **64 KiB** (compressed & uncompressed).
  - Uses **64-bit virtual offsets**: `virtual_offset = (compressed_file_offset << 16) | uncompressed_block_offset`. External indexes (Tabix, `.bai`) store virtual offsets so a lookup does a single `pread()` of $\le 64$ KiB and jumps straight to the record.
- **Parquet / Vortex:**
  - Footer-stored chunk/page offset arrays enable single-RTT range requests on cloud object stores (S3/GCS).

#### D. Depth-1 Dictionary LZ (No Chained Back-References)
- **The Problem:** Classical LZ77 allows matches to reference earlier matches, forming an arbitrary-depth dependency DAG. Resolving a random byte inside a block requires decoding from the start of the block.
- **Depth-1 / Flat Dictionary LZ:** Back-references are restricted to point **only into an uncompressed, immutable dictionary** (or literal anchor buffer), never into previously decoded match outputs (dependency depth $\le 1$).
  - Related theoretical models: **LZ-End** (Kreft & Navarro) and **LZSE** (LZ Start-End), which bound reference chains to enable $O(\log n)$ or $O(1)$ random access.
- **Architectural Tradeoffs:**
  - **Pros:** Sub-block random access (decode any byte range without decoding the preceding part of the block), trivial branchless SIMD gather/memcpy execution, zero overlap hazards (`offset < length` RLE/overlapping copy edge cases disappear for dictionary matches).
  - **Cons:** Loses intra-block self-referential matches and long overlapping repetitions (e.g., periodic binary/text runs), incurring a noticeable ratio penalty on repetitive streams unless paired with a small local RLE/window or used specifically for tiny (e.g., 512 B–4 KiB) records.
  - **Practical takeaway:** For **4–64 KiB block-level random access**, full intra-block LZ77 *plus* Depth-1 references into a shared superblock dictionary is usually strictly superior to pure Depth-1 LZ: you still get full $O(1)$ block-level random access and parallel decode, while keeping full LZ77 match density inside each block.

---

## 2. Designing a Clean Two-Mode LZ Codec (Beating Zstd Overall + Fast Small-Block Random Access)

### 2.1 Mode Architecture: Shared Container + Dual Inner Decoders

A single monolithic decoder trying to support both ultra-fast 4–64 KiB SIMD random access *and* Kraken/Leviathan-grade high-ratio decoding ends up compromising both (extra branches in the hot loop, register pressure, bloated state). The cleanest architecture is a **shared framing/container layer** dispatching to **two clean, specialized block codecs (Mode A and Mode B)**:

```text
┌──────────────────────────────────────────────────────────────────────┐
│                   Shared Container / Frame Layer                     │
│  • Magic + Version + Flags (Mode A / Mode B / Hybrid per-superblock) │
│  • Superblock Table / Seek Index (fixed-size or variable-size)       │
│  • Optional Shared Dictionary (per-file or per-superblock)           │
│  • Optional Checksums (xxHash3 / CRC32C)                             │
└───────────────────┬────────────────────────────────┬─────────────────┘
                    │                                │
                    ▼                                ▼
┌────────────────────────────────────┐ ┌────────────────────────────────────┐
│  Mode A: Fast / Random-Access      │ │  Mode B: High-Ratio (Kraken/Lev.)  │
│  • Block size: 4 / 16 / 32 / 64 KiB│ │  • Quantum/Chunk: 128–256 KiB      │
│  • Grouped into 256 KiB–1 MiB      │ │    (sliding window up to 8–64 MiB  │
│    Superblocks w/ shared dict +    │ │     in streaming, or reset per     │
│    shared entropy tables           │ │     seekChunkLen for parallel dec) │
│  • Entropy: PivCo-Huffman (SIMD)   │ │  • Entropy: Multi-stream tANS/FSE  │
│    or 4/8-stream Huff0 / byte-     │ │    + Huffman + RLE/Raw per stream  │
│    aligned fast LZ (Selkie/Mermaid)│ │  • LZ Engine:                      │
│  • LZ Engine: 3–4 rep offsets,     │ │    - 7 repeat offsets (Leviathan)  │
│    no sub-literals, branchless     │ │    - Sub-literals / LAMs           │
│    wild-copy match loop            │ │      (`lit - ptr[-lastOffset]`)    │
│  • Target: >2–4 GB/s decode,       │ │      with adaptive text/binary     │
│    O(1) 4–64 KiB random access,    │ │      mode switch                 │
│    beats Zstd-fast / LZ4 / BGZF    │ │    - `lrl0-rep0` exclusion shift   │
│                                    │ │    - Optimal / Viterbi trellis     │
│                                    │ │      parser w/ length reductions   │
│                                    │ │  • Target: Beats Zstd -19/-22 in   │
│                                    │ │    ratio AND decodes 1.5–3× faster │
└────────────────────────────────────┘ └────────────────────────────────────┘
```

#### Why Mode B Beats Zstd Overall (Lessons from Oodle Kraken & Leviathan)
Charles Bloom's post-mortems comparing Oodle (Kraken/Leviathan) against Zstd highlight exact levers that push past Zstd's Pareto frontier:
1. **7 Repeat Offsets (vs. Zstd's 3):** Expanding the repeat-offset LRU cache from 3 to 7 slots (as in BitKnit/Leviathan) adds minimal decode cost while delivering strong ratio gains on structured binary data, records, and tables with multiple recurring strides. Must pair with **`lrl0-rep0` exclusion** (when literal run length `lrl == 0`, `rep0` cannot legally repeat; shifting/excluding it prevents wasting entropy probability mass).
2. **Sub-Literals / Literals-After-Match (LAMs):** Encoding literals as deltas relative to the byte at the previous match offset (`lit - dst[-lastOffset]`) acts as an automatic stride-and-delta filter for binary arrays, structs, and pixel/numeric buffers. Crucially, as Bloom documented, sub-literals *hurt* on plain text—so the block/quantum header must support **adaptive literal modes** (Raw literals vs. Sub-literals vs. Multi-context/o1 literals selected per chunk by the encoder).
3. **Separated Streams + Multi-Way Interleaved Entropy:** Splitting literals, match lengths, literal lengths, offsets, and flag/packet bytes into separate streams (like Kraken/Zstd) and decoding them with 4-way or 8-way interleaved Huffman/tANS (or PivCo-Huffman for literals) breaks serial dependency chains, enabling **>1.0–1.5 GB/s** decode on Kraken-class streams and **2–3× zlib speed (~10× LZMA speed)** on Leviathan-class streams.
4. **Optimal Trellis Parsing with Match-Length Reductions:** Zstd occasionally edges out Kraken on text when Kraken's parser misses fine-grained match-length reductions (shortening a match by 1–3 bytes to set up a better `rep0` or literal run) and small-alphabet tANS tuning. Including length reductions and rep-ahead search in Mode B's optimal parser closes the text gap while dominating binary/structured corpora.

#### Shared Decoder vs. Dual-Mode Decoder Tradeoffs

| Dimension | Single Unified (Shared) Decoder | Dual-Mode Decoder (Shared Container + Mode A / Mode B) |
| :--- | :--- | :--- |
| **Hot-Loop Speed** | Slower: branches for sub-literals, 3 vs. 7 rep offsets, and dict-vs-window checks pollute the fast path. | **Optimal:** Mode A is a tight, branchless SIMD kernel; Mode B has full expressiveness without slowing Mode A. |
| **Random-Access Latency** | Often forced into larger chunks (128–256 KiB) to amortize complex tables. | **Optimal:** Mode A natively targets 4–64 KiB blocks with hoisted superblock tables/dicts. |
| **Binary / I-Cache Footprint** | Smaller (~15–30 KiB code). | Slightly larger (~40–70 KiB total), but only the active mode's loop sits in L1 I-cache during decode. |
| **Maintenance & Fuzzing** | Simpler single spec, but tricky interactions between fast/high-ratio flags. | Clean separation of concerns; Mode A and Mode B can share entropy primitives (e.g., tANS/PivCo/Huff0) and container/seek-table logic while keeping inner LZ state machines orthogonal. |
| **Hybrid Per-Chunk Selection** | N/A | Container can even allow **per-superblock mode selection** (e.g., Mode A for hot random-access regions, Mode B for cold archival chunks). |

---

### 2.2 Parallelism: Block-Level Multithreading on Encode & Decode

A major practical weakness of standard Zstd multithreading (`ZSTD_c_nbWorkers`) is **asymmetric parallelism**:
- **Zstd Encode (`nbWorkers >= 1` + `overlapLog` 0–9):** Splits input into jobs and reloads a trailing prefix (`overlapLog = 9` reloads the full window) from the previous job to preserve compression ratio.
- **Zstd Decode:** Because `overlapLog > 1` creates cross-job history dependencies inside a single frame, **standard Zstd decompression is single-threaded**. Achieving parallel decode requires emitting completely independent frames (`pzstd` / seekable Zstd), which breaks history continuity and hurts ratio.

#### Recommended Parallelism Architecture for the Two-Mode Codec

1. **Mode A (Small-Block Superblock Parallelism):**
   - **Unit of parallelism:** Individual 4–64 KiB blocks (for fine-grained fan-out / random reads) or 256 KiB–1 MiB Superblocks (for bulk throughput).
   - **Encode:** Thread pool takes each Superblock → extracts/trains shared dictionary + shared entropy tables (or reuses a global trained dict) → encodes all $K$ blocks in parallel.
   - **Decode:** Thread pool reads Superblock header once (decompresses shared dict + loads shared entropy tables into read-only memory) → decodes all $K$ blocks in parallel with zero inter-block dependencies. Scales linearly across cores to **10–50+ GB/s**.

2. **Mode B (Oodle-Style `seekChunkLen` Quantum Parallelism):**
   - **Unit of parallelism:** Independent **Seek Chunks** (default **256 KiB** or **512 KiB–1 MiB**, power-of-two aligned, matching Oodle's `seekChunkLen >= 256 KiB` rule), internally subdivided into 128 KiB quantums.
   - **Encode & Decode:** Every Seek Chunk resets its LZ window (or optionally anchors to a read-only shared dictionary), enabling **symmetric multithreaded encode AND decode**.
   - **Optional Streaming Mode (Max Ratio):** For pure archival workloads where single-threaded decode is acceptable, Mode B can allow cross-chunk sliding windows (up to 8–64 MiB) with `overlapLog`-style parallel encode.

---

## 3. Summary Recommendations

1. **Never use naive standalone 4–16 KiB blocks** without shared metadata: 100–600 B of per-block table/header overhead + a cold window costs 2.5%–12.5%+ in metadata alone and collapses LZ ratios.
2. **Adopt the "Superblock + Shared Context" pattern for Mode A:** Group 4–64 KiB independent blocks into 256 KiB–1 MiB superblocks that hoist a **shared dictionary** and **shared entropy tables** (e.g., PivCo-Huffman / multi-stream Huff0) into the superblock header, indexed by a compact fixed-stride seek table (2–8 B/block). Keep full intra-block LZ77 + Depth-1 references into the shared dictionary.
3. **Use a Shared Container + Dual Inner Decoders (Mode A + Mode B):**
   - **Mode A** delivers $O(1)$ 4–64 KiB random access, linear multi-core decode, and 2–4+ GB/s single-core throughput.
   - **Mode B** beats Zstd overall via **7 repeat offsets + `lrl0-rep0` exclusion**, **adaptive sub-literals (LAMs)**, **multi-stream interleaved tANS/Huffman**, **optimal trellis parsing with length reductions**, and **256 KiB+ independent Seek Chunks** for symmetric parallel encode/decode.

---

## Sources & References

- **RFC 8878 — Zstandard Compression and the `application/zstd` Media Type:** https://www.rfc-editor.org/rfc/rfc8878
- **Zstandard Official Repository & Dictionary Benchmarks (Meta/Facebook):** https://github.com/facebook/zstd
- **Zstandard Seekable Format Specification:** https://github.com/facebook/zstd/blob/dev/contrib/seekable_format/zstd_seekable_compression_format.md
- **PivCo-Huffman Paper (Marcin Żukowski, 2026):** https://arxiv.org/abs/2606.05765
- **PivCo-Huffman Implementation & Block-Size / SIMD Kernel Docs:** https://github.com/MarcinZukowski/pivco-huffman
- **RAD Game Tools — Oodle Data Compression (Kraken, Leviathan, Mermaid, Selkie):** https://www.radgametools.com/oodlecompressors.htm
- **Charles Bloom (`cbloom rants`) — LZ-Sub, Repeat Offsets, Optimal Parsing & Zstd vs. Kraken/Leviathan Analyses:** https://cbloomrants.blogspot.com/
- **BGZF (Blocked GNU Zip Format) Specification (SAMtools / HTSlib):** https://samtools.github.io/hts-specs/SAMv1.pdf
- **Vortex Columnar File Format (LF AI & Data):** https://vortex.dev/
- **RocksDB Dictionary Compression for Small Blocks:** https://rocksdb.org/blog/
- **LZ-End: Parsing for Fast Random Access (Kreft & Navarro):** https://arxiv.org/abs/1106.3029
