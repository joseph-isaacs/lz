# State-of-the-Art LZ77 Match Finding, Optimal Parsing, and Fast-Decode Ratio Tricks

---

## 1. Match Finders Across Speed Tiers

An LZ77 match finder maps the current input position `pos` to one or more prior positions `m < pos` sharing a prefix of at least `minMatch` bytes (typically 3–4 bytes). Choice of data structure dominates encoder throughput and memory footprint while having **zero** effect on decoder speed.

| Tier | Match Finder | Lookup Cost | Memory | Ratio | Representative Codecs |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ultra-Fast** | 1-probe direct hash | $O(1)$ (1 cache line) | $4 \cdot 2^H$ B | Lowest | LZ4, Snappy, Zstd `fast` |
| **Fast** | Dual-hash (`dfast`) / 2-way & 4-way associative hash | $O(1)$ (1–2 cache lines) | $4 \cdot W \cdot 2^H$ B | Low–Med | Zstd `dfast`, Oodle Selkie/Mermaid, hardware/SIMD LZ |
| **Mid-Fast (SIMD)** | Tag-filtered row hash (16-way / 32-way) | $O(1)$ SIMD compare + `tzcnt` | Row table + 1-byte tags | Med–High | Zstd `row` (`lazy`/`lazy2`, levels 5–12) |
| **Medium** | Hash chains (HC) | $O(D)$ pointer chases (depth $D$) | $4 \cdot (2^H + W)$ B | Med–High | zlib/DEFLATE, LZ4HC, Zstd `hc` |
| **High** | Binary tree (BT) | $O(\log W)$ avg, $O(D)$ capped | $4 \cdot (2^H + 2W)$ B | High | LZMA (`BT4`), Zstd `btlazy2`/`btopt`/`btultra` |
| **Max / Offline** | Suffix Array (`divsufsort` / `SA-IS`) + LCP | $O(N)$ build, $O(1)$–$O(\log N)$ query | $\approx 5N$–$9N$ B | Highest | Offline/ultra archivers, Kanzi, Brotli/LZ optimal research |
| **Long-Range** | Rolling-hash LRM / Zstd LDM | $O(1)$ rolling update + bucket probe | Configurable ($2^{\text{hashLog}}$) | Massive on >32 MiB repeats | Zstd `--long` (LDM), `rzip`/`lrzip`, Oodle LRM |

### Key Algorithmic Details & Tradeoffs

1. **1-Probe Direct Hash & Dual-Hash (`dfast`)**
   - Hashes 4 bytes (e.g., multiplicative Fibonacci hash `(read32(p) * 2654435761U) >> (32 - H)`) to a single slot; collisions blindly overwrite the older entry.
   - **Dual-hash (`ZSTD_dfast`)** maintains two tables: a short-prefix table (4–5B) for nearby matches and a long-prefix table (7–8B) for distant high-value matches, catching long matches that short-hash collisions would evict without paying chain-walk latency.

2. **2-Way / 4-Way Associative Hash Tables & SIMD Tag-Filtered Row Hash**
   - Borrowing from CPU set-associative caches, each bucket stores $k \in \{2, 4\}$ recent positions contiguously in a single cache line. Avoids pointer chasing and random memory accesses of hash chains.
   - **Zstd Row Hash (`ZSTD_row`, 16-way / 32-way)**: Splits the hash into a *row index* and a small *tag* (e.g., 1 byte). A bucket holds 16 or 32 tags contiguously (16–32 bytes) paired with a parallel array of 32-bit positions. On lookup, a single SSE2/AVX2/NEON vector compare (`_mm_cmpeq_epi8` + `_mm_movemask_epi8` + `tzcnt`) filters all 16–32 candidates in ~3 cycles, touching the input buffer only for tag hits. This delivers a dramatic speedup over hash chains at levels 5–12 with equal or better ratio.

3. **Hash Chains (HC)**
   - A `head[hash]` array points to the most recent occurrence; `chain[pos & (W-1)]` stores the previous occurrence with the same hash.
   - **Tradeoff**: Simple and compact ($4W$ bytes for chain), but each step is a dependent random cache miss and repetitive inputs (e.g., runs of zeros) degenerate into $O(D)$ wasted comparisons unless RLE/repeat-skipping is added.

4. **Binary-Tree Match Finders (`BT` / `btopt` / `LZMA BT4`)**
   - Each hash bucket roots a binary search tree of suffixes ordered lexicographically; inserting `pos` simultaneously finds the longest matches (by tracking the left/right bounding suffixes and maintaining `lenL` / `lenR` common-prefix lower bounds) and re-roots the tree at `pos` (splay-like recency bias).
   - **Why it beats HC for optimal parsing**: Every node visited *strictly increases* the matched prefix length on either the left or right bound, naturally yielding a Pareto-optimal list of `(length, smallest_offset)` pairs for every length up to the maximum—exactly what an optimal parser needs—without stalling on long repetitive runs.
   - **Cost**: $2\times$ the window array memory of HC (`left`/`right` pointers = $8W$ bytes), and *every* byte position (even inside chosen matches, up to a skip threshold) must be inserted to keep the tree dense.

5. **Suffix Arrays (`libdivsufsort` / `SA-IS`)**
   - `libdivsufsort` (Yuta Mori) and `SA-IS` (Nong et al.) construct the full Suffix Array `SA[0..N)` in $O(N)$ / practical fastest time using $\sim 5N$ bytes.
   - Combined with the Inverse Suffix Array (`ISA`) and Longest Common Prefix (`LCP`) array, finding the longest/closest prior match at `pos` reduces to scanning outward from `ISA[pos]` in `SA` (or using a precomputed Prev/Next Smaller Value stack).
   - **Tradeoff**: Unbounded window and exact global match discovery, but requires full-block/full-file buffering and high RAM ($\ge 5N$–$9N$ bytes), making it unsuitable for streaming or low-memory encoders.

6. **Long-Range Matchers (LRM / Zstd LDM)**
   - Standard LZ windows (1–32 MiB) fit L2/L3 caches and hash tables well, but miss cross-file duplicates in tarballs, VM images, or databases separated by 100 MiB–2 GiB.
   - **Zstd LDM (`--long`)**: Runs a lightweight rolling hash (updating in $O(1)$ per byte) over a sparse window up to 2 GiB (`windowLog <= 31`), indexing only sequences whose rolling hash matches a sparsity mask (or storing into a bucketed hash table controlled by `ldmBucketSizeLog` and `ldmMinMatch`, default 32–64B). LDM emits long-distance raw matches as a pre-pass / side channel into the primary parser (`lazy2`/`btopt`), achieving `rzip`-like deduplication at near-standard Zstd speeds.

---

## 2. Parsing Strategies

Given candidate matches at each position, the parser selects the sequence of literals and `(offset, length)` matches to minimize total encoded bits.

### Hierarchy of Parsers

1. **Greedy Parsing**
   - Always emits the longest (or best local heuristic) match at `pos` and jumps to `pos + len`.
   - Fast, $O(1)$ decisions, but loses 1–5%+ ratio because a match at `pos` often shadows a much longer or cheaper-offset match starting at `pos + 1`.

2. **Lazy & Lazy2 Parsing**
   - **`lazy` (1-step lookahead)**: After finding match $M_0$ at `pos`, probes `pos + 1` for $M_1$. If $M_1$ is better (e.g., $\text{len}(M_1) > \text{len}(M_0) + \Delta_{\text{offset}}$), emits 1 literal at `pos` and adopts $M_1$.
   - **`lazy2` (2-step / extended lookahead, e.g., Zstd `lazy2`/`btlazy2`)**: Continues deferring up to 2 steps (`pos + 2`) with cost-weighted thresholds comparing literal + new-match cost against current match. Captures ~60–75% of the gap between greedy and optimal parsing at a fraction of the CPU cost.

3. **Flexible Parsing (FP)**
   - Formalized by Matias & Sahinalp: instead of only looking at `pos + 1`, evaluates *all* positions $q \in [\text{pos}+1, \text{pos}+\text{len}(M_0)]$ and picks the truncation point $q$ that maximizes $q + \text{len}(M_q)$ (maximizing 2-step reach).
   - Under uniform codeword costs, Flexible Parsing is provably near-optimal and bridges lazy heuristics and full DP without requiring an entropy cost table.

4. **Optimal Parsing: Backward DP vs. Forward DP**
   - Models the input block as a DAG where vertices are positions (or `(pos, state)` tuples) and edges are literals or matches weighted by their exact fractional bit cost $-\log_2 P(\text{symbol})$.
   - **Backward DP (Classical Storer–Szymanski)**:
     - Iterates `pos` from $N-1$ down to $0$: `cost[pos] = min(lit_cost + cost[pos+1], min_m(match_cost(m) + cost[pos + m.len]))`.
     - **Pros**: Clean, exact, single pass when costs are **state-independent** (e.g., pure DEFLATE / Zopfli without repeat offsets).
     - **Cons**: Breaks down when edge costs depend on **forward state**—specifically repeat-offset caches (`rep0..rep2`), literal-after-match states, or adaptive symbol frequencies—because the optimal suffix from `pos + m.len` depends on which `rep` state was carried *into* `pos + m.len`.
   - **Forward DP (Zstd `btopt`/`btultra`, LZMA, Oodle Kraken/Leviathan)**:
     - Sweeps forward from `cur = 0` to `lastPos`, relaxing outgoing edges `priceTable[cur + mlen]` whenever `priceTable[cur] + edgeCost < priceTable[cur + mlen]`, and propagating the winning `rep[0..2]` state forward into `priceTable[cur + mlen]`.
     - **Zstd `btopt` / `btultra` (`lib/compress/zstd_opt.c`)**:
       - Operates over bounded lookahead chunks (`ZSTD_OPT_NUM`, up to 4096 positions) to keep `priceTable` (`ZSTD_optimal_t`) in L1/L2 cache with zero heap allocation.
       - Prices literals, literal-lengths, match-lengths, and offset codes in fixed-point fractional bits (`BITCOST_MULTIPLIER = 256`, 8 fractional bits).
       - `btultra` / `btultra2` additionally evaluates literal runs and longer repcode chains more exhaustively.
     - **Charles Bloom's State-Space Forward Parse (Kraken / Leviathan)**:
       - Formalizes nodes as `(Pos, State)` where `State` includes the repeat-offset queue (and/or last-offset for sub-literals).
       - Full `(Pos, State)` expansion is combinatorially huge; practical encoders either keep a small $K$-best arrival list per position (beam/multi-arrival DP, e.g., $K = 2\text{–}8$ distinct `rep0` states) or use hash-table arrivals / A* ("ice tendril" forward reach + backward relaxation) while pruning branching factors to the top 4–16 Pareto matches per position—retaining ~99% of theoretical optimal gain.

5. **Iterative Cost-Model Refinement**
   - **The Chicken-and-Egg Problem**: Optimal parsing needs accurate symbol bit costs $-\log_2 P(s)$, but the true symbol frequencies $P(s)$ are only known *after* parsing the block.
   - **Approaches**:
     1. **Multi-Pass Iterative Re-Estimation (Zopfli, Brotli Q10–11, Oodle Kraken/Leviathan Optimal)**:
        - Pass 1: Run a fast greedy/lazy parse (or initial heuristic cost model) to gather baseline symbol histograms.
        - Pass $k = 2 \dots M$: Compute exact entropy costs (Huffman lengths or $-\log_2 P$ for ANS) from Pass $k-1$'s output, re-run DP optimal parse, and iterate until convergence (typically 2–3 passes in Oodle/Brotli; 15+ in Zopfli, with optional cost-model damping/blending to avoid oscillation).
     2. **Online Adaptive Stats (Zstd `btopt` / `btultra`)**:
        - Maintains `optState_t` running histograms (`litFreq`, `litLengthFreq`, `matchLengthFreq`, `offCodeFreq`) across the block, updating and periodically downscaling (`ZSTD_FREQ_DIV`) after each parsed chunk. Avoids a full second pass over the entire block while tracking local entropy shifts.

---

## 3. High-Leverage Ratio Tricks That Stay Fast on Decode

The defining insight of modern codecs (Zstd, Oodle Kraken/Leviathan, BitKnit) is shifting complexity to the **encoder** while keeping the **decoder** branch-light, byte/word-oriented, and decoupled into batch passes.

### A. Repeat Offset Caches (3-Slot vs. 7-Slot, MTF/LRU, & Offset-0 / Literal-After-Match Rules)

- **Why it works**: Structured data (structs, tables, arrays of records, aligned prose/HTML) reuses the exact same stride/distance repeatedly. Encoding a repeat index takes ~1–3 bits vs. 12–24 bits for a raw offset.
- **3-Slot vs. 4-Slot vs. 7-Slot**:
  - **3-slot MTF/LRU** (Zstd, Oodle Kraken, LZX): Fits in 3 registers (`rep1, rep2, rep3`). Captures the vast majority of repeat-offset wins with minimal branch/update overhead and a compact offset alphabet.
  - **4-slot** (LZMA): Adds a 4th slot; good for general binary, slightly heavier register/update pressure.
  - **7-slot** (Oodle BitKnit / Leviathan structured modes): Keeps 7 recent offsets. On heavily structured binary assets (game vertex/animation graphs, interleaved C structs with multiple active field strides), 7 slots yields a noticeable ratio boost over 3 slots with only a small indexed-load/rotate decode cost.
- **Offset-0 / Literal-After-Match Rule (Eliminating Redundant Codespace)**:
  - A match immediately following another match (`Literals_Length == 0`) can *never* usefully reuse `rep1` (if it did, the previous match would simply have been longer!).
  - **Zstd (RFC 8878 §3.1.1.5)** exploits this wasted codespace cleanly:
    - When `Literals_Length > 0`: `offset_value 1, 2, 3` $\rightarrow$ `rep1, rep2, rep3`.
    - When `Literals_Length == 0`: shifted by 1! `offset_value 1` $\rightarrow$ `rep2`, `2` $\rightarrow$ `rep3`, and **`3` $\rightarrow$ `rep1 - 1`** (with a guard `if (newOffset == 0) newOffset = 1`).
    - This gives `rep1 - 1` (common in off-by-one / delta-aligned tables) a cheap repeat code for free, at the cost of a single branchless/predicted check on `ll == 0`.
  - **LZMA / Leviathan** similarly distinguish *after-match* vs. *after-literal* states (e.g., LZMA's 1-byte `shortRep0` match when `rep0` matches a single byte after a literal).

### B. Sub-Literals / Delta-Literals (`lit - match_byte` vs. `lit ^ match_byte`)

- **Mechanism (Oodle Kraken Mode 0, Leviathan, BitKnit)**:
  - Whenever a literal byte is emitted at `pos`, the decoder already has `last_offset` (`rep0`) in a register. Instead of coding raw `out[pos]`, the encoder codes:
    $$\text{delta} = (\text{out}[\text{pos}] - \text{out}[\text{pos} - \text{rep0}]) \bmod 256$$
  - Decoder reconstructs:
    $$\text{out}[\text{pos}] = (\text{lit\_stream}[i] + \text{out}[\text{pos} - \text{rep0}]) \bmod 256$$
- **Why Subtraction (`-`) Beats XOR (`^`)**:
  - For numeric data (integers, floats, vertex coordinates, audio PCM, pointers/offsets, counters), small numerical differences produce deltas tightly clustered around `0` (`0x00, 0x01, 0xFF, 0x02, 0xFE`), whereas XOR scatters carries across bit positions (e.g., `0x7F ^ 0x80 = 0xFF` vs `0x80 - 0x7F = 0x01`).
  - Even on text/binaries, near-miss matches (e.g., a struct where 1–2 bytes differ by $\pm 1$ or a small constant) collapse to near-zero deltas, massively sharpening the literal entropy distribution.
- **Fast Decode**:
  - Because `rep0` is constant across an entire literal run of length `L`, the decoder can execute `out[p..p+L] = lit[i..i+L] + out[p-rep0 .. p-rep0+L]` using **SIMD `paddb`** (8/16/32 bytes per instruction, when `rep0 >= vector_width`) or a tiny scalar loop.
  - Blocks carry a 1-bit mode flag (raw literals vs. sub-literals), so incompressible/uncorrelated blocks pay zero overhead.
- **Context-Split Sub-Literal Streams (Leviathan)**:
  - Leviathan further allows splitting literals into multiple independent entropy-coded substreams (e.g., indexed by `pos & 3` or high bits of the previous byte) that are batch-decoded in Phase 1, capturing 2-byte/4-byte struct-field alignment without per-byte adaptive arithmetic coding.

### C. Offset Representation: Pow2-Bin + Extra Bits vs. Kraken High/Low Modulo Split

1. **Pow2-Bin / Log-Bucket + Variable Extra Bits (DEFLATE, LZMA, Zstd)**
   - **Zstd**: Entropy-codes `offCode = floor(log2(offset_value))` via FSE, then reads `offCode` raw extra bits directly from the interleaved bitstream:
     $$\text{offset\_value} = (1 \ll C) + \text{readNBits}(C)$$
   - **Tradeoff**: Very compact and bit-exact (near-optimal for Zipf/power-law offset distributions), but interleaves variable-width bit extraction (`readNBits(C)`) with FSE state updates in the hot sequence loop.

2. **Kraken's Decoupled High/Low (Modulo) Split**
   - **Architecture**: Kraken decouples entropy decoding (Phase 1) from LZ execution (Phase 2). Offsets are split into:
     - An entropy-coded **high/bucket** component (`offs_stream`, decoded in bulk via multi-stream Huffman/tANS).
     - A raw **low/remainder** component (`off_bits` / fixed-width low bits or modulo remainder) extracted from a separate bit/byte stream.
   - **Why it's faster to decode**:
     - Avoids interleaving entropy bit-reads with variable extra-bit reads in the same dependency chain.
     - Allows fixed-width or SIMD-friendly masking/table-lookup reconstruction during Phase 2, keeping the inner LZ copy loop heavily unrolled and branch-minimal (achieving 1.5–3+ GB/s decode on modern CPUs).
   - **Ratio bonus**: For structured files with non-power-of-two record strides (e.g., 12-byte or 24-byte vertices), a modulo-based or finer-grained high/low split aligns bucket boundaries better than coarse $2^k$ bins, reducing extra-bit entropy waste.

### D. Match Length & Literal Length Coding: Separate Streams vs. Packed Token Byte vs. `is_match` Bitmap

| Layout | Mechanism | Decode Speed | Ratio | Used By |
| :--- | :--- | :--- | :--- | :--- |
| **Packed Token Byte + Inline Overflow** | 1 byte packs `[LL:4 \| ML:4]`; value `15` triggers 255-chain overflow bytes inline. | Fastest (no entropy decode, 1 byte load/seq) | Lowest (byte-aligned, no entropy coding) | LZ4 |
| **Decoupled Packed Command Byte + Separate Overflow/Payload Streams** | Phase 1 entropy-decodes `cmd_stream` (e.g., packed `LRL`/`ML`/`rep` fields), `lit_stream`, `offs_stream`, `len_stream` into scratch buffers; Phase 2 executes tight copy loop. | Very Fast (batch entropy decode + branch-light Phase 2; 1.5–3 GB/s) | Very High (joint `LRL×ML×rep` correlation captured in 1 entropy symbol!) | Oodle Kraken / Mermaid / Leviathan |
| **Separate Entropy Streams per Field** | Independent FSE tables for `LL`, `ML`, `OF` interleaved in one backward bitstream + separate Huffman/raw literal stream. | Fast (~0.8–1.5 GB/s; 3 FSE state transitions + extra bits per sequence) | High (granular per-field tables, clean RFC spec) | Zstd (RFC 8878) |
| **`is_match` Bitmap / Control Bitmask** | Separate bitvector (`1` = match, `0` = literal) decoupled from literal/match payloads. | Very Fast for SIMD/branchless dispatch (process 32–64 flags via `tzcnt`/`popcnt` or AVX2) | Lower than packed tokens unless bitmap is entropy-coded (wastes ~1 bit per literal if raw) | Specialized SIMD/GPU LZ codecs, LZSS variants |

**Key Takeaway on Joint vs. Separate Coding**:
Packing small `LRL` (e.g., 0–3), small `ML` (e.g., 2–15), and `rep` flag (0–3) into a single **joint command byte** (`cmd_stream`, as in Kraken/Leviathan) and entropy-coding that single byte stream has a **double advantage**:
1. **Ratio**: Automatically captures joint correlations (e.g., `LRL=0` strongly correlates with `rep` matches; short `ML` correlates with small offsets) without needing context-adaptive arithmetic coding.
2. **Decode Speed**: Requires only **one** entropy decode per sequence (and in Phase 1, batch-decoded with 3–6 interleaved Huffman/tANS streams for ILP), rather than 3 separate FSE decodes per sequence.

---

## Sources

1. **Zstandard Format Specification (RFC 8878)** — Sequences, FSE + Extra Bits, Repeat Offsets & `Literals_Length == 0` rule (§3.1.1.5): https://www.rfc-editor.org/rfc/rfc8878
2. **Zstandard Source & Optimal Parser (`zstd_opt.c`, `ZSTD_row`, LDM):** https://github.com/facebook/zstd
3. **Charles Bloom (*cbloom rants*)** — *On LZ Optimal Parsing*, Forward/Backward DP, `(Pos, State)` graph & "Ice Tendril", Oodle Kraken & Leviathan: https://cbloomrants.blogspot.com/
4. **Fabian "ryg" Giesen (*The ryg blog*)** — Oodle Kraken, Mermaid, Selkie, BitKnit: https://fgiesen.wordpress.com/
5. **RAD Game Tools / Epic Games Oodle Documentation:** https://www.radgametools.com/oodlekraken.htm
6. **Clean-Room Oodle Decoders (`ooz`):** https://github.com/powzix/ooz
7. **Yuta Mori — `libdivsufsort`:** https://github.com/y-256/libdivsufsort
8. **Google Zopfli:** https://github.com/google/zopfli
9. **Google Brotli:** https://github.com/google/brotli
10. **Matias & Sahinalp (1999)** — *On the Optimality of Parsing in Dynamic Dictionary Based Data Compression*
