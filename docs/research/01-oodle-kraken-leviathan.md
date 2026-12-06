# Technical Research Report: Oodle Kraken, Leviathan, Mermaid, and Selkie

*(RAD Game Tools / Epic Games Tools — Charles Bloom & Fabian "ryg" Giesen)*

---

## Executive Summary & Comparative Benchmarks

The Oodle Data "Oceanic Bestiary" (Selkie, Mermaid, Kraken, Leviathan) is a family of lossless LZ77-derived codecs co-engineered by Charles Bloom and Fabian Giesen specifically to dominate the **compression-ratio vs. decompression-speed Pareto frontier** on modern superscalar CPUs (x86-64, ARM64, and console cores such as AMD Jaguar / Zen 2).

Representative single-threaded Win64 benchmarks on the **Silesia corpus** (Core i7-3770 baseline from RAD / `cbloomrants`; modern Zen 4 / Apple Silicon / Raptor Lake cores run ~1.5–2.5× faster):

| Codec | Silesia Ratio | Decode Speed (i7-3770 baseline) | Relative Positioning |
| :--- | :--- | :--- | :--- |
| **Oodle Selkie** | ~3.05 : 1 | ~2,929 MB/s | 1.5–2× faster than LZ4; beats LZ4 ratio; approaches `memcpy` |
| **Oodle Mermaid** | ~3.57 : 1 | ~2,022 MB/s | Beats `zlib` ratio at 7–12× `zlib` decode speed (~LZ4 speed) |
| **Oodle Kraken** | ~4.08 : 1 | ~1,000–1,043+ MB/s (1–2+ GB/s on modern CPUs) | Beats `zstd` ratio at higher decode throughput; PS5 hardware-accelerated |
| **Oodle Leviathan** | Highest (~LZMA-class) | ~65–70% of Kraken (~650–700+ MB/s baseline) | ~10× faster than LZMA, faster than `zlib`, with LZMA/Brotli-tier ratio |

---

## 1. Oodle Kraken Architecture

Kraken is Oodle's flagship general-purpose codec (default in Unreal Engine and implemented in dedicated hardware on the Sony PlayStation 5). Its performance comes from **decoupling entropy decoding from LZ match execution** and designing every substream for modern out-of-order CPU pipelines.

### 1.1 Chunk & Quantum Hierarchy (128 KiB / 256 KiB)
* **Block/Chunk Framing:** Input is partitioned into fixed-size **128 KiB** chunks (or **256 KiB** blocks internally split into 128 KiB sub-chunks/quanta sharing a history window; Unreal Engine `.pak` packaging commonly uses `-compressionblocksize=256KB`).
* **Cache Locality & Parallelism:** Bounding each quantum to 128 KiB ensures all intermediate decoded streams (`lit_stream`, `cmd_stream`, `offs_stream`, `len_stream`) stay resident in **L2 cache** (or console scratchpads) during the two-phase decode, while enabling independent multi-threaded block decompression without sequential file dependencies.
* **Unbounded Match Window:** Unlike small-window codecs (e.g., DEFLATE's 32 KiB window or LZ4's 64 KiB window), Kraken supports arbitrarily long-distance back-references across the active buffer/dictionary without sacrificing inner-loop speed.

### 1.2 Two-Phase Decoupled Stream Layout
Traditional bit-interleaved formats (like DEFLATE) tightly interleave literals, lengths, and offsets in a single serial bitstream, creating severe data dependencies and unpredictable branches. Kraken splits decoding into **two distinct phases**:
1. **Phase 1 — Bulk Entropy Decoding:** Each logical stream is stored as a separate byte-in/byte-out array and decoded in bulk into scratch buffers:
   * **`lit_stream`**: Literal bytes (raw or delta-coded).
   * **`cmd_stream`** (flag/packet stream): Control tokens encoding Literal Run Length (LRL), Match Length (ML), and whether the match uses a recent/repeat offset or a new offset.
   * **`offs_stream`**: Match offset values (for non-repeat matches).
   * **`len_stream`**: Excess/overflow lengths when LRL or ML exceeds the inline token range.
2. **Phase 2 — Branch-Minimized LZ Execution Loop:** Once all streams are decoded into flat byte/integer arrays, the LZ reconstruction loop runs at memory-bandwidth speed with **zero bit-IO inside the match-copy hot loop**, using wide unaligned/SIMD copies (e.g., 16-byte unconditional copies) to emit literals and matches.

### 1.3 Offset Coding & 3 Repeat Offsets
* **3 Repeat Offsets (Recent Offset Cache):** Like LZX and Zstd, Kraken maintains a 3-slot recent-offset history (`recent_offs[3]`). Because structured binary data (tables, structs, vertex buffers, instruction streams) repeatedly matches at the same stride, hitting a repeat offset avoids emitting an entry to `offs_stream` entirely.
* **High/Low Split & Modulo Coding:** For new offsets, Kraken supports splitting offset values into separate high/low byte or bitfield arrays (`offs_stream_hi` / `offs_stream_lo`, near vs. far offsets, and modulo-based decomposition) so that high and low components can be independently entropy-coded and unpacked without expensive variable-bit shifting in the LZ loop. Near offsets can toggle a split high/low representation (e.g., signaled via a flag such as `0xFFFF`), while far offsets pack counts across upper/lower bitfields with overflow extensions beyond thresholds like `0xC00000`.

### 1.4 `sub` (Delta) Literals vs. `raw` Literals
Per chunk/quantum, Kraken's encoder evaluates whether to code `lit_stream` in:
* **`raw` mode:** Literal bytes are emitted directly as absolute values (`0..255`).
* **`sub` (subtraction/delta) mode:** Each literal byte is encoded as `(literal - match_byte) mod 256`, where `match_byte` is the byte at the current position minus the most recent match offset (`dst[pos - last_offset]`).
  * *Why it matters:* In structured binary records (e.g., arrays of structs, pointers, audio/geometry deltas), mismatches immediately following a match are frequently "near misses." Subtracting the predicted byte collapses the byte distribution sharply toward `0`, dramatically improving Huffman compression at minimal decode cost (a single byte addition per literal, easily vectorized with SIMD).

### 1.5 Modular Entropy Coding Layer (3-Stream & 6-Stream Huffman, tANS, RLE, Multi-Array)
Kraken treats entropy coding as a **pluggable byte-in/byte-out pass** selectable per stream header:
* **Uncompressed / Passthrough:** Used when entropy coding does not pay for its decode time under the space-speed metric.
* **RLE (Run-Length Encoding):** Fast pre-pass/mode for sparse or long identical-byte runs.
* **Multi-Array / Recursive Mode:** Splits a stream into multiple sub-arrays with separate entropy tables to capture non-stationary distributions within a single 128 KiB quantum.
* **tANS (Tabled ANS):** Supported as an optional high-ratio mode (added alongside Leviathan), though used selectively because Kraken's multi-stream Huffman often matches or beats it in practical throughput-per-byte.
* **Multi-Stream Huffman (3-Stream & 6-Stream — the core workhorse):**
  * **11-bit maximum code length:** Caps lookup tables at `2048` entries (`2^11`), keeping the entire LUT resident in **L1 data cache** and guaranteeing that a 64-bit bit-buffer (refilled to 56–63 bits) can decode **up to 5 symbols per refill** without branches.
  * **3-Stream Layout:** Designed for AMD Jaguar (PS4/Xbox One) and 32-bit targets (low GPR pressure, 2-macro-op frontend). Interleaves forward and backward bitstreams.
  * **6-Stream Layout:** Designed for wide 64-bit out-of-order CPUs (Skylake, Zen, ARM64). Because 6 fully independent active streams would need ~18 state registers (exceeding x86-64's 15 usable GPRs and causing register spills), Oodle structures 6-stream as **two independent 3-stream groups** (front half and back half of the block) decoded concurrently into two output pointers. Narrower/32-bit CPUs can fall back to decoding the two halves sequentially with the 3-stream kernel.

### 1.6 Why Kraken Decodes at 1–2+ GB/s While Beating Zstd in Ratio
1. **Complete decoupling** eliminates bit-reading from the LZ copy loop and allows the Huffman phase to run as a tight, predictable, 6-stream ILP-saturated loop (~1.5–2.5 cycles/symbol on modern OoO cores).
2. **11-bit L1-resident Huffman + branchless refill** avoids the larger state-table footprint and narrower parallelism of single/dual-stream FSE/tANS when register pressure and cache misses dominate.
3. **`sub` literals + multi-array entropy splits + unbounded match window + space-speed optimal parsing** give Kraken higher compression ratios than Zstd on heterogeneous binary/game data, while the encoder explicitly skips slow coding modes whenever the byte savings don't justify the decode-cycle cost.

---

## 2. Oodle Leviathan Architecture

Introduced in Oodle 2.6.0 (2018), **Leviathan** is Kraken's "big brother": it targets LZMA/Brotli-class compression ratios while decoding **~10× faster than LZMA** and still faster than `zlib` (only ~33% slower to decode than Kraken).

### 2.1 Packet-Based / Multi-Mode LZ Structure vs. Kraken
* While Kraken uses a leaner decoupled stream layout optimized for maximum decode throughput, Leviathan expands the LZ token/packet representation and literal-modeling state machine to extract substantially more redundancy per chunk.
* Leviathan uses an expanded **8-mode / multi-mode LZ packet & literal architecture** where each chunk dynamically selects the best literal predictor and entropy modeling strategy, trading a modest amount of extra per-token decode work for a large jump in compression ratio.

### 2.2 7 Repeat Offsets
* Leviathan expands the recent-offset history cache from Kraken's **3 repeat offsets** to **7 repeat offsets**.
* In complex structured formats (interleaved struct arrays, multi-channel assets, executables, databases), matches frequently alternate across 4–7 distinct structural strides. A 7-slot repeat offset table captures these patterns cheaply without paying full offset bits.

### 2.3 Rich Literal Modeling Modes (`raw`, `sub`, `lam`, `o1`, masked/context-coded)
Beyond Kraken's binary `raw` vs. `sub` choice, Leviathan evaluates multiple literal-coding models per chunk:
* **`raw`**: Direct literal byte values.
* **`sub`**: Delta relative to the byte at `pos - last_offset`.
* **`lam` (Literal-After-Match) / `lom` modeling**: Models the first literal immediately following a match separately from subsequent literals, because the literal that *breaks* a match has a dramatically different statistical distribution (it is guaranteed not to equal the predicted match byte, and is often a small delta from it).
* **Context-Coded / Order-1 (`o1`) & Positional/Masked Delta Modes (e.g., `sub_and_3`, `sub_and_f`)**: Conditions literal entropy coding on low-order context (such as the previous byte `o1`, or low bits of the byte position/alignment modulo 4 or 16) to exploit aligned multi-byte fields (32-bit ints, floats, RGBA pixels, 16-byte vectors) without requiring a full slow bitwise arithmetic coder like LZMA's range coder.

### 2.4 Optimal Parsing & Space-Speed Lagrangian Optimization
* Like Kraken, Leviathan uses **optimal parsing** (treating the encoder as a compiler emitting bytecode for the decompressor VM).
* Rather than minimizing compressed size alone (`min(Size)`), Oodle's optimal parser minimizes an explicit **Lagrangian space-speed cost**:
  $$J = \text{Bytes} + \lambda \cdot \text{DecodeTime}$$
* Every choice—taking a short match vs. literals, updating a repeat offset, switching literal modes, or enabling tANS/multi-array entropy coding—is priced against $\lambda$. Leviathan's default "natural $\lambda$" prioritizes density more heavily than Kraken, while still pruning decisions that destroy decode speed for negligible byte savings.

### 2.5 Why Leviathan Dominates the Pareto Frontier vs. Zstd / Brotli / LZMA
* **vs. LZMA:** LZMA relies on bit-by-bit adaptive range coding with deep serial dependency chains, capping decode speed at ~50–100 MB/s. Leviathan achieves comparable ratios using **byte-oriented, parallelizable, decoupled entropy passes** + **7 repeat offsets** + **context/delta literal modes**, decoding ~10× faster.
* **vs. Brotli:** Brotli's static dictionary helps on web text/HTML, but on arbitrary binary/game data Leviathan's `sub`/`lam`/positional literal models, 7 repeat offsets, and multi-array entropy coding outperform Brotli in both ratio and decode speed.
* **vs. Zstd:** Zstd's single-mode literal stream (raw literals only, 3 repeat offsets, fixed FSE/Huffman framing) hits a ratio ceiling on structured binary data that Leviathan breaks through via delta/context literal modes and 7 repeat offsets.

---

## 3. Oodle Mermaid & Selkie (and Hydra)

Charles Bloom described **Mermaid** as a mythological hybrid with *"the head of a Zlib and the legs of an LZ4,"* and **Selkie** as one of the fastest mainstream decompressors in existence.

### 3.1 Two-Mode / Shared-Engine Family Design
* **Shared Engine:** Under the hood, **Selkie is structurally the same codec architecture as Mermaid**, configured with entropy coding completely disabled. Open-source decoders (`powzix/ooz`) confirm that Selkie streams decode through the same LZ framing path as Mermaid with uncompressed/raw stream overrides.
* **Byte-Aligned / Minimal Bit-IO:** Both codecs avoid bit-level parsing in the hot LZ loop, relying on byte-aligned tokens and unbounded match distances.
* **Two-Mode Adaptive Toggle (Mermaid vs. Selkie):**
  * **Selkie (Mode 0 / Uncompressed Streams):** Strips all entropy coding, leaving raw byte-aligned literal/command/offset streams. Decode speed reaches **~2.9+ GB/s** (1.5–2× faster than LZ4, approaching `memcpy` bandwidth) while still beating LZ4's ratio (~3.05:1 on Silesia).
  * **Mermaid (Adaptive Mode 0 / Mode 1):** Uses the space-speed Lagrangian cost ($Size + \lambda \cdot Time$) per chunk/sub-stream to selectively enable lightweight entropy coding (Huffman) only when the byte savings justify the CPU cycles, falling back to Selkie's uncompressed path otherwise. This achieves **~3.57:1** on Silesia (beating `zlib`) at **~2.0+ GB/s**.

### 3.2 Oodle Hydra (Meta-Codec)
* Introduced alongside Oodle 2.6.0, **Hydra** is a **per-block selector** that automatically chooses among **Leviathan, Kraken, Mermaid, and Selkie** for each chunk based on the user's requested space-speed tradeoff ($\lambda$).

---

## 4. Concrete Engineering Lessons from Charles Bloom & Fabian Giesen

### 4.1 Break Serial Dependency Chains in Entropy Decoding (Fabian Giesen)
* **The Critical-Path Wall:** A single-stream Huffman decode loop has a 6–7 cycle/symbol critical path.
* **Multi-Stream ILP:** Splitting into **3 streams** drops execution to ~2.3–2.8 cycles/byte; moving to **6 streams** (2 × 3-stream halves to stay within x86-64's 15 GPRs) saturates modern 4+ wide OoO cores.
* **Cap Huffman Code Length at 11 Bits:** 2048-entry table fits in L1d and decodes up to 5 symbols per 64-bit refill with zero branches.

### 4.2 Branchless Bit-Buffer Refill — "Variant 4" (Fabian Giesen & Charles Bloom)
```c
// Branchless LSB-first 64-bit refill (maintains 56..63 valid bits in bitbuf)
uint64_t next = read64LE(bitptr);
bitbuf   |= next << bitcount;
bitptr   += (63 - bitcount) >> 3;
bitcount |= 56;
```

### 4.3 Why Huffman Often Beats tANS / rANS in Practice (Fabian Giesen)
* Don't commit to a single entropy coder; make entropy coding a modular byte-in/byte-out pass (Huffman, tANS, RLE, raw, multi-array) and let the encoder pick per stream.

### 4.4 What Actually Makes an LZ Decoder Fast (Charles Bloom)
1. **Eliminate branches in the hot loop** (guard/pad buffers, hoist EOF checks).
2. **Flatten nested loops** (unconditional 8B/16B wildcopies into scratch slack).
3. **Avoid bit-IO and variable shifts in the LZ loop** (decouple Phase 1 entropy from Phase 2 LZ copy).
4. **Optimize for space-speed ($J = \text{Bytes} + \lambda \cdot \text{DecodeTime}$), not just space.**

---

## 5. Sources & Further Reading

* Fabian Giesen (*The ryg blog*): https://fgiesen.wordpress.com/2021/08/30/entropy-decoding-in-oodle-data-huffman-coding/ and https://fgiesen.wordpress.com/2021/11/04/entropy-decoding-in-oodle-data-x86-64-6-stream-huffman-decoders/
* Fabian Giesen — *Reading bits in far too many ways (Part 2)*: https://fgiesen.wordpress.com/2018/02/20/reading-bits-in-far-too-many-ways-part-2/
* Charles Bloom (*cbloom rants*): https://cbloomrants.blogspot.com/
* RAD Game Tools / Epic Games Oodle Data: https://www.radgametools.com/oodle.htm
* Clean-room reference decoder (`powzix/ooz`): https://github.com/powzix/ooz
