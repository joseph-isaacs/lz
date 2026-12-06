# GPU/SIMD-Parallel LZ Formats & Interleaved Multi-Stream LZ Decoding

---

## 1. Microsoft DirectStorage GDeflate (32-Stream Interleaved DEFLATE)

### 1.1 Exact Wire Format Architecture (`draft-uralsky-gdeflate-00`)
Specified by Yury Uralsky (NVIDIA) and adopted in Microsoft DirectStorage 1.1+ and NVIDIA RTX IO:
1. **Coarse-Grained 64 KiB Independent Tiles:** Self-contained pages enabling $O(1)$ random access and coarse parallelism across GPU CUs or CPU cores.
2. **32-Way Bit-Swizzled Substreams:** Distributes tokens (literals or `(length, distance)` + extra bits) across 32 independent substreams in groups of up to 32 consecutive codes.
3. **32-Bit Word Interleaving & 64-Bit Bit-Buffers:** Each lane holds 33–64 bits and refills 32-bit words from one linear interleaved stream in exact demand order during bulk-synchronous 32-lane decode rounds.
4. **DEFLATE64 Extensions:** Matches up to 65,538 bytes, distances up to 64 KiB.

### 1.2 Parallel Decoding Mechanics & Benchmarks
* **GPU Warp Execution (32 Threads = 32 Substreams):** Parallel Huffman decode → warp ballot + popcount for coalesced 32-bit word refill → intra-warp prefix sum for output offsets → 64 KiB shared-memory history window with cooperative RAW/overlap resolution.
* **Throughput:** `vkdeflate` hits **14.7 GB/s** on RX 6650 XT (Silesia); NVIDIA `nvCOMP`/RTX IO hits **10–70+ GB/s** GPU aggregate. Scalar CPU fallback runs hundreds of MB/s per core (slower than `libdeflate` due to 32-lane state management).
* **Ratio Penalty:** `< 0.2%` from 32-lane bit-swizzling; real cost is resetting window & Huffman trees every 64 KiB.

---

## 2. NVIDIA nvCOMP & Meta `dietGPU`

* **nvCOMP:** Batched 32–256 KiB chunks + warp-cooperative LZ4/GDeflate/Cascaded/ANS/Bitcomp/Zstd (Blackwell fixed-function HW DE up to **600 GB/s**).
* **Meta `dietGPU`:** Generalized GPU byte rANS (**250–410 GB/s** on A100) + FP tensor codec (**250–600 GB/s** on A100).
* **What Transfers to CPU SIMD:** Independent 64–256 KiB chunking (fits private L2), 2–6 interleaved entropy streams (not 32!), strict L1D table residency, cascaded RLE+Delta+BitPack.
* **What Does NOT Transfer:** 32-way fine-grained interleaving per CPU core (GPR spills + `VPGATHERDD` bottleneck) and per-token parallel LZ77 prefix-sum copies (STLF stalls).

---

## 3. CPU Interleaved Multi-Stream LZ Execution (2/4/8 Streams on 1 Core)

| Dimension | $N = 1$ | $N = 2$ (Dual) | $N = 4$ (Quad) | $N = 8$ (Octa) |
| :--- | :--- | :--- | :--- | :--- |
| **MLP on L2/L3 Far-Match Misses** | Poor (ROB stalls on 1 miss) | Good (hides L2 misses) | Strong (hides L3/DRAM) | Diminishing returns |
| **Register Pressure** | ~5–7 GPRs | ~10–12 GPRs (fits x86-64) | ~20–24 GPRs (fits ARM64 31 GPRs; spills x86-64) | Severe spilling |
| **Cache Footprint** | 1× window | 2× active streams | 4× history footprint | Cache/TLB thrashing |

**Key Engineering Takeaway:**
- **Sweet spot for interleaved LZ loops:** $N = 2$ on x86-64, $N = 4$ on ARM64 (with branchless wildcopy).
- **Zero-penalty alternative in decoupled codecs:** Because `offs[]` are pre-decoded in Phase 1, a **single** LZ loop can issue **software prefetches (`prefetch(dst - offs[off_idx + 8])`)** 8–16 sequences ahead — achieving the same L2/L3 far-match miss hiding with **zero** register multiplication, **zero** window splitting, and **zero** ratio penalty!

---

## Primary Sources & References
- Y. Uralsky, `draft-uralsky-gdeflate-00`: https://datatracker.ietf.org/doc/draft-uralsky-gdeflate/
- Microsoft DirectStorage: https://github.com/microsoft/DirectStorage
- NVIDIA nvCOMP: https://developer.nvidia.com/nvcomp
- Meta `dietGPU`: https://github.com/facebookresearch/dietgpu
- AMD Brotli-G: https://gpuopen.com/brotli-g/
- Conor Stokes, LZSSE: https://github.com/ConorStokes/LZSSE
- Fabian Giesen (`ryg_rans`): https://fgiesen.wordpress.com/
