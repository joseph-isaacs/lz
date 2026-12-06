# High-Speed LZ Decoding, SIMD Copy Loops, and Entropy Coding Backends

---

## 1. PIVCO Architecture & Kernel Analysis (`/Users/joeisaacs/git/spiraldb/pivco/`)

PIVCO (`pivco-huffman`, Żukowski 2026) replaces serial variable-length Huffman bitstreams with a **wavelet tree** over blocks of symbols (`0..=255` for bytes, `0..=149` for `Pow2-Bin` integers). Each internal node stores a bitmap routing symbols left (`0`) or right (`1`). Decoding is **bottom-up**: leaf/flat subtrees materialize directly and internal nodes merge their children using SIMD shuffles/expands driven by the node bitmaps—completely eliminating code-length data dependencies.

### 1.1 Execution Model & Memory Layout (`FORMAT.md`, `src/codec/plan.rs`)
- **Inside-Block Split**: Internal-root blocks split metadata (`hdr_len: u16` + `node_headers`, 4B-aligned) from `body` (bitmaps + flat-subtree codes, 4B-aligned).
- **Two-Phase Non-Recursive Decode** (`DecodeWorkspace`):
  1. `plan_block`: Pre-order stack walk over `node_headers` and `body`; reads raw bitmaps zero-copy from the wire, decodes sparse/rANS bitmaps into `bm_stack`, and emits flat `PlanOp` commands (`Fill`, `Flat`, `CstCst`, `CstVec`, `VecCst`, `VecVecLeft`, `VecVecRight`).
  2. `run_plan`: Executes `PlanOp`s in **reverse order** (bottom-up) over two L1-resident ping-pong buffers (`root_syms` and `scratch`, each `block_values + 64B MERGE_OVERREAD`). Larger children decode **in-place** into the tail of `out` (`out[k_other..]`) so writes never overtake reads. Worst-case workspace is `~13.5 KiB` at `4,096` rows (`IntTree`).

### 1.2 Exact SIMD Kernels by ISA

| Kernel | `x86_64` AVX-512 (`src/simd/x86_512.rs`) | `x86_64` AVX2 (`src/simd/x86.rs`) | `aarch64` NEON (`src/simd/neon.rs`) |
| --- | --- | --- | --- |
| **`merge_vec_vec`** (2-way) | **64B/step**: `VPEXPANDB` (`_mm512_maskz_expand_epi8(!m, lv)` + `_mm512_mask_expand_epi8(..., m, rv)`), zero LUTs, masked tail | **32B/step**: 2-table `PSHUFB`-complement + `OR` (`X86_MERGE_SHUF0` [256×16B] + `X86_MERGE_SHUF1` [256×8B]), 16B residue | **64B/step**: 1-iter software-pipelined `SABD` (`vabdq_s8`) 2-table (`G_MERGE_SHUF0/1`) + `vqtbl2q_u8` + SWAR prefix popcount (`vcnt_u8` × `0x0101...`), 16B/8B residue |
| **`merge_cst_side`** (leaf + vec) | **64B/step**: single `_mm512_mask_expand_epi8(cst, m, v)` | **32B/step**: same 2-table `PSHUFB`-complement + `OR` with broadcast constant | **64B/step**: `SABD` + `vqtbl2q_u8` with `cst_vec` |
| **`merge_cst_cst`** (2 leaves) | **64B/step**: `_mm512_mask_blend_epi8(m, l, r)` (1 blend + 1 store) | **32B/step**: table-free `pshufb` bit-spread + `vpcmpeqb` + `vpblendvb` | **16B/step**: table-free `vqtbl1q_u8` bit-spread + `vshlq_u8` + `vqtbl1q_u8(c2s)` |
| **Flat Subtree Unpack** (`d = 2..8`) | **64 codes/step** (`d=2..6`): `VPERMB` spread → `VPMULTISHIFTQB` → `VPERMB` LUT. **`d=7`**: 2-table `VPERMI2B`. **`d=8`**: `memcpy` or `map_bytes_lut_avx512` (2× `VPERMI2B` + blend) | **`d=2`**: 16/step (`vpsrlvd` + `pshufb`). **`d=4`**: 64/step (`pshufb` nibble LUT + `vpunpck`). **`d=3,5,6`**: 16/step (`pshufb` + `vpmullw` bit-align + 1/2/4× `pshufb`). **`d=7`**: scalar | **`d=2`**: 64/step (`vqtbl1q` + `vst4q`). **`d=3..6`**: 8–16/step pair-gather (`vqtbl1q`/`vqtbl2q`/`vqtbl4q`). **`d=7`**: scalar |
| **32-Lane Byte-rANS Decode** (`src/bitmap_rans.rs`) | **16 lanes/step** (`decode_byte_rans_avx512`): `vpgatherdd` into 2048×`u32` packed LUT (`sym \| bias<<8 \| freq<<19`), `vpmulld`, `vpcmpud`, `vpexpandd` renorm refill | **None** (falls back to 8-lane unrolled scalar loop) | **None** (falls back to 8-lane unrolled scalar loop) |
| **Popcount** | **64B/step**: `VPOPCNTQ` (`avx512vpopcntdq`) | **32B/step**: 4-way unrolled scalar `_popcnt64` | **64B/step**: `vcntq_u8` + `vpaddlq_u8` + `vaddlvq_u16` (safe up to 524,280 bits) |
| **Encoder Partition / Hist** | `VPCOMPRESSB` 64B/step (skips leaf sides); Aptroot GFNI+BITALG+`VPTERNLOGD` positional histogram (`>= 16 KiB`) | `COMPRESS_LEFT/RIGHT_TAB` + `pshufb`; 4-stripe scalar hist | `COMPRESS_LEFT/RIGHT_TAB` + `vtbl`; 4-stripe scalar hist |

#### `Pow2-Bin` Raw-Bits Reconstruction (`src/int/simd/x86_512.rs`, `src/int/simd/x86_256.rs`)
`Pow2-Bin` maps any `u64` bijectively to `sym in 0..150` (`0..32` exact with `0` extra bits; `32..150` bucketed with `ebits = (sym - 24) >> 1` in `4..=62` trailing bits).
- **1-Pass AVX-512 (`decode_pow2_values_bytes`, `max_ebits <= 15`)**: Processes **64 symbols/step** directly into caller's `dst` via `map_out` with **no intermediate `u64` buffer**.
- **2-Pass AVX-512 Narrow (`max_ebits <= 25`)**: **16 lanes/step** in 32-bit lanes into a 256-entry L1 `u64` staging chunk.
- **2-Pass AVX-512 Wide (`max_ebits <= 57`)**: **8 lanes/step** in 64-bit lanes.
- **2-Pass AVX2 (`max_ebits <= 57`)**: **4 lanes/step** using `_mm256_mask_i64gather_epi64` (`vpgatherqq`).
- **NEON**: **No SIMD `Pow2-Bin` kernel yet** (falls back to scalar `read_raw_bits_fast` / `WideBitReader`).

### 1.3 Block-Size Constraints & Overhead Profile
- **Block Sizes**:
  - Byte codec: `1..=32,768` bytes (`DEFAULT_BYTE_BLOCK_SIZE = 16,384` on macOS/aarch64, `32,768` elsewhere; `segment_blocks = 4` = 128 KiB tree segments with 128B switching margin).
  - Integer codec: `block_shift` in `10..=13` (`1,024..=8,192` elements, default `4,096`).
- **`MAX_CODE_LEN = 11`**: Caps wavelet-tree depth at 11, bounding `DecodeWorkspace` bitmap arena and worst-case `O(depth)` point-access latency.
- **Static Bernoulli 32-Lane Byte-rANS (`src/bitmap_rans.rs`)**:
  - Fixed state overhead: `BM_RANS_STATE_BYTES = 128` bytes (`[u32; 32]`).
  - Minimum bitmap size: `BM_RANS_MIN_BYTES = 144` bytes → requires **`len >= 1,152` symbols** at that node.
  - Skew & speed gates: Only triggers when minority bit density `<= 34%` and saves >= 6% depth-weighted bits. Ultra-sparse bitmaps (`<= 1/64`) use `u16` position lists instead.
  - **No AVX2/NEON rANS SIMD decode**: On AVX2 or Apple Silicon, `PHA` mode falls back to scalar 8-lane rANS for compressed bitmaps.

---

## 2. Entropy Coding Backend Comparison for LZ Streams

| Property | PIVCO Bytes / IntTree (`PH` / `PHA`) | 4/6/8-Stream Huffman (Zstd Huff0 / Kraken) | Interleaved FSE / tANS (Zstd 2/4-stream) | 8/16/32-Lane SIMD rANS (`ryg_rans` / `r32x16`) |
| --- | --- | --- | --- | --- |
| **Decode Mechanism** | Bottom-up wavelet-tree SIMD merge (`VPEXPANDB` / `PSHUFB` / `vqtbl2q`) + flat unpack | Parallel scalar bit-buffers (`4` in Zstd, `6` in Kraken) + 11-bit (`2 KiB`) direct LUT | Interleaved state transitions (`2–4` states) + `2–4 KiB` state LUT | Vectorized `state = freq * (state >> M) + bias` + masked SIMD renorm |
| **x86 AVX2 Throughput** | `PH`: ~2.5–5+ GB/s; `PHA`: slower if rANS fires (scalar) | **~1.8–3.2 GB/s** (6-stream Kraken ~2.5–3.5 GB/s) | **~0.8–1.6 GB/s** | **~1.2–2.2 GB/s** (8/16-lane AVX2) |
| **x86 AVX-512 Throughput** | **`PH`: ~6–12+ GB/s**; **`PHA`: ~4–8 GB/s**; `Pow2-Bin` 1-pass: ~15+ GB/s | ~2.5–3.5 GB/s (GPR/ALU bound) | ~1.0–1.8 GB/s | **~3.0–5.5 GB/s** (`r32x16_avx512`) |
| **ARM64 NEON Throughput** | **`PH`: ~3–6 GB/s** (64B `SABD`+`vqtbl2q`); `PHA`: slower (scalar rANS) | **~2.0–3.5 GB/s** (Apple M-series wide OoO loves 6-stream) | **~1.0–2.0 GB/s** | **~1.0–2.0 GB/s** (no NEON gather) |
| **Compression Ratio** | `PH`: Huffman (`>= 1.0` b/sym); `PHA`: breaks `1.0` b/sym floor (`>= 1,152` syms) | Huffman (`>= 1.0` b/sym floor, `MAX_BITS = 11`) | **Near-Shannon** (fractional bits/sym) | **Near-Shannon** (fractional bits/sym) |
| **Min Stream Overhead** | Per-node `node_headers` + **144B min** for rANS (`128B` states) | **Very low** (6–12B stream lens + 20–130B weights) | **Very low** (2–8B states + 15–80B table) | **High** (`4B × lanes`: 32–128B states) |
| **Best LZ Role** | **Literals** (16–32 KiB blocks) & **command/integer streams** (`Pow2-Bin`) | **Literals** (`< 32 KiB`, ARM64/AVX2) | **Sequence codes** where `< 1.0` b/sym matters | **Large skewed streams** (`>= 16–32 KiB`) on AVX-512 |

---

## 3. High-Speed LZ Copy Loops & SIMD Tricks

### 3.1 Decoupled L1-Tiled Sequence Execution
1. Batch-decode literals upfront via PIVCO or 6-stream Huffman.
2. Pre-decode `N` sequences (`N = 256..1,024`, 4–16 KiB in L1d) into compact AoS/SoA arrays.
3. Run a tight LZ copy loop with zero entropy/bitstream state in registers, and optionally prefetch `dst - seq[i+k].offset` for far matches.

### 3.2 Wildcopy (16B / 32B Unaligned Loads & Stores with Slack)
- Guarantee `32B` writable slack at the end of the output buffer (or stop the fast loop at `dst_end - 32`).
- Unconditionally copy 16B for literals and matches (>80–90% of runs are `<= 16B`); only branch into a 32B overflow loop when `len > 16`.

### 3.3 Fast Overlapping Copy (`offset < 16`)
- **SIMD Shuffle-Table Expansion (`pshufb` on x86 / `vqtbl1q_u8` on NEON)**:
  - Load 16B from `dst - offset`, shuffle with `SHUF_TABLE[offset]` (`j -> j % offset`, 256B LUT) in 1 cycle with zero STLF stalls.
  - For `match_len > 16`, use a precomputed `ROTATE_SHUF[offset]` to rotate the 16B register by `16 % offset` on each 16B store — zero loads, pure register-to-memory stores!
- **RLE Fast Path (`offset == 1`)**: Broadcast `dst[-1]` (`vpbroadcastb` / `vdupq_n_u8`) + 32B/64B stores.
- **Forbidding `offset < 16`**: Eliminates the overlap branch completely at ~0.5–2% ratio cost (more on RLE/periodic data), though `pshufb`/`vqtbl1q_u8` keeps full ratio with almost zero speed penalty when `offset < 16` is predicted false.

### 3.4 Branchless Literal + Match Execution
- **LZSSE**: Fixed-step 16B literal + 16B match with zero branches in the inner loop (4–8+ GB/s).
- **Kraken / Zstd**: Predictable fast-path (`<= 16B`, `offset >= 16`) + cold overflow; **branchless repcode cache** stored in a 128-bit vector `[rep0, rep1, rep2, new_off]` updated via a single `pshufb`/`vpermilps` shuffle or `cmov` chain.
