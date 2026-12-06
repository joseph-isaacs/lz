# LZPC Empirical Learnings, Dead-Ends, and Ratio/Speed Roadmap (Rounds 0–20 + Hyper + Compact)

This document captures hard-won empirical lessons from 20+ optimization rounds and 6 Codex safety/fairness audits of `lzpc` (`src/lzpc.rs`) on Apple M3 Max (ARM64 NEON), benchmarked single-threaded with reusable contexts against **Zstd 1.6.0** and **ZXC 1.0.3** across 16 real-world files (`--quick` 1 MiB/file cap = 12.42 MiB; `--full` untruncated = 71.43 MiB).

---

## 1. The LZPC Multi-Tier Codec Family

No single preset can dominate every point on the `(Encode, Decode, Ratio)` Pareto frontier. LZPC provides a unified container (`LZPD`) with specialized codecs for distinct workloads:

| Preset | Wire Mode / Flags | Target Niche | `--quick` Size | `--full` Size | `--quick` Enc/Dec (GMean) | `--full` Enc/Dec (GMean) |
|---|---|---|---:|---:|---:|---:|
| **`Hyper`** | `0x06` zero-copy raw SPL (`off8`/`off16`) + `0x03`/`0x00` | ZXC-class decode, faster enc than `zxc -1` | 43.2% | 46.0% | **1,558 / 10,298** | **1,252 / 7,134** |
| **`Turbo`** | `0x04` direct zero-copy LE `u16` + PIVCO-PH `tok`/`lits` | Fastest entropy-coded tier (beats `zstd -1` enc + 2× dec) | 36.6% | 39.5% | 1,143 / 5,990 | 977 / 4,253 |
| **`Fast`** | `0x01` NEON `vzip` / `0x05` rep+far + PIVCO-PH | Zstd-1 competitor (matches `zxc -6` size at 34× faster enc) | 32.0% | 33.7% | 820 / 5,363 | 724 / 3,778 |
| **`Compact`** | `0x05`/`0x01` + 2 MiB `hash4`-chain + lazy2 + PIVCO-PH | Beats `zstd -1` / targets `zstd -3` size at ~1.5–1.9× `zstd -3` dec | 29.6% | 30.4% | 75 / 4,781 | 56 / 3,270 |
| **`Balanced`** | `MODE_KRAKEN` (FastOpt + PIVCO) | Beats `zstd -3` (−6.2% full) & `zxc -7` (−11.1% full) | 27.5% | 28.0% | 70 / 2,081 | 65 / 1,684 |
| **`Dense`** | `MODE_KRAKEN` (Dense + PIVCO) | Archival high-ratio tier | < 26.5% | < 27.0% | — | — |
| *Planned: `Seekable`* | 4–64 KiB Superblocks + hoisted dict/PIVCO trees | $O(1)$ random-access analytics / columnar storage | — | — | — | — |

---

## 2. High-Leverage Wins (What Actually Moved the Needle)

1. **Zero-copy raw stream borrowing (`decode_stream_borrow_or_into`)**:
   - When a stream's `mode == 0` (raw), borrow directly from the compressed payload instead of copying into scratch. Cut `PivDec` by **2–3×** on `mozilla`, `sao`, and `dickens`.
2. **Direct zero-copy raw LE `(offset - 1) as u16` (`flag 0x04`)**:
   - Storing `offset - 1` makes `offset == 0` mathematically impossible and eliminates all post-64 KiB offset bounds checks. Skipping `off_hi` PIVCO and `vzip` boosted `Turbo` encode +7% and cut decode overhead.
3. **SWAR 8-nibble escape check + `Result<(), &'static str>` (`flag 0x06`, `Hyper`)**:
   - `(t4 & (t4 >> 1) & (t4 >> 2) & (t4 >> 3) & 0x1111_1111) == 0` checks all 8 nibbles of 4 packed tokens in 4 ALU ops.
   - Changing the hot executor return type from `Result<(), String>` to `Result<(), &'static str>` removed 24-byte `String` drop glue and register spills inside the 4× loop, pushing `Hyper` to **10.9 GB/s GMean Dec** and **1.73 GB/s GMean Enc** (faster encode than `zxc -1` at 5.74 MB smaller full-corpus size).
4. **Unrolled 4-way batched L1D hash parsers (32 KiB / 64 KiB) with epoch invalidation**:
   - Apple M3 Max's 8-wide OoO core overlaps 4 parallel hash-table loads (`r0..r3`), cutting `dickens` parse time ~17% with zero per-frame `ht.fill(0)`.
5. **Keeping unstructured chunks off `u32` offset unpack**:
   - NEON `vzip1q_u8`/`vzip2q_u8` (`flag 0x01`) takes **0.005 ms/MiB**, whereas `unpack_aligned_offsets_u32` (`flag 0x05`) takes **0.05–0.08 ms/MiB**. Gating `Fast` with `rep0_probe_hits >= 8` and `ml >= 32` boosted `dickens` decode +8.3% (`2,360 → 2,668 MiB/s`).
6. **Minimum match length aligned to sequence header cost**:
   - Requiring `ml >= 5` in `Hyper-SPL` (3-byte sequence) eliminates 1-byte-saving 4-byte matches, cutting sequence count and speeding up both encode and decode.

---

## 3. Proven Dead-Ends (Do Not Repeat)

| Attempt | Why It Failed | Measured Impact |
|---|---|---|
| Rust `read_unaligned::<[u8; 32]>()` / `write_unaligned` | Compiles to stack spills / 4× scalar copies + 32B STLF stalls on ARM64; use explicit NEON `vld1q_u8`/`vst1q_u8` 16B copies instead | Crashed `Hyper` decode **10.4 → 6.3 GB/s** |
| `#[cold] #[inline(never)]` on `off < 32` | 15–30% of real matches have `off` in `16..31`; function-call + spill overhead hurts hot loops. Only outline `off < 16` | Regressed `Hyper` decode **3.39× → 2.96×** vs `zstd -1` |
| 4-token SWAR requiring `ll < 7` | Only 0.65% hit rate on `sao`; constant bailouts | Regressed decode **6.4 → 5.4 GB/s** |
| Bitpacked log-bucket offsets | Unpack took `0.12–0.16 ms/MiB` on `dickens` for only ~90 KB savings | Regressed decode **6.9 → 5.2 GB/s** |
| PIVCO on `off_lo` | Uniform low byte has ~7.98 bits/byte entropy; saved only 6 KB across 13 MiB | Cost **~500 MiB/s** decode |
| `copy_nonoverlapping` for `ll >= 15` | Emits libc `memcpy` calls on `sao`, stalling pipeline; use `wildcopy_16` when `>= ll + 32` slack | Doubled `sao` `LzExec` (`0.168 → 0.370 ms`) |
| Aggressive `Fast` miss acceleration on `sao` | Pushed `lits > 63/64`, triggering `flag 0x02` PIVCO-only raw block (`0.35 ms/MiB` decode) | Tanked `sao` decode **2,469 → 1,928 MiB/s** |
| `Hyper-PAK` 32-bit sequences vs `Hyper-SPL` 24-bit | Extra +1 byte/seq increased L1/L2 bandwidth + compressed size (+81 KB) without beating SWAR SPL | `Hyper-SPL` beat `Hyper-PAK` on enc, dec, and size |
| `ByteOptions::pha()` on 32 KiB LZPC streams | rANS header overhead on 32 KiB blocks outweighed gain; `ByteOptions::ph()` was strictly smaller AND faster | +7 KB larger and slower decode on `Compact` |
| Ungated `flag 0x07` `sub`-literals (64 B threshold) | Fired on marginal chunks with scalar 1× sub-decode loop; must gate `sub`-literals to ≥ 6.25% literal savings | Dropped `Compact` decode `1.84× → 1.43×` until gated |

### Latest Additions (`Compact` NEON 16-Way Row Hash + `flag 0x07` `sub`-Literals)
- **NEON 16-way tag-filtered row hash** (`COMPACT_ROW_BITS = 13`, 648 KiB L2-resident, 6 NEON ops via `vceqq_u8` + `vaddv_u8`): replaced the 8.25 MiB hash4-chain (13× less scratch memory), boosted `Compact` Agg encode **+49%** (`49 → 75 MiB/s`) and decode to **1.84× `zstd -3`**.
- **Adaptive `sub`-literals (`flag 0x07`)**: uses NEON `vaddq_u8` (`copy_sub_literals_simd`) gated at ≥ 6.25% literal-stream savings so structured binary chunks benefit without slowing down text decode.

---

## 4. Why Ratio Still Has Headroom & Next Breakthroughs to Drive All Sizes Down

1. **3-Slot Repeat Offsets (`rep0, rep1, rep2`) in `flag 0x05`**:
   - Currently `flag 0x05` only reserves `REP0_HI = 254` (1 repeat slot). Reserving `252/253/254` for `rep0/rep1/rep2` with MTF rotation costs **zero extra decode latency** in `unpack_aligned_offsets_u32` and **zero extra wire overhead**, while saving **2–4% total size** across structured text, JSON, XML, HTML, URLs, and binaries. This directly drives `Compact` below `zstd -3` and `Fast` closer to `zstd -1`.
2. **SIMD 16-Way Tag-Filtered Row Hash (`ZSTD_row` style) for `Compact` & `Fast`**:
   - `Compact`'s `hash4` chain in an 8 MiB `prev` ring stalls on L2/L3 cache misses (`~56–75 MiB/s` encode). A 16-way row hash packs 16 × 1-byte tags into a single NEON `uint8x16_t` (`vceqq_u8` + `vaddvq_u8` / movemask), checking 16 candidates in **1 cache line**, enabling **300–450 MiB/s encode** at equal or better ratio.
3. **Adaptive `sub`-Literals (Oodle Kraken / Leviathan)**:
   - Storing `(lit[i] - dst[pos - rep0]) & 0xFF` on binary/numeric chunks (`sao`, `mozilla`, `mr`, `csv`) and reconstructing with NEON `vaddq_u8` collapses literal entropy on binary data by **10–25%** with minimal decode cost.
4. **PIVCO-PH on `ll_ex`/`ml_ex` or Joint Packed Command Byte (`cmd_stream`)**:
   - Replacing `(ll4, ml4)` + separate `off_hi` with a joint `(ll, ml, rep)` command byte (as in `kraken_lz.rs`) captures strong `ll × ml × rep` correlation and halves the number of PIVCO streams to decode.
5. **Fast `Balanced` Decode**:
   - Bringing `execute_lz_u32` + zero-copy raw borrowing + NEON `vqtbl1q_u8` into `kraken_lz.rs` can lift `Balanced` decode from ~2.1 GB/s toward **3.5–4.5 GB/s** at **27.5–28.0%** ratio (beating `zstd -3` in both size and decode speed).

---

## 5. Codex Safety & Fairness Audit Checklist (Audits #1–#6)

Every future optimization round must preserve these invariants verified across 6 Codex audits:
- **No Stacked Borrows pointer invalidation**: Never hold `dst.as_mut_ptr()` across `&mut dst[..]` slice writes; reacquire `dst.as_mut_ptr()` at each executor call.
- **No 32-bit arithmetic wrap**: Cap `read_varlen` at `CHUNK_SIZE`, use `.checked_add` on all wire header sums, and compare `ll > rem` via subtraction instead of `pos + ll > end`.
- **Match helper preconditions**: Only call `wildcopy_16` when `>= ll + 32` slack exists on both source and destination; keep `MAX_FRAME_LEN <= (u32::MAX / 2) - 64`.
- **Strict malformed-frame rejection**: Reject trailing bytes in frames, `ll_ex`/`ml_ex`/`extras`, `off_lo`/`far_offs`, unexpected `FAR_HI` when `far_offs` is empty, and `dst.clear()` on error.
- **Endian-safe match checks**: Always use `.to_le()` before truncating `u64` loads to `u32` or masking low bytes.
- **Benchmark fairness**: Single-threaded, checksum-free, reusable contexts (`zstd-safe` `CCtx`/`DCtx`, `zxc-compress-sys` `zxc_cctx`/`zxc_dctx`, `lzpc` `Encoder`/`Decoder`), rotated codec order, `black_box` on inputs/outputs, pre+post byte-for-byte verification, reporting both GMean and Aggregate MiB/s on `--quick` and `--full`.
