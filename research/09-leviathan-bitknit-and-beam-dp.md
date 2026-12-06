# Deep Technical Research: Oodle Leviathan Literal Modes, BitKnit, and Multi-Arrival Optimal Parsing

---

## 1. Oodle Leviathan: Literal Modeling Modes & Phase-1 Bulk Entropy Architecture

### Two-Phase Decoding Architecture (Why Per-Chunk Context Modes Stay Fast)
1. **Phase 1 — Bulk Entropy Decoding:** All literal streams, command/token streams, and offset streams are strict byte-aligned (`uint8_t`) arrays packed via Oodle's **MultiArray** container and decoded in bulk into scratch buffers before LZ reconstruction starts.
2. **Phase 2 — Sequential LZ Reconstruction:** Because Leviathan separates contexts into *separate pre-decoded byte streams*, Phase 1 never needs LZ state or byte context. Selecting a context in Phase 2 is simply indexing `lit_stream[ctx]++` and optionally adding a predictor byte `mod 256`.

### Leviathan's 6 Literal Modeling Modes

| Mode | Stream Count (`MultiArray`) | Reconstruction Formula (Phase 2) | Target Data & Rationale |
| :--- | :--- | :--- | :--- |
| **`raw`** | 1 stream | `out[pos] = *lit_stream++` | Unstructured text or already-whitened literals. |
| **`sub`** | 1 stream | `out[pos] = (*lit_stream++ + out[pos - last_offset]) & 0xFF` | Byte-wise delta from `rep0`; automatic difference filter for binary structs. |
| **`lam`** (`lamsub`) | 2 streams (`lam_stream`, `lit_stream`) | First literal after a match pulls from `lam_stream` (`sub`-predicted); subsequent literals pull from `lit_stream`. | Exploits Literal-After-Match exclusion (`delta != 0`) and delimiter clustering. |
| **`o1`** | 16 streams (`lit_stream[0..15]`) | `ctx = out[pos - 1] >> 4`<br>`out[pos] = *lit_stream[ctx]++` | High-nibble Order-1 context on raw literals. Huge win on ASCII/UTF-8 text, HTML, XML, JSON. |
| **`sub_and_3`** | 4 streams (`lit_stream[0..3]`) | `ctx = pos & 3`<br>`out[pos] = (*lit_stream[ctx]++ + out[pos - last_offset]) & 0xFF` | 4-byte stride delta modeling (32-bit floats/ints, RGBA8 pixels, 32-bit instructions). |
| **`sub_and_f`** | 16 streams (`lit_stream[0..15]`) | `ctx = pos & 15`<br>`out[pos] = (*lit_stream[ctx]++ + out[pos - last_offset]) & 0xFF` | 16-byte stride delta modeling (vertex structs, 4×4 matrices, BCn/DXT texture blocks). |

---

## 2. Oodle BitKnit: Architecture & Why It Crushed Structured Binary Data

1. **7 Repeat Offsets + Zero-Shift `uint32_t mtf_state`:** Instead of shifting an 8-element `int32_t` array on every match, BitKnit packs the logical MTF permutation into **4-bit nibbles of one `uint32_t` register** (`mtf_state`), updating the MTF order in a few bit-shifts/masks with zero memory shifts.
2. **Slot-2 Insertion Policy:** Brand-new offsets are inserted at **slot 2** (not slot 0) so a new offset must be reused at least once before displacing the two hottest structural strides.
3. **Semi-Adaptive (Deferred-Summation) 15-bit rANS Models:** Accumulates counts into a flat histogram and rebuilds the static lookup table only every few hundred symbols.
4. **Byte Delta-Coded Literals (`mod 256`):** Collapses near-miss struct fields around `0`, keeping distributions tight and stationary across record boundaries.

---

## 3. Multi-Arrival / Beam Forward DP Optimal Parsing

1. **Why Single-Arrival DP ($K=1$) Is Suboptimal:** When token costs depend on carried forward state (`rep` queue, `lam` state), a locally pricier match that loads a useful `rep0` gets prematurely discarded by `K=1` DP.
2. **Charles Bloom's `{Pos, State}` Graph & $K$-Best Braided Beam DP (`-z6`, $K=4$):** Keeping the **$K = 4$ cheapest arrivals** (with distinct states) at each position forms a "braided 4-line" beam through the parse graph, scaling linearly in $K$ ($O(K \cdot \text{choices})$) instead of exponentially like Chain-$N$ while capturing nearly all non-local `rep`-state gains.
3. **Match-Length Reductions (Text vs. Binary):** Binary data (`match-literal-match`) needs almost no length reductions; text (`match-match-match`) requires testing shortened lengths at cost inflection points / upcoming match starts while bounding work via forced long-match cutoffs (`sufficient_len`).

---

## Primary Sources & References
1. Fabian Giesen — *Entropy coding in Oodle Data* & *A very brief BitKnit retrospective* (May 2023): https://fgiesen.wordpress.com/2023/05/06/a-very-brief-bitknit-retrospective/
2. Charles Bloom (*cbloom rants*): *On LZ Optimal Parsing*, *LZ Optimal Parse with A\** (Parts 1–3), *LZA New Optimal Parse* (`-z5` vs `-z6`), *Some learnings from ZStd*: https://cbloomrants.blogspot.com/
3. Clean-room Oodle reference (`powzix/ooz`): https://github.com/powzix/ooz (`leviathan.cpp`, `bitknit.cpp`)
