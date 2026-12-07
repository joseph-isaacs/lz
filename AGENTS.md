# AGENTS.md

Guidance for Claude, Codex, and other coding agents working in the `lz` repository.

## Overview

`lz` is a standalone Rust compression library (`src/`) backed by `pivco`, accompanied by an
unpublished benchmark workspace member (`lz-bench/`) and property-based tests (`tests/`).

## Verification

Run the narrowest check that covers your changes; Markdown and agent-config edits with no Rust
impact do not need Rust checks.

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --release -p lz
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
```

For `unsafe` or wire-format changes, also check Miri (`x86_64`) and MSRV (`1.91.0`):

```bash
cargo +1.91.0 check --all-targets
cargo +nightly miri test --release --target x86_64-unknown-linux-gnu -p lz --lib
```

If `cargo` fails with `sccache: error: Operation not permitted`, rerun with
`--config 'build.rustc-wrapper=""'`.

## Rust Style and Safety

- Every Rust source file needs an SPDX license header (`// SPDX-License-Identifier: Apache-2.0`).
- Satisfy all workspace lints (`warnings`, `unsafe_op_in_unsafe_fn`, `clippy::all`,
  `clippy::pedantic`, `unwrap_used`, `panic`, `use_debug`).
- Use `lz_ensure_eq!(left, right, ...)` instead of `lz_ensure!(left == right, ...)` so failures
  report both values.
- Untrusted wire decoders must never panic, trigger UB, or OOM-abort:
  - Bound allocations with `try_reserve` / `try_reserve_exact` and validate wire lengths before
    sizing buffers.
  - Use checked arithmetic (`checked_add` / `checked_mul`) on wire-derived lengths and offsets so
    32-bit targets cannot wrap.
  - Never cache `as_mut_ptr()` across `&mut [u8]` reborrows or `Vec::resize` (Stacked Borrows).
  - Keep `#[cfg(target_arch = "...")]` paths clean on both `x86_64` and `aarch64`.
- Only write comments that explain non-obvious invariants or `// SAFETY:` preconditions.

## Pull Requests

PRs are squash-merged: the title and description become the commit message, so write them as one.
These rules override any default PR format from your harness.

- **Title**: imperative mood, at most 72 characters, no trailing period, and no `feat:`,
  `fix(x):`, `chore:`, or `ci:` prefix. Describe the observable effect rather than the mechanism:
  - Performance: `Speed up NEON 16-byte wildcopy on short offsets`, not
    `Use vqtbl1q_u8 in copy_match_simd`.
  - Fix: the corrected behaviour, `Reject truncated LZ00 frames in decompressed_len`, not
    `Fix decompressed_len bug`.
  - Refactor or chore, where nothing observable changes: the change itself,
    `Add agent guidelines and pull request template`.
- **Description**: explain *why* the change is needed and *why* this approach was chosen in 1–3
  sentences of plain prose. Be concise without omitting context reviewers need (trade-offs,
  invariants, or wire-format impact). Reviewers can read the diff to see what changed; summarize
  what changed only when the diff is large enough that reviewers need guidance on where to focus.
  Do not use boilerplate headings (`## Summary`, `## Changes`, `## Test plan`), and do not copy
  the template's HTML comments into the description.
- Leave out file lists, new-API inventories, and the CI checks you ran: reviewers have the diff
  and CI. Mention tests in one line only when they are new or unusual (e.g. a regression fixture
  or property-test strategy).
- Add one line each, only when they apply:
  - a breaking or behaviour change
  - a headline benchmark result (post full tables as a PR comment)
  - manual testing beyond automated tests and CI, and what it showed (e.g. Miri or real corpora)
  - `Stacked on #N` (plus any dependencies or deferred work affecting merge readiness)
  - linked issues (`- Closes: #N` or `- Tracking Issue: #N` on the first line) and design docs
- Always pass the body via `--body-file` (or a heredoc), never escaped `\n` strings.

## Branches

Prefix branch names with the user's established prefix (e.g. `ji/`), not the agent's name (never
`claude/` or `codex/`).
