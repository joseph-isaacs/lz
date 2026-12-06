// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Shared corpora, CLI argument parsing, and median-of-N timing utilities for the 4 `lz-bench`
//! benchmark suites.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// A named byte corpus used across all benchmark suites.
#[derive(Clone, Debug)]
pub struct Dataset {
    pub name: String,
    pub data: Vec<u8>,
}

/// CLI / environment configuration for benchmark binaries.
#[derive(Clone, Debug)]
pub struct BenchConfig {
    /// Optional directory containing real corpus files (e.g. Silesia / Canterbury).
    pub dir: Option<PathBuf>,
    /// Number of timed samples per measurement (median reported).
    pub iters: usize,
    /// Target byte size per built-in synthetic dataset.
    pub synthetic_size: usize,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            dir: std::env::var_os("LZ_BENCH_DIR").map(PathBuf::from),
            iters: std::env::var("LZ_BENCH_ITERS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&n| n > 0)
                .unwrap_or(5),
            synthetic_size: 256 * 1024,
        }
    }
}

/// Parses `--dir <path>`, `--iters <N>`, and `--size <bytes>` from `std::env::args()`.
#[must_use]
pub fn parse_bench_args() -> BenchConfig {
    let mut cfg = BenchConfig::default();
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" if i + 1 < args.len() => {
                cfg.dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--iters" if i + 1 < args.len() => {
                if let Ok(n) = args[i + 1].parse::<usize>()
                    && n > 0
                {
                    cfg.iters = n;
                }
                i += 2;
            }
            "--size" if i + 1 < args.len() => {
                if let Ok(n) = args[i + 1].parse::<usize>()
                    && n >= 4096
                {
                    cfg.synthetic_size = n;
                }
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }
    cfg
}

/// Loads real files from `cfg.dir` if provided, otherwise generates the 6 built-in deterministic
/// benchmark corpora.
#[must_use]
pub fn load_datasets(cfg: &BenchConfig) -> Vec<Dataset> {
    if let Some(dir) = &cfg.dir {
        let loaded = load_dir_datasets(dir);
        if !loaded.is_empty() {
            return loaded;
        }
        eprintln!(
            "warning: no readable files found in {}, falling back to built-in corpora",
            dir.display()
        );
    }
    builtin_datasets(cfg.synthetic_size)
}

fn load_dir_datasets(dir: &Path) -> Vec<Dataset> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    paths.sort();

    let mut out = Vec::new();
    for path in paths {
        if let Ok(data) = fs::read(&path)
            && !data.is_empty()
        {
            let name = path
                .file_name()
                .map_or_else(|| "file".to_string(), |s| s.to_string_lossy().into_owned());
            out.push(Dataset { name, data });
        }
    }
    out
}

/// Deterministic `SplitMix64` PRNG.
#[inline]
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Builds 6 deterministic synthetic + real-shaped benchmark corpora of `target_len` bytes each.
#[must_use]
pub fn builtin_datasets(target_len: usize) -> Vec<Dataset> {
    vec![
        Dataset {
            name: "ndjson_events".to_string(),
            data: gen_ndjson_events(target_len),
        },
        Dataset {
            name: "apache_logs".to_string(),
            data: gen_apache_logs(target_len),
        },
        Dataset {
            name: "prose_text".to_string(),
            data: gen_prose_text(target_len),
        },
        Dataset {
            name: "code_tokens".to_string(),
            data: gen_code_tokens(target_len),
        },
        Dataset {
            name: "binary_bf16".to_string(),
            data: gen_binary_bf16(target_len),
        },
        Dataset {
            name: "random_noise".to_string(),
            data: gen_random_noise(target_len),
        },
    ]
}

fn gen_ndjson_events(target_len: usize) -> Vec<u8> {
    let mut st = 0x1111_2222_3333_4444u64;
    let events = [
        "PushEvent",
        "PullRequestEvent",
        "IssueCommentEvent",
        "WatchEvent",
        "CreateEvent",
        "ReleaseEvent",
    ];
    let orgs = ["spiraldb", "vortex-data", "apache", "rust-lang", "llvm"];
    let repos = ["lz", "pivco", "vortex", "arrow-rs", "datafusion", "rustc"];
    let mut out = Vec::with_capacity(target_len + 256);
    let mut id = 40_000_000_000u64;
    while out.len() < target_len {
        let r = splitmix64(&mut st);
        let ev = events[(r as usize) % events.len()];
        let org = orgs[((r >> 8) as usize) % orgs.len()];
        let repo = repos[((r >> 16) as usize) % repos.len()];
        let user_id = 1000 + ((r >> 24) % 250);
        let lat_us = 120 + ((r >> 36) % 4500);
        let sec = (id % 60) as u32;
        let min = ((id / 60) % 60) as u32;
        let line = format!(
            "{{\"id\":\"{id}\",\"type\":\"{ev}\",\"actor\":{{\"id\":{user_id},\"login\":\"dev_{user_id}\"}},\"repo\":{{\"name\":\"{org}/{repo}\",\"url\":\"https://api.github.com/repos/{org}/{repo}\"}},\"public\":true,\"latency_us\":{lat_us},\"created_at\":\"2026-12-05T15:{min:02}:{sec:02}Z\"}}\n"
        );
        out.extend_from_slice(line.as_bytes());
        id += 1 + (r & 7);
    }
    out.truncate(target_len);
    out
}

fn gen_apache_logs(target_len: usize) -> Vec<u8> {
    let mut st = 0x5555_6666_7777_8888u64;
    let paths = [
        "/api/v2/datasets/events/scan?format=vortex&limit=100",
        "/api/v2/datasets/metrics/query?range=1h&agg=p99",
        "/api/v1/healthz",
        "/static/assets/bundle.v42.min.js",
        "/docs/compression/pvlz-architecture.html",
        "/api/v2/tables/logs_2026_12/partitions/0042",
    ];
    let statuses = [200u16, 200, 200, 200, 206, 304, 404, 503];
    let agents = [
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/131.0.0.0",
        "vortex-client/0.42.1 (aarch64-apple-darwin; rustc 1.91)",
        "curl/8.7.1",
    ];
    let mut out = Vec::with_capacity(target_len + 256);
    let mut ts = 0u32;
    while out.len() < target_len {
        let r = splitmix64(&mut st);
        let ip3 = (r & 0x3F) as u8;
        let ip4 = ((r >> 8) & 0xFF) as u8;
        let path = paths[((r >> 16) as usize) % paths.len()];
        let status = statuses[((r >> 24) as usize) % statuses.len()];
        let bytes = 256 + ((r >> 32) % 32768);
        let ua = agents[((r >> 48) as usize) % agents.len()];
        let line = format!(
            "10.42.{ip3}.{ip4} - - [05/Dec/2026:15:{:02}:{:02} +0000] \"GET {path} HTTP/2.0\" {status} {bytes} \"-\" \"{ua}\"\n",
            (ts / 60) % 60,
            ts % 60
        );
        out.extend_from_slice(line.as_bytes());
        ts = ts.wrapping_add(1);
    }
    out.truncate(target_len);
    out
}

fn gen_prose_text(target_len: usize) -> Vec<u8> {
    let paragraphs = [
        "Modern analytical storage engines require compression codecs that balance three competing axes: compression ratio, encoding throughput, and single-core decoding bandwidth. Traditional block compressors often optimize one dimension at the expense of the others.\n\n",
        "By decoupling matchfinding from entropy coding into six independent streams, a composable transform allows each substream to select the entropy model best matched to its empirical distribution, or to remain raw for zero-copy execution.\n\n",
        "Relative Lempel-Ziv eliminates backward LZ77 dependencies by anchoring matches against a shared read-only reference dictionary. Every 4 KiB page can then be decoded independently in under a microsecond with pure non-overlapping SIMD copies.\n\n",
        "Reversible block pre-filters such as stride-2 delta coding, x86 CALL/JMP address translation, and fixed-width column-major transpose expose local correlation before matchfinding without sacrificing exact bit-for-bit reconstruction.\n\n",
    ];
    let mut st = 0x9999_AAAA_BBBB_CCCCu64;
    let mut out = Vec::with_capacity(target_len + 512);
    let mut section = 1u32;
    while out.len() < target_len {
        let r = splitmix64(&mut st);
        let header = format!("Section {section}.{}: ", (r % 12) + 1);
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(paragraphs[(r as usize) % paragraphs.len()].as_bytes());
        section += 1;
    }
    out.truncate(target_len);
    out
}

fn gen_code_tokens(target_len: usize) -> Vec<u8> {
    let mut st = 0xDEAD_BEEF_CAFE_BABEu64;
    let types = ["u8", "u16", "u32", "u64", "usize", "f32", "f64"];
    let mut out = Vec::with_capacity(target_len + 512);
    let mut fn_id = 0u32;
    while out.len() < target_len {
        let r = splitmix64(&mut st);
        let ty = types[(r as usize) % types.len()];
        let shift = (r >> 8) % 16;
        let mask = 0xFFu32 << ((r >> 16) % 4);
        let snippet = format!(
            "#[inline]\npub fn kernel_stage_{fn_id}(src: &[{ty}], dst: &mut Vec<{ty}>) -> usize {{\n    let mut acc: usize = 0;\n    for (idx, &val) in src.iter().enumerate() {{\n        if (idx & 0x{mask:x}) == {shift} {{\n            dst.push(val);\n            acc = acc.wrapping_add(1);\n        }}\n    }}\n    acc\n}}\n\n"
        );
        out.extend_from_slice(snippet.as_bytes());
        fn_id += 1;
    }
    out.truncate(target_len);
    out
}

fn gen_binary_bf16(target_len: usize) -> Vec<u8> {
    // Simulated BF16 / 16-bit sensor weights: tightly clustered exponent byte + noisy mantissa.
    let mut st = 0xFEED_FACE_1234_5678u64;
    let mut out = Vec::with_capacity(target_len + 2);
    let mut i = 0u32;
    while out.len() < target_len {
        let r = splitmix64(&mut st);
        let sign = ((r & 1) as u16) << 15;
        let exp = (124u16 + ((r >> 1) & 7) as u16) << 7;
        let mant = ((i.wrapping_mul(3) as u16) ^ ((r >> 8) as u16 & 0x1F)) & 0x7F;
        let bf16 = sign | exp | mant;
        out.extend_from_slice(&bf16.to_le_bytes());
        i = i.wrapping_add(1);
    }
    out.truncate(target_len);
    out
}

fn gen_random_noise(target_len: usize) -> Vec<u8> {
    let mut st = 0x0123_4567_89AB_CDEFu64;
    let mut out = Vec::with_capacity(target_len);
    while out.len() < target_len {
        let w = splitmix64(&mut st).to_le_bytes();
        let take = w.len().min(target_len - out.len());
        out.extend_from_slice(&w[..take]);
    }
    out
}

/// Runs `warmup` untimed iterations followed by `iters` timed samples and returns the median
/// per-operation [`Duration`].
///
/// Short operations are automatically batched so each timed sample spans at least `2 ms`,
/// preventing timer quantization on sub-microsecond operations.
#[must_use]
pub fn bench_median<F: FnMut()>(warmup: usize, iters: usize, mut f: F) -> Duration {
    const MIN_SAMPLE: Duration = Duration::from_millis(2);
    const MAX_BATCH: usize = 1 << 20;

    for _ in 0..warmup {
        f();
    }

    let mut batch = 1usize;
    loop {
        let start = Instant::now();
        for _ in 0..batch {
            f();
        }
        let elapsed = start.elapsed();
        if elapsed >= MIN_SAMPLE || batch >= MAX_BATCH {
            break;
        }
        batch *= 2;
    }

    let count = iters.max(1);
    let mut samples = Vec::with_capacity(count);
    for _ in 0..count {
        let start = Instant::now();
        for _ in 0..batch {
            f();
        }
        samples.push(start.elapsed().div_f64(batch as f64));
    }
    samples.sort_unstable();
    samples[samples.len() / 2]
}

/// Computes throughput in decimal MB/s (`10^6` bytes per second).
#[must_use]
pub fn throughput_mbs(bytes: usize, dur: Duration) -> f64 {
    let secs = dur.as_secs_f64();
    if secs <= 0.0 {
        0.0
    } else {
        (bytes as f64) / (secs * 1e6)
    }
}

/// Computes throughput in decimal GB/s (`10^9` bytes per second).
#[must_use]
pub fn throughput_gbs(bytes: usize, dur: Duration) -> f64 {
    throughput_mbs(bytes, dur) / 1000.0
}

/// Computes compression ratio (`raw_len / comp_len`).
#[must_use]
pub fn ratio(raw_len: usize, comp_len: usize) -> f64 {
    if comp_len == 0 {
        0.0
    } else {
        (raw_len as f64) / (comp_len as f64)
    }
}

/// Computes geometric mean of positive finite values.
#[must_use]
pub fn geomean(values: &[f64]) -> f64 {
    let mut sum_ln = 0.0f64;
    let mut n = 0usize;
    for &v in values {
        if v > 0.0 && v.is_finite() {
            sum_ln += v.ln();
            n += 1;
        }
    }
    if n == 0 {
        0.0
    } else {
        (sum_ln / (n as f64)).exp()
    }
}

/// Runs zstd's own parser at `level` and returns its sequences (repeat offsets resolved to plain
/// distances) for re-encoding with [`lz::flat::compress_sequences`].
///
/// Uses `ZSTD_generateSequences`, which zstd documents as a debugging API; returns `None` if it
/// fails.
#[must_use]
pub fn zstd_sequences(data: &[u8], level: i32) -> Option<Vec<lz::flat::Sequence>> {
    use zstd_sys::{
        ZSTD_CCtx_setParameter, ZSTD_Sequence, ZSTD_cParameter, ZSTD_createCCtx, ZSTD_freeCCtx,
        ZSTD_generateSequences, ZSTD_isError, ZSTD_sequenceBound,
    };
    if data.is_empty() {
        return Some(Vec::new());
    }
    // SAFETY: plain FFI calls on a context we own; buffers are sized per zstd's documented bound.
    unsafe {
        let cctx = ZSTD_createCCtx();
        if cctx.is_null() {
            return None;
        }
        ZSTD_CCtx_setParameter(cctx, ZSTD_cParameter::ZSTD_c_compressionLevel, level);
        let cap = ZSTD_sequenceBound(data.len());
        let mut raw = vec![
            ZSTD_Sequence {
                offset: 0,
                litLength: 0,
                matchLength: 0,
                rep: 0,
            };
            cap
        ];
        let n = ZSTD_generateSequences(
            cctx,
            raw.as_mut_ptr(),
            cap,
            data.as_ptr().cast(),
            data.len(),
        );
        ZSTD_freeCCtx(cctx);
        if ZSTD_isError(n) != 0 {
            return None;
        }
        let mut out = Vec::with_capacity(n);
        let mut carry = 0u32;
        for s in &raw[..n] {
            if s.matchLength == 0 {
                // Block delimiter: its literals belong to the next sequence (or the tail).
                carry += s.litLength;
                continue;
            }
            out.push(lz::flat::Sequence {
                lit_len: s.litLength + carry,
                match_len: s.matchLength,
                dist: s.offset,
            });
            carry = 0;
        }
        Some(out)
    }
}
