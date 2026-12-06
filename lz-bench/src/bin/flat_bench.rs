// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Suite 5 — Flat `LZ` (`lz::flat`) vs `PVLZ` `Balanced`/`High`, `Zstd` and `ZXC`.
//!
//! `Flat zstd-N parse` rows feed zstd's own match finder at level `N` (through
//! `ZSTD_generateSequences`, repeat offsets resolved to plain distances) into
//! [`lz::flat::compress_sequences`], which isolates the cost of the flat format from the quality
//! of the parser; their compression time includes zstd's parse. `Flat Default parse` uses the
//! crate's own simple hash-chain parser.
//!
//! Reports, per file and in total: compression ratio, single-thread compression MB/s,
//! single-thread decompression MB/s, and multi-threaded decompression MB/s of **one** stream
//! (`--threads N`, default: all cores). Only codecs whose format allows it get a multi-thread
//! number: `lz::flat` (segment-parallel, matches reach across the whole stream) and `ZXC`
//! (independent `512 KiB` blocks, decoded in parallel through its seekable API).
//!
//! ```bash
//! cargo run --release -p lz-bench --bin flat_bench -- --dir /path/to/silesia --iters 5
//! ```

use std::hint::black_box;
use std::thread;
use std::time::{Duration, Instant};

use lz::flat::{FlatDecoder, FlatLevel, FlatOptions};
use lz::{Level, LzPivcoDecoder, LzPivcoEncoder, compress_with, decompress_into};
use lz_bench::{
    bench_median, load_datasets, parse_bench_args, ratio, throughput_mbs, zstd_sequences,
};

#[derive(Clone, Copy)]
enum Codec {
    /// Flat format, built-in parser, max height.
    Flat(FlatLevel, u8),
    /// Flat format fed by zstd's parser at a level, max height.
    FlatZ(i32, u8),
    Pvlz(Level),
    Zstd(i32),
    Zxc(zxc::Level),
}

impl Codec {
    fn name(self) -> String {
        match self {
            Self::Flat(l, h) => format!("Flat {l:?} parse, H={h}"),
            Self::FlatZ(l, h) => format!("Flat zstd-{l} parse, H={h}"),
            Self::Pvlz(Level::Balanced) => "PVLZ::Balanced".into(),
            Self::Pvlz(Level::High) => "PVLZ::High".into(),
            Self::Pvlz(_) => "PVLZ".into(),
            Self::Zstd(l) => format!("zstd -{l}"),
            Self::Zxc(l) => format!("zxc -{}", l as i32),
        }
    }
}

const CODECS: [Codec; 16] = [
    Codec::Flat(FlatLevel::Default, 4),
    Codec::FlatZ(3, 1),
    Codec::FlatZ(3, 4),
    Codec::FlatZ(9, 4),
    Codec::FlatZ(19, 4),
    Codec::FlatZ(19, 64),
    Codec::Pvlz(Level::Balanced),
    Codec::Pvlz(Level::High),
    Codec::Zstd(1),
    Codec::Zstd(3),
    Codec::Zstd(9),
    Codec::Zstd(19),
    Codec::Zxc(zxc::Level::Fastest),
    Codec::Zxc(zxc::Level::Default),
    Codec::Zxc(zxc::Level::Compact),
    Codec::Zxc(zxc::Level::Ultra),
];

#[derive(Clone, Copy, Default)]
struct Row {
    raw: usize,
    comp: usize,
    enc: Duration,
    dec1: Duration,
    decn: Option<Duration>,
}

/// Times a slow one-shot operation: one run if it takes over `0.5 s`, else a median.
fn time_op<F: FnMut()>(iters: usize, mut f: F) -> Duration {
    let start = Instant::now();
    f();
    let first = start.elapsed();
    if first > Duration::from_millis(500) {
        first
    } else {
        bench_median(0, iters, f)
    }
}

fn zxc_parallel_decode(wire: &[u8], raw_len: usize, threads: usize, iters: usize) -> Duration {
    let mut handles: Vec<zxc::Seekable> = (0..threads)
        .map(|_| zxc::Seekable::from_bytes(wire.to_vec()).expect("zxc seekable open"))
        .collect();
    let mut out = vec![0u8; raw_len];
    let chunk = raw_len.div_ceil(threads).max(1);
    let mut run = || {
        thread::scope(|s| {
            for (i, (h, dst)) in handles.iter_mut().zip(out.chunks_mut(chunk)).enumerate() {
                s.spawn(move || {
                    let n = h
                        .decompress_range(dst, (i * chunk) as u64, dst.len())
                        .expect("zxc range decode");
                    assert_eq!(n, dst.len());
                });
            }
        });
    };
    run();
    let d = bench_median(1, iters, run);
    black_box(&out);
    d
}

fn bench(codec: Codec, data: &[u8], threads: usize, iters: usize) -> Row {
    let mut row = Row {
        raw: data.len(),
        ..Row::default()
    };
    let mut out = vec![0u8; data.len()];
    match codec {
        Codec::Flat(..) | Codec::FlatZ(..) => {
            let mut wire = Vec::new();
            row.enc = time_op(iters, || {
                wire = match codec {
                    Codec::Flat(level, h) => {
                        let opts = FlatOptions {
                            max_height: h,
                            ..FlatOptions::with_level(level)
                        };
                        lz::flat::compress(black_box(data), &opts).expect("flat compress")
                    }
                    Codec::FlatZ(level, h) => {
                        let opts = FlatOptions {
                            max_height: h,
                            ..FlatOptions::default()
                        };
                        let seqs = zstd_sequences(black_box(data), level).expect("zstd parse");
                        lz::flat::compress_sequences(data, &seqs, &opts).expect("flat compress")
                    }
                    _ => unreachable!(),
                };
            });
            row.comp = wire.len();
            let mut dec = FlatDecoder::new();
            dec.decompress_into(&wire, &mut out, 1)
                .expect("flat decode");
            assert_eq!(out, data, "flat roundtrip");
            row.dec1 = bench_median(1, iters, || {
                dec.decompress_into(black_box(&wire), &mut out, 1)
                    .expect("flat decode");
            });
            out.fill(0);
            dec.decompress_into(&wire, &mut out, threads)
                .expect("flat decode mt");
            assert_eq!(out, data, "flat mt roundtrip");
            row.decn = Some(bench_median(1, iters, || {
                dec.decompress_into(black_box(&wire), &mut out, threads)
                    .expect("flat decode mt");
            }));
        }
        Codec::Pvlz(level) => {
            let mut enc = LzPivcoEncoder::new();
            let mut dec = LzPivcoDecoder::new();
            let mut wire = Vec::new();
            row.enc = time_op(iters, || {
                compress_with(black_box(data), level, &mut enc, &mut wire).expect("pvlz compress");
            });
            row.comp = wire.len();
            row.dec1 = bench_median(1, iters, || {
                let n = decompress_into(black_box(&wire), &mut dec, &mut out).expect("pvlz dec");
                assert_eq!(n, data.len());
            });
            assert_eq!(out, data, "pvlz roundtrip");
        }
        Codec::Zstd(level) => {
            let mut zenc = zstd::bulk::Compressor::new(level).expect("zstd compressor");
            let mut comp = vec![0u8; zstd::zstd_safe::compress_bound(data.len())];
            let mut n = 0usize;
            row.enc = time_op(iters, || {
                n = zenc
                    .compress_to_buffer(black_box(data), &mut comp)
                    .expect("zstd compress");
            });
            row.comp = n;
            let wire = &comp[..n];
            let mut zdec = zstd::bulk::Decompressor::new().expect("zstd decompressor");
            row.dec1 = bench_median(1, iters, || {
                let m = zdec
                    .decompress_to_buffer(black_box(wire), &mut out)
                    .expect("zstd decompress");
                assert_eq!(m, data.len());
            });
            assert_eq!(out, data, "zstd roundtrip");
        }
        Codec::Zxc(level) => {
            let mut opts = zxc::CompressOptions::with_level(level);
            opts.seekable = true;
            let mut comp = vec![0u8; zxc::compress_bound(data.len())];
            let mut n = 0usize;
            row.enc = time_op(iters, || {
                n = zxc::compress_to(black_box(data), &mut comp, &opts).expect("zxc compress");
            });
            row.comp = n;
            let wire = &comp[..n];
            row.dec1 = bench_median(1, iters, || {
                let m = zxc::decompress_to(
                    black_box(wire),
                    &mut out,
                    &zxc::DecompressOptions::default(),
                )
                .expect("zxc decompress");
                assert_eq!(m, data.len());
            });
            assert_eq!(out, data, "zxc roundtrip");
            row.decn = Some(zxc_parallel_decode(wire, data.len(), threads, iters));
        }
    }
    row
}

fn mbs(bytes: usize, d: Duration) -> String {
    format!("{:.0}", throughput_mbs(bytes, d))
}

fn print_row(name: &str, r: &Row) {
    let decn = r.decn.map_or_else(|| "—".to_string(), |d| mbs(r.raw, d));
    let scale = r.decn.map_or_else(
        || "—".to_string(),
        |d| format!("{:.2}x", r.dec1.as_secs_f64() / d.as_secs_f64()),
    );
    println!(
        "| {name} | {:.3} | {} | {} | {decn} | {scale} |",
        ratio(r.raw, r.comp),
        mbs(r.raw, r.enc),
        mbs(r.raw, r.dec1),
    );
}

fn main() {
    let cfg = parse_bench_args();
    let args: Vec<String> = std::env::args().collect();
    let threads = args
        .iter()
        .position(|a| a == "--threads")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| thread::available_parallelism().map_or(4, usize::from));
    let only: Option<String> = args
        .iter()
        .position(|a| a == "--only")
        .and_then(|i| args.get(i + 1))
        .cloned();
    let datasets = load_datasets(&cfg);
    let codecs: Vec<Codec> = CODECS
        .iter()
        .copied()
        .filter(|c| only.as_ref().is_none_or(|o| c.name().contains(o.as_str())))
        .collect();

    println!(
        "Flat LZ benchmark: {} files, {} iters, decode threads = {threads}",
        datasets.len(),
        cfg.iters
    );
    let mut totals = vec![Row::default(); codecs.len()];
    let mut has_mt = vec![false; codecs.len()];
    for ds in &datasets {
        println!("\n### {} ({} bytes)\n", ds.name, ds.data.len());
        println!(
            "| Codec | Ratio | Enc MB/s | Dec MB/s (1T) | Dec MB/s ({threads}T) | MT speedup |"
        );
        println!("| :--- | ---: | ---: | ---: | ---: | ---: |");
        for (ci, &codec) in codecs.iter().enumerate() {
            let r = bench(codec, &ds.data, threads, cfg.iters);
            print_row(&codec.name(), &r);
            let t = &mut totals[ci];
            t.raw += r.raw;
            t.comp += r.comp;
            t.enc += r.enc;
            t.dec1 += r.dec1;
            if let Some(d) = r.decn {
                has_mt[ci] = true;
                t.decn = Some(t.decn.unwrap_or_default() + d);
            }
        }
    }
    println!("\n### Total (sum of bytes / sum of times)\n");
    println!("| Codec | Ratio | Enc MB/s | Dec MB/s (1T) | Dec MB/s ({threads}T) | MT speedup |");
    println!("| :--- | ---: | ---: | ---: | ---: | ---: |");
    for (ci, &codec) in codecs.iter().enumerate() {
        let mut t = totals[ci];
        if !has_mt[ci] {
            t.decn = None;
        }
        print_row(&codec.name(), &t);
    }
}
