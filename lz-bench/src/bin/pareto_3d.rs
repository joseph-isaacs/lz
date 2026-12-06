// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Suite 3 — End-to-End 3D Pareto Frontier (`PVLZ` vs `Zstd` / `LZ4`).
//!
//! Benchmarks all 10 `PVLZ` levels (`Warp` -> `Optimal`) against `Zstd` (`1, 3, 6, 9, 15`) and
//! `LZ4` (`lz4_flex`), reporting geometric means across all datasets and marking 3D Pareto-optimal
//! points across `(Ratio, Enc MB/s, Dec MB/s)`.

use std::hint::black_box;

use lz::{Level, LzPivcoDecoder, LzPivcoEncoder, compress_with, decompress_into};
use lz_bench::{bench_median, geomean, load_datasets, parse_bench_args, ratio, throughput_mbs};

#[derive(Clone, Copy)]
enum Codec {
    Pvlz(Level),
    Zstd(i32),
    Lz4,
}

impl Codec {
    const ALL: [Self; 17] = [
        Self::Pvlz(Level::Warp),
        Self::Pvlz(Level::Hyper),
        Self::Pvlz(Level::Turbo),
        Self::Pvlz(Level::Sprint),
        Self::Pvlz(Level::Rapid),
        Self::Pvlz(Level::RapidOpt),
        Self::Pvlz(Level::Fast),
        Self::Pvlz(Level::Balanced),
        Self::Pvlz(Level::High),
        Self::Pvlz(Level::Optimal),
        Self::Pvlz(Level::Ultra),
        Self::Lz4,
        Self::Zstd(1),
        Self::Zstd(3),
        Self::Zstd(6),
        Self::Zstd(9),
        Self::Zstd(15),
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Pvlz(Level::Warp) => "PVLZ::Warp",
            Self::Pvlz(Level::Hyper) => "PVLZ::Hyper",
            Self::Pvlz(Level::Turbo) => "PVLZ::Turbo",
            Self::Pvlz(Level::Sprint) => "PVLZ::Sprint",
            Self::Pvlz(Level::Rapid) => "PVLZ::Rapid",
            Self::Pvlz(Level::RapidOpt) => "PVLZ::RapidOpt",
            Self::Pvlz(Level::Fast) => "PVLZ::Fast",
            Self::Pvlz(Level::Balanced) => "PVLZ::Balanced",
            Self::Pvlz(Level::High) => "PVLZ::High",
            Self::Pvlz(Level::Optimal) => "PVLZ::Optimal",
            Self::Pvlz(Level::Ultra) => "PVLZ::Ultra",
            Self::Lz4 => "LZ4 (lz4_flex)",
            Self::Zstd(1) => "Zstd -1",
            Self::Zstd(3) => "Zstd -3",
            Self::Zstd(6) => "Zstd -6",
            Self::Zstd(9) => "Zstd -9",
            Self::Zstd(15) => "Zstd -15",
            Self::Zstd(_) => "Zstd",
        }
    }
}

struct SummaryPoint {
    name: &'static str,
    ratio: f64,
    enc_mbs: f64,
    dec_mbs: f64,
}

fn is_pareto_optimal(points: &[SummaryPoint], idx: usize) -> bool {
    let p = &points[idx];
    for (j, other) in points.iter().enumerate() {
        if j == idx {
            continue;
        }
        let ge_all =
            other.ratio >= p.ratio && other.enc_mbs >= p.enc_mbs && other.dec_mbs >= p.dec_mbs;
        let gt_any =
            other.ratio > p.ratio || other.enc_mbs > p.enc_mbs || other.dec_mbs > p.dec_mbs;
        if ge_all && gt_any {
            return false;
        }
    }
    true
}

fn bench_codec(
    codec: Codec,
    data: &[u8],
    iters: usize,
    pvlz_enc: &mut LzPivcoEncoder,
    pvlz_dec: &mut LzPivcoDecoder,
    zstd_dec: &mut zstd::bulk::Decompressor<'_>,
) -> (f64, f64, f64) {
    let mut out = vec![0u8; data.len()];
    match codec {
        Codec::Pvlz(level) => {
            let mut wire = Vec::new();
            let enc_dur = bench_median(1, iters, || {
                compress_with(data, level, pvlz_enc, &mut wire).expect("pvlz compress");
                black_box(wire.as_slice());
            });
            let dec_dur = bench_median(1, iters, || {
                let n = decompress_into(&wire, pvlz_dec, &mut out).expect("pvlz decompress");
                assert_eq!(n, data.len());
                black_box(&out[..n]);
            });
            assert_eq!(out, data, "PVLZ roundtrip mismatch ({level:?})");
            (
                ratio(data.len(), wire.len()),
                throughput_mbs(data.len(), enc_dur),
                throughput_mbs(data.len(), dec_dur),
            )
        }
        Codec::Lz4 => {
            let mut comp = vec![0u8; lz4_flex::block::get_maximum_output_size(data.len())];
            let mut comp_len = 0usize;
            let enc_dur = bench_median(1, iters, || {
                comp_len = lz4_flex::block::compress_into(data, &mut comp).expect("lz4 enc");
                black_box(&comp[..comp_len]);
            });
            let wire = &comp[..comp_len];
            let dec_dur = bench_median(1, iters, || {
                let n = lz4_flex::block::decompress_into(wire, &mut out).expect("lz4 dec");
                assert_eq!(n, data.len());
                black_box(&out[..n]);
            });
            assert_eq!(out, data, "LZ4 roundtrip mismatch");
            (
                ratio(data.len(), comp_len),
                throughput_mbs(data.len(), enc_dur),
                throughput_mbs(data.len(), dec_dur),
            )
        }
        Codec::Zstd(level) => {
            let mut zenc = zstd::bulk::Compressor::new(level).expect("zstd compressor");
            let mut comp = vec![0u8; zstd::zstd_safe::compress_bound(data.len())];
            let mut comp_len = 0usize;
            let enc_dur = bench_median(1, iters, || {
                comp_len = zenc.compress_to_buffer(data, &mut comp).expect("zstd enc");
                black_box(&comp[..comp_len]);
            });
            let wire = &comp[..comp_len];
            let dec_dur = bench_median(1, iters, || {
                let n = zstd_dec
                    .decompress_to_buffer(wire, &mut out)
                    .expect("zstd dec");
                assert_eq!(n, data.len());
                black_box(&out[..n]);
            });
            assert_eq!(out, data, "Zstd roundtrip mismatch (level {level})");
            (
                ratio(data.len(), comp_len),
                throughput_mbs(data.len(), enc_dur),
                throughput_mbs(data.len(), dec_dur),
            )
        }
    }
}

fn main() {
    let cfg = parse_bench_args();
    let datasets = load_datasets(&cfg);

    let mut ratios: Vec<Vec<f64>> = vec![Vec::new(); Codec::ALL.len()];
    let mut encs: Vec<Vec<f64>> = vec![Vec::new(); Codec::ALL.len()];
    let mut decs: Vec<Vec<f64>> = vec![Vec::new(); Codec::ALL.len()];

    let mut pvlz_enc = LzPivcoEncoder::new();
    let mut pvlz_dec = LzPivcoDecoder::new();
    let mut zstd_dec = zstd::bulk::Decompressor::new().expect("zstd decompressor");

    for ds in &datasets {
        for (c_idx, codec) in Codec::ALL.into_iter().enumerate() {
            let (r, e, d) = bench_codec(
                codec,
                &ds.data,
                cfg.iters,
                &mut pvlz_enc,
                &mut pvlz_dec,
                &mut zstd_dec,
            );
            ratios[c_idx].push(r);
            encs[c_idx].push(e);
            decs[c_idx].push(d);
        }
    }

    let summary: Vec<SummaryPoint> = Codec::ALL
        .into_iter()
        .enumerate()
        .map(|(i, codec)| SummaryPoint {
            name: codec.name(),
            ratio: geomean(&ratios[i]),
            enc_mbs: geomean(&encs[i]),
            dec_mbs: geomean(&decs[i]),
        })
        .collect();

    println!(
        "# Suite 3: End-to-End 3D Pareto Frontier ({} datasets, geometric mean)",
        datasets.len()
    );
    println!();
    println!("| Codec | Ratio | Enc MB/s | Dec MB/s | 3D Pareto |");
    println!("| :--- | ---: | ---: | ---: | :---: |");
    for (idx, pt) in summary.iter().enumerate() {
        let star = if is_pareto_optimal(&summary, idx) {
            "★"
        } else {
            ""
        };
        println!(
            "| {} | {:.3}x | {:.1} | {:.1} | {} |",
            pt.name, pt.ratio, pt.enc_mbs, pt.dec_mbs, star
        );
    }
}
