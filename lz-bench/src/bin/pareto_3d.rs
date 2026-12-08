// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Suite 3 — End-to-End 3D Pareto Frontier (`PVLZ` vs `ZXC 1..7` / `Zstd -5..19` / `LZ4`).
//!
//! Benchmarks all 11 `PVLZ` levels (`Warp` -> `Ultra`), all 7 `ZXC` levels (`1..=7`, persistent
//! `zxc_cctx` / `zxc_dctx`, checksums off), `Zstd` (`-5, -3, -1, 1, 3, 6, 9, 12, 15, 19`,
//! persistent `CCtx` / `DCtx`), and `LZ4` (`lz4_flex`) in randomized per-dataset run order,
//! printing corpus manifest hashes, per-corpus results, geometric mean, and byte-pooled totals.

use std::hint::black_box;

use lz::{Level, LzPivcoDecoder, LzPivcoEncoder, compress_with, decompress_into};
use lz_bench::{
    ZxcCtx, bench_median, geomean, load_datasets, parse_bench_args, print_corpus_manifest, ratio,
    shuffle_indices, throughput_mbs,
};

#[derive(Clone, Copy)]
enum Codec {
    Pvlz(Level),
    Zxc(i32),
    Zstd(i32),
    Lz4,
}

impl Codec {
    const ALL: [Self; 29] = [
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
        Self::Zxc(1),
        Self::Zxc(2),
        Self::Zxc(3),
        Self::Zxc(4),
        Self::Zxc(5),
        Self::Zxc(6),
        Self::Zxc(7),
        Self::Zstd(-5),
        Self::Zstd(-3),
        Self::Zstd(-1),
        Self::Zstd(1),
        Self::Zstd(3),
        Self::Zstd(6),
        Self::Zstd(9),
        Self::Zstd(12),
        Self::Zstd(15),
        Self::Zstd(19),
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
            Self::Zxc(1) => "ZXC-1 (Fastest)",
            Self::Zxc(2) => "ZXC-2 (Fast)",
            Self::Zxc(3) => "ZXC-3 (Default)",
            Self::Zxc(4) => "ZXC-4 (Balanced)",
            Self::Zxc(5) => "ZXC-5 (Compact)",
            Self::Zxc(6) => "ZXC-6 (Density)",
            Self::Zxc(7) => "ZXC-7 (Ultra)",
            Self::Zxc(_) => "ZXC",
            Self::Zstd(-5) => "Zstd --5",
            Self::Zstd(-3) => "Zstd --3",
            Self::Zstd(-1) => "Zstd --1",
            Self::Zstd(1) => "Zstd -1",
            Self::Zstd(3) => "Zstd -3",
            Self::Zstd(6) => "Zstd -6",
            Self::Zstd(9) => "Zstd -9",
            Self::Zstd(12) => "Zstd -12",
            Self::Zstd(15) => "Zstd -15",
            Self::Zstd(19) => "Zstd -19",
            Self::Zstd(_) => "Zstd",
        }
    }

    fn is_slow_encoder(self) -> bool {
        matches!(
            self,
            Self::Pvlz(Level::Optimal | Level::Ultra) | Self::Zstd(15 | 19) | Self::Zxc(6 | 7)
        )
    }
}

struct SampleResult {
    wire_len: usize,
    enc_secs: f64,
    dec_secs: f64,
}

struct SummaryPoint {
    name: &'static str,
    gm_ratio: f64,
    gm_enc: f64,
    gm_dec: f64,
    pool_ratio: f64,
    pool_enc: f64,
    pool_dec: f64,
}

fn is_pareto_optimal(points: &[SummaryPoint], idx: usize) -> bool {
    let p = &points[idx];
    for (j, other) in points.iter().enumerate() {
        if j == idx {
            continue;
        }
        let ge_all =
            other.gm_ratio >= p.gm_ratio && other.gm_enc >= p.gm_enc && other.gm_dec >= p.gm_dec;
        let gt_any =
            other.gm_ratio > p.gm_ratio || other.gm_enc > p.gm_enc || other.gm_dec > p.gm_dec;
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
    zxc_ctx: &mut ZxcCtx,
) -> SampleResult {
    let enc_iters = if codec.is_slow_encoder() && data.len() > 2 * 1024 * 1024 {
        iters.min(3)
    } else {
        iters
    };
    let mut out = vec![0xA5u8; data.len()];

    match codec {
        Codec::Pvlz(level) => {
            let mut wire = Vec::new();
            let enc_dur = bench_median(1, enc_iters, || {
                compress_with(data, level, pvlz_enc, &mut wire).expect("pvlz compress");
                black_box(wire.as_slice());
            });
            out.fill(0xA5);
            let n_check = decompress_into(&wire, pvlz_dec, &mut out).expect("pvlz decompress");
            assert_eq!(n_check, data.len());
            assert_eq!(out, data, "PVLZ roundtrip mismatch ({level:?})");

            let dec_dur = bench_median(1, iters, || {
                let n = decompress_into(&wire, pvlz_dec, &mut out).expect("pvlz decompress");
                assert_eq!(n, data.len());
                black_box(&out[..n]);
            });
            SampleResult {
                wire_len: wire.len(),
                enc_secs: enc_dur.as_secs_f64(),
                dec_secs: dec_dur.as_secs_f64(),
            }
        }
        Codec::Lz4 => {
            let mut comp = vec![0u8; lz4_flex::block::get_maximum_output_size(data.len())];
            let mut comp_len = 0usize;
            let enc_dur = bench_median(1, enc_iters, || {
                comp_len = lz4_flex::block::compress_into(data, &mut comp).expect("lz4 enc");
                black_box(&comp[..comp_len]);
            });
            let wire = &comp[..comp_len];
            out.fill(0xA5);
            let n_check = lz4_flex::block::decompress_into(wire, &mut out).expect("lz4 dec");
            assert_eq!(n_check, data.len());
            assert_eq!(out, data, "LZ4 roundtrip mismatch");

            let dec_dur = bench_median(1, iters, || {
                let n = lz4_flex::block::decompress_into(wire, &mut out).expect("lz4 dec");
                assert_eq!(n, data.len());
                black_box(&out[..n]);
            });
            SampleResult {
                wire_len: comp_len,
                enc_secs: enc_dur.as_secs_f64(),
                dec_secs: dec_dur.as_secs_f64(),
            }
        }
        Codec::Zxc(level) => {
            let mut comp = vec![0u8; ZxcCtx::compress_bound(data.len())];
            let mut comp_len = 0usize;
            let enc_dur = bench_median(1, enc_iters, || {
                comp_len = zxc_ctx.compress_into(level, data, &mut comp);
                black_box(&comp[..comp_len]);
            });
            let wire = &comp[..comp_len];
            out.fill(0xA5);
            let n_check = zxc_ctx.decompress_into(wire, &mut out);
            assert_eq!(n_check, data.len());
            assert_eq!(out, data, "ZXC roundtrip mismatch (level {level})");

            let dec_dur = bench_median(1, iters, || {
                let n = zxc_ctx.decompress_into(wire, &mut out);
                assert_eq!(n, data.len());
                black_box(&out[..n]);
            });
            SampleResult {
                wire_len: comp_len,
                enc_secs: enc_dur.as_secs_f64(),
                dec_secs: dec_dur.as_secs_f64(),
            }
        }
        Codec::Zstd(level) => {
            let mut zenc = zstd::bulk::Compressor::new(level).expect("zstd compressor");
            let mut comp = vec![0u8; zstd::zstd_safe::compress_bound(data.len())];
            let mut comp_len = 0usize;
            let enc_dur = bench_median(1, enc_iters, || {
                comp_len = zenc.compress_to_buffer(data, &mut comp).expect("zstd enc");
                black_box(&comp[..comp_len]);
            });
            let wire = &comp[..comp_len];
            out.fill(0xA5);
            let n_check = zstd_dec
                .decompress_to_buffer(wire, &mut out)
                .expect("zstd dec");
            assert_eq!(n_check, data.len());
            assert_eq!(out, data, "Zstd roundtrip mismatch (level {level})");

            let dec_dur = bench_median(1, iters, || {
                let n = zstd_dec
                    .decompress_to_buffer(wire, &mut out)
                    .expect("zstd dec");
                assert_eq!(n, data.len());
                black_box(&out[..n]);
            });
            SampleResult {
                wire_len: comp_len,
                enc_secs: enc_dur.as_secs_f64(),
                dec_secs: dec_dur.as_secs_f64(),
            }
        }
    }
}

fn main() {
    let cfg = parse_bench_args();
    let datasets = load_datasets(&cfg);
    print_corpus_manifest(&datasets);

    let n_codecs = Codec::ALL.len();
    let mut ratios: Vec<Vec<f64>> = vec![Vec::new(); n_codecs];
    let mut encs: Vec<Vec<f64>> = vec![Vec::new(); n_codecs];
    let mut decs: Vec<Vec<f64>> = vec![Vec::new(); n_codecs];
    let mut tot_raw = 0usize;
    let mut tot_wire = vec![0usize; n_codecs];
    let mut tot_enc_s = vec![0.0f64; n_codecs];
    let mut tot_dec_s = vec![0.0f64; n_codecs];

    let mut pvlz_enc = LzPivcoEncoder::new();
    let mut pvlz_dec = LzPivcoDecoder::new();
    let mut zstd_dec = zstd::bulk::Decompressor::new().expect("zstd decompressor");
    let mut zxc_ctx = ZxcCtx::new();

    for (ds_idx, ds) in datasets.iter().enumerate() {
        tot_raw += ds.data.len();
        let order = shuffle_indices(n_codecs, cfg.seed.wrapping_add(ds_idx as u64));
        let mut ds_results: Vec<Option<SampleResult>> = (0..n_codecs).map(|_| None).collect();

        for c_idx in order {
            let res = bench_codec(
                Codec::ALL[c_idx],
                &ds.data,
                cfg.iters,
                &mut pvlz_enc,
                &mut pvlz_dec,
                &mut zstd_dec,
                &mut zxc_ctx,
            );
            ds_results[c_idx] = Some(res);
        }

        println!(
            "=== {} ({:.2} MB) ===",
            ds.name,
            (ds.data.len() as f64) / 1e6
        );
        for (c_idx, codec) in Codec::ALL.into_iter().enumerate() {
            let res = ds_results[c_idx].as_ref().expect("result populated");
            let r = ratio(ds.data.len(), res.wire_len);
            let e = throughput_mbs(
                ds.data.len(),
                std::time::Duration::from_secs_f64(res.enc_secs),
            );
            let d = throughput_mbs(
                ds.data.len(),
                std::time::Duration::from_secs_f64(res.dec_secs),
            );
            ratios[c_idx].push(r);
            encs[c_idx].push(e);
            decs[c_idx].push(d);
            tot_wire[c_idx] += res.wire_len;
            tot_enc_s[c_idx] += res.enc_secs;
            tot_dec_s[c_idx] += res.dec_secs;
            println!(
                "{:<18} | {:6.3}x | {:9} B | {:7.1} enc | {:7.0} dec",
                codec.name(),
                r,
                res.wire_len,
                e,
                d
            );
        }
        println!();
    }

    let summary: Vec<SummaryPoint> = Codec::ALL
        .into_iter()
        .enumerate()
        .map(|(i, codec)| SummaryPoint {
            name: codec.name(),
            gm_ratio: geomean(&ratios[i]),
            gm_enc: geomean(&encs[i]),
            gm_dec: geomean(&decs[i]),
            pool_ratio: ratio(tot_raw, tot_wire[i]),
            pool_enc: (tot_raw as f64 / 1e6) / tot_enc_s[i],
            pool_dec: (tot_raw as f64 / 1e6) / tot_dec_s[i],
        })
        .collect();

    println!(
        "# Suite 3: End-to-End 3D Pareto Frontier ({} datasets, randomized order, median-of-{})",
        datasets.len(),
        cfg.iters
    );
    println!();
    println!("| Codec | GM Rat | GM Enc | GM Dec | Pool Rat | Pool Enc | Pool Dec | 3D Pareto |");
    println!("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |");
    for (idx, pt) in summary.iter().enumerate() {
        let star = if is_pareto_optimal(&summary, idx) {
            "★"
        } else {
            ""
        };
        println!(
            "| {} | {:.3}x | {:.1} | {:.1} | {:.3}x | {:.1} | {:.1} | {} |",
            pt.name,
            pt.gm_ratio,
            pt.gm_enc,
            pt.gm_dec,
            pt.pool_ratio,
            pt.pool_enc,
            pt.pool_dec,
            star
        );
    }
}
