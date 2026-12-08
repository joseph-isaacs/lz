// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Suite 1 — Pure LZ Transform (zero entropy) vs LZ4 and ZXC.
//!
//! Benchmarks `lz::transform::split_into` (`Fast` / `Balanced` / `Optimal`) + `execute` against
//! `lz4_flex` and `zxc-compress` (`Fastest` / `Default`) on compression ratio, encode MB/s, and
//! decode MB/s, and measures `execute_with(StreamData::Borrowed)` overhead vs direct `execute`.

use std::hint::black_box;

use lz::transform::{LzStreamsBuf, MatchMode, StreamData, execute, execute_with, split_into};
use lz_bench::{
    ZxcCtx, bench_median, geomean, load_datasets, parse_bench_args, print_corpus_manifest, ratio,
    throughput_mbs,
};

/// Minimal 6-stream container header overhead (`4B magic + 4B raw_len + 4B num_seqs + 4*4B stream
/// lengths = 28 B`) charged to `lz::transform` ratios for fair framing accounting.
const TRANSFORM_HEADER_BYTES: usize = 28;

struct Metrics {
    ratio: f64,
    enc_mbs: f64,
    dec_mbs: f64,
}

fn total_stream_bytes(buf: &LzStreamsBuf) -> usize {
    TRANSFORM_HEADER_BYTES
        + buf.literals().len()
        + buf.tokens().len()
        + buf.offsets_lo().len()
        + buf.offsets_hi().len()
        + buf.extra_lit().len()
        + buf.extra_ml().len()
}

fn bench_transform(data: &[u8], mode: MatchMode, iters: usize) -> (Metrics, f64) {
    let mut enc_buf = LzStreamsBuf::new();
    let enc_dur = bench_median(1, iters, || {
        split_into(data, mode, &mut enc_buf);
    });
    let comp_len = total_stream_bytes(&enc_buf);

    let mut out = vec![0u8; data.len()];
    let dec_dur = bench_median(1, iters, || {
        execute(enc_buf.as_ref(), &mut out).expect("transform::execute");
    });
    assert_eq!(
        out, data,
        "transform::execute roundtrip mismatch ({mode:?})"
    );

    // Measure `execute_with` returning pure `StreamData::Borrowed` slices (zero-copy overhead).
    let num_seqs = enc_buf.num_seqs();
    let mut scratch = LzStreamsBuf::new();
    let mut out_borrowed = vec![0u8; data.len()];
    let dec_with_dur = bench_median(1, iters, || {
        execute_with(num_seqs, &mut scratch, &mut out_borrowed, |kind, _| {
            Ok(StreamData::Borrowed(enc_buf.stream(kind)))
        })
        .expect("transform::execute_with");
    });
    assert_eq!(
        out_borrowed, data,
        "transform::execute_with roundtrip mismatch ({mode:?})"
    );

    (
        Metrics {
            ratio: ratio(data.len(), comp_len),
            enc_mbs: throughput_mbs(data.len(), enc_dur),
            dec_mbs: throughput_mbs(data.len(), dec_dur),
        },
        throughput_mbs(data.len(), dec_with_dur),
    )
}

fn bench_lz4(data: &[u8], iters: usize) -> Metrics {
    let max_out = lz4_flex::block::get_maximum_output_size(data.len());
    let mut comp = vec![0u8; max_out];
    let mut comp_len = 0usize;
    let enc_dur = bench_median(1, iters, || {
        comp_len = lz4_flex::block::compress_into(data, &mut comp).expect("lz4 compress");
    });
    let wire = &comp[..comp_len];

    let mut out = vec![0u8; data.len()];
    let dec_dur = bench_median(1, iters, || {
        let n = lz4_flex::block::decompress_into(wire, &mut out).expect("lz4 decompress");
        assert_eq!(n, data.len());
    });
    assert_eq!(out, data, "lz4 roundtrip mismatch");

    Metrics {
        ratio: ratio(data.len(), comp_len),
        enc_mbs: throughput_mbs(data.len(), enc_dur),
        dec_mbs: throughput_mbs(data.len(), dec_dur),
    }
}

fn bench_zxc(data: &[u8], level: i32, zxc_ctx: &mut ZxcCtx, iters: usize) -> Metrics {
    let mut comp = vec![0u8; ZxcCtx::compress_bound(data.len())];
    let mut comp_len = 0usize;
    let enc_dur = bench_median(1, iters, || {
        comp_len = zxc_ctx.compress_into(level, data, &mut comp);
        black_box(&comp[..comp_len]);
    });
    let wire = &comp[..comp_len];

    let mut out = vec![0xA5u8; data.len()];
    let n_check = zxc_ctx.decompress_into(wire, &mut out);
    assert_eq!(n_check, data.len());
    assert_eq!(out, data, "zxc roundtrip mismatch");

    let dec_dur = bench_median(1, iters, || {
        let n = zxc_ctx.decompress_into(wire, &mut out);
        assert_eq!(n, data.len());
        black_box(&out[..n]);
    });

    Metrics {
        ratio: ratio(data.len(), comp_len),
        enc_mbs: throughput_mbs(data.len(), enc_dur),
        dec_mbs: throughput_mbs(data.len(), dec_dur),
    }
}

fn main() {
    let cfg = parse_bench_args();
    let datasets = load_datasets(&cfg);
    print_corpus_manifest(&datasets);
    let mut zxc_ctx = ZxcCtx::new();

    println!(
        "# Suite 1: Pure LZ Transform (`lz::transform`, +28B framing) vs LZ4 & ZXC (persistent ctx)"
    );
    println!(
        "Note: `lz::transform` executes pre-split in-memory streams; LZ4 and ZXC parse single-buffer wire frames."
    );
    println!();
    println!("| Dataset | Codec | Ratio | Enc MB/s | Dec MB/s | Borrowed `execute_with` MB/s |");
    println!("| :--- | :--- | ---: | ---: | ---: | ---: |");

    let codec_names = [
        "lz::transform(Fast)",
        "lz::transform(Balanced)",
        "lz::transform(Optimal)",
        "lz4_flex",
        "zxc(Fastest)",
        "zxc(Default)",
    ];
    let mut ratios: Vec<Vec<f64>> = vec![Vec::new(); codec_names.len()];
    let mut encs: Vec<Vec<f64>> = vec![Vec::new(); codec_names.len()];
    let mut decs: Vec<Vec<f64>> = vec![Vec::new(); codec_names.len()];
    let mut borrowed_decs: Vec<Vec<f64>> = vec![Vec::new(); 3];

    for ds in &datasets {
        let (m_fast, b_fast) = bench_transform(&ds.data, MatchMode::Fast, cfg.iters);
        let (m_bal, b_bal) = bench_transform(&ds.data, MatchMode::Balanced, cfg.iters);
        let (m_opt, b_opt) = bench_transform(&ds.data, MatchMode::Optimal, cfg.iters);
        let m_lz4 = bench_lz4(&ds.data, cfg.iters);
        let m_zxc_fast = bench_zxc(&ds.data, 1, &mut zxc_ctx, cfg.iters);
        let m_zxc_def = bench_zxc(&ds.data, 3, &mut zxc_ctx, cfg.iters);

        let rows = [
            (0, &m_fast, Some(b_fast)),
            (1, &m_bal, Some(b_bal)),
            (2, &m_opt, Some(b_opt)),
            (3, &m_lz4, None),
            (4, &m_zxc_fast, None),
            (5, &m_zxc_def, None),
        ];

        for (idx, m, b_mbs) in rows {
            ratios[idx].push(m.ratio);
            encs[idx].push(m.enc_mbs);
            decs[idx].push(m.dec_mbs);
            if let Some(b) = b_mbs {
                borrowed_decs[idx].push(b);
                println!(
                    "| {} | {} | {:.3}x | {:.1} | {:.1} | {:.1} |",
                    ds.name, codec_names[idx], m.ratio, m.enc_mbs, m.dec_mbs, b
                );
            } else {
                println!(
                    "| {} | {} | {:.3}x | {:.1} | {:.1} | - |",
                    ds.name, codec_names[idx], m.ratio, m.enc_mbs, m.dec_mbs
                );
            }
        }
    }

    println!();
    println!("## Geometric Mean ({} datasets)", datasets.len());
    println!();
    println!("| Codec | Ratio | Enc MB/s | Dec MB/s | Borrowed `execute_with` MB/s |");
    println!("| :--- | ---: | ---: | ---: | ---: |");
    for idx in 0..codec_names.len() {
        let b_str = if idx < 3 {
            format!("{:.1}", geomean(&borrowed_decs[idx]))
        } else {
            "-".to_string()
        };
        println!(
            "| {} | {:.3}x | {:.1} | {:.1} | {} |",
            codec_names[idx],
            geomean(&ratios[idx]),
            geomean(&encs[idx]),
            geomean(&decs[idx]),
            b_str
        );
    }
}
