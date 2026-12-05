// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Suite 4 — 4 KiB Random-Access Benchmark (`lz::rlz` + `lz::column` vs 4 KiB-blocked LZ4 & Zstd).
//!
//! Measures:
//! 1. `RlzArchive` (`RawPak` and `PivcoPh`) 4 KiB random-page decode (`ns/page`, `GB/s`, dict build
//!    `ms`, compression ratio) against 4 KiB-blocked `LZ4`, 4 KiB-blocked `Zstd` (no dict), and
//!    4 KiB-blocked `Zstd` (with trained 64 KiB dictionary).
//! 2. `lz::column::Column::get_row_into` random row access (`ns/row`, `GB/s`, ratio) on line-split
//!    datasets.

use std::hint::black_box;
use std::time::Instant;

use lz::column::{Column, ColumnDecoder, Options as ColOptions};
use lz::rlz::{DEFAULT_RLZ_DICT_SIZE, PAGE_SIZE, RlzArchive, RlzDict, RlzMode, RlzScratch};
use lz_bench::{
    bench_median, geomean, load_datasets, parse_bench_args, ratio, splitmix64, throughput_gbs,
};

struct PageBenchResult {
    ratio: f64,
    dict_ms: f64,
    ns_per_page: f64,
    gbs: f64,
}

fn make_random_indices(count: usize, num_pages: usize, seed: u64) -> Vec<usize> {
    let mut st = seed;
    (0..count)
        .map(|_| (splitmix64(&mut st) as usize) % num_pages)
        .collect()
}

fn bench_rlz(data: &[u8], mode: RlzMode, queries: &[usize], iters: usize) -> PageBenchResult {
    let t0 = Instant::now();
    let dict = RlzDict::build(data);
    let dict_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let archive = RlzArchive::compress_with_dict(data, &dict, mode).expect("rlz compress");
    let wire_len = archive.as_bytes().len();

    let mut scratch = RlzScratch::new();
    let mut page_buf = Vec::with_capacity(PAGE_SIZE + 64);

    // Verify correctness on first few queries.
    for &p in queries.iter().take(16) {
        let start = p * PAGE_SIZE;
        let end = (start + PAGE_SIZE).min(data.len());
        let n = archive
            .decompress_page_into(p, &mut scratch, &mut page_buf)
            .expect("rlz page decode");
        assert_eq!(n, end - start);
        assert_eq!(page_buf.as_slice(), &data[start..end]);
    }

    let mut total_bytes = 0usize;
    let dur = bench_median(1, iters, || {
        total_bytes = 0;
        for &p in queries {
            let n = archive
                .decompress_page_into(p, &mut scratch, &mut page_buf)
                .expect("rlz page decode");
            black_box(&page_buf[..n]);
            total_bytes += n;
        }
    });

    PageBenchResult {
        ratio: ratio(data.len(), wire_len),
        dict_ms,
        ns_per_page: dur.as_secs_f64() * 1e9 / (queries.len() as f64),
        gbs: throughput_gbs(total_bytes, dur),
    }
}

fn bench_lz4_4k(data: &[u8], queries: &[usize], iters: usize) -> PageBenchResult {
    let pages: Vec<&[u8]> = data.chunks(PAGE_SIZE).collect();
    let compressed_pages: Vec<Vec<u8>> =
        pages.iter().map(|p| lz4_flex::block::compress(p)).collect();
    let wire_len: usize = compressed_pages.iter().map(Vec::len).sum::<usize>() + pages.len() * 4;

    let mut page_buf = vec![0u8; PAGE_SIZE];
    for &p in queries.iter().take(16) {
        let expected = pages[p];
        let n =
            lz4_flex::block::decompress_into(&compressed_pages[p], &mut page_buf[..expected.len()])
                .expect("lz4 4k dec");
        assert_eq!(n, expected.len());
        assert_eq!(&page_buf[..n], expected);
    }

    let mut total_bytes = 0usize;
    let dur = bench_median(1, iters, || {
        total_bytes = 0;
        for &p in queries {
            let expected_len = pages[p].len();
            let n = lz4_flex::block::decompress_into(
                &compressed_pages[p],
                &mut page_buf[..expected_len],
            )
            .expect("lz4 4k dec");
            black_box(&page_buf[..n]);
            total_bytes += n;
        }
    });

    PageBenchResult {
        ratio: ratio(data.len(), wire_len),
        dict_ms: 0.0,
        ns_per_page: dur.as_secs_f64() * 1e9 / (queries.len() as f64),
        gbs: throughput_gbs(total_bytes, dur),
    }
}

fn bench_zstd_4k(
    data: &[u8],
    use_dict: bool,
    queries: &[usize],
    iters: usize,
) -> Option<PageBenchResult> {
    let pages: Vec<&[u8]> = data.chunks(PAGE_SIZE).collect();

    let (dict_bytes, dict_ms) = if use_dict {
        if pages.len() < 8 {
            return None;
        }
        let t0 = Instant::now();
        let Ok(d) = zstd::dict::from_samples(&pages, DEFAULT_RLZ_DICT_SIZE) else {
            return None;
        };
        if d.is_empty() {
            return None;
        }
        (d, t0.elapsed().as_secs_f64() * 1000.0)
    } else {
        (Vec::new(), 0.0)
    };

    let mut enc = if dict_bytes.is_empty() {
        zstd::bulk::Compressor::new(3).expect("zstd enc")
    } else {
        zstd::bulk::Compressor::with_dictionary(3, &dict_bytes).expect("zstd dict enc")
    };
    let mut dec = if dict_bytes.is_empty() {
        zstd::bulk::Decompressor::new().expect("zstd dec")
    } else {
        zstd::bulk::Decompressor::with_dictionary(&dict_bytes).expect("zstd dict dec")
    };

    let compressed_pages: Vec<Vec<u8>> = pages
        .iter()
        .map(|p| enc.compress(p).expect("zstd 4k enc"))
        .collect();
    let wire_len: usize =
        compressed_pages.iter().map(Vec::len).sum::<usize>() + pages.len() * 4 + dict_bytes.len();

    let mut page_buf = vec![0u8; PAGE_SIZE];
    for &p in queries.iter().take(16) {
        let expected = pages[p];
        let n = dec
            .decompress_to_buffer(&compressed_pages[p], &mut page_buf[..expected.len()])
            .expect("zstd 4k dec");
        assert_eq!(n, expected.len());
        assert_eq!(&page_buf[..n], expected);
    }

    let mut total_bytes = 0usize;
    let dur = bench_median(1, iters, || {
        total_bytes = 0;
        for &p in queries {
            let expected_len = pages[p].len();
            let n = dec
                .decompress_to_buffer(&compressed_pages[p], &mut page_buf[..expected_len])
                .expect("zstd 4k dec");
            black_box(&page_buf[..n]);
            total_bytes += n;
        }
    });

    Some(PageBenchResult {
        ratio: ratio(data.len(), wire_len),
        dict_ms,
        ns_per_page: dur.as_secs_f64() * 1e9 / (queries.len() as f64),
        gbs: throughput_gbs(total_bytes, dur),
    })
}

fn bench_column_random_rows(data: &[u8], iters: usize) -> (f64, f64, f64) {
    // Split into newline-delimited rows if the dataset has many lines, else 64-byte records.
    let newline_rows: Vec<&[u8]> = data
        .split(|&b| b == b'\n')
        .filter(|r| !r.is_empty())
        .collect();
    let rows: Vec<&[u8]> = if newline_rows.len() >= 64 {
        newline_rows
    } else {
        data.chunks(64).collect()
    };

    let col = Column::encode(&rows, ColOptions::auto()).expect("column encode");
    let mut dec = ColumnDecoder::new();
    let mut row_buf = Vec::new();
    let queries = make_random_indices(2048, rows.len(), 0xC010_0001);

    for &r in queries.iter().take(16) {
        col.get_row_into(r, &mut dec, &mut row_buf)
            .expect("column get_row_into");
        assert_eq!(row_buf.as_slice(), rows[r]);
    }

    let mut total_bytes = 0usize;
    let dur = bench_median(1, iters, || {
        total_bytes = 0;
        for &r in &queries {
            col.get_row_into(r, &mut dec, &mut row_buf)
                .expect("column get_row_into");
            black_box(row_buf.as_slice());
            total_bytes += row_buf.len();
        }
    });

    (
        ratio(col.total_bytes(), col.compressed_size_with_dict()),
        dur.as_secs_f64() * 1e9 / (queries.len() as f64),
        throughput_gbs(total_bytes, dur),
    )
}

fn main() {
    let cfg = parse_bench_args();
    let datasets = load_datasets(&cfg);

    let codec_names = [
        "RLZ::RawPak",
        "RLZ::PivcoPh",
        "LZ4-4KiB",
        "Zstd-4KiB (no dict)",
        "Zstd-4KiB (64K dict)",
    ];
    let mut ratios: Vec<Vec<f64>> = vec![Vec::new(); codec_names.len()];
    let mut dict_ms: Vec<Vec<f64>> = vec![Vec::new(); codec_names.len()];
    let mut ns_page: Vec<Vec<f64>> = vec![Vec::new(); codec_names.len()];
    let mut gbs: Vec<Vec<f64>> = vec![Vec::new(); codec_names.len()];

    println!("# Suite 4: 4 KiB Random-Access Benchmark (`lz::rlz` vs 4 KiB-blocked LZ4 & Zstd)");
    println!();
    println!(
        "| Dataset | Codec | Ratio | Dict Build (ms) | Random Decode (ns/page) | Bandwidth (GB/s) |"
    );
    println!("| :--- | :--- | ---: | ---: | ---: | ---: |");

    for ds in &datasets {
        let num_pages = ds.data.len().div_ceil(PAGE_SIZE).max(1);
        let queries = make_random_indices(2048, num_pages, 0xA11C_E409);

        let results = [
            Some(bench_rlz(&ds.data, RlzMode::RawPak, &queries, cfg.iters)),
            Some(bench_rlz(&ds.data, RlzMode::PivcoPh, &queries, cfg.iters)),
            Some(bench_lz4_4k(&ds.data, &queries, cfg.iters)),
            bench_zstd_4k(&ds.data, false, &queries, cfg.iters),
            bench_zstd_4k(&ds.data, true, &queries, cfg.iters),
        ];

        for (i, res) in results.iter().enumerate() {
            if let Some(res) = res {
                ratios[i].push(res.ratio);
                dict_ms[i].push(res.dict_ms);
                ns_page[i].push(res.ns_per_page);
                gbs[i].push(res.gbs);
                println!(
                    "| {} | {} | {:.3}x | {:.2} | {:.0} | {:.2} |",
                    ds.name, codec_names[i], res.ratio, res.dict_ms, res.ns_per_page, res.gbs
                );
            } else {
                println!(
                    "| {} | {} | n/a | n/a | n/a | n/a |",
                    ds.name, codec_names[i]
                );
            }
        }
    }

    println!();
    println!(
        "## 4 KiB Random-Access Geometric Mean ({} datasets)",
        datasets.len()
    );
    println!();
    println!("| Codec | Ratio | Dict Build (ms) | Random Decode (ns/page) | Bandwidth (GB/s) |");
    println!("| :--- | ---: | ---: | ---: | ---: |");
    for i in 0..codec_names.len() {
        if ratios[i].is_empty() {
            println!("| {} | n/a | n/a | n/a | n/a |", codec_names[i]);
            continue;
        }
        let avg_dict = dict_ms[i].iter().sum::<f64>() / (dict_ms[i].len() as f64);
        println!(
            "| {} | {:.3}x | {:.2} | {:.0} | {:.2} |",
            codec_names[i],
            geomean(&ratios[i]),
            avg_dict,
            geomean(&ns_page[i]),
            geomean(&gbs[i])
        );
    }

    println!();
    println!("## Columnar Random Row Access (`lz::column::Column::get_row_into`)");
    println!();
    println!("| Dataset | Ratio | Random Row (ns/row) | Bandwidth (GB/s) |");
    println!("| :--- | ---: | ---: | ---: |");
    for ds in &datasets {
        let (r, ns_row, col_gbs) = bench_column_random_rows(&ds.data, cfg.iters);
        println!(
            "| {} | {:.3}x | {:.0} | {:.2} |",
            ds.name, r, ns_row, col_gbs
        );
    }
}
