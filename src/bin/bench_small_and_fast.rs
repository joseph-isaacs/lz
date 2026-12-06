//! Benchmark focused on:
//! 1. Small standalone data (4 KiB, 16 KiB, 64 KiB) without huge encode time
//! 2. Fast all-round (`Turbo`, `Fast`) + fast high-ratio (`FastOpt`) + max ratio (`Dense`, `Beam4`)
//!    vs `zstd -1`, `zstd -3`, `zstd -12` on 2 MiB datasets.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use pivco_lz::kraken_lz::{self, DecodeScratch, EncodeScratch, KrakenOptions};
use pivco_lz::lzsse_pivco;

struct Row {
    name: String,
    comp_bytes: usize,
    enc_mb_s: f64,
    dec_mb_s: f64,
}

fn bench_rust<F, G>(
    name: &str,
    input: &[u8],
    enc_iters: usize,
    dec_iters: usize,
    mut enc_fn: F,
    mut dec_fn: G,
) -> Row
where
    F: FnMut(&[u8], &mut EncodeScratch) -> Vec<u8>,
    G: FnMut(&[u8], &mut DecodeScratch) -> Vec<u8>,
{
    let mut enc_scratch = EncodeScratch::new();
    let mut scratch = DecodeScratch::new();
    let comp = enc_fn(input, &mut enc_scratch);
    let dec = dec_fn(&comp, &mut scratch);
    assert_eq!(dec, input, "roundtrip mismatch for {name}");

    let t0 = Instant::now();
    for _ in 0..enc_iters {
        let c = enc_fn(input, &mut enc_scratch);
        std::hint::black_box(c);
    }
    let enc_s = t0.elapsed().as_secs_f64() / enc_iters as f64;

    let t1 = Instant::now();
    for _ in 0..dec_iters {
        let d = dec_fn(&comp, &mut scratch);
        std::hint::black_box(d);
    }
    let dec_s = t1.elapsed().as_secs_f64() / dec_iters as f64;

    let mb = input.len() as f64 / (1024.0 * 1024.0);
    Row {
        name: name.to_string(),
        comp_bytes: comp.len(),
        enc_mb_s: mb / enc_s,
        dec_mb_s: mb / dec_s,
    }
}

fn bench_zstd_cli(tmp_path: &Path, level: i32) -> Option<Row> {
    let out = Command::new("zstd")
        .arg(format!("-b{level}"))
        .arg(format!("-e{level}"))
        .arg("-i1")
        .arg(tmp_path)
        .output()
        .ok()?;
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let line = combined
        .split(['\n', '\r'])
        .rev()
        .find(|l| l.contains("->") && l.matches("MB/s").count() >= 2)?;
    let after_arrow = line.split("->").nth(1)?.trim();
    let comp_bytes: usize = after_arrow.split_whitespace().next()?.parse().ok()?;
    let parts: Vec<&str> = line.split("MB/s").collect();
    let enc_mb_s: f64 = parts[0].split(',').last()?.trim().parse().ok()?;
    let dec_mb_s: f64 = parts[1].split(',').last()?.trim().parse().ok()?;
    Some(Row {
        name: format!("zstd -{level}"),
        comp_bytes,
        enc_mb_s,
        dec_mb_s,
    })
}

fn print_table(title: &str, orig_bytes: usize, rows: &[Row]) {
    println!("\n=== {title} ({orig_bytes} B) ===");
    println!(
        "{:<18} | {:>9} | {:>6} | {:>6} | {:>9} | {:>9}",
        "Codec", "Comp B", "Ratio", "Pct%", "Enc MB/s", "Dec MB/s"
    );
    println!("{}", "-".repeat(72));
    for r in rows {
        let ratio = orig_bytes as f64 / r.comp_bytes.max(1) as f64;
        let pct = 100.0 * r.comp_bytes as f64 / orig_bytes.max(1) as f64;
        println!(
            "{:<18} | {:>9} | {:>5.2}x | {:>5.1}% | {:>9.1} | {:>9.1}",
            r.name, r.comp_bytes, ratio, pct, r.enc_mb_s, r.dec_mb_s
        );
    }
}

fn main() {
    let small_only = env::args().any(|a| a == "--small-only");
    let large_only = env::args().any(|a| a == "--large-only");
    let data_dir = env::args()
        .skip(1)
        .find(|a| !a.starts_with('-'))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("../spiraldb/pivco/.bench-data/bytes"));

    let tmp_dir = PathBuf::from("/tmp/pivco_lz_small_bench");
    let _ = fs::create_dir_all(&tmp_dir);

    if !large_only {
    println!("================ PART 1: SMALL STANDALONE BLOCKS (4K / 16K / 64K) ================");
    let small_files = [
        "hits.URL",
        "ref.json_api.json",
        "ref.log_apache.log",
        "silesia.xml",
        "silesia.dickens",
    ];
    let sizes = [
        (4 * 1024usize, "4 KiB", 200usize, 1000usize),
        (16 * 1024usize, "16 KiB", 80usize, 400usize),
        (64 * 1024usize, "64 KiB", 25usize, 150usize),
    ];

    for (sz, sz_label, enc_it, dec_it) in sizes {
        println!("\n-------------------- Block Size: {sz_label} --------------------");
        for fname in small_files {
            let path = data_dir.join(fname);
            let Ok(raw) = fs::read(&path) else { continue };
            let slice = &raw[..raw.len().min(sz)];
            let tmp_path = tmp_dir.join(format!("{fname}.{sz}.slice"));
            let _ = fs::write(&tmp_path, slice);

            let mut rows = Vec::new();
            for lvl in [1, 3, 12] {
                if let Some(r) = bench_zstd_cli(&tmp_path, lvl) {
                    rows.push(r);
                }
            }
            rows.push(bench_rust(
                "Kraken-Turbo",
                slice,
                enc_it,
                dec_it,
                |d, es| kraken_lz::compress_with_scratch(d, KrakenOptions::turbo(), es),
                |c, s| kraken_lz::decompress_with_scratch(c, s).unwrap(),
            ));
            rows.push(bench_rust(
                "Kraken-Fast",
                slice,
                enc_it,
                dec_it,
                |d, es| kraken_lz::compress_with_scratch(d, KrakenOptions::fast(), es),
                |c, s| kraken_lz::decompress_with_scratch(c, s).unwrap(),
            ));
            rows.push(bench_rust(
                "Kraken-FastOpt",
                slice,
                (enc_it / 4).max(8),
                dec_it,
                |d, es| kraken_lz::compress_with_scratch(d, KrakenOptions::fast_opt(), es),
                |c, s| kraken_lz::decompress_with_scratch(c, s).unwrap(),
            ));
            rows.push(bench_rust(
                "Kraken-Dense",
                slice,
                (enc_it / 10).max(3),
                dec_it,
                |d, es| kraken_lz::compress_with_scratch(d, KrakenOptions::dense(), es),
                |c, s| kraken_lz::decompress_with_scratch(c, s).unwrap(),
            ));

            print_table(&format!("{fname} [{sz_label}]"), slice.len(), &rows);
        }
    }

    }
    if small_only {
        return;
    }

    println!("\n================ PART 2: ALL-ROUND & HIGH-RATIO (2 MiB) ================");
    let full_files = [
        "hits.URL",
        "hits.Title",
        "ref.json_api.json",
        "ref.log_apache.log",
        "silesia.xml",
        "silesia.dickens",
        "silesia.sao",
    ];
    let max_bytes = 2 * 1024 * 1024;
    for fname in full_files {
        let path = data_dir.join(fname);
        let Ok(raw) = fs::read(&path) else { continue };
        let slice = &raw[..raw.len().min(max_bytes)];
        let tmp_path = tmp_dir.join(format!("{fname}.2m.slice"));
        let _ = fs::write(&tmp_path, slice);

        let mut rows = Vec::new();
        for lvl in [1, 3, 12] {
            if let Some(r) = bench_zstd_cli(&tmp_path, lvl) {
                rows.push(r);
            }
        }
        rows.push(bench_rust(
            "LZSSE-PIVCO",
            slice,
            5,
            30,
            |d, _| lzsse_pivco::compress(d, true),
            |c, _| lzsse_pivco::decompress(c).unwrap(),
        ));
        rows.push(bench_rust(
            "Kraken-Turbo",
            slice,
            5,
            30,
            |d, es| kraken_lz::compress_with_scratch(d, KrakenOptions::turbo(), es),
            |c, s| kraken_lz::decompress_with_scratch(c, s).unwrap(),
        ));
        rows.push(bench_rust(
            "Kraken-Fast",
            slice,
            4,
            30,
            |d, es| kraken_lz::compress_with_scratch(d, KrakenOptions::fast(), es),
            |c, s| kraken_lz::decompress_with_scratch(c, s).unwrap(),
        ));
        rows.push(bench_rust(
            "Kraken-FastOpt",
            slice,
            2,
            25,
            |d, es| kraken_lz::compress_with_scratch(d, KrakenOptions::fast_opt(), es),
            |c, s| kraken_lz::decompress_with_scratch(c, s).unwrap(),
        ));
        rows.push(bench_rust(
            "Parallel-Turbo",
            slice,
            5,
            25,
            |d, _| kraken_lz::compress_parallel(d, KrakenOptions::turbo()),
            |c, s| kraken_lz::decompress_with_scratch(c, s).unwrap(),
        ));
        rows.push(bench_rust(
            "Parallel-Fast",
            slice,
            5,
            25,
            |d, _| kraken_lz::compress_parallel(d, KrakenOptions::fast()),
            |c, s| kraken_lz::decompress_with_scratch(c, s).unwrap(),
        ));
        rows.push(bench_rust(
            "Kraken-Dense",
            slice,
            1,
            25,
            |d, es| kraken_lz::compress_with_scratch(d, KrakenOptions::dense(), es),
            |c, s| kraken_lz::decompress_with_scratch(c, s).unwrap(),
        ));

        print_table(&format!("{fname} [2 MiB]"), slice.len(), &rows);
    }
}
