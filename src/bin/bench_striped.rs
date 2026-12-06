//! Benchmark for Striped Multi-Lane LZ (`striped_lz`: 8, 16, 32 lanes with Epoch-Wavefront
//! Shared History + shared PIVCO entropy) vs `zstd -1/-3`, `Kraken-Turbo/Fast`, and `LZSSE-PIVCO`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use pivco_lz::kraken_lz::{self, DecodeScratch, KrakenOptions};
use pivco_lz::lzsse_pivco;
use pivco_lz::striped_lz::{self, StripedOptions};
use pivco_lz::warpwave_lz::{self, WarpWaveOptions};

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
    F: FnMut(&[u8]) -> Vec<u8>,
    G: FnMut(&[u8], &mut DecodeScratch) -> Vec<u8>,
{
    let mut scratch = DecodeScratch::new();
    let comp = enc_fn(input);
    let dec = dec_fn(&comp, &mut scratch);
    assert_eq!(dec, input, "roundtrip mismatch for {name}");

    let t0 = Instant::now();
    for _ in 0..enc_iters {
        let c = enc_fn(input);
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

fn main() {
    let data_dir = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("../spiraldb/pivco/.bench-data/bytes"));

    let tmp_dir = PathBuf::from("/tmp/pivco_lz_striped_bench");
    let _ = fs::create_dir_all(&tmp_dir);

    let files = [
        "hits.URL",
        "hits.Title",
        "ref.json_api.json",
        "ref.log_apache.log",
        "silesia.xml",
        "silesia.dickens",
        "silesia.sao",
    ];
    let max_bytes = 2 * 1024 * 1024;

    println!("================ STRIPED MULTI-LANE LZ (8 / 16 / 32 LANES, 2 MiB) ================");
    for fname in files {
        let path = data_dir.join(fname);
        let Ok(raw) = fs::read(&path) else { continue };
        let slice = &raw[..raw.len().min(max_bytes)];
        let tmp_path = tmp_dir.join(format!("{fname}.2m.slice"));
        let _ = fs::write(&tmp_path, slice);

        let mut rows = Vec::new();
        for lvl in [1, 3] {
            if let Some(r) = bench_zstd_cli(&tmp_path, lvl) {
                rows.push(r);
            }
        }
        rows.push(bench_rust(
            "Striped-8L (16K)",
            slice,
            5,
            30,
            |d| striped_lz::compress(d, StripedOptions::lanes8()),
            |c, _| striped_lz::decompress(c).unwrap(),
        ));
        rows.push(bench_rust(
            "Striped-16L (32K)",
            slice,
            5,
            30,
            |d| striped_lz::compress(d, StripedOptions::lanes16()),
            |c, _| striped_lz::decompress(c).unwrap(),
        ));
        rows.push(bench_rust(
            "Striped-32L (32K)",
            slice,
            5,
            30,
            |d| striped_lz::compress(d, StripedOptions::lanes32()),
            |c, _| striped_lz::decompress(c).unwrap(),
        ));
        rows.push(bench_rust(
            "WarpWave-32L (RA)",
            slice,
            5,
            30,
            |d| warpwave_lz::compress(d, WarpWaveOptions::warp32()),
            |c, _| warpwave_lz::decompress(c).unwrap(),
        ));
        rows.push(bench_rust(
            "WarpWave-8L (RA)",
            slice,
            5,
            30,
            |d| warpwave_lz::compress(d, WarpWaveOptions::simd8()),
            |c, _| warpwave_lz::decompress(c).unwrap(),
        ));
        rows.push(bench_rust(
            "Kraken-Turbo",
            slice,
            5,
            30,
            |d| kraken_lz::compress(d, KrakenOptions::turbo()),
            |c, s| kraken_lz::decompress_with_scratch(c, s).unwrap(),
        ));
        rows.push(bench_rust(
            "Kraken-Fast",
            slice,
            4,
            30,
            |d| kraken_lz::compress(d, KrakenOptions::fast()),
            |c, s| kraken_lz::decompress_with_scratch(c, s).unwrap(),
        ));
        rows.push(bench_rust(
            "LZSSE-PIVCO",
            slice,
            5,
            30,
            |d| lzsse_pivco::compress(d, true),
            |c, _| lzsse_pivco::decompress(c).unwrap(),
        ));

        println!("\n=== {fname} ({} B) ===", slice.len());
        println!(
            "{:<18} | {:>9} | {:>6} | {:>6} | {:>9} | {:>9}",
            "Codec", "Comp B", "Ratio", "Pct%", "Enc MB/s", "Dec MB/s"
        );
        println!("{}", "-".repeat(72));
        for r in &rows {
            let ratio = slice.len() as f64 / r.comp_bytes.max(1) as f64;
            let pct = 100.0 * r.comp_bytes as f64 / slice.len().max(1) as f64;
            println!(
                "{:<18} | {:>9} | {:>5.2}x | {:>5.1}% | {:>9.1} | {:>9.1}",
                r.name, r.comp_bytes, ratio, pct, r.enc_mb_s, r.dec_mb_s
            );
        }
    }
}
