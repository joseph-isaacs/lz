//! Micro-profiler: measures exact single-core breakdown of:
//! - Decode: total time vs pure `memcpy` vs PIVCO-PH entropy vs Phase-2 LZ
//! - Encode: `Kraken-Turbo` & `Kraken-Fast` vs `zstd -1` & `zstd -3`

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use pivco_lz::kraken_lz::{self, DecodeScratch, EncodeScratch, KrakenOptions};

fn bench_zstd(path: &PathBuf, lvl: i32) -> (f64, f64, f64) {
    let out = Command::new("zstd")
        .arg(format!("-b{lvl}"))
        .arg(format!("-e{lvl}"))
        .arg("-i1")
        .arg(path)
        .output()
        .unwrap();
    let combined = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let line = combined
        .split(['\n', '\r'])
        .rev()
        .find(|l| l.contains("->") && l.matches("MB/s").count() >= 2)
        .unwrap();
    let orig: f64 = fs::metadata(path).unwrap().len() as f64;
    let comp: f64 = line
        .split("->")
        .nth(1)
        .unwrap()
        .trim()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let parts: Vec<&str> = line.split("MB/s").collect();
    let enc: f64 = parts[0].split(',').last().unwrap().trim().parse().unwrap();
    let dec: f64 = parts[1].split(',').last().unwrap().trim().parse().unwrap();
    (orig / comp, enc, dec)
}

fn main() {
    let data_dir = PathBuf::from("../../../spiraldb/pivco/.bench-data/bytes");
    let stages_only = std::env::args().any(|a| a == "--stages");
    if stages_only {
        println!("=== TURBO 4-STAGE BREAKDOWN (1 MiB slice, ms & effective MB/s) ===");
        println!(
            "{:<18} | {:>10} | {:>10} | {:>10} | {:>10} || {:>9} | {:>9}",
            "Dataset", "Parse ms", "PivEnc ms", "PivDec ms", "LzExec ms", "TotEncMBs", "TotDecMBs"
        );
        println!("{}", "-".repeat(94));
        for fname in [
            "hits.URL",
            "hits.Title",
            "ref.json_api.json",
            "ref.log_apache.log",
            "silesia.xml",
            "silesia.dickens",
        ] {
            let Ok(raw) = fs::read(data_dir.join(fname)) else { continue };
            let slice = &raw[..raw.len().min(1024 * 1024)];
            let mb = slice.len() as f64 / (1024.0 * 1024.0);
            let (p, pe, pd, lx) = kraken_lz::profile_turbo_stages(slice);
            println!(
                "{:<18} | {:>10.3} | {:>10.3} | {:>10.3} | {:>10.3} || {:>9.0} | {:>9.0}",
                fname,
                p,
                pe,
                pd,
                lx,
                mb / ((p + pe) / 1000.0),
                mb / ((pd + lx) / 1000.0),
            );
        }
        return;
    }

    let tmp_dir = PathBuf::from("/tmp/pivco_lz_profile");
    let _ = fs::create_dir_all(&tmp_dir);
    let files = [
        "hits.URL",
        "hits.Title",
        "ref.json_api.json",
        "ref.log_apache.log",
        "silesia.xml",
        "silesia.dickens",
    ];
    let max_bytes = 2 * 1024 * 1024;

    println!(
        "{:<18} | {:>19} | {:>19} | {:>19} | {:>19}",
        "Dataset", "zstd-1 (R/E/D)", "Turbo (R/E/D)", "zstd-3 (R/E/D)", "Fast (R/E/D)"
    );
    println!("{}", "-".repeat(106));

    let mut es = EncodeScratch::new();
    let mut ds = DecodeScratch::new();
    let mut dec_buf = Vec::with_capacity(max_bytes + 64);

    for fname in files {
        let Ok(raw) = fs::read(data_dir.join(fname)) else { continue };
        let slice = &raw[..raw.len().min(max_bytes)];
        let tmp = tmp_dir.join(fname);
        let _ = fs::write(&tmp, slice);
        let mb = slice.len() as f64 / (1024.0 * 1024.0);

        let (z1r, z1e, z1d) = bench_zstd(&tmp, 1);
        let (z3r, z3e, z3d) = bench_zstd(&tmp, 3);

        // Warmup + time Turbo (zero-alloc reusable output buffer, apples-to-apples with zstd -b!)
        let ct = kraken_lz::compress_with_scratch(slice, KrakenOptions::turbo(), &mut es);
        let _ = kraken_lz::decompress_into_with_scratch(&ct, &mut dec_buf, &mut ds).unwrap();
        assert_eq!(&dec_buf[..slice.len()], slice, "Turbo mismatch on {fname}");
        let t0 = Instant::now();
        for _ in 0..8 {
            let c = kraken_lz::compress_with_scratch(slice, KrakenOptions::turbo(), &mut es);
            std::hint::black_box(c);
        }
        let te = mb / (t0.elapsed().as_secs_f64() / 8.0);
        let t1 = Instant::now();
        for _ in 0..30 {
            let n = kraken_lz::decompress_into_with_scratch(&ct, &mut dec_buf, &mut ds).unwrap();
            std::hint::black_box(n);
        }
        let td = mb / (t1.elapsed().as_secs_f64() / 30.0);
        let tr = slice.len() as f64 / ct.len() as f64;

        // Warmup + time Fast
        let cf = kraken_lz::compress_with_scratch(slice, KrakenOptions::fast(), &mut es);
        let _ = kraken_lz::decompress_into_with_scratch(&cf, &mut dec_buf, &mut ds).unwrap();
        assert_eq!(&dec_buf[..slice.len()], slice, "Fast mismatch on {fname}");
        let t2 = Instant::now();
        for _ in 0..6 {
            let c = kraken_lz::compress_with_scratch(slice, KrakenOptions::fast(), &mut es);
            std::hint::black_box(c);
        }
        let fe = mb / (t2.elapsed().as_secs_f64() / 6.0);
        let t3 = Instant::now();
        for _ in 0..30 {
            let n = kraken_lz::decompress_into_with_scratch(&cf, &mut dec_buf, &mut ds).unwrap();
            std::hint::black_box(n);
        }
        let fd = mb / (t3.elapsed().as_secs_f64() / 30.0);
        let fr = slice.len() as f64 / cf.len() as f64;

        println!(
            "{:<18} | {:>5.2}x/{:>4.0}/{:<5.0} | {:>5.2}x/{:>4.0}/{:<5.0} | {:>5.2}x/{:>4.0}/{:<5.0} | {:>5.2}x/{:>4.0}/{:<5.0}",
            fname, z1r, z1e, z1d, tr, te, td, z3r, z3e, z3d, fr, fe, fd
        );
    }
}
