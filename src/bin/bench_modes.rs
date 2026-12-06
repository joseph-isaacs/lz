//! Head-to-head benchmark (v2): Mode A (Superblock 16K random access) & Mode B (Kraken-PIVCO Fast/Dense)
//! vs `zstd -1`, `zstd -3`, `zstd -12`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use pivco_lz::fsst12_pivco;
use pivco_lz::kraken_lz::{self, DecodeScratch, KrakenLevel, KrakenOptions};
use pivco_lz::superblock_lz::{self, SuperblockOptions, SuperblockReader};

struct Row {
    name: String,
    comp_bytes: usize,
    enc_mb_s: f64,
    dec_mb_s: f64,
    note: String,
}

fn bench_rust<F, G>(
    name: &str,
    input: &[u8],
    iters: usize,
    mut enc_fn: F,
    mut dec_fn: G,
) -> Row
where
    F: FnMut(&[u8]) -> (Vec<u8>, String),
    G: FnMut(&[u8], &mut DecodeScratch) -> Vec<u8>,
{
    let mut scratch = DecodeScratch::new();
    let (comp, note) = enc_fn(input);
    let dec = dec_fn(&comp, &mut scratch);
    assert_eq!(dec, input, "roundtrip mismatch for {name}");

    let t0 = Instant::now();
    for _ in 0..iters {
        let (c, _) = enc_fn(input);
        std::hint::black_box(c);
    }
    let enc_s = t0.elapsed().as_secs_f64() / iters as f64;

    let dec_iters = (iters * 6).max(12);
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
        note,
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
        note: String::new(),
    })
}

fn main() {
    let default_dir = PathBuf::from("/Users/joeisaacs/git/spiraldb/pivco/.bench-data/bytes");
    let args: Vec<String> = env::args().skip(1).collect();

    let files: Vec<PathBuf> = if args.is_empty() {
        [
            "hits.URL",
            "hits.Title",
            "ref.json_api.json",
            "ref.log_apache.log",
            "silesia.xml",
            "silesia.dickens",
            "silesia.sao",
        ]
        .iter()
        .map(|f| default_dir.join(f))
        .filter(|p| p.exists())
        .collect()
    } else {
        args.into_iter().map(PathBuf::from).collect()
    };

    let tmp_path = PathBuf::from("/tmp/pivco_lz_bench_slice.bin");

    for path in files {
        let full = fs::read(&path).expect("read file");
        let input = &full[..full.len().min(2 * 1024 * 1024)];
        fs::write(&tmp_path, input).expect("write tmp");
        let fname = path.file_name().unwrap().to_string_lossy();
        let iters = if input.len() >= 1024 * 1024 { 2 } else { 5 };

        println!(
            "\n=== {} ({:.1} KiB) ===",
            fname,
            input.len() as f64 / 1024.0
        );
        println!(
            "{:<24} {:>10} {:>7} {:>10} {:>10}  {}",
            "Codec", "Size (B)", "Ratio", "Enc MB/s", "Dec MB/s", "Notes"
        );
        println!("{}", "-".repeat(104));

        let mut rows = Vec::new();
        for lvl in [1, 3, 12] {
            if let Some(r) = bench_zstd_cli(&tmp_path, lvl) {
                rows.push(r);
            }
        }

        // Mode B: Kraken-Fast (sliding 4M window)
        rows.push(bench_rust(
            "ModeB: Fast (v7)",
            input,
            iters,
            |d| {
                let (c, s) = kraken_lz::compress_with_stats(d, KrakenOptions::fast());
                (
                    c,
                    format!(
                        "cmd={} lit={} off={} ext={}",
                        s.cmd_bytes, s.lit_bytes, s.off_bytes, s.extra_len_bytes
                    ),
                )
            },
            |c, sc| kraken_lz::decompress_with_scratch(c, sc).unwrap(),
        ));

        // Mode B: Kraken-Dense (2-pass empirical DP + sub-lits + 4M window)
        rows.push(bench_rust(
            "ModeB: Dense (v7)",
            input,
            1,
            |d| {
                let (c, s) = kraken_lz::compress_with_stats(d, KrakenOptions::dense());
                (
                    c,
                    format!(
                        "sub={}/{} cmd={} lit={} off={} ext={}",
                        s.sub_lit_chunks,
                        s.chunks,
                        s.cmd_bytes,
                        s.lit_bytes,
                        s.off_bytes,
                        s.extra_len_bytes
                    ),
                )
            },
            |c, sc| kraken_lz::decompress_with_scratch(c, sc).unwrap(),
        ));

        // Mode A: Superblock 16K (with 16K dict) + random-access latency with reusable scratch
        let sb_opts = SuperblockOptions {
            block_size: 16 * 1024,
            blocks_per_superblock: 16,
            dict_size: 16 * 1024,
            level: KrakenLevel::Fast,
        };
        let sb_comp = superblock_lz::compress(input, sb_opts);
        let sb_reader = SuperblockReader::from_bytes(&sb_comp).unwrap();
        let nblks = sb_reader.num_blocks();
        let mut ra_scratch = DecodeScratch::new();
        let ra_iters = 100usize;
        let t_ra = Instant::now();
        for i in 0..ra_iters {
            let b = sb_reader
                .decompress_block_with_scratch((i * 7) % nblks, &mut ra_scratch)
                .unwrap();
            std::hint::black_box(b);
        }
        let ra_us = t_ra.elapsed().as_secs_f64() * 1e6 / ra_iters as f64;

        rows.push(bench_rust(
            "ModeA: SB-16K (v7)",
            input,
            iters,
            |d| {
                (
                    superblock_lz::compress(d, sb_opts),
                    format!("16K random-access={ra_us:.1} µs"),
                )
            },
            |c, sc| {
                SuperblockReader::from_bytes(c)
                    .unwrap()
                    .decompress_all_with_scratch(sc)
                    .unwrap()
            },
        ));

        rows.push(bench_rust(
            "OptFSST12+PIVCO",
            input,
            1,
            |d| (fsst12_pivco::compress(d), "zero-chain 4K-sym DP".into()),
            |c, _sc| fsst12_pivco::decompress(c).unwrap(),
        ));

        for r in rows {
            let ratio = input.len() as f64 / r.comp_bytes.max(1) as f64;
            println!(
                "{:<24} {:>10} {:>6.2}x {:>10.1} {:>10.1}  {}",
                r.name, r.comp_bytes, ratio, r.enc_mb_s, r.dec_mb_s, r.note
            );
        }
    }
    let _ = fs::remove_file(&tmp_path);
}
