//! Head-to-head benchmark of 4 genuinely different general-purpose LZ paradigms vs `zstd -1/-3/-12`:
//! 1. Paradigm 1: Quad-Stream Interleaved LZ (`quad_lz`) — 4 × 64 KiB lanes interleaved on 1 core
//! 2. Paradigm 2: Branchless Fixed-Width SIMD LZ (`lzsse_pivco`) — Selkie (raw) & Mermaid (PIVCO-PH)
//! 3. Paradigm 3: ROLZ + PIVCO (`rolz_lz`) — 4-bit prev-byte context slots, zero offset stream
//! 4. Paradigm 4: K=4 Braided Beam DP Leviathan-PIVCO (`kraken_lz::beam4`) — max general-purpose ratio

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use pivco_lz::kraken_lz::{self, DecodeScratch, KrakenOptions};
use pivco_lz::{lzsse_pivco, quad_lz, rolz_lz};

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

    let tmp_path = PathBuf::from("/tmp/pivco_lz_paradigms_slice.bin");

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
            "{:<26} {:>10} {:>7} {:>10} {:>10}  {}",
            "Paradigm / Codec", "Size (B)", "Ratio", "Enc MB/s", "Dec MB/s", "Notes"
        );
        println!("{}", "-".repeat(100));

        let mut rows = Vec::new();
        for lvl in [1, 3, 12] {
            if let Some(r) = bench_zstd_cli(&tmp_path, lvl) {
                rows.push(r);
            }
        }

        // Paradigm 1: Quad-Stream Interleaved LZ
        rows.push(bench_rust(
            "P1: Quad-Stream LZ",
            input,
            iters,
            |d| (quad_lz::compress(d), "4×64K lanes interleaved on 1 core".into()),
            |c, sc| quad_lz::decompress_with_scratch(c, sc).unwrap(),
        ));

        // Paradigm 2A: Branchless Fixed-Width SIMD LZ (Selkie raw)
        rows.push(bench_rust(
            "P2a: LZSSE-Raw (Selkie)",
            input,
            iters,
            |d| (lzsse_pivco::compress(d, false), "fixed 4b/4b + u16, zero entropy".into()),
            |c, _sc| lzsse_pivco::decompress(c).unwrap(),
        ));

        // Paradigm 2B: Branchless Fixed-Width SIMD LZ (Mermaid PIVCO-PH)
        rows.push(bench_rust(
            "P2b: LZSSE-PIVCO (Merm)",
            input,
            iters,
            |d| (lzsse_pivco::compress(d, true), "fixed 4b/4b + u16 + PIVCO-PH".into()),
            |c, _sc| lzsse_pivco::decompress(c).unwrap(),
        ));

        // Paradigm 3: ROLZ + PIVCO
        rows.push(bench_rust(
            "P3: ROLZ + PIVCO",
            input,
            iters,
            |d| (rolz_lz::compress(d, true), "4-bit prev_byte slot, zero off stream".into()),
            |c, _sc| rolz_lz::decompress(c).unwrap(),
        ));

        // Paradigm 4: K=4 Braided Beam DP Leviathan-PIVCO
        rows.push(bench_rust(
            "P4: Beam4 Leviathan",
            input,
            1,
            |d| {
                let (c, s) = kraken_lz::compress_with_stats(d, KrakenOptions::beam4());
                (
                    c,
                    format!(
                        "K=4 DP lit_mod={}/{} cmd={} lit={} off={}",
                        s.sub_lit_chunks, s.chunks, s.cmd_bytes, s.lit_bytes, s.off_bytes
                    ),
                )
            },
            |c, sc| kraken_lz::decompress_with_scratch(c, sc).unwrap(),
        ));

        for r in rows {
            let ratio = input.len() as f64 / r.comp_bytes.max(1) as f64;
            println!(
                "{:<26} {:>10} {:>6.2}x {:>10.1} {:>10.1}  {}",
                r.name, r.comp_bytes, ratio, r.enc_mb_s, r.dec_mb_s, r.note
            );
        }
    }
    let _ = fs::remove_file(&tmp_path);
}
