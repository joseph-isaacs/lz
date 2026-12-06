//! Benchmark runner comparing PIVCO-only, Option 1 (SeqLZ), Option 2 (WaveletLZ),
//! Option 3A (FSST+PIVCO), and Option 3B (ChunkDict+PIVCO) on real datasets.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use pivco::ByteOptions;
use pivco_lz::{chunk_dict_lz, fsst_pivco, seq_lz, wavelet_lz};

struct BenchResult {
    name: &'static str,
    comp_bytes: usize,
    enc_mb_s: f64,
    dec_mb_s: f64,
    detail: String,
}

fn bench_codec<F, G>(
    name: &'static str,
    input: &[u8],
    iters: usize,
    mut enc_fn: F,
    mut dec_fn: G,
) -> BenchResult
where
    F: FnMut(&[u8]) -> (Vec<u8>, String),
    G: FnMut(&[u8]) -> Vec<u8>,
{
    // Warmup + correctness check
    let (comp, detail) = enc_fn(input);
    let dec = dec_fn(&comp);
    assert_eq!(dec, input, "roundtrip mismatch for {name}");

    let t0 = Instant::now();
    for _ in 0..iters {
        let (c, _) = enc_fn(input);
        std::hint::black_box(c);
    }
    let enc_secs = t0.elapsed().as_secs_f64() / iters as f64;

    let dec_iters = (iters * 3).max(5);
    let t1 = Instant::now();
    for _ in 0..dec_iters {
        let d = dec_fn(&comp);
        std::hint::black_box(d);
    }
    let dec_secs = t1.elapsed().as_secs_f64() / dec_iters as f64;

    let mb = input.len() as f64 / (1024.0 * 1024.0);
    BenchResult {
        name,
        comp_bytes: comp.len(),
        enc_mb_s: mb / enc_secs,
        dec_mb_s: mb / dec_secs,
        detail,
    }
}

fn main() {
    let default_dir = PathBuf::from("/Users/joeisaacs/git/spiraldb/pivco/.bench-data/bytes");
    let args: Vec<String> = env::args().skip(1).collect();

    let files: Vec<PathBuf> = if args.is_empty() {
        [
            "hits.URL",
            "hits.Title",
            "hits.SearchPhrase",
            "hits.MobilePhoneModel",
            "ref.json_api.json",
            "ref.log_apache.log",
            "ref.cat-wiki.html",
            "ref.csv_numeric.csv",
            "ref.source_c.c",
            "silesia.xml",
        ]
        .iter()
        .map(|f| default_dir.join(f))
        .filter(|p| p.exists())
        .collect()
    } else {
        args.into_iter().map(PathBuf::from).collect()
    };

    if files.is_empty() {
        eprintln!("No benchmark files found. Pass file paths as arguments.");
        std::process::exit(1);
    }

    for path in files {
        let full = fs::read(&path).expect("failed to read benchmark file");
        // Cap at 2 MiB per file so the full matrix runs in a few seconds
        let input = &full[..full.len().min(2 * 1024 * 1024)];
        let fname = path.file_name().unwrap().to_string_lossy();
        let iters = if input.len() >= 1024 * 1024 { 3 } else { 8 };

        println!(
            "\n=== {} ({:.1} KiB) ===",
            fname,
            input.len() as f64 / 1024.0
        );
        println!(
            "{:<22} {:>10} {:>7} {:>10} {:>10}  {}",
            "Codec", "Size (B)", "Ratio", "Enc MB/s", "Dec MB/s", "Breakdown"
        );
        println!("{}", "-".repeat(96));

        let results = vec![
            bench_codec(
                "pivco-bytes (PHA)",
                input,
                iters,
                |d| {
                    let c = pivco::compress_bytes(d, ByteOptions::pha()).unwrap();
                    (c, String::new())
                },
                |c| pivco::decompress_bytes(c).unwrap(),
            ),
            bench_codec(
                "1: SeqLZ (off>=1)",
                input,
                iters,
                |d| {
                    let (c, s) = seq_lz::compress_with_stats(
                        d,
                        seq_lz::SeqLzOptions {
                            min_offset: 1,
                            ..Default::default()
                        },
                    );
                    (
                        c,
                        format!(
                            "lit={} ll={} ml={} of={}",
                            s.literals_bytes, s.lit_len_bytes, s.match_len_bytes, s.offset_bytes
                        ),
                    )
                },
                |c| seq_lz::decompress(c).unwrap(),
            ),
            bench_codec(
                "1: SeqLZ (off>=16)",
                input,
                iters,
                |d| {
                    let (c, s) = seq_lz::compress_with_stats(
                        d,
                        seq_lz::SeqLzOptions {
                            min_offset: 16,
                            ..Default::default()
                        },
                    );
                    (
                        c,
                        format!(
                            "lit={} ll={} ml={} of={}",
                            s.literals_bytes, s.lit_len_bytes, s.match_len_bytes, s.offset_bytes
                        ),
                    )
                },
                |c| seq_lz::decompress(c).unwrap(),
            ),
            bench_codec(
                "2: WaveletLZ (off>=16)",
                input,
                iters,
                |d| {
                    let (c, s) = wavelet_lz::compress_with_stats(
                        d,
                        wavelet_lz::WaveletLzOptions {
                            min_offset: 16,
                            ..Default::default()
                        },
                    );
                    (
                        c,
                        format!(
                            "bm={} lit={} ml={} of={}",
                            s.is_match_bytes, s.literals_bytes, s.match_len_bytes, s.offset_bytes
                        ),
                    )
                },
                |c| wavelet_lz::decompress(c).unwrap(),
            ),
            bench_codec(
                "3A: FSST+PIVCO",
                input,
                iters,
                |d| {
                    let (c, s) = fsst_pivco::compress_with_stats(
                        d,
                        fsst_pivco::FsstPivcoOptions::default(),
                    );
                    (
                        c,
                        format!(
                            "dict={} codes={} esc={} (n_codes={})",
                            s.dict_bytes, s.codes_bytes, s.escaped_bytes, s.num_codes
                        ),
                    )
                },
                |c| fsst_pivco::decompress(c).unwrap(),
            ),
            bench_codec(
                "3B: ChunkDict16K+PIVCO",
                input,
                iters,
                |d| {
                    let (c, s) = chunk_dict_lz::compress_with_stats(
                        d,
                        chunk_dict_lz::ChunkDictOptions::default(),
                    );
                    (
                        c,
                        format!(
                            "dict={} lit={} ll={} ml={} do={}",
                            s.dict_bytes,
                            s.literals_bytes,
                            s.lit_len_bytes,
                            s.match_len_bytes,
                            s.dict_off_bytes
                        ),
                    )
                },
                |c| chunk_dict_lz::decompress(c).unwrap(),
            ),
        ];

        for r in results {
            let ratio = input.len() as f64 / r.comp_bytes.max(1) as f64;
            println!(
                "{:<22} {:>10} {:>6.2}x {:>10.1} {:>10.1}  {}",
                r.name, r.comp_bytes, ratio, r.enc_mb_s, r.dec_mb_s, r.detail
            );
        }
    }
}
