//! Broad 16-dataset real-world corpus benchmark:
//! `zstd -3 / -12 / -19` vs `Kraken-Fast`, `Kraken-FastOpt`, `Kraken-Dense`, `Kraken-Beam4`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use pivco_lz::kraken_lz::{self, DecodeScratch, EncodeScratch, KrakenOptions};

struct Row {
    name: String,
    comp_bytes: usize,
    enc_mb_s: f64,
    dec_mb_s: f64,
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

fn bench_kraken(name: &str, input: &[u8], opts: KrakenOptions) -> Row {
    let mut enc_s_buf = EncodeScratch::new();
    let mut dec_s_buf = DecodeScratch::new();
    // Warm up reusable scratch (fair comparison vs `zstd -b`, which pre-allocates ZSTD_CCtx!)
    let comp = kraken_lz::compress_with_scratch(input, opts, &mut enc_s_buf);
    let dec = kraken_lz::decompress_with_scratch(&comp, &mut dec_s_buf).unwrap();
    assert_eq!(dec, input, "roundtrip mismatch for {name}");

    let t0 = Instant::now();
    let c2 = kraken_lz::compress_with_scratch(input, opts, &mut enc_s_buf);
    std::hint::black_box(&c2);
    let enc_s = t0.elapsed().as_secs_f64();

    let dec_iters = 4usize;
    let t1 = Instant::now();
    for _ in 0..dec_iters {
        let d = kraken_lz::decompress_with_scratch(&comp, &mut dec_s_buf).unwrap();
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

fn main() {
    let data_dir = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("../spiraldb/pivco/.bench-data/bytes"));

    let tmp_dir = PathBuf::from("/tmp/pivco_lz_corpus_bench");
    let _ = fs::create_dir_all(&tmp_dir);

    let files = [
        "silesia.mozilla",
        "silesia.samba",
        "silesia.mr",
        "silesia.x-ray",
        "silesia.nci",
        "silesia.dickens",
        "silesia.xml",
        "silesia.sao",
        "ref.source_c.c",
        "ref.cat-wiki.html",
        "ref.chinese_text.txt",
        "ref.csv_numeric.csv",
        "ref.dna_fasta.fa",
        "ref.calgary_pic",
        "hits.SearchPhrase",
        "ref.cat-image.jpg",
    ];
    let max_bytes = 1024 * 1024;

    println!("================ 16-DATASET ENCODE & DECODE SPEED (MB/s, up to 1 MiB) ================");
    println!(
        "{:<20} | {:>12} | {:>12} | {:>12} | {:>12} | {:>12} | {:>12} | {:>12}",
        "Dataset", "zstd-3 E/D", "zstd-12 E/D", "zstd-19 E/D", "K-Fast E/D", "FastOpt E/D", "K-Dense E/D", "K-Beam4 E/D"
    );
    println!("{}", "-".repeat(124));

    let fmt_ed = |r: Option<&Row>| -> String {
        match r {
            Some(x) => format!("{:>5.0}/{:<6.0}", x.enc_mb_s, x.dec_mb_s),
            None => "   - / -    ".into(),
        }
    };

    for fname in files {
        let path = data_dir.join(fname);
        let Ok(raw) = fs::read(&path) else { continue };
        let slice = &raw[..raw.len().min(max_bytes)];
        let tmp_path = tmp_dir.join(format!("{fname}.1m.slice"));
        let _ = fs::write(&tmp_path, slice);

        let z3 = bench_zstd_cli(&tmp_path, 3);
        let z12 = bench_zstd_cli(&tmp_path, 12);
        let z19 = bench_zstd_cli(&tmp_path, 19);
        let kf = bench_kraken("Kraken-Fast", slice, KrakenOptions::fast());
        let kfo = bench_kraken("Kraken-FastOpt", slice, KrakenOptions::fast_opt());
        let kd = bench_kraken("Kraken-Dense", slice, KrakenOptions::dense());
        let kb = bench_kraken("Kraken-Beam4", slice, KrakenOptions::beam4());

        let _ = (&kf.name, &kfo.name, &kd.name, &kb.name, kf.comp_bytes, kfo.comp_bytes, kd.comp_bytes, kb.comp_bytes);

        println!(
            "{:<20} | {} | {} | {} | {} | {} | {} | {}",
            fname,
            fmt_ed(z3.as_ref()),
            fmt_ed(z12.as_ref()),
            fmt_ed(z19.as_ref()),
            fmt_ed(Some(&kf)),
            fmt_ed(Some(&kfo)),
            fmt_ed(Some(&kd)),
            fmt_ed(Some(&kb)),
        );
    }
}
