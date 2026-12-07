//! Fair, single-threaded, in-process Pareto benchmark comparing:
//! - Zstd 1.6.0 (`zstd-safe` reusable `CCtx`/`DCtx`, pre-allocated buffers, `NbWorkers(0)`, no checksum)
//! - ZXC 1.0.3 (`zxc-compress-sys` reusable `zxc_cctx`/`zxc_dctx`, pre-allocated buffers, single-threaded, no checksum)
//! - LZPC (`pivco_lz::lzpc` reusable `Encoder`/`Decoder`, pre-allocated buffers, single-threaded, no checksum)
//!
//! Fairness guarantees (audited by Codex Fairness Reviewer):
//! - Single-threaded, checksum-free, reusable-context steady-state for ALL codecs.
//! - Full byte-for-byte roundtrip verification both before AND after timing.
//! - `black_box` applied to both input slices and written output slices.
//! - Time-based warmup + median of multiple trials; reports both GMean MiB/s and Aggregate MiB/s (TotBytes / TotTime).
//! - Fails immediately if any corpus file is missing (fixed corpus membership).

use std::env;
use std::ffi::c_void;
use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use pivco_lz::lzpc;

#[derive(Clone)]
struct BenchResult {
    codec: String,
    orig_bytes: usize,
    comp_bytes: usize,
    enc_mib_s: f64,
    dec_mib_s: f64,
    enc_secs: f64,
    dec_secs: f64,
}

/// Measure throughput fairly: time-based warmup, then `trials` independent windows each lasting
/// at least `min_window`, returning `(median MiB/s, median seconds per call)`.
fn measure_throughput<F>(bytes: usize, trials: usize, min_window: Duration, mut f: F) -> (f64, f64)
where
    F: FnMut() -> usize,
{
    // Time-based warmup (at least 1 iter and >= 10ms)
    let w0 = Instant::now();
    let warm_min = Duration::from_millis(10);
    loop {
        let n = f();
        black_box(n);
        if w0.elapsed() >= warm_min {
            break;
        }
    }

    let mut samples_s = Vec::with_capacity(trials);
    let mib = bytes as f64 / (1024.0 * 1024.0);

    for _ in 0..trials {
        let mut iters = 0usize;
        let t0 = Instant::now();
        loop {
            let n = f();
            black_box(n);
            iters += 1;
            if t0.elapsed() >= min_window {
                break;
            }
        }
        let secs_per_iter = t0.elapsed().as_secs_f64() / iters as f64;
        samples_s.push(secs_per_iter);
    }

    samples_s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_s = samples_s[samples_s.len() / 2];
    (mib / med_s, med_s)
}

fn bench_zstd(name: &str, input: &[u8], level: i32, trials: usize, min_window: Duration) -> BenchResult {
    let mut cctx = zstd_safe::CCtx::create();
    let mut dctx = zstd_safe::DCtx::create();
    cctx.set_parameter(zstd_safe::CParameter::CompressionLevel(level)).unwrap();
    cctx.set_parameter(zstd_safe::CParameter::ChecksumFlag(false)).unwrap();
    cctx.set_parameter(zstd_safe::CParameter::NbWorkers(0)).unwrap();

    let bound = zstd_safe::compress_bound(input.len());
    let mut comp_buf = vec![0u8; bound];
    let mut dec_buf = vec![0u8; input.len()];

    let init_comp_len = cctx.compress2(&mut comp_buf[..], input).unwrap();
    let init_dec_len = dctx.decompress(&mut dec_buf[..], &comp_buf[..init_comp_len]).unwrap();
    assert_eq!(init_dec_len, input.len(), "{name} init dec len mismatch");
    assert_eq!(&dec_buf[..init_dec_len], input, "{name} init roundtrip mismatch");

    let mut last_comp_len = init_comp_len;
    let (enc_mib_s, enc_secs) = measure_throughput(input.len(), trials, min_window, || {
        let n = cctx.compress2(&mut comp_buf[..], black_box(input)).unwrap();
        black_box(&comp_buf[..n]);
        last_comp_len = n;
        n
    });

    let comp_slice = comp_buf[..last_comp_len].to_vec();
    dec_buf.fill(0);
    let mut last_dec_len = 0usize;
    let (dec_mib_s, dec_secs) = measure_throughput(input.len(), trials, min_window, || {
        let n = dctx.decompress(&mut dec_buf[..], black_box(&comp_slice)).unwrap();
        black_box(&dec_buf[..n]);
        last_dec_len = n;
        n
    });
    assert_eq!(last_dec_len, input.len(), "{name} post-timing dec len mismatch");
    assert_eq!(&dec_buf[..last_dec_len], input, "{name} post-timing roundtrip mismatch");

    BenchResult {
        codec: name.to_string(),
        orig_bytes: input.len(),
        comp_bytes: last_comp_len,
        enc_mib_s,
        dec_mib_s,
        enc_secs,
        dec_secs,
    }
}

fn bench_zxc(
    name: &str,
    input: &[u8],
    level: zxc::Level,
    trials: usize,
    min_window: Duration,
) -> BenchResult {
    unsafe {
        let cctx = zxc_sys::zxc_create_cctx();
        let dctx = zxc_sys::zxc_create_dctx();
        assert!(!cctx.is_null() && !dctx.is_null(), "failed to allocate zxc ctx");
        assert_eq!(
            zxc_sys::zxc_cctx_set_param(cctx, zxc_sys::ZXC_C_LEVEL, level as i64),
            0
        );
        assert_eq!(
            zxc_sys::zxc_cctx_set_param(cctx, zxc_sys::ZXC_C_CHECKSUM, 0),
            0
        );
        assert_eq!(
            zxc_sys::zxc_dctx_set_param(dctx, zxc_sys::ZXC_D_CHECKSUM, 0),
            0
        );

        let bound = zxc::compress_bound(input.len());
        let mut comp_buf = vec![0u8; bound];
        let mut dec_buf = vec![0u8; input.len()];

        let init_c = zxc_sys::zxc_compress_cctx(
            cctx,
            input.as_ptr() as *const c_void,
            input.len(),
            comp_buf.as_mut_ptr() as *mut c_void,
            comp_buf.len(),
        );
        assert!(init_c > 0, "{name} init compress failed: {init_c}");
        let init_comp_len = init_c as usize;

        let init_d = zxc_sys::zxc_decompress_dctx(
            dctx,
            comp_buf.as_ptr() as *const c_void,
            init_comp_len,
            dec_buf.as_mut_ptr() as *mut c_void,
            dec_buf.len(),
        );
        assert_eq!(init_d as usize, input.len(), "{name} init dec len mismatch");
        assert_eq!(&dec_buf[..input.len()], input, "{name} init roundtrip mismatch");

        let mut last_comp_len = init_comp_len;
        let (enc_mib_s, enc_secs) = measure_throughput(input.len(), trials, min_window, || {
            let src = black_box(input);
            let n = zxc_sys::zxc_compress_cctx(
                cctx,
                src.as_ptr() as *const c_void,
                src.len(),
                comp_buf.as_mut_ptr() as *mut c_void,
                comp_buf.len(),
            );
            assert!(n > 0);
            let n = n as usize;
            black_box(&comp_buf[..n]);
            last_comp_len = n;
            n
        });

        let comp_slice = comp_buf[..last_comp_len].to_vec();
        dec_buf.fill(0);
        let mut last_dec_len = 0usize;
        let (dec_mib_s, dec_secs) = measure_throughput(input.len(), trials, min_window, || {
            let src = black_box(&comp_slice[..]);
            let n = zxc_sys::zxc_decompress_dctx(
                dctx,
                src.as_ptr() as *const c_void,
                src.len(),
                dec_buf.as_mut_ptr() as *mut c_void,
                dec_buf.len(),
            );
            assert!(n >= 0);
            let n = n as usize;
            black_box(&dec_buf[..n]);
            last_dec_len = n;
            n
        });

        assert_eq!(last_dec_len, input.len(), "{name} post-timing dec len mismatch");
        assert_eq!(&dec_buf[..last_dec_len], input, "{name} post-timing roundtrip mismatch");

        zxc_sys::zxc_free_cctx(cctx);
        zxc_sys::zxc_free_dctx(dctx);

        BenchResult {
            codec: name.to_string(),
            orig_bytes: input.len(),
            comp_bytes: last_comp_len,
            enc_mib_s,
            dec_mib_s,
            enc_secs,
            dec_secs,
        }
    }
}

fn bench_lzpc(
    name: &str,
    input: &[u8],
    level: lzpc::Level,
    trials: usize,
    min_window: Duration,
) -> BenchResult {
    let mut enc = lzpc::Encoder::new();
    let mut dec = lzpc::Decoder::new();
    let mut comp_buf = Vec::with_capacity(input.len() + 65536);
    let mut dec_buf = Vec::with_capacity(input.len() + 64);

    let init_comp_len = enc.compress_into(input, &mut comp_buf, level);
    let init_dec_len = dec.decompress_into(&comp_buf[..init_comp_len], &mut dec_buf).unwrap();
    assert_eq!(init_dec_len, input.len(), "{name} init dec len mismatch");
    assert_eq!(&dec_buf[..init_dec_len], input, "{name} init roundtrip mismatch");

    let mut last_comp_len = init_comp_len;
    let (enc_mib_s, enc_secs) = measure_throughput(input.len(), trials, min_window, || {
        let n = enc.compress_into(black_box(input), &mut comp_buf, level);
        black_box(&comp_buf[..n]);
        last_comp_len = n;
        n
    });

    let comp_slice = comp_buf[..last_comp_len].to_vec();
    dec_buf.fill(0);
    let mut last_dec_len = 0usize;
    let (dec_mib_s, dec_secs) = measure_throughput(input.len(), trials, min_window, || {
        let n = dec.decompress_into(black_box(&comp_slice), &mut dec_buf).unwrap();
        black_box(&dec_buf[..n]);
        last_dec_len = n;
        n
    });
    assert_eq!(last_dec_len, input.len(), "{name} post-timing dec len mismatch");
    assert_eq!(&dec_buf[..last_dec_len], input, "{name} post-timing roundtrip mismatch");

    BenchResult {
        codec: name.to_string(),
        orig_bytes: input.len(),
        comp_bytes: last_comp_len,
        enc_mib_s,
        dec_mib_s,
        enc_secs,
        dec_secs,
    }
}

fn main() {
    assert!(
        !cfg!(debug_assertions),
        "bench_lzpc must be run in --release mode!"
    );

    let args: Vec<String> = env::args().collect();
    let quick = args.iter().any(|a| a == "--quick");
    let full = args.iter().any(|a| a == "--full");
    let summary_only = args.iter().any(|a| a == "--summary");
    let profile_only = args.iter().any(|a| a == "--profile");
    let hyper_profile = args.iter().any(|a| a == "--hyper-profile");
    let data_dir = args
        .iter()
        .skip(1)
        .find(|a| !a.starts_with('-'))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("../../../spiraldb/pivco/.bench-data/bytes"));

    if hyper_profile {
        let corpus = [
            "silesia.dickens",
            "silesia.xml",
            "silesia.mozilla",
            "silesia.samba",
            "silesia.sao",
            "silesia.nci",
            "silesia.mr",
            "hits.URL",
            "hits.Title",
            "ref.json_api.json",
            "ref.log_apache.log",
            "ref.source_c.c",
            "ref.csv_numeric.csv",
            "ref.dna_fasta.fa",
            "ref.cat-wiki.html",
            "ref.gzip_random.gz",
        ];
        let max_b = if full { usize::MAX } else { 1024 * 1024 };
        let trials = 3;
        let min_w = Duration::from_millis(35);
        println!(
            "{:<18} | {:>6} | {:>5} {:>6} {:>6} | {:>5} {:>6} {:>6} | {:>3}/{:>3}/{:>3} | {:>6} {:>4} {:>5} {:>5} {:>5}",
            "Dataset", "SizeKB",
            "zxc1%", "z1Dec", "z3Dec",
            "hyp%", "hEnc", "hDec",
            "raw", "spl", "pak",
            "seqs/M", "avML", "o<16%", "ll16%", "ml32%"
        );
        println!("{}", "-".repeat(118));
        for fname in corpus {
            let raw = fs::read(data_dir.join(fname)).unwrap();
            let slice = &raw[..raw.len().min(max_b)];
            let z1 = bench_zxc("zxc-1", slice, zxc::Level::Fastest, trials, min_w);
            let z3 = bench_zxc("zxc-3", slice, zxc::Level::Default, trials, min_w);
            let hyp = bench_lzpc("lzpc-hyper", slice, lzpc::Level::Hyper, trials, min_w);
            let mut enc = lzpc::Encoder::new();
            let mut comp = Vec::new();
            enc.compress_into(slice, &mut comp, lzpc::Level::Hyper);
            // Parse chunk flags from LZPD frame (4 magic + 8 orig_len + 1 mode = 13)
            let mut pos = 13usize;
            let (mut n_raw, mut n_spl, mut n_pak) = (0usize, 0usize, 0usize);
            let (mut tot_seqs, mut tot_ml, mut n_o16, mut n_ll16, mut n_ml32) = (0usize, 0usize, 0usize, 0usize, 0usize);
            while pos < comp.len() {
                let flag = comp[pos];
                pos += 1;
                match flag {
                    0x00 => {
                        let blen = u32::from_le_bytes(comp[pos..pos + 4].try_into().unwrap()) as usize;
                        pos += 4 + blen;
                        n_raw += 1;
                    }
                    0x03 => {
                        pos += 5;
                        n_raw += 1;
                    }
                    0x06 => {
                        let off8 = comp[pos] != 0;
                        let n_seqs = u32::from_le_bytes(comp[pos + 5..pos + 9].try_into().unwrap()) as usize;
                        let lit_len = u32::from_le_bytes(comp[pos + 9..pos + 13].try_into().unwrap()) as usize;
                        let ex_len = u32::from_le_bytes(comp[pos + 13..pos + 17].try_into().unwrap()) as usize;
                        let tok_s = pos + 17;
                        let off_s = tok_s + n_seqs;
                        let off_bytes = if off8 { n_seqs } else { n_seqs * 2 };
                        for i in 0..n_seqs {
                            let t = comp[tok_s + i];
                            let ll = (t >> 4) as usize;
                            let ml = 4 + (t & 0xF) as usize;
                            let off = 1 + if off8 { comp[off_s + i] as usize } else { u16::from_le_bytes(comp[off_s + i*2..off_s + i*2 + 2].try_into().unwrap()) as usize };
                            tot_ml += ml;
                            if off < 16 { n_o16 += 1; }
                            if ll >= 15 { n_ll16 += 1; }
                            if ml >= 19 { n_ml32 += 1; }
                        }
                        tot_seqs += n_seqs;
                        pos += 17 + n_seqs + off_bytes + ex_len + lit_len;
                        n_spl += 1;
                    }
                    0x08 => {
                        let n_seqs = u32::from_le_bytes(comp[pos + 4..pos + 8].try_into().unwrap()) as usize;
                        let lit_len = u32::from_le_bytes(comp[pos + 8..pos + 12].try_into().unwrap()) as usize;
                        let ex_len = u32::from_le_bytes(comp[pos + 12..pos + 16].try_into().unwrap()) as usize;
                        let seq_s = pos + 16;
                        for i in 0..n_seqs {
                            let w = u32::from_le_bytes(comp[seq_s + i*4..seq_s + i*4 + 4].try_into().unwrap());
                            let ll = (w >> 24) as usize;
                            let ml = 4 + ((w >> 16) & 0xFF) as usize;
                            let off = 1 + (w & 0xFFFF) as usize;
                            tot_ml += ml;
                            if off < 16 { n_o16 += 1; }
                            if ll > 16 { n_ll16 += 1; }
                            if ml > 32 { n_ml32 += 1; }
                        }
                        tot_seqs += n_seqs;
                        pos += 16 + n_seqs * 4 + ex_len + lit_len;
                        n_pak += 1;
                    }
                    _ => break,
                }
            }
            let seqs_per_mib = tot_seqs as f64 / (slice.len() as f64 / (1024.0 * 1024.0));
            let denom = tot_seqs.max(1) as f64;
            println!(
                "{:<18} | {:>6} | {:>4.1}% {:>6.0} {:>6.0} | {:>4.1}% {:>6.0} {:>6.0} | {:>3}/{:>3}/{:>3} | {:>6.0} {:>4.1} {:>4.1}% {:>4.1}% {:>4.1}%",
                fname,
                slice.len() / 1024,
                100.0 * z1.comp_bytes as f64 / slice.len() as f64, z1.dec_mib_s, z3.dec_mib_s,
                100.0 * hyp.comp_bytes as f64 / slice.len() as f64, hyp.enc_mib_s, hyp.dec_mib_s,
                n_raw, n_spl, n_pak,
                seqs_per_mib,
                tot_ml as f64 / denom,
                100.0 * n_o16 as f64 / denom,
                100.0 * n_ll16 as f64 / denom,
                100.0 * n_ml32 as f64 / denom,
            );
        }
        return;
    }

    if profile_only {
        println!("=== LZPC-FAST STAGE BREAKDOWN (1 MiB slice, ms) ===");
        println!(
            "{:<18} | {:>8} | {:>8} | {:>8} | {:>7} | {:>8} || {:>8} | {:>8}",
            "Dataset", "Parse", "PivEnc", "PivDec", "Zip", "LzExec", "EncMiBs", "DecMiBs"
        );
        println!("{}", "-".repeat(94));
        for fname in [
            "silesia.dickens",
            "silesia.xml",
            "silesia.mozilla",
            "silesia.samba",
            "silesia.sao",
            "hits.URL",
            "ref.json_api.json",
            "ref.cat-wiki.html",
        ] {
            let raw = fs::read(data_dir.join(fname)).unwrap();
            let slice = &raw[..raw.len().min(1024 * 1024)];
            let mib = slice.len() as f64 / (1024.0 * 1024.0);
            let (p, pe, pd, z, lx) = lzpc::profile_stages(slice, true);
            println!(
                "{:<18} | {:>8.3} | {:>8.3} | {:>8.3} | {:>7.3} | {:>8.3} || {:>8.0} | {:>8.0}",
                fname,
                p,
                pe,
                pd,
                z,
                lx,
                mib / ((p + pe) / 1000.0),
                mib / ((pd + z + lx) / 1000.0),
            );
        }
        return;
    }

    let max_bytes: usize = if full {
        usize::MAX
    } else if quick {
        1024 * 1024
    } else {
        2 * 1024 * 1024
    };
    let trials: usize = if quick { 3 } else { 5 };
    let min_window = Duration::from_millis(if quick { 35 } else { 70 });

    let corpus = [
        "silesia.dickens",
        "silesia.xml",
        "silesia.mozilla",
        "silesia.samba",
        "silesia.sao",
        "silesia.nci",
        "silesia.mr",
        "hits.URL",
        "hits.Title",
        "ref.json_api.json",
        "ref.log_apache.log",
        "ref.source_c.c",
        "ref.csv_numeric.csv",
        "ref.dna_fasta.fa",
        "ref.cat-wiki.html",
        "ref.gzip_random.gz",
    ];

    let codec_names = [
        "zstd -1",
        "zstd -3",
        "zxc -1 (fst)",
        "zxc -3 (def)",
        "zxc -5 (cmp)",
        "zxc -6 (den)",
        "zxc -7 (ult)",
        "lzpc-hyper",
        "lzpc-hyper+",
        "lzpc-turbo",
        "lzpc-fast",
        "lzpc-default",
        "lzpc-compact",
        "lzpc-balanced",
    ];

    let mut all_results: Vec<Vec<BenchResult>> = vec![Vec::new(); codec_names.len()];

    for (file_idx, fname) in corpus.iter().enumerate() {
        let path = data_dir.join(fname);
        let raw = fs::read(&path)
            .unwrap_or_else(|e| panic!("Required corpus file missing {}: {e}", path.display()));
        let slice = &raw[..raw.len().min(max_bytes)];

        // Rotate codec evaluation order across files to reduce systematic ordering bias.
        let n_codecs = codec_names.len();
        let mut rows: Vec<Option<BenchResult>> = vec![None; n_codecs];
        for step in 0..n_codecs {
            let ci = (file_idx + step) % n_codecs;
            let r = match ci {
                0 => bench_zstd("zstd -1", slice, 1, trials, min_window),
                1 => bench_zstd("zstd -3", slice, 3, trials, min_window),
                2 => bench_zxc("zxc -1 (fst)", slice, zxc::Level::Fastest, trials, min_window),
                3 => bench_zxc("zxc -3 (def)", slice, zxc::Level::Default, trials, min_window),
                4 => bench_zxc("zxc -5 (cmp)", slice, zxc::Level::Compact, trials, min_window),
                5 => bench_zxc("zxc -6 (den)", slice, zxc::Level::Density, trials, min_window),
                6 => bench_zxc("zxc -7 (ult)", slice, zxc::Level::Ultra, trials, min_window),
                7 => bench_lzpc("lzpc-hyper", slice, lzpc::Level::Hyper, trials, min_window),
                8 => bench_lzpc("lzpc-hyper+", slice, lzpc::Level::HyperPlus, trials, min_window),
                9 => bench_lzpc("lzpc-turbo", slice, lzpc::Level::Turbo, trials, min_window),
                10 => bench_lzpc("lzpc-fast", slice, lzpc::Level::Fast, trials, min_window),
                11 => bench_lzpc("lzpc-default", slice, lzpc::Level::Default, trials, min_window),
                12 => bench_lzpc("lzpc-compact", slice, lzpc::Level::Compact, trials, min_window),
                13 => bench_lzpc("lzpc-balanced", slice, lzpc::Level::Balanced, trials, min_window),
                _ => unreachable!(),
            };
            rows[ci] = Some(r);
        }

        if !summary_only {
            println!("\n=== {} ({} B) ===", fname, slice.len());
            println!(
                "{:<15} | {:>10} | {:>6} | {:>6} | {:>10} | {:>10}",
                "Codec", "Comp B", "Ratio", "Pct%", "Enc MiB/s", "Dec MiB/s"
            );
            println!("{}", "-".repeat(72));
        }
        for (ci, r_opt) in rows.into_iter().enumerate() {
            let r = r_opt.unwrap();
            if !summary_only {
                let ratio = r.orig_bytes as f64 / r.comp_bytes.max(1) as f64;
                let pct = 100.0 * r.comp_bytes as f64 / r.orig_bytes.max(1) as f64;
                println!(
                    "{:<15} | {:>10} | {:>5.2}x | {:>5.1}% | {:>10.1} | {:>10.1}",
                    r.codec, r.comp_bytes, ratio, pct, r.enc_mib_s, r.dec_mib_s
                );
            }
            all_results[ci].push(r);
        }
    }

    let mode_label = if full {
        "FULL FILES".to_string()
    } else {
        format!("max {} KiB/file", max_bytes / 1024)
    };
    println!("\n==========================================================================================================");
    println!(
        "AGGREGATE SUMMARY ({} files, {}, single-threaded, reusable-ctx, repeated-buffer MiB/s)",
        corpus.len(),
        mode_label
    );
    println!("==========================================================================================================");
    println!(
        "{:<14} | {:>10} | {:>6} | {:>5} | {:>9} | {:>9} | {:>9} | {:>9} | {:>11} | {:>11}",
        "Codec",
        "TotComp B",
        "AggRat",
        "Pct%",
        "GMean Enc",
        "GMean Dec",
        "Agg Enc",
        "Agg Dec",
        "vs zstd-1",
        "vs zstd-3"
    );
    println!("{}", "-".repeat(115));

    let z1_g_enc = geomean(&all_results[0].iter().map(|r| r.enc_mib_s).collect::<Vec<_>>());
    let z1_g_dec = geomean(&all_results[0].iter().map(|r| r.dec_mib_s).collect::<Vec<_>>());
    let z3_g_enc = geomean(&all_results[1].iter().map(|r| r.enc_mib_s).collect::<Vec<_>>());
    let z3_g_dec = geomean(&all_results[1].iter().map(|r| r.dec_mib_s).collect::<Vec<_>>());

    for (ci, name) in codec_names.iter().enumerate() {
        let rows = &all_results[ci];
        let tot_orig: usize = rows.iter().map(|r| r.orig_bytes).sum();
        let tot_comp: usize = rows.iter().map(|r| r.comp_bytes).sum();
        let tot_mib = tot_orig as f64 / (1024.0 * 1024.0);
        let tot_enc_s: f64 = rows.iter().map(|r| r.enc_secs).sum();
        let tot_dec_s: f64 = rows.iter().map(|r| r.dec_secs).sum();
        let agg_rat = tot_orig as f64 / tot_comp.max(1) as f64;
        let pct = 100.0 * tot_comp as f64 / tot_orig.max(1) as f64;
        let g_enc = geomean(&rows.iter().map(|r| r.enc_mib_s).collect::<Vec<_>>());
        let g_dec = geomean(&rows.iter().map(|r| r.dec_mib_s).collect::<Vec<_>>());
        let a_enc = tot_mib / tot_enc_s;
        let a_dec = tot_mib / tot_dec_s;
        println!(
            "{:<14} | {:>10} | {:>5.2}x | {:>4.1}% | {:>9.1} | {:>9.1} | {:>9.1} | {:>9.1} | {:>4.2}x/{:<4.2}x | {:>4.2}x/{:<4.2}x",
            name,
            tot_comp,
            agg_rat,
            pct,
            g_enc,
            g_dec,
            a_enc,
            a_dec,
            g_enc / z1_g_enc,
            g_dec / z1_g_dec,
            g_enc / z3_g_enc,
            g_dec / z3_g_dec,
        );
    }
}

fn geomean(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let sum_ln: f64 = vals.iter().map(|v| v.max(1e-9).ln()).sum();
    (sum_ln / vals.len() as f64).exp()
}
