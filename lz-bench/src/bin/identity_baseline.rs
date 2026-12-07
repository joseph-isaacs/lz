// SPDX-License-Identifier: Apache-2.0

//! Baseline benchmark comparing the `lz` identity scaffold against `lz4_flex`, `zstd`, and `zxc`.

use std::hint::black_box;
use std::time::Duration;

use lz::{Decoder, Encoder, Level, compress_with, decompress_into};
use lz_bench::{Dataset, bench_median, for_each_dataset, parse_bench_args, ratio, throughput_gbs};

fn main() {
    let cfg = parse_bench_args();
    println!(
        "{:<16} {:<14} {:>9} {:>11} {:>11}",
        "dataset", "codec", "ratio", "enc GB/s", "dec GB/s"
    );
    println!("{}", "-".repeat(65));

    for_each_dataset(&cfg, |ds| bench_dataset(ds, cfg.iters));
}

fn bench_dataset(ds: &Dataset, iters: usize) {
    let src = ds.data.as_slice();
    let n = src.len();
    let mut out = vec![0u8; n];
    let mut verify = vec![0u8; n];

    // 1. `lz` identity scaffold
    let mut enc = Encoder::new();
    let mut dec = Decoder::new();
    let mut wire = Vec::new();
    compress_with(src, Level::Balanced, &mut enc, &mut wire).expect("lz compress");
    let enc_dur = bench_median(1, iters, || {
        compress_with(black_box(src), Level::Balanced, &mut enc, &mut wire).expect("lz enc");
        black_box(wire.len());
    });
    let dec_dur = bench_median(1, iters, || {
        let w = decompress_into(black_box(&wire), &mut dec, &mut out).expect("lz dec");
        black_box(&out[..w]);
    });
    verify.fill(0x55);
    let w = decompress_into(&wire, &mut dec, &mut verify).expect("lz verify");
    assert_eq!(w, n);
    assert_eq!(verify.as_slice(), src);
    print_row(&ds.name, "lz-identity", n, wire.len(), enc_dur, dec_dur);

    // 2. `lz4_flex` (reused buffers for apples-to-apples comparison)
    if i32::try_from(n).is_ok() {
        let mut lz4_wire = vec![0u8; lz4_flex::block::get_maximum_output_size(n)];
        let mut lz4_len = 0usize;
        let enc_dur = bench_median(1, iters, || {
            lz4_len =
                lz4_flex::block::compress_into(black_box(src), &mut lz4_wire).expect("lz4 enc");
            black_box(lz4_len);
        });
        let dec_dur = bench_median(1, iters, || {
            let w = lz4_flex::block::decompress_into(black_box(&lz4_wire[..lz4_len]), &mut out)
                .expect("lz4 dec");
            black_box(&out[..w]);
        });
        verify.fill(0x55);
        let w = lz4_flex::block::decompress_into(&lz4_wire[..lz4_len], &mut verify)
            .expect("lz4 verify");
        assert_eq!(w, n);
        assert_eq!(verify.as_slice(), src);
        print_row(&ds.name, "lz4_flex", n, lz4_len, enc_dur, dec_dur);
    }

    // 3. `zxc-default`
    let zxc_opts = zxc::CompressOptions::with_level(zxc::Level::Default);
    let zxc_dec_opts = zxc::DecompressOptions::default();
    let mut zxc_wire = vec![0u8; zxc::compress_bound(n)];
    let mut zxc_len = 0usize;
    let enc_dur = bench_median(1, iters, || {
        zxc_len = zxc::compress_to(black_box(src), &mut zxc_wire, &zxc_opts).expect("zxc enc");
        black_box(zxc_len);
    });
    let dec_dur = bench_median(1, iters, || {
        let w = zxc::decompress_to(black_box(&zxc_wire[..zxc_len]), &mut out, &zxc_dec_opts)
            .expect("zxc dec");
        black_box(&out[..w]);
    });
    verify.fill(0x55);
    let w =
        zxc::decompress_to(&zxc_wire[..zxc_len], &mut verify, &zxc_dec_opts).expect("zxc verify");
    assert_eq!(w, n);
    assert_eq!(verify.as_slice(), src);
    print_row(&ds.name, "zxc-default", n, zxc_len, enc_dur, dec_dur);

    // 4. `zstd-3`
    let mut cctx = zstd::bulk::Compressor::new(3).expect("zstd comp");
    let mut dctx = zstd::bulk::Decompressor::new().expect("zstd decomp");
    let mut zstd_wire = vec![0u8; zstd::zstd_safe::compress_bound(n)];
    let mut zstd_len = 0usize;
    let enc_dur = bench_median(1, iters, || {
        zstd_len = cctx
            .compress_to_buffer(black_box(src), &mut zstd_wire)
            .expect("zstd enc");
        black_box(zstd_len);
    });
    let dec_dur = bench_median(1, iters, || {
        let w = dctx
            .decompress_to_buffer(black_box(&zstd_wire[..zstd_len]), &mut out)
            .expect("zstd dec");
        black_box(&out[..w]);
    });
    verify.fill(0x55);
    let w = dctx
        .decompress_to_buffer(&zstd_wire[..zstd_len], &mut verify)
        .expect("zstd verify");
    assert_eq!(w, n);
    assert_eq!(verify.as_slice(), src);
    print_row(&ds.name, "zstd-3", n, zstd_len, enc_dur, dec_dur);
}

fn print_row(
    dataset: &str,
    codec: &str,
    raw_len: usize,
    wire_len: usize,
    enc_dur: Duration,
    dec_dur: Duration,
) {
    println!(
        "{:<16} {:<14} {:>8.3}x {:>11.2} {:>11.2}",
        dataset,
        codec,
        ratio(raw_len, wire_len),
        throughput_gbs(raw_len, enc_dur),
        throughput_gbs(raw_len, dec_dur),
    );
}
