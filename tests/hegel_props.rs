// SPDX-License-Identifier: Apache-2.0

//! Property-based tests for `lz` powered by [`hegeltest`].

#![allow(clippy::tests_outside_test_module)]

use hegel::Hegel;
use hegel::TestCase;
use hegel::generators as gs;
use lz::{
    Decoder, Encoder, Level, Prefilter, compress, compress_with, decompress, decompress_into,
};

fn hegel_settings() -> hegel::Settings {
    let cases = std::env::var("HEGEL_TEST_CASES")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(50);
    hegel::Settings::new().test_cases(cases)
}

#[test]
fn prop_pvlz_roundtrip_all_levels() {
    let levels = [
        Level::Warp,
        Level::Hyper,
        Level::Turbo,
        Level::Sprint,
        Level::Rapid,
        Level::RapidOpt,
        Level::Fast,
        Level::Balanced,
        Level::High,
        Level::Optimal,
        Level::Ultra,
    ];

    Hegel::new(|tc: TestCase| {
        let input = tc.draw(gs::binary().max_size(16_384));
        let level = levels[tc.draw(
            gs::integers::<usize>()
                .min_value(0)
                .max_value(levels.len() - 1),
        )];

        let wire = compress(&input, level).expect("compress must succeed");
        let decoded = decompress(&wire).expect("decompress must succeed");
        assert_eq!(decoded, input);

        let mut enc = Encoder::new();
        let mut dec = Decoder::new();
        let mut wire2 = Vec::new();
        compress_with(&input, level, &mut enc, &mut wire2).expect("compress_with must succeed");
        assert_eq!(wire2, wire);

        let mut dst = vec![0u8; input.len()];
        let n = decompress_into(&wire2, &mut dec, &mut dst).expect("decompress_into must succeed");
        assert_eq!(n, input.len());
        assert_eq!(dst, input);
    })
    .settings(hegel_settings())
    .run();
}

#[test]
fn prop_malformed_inputs_never_panic() {
    let levels = [
        Level::Warp,
        Level::Hyper,
        Level::Turbo,
        Level::Sprint,
        Level::Rapid,
        Level::RapidOpt,
        Level::Fast,
        Level::Balanced,
        Level::High,
        Level::Optimal,
        Level::Ultra,
    ];
    let payload = b"The quick brown fox jumps over the lazy dog.\n".repeat(64);
    let seeds: Vec<Vec<u8>> = levels
        .iter()
        .map(|&lvl| compress(&payload, lvl).expect("seed compress"))
        .collect();

    Hegel::new(|tc: TestCase| {
        let wire = if tc.draw(gs::booleans()) {
            let idx = tc.draw(
                gs::integers::<usize>()
                    .min_value(0)
                    .max_value(seeds.len() - 1),
            );
            let mut v = seeds[idx].clone();
            let flips = tc.draw(gs::integers::<usize>().min_value(1).max_value(6));
            for _ in 0..flips {
                let pos = tc.draw(gs::integers::<usize>().min_value(0).max_value(v.len() - 1));
                v[pos] ^= tc.draw(gs::integers::<u8>().min_value(1).max_value(255));
            }
            if tc.draw(gs::booleans()) {
                let cut = tc.draw(gs::integers::<usize>().min_value(0).max_value(v.len()));
                v.truncate(cut);
            }
            v
        } else {
            tc.draw(gs::binary().max_size(512))
        };

        let _ = decompress(&wire);
        let mut dec = Decoder::new();
        let mut buf = [0u8; 64];
        let _ = decompress_into(&wire, &mut dec, &mut buf);
    })
    .settings(hegel_settings())
    .run();
}

#[test]
fn prop_prefilters_roundtrip() {
    let prefilters = [
        Prefilter::None,
        Prefilter::T2d,
        Prefilter::E8E9,
        Prefilter::TransposeStride(0),
        Prefilter::TransposeStride(1),
        Prefilter::TransposeStride(4),
        Prefilter::TransposeStride(8),
        Prefilter::TransposeStride(16),
        Prefilter::TransposeStride(28),
    ];

    Hegel::new(|tc: TestCase| {
        let input = tc.draw(gs::binary().max_size(16_384));
        let pf = prefilters[tc.draw(
            gs::integers::<usize>()
                .min_value(0)
                .max_value(prefilters.len() - 1),
        )];
        let mut filtered = Vec::new();
        let mut scratch = Vec::new();
        pf.apply_into(&input, &mut filtered);
        assert_eq!(filtered.len(), input.len());
        pf.undo_in_place(&mut filtered, &mut scratch);
        assert_eq!(filtered, input);
    })
    .settings(hegel_settings())
    .run();
}

#[test]
fn prop_transform_split_execute_and_corrupt_streams() {
    use lz::transform::{
        LzStreamsBuf, LzStreamsRef, MatchMode, StreamData, StreamKind, execute, execute_with,
        split_into,
    };

    let modes = [MatchMode::Fast, MatchMode::Balanced, MatchMode::Optimal];
    Hegel::new(|tc: TestCase| {
        let input = tc.draw(gs::binary().max_size(16_384));
        let mode = modes[tc.draw(
            gs::integers::<usize>()
                .min_value(0)
                .max_value(modes.len() - 1),
        )];
        let mut buf = LzStreamsBuf::new();
        split_into(&input, mode, &mut buf);
        assert_eq!(buf.decoded_len(), input.len());

        let mut out = vec![0u8; input.len()];
        execute(buf.as_ref(), &mut out).expect("transform::execute must succeed");
        assert_eq!(out, input);

        // Hybrid zero-copy + pivco decode
        let lit_len = buf.literals().len();
        let num_seqs = buf.num_seqs();
        let lit_wire =
            pivco::compress_bytes(buf.literals(), pivco::ByteOptions::pha()).expect("lit pha");
        let tok_wire =
            pivco::compress_bytes(buf.tokens(), pivco::ByteOptions::ph()).expect("tok ph");
        let hi_wire =
            pivco::compress_bytes(buf.offsets_hi(), pivco::ByteOptions::ph()).expect("hi ph");
        let mut scratch = LzStreamsBuf::new();
        let mut out_hybrid = vec![0u8; input.len()];
        execute_with(
            num_seqs,
            &mut scratch,
            &mut out_hybrid,
            |kind, dst| match kind {
                StreamKind::Literals => {
                    dst.resize(lit_len, 0);
                    Ok(StreamData::Decoded(pivco::decompress_bytes_into(
                        &lit_wire, dst,
                    )?))
                }
                StreamKind::Tokens => {
                    dst.resize(num_seqs, 0);
                    Ok(StreamData::Decoded(pivco::decompress_bytes_into(
                        &tok_wire, dst,
                    )?))
                }
                StreamKind::OffsetsLo => Ok(StreamData::Borrowed(buf.offsets_lo())),
                StreamKind::OffsetsHi => {
                    dst.resize(num_seqs, 0);
                    Ok(StreamData::Decoded(pivco::decompress_bytes_into(
                        &hi_wire, dst,
                    )?))
                }
                StreamKind::ExtraLit => Ok(StreamData::Borrowed(buf.extra_lit())),
                StreamKind::ExtraMl => Ok(StreamData::Borrowed(buf.extra_ml())),
            },
        )
        .expect("transform::execute_with must succeed");
        assert_eq!(out_hybrid, input);

        // Corrupt arbitrary LzStreamsRef must never panic or UB
        let c_seqs = tc.draw(gs::integers::<usize>().min_value(0).max_value(32));
        let c_lits = tc.draw(gs::binary().max_size(128));
        let c_toks = tc.draw(gs::binary().min_size(c_seqs).max_size(c_seqs));
        let c_lo = tc.draw(gs::binary().min_size(c_seqs).max_size(c_seqs));
        let c_hi = tc.draw(gs::binary().min_size(c_seqs).max_size(c_seqs));
        let c_elit = tc.draw(gs::binary().max_size(32));
        let c_eml = tc.draw(gs::binary().max_size(32));
        let mut c_dst = vec![0u8; tc.draw(gs::integers::<usize>().min_value(0).max_value(256))];
        let _ = execute(
            LzStreamsRef {
                literals: &c_lits,
                tokens: &c_toks,
                offsets_lo: &c_lo,
                offsets_hi: &c_hi,
                extra_lit: &c_elit,
                extra_ml: &c_eml,
                num_seqs: c_seqs,
            },
            &mut c_dst,
        );
    })
    .settings(hegel_settings())
    .run();
}

#[test]
fn transform_crosses_64k_unchecked_offset_boundary() {
    use lz::transform::{LzStreamsBuf, MatchMode, execute, split_into};

    let mut input = Vec::with_capacity(80_000);
    for i in 0u32..2_000 {
        input.extend_from_slice(
            format!("{{\"seq\":{i},\"tag\":\"alpha_{}\",\"ok\":true}}\n", i % 19).as_bytes(),
        );
    }
    assert!(input.len() > 65_536);

    let mut buf = LzStreamsBuf::new();
    for mode in [MatchMode::Fast, MatchMode::Balanced, MatchMode::Optimal] {
        split_into(&input, mode, &mut buf);
        let mut out = vec![0u8; input.len()];
        execute(buf.as_ref(), &mut out).expect("execute > 64 KiB must succeed");
        assert_eq!(out, input);
    }
}

#[test]
fn prop_rlz_roundtrip_and_random_pages() {
    use lz::rlz::{PAGE_SIZE, RlzArchive, RlzMode, RlzScratch};

    Hegel::new(|tc: TestCase| {
        let input = tc.draw(gs::binary().max_size(24_576));
        for mode in [RlzMode::RawPak, RlzMode::PivcoPh] {
            let archive = RlzArchive::compress(&input, mode).expect("RLZ compress must succeed");
            let wire = archive.into_bytes();
            let parsed = RlzArchive::from_bytes(wire).expect("RLZ from_bytes must succeed");
            assert_eq!(parsed.decompressed_len(), input.len());
            assert_eq!(parsed.num_pages(), input.len().div_ceil(PAGE_SIZE));
            assert_eq!(parsed.decompress_all().expect("RLZ decompress_all"), input);

            let mut scratch = RlzScratch::new();
            let mut page_buf = Vec::new();
            for p in 0..parsed.num_pages() {
                let n = parsed
                    .decompress_page_into(p, &mut scratch, &mut page_buf)
                    .expect("RLZ decompress_page_into");
                let start = p * PAGE_SIZE;
                let end = (start + PAGE_SIZE).min(input.len());
                assert_eq!(n, end - start);
                assert_eq!(page_buf.as_slice(), &input[start..end]);
            }
        }
    })
    .settings(hegel_settings())
    .run();
}

#[test]
fn prop_rlz_malformed_inputs_never_panic() {
    use lz::rlz::{RlzArchive, RlzMode};

    let seed = RlzArchive::compress(&b"hello world! ".repeat(500), RlzMode::PivcoPh)
        .expect("RLZ seed")
        .into_bytes();

    Hegel::new(|tc: TestCase| {
        let wire = if tc.draw(gs::booleans()) {
            let mut v = seed.clone();
            let flips = tc.draw(gs::integers::<usize>().min_value(1).max_value(8));
            for _ in 0..flips {
                let pos = tc.draw(gs::integers::<usize>().min_value(0).max_value(v.len() - 1));
                v[pos] ^= tc.draw(gs::integers::<u8>().min_value(1).max_value(255));
            }
            if tc.draw(gs::booleans()) {
                let cut = tc.draw(gs::integers::<usize>().min_value(0).max_value(v.len()));
                v.truncate(cut);
            }
            v
        } else {
            tc.draw(gs::binary().max_size(512))
        };

        if let Ok(archive) = RlzArchive::from_bytes(wire) {
            let _ = archive.decompress_all();
            let _ = archive.decompress_page(0);
        }
    })
    .settings(hegel_settings())
    .run();
}
