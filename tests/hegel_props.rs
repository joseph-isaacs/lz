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
fn prop_identity_roundtrip() {
    let levels = [Level::Fast, Level::Balanced, Level::High, Level::Optimal];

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
    let seed = compress(
        b"The quick brown fox jumps over the lazy dog.\n",
        Level::Balanced,
    )
    .expect("seed compress");

    Hegel::new(|tc: TestCase| {
        let wire = if tc.draw(gs::booleans()) {
            let mut v = seed.clone();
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
