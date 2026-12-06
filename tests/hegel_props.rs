// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Hegel property-based tests for `lz` (`PVLZ`, `lz::transform`, `lz::rlz`, and fuzz/malformed
//! input safety).
//!
//! Configure the number of cases per property with `HEGEL_TEST_CASES` (default `25` for fast PR
//! runs; `300` in nightly `ASan`).

#![allow(
    clippy::cast_possible_truncation,
    clippy::tests_outside_test_module,
    clippy::unwrap_used
)]

use hegel::generators as gs;
use hegel::{Database, HealthCheck, Hegel, Settings, TestCase};
use lz::rlz::{PAGE_SIZE, RlzArchive, RlzMode, RlzScratch};
use lz::transform::{
    LzStreamsBuf, LzStreamsRef, MatchMode, Prefilter, StreamData, StreamKind, execute,
    execute_with, split_into,
};
use lz::{Level, LzPivcoDecoder, compress, decompress, decompress_into, decompressed_len};

const ALL_LEVELS: [Level; 10] = [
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
];

fn hegel_settings() -> Settings {
    let cases = std::env::var("HEGEL_TEST_CASES")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(25);
    Settings::new()
        .test_cases(cases)
        .database(Database::Disabled)
        .suppress_health_check(HealthCheck::all())
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Generates diverse byte buffers in `0..=max_len` covering raw arbitrary bytes, skewed alphabets,
/// periodic/repetitive runs, structured JSON/log-like payloads, and binary stride records.
fn draw_diverse_bytes(tc: &TestCase, max_len: usize) -> Vec<u8> {
    let kind = tc.draw(gs::integers::<u8>().min_value(0).max_value(5));
    match kind {
        0 => {
            // Direct arbitrary small/medium byte slice (best for shrinking edge cases).
            let cap = max_len.min(512);
            tc.draw(gs::binary().max_size(cap))
        }
        1 => {
            // Uniform PRNG bytes of arbitrary length up to `max_len`.
            let len = tc.draw(gs::integers::<usize>().min_value(0).max_value(max_len));
            let mut st = tc.draw(gs::integers::<u64>());
            let mut out = Vec::with_capacity(len);
            while out.len() < len {
                let w = splitmix64(&mut st).to_le_bytes();
                let take = w.len().min(len - out.len());
                out.extend_from_slice(&w[..take]);
            }
            out
        }
        2 => {
            // Skewed small-alphabet stream (1..=8 distinct bytes).
            let len = tc.draw(gs::integers::<usize>().min_value(0).max_value(max_len));
            let alpha_len = tc.draw(gs::integers::<usize>().min_value(1).max_value(8));
            let mut st = tc.draw(gs::integers::<u64>());
            let alpha: Vec<u8> = (0..alpha_len)
                .map(|_| (splitmix64(&mut st) & 0xFF) as u8)
                .collect();
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                let idx = (splitmix64(&mut st) as usize) % alpha.len();
                out.push(alpha[idx]);
            }
            out
        }
        3 => {
            // Repetitive / periodic pattern with occasional mutations.
            let len = tc.draw(gs::integers::<usize>().min_value(0).max_value(max_len));
            let period = tc.draw(gs::integers::<usize>().min_value(1).max_value(64));
            let mut st = tc.draw(gs::integers::<u64>());
            let pat: Vec<u8> = (0..period)
                .map(|_| (splitmix64(&mut st) & 0xFF) as u8)
                .collect();
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                let mut b = pat[i % period];
                if splitmix64(&mut st).is_multiple_of(64) {
                    b ^= (splitmix64(&mut st) & 0xFF) as u8;
                }
                out.push(b);
            }
            out
        }
        4 => {
            // Structured JSON/log-like records with varying fields.
            let len = tc.draw(gs::integers::<usize>().min_value(0).max_value(max_len));
            let mut st = tc.draw(gs::integers::<u64>());
            let mut out = Vec::with_capacity(len + 64);
            let mut i = 0u32;
            while out.len() < len {
                let r = splitmix64(&mut st);
                let line = format!(
                    "{{\"id\":{},\"lvl\":\"{}\",\"ms\":{},\"ok\":{}}}\n",
                    i,
                    ["INFO", "WARN", "ERR", "DBG"][(r & 3) as usize],
                    (r >> 8) % 997,
                    (r & 4) == 0
                );
                out.extend_from_slice(line.as_bytes());
                i = i.wrapping_add(1);
            }
            out.truncate(len);
            out
        }
        _ => {
            // Strided binary records (triggers T2d / TransposeStride / E8E9 paths).
            let len = tc.draw(gs::integers::<usize>().min_value(0).max_value(max_len));
            let stride =
                [2usize, 4, 8, 16][tc.draw(gs::integers::<usize>().min_value(0).max_value(3))];
            let mut st = tc.draw(gs::integers::<u64>());
            let mut out = Vec::with_capacity(len);
            let mut rec = 0u32;
            while out.len() < len {
                for lane in 0..stride {
                    if out.len() >= len {
                        break;
                    }
                    let val = if lane == 0 && rec.is_multiple_of(11) {
                        0xE8
                    } else {
                        ((rec.wrapping_mul((lane as u32) + 1))
                            ^ (splitmix64(&mut st) as u32 & 0x0F)) as u8
                    };
                    out.push(val);
                }
                rec = rec.wrapping_add(1);
            }
            out
        }
    }
}

#[test]
fn prop_pvlz_roundtrip_all_levels() {
    Hegel::new(|tc: TestCase| {
        // Draw up to 80 KiB so inputs cross the 65,536-byte unchecked-offset fast-path transition.
        let input = draw_diverse_bytes(&tc, 80_000);
        let mut dec = LzPivcoDecoder::new();
        let mut exact_out = vec![0u8; input.len()];
        let mut sentinel_out = vec![0xA5u8; input.len() + 32];

        for level in ALL_LEVELS {
            let wire = compress(&input, level).expect("PVLZ compress must succeed");
            let hdr_len = decompressed_len(&wire).expect("PVLZ header must parse");
            assert_eq!(
                hdr_len,
                input.len(),
                "decompressed_len mismatch on {level:?}"
            );

            let decoded = decompress(&wire).expect("PVLZ decompress must succeed");
            assert_eq!(decoded, input, "decompress roundtrip mismatch on {level:?}");

            exact_out.fill(0);
            let n_exact = decompress_into(&wire, &mut dec, &mut exact_out)
                .expect("PVLZ exact decompress_into must succeed");
            assert_eq!(n_exact, input.len());
            assert_eq!(exact_out, input);

            sentinel_out.fill(0xA5);
            let n_sent = decompress_into(&wire, &mut dec, &mut sentinel_out)
                .expect("PVLZ sentinel decompress_into must succeed");
            assert_eq!(n_sent, input.len());
            assert_eq!(&sentinel_out[..n_sent], input.as_slice());
            assert!(
                sentinel_out[n_sent..].iter().all(|&b| b == 0xA5),
                "decompress_into overwrote sentinel bytes on {level:?}"
            );
        }
    })
    .settings(hegel_settings())
    .run();
}

#[test]
fn prop_transform_split_execute_and_prefilters() {
    let modes = [MatchMode::Fast, MatchMode::Balanced, MatchMode::Optimal];
    let prefilters = [
        Prefilter::None,
        Prefilter::T2d,
        Prefilter::E8E9,
        Prefilter::TransposeStride(4),
        Prefilter::TransposeStride(8),
        Prefilter::TransposeStride(16),
    ];

    Hegel::new(|tc: TestCase| {
        // Draw up to 80 KiB so inputs cross the 65,536-byte unchecked-offset fast-path transition.
        let input = draw_diverse_bytes(&tc, 80_000);
        let mode = modes[tc.draw(
            gs::integers::<usize>()
                .min_value(0)
                .max_value(modes.len() - 1),
        )];
        let prefilter = prefilters[tc.draw(
            gs::integers::<usize>()
                .min_value(0)
                .max_value(prefilters.len() - 1),
        )];

        let mut filtered = Vec::new();
        prefilter.apply_into(&input, &mut filtered);
        assert_eq!(filtered.len(), input.len());

        let mut enc_buf = LzStreamsBuf::new();
        split_into(&filtered, mode, &mut enc_buf);
        assert_eq!(enc_buf.decoded_len(), filtered.len());

        // 1. Direct zero-copy `execute`.
        let mut out_direct = vec![0u8; filtered.len()];
        execute(enc_buf.as_ref(), &mut out_direct).expect("transform::execute must succeed");
        let mut pf_scratch = Vec::new();
        prefilter.undo_in_place(&mut out_direct, &mut pf_scratch);
        assert_eq!(
            out_direct, input,
            "direct execute mismatch ({mode:?}, {prefilter:?})"
        );

        // 2. Hybrid `execute_with`: compress Literals (PHA), Tokens (PH), OffsetsHi (PH) via pivco,
        //    and borrow OffsetsLo, ExtraLit, ExtraMl zero-copy!
        let lit_len = enc_buf.literals().len();
        let num_seqs = enc_buf.num_seqs();
        let lit_wire =
            pivco::compress_bytes(enc_buf.literals(), pivco::ByteOptions::pha()).expect("lit pha");
        let tok_wire =
            pivco::compress_bytes(enc_buf.tokens(), pivco::ByteOptions::ph()).expect("tok ph");
        let hi_wire =
            pivco::compress_bytes(enc_buf.offsets_hi(), pivco::ByteOptions::ph()).expect("hi ph");
        let lo_raw = enc_buf.offsets_lo();
        let ex_lit_raw = enc_buf.extra_lit();
        let ex_ml_raw = enc_buf.extra_ml();

        let mut dec_scratch = LzStreamsBuf::new();
        let mut out_hybrid = vec![0u8; filtered.len()];
        execute_with(
            num_seqs,
            &mut dec_scratch,
            &mut out_hybrid,
            |kind, scratch| match kind {
                StreamKind::Literals => {
                    scratch.resize(lit_len, 0);
                    let n = pivco::decompress_bytes_into(&lit_wire, scratch)?;
                    Ok(StreamData::Decoded(n))
                }
                StreamKind::Tokens => {
                    scratch.resize(num_seqs, 0);
                    let n = pivco::decompress_bytes_into(&tok_wire, scratch)?;
                    Ok(StreamData::Decoded(n))
                }
                StreamKind::OffsetsLo => Ok(StreamData::Borrowed(lo_raw)),
                StreamKind::OffsetsHi => {
                    scratch.resize(num_seqs, 0);
                    let n = pivco::decompress_bytes_into(&hi_wire, scratch)?;
                    Ok(StreamData::Decoded(n))
                }
                StreamKind::ExtraLit => Ok(StreamData::Borrowed(ex_lit_raw)),
                StreamKind::ExtraMl => Ok(StreamData::Borrowed(ex_ml_raw)),
            },
        )
        .expect("transform::execute_with must succeed");

        prefilter.undo_in_place(&mut out_hybrid, &mut pf_scratch);
        assert_eq!(
            out_hybrid, input,
            "hybrid execute_with mismatch ({mode:?}, {prefilter:?})"
        );
    })
    .settings(hegel_settings())
    .run();
}

#[test]
fn prop_rlz_roundtrip_and_random_pages() {
    Hegel::new(|tc: TestCase| {
        // Draw up to 80 KiB so inputs cross the 65,536-byte unchecked-offset fast-path transition.
        let input = draw_diverse_bytes(&tc, 80_000);
        let mut query_rng = tc.draw(gs::integers::<u64>());

        for mode in [RlzMode::RawPak, RlzMode::PivcoPh] {
            let archive = RlzArchive::compress(&input, mode).expect("RLZ compress must succeed");
            let wire = archive.into_bytes();
            let parsed = RlzArchive::from_bytes(wire).expect("RLZ from_bytes must succeed");

            assert_eq!(parsed.decompressed_len(), input.len());
            assert_eq!(parsed.num_pages(), input.len().div_ceil(PAGE_SIZE));

            let full = parsed
                .decompress_all()
                .expect("RLZ decompress_all must succeed");
            assert_eq!(full, input, "RLZ full decode mismatch on {mode:?}");

            let mut scratch = RlzScratch::new();
            let mut page_buf = Vec::new();
            if parsed.num_pages() > 0 {
                // Verify random page queries (including first and last page).
                for step in 0..8usize {
                    let page_idx = match step {
                        0 => 0,
                        1 => parsed.num_pages() - 1,
                        _ => (splitmix64(&mut query_rng) as usize) % parsed.num_pages(),
                    };
                    let start = page_idx * PAGE_SIZE;
                    let end = (start + PAGE_SIZE).min(input.len());

                    let n = parsed
                        .decompress_page_into(page_idx, &mut scratch, &mut page_buf)
                        .expect("RLZ decompress_page_into must succeed");
                    assert_eq!(n, end - start);
                    assert_eq!(page_buf.as_slice(), &input[start..end]);

                    if step < 2 {
                        let owned = parsed
                            .decompress_page(page_idx)
                            .expect("RLZ decompress_page must succeed");
                        assert_eq!(owned.as_slice(), &input[start..end]);
                    }
                }
            }
            assert!(
                parsed.decompress_page(parsed.num_pages()).is_err(),
                "out-of-bounds RLZ page must error"
            );
        }
    })
    .settings(hegel_settings())
    .run();
}

#[test]
fn prop_malformed_inputs_never_panic() {
    Hegel::new(|tc: TestCase| {
        let mut dec = LzPivcoDecoder::new();

        // 1. Completely arbitrary random bytes must never panic in PVLZ or RLZ parsers.
        let garbage = tc.draw(gs::binary().max_size(1024));
        let _ = decompressed_len(&garbage);
        let _ = decompress(&garbage);
        let mut small_out = vec![0u8; 4096];
        let _ = decompress_into(&garbage, &mut dec, &mut small_out);
        if let Ok(archive) = RlzArchive::from_bytes(garbage) {
            let _ = archive.decompress_all();
            if archive.num_pages() > 0 {
                let _ = archive.decompress_page(0);
            }
        }

        // 2. Truncate or flip bytes in a valid PVLZ frame.
        let sample = draw_diverse_bytes(&tc, 4096);
        let lvl = ALL_LEVELS[tc.draw(
            gs::integers::<usize>()
                .min_value(0)
                .max_value(ALL_LEVELS.len() - 1),
        )];
        let valid_pvlz = compress(&sample, lvl).expect("valid PVLZ compress");
        if !valid_pvlz.is_empty() {
            let cut = tc.draw(
                gs::integers::<usize>()
                    .min_value(0)
                    .max_value(valid_pvlz.len()),
            );
            let truncated = &valid_pvlz[..cut];
            let _ = decompressed_len(truncated);
            let _ = decompress(truncated);

            let mut mutated = valid_pvlz.clone();
            let flips = tc.draw(gs::integers::<usize>().min_value(1).max_value(8));
            let mut rng = tc.draw(gs::integers::<u64>());
            for _ in 0..flips {
                let idx = (splitmix64(&mut rng) as usize) % mutated.len();
                mutated[idx] ^= ((splitmix64(&mut rng) & 0xFF) as u8).max(1);
            }
            // Guard against a mutated header claiming a multi-gigabyte allocation.
            if decompressed_len(&mutated).is_ok_and(|n| n <= 1024 * 1024) {
                let _ = decompress(&mutated);
            }
            let _ = decompress_into(&mutated, &mut dec, &mut small_out);
        }

        // 3. Truncate or flip bytes in a valid RLZ frame.
        let mode = if tc.draw(gs::booleans()) {
            RlzMode::RawPak
        } else {
            RlzMode::PivcoPh
        };
        let valid_rlz = RlzArchive::compress(&sample, mode)
            .expect("valid RLZ compress")
            .into_bytes();
        if !valid_rlz.is_empty() {
            let cut = tc.draw(
                gs::integers::<usize>()
                    .min_value(0)
                    .max_value(valid_rlz.len()),
            );
            if let Ok(archive) = RlzArchive::from_bytes(valid_rlz[..cut].to_vec()) {
                let _ = archive.decompress_all();
            }

            let mut mutated = valid_rlz;
            let flips = tc.draw(gs::integers::<usize>().min_value(1).max_value(8));
            let mut rng = tc.draw(gs::integers::<u64>());
            for _ in 0..flips {
                let idx = (splitmix64(&mut rng) as usize) % mutated.len();
                mutated[idx] ^= ((splitmix64(&mut rng) & 0xFF) as u8).max(1);
            }
            if let Ok(archive) = RlzArchive::from_bytes(mutated) {
                if archive.decompressed_len() <= 1024 * 1024 {
                    let _ = archive.decompress_all();
                }
                if archive.num_pages() > 0 {
                    let _ = archive.decompress_page(0);
                }
            }
        }

        // 4. Independently generated arbitrary/corrupt `LzStreamsRef` columns with boundary-sized
        //    destinations (including 580/581B fast-path threshold and > 65,536B unchecked-offset).
        let num_seqs = tc.draw(gs::integers::<usize>().min_value(0).max_value(256));
        let literals = tc.draw(gs::binary().max_size(1024));
        let tokens = tc.draw(gs::binary().min_size(num_seqs).max_size(num_seqs));
        let offsets_lo = tc.draw(gs::binary().min_size(num_seqs).max_size(num_seqs));
        let offsets_hi = tc.draw(gs::binary().min_size(num_seqs).max_size(num_seqs));
        let extra_lit = tc.draw(gs::binary().max_size(128));
        let extra_ml = tc.draw(gs::binary().max_size(128));
        let corrupt_streams = LzStreamsRef {
            literals: &literals,
            tokens: &tokens,
            offsets_lo: &offsets_lo,
            offsets_hi: &offsets_hi,
            extra_lit: &extra_lit,
            extra_ml: &extra_ml,
            num_seqs,
        };
        let dst_len = [
            0usize,
            16,
            580,
            581,
            606,
            1024,
            tc.draw(gs::integers::<usize>().min_value(0).max_value(2048)),
        ][tc.draw(gs::integers::<usize>().min_value(0).max_value(6))];
        let mut corrupt_dst = vec![0u8; dst_len];
        let _ = execute(corrupt_streams, &mut corrupt_dst);
    })
    .settings(hegel_settings())
    .run();
}

#[test]
fn transform_crosses_64k_unchecked_offset_boundary() {
    // Deterministic > 65,536-byte test exercising both `CHECK_OFF = true` and `CHECK_OFF = false`
    // transitions in `transform::execute`, including Optimal scratch reuse across blocks.
    let mut input_a = Vec::with_capacity(80_000);
    for i in 0u32..2_000 {
        input_a.extend_from_slice(
            format!("{{\"seq\":{i},\"tag\":\"alpha_{}\",\"ok\":true}}\n", i % 19).as_bytes(),
        );
    }
    assert!(input_a.len() > 65_536);

    let mut st = 0x1234_5678_9ABC_DEF0u64;
    let input_b: Vec<u8> = (0..70_000)
        .map(|_| (splitmix64(&mut st) & 0xFF) as u8)
        .collect();

    let mut buf = LzStreamsBuf::new();
    for mode in [MatchMode::Fast, MatchMode::Balanced, MatchMode::Optimal] {
        for input in [&input_a, &input_b] {
            split_into(input, mode, &mut buf);
            let mut out = vec![0u8; input.len()];
            execute(buf.as_ref(), &mut out).expect("execute > 64 KiB must succeed");
            assert_eq!(out, *input, "mismatch on {mode:?} (len = {})", input.len());
        }
    }
}

#[test]
fn prop_plz_roundtrip_all_engines() {
    use lz::plz;

    Hegel::new(|tc: TestCase| {
        let input = draw_diverse_bytes(&tc, 24_000);
        let which = tc.draw(gs::integers::<u8>().min_value(0).max_value(7));
        match which {
            0 => {
                let wire = plz::compress(&input, plz::PlzMode::Fast);
                assert_eq!(plz::decompress(&wire).expect("PLZ1 Fast decode"), input);
            }
            1 => {
                let wire = plz::compress(&input, plz::PlzMode::FastSeekable);
                assert_eq!(
                    plz::decompress(&wire).expect("PLZ1 FastSeekable decode"),
                    input
                );
            }
            2 => {
                let wire = plz::compress(&input, plz::PlzMode::random_access_16k());
                let reader = plz::open_random_access(&wire).expect("PLZ1 open RA");
                assert_eq!(reader.decompress_all().expect("RA decode_all"), input);
                if reader.num_blocks() > 0 {
                    let b = tc.draw(
                        gs::integers::<usize>()
                            .min_value(0)
                            .max_value(reader.num_blocks() - 1),
                    );
                    let start = b * reader.block_size();
                    let end = (start + reader.block_size()).min(input.len());
                    assert_eq!(
                        reader.decompress_block(b).expect("RA decode_block"),
                        &input[start..end]
                    );
                }
            }
            3 => {
                let wire = plz::kraken::compress(&input, plz::kraken::KrakenOptions::turbo());
                assert_eq!(
                    plz::kraken::decompress(&wire).expect("kraken turbo decode"),
                    input
                );
            }
            4 => {
                let wire = plz::kraken::compress(&input, plz::kraken::KrakenOptions::dense());
                assert_eq!(
                    plz::kraken::decompress(&wire).expect("kraken dense decode"),
                    input
                );
            }
            5 => {
                let wire = plz::striped::compress(&input, plz::striped::StripedOptions::lanes8());
                assert_eq!(
                    plz::striped::decompress(&wire).expect("striped_8 decode"),
                    input
                );
            }
            6 => {
                let wire = plz::warpwave::compress(&input, plz::warpwave::WarpWaveOptions::simd8());
                let reader =
                    plz::warpwave::WarpWaveReader::from_bytes(&wire).expect("warpwave parse");
                assert_eq!(reader.decompress_all().expect("warpwave decode_all"), input);
                if reader.num_blocks() > 0 {
                    let b = tc.draw(
                        gs::integers::<usize>()
                            .min_value(0)
                            .max_value(reader.num_blocks() - 1),
                    );
                    let start = b * reader.block_size();
                    let end = (start + reader.block_size()).min(input.len());
                    assert_eq!(
                        reader.decompress_block(b).expect("warpwave decode_block"),
                        &input[start..end]
                    );
                }
            }
            _ => {
                if let Some(wire) = plz::small_huff::encode(&input) {
                    let mut out = Vec::new();
                    let n = plz::small_huff::decode_into(&wire, &mut out, 16)
                        .expect("small_huff decode");
                    assert_eq!(n, input.len());
                    assert_eq!(&out[..n], input.as_slice());
                }
            }
        }
    })
    .settings(hegel_settings())
    .run();
}

#[test]
fn prop_plz_malformed_inputs_never_panic() {
    use lz::plz;

    let seed_data = b"The quick brown fox jumps over the lazy dog. 0123456789\n".repeat(32);
    let seeds = [
        plz::compress(&seed_data, plz::PlzMode::Fast),
        plz::compress(&seed_data, plz::PlzMode::random_access_16k()),
        plz::kraken::compress(&seed_data, plz::kraken::KrakenOptions::turbo()),
        plz::superblock::compress(&seed_data, plz::superblock::SuperblockOptions::default()),
        plz::warpwave::compress(&seed_data, plz::warpwave::WarpWaveOptions::simd8()),
        plz::striped::compress(&seed_data, plz::striped::StripedOptions::lanes8()),
    ];

    Hegel::new(|tc: TestCase| {
        let mut wire = if tc.draw(gs::booleans()) {
            let idx = tc.draw(
                gs::integers::<usize>()
                    .min_value(0)
                    .max_value(seeds.len() - 1),
            );
            let mut v = seeds[idx].clone();
            let flips = tc.draw(gs::integers::<usize>().min_value(1).max_value(8));
            for _ in 0..flips {
                if !v.is_empty() {
                    let pos = tc.draw(gs::integers::<usize>().min_value(0).max_value(v.len() - 1));
                    v[pos] ^= tc.draw(gs::integers::<u8>().min_value(1).max_value(255));
                }
            }
            if tc.draw(gs::booleans()) && !v.is_empty() {
                let cut = tc.draw(gs::integers::<usize>().min_value(0).max_value(v.len()));
                v.truncate(cut);
            }
            v
        } else {
            tc.draw(gs::binary().max_size(512))
        };

        let _ = plz::decompress(&wire);
        let _ = plz::kraken::decompress(&wire);
        if let Ok(r) = plz::superblock::SuperblockReader::from_bytes(&wire) {
            let _ = r.decompress_all();
            let _ = r.decompress_block(0);
        }
        if let Ok(r) = plz::warpwave::WarpWaveReader::from_bytes(&wire) {
            let _ = r.decompress_all();
            let _ = r.decompress_block(0);
        }
        let _ = plz::striped::decompress(&wire);
        let mut out = Vec::new();
        let _ = plz::small_huff::decode_into(&wire, &mut out, 16);
        wire.clear();
    })
    .settings(hegel_settings())
    .run();
}
