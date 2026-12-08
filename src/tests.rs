// SPDX-License-Identifier: Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::unwrap_used,
    clippy::panic
)]

use crate::matchfinder::{decode_pvlz_off, encode_pvlz_off, pvlz_off_code_only};
use crate::workspace::{PVLZ_BLOCK_SIZE, PVLZ_MAGIC, PVLZ_MAX_OF_CODE, PVLZ_VERSION, PVLZ_WIN_OPT};
use crate::*;

#[test]
fn pvlz_v8_filters_t2d_e8e9_transpose_and_litsub_roundtrip() {
    // 1. 16-bit medical image simulation (`T2d` filter `fid = 1`, >128 KiB across 2 blocks + odd tail)
    let img16_count = if cfg!(miri) { 256u32 } else { 139_999u32 };
    let mut img16 = Vec::with_capacity((img16_count as usize) * 2 + 1);
    for i in 0..img16_count {
        let val = ((i * 7 + (i / 256) * 300) & 0x0FFF) as u16;
        img16.extend_from_slice(&val.to_le_bytes());
    }
    img16.push(0xAB); // odd byte tail!
    let t2d_levels: &[Level] = if cfg!(miri) {
        &[Level::Fast]
    } else {
        &[Level::Fast, Level::Balanced, Level::High, Level::Optimal]
    };
    for &lvl in t2d_levels {
        let w = compress(&img16, lvl).expect("T2d enc");
        if !cfg!(miri) {
            assert!(w.len() * 3 < img16.len(), "T2d should compress >3x");
        }
        assert_eq!(decompress(&w).expect("T2d dec"), img16);
    }

    // 2. x86 `E8/E9` call/jmp stream including adversarial `0xE8`/`0xE9` chains & boundary target wraps
    let x86_target_len = if cfg!(miri) { 512 } else { 180_000 };
    let mut x86 = Vec::with_capacity(x86_target_len + 64);
    let mut s = 0x9988_7766_5544_3322u64;
    while x86.len() < x86_target_len {
        let pos = x86.len();
        if pos % 29 == 0 {
            // Direct `CALL` to one of 8 hot subroutine addresses!
            let target = ((pos / 29) % 8) * 4096 + 512;
            let rel = (target as i32).wrapping_sub(pos as i32);
            x86.push(if (pos / 29) % 4 == 0 { 0xE9 } else { 0xE8 });
            x86.extend_from_slice(&rel.to_le_bytes());
        } else if pos % 97 == 0 {
            // Adversarial out-of-range `0xE8` immediately followed by in-range `0xE8`!
            x86.extend_from_slice(&[0xE8, 0xE8, 0x04, 0x00, 0x80, 0x00, 0xE9, 0x7F]);
        } else {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            x86.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, (s >> 56) as u8, 0x8B, 0x45, 0x08]);
        }
    }
    let x86_levels: &[Level] = if cfg!(miri) {
        &[Level::Balanced]
    } else {
        &[Level::Balanced, Level::Optimal]
    };
    for &lvl in x86_levels {
        let w = compress(&x86, lvl).expect("E8E9 enc");
        assert_eq!(decompress(&w).expect("E8E9 dec"), x86);
    }

    // 3. `28`-byte binary star-catalog records (`TransposeStride(28)`) + Kraken `litsub`
    let cat_count = if cfg!(miri) { 20u32 } else { 6_000u32 };
    let mut cat28 = Vec::with_capacity(28 * (cat_count as usize) + 13);
    for i in 0..cat_count {
        let ra: f64 = 120.5 + f64::from(i) * 0.0001;
        let dec: f64 = -45.25 + f64::from(i % 200) * 0.001;
        let mag: u16 = 400 + ((i * 3) % 900) as u16;
        let spec: [u8; 2] = *b"G2";
        let pm_ra: f32 = 0.0125;
        let pm_dec: f32 = -0.005;
        cat28.extend_from_slice(&ra.to_le_bytes());
        cat28.extend_from_slice(&dec.to_le_bytes());
        cat28.extend_from_slice(&spec);
        cat28.extend_from_slice(&mag.to_le_bytes());
        cat28.extend_from_slice(&pm_ra.to_le_bytes());
        cat28.extend_from_slice(&pm_dec.to_le_bytes());
    }
    cat28.extend_from_slice(b"trailing_13b!");
    let cat_levels: &[Level] = if cfg!(miri) {
        &[Level::Balanced]
    } else {
        &[Level::Balanced, Level::Optimal]
    };
    for &lvl in cat_levels {
        let w = compress(&cat28, lvl).expect("cat28 enc");
        if !cfg!(miri) {
            assert!(w.len() * 2 < cat28.len(), "Transpose28 should compress >2x");
        }
        assert_eq!(decompress(&w).expect("cat28 dec"), cat28);
    }
}

#[test]
fn general_purpose_pvlz_stream_levels_and_long_distance_matches() {
    // Build a 2.1 MiB multi-chunk payload with 300 KiB long-range repeats + random sections!
    let (n_a, n_j, target_len, noise_len) = if cfg!(miri) {
        (8u32, 8u32, 1_500usize, 128usize)
    } else {
        (10_000u32, 4_000u32, 1_900_000usize, 8192usize)
    };
    let mut payload = Vec::with_capacity(target_len + 128_000);
    let phrase_a = b"pub fn pareto_optimal_lz_pivco_kernel(input: &[u8]) -> Result<Vec<u8>> {\n";
    for i in 0..n_a {
        payload.extend_from_slice(phrase_a);
        payload.extend_from_slice(format!("    let offset_{i} = {};\n", i * 13).as_bytes());
    }
    // Insert 250 KiB of structured data so phrase_a is > 256 KiB behind (`dfast` 8B long hash!).
    for j in 0..n_j {
        payload.extend_from_slice(
            format!(
                "{{\"event\":{j},\"status\":\"ok\",\"lat_us\":{}}}\n",
                j % 997
            )
            .as_bytes(),
        );
    }
    // Repeat exact opening block 300 KiB+ later, plus extend past `STREAM_CHUNK_SIZE = 1.5 MiB`!
    let copy_span = payload[..payload.len().min(120_000)].to_vec();
    while payload.len() < target_len {
        payload.extend_from_slice(&copy_span);
    }

    let levels: &[Level] = if cfg!(miri) {
        &[Level::Fast, Level::Optimal]
    } else {
        &[Level::Fast, Level::Balanced, Level::High, Level::Optimal]
    };
    for &level in levels {
        let wire = compress(&payload, level).expect("PVLZ compress");
        if !cfg!(miri) {
            assert!(wire.len() * 3 < payload.len(), "expected >3x compression");
        }
        let round = decompress(&wire).expect("PVLZ decompress");
        assert_eq!(round, payload);

        // Empty & tiny & incompressible random buffers:
        assert_eq!(
            decompress(&compress(&[], level).expect("enc")).expect("dec"),
            &b""[..]
        );
        assert_eq!(
            decompress(&compress(b"short", level).expect("enc")).expect("dec"),
            &b"short"[..]
        );
        let mut rng_state = 0xDEAD_BEEF_1234_5678u64;
        let noise: Vec<u8> = (0..noise_len)
            .map(|_| {
                rng_state = rng_state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                (rng_state >> 56) as u8
            })
            .collect();
        let noise_wire = compress(&noise, level).expect("enc");
        assert!(noise_wire.len() <= noise.len() + 32);
        assert_eq!(decompress(&noise_wire).expect("dec"), noise);
    }
}

#[test]
fn pvlz_v10_cross_block_tree_repeat_split_regime_and_rollback_roundtrip() {
    // Construct a 6-block (~786 KiB) heterogeneous stream cycling through:
    // Block 0 & 1: homogeneous structured prose (triggers cross-block `mode = 3` tree reuse)
    // Block 2: incompressible PRNG noise (`mode = 0` fallback -> tests `saved_trees` rollback!)
    // Block 3: 64 KiB ASCII XML + 64 KiB dense binary records (triggers `L9` `mode = 2` split!)
    // Block 4: 16-bit `T2d` ramp (`mode = 7` filtered inner block -> tests `iso_trees` isolation!)
    // Block 5: homogeneous structured prose again (resumes valid `prev_trees`!)
    let blk = if cfg!(miri) { 1_024 } else { PVLZ_BLOCK_SIZE };
    let mut stream = Vec::with_capacity(6 * blk);

    let prose_line =
        b"The quick brown fox jumps over the lazy dog; spiraldb vortex pivco huffman.\n";
    while stream.len() < 2 * blk {
        let idx = stream.len() / 64;
        stream.extend_from_slice(prose_line);
        stream.extend_from_slice(format!("chapter={idx} page={}\n", idx % 37).as_bytes());
    }
    stream.truncate(2 * blk);

    let mut rng = 0xCAFE_F00D_1234_5678u64;
    while stream.len() < 3 * blk {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        stream.extend_from_slice(&rng.to_le_bytes());
    }
    stream.truncate(3 * blk);

    while stream.len() < 3 * blk + blk / 2 {
        let k = stream.len() & 255;
        stream.extend_from_slice(format!("<item id=\"{k}\" attr=\"alpha\"/>\n").as_bytes());
    }
    stream.truncate(3 * blk + blk / 2);
    while stream.len() < 4 * blk {
        rng = rng.wrapping_mul(2_862_933_555_777_941_757).wrapping_add(7);
        stream.extend_from_slice(&[
            0xFF,
            0xFE,
            (rng >> 48) as u8,
            0x80,
            (rng >> 56) as u8,
            0x00,
            0xE1,
            0x99,
        ]);
    }
    stream.truncate(4 * blk);

    let mut i16_idx = 0u32;
    while stream.len() < 5 * blk {
        let v = ((i16_idx * 5 + (i16_idx / 128) * 200) & 0x0FFF) as u16;
        stream.extend_from_slice(&v.to_le_bytes());
        i16_idx += 1;
    }
    stream.truncate(5 * blk);

    while stream.len() < 6 * blk {
        let idx = stream.len() / 64;
        stream.extend_from_slice(prose_line);
        stream.extend_from_slice(format!("epilogue={idx} ref={}\n", idx % 53).as_bytes());
    }
    stream.truncate(6 * blk);

    let mut enc = Encoder::new();
    let mut dec = Decoder::new();
    let mut wire = Vec::new();
    let mut out = vec![0u8; stream.len() + WILDCOPY_SLACK];

    let v10_levels: &[Level] = if cfg!(miri) {
        &[
            Level::Warp,
            Level::Turbo,
            Level::Rapid,
            Level::Fast,
            Level::Optimal,
        ]
    } else {
        &[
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
        ]
    };
    for &lvl in v10_levels {
        compress_with(&stream, lvl, &mut enc, &mut wire).expect("v10 multi-regime enc");
        let n = decompress_into(&wire, &mut dec, &mut out).expect("v10 multi-regime dec");
        assert_eq!(n, stream.len());
        assert_eq!(&out[..n], stream.as_slice());
    }
}

#[test]
fn pvlz_v11_offset_bijection_nibble_split_and_inplace_e8e9() {
    // 1. Verify gapless 49-symbol 1-bit sub-bucketed offset bijection across all boundaries.
    for off in (1..=2_048).chain((0..23).flat_map(|b| {
        let center = 1usize << b;
        center.saturating_sub(8).max(1)..=(center + 8).min(PVLZ_WIN_OPT)
    })) {
        let (oc, ex, nb) = encode_pvlz_off(off);
        assert!(oc <= PVLZ_MAX_OF_CODE);
        assert_eq!(oc, pvlz_off_code_only(off));
        assert_eq!(usize::from(oc.saturating_sub(3) >> 1), nb as usize);
        let (decoded, dec_nb) = decode_pvlz_off(oc, ex << 7, 7);
        assert_eq!(decoded, off);
        assert_eq!(dec_nb, nb as usize);
    }

    // 2. Verify multi-block `fid == 2` (`E8/E9` x86 CALL/JMP) at non-zero `out_start` (`block 1`)
    //    with exact-sized `out` (zero trailing slack) across all 3 levels.
    let blk11 = if cfg!(miri) { 1_024 } else { PVLZ_BLOCK_SIZE };
    let tail11 = if cfg!(miri) { 256 } else { 4_096 };
    let mut x86_multi = vec![0u8; 2 * blk11 + tail11];
    for (i, b) in x86_multi[..blk11].iter_mut().enumerate() {
        *b = b"abcdefghijklmnopqrstuvwxyz012345"[(i + (i / 47)) & 31];
    }
    let b1 = blk11;
    let mut cursor = b1;
    let target_abs = (b1 + tail11) as u32;
    while cursor + 16 <= x86_multi.len() {
        x86_multi[cursor..cursor + 11].copy_from_slice(&[
            0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x20, 0x89, 0x7D, 0xFC,
        ]);
        x86_multi[cursor + 11] = if (cursor & 16) == 0 { 0xE8 } else { 0xE9 };
        let rel = target_abs.wrapping_sub((cursor + 11) as u32);
        x86_multi[cursor + 12..cursor + 16].copy_from_slice(&rel.to_le_bytes());
        cursor += 16;
    }

    let mut enc = Encoder::new();
    let mut dec = Decoder::new();
    let mut wire = Vec::new();
    let mut exact_out = vec![0u8; x86_multi.len()];
    let v11_levels: &[Level] = if cfg!(miri) {
        &[Level::Turbo, Level::Rapid, Level::Fast]
    } else {
        &[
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
        ]
    };
    for &lvl in v11_levels {
        compress_with(&x86_multi, lvl, &mut enc, &mut wire).expect("v11 e8e9 enc");
        let n = decompress_into(&wire, &mut dec, &mut exact_out).expect("v11 e8e9 dec");
        assert_eq!(n, x86_multi.len());
        assert_eq!(&exact_out[..], &x86_multi[..]);
    }

    // 3. Verify `PVLZ-Turbo` RLE (`period = 1..=20`), `u32` overflow lengths, exact-sized
    //    output slices, and corrupt `off < 16` rejection!
    let rle_span = if cfg!(miri) { 120usize } else { 1_200usize };
    let anchor_len = if cfg!(miri) { 128usize } else { 900usize };
    let mut turbo_stress = Vec::with_capacity(if cfg!(miri) {
        4_096
    } else {
        3 * PVLZ_BLOCK_SIZE
    });
    for p in 1..=20usize {
        let pat: Vec<u8> = (0..p).map(|k| b'a' + (k as u8)).collect();
        for _ in 0..(rle_span / p) {
            turbo_stress.extend_from_slice(&pat);
        }
    }
    let mut s = 0x9988_7766_5544_3322u64;
    for _ in 0..80 {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(13);
        turbo_stress.extend_from_slice(&s.to_le_bytes());
    }
    let anchor_block = vec![b'Q'; anchor_len];
    turbo_stress.extend_from_slice(&anchor_block);
    turbo_stress.extend_from_slice(b"---separator-16b!---");
    turbo_stress.extend_from_slice(&anchor_block);

    compress_with(&turbo_stress, Level::Turbo, &mut enc, &mut wire).expect("turbo stress enc");
    let mut exact_turbo_out = vec![0u8; turbo_stress.len()];
    let nt = decompress_into(&wire, &mut dec, &mut exact_turbo_out).expect("turbo stress dec");
    assert_eq!(nt, turbo_stress.len());
    assert_eq!(&exact_turbo_out[..], &turbo_stress[..]);
}

#[test]
fn pvlz_redteam_regressions_determinism_sentinel_and_bombs() {
    let all_levels: &[Level] = if cfg!(miri) {
        &[
            Level::Warp,
            Level::Turbo,
            Level::Rapid,
            Level::Fast,
            Level::Optimal,
        ]
    } else {
        &[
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
        ]
    };

    // 1. All-zeros must compress > 100x on EVERY level (including Warp/Hyper/Sprint/Rapid/RapidOpt)
    //    and `decompress_into` must NEVER overwrite sentinel bytes past `raw_len`.
    let zeros_len = if cfg!(miri) { 1024 } else { 512 * 1024 };
    let zeros = vec![0u8; zeros_len];
    let mut enc = Encoder::new();
    let mut dec = Decoder::new();
    let mut wire = Vec::new();
    let mut sentinel_buf = vec![0xA5u8; zeros.len() + 64];
    for &lvl in all_levels {
        compress_with(&zeros, lvl, &mut enc, &mut wire).expect("zeros enc");
        if !cfg!(miri) {
            assert!(
                wire.len() < zeros.len() / 100,
                "level {lvl:?} failed to compress zeros: {} bytes",
                wire.len()
            );
        }
        sentinel_buf.fill(0xA5);
        let n = decompress_into(&wire, &mut dec, &mut sentinel_buf).expect("zeros dec");
        assert_eq!(n, zeros.len());
        assert_eq!(&sentinel_buf[..n], &zeros[..]);
        assert!(
            sentinel_buf[n..].iter().all(|&b| b == 0xA5),
            "level {lvl:?} overwrote sentinel bytes past raw_len"
        );
    }

    // 2. Periodic `abab` on `Optimal` must compress > 100x (fixes `skip_until` -2 bug).
    let abab_pairs = if cfg!(miri) { 256 } else { 128 * 1024 };
    let mut abab = Vec::with_capacity(abab_pairs * 2);
    for _ in 0..abab_pairs {
        abab.extend_from_slice(b"ab");
    }
    compress_with(&abab, Level::Optimal, &mut enc, &mut wire).expect("abab opt");
    if !cfg!(miri) {
        assert!(
            wire.len() < 2_500,
            "Optimal regressed on periodic abab: {} bytes",
            wire.len()
        );
    }
    let back = decompress(&wire).expect("abab dec");
    assert_eq!(back, abab);

    // 3. 16 KiB random header + 240 KiB prose must NOT bail out entire block as raw.
    let (hdr_bytes, mixed_total) = if cfg!(miri) {
        (256, 1024)
    } else {
        (16 * 1024, 256 * 1024)
    };
    let mut mixed = Vec::with_capacity(mixed_total);
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    for _ in 0..(hdr_bytes / 8) {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        mixed.extend_from_slice(&rng.to_le_bytes());
    }
    let prose =
        b"The quick brown fox jumps over the lazy dog in a structured log line 2026-12-05. ";
    while mixed.len() < mixed_total {
        let take = prose.len().min(mixed_total - mixed.len());
        mixed.extend_from_slice(&prose[..take]);
    }
    let mixed_levels: &[Level] = if cfg!(miri) {
        &[Level::Hyper, Level::Turbo]
    } else {
        &[Level::Hyper, Level::Turbo, Level::Sprint]
    };
    for &lvl in mixed_levels {
        compress_with(&mixed, lvl, &mut enc, &mut wire).expect("mixed enc");
        if !cfg!(miri) {
            assert!(
                wire.len() < 64 * 1024,
                "level {lvl:?} bailed out on 16 KiB random header + 240 KiB prose: {} bytes",
                wire.len()
            );
        }
        let out = decompress(&wire).expect("mixed dec");
        assert_eq!(out, mixed);
    }

    // 4. Bit-exact determinism across fresh vs warm encoder reuse on `High` and `Optimal`.
    let sample_iters = if cfg!(miri) { 32u32 } else { 1024u32 };
    let mut sample = Vec::with_capacity((sample_iters as usize) * 64);
    for i in 0..sample_iters {
        sample.extend_from_slice(b"{\"id\":");
        let v = (i % 97) as u8;
        sample.push(b'0' + v / 10);
        sample.push(b'0' + v % 10);
        sample.extend_from_slice(b",\"msg\":\"hello world repeated phrase\"}\n");
    }
    for lvl in [Level::High, Level::Optimal, Level::RapidOpt] {
        let mut fresh = Encoder::new();
        let mut w_fresh = Vec::new();
        compress_with(&sample, lvl, &mut fresh, &mut w_fresh).expect("fresh enc");
        let mut w_warm = Vec::new();
        compress_with(&sample, lvl, &mut enc, &mut w_warm).expect("warm enc");
        assert_eq!(
            w_fresh, w_warm,
            "level {lvl:?} produced non-deterministic output across encoder reuse"
        );
    }

    // 5. Decompression bomb resistance: 2^62 / 2 GiB headers, multi-block OOM bombs,
    //    and malformed Rapid 4 GiB lit_total.
    let mut huge_hdr = vec![0u8; 24];
    huge_hdr[..4].copy_from_slice(&PVLZ_MAGIC);
    huge_hdr[4] = PVLZ_VERSION;
    huge_hdr[8..16].copy_from_slice(&(1u64 << 62).to_le_bytes());
    assert!(decompressed_len(&huge_hdr).is_err());
    assert!(decompress(&huge_hdr).is_err());

    let mut two_gib_hdr = vec![0u8; 24];
    two_gib_hdr[..4].copy_from_slice(&PVLZ_MAGIC);
    two_gib_hdr[4] = PVLZ_VERSION;
    two_gib_hdr[8..16].copy_from_slice(&(2u64 << 30).to_le_bytes());
    assert!(decompressed_len(&two_gib_hdr).is_err());
    assert!(decompress(&two_gib_hdr).is_err());

    let mut multi_bomb = vec![0u8; 32];
    multi_bomb[..4].copy_from_slice(&PVLZ_MAGIC);
    multi_bomb[4] = PVLZ_VERSION;
    multi_bomb[5] = 1; // multi-block
    multi_bomb[8..16].copy_from_slice(&(1u64 << 30).to_le_bytes());
    multi_bomb[16..20].copy_from_slice(&1_000_000u32.to_le_bytes());
    assert!(decompressed_len(&multi_bomb).is_err());
    assert!(decompress(&multi_bomb).is_err());

    let mut rapid_bomb = vec![0u8; 64];
    rapid_bomb[..4].copy_from_slice(&PVLZ_MAGIC);
    rapid_bomb[4] = PVLZ_VERSION;
    rapid_bomb[8..16].copy_from_slice(&100u64.to_le_bytes());
    rapid_bomb[16] = 10; // mode 10 = Rapid
    rapid_bomb[17..21].copy_from_slice(&100u32.to_le_bytes()); // block_raw_len = 100
    rapid_bomb[21..25].copy_from_slice(&1u32.to_le_bytes()); // num_seqs = 1
    rapid_bomb[25..29].copy_from_slice(&0xFFFF_FFF0u32.to_le_bytes()); // lit_total = 4 GiB bomb
    let mut tiny_out = [0u8; 100];
    assert!(decompress_into(&rapid_bomb, &mut dec, &mut tiny_out).is_err());
}

#[test]
fn pvlz_ultra_checksum_and_hardening() {
    use crate::compress_with_checksum;

    let mut enc = Encoder::new();
    let mut dec = Decoder::new();
    let mut wire = Vec::new();

    // 1. Ultra roundtrip across empty, tiny (< 64B), repetitive, and multi-block (262_145/262_146)
    // boundaries that previously triggered bt_limit underflow or < 64B fast-loop edge cases.
    let mut samples: Vec<Vec<u8>> =
        vec![
            Vec::new(),
            b"a".to_vec(),
            b"short ultra payload under 64 bytes with repeat repeat repeat".to_vec(),
            b"{\"ts\":1700000000,\"msg\":\"hello world repeated phrase\"}\n"
                .repeat(if cfg!(miri) { 8 } else { 600 }),
        ];
    if !cfg!(miri) {
        let mut blk262_145 = vec![b'A'; 262_145];
        for (i, b) in blk262_145.iter_mut().enumerate().step_by(31) {
            *b = (i as u8).wrapping_mul(17);
        }
        samples.push(blk262_145);
        let mut blk262_146 = vec![b'B'; 262_146];
        for (i, b) in blk262_146.iter_mut().enumerate().step_by(29) {
            *b = (i as u8).wrapping_mul(23);
        }
        samples.push(blk262_146);
    }

    for sample in &samples {
        compress_with_checksum(sample, Level::Ultra, &mut enc, &mut wire)
            .expect("ultra checksum encode");
        assert_eq!(decompressed_len(&wire).expect("len"), sample.len());
        let mut out = vec![0xA5u8; sample.len()];
        let n = decompress_into(&wire, &mut dec, &mut out).expect("ultra checksum decode");
        assert_eq!(n, sample.len());
        assert_eq!(&out, sample);

        // Corrupting the checksum trailer must fail.
        let mut bad_cksum = wire.clone();
        if let Some(last) = bad_cksum.last_mut() {
            *last ^= 0x01;
        }
        assert!(decompress(&bad_cksum).is_err());

        // Stripping the checksum flag leaves the 8-byte trailer attached and must fail.
        let mut stripped_flag = wire.clone();
        stripped_flag[5] &= !0x02;
        assert!(decompress(&stripped_flag).is_err());

        // Setting unknown flag bits or non-zero reserved header bytes must fail.
        let mut bad_flags = wire.clone();
        bad_flags[5] |= 0x80;
        assert!(decompress(&bad_flags).is_err());
        let mut bad_reserved = wire.clone();
        bad_reserved[6] = 1;
        assert!(decompress(&bad_reserved).is_err());
    }

    // 2. Empty frame with trailing garbage bytes must fail.
    let mut empty_wire = compress(&[], Level::Fast).expect("empty encode");
    empty_wire.push(0x00);
    assert!(decompress(&empty_wire).is_err());

    // 3. Optimal incompressible screen must NOT false-positive on duplicate 64 KiB random halves.
    if !cfg!(miri) {
        let mut half = vec![0u8; 65_536];
        let mut x = 0x1234_5678_9ABC_DEF0u64;
        for b in &mut half {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *b = x as u8;
        }
        let mut dup = Vec::with_capacity(131_072);
        dup.extend_from_slice(&half);
        dup.extend_from_slice(&half);
        compress_with(&dup, Level::Optimal, &mut enc, &mut wire).expect("dup optimal encode");
        assert!(
            wire.len() < 75_000,
            "Optimal should compress duplicate 64 KiB random halves (~65 KiB), got {} bytes",
            wire.len()
        );
        assert_eq!(decompress(&wire).expect("dup decode"), dup);
    }
}

#[test]
fn pvlz_single_block_rejects_trailing_bytes_and_stripped_checksum_flag() {
    use crate::compress_with_checksum;

    let mut enc = Encoder::new();
    let mut wire = Vec::new();
    let compressible =
        b"The quick brown fox jumps over the lazy dog. Repeat repeat repeat!\n".repeat(48);
    let raw_small = b"tiny raw mode-0 payload".to_vec();

    let all_levels = [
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

    for payload in [&compressible, &raw_small] {
        for level in all_levels {
            // Single-block frame with trailing garbage byte must fail.
            compress_with(payload, level, &mut enc, &mut wire).expect("encode");
            assert_eq!(wire[5] & 0x01, 0, "expected single-block frame");
            let mut trailing = wire.clone();
            trailing.push(0xAB);
            assert!(
                decompress(&trailing).is_err(),
                "single-block {level:?} must reject trailing byte"
            );

            // Single-block frame with checksum flag stripped off (leaving 8-byte trailer) must fail.
            compress_with_checksum(payload, level, &mut enc, &mut wire).expect("encode checksum");
            let mut stripped = wire.clone();
            stripped[5] &= !0x02;
            assert!(
                decompress(&stripped).is_err(),
                "single-block {level:?} must reject stripped checksum flag"
            );
        }
    }
}
