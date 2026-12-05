// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors

//! Suite 2 — Pluggable Inner Stage-3 Entropy Matrix.
//!
//! Splits each dataset ONCE with `lz::transform::split_into(..., MatchMode::Balanced, ...)` and
//! compares 5 pluggable Stage-3 backends on the EXACT same 6-stream `LzStreamsBuf`:
//! - `raw`: zero entropy, pure `StreamData::Borrowed` (decode speed ceiling)
//! - `pivco-ph`: all 6 streams via `pivco::ByteOptions::ph()`
//! - `pivco-pha`: all 6 streams via `pivco::ByteOptions::pha()`
//! - `hybrid-zero-copy`: `literals` via `pivco::pha()`, `tokens` + `offsets_hi` via `pivco::ph()`,
//!   and `offsets_lo` + `extra_lit` + `extra_ml` stored raw and borrowed zero-copy!
//! - `zstd-3`: all 6 streams via `zstd` level 3

use std::hint::black_box;

use lz::transform::{LzStreamsBuf, MatchMode, StreamData, StreamKind, execute_with, split_into};
use lz_bench::{bench_median, geomean, load_datasets, parse_bench_args, ratio, throughput_mbs};

#[derive(Clone, Copy)]
enum Backend {
    Raw,
    PivcoPh,
    PivcoPha,
    HybridZeroCopy,
    Zstd3,
}

impl Backend {
    const ALL: [Self; 5] = [
        Self::Raw,
        Self::PivcoPh,
        Self::PivcoPha,
        Self::HybridZeroCopy,
        Self::Zstd3,
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::Raw => "raw (zero-copy)",
            Self::PivcoPh => "pivco-ph",
            Self::PivcoPha => "pivco-pha",
            Self::HybridZeroCopy => "hybrid-zero-copy",
            Self::Zstd3 => "zstd-3",
        }
    }
}

struct EncodedStreams {
    wires: [Vec<u8>; 6],
    raw_lens: [usize; 6],
    num_seqs: usize,
}

impl EncodedStreams {
    fn total_bytes(&self) -> usize {
        self.wires.iter().map(Vec::len).sum()
    }
}

fn encode_stage3(src: &LzStreamsBuf, backend: Backend) -> EncodedStreams {
    let mut wires: [Vec<u8>; 6] = Default::default();
    let mut raw_lens = [0usize; 6];
    for (i, kind) in StreamKind::ALL.into_iter().enumerate() {
        let s = src.stream(kind);
        raw_lens[i] = s.len();
        wires[i] = match backend {
            Backend::Raw => s.to_vec(),
            Backend::PivcoPh => {
                pivco::compress_bytes(s, pivco::ByteOptions::ph()).expect("pivco ph enc")
            }
            Backend::PivcoPha => {
                pivco::compress_bytes(s, pivco::ByteOptions::pha()).expect("pivco pha enc")
            }
            Backend::HybridZeroCopy => match kind {
                StreamKind::Literals => {
                    pivco::compress_bytes(s, pivco::ByteOptions::pha()).expect("hybrid lit pha")
                }
                StreamKind::Tokens | StreamKind::OffsetsHi => {
                    pivco::compress_bytes(s, pivco::ByteOptions::ph()).expect("hybrid ph")
                }
                StreamKind::OffsetsLo | StreamKind::ExtraLit | StreamKind::ExtraMl => s.to_vec(),
            },
            Backend::Zstd3 => zstd::bulk::compress(s, 3).expect("zstd-3 enc"),
        };
    }
    EncodedStreams {
        wires,
        raw_lens,
        num_seqs: src.num_seqs(),
    }
}

fn decode_stage3_and_exec(
    enc: &EncodedStreams,
    backend: Backend,
    pivco_dec: &mut pivco::ByteDecoder,
    zstd_dec: &mut zstd::bulk::Decompressor<'_>,
    scratch_buf: &mut LzStreamsBuf,
    out: &mut [u8],
) {
    execute_with(enc.num_seqs, scratch_buf, out, |kind, scratch| {
        let idx = match kind {
            StreamKind::Literals => 0,
            StreamKind::Tokens => 1,
            StreamKind::OffsetsLo => 2,
            StreamKind::OffsetsHi => 3,
            StreamKind::ExtraLit => 4,
            StreamKind::ExtraMl => 5,
        };
        let wire = &enc.wires[idx];
        let raw_len = enc.raw_lens[idx];
        match backend {
            Backend::Raw => Ok(StreamData::Borrowed(wire)),
            Backend::PivcoPh | Backend::PivcoPha => {
                scratch.resize(raw_len, 0);
                let written = pivco_dec.decompress_into(wire, scratch)?;
                Ok(StreamData::Decoded(written))
            }
            Backend::HybridZeroCopy => match kind {
                StreamKind::Literals | StreamKind::Tokens | StreamKind::OffsetsHi => {
                    scratch.resize(raw_len, 0);
                    let written = pivco_dec.decompress_into(wire, scratch)?;
                    Ok(StreamData::Decoded(written))
                }
                StreamKind::OffsetsLo | StreamKind::ExtraLit | StreamKind::ExtraMl => {
                    Ok(StreamData::Borrowed(wire))
                }
            },
            Backend::Zstd3 => {
                scratch.resize(raw_len, 0);
                let written = if raw_len > 0 {
                    let n = zstd_dec
                        .decompress_to_buffer(wire, scratch)
                        .expect("zstd-3 dec");
                    assert_eq!(n, raw_len);
                    n
                } else {
                    0
                };
                Ok(StreamData::Decoded(written))
            }
        }
    })
    .expect("execute_with");
}

fn main() {
    let cfg = parse_bench_args();
    let datasets = load_datasets(&cfg);

    println!("# Suite 2: Pluggable Inner Stage-3 Matrix (`MatchMode::Balanced`)");
    println!();
    println!(
        "| Dataset | Stage-3 Backend | Payload Ratio | Stage-3 Enc (eff. input MB/s) | Full Dec (eff. input MB/s) |"
    );
    println!("| :--- | :--- | ---: | ---: | ---: |");

    let mut ratios: Vec<Vec<f64>> = vec![Vec::new(); Backend::ALL.len()];
    let mut encs: Vec<Vec<f64>> = vec![Vec::new(); Backend::ALL.len()];
    let mut decs: Vec<Vec<f64>> = vec![Vec::new(); Backend::ALL.len()];

    let mut split_buf = LzStreamsBuf::new();
    let mut dec_scratch = LzStreamsBuf::new();
    let mut pivco_dec = pivco::ByteDecoder::new();
    let mut zstd_dec = zstd::bulk::Decompressor::new().expect("zstd decompressor");

    for ds in &datasets {
        split_into(&ds.data, MatchMode::Balanced, &mut split_buf);
        let mut out = vec![0u8; ds.data.len()];

        for (b_idx, backend) in Backend::ALL.into_iter().enumerate() {
            let mut encoded = encode_stage3(&split_buf, backend);
            let enc_mbs = if matches!(backend, Backend::Raw) {
                None
            } else {
                let enc_dur = bench_median(1, cfg.iters, || {
                    encoded = encode_stage3(&split_buf, backend);
                    black_box(encoded.total_bytes());
                });
                Some(throughput_mbs(ds.data.len(), enc_dur))
            };
            let dec_dur = bench_median(1, cfg.iters, || {
                decode_stage3_and_exec(
                    &encoded,
                    backend,
                    &mut pivco_dec,
                    &mut zstd_dec,
                    &mut dec_scratch,
                    &mut out,
                );
                black_box(out.as_slice());
            });
            assert_eq!(
                out,
                ds.data,
                "Stage-3 roundtrip mismatch on {} ({})",
                ds.name,
                backend.name()
            );

            let r = ratio(ds.data.len(), encoded.total_bytes());
            let d_mbs = throughput_mbs(ds.data.len(), dec_dur);
            ratios[b_idx].push(r);
            if let Some(e_mbs) = enc_mbs {
                encs[b_idx].push(e_mbs);
            }
            decs[b_idx].push(d_mbs);

            let enc_cell = enc_mbs.map_or_else(|| "n/a".to_string(), |v| format!("{v:.1}"));
            println!(
                "| {} | {} | {:.3}x | {} | {:.1} |",
                ds.name,
                backend.name(),
                r,
                enc_cell,
                d_mbs
            );
        }
    }

    println!();
    println!("## Geometric Mean ({} datasets)", datasets.len());
    println!();
    println!(
        "| Stage-3 Backend | Payload Ratio | Stage-3 Enc (eff. input MB/s) | Full Dec (eff. input MB/s) |"
    );
    println!("| :--- | ---: | ---: | ---: |");
    for (b_idx, backend) in Backend::ALL.into_iter().enumerate() {
        let enc_cell = if encs[b_idx].is_empty() {
            "n/a".to_string()
        } else {
            format!("{:.1}", geomean(&encs[b_idx]))
        };
        println!(
            "| {} | {:.3}x | {} | {:.1} |",
            backend.name(),
            geomean(&ratios[b_idx]),
            enc_cell,
            geomean(&decs[b_idx])
        );
    }
}
