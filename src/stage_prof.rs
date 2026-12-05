// SPDX-License-Identifier: Apache-2.0

//! Optional per-stage nanosecond profiler (`--features stage-prof`, zero cost when disabled).

#[cfg(feature = "stage-prof")]
use core::sync::atomic::AtomicU64;
#[cfg(feature = "stage-prof")]
use core::sync::atomic::Ordering;

/// Snapshot of cumulative nanosecond counters across encode/decode stages.
#[cfg(feature = "stage-prof")]
#[derive(Clone, Copy, Default, Debug)]
pub struct Snapshot {
    pub enc_filter_ns: u64,
    pub enc_lz_ns: u64,
    pub enc_litsub_ns: u64,
    pub enc_ent_lit_ns: u64,
    pub enc_ent_tok_ns: u64,
    pub enc_ent_of_ns: u64,
    pub enc_pack_ns: u64,
    pub dec_raw_stride_ns: u64,
    pub dec_ent_lit_ns: u64,
    pub dec_ent_tok_ns: u64,
    pub dec_ent_of_ns: u64,
    pub dec_lz_exec_ns: u64,
    pub dec_undo_filter_ns: u64,
}

#[cfg(feature = "stage-prof")]
pub(crate) static ENC_FILTER: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "stage-prof")]
pub(crate) static ENC_LZ: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "stage-prof")]
pub(crate) static ENC_LITSUB: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "stage-prof")]
pub(crate) static ENC_ENT_LIT: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "stage-prof")]
pub(crate) static ENC_ENT_TOK: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "stage-prof")]
pub(crate) static ENC_ENT_OF: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "stage-prof")]
pub(crate) static ENC_PACK: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "stage-prof")]
pub(crate) static DEC_RAW_STRIDE: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "stage-prof")]
pub(crate) static DEC_ENT_LIT: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "stage-prof")]
pub(crate) static DEC_ENT_TOK: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "stage-prof")]
pub(crate) static DEC_ENT_OF: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "stage-prof")]
pub(crate) static DEC_LZ_EXEC: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "stage-prof")]
pub(crate) static DEC_UNDO_FILTER: AtomicU64 = AtomicU64::new(0);

/// Resets all stage profiling counters to zero.
#[cfg(feature = "stage-prof")]
pub fn reset() {
    for c in [
        &ENC_FILTER,
        &ENC_LZ,
        &ENC_LITSUB,
        &ENC_ENT_LIT,
        &ENC_ENT_TOK,
        &ENC_ENT_OF,
        &ENC_PACK,
        &DEC_RAW_STRIDE,
        &DEC_ENT_LIT,
        &DEC_ENT_TOK,
        &DEC_ENT_OF,
        &DEC_LZ_EXEC,
        &DEC_UNDO_FILTER,
    ] {
        c.store(0, Ordering::Relaxed);
    }
}

/// Returns the current stage profiling counter snapshot.
#[cfg(feature = "stage-prof")]
#[must_use]
pub fn snapshot() -> Snapshot {
    Snapshot {
        enc_filter_ns: ENC_FILTER.load(Ordering::Relaxed),
        enc_lz_ns: ENC_LZ.load(Ordering::Relaxed),
        enc_litsub_ns: ENC_LITSUB.load(Ordering::Relaxed),
        enc_ent_lit_ns: ENC_ENT_LIT.load(Ordering::Relaxed),
        enc_ent_tok_ns: ENC_ENT_TOK.load(Ordering::Relaxed),
        enc_ent_of_ns: ENC_ENT_OF.load(Ordering::Relaxed),
        enc_pack_ns: ENC_PACK.load(Ordering::Relaxed),
        dec_raw_stride_ns: DEC_RAW_STRIDE.load(Ordering::Relaxed),
        dec_ent_lit_ns: DEC_ENT_LIT.load(Ordering::Relaxed),
        dec_ent_tok_ns: DEC_ENT_TOK.load(Ordering::Relaxed),
        dec_ent_of_ns: DEC_ENT_OF.load(Ordering::Relaxed),
        dec_lz_exec_ns: DEC_LZ_EXEC.load(Ordering::Relaxed),
        dec_undo_filter_ns: DEC_UNDO_FILTER.load(Ordering::Relaxed),
    }
}

#[cfg(feature = "stage-prof")]
#[inline]
pub(crate) fn now() -> std::time::Instant {
    std::time::Instant::now()
}

#[cfg(feature = "stage-prof")]
#[inline]
pub(crate) fn add(counter: &AtomicU64, start: std::time::Instant) {
    counter.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

macro_rules! sp_now {
    () => {{
        #[cfg(feature = "stage-prof")]
        {
            $crate::stage_prof::now()
        }
        #[cfg(not(feature = "stage-prof"))]
        {
            0u8
        }
    }};
}

macro_rules! sp_add {
    ($counter:ident, $start:expr) => {{
        #[cfg(feature = "stage-prof")]
        {
            $crate::stage_prof::add(&$crate::stage_prof::$counter, $start);
        }
        #[cfg(not(feature = "stage-prof"))]
        {
            let _ = $start;
        }
    }};
}

pub(crate) use sp_add;
pub(crate) use sp_now;
