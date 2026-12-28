//! Held-out real-world validation suite (`morphcore heldout`, P11 follow-up M1).
//!
//! Two datasets vendored after the sealed evaluation was defined and never used
//! during tuning (provenance/license in `ASSETS.md`):
//! 1. `1-airfoil-5`: UCI Airfoil Self-Noise (CC BY 4.0), 1,503 rows, 5 numeric
//!    features -> scaled sound pressure level (remaining 3 slots zero-padded).
//! 2. `2-nile-lag4`: Nile annual flow 1871-1970 (statsmodels, BSD-3-Clause),
//!    100 yearly values with a 4-lag window (96 rows); known regime shift ~1898.
//!
//! Protocol matches `realdata`: every model predicts then updates online on every
//! row, MSE scored over the last 80% after a 20% burn-in. Models: the default
//! `Graph`, the opt-in mixed RLS readout `Graph::new_rls`, `std-nlms`,
//! `std-reset-nlms`, `online-rls`, `online-mlp`, and the trivial floor (online
//! mean for airfoil, persistence `y_{t-1}` for the lag task).

use std::time::Instant;

use crate::baselines::{
    NoOpMeanBaseline, OnlineMlpBaseline, OnlineRlsBaseline, PersistenceBaseline, StdNlmsBaseline,
    StdResetNlmsBaseline,
};
use crate::graph::Graph;
use crate::realdata::{RealDataModelResult, RealDataTaskReport};
use crate::{Predictor, D};

const AIRFOIL_CSV: &str = include_str!("../data/airfoil.csv");
const NILE_CSV: &str = include_str!("../data/nile.csv");

/// Pinned FNV-1a 64 checksums of the vendored files (bytes on disk).
pub const AIRFOIL_FNV: u64 = 13_644_362_883_618_350_393;
pub const NILE_FNV: u64 = 2_644_702_625_533_075_703;

/// Zero-dependency FNV-1a 64-bit checksum over a byte slice.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn parse_csv_rows(text: &str) -> Vec<Vec<f32>> {
    let mut rows = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut row = Vec::new();
        let mut ok = true;
        for tok in line.split(',') {
            match tok.trim().parse::<f32>() {
                Ok(v) if v.is_finite() => row.push(v),
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && !row.is_empty() {
            rows.push(row);
        }
    }
    rows
}

/// Airfoil task: 5 numeric features (zero-padded to `D`) -> last column (scaled SPL).
fn airfoil_task() -> (Vec<[f32; D]>, Vec<f32>) {
    let rows = parse_csv_rows(AIRFOIL_CSV);
    let mut xs = Vec::with_capacity(rows.len());
    let mut ys = Vec::with_capacity(rows.len());
    for r in rows {
        if r.len() < 2 {
            continue;
        }
        let mut x = [0.0f32; D];
        let feats = (r.len() - 1).min(D);
        x[..feats].copy_from_slice(&r[..feats]);
        xs.push(x);
        ys.push(r[r.len() - 1]);
    }
    (xs, ys)
}

/// Nile annual-flow series: second CSV column, one value per year row.
fn nile_series() -> Vec<f32> {
    let mut series = Vec::new();
    for raw in NILE_CSV.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let mut cols = line.split(',');
        let _year = cols.next();
        if let Some(v) = cols.next().and_then(|t| t.trim().parse::<f32>().ok()) {
            if v.is_finite() {
                series.push(v);
            }
        }
    }
    series
}

fn lag_task(series: &[f32], lags: usize) -> (Vec<[f32; D]>, Vec<f32>) {
    let k = lags.min(D);
    let mut xs = Vec::with_capacity(series.len().saturating_sub(k));
    let mut ys = Vec::with_capacity(series.len().saturating_sub(k));
    for t in k..series.len() {
        let mut x = [0.0f32; D];
        for l in 1..=k {
            x[l - 1] = series[t - l];
        }
        xs.push(x);
        ys.push(series[t]);
    }
    (xs, ys)
}

fn eval_model<P: Predictor>(model: &mut P, xs: &[[f32; D]], ys: &[f32], eval_start: usize) -> f64 {
    let mut se = 0.0f64;
    let mut n = 0usize;
    for (t, (x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
        let y_hat = model.predict(x);
        if t >= eval_start {
            let e = (y - y_hat) as f64;
            se += e * e;
            n += 1;
        }
        model.update(x, y);
    }
    se / (n.max(1) as f64)
}

fn eval_heldout_task(
    name: &'static str,
    xs: &[[f32; D]],
    ys: &[f32],
    seed: u64,
    floor: &'static str,
) -> RealDataTaskReport {
    let t0 = Instant::now();
    let eval_start = xs.len() / 5;
    let mut mc = Graph::new(seed);
    let mc_mse = eval_model(&mut mc, xs, ys, eval_start);
    let mut rls_readout = Graph::new_rls(seed);
    let rls_readout_mse = eval_model(&mut rls_readout, xs, ys, eval_start);
    let mut nlms = StdNlmsBaseline::default();
    let nlms_mse = eval_model(&mut nlms, xs, ys, eval_start);
    let mut reset = StdResetNlmsBaseline::default();
    let reset_mse = eval_model(&mut reset, xs, ys, eval_start);
    let mut rls = OnlineRlsBaseline::default();
    let rls_mse = eval_model(&mut rls, xs, ys, eval_start);
    let mut mlp = OnlineMlpBaseline::default();
    let mlp_mse = eval_model(&mut mlp, xs, ys, eval_start);
    let (floor_mse, floor_bytes) = if floor == "mean" {
        let mut m = NoOpMeanBaseline::default();
        (eval_model(&mut m, xs, ys, eval_start), m.state_bytes())
    } else {
        let mut p = PersistenceBaseline;
        (eval_model(&mut p, xs, ys, eval_start), p.state_bytes())
    };

    RealDataTaskReport {
        name,
        metric_label: "MSE",
        rows: xs.len(),
        eval_rows: xs.len() - eval_start,
        results: vec![
            RealDataModelResult {
                model: "morphcore",
                mse: mc_mse,
                state_bytes: mc.state_bytes(),
            },
            RealDataModelResult {
                model: "morphcore-rls",
                mse: rls_readout_mse,
                state_bytes: rls_readout.state_bytes(),
            },
            RealDataModelResult {
                model: "std-nlms",
                mse: nlms_mse,
                state_bytes: nlms.state_bytes(),
            },
            RealDataModelResult {
                model: "std-reset-nlms",
                mse: reset_mse,
                state_bytes: reset.state_bytes(),
            },
            RealDataModelResult {
                model: "online-rls",
                mse: rls_mse,
                state_bytes: rls.state_bytes(),
            },
            RealDataModelResult {
                model: "online-mlp",
                mse: mlp_mse,
                state_bytes: mlp.state_bytes(),
            },
            RealDataModelResult {
                model: floor,
                mse: floor_mse,
                state_bytes: floor_bytes,
            },
        ],
        morphcore_mutations: mc.committed_mutations,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

/// Run the held-out real-data suite and return `(reports, total_us)`.
pub fn run_heldout_suite(seed: u64) -> (Vec<RealDataTaskReport>, u64) {
    let t0 = Instant::now();
    let (air_x, air_y) = airfoil_task();
    let nile = nile_series();
    let (nile_x, nile_y) = lag_task(&nile, 4);
    let reports = vec![
        eval_heldout_task("1-airfoil-5", &air_x, &air_y, seed ^ 0xA1F0, "mean"),
        eval_heldout_task("2-nile-lag4", &nile_x, &nile_y, seed ^ 0x71E, "persist"),
    ];
    (reports, t0.elapsed().as_micros() as u64)
}
