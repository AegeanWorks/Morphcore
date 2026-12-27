//! Real-world prequential validation suite (`morphcore realdata`).
//!
//! Three small vendored public datasets (see `ASSETS.md` for provenance/license):
//! 1. `1-diabetes-8`: 442 rows; first 8 raw diabetes features -> disease progression.
//! 2. `2-co2-lag4`: 2,280 rows; Mauna Loa weekly CO2 (1958-2001) with a 4-lag window
//!    (59 missing weeks forward-filled for all models).
//! 3. `3-sunspots-lag8`: 301 rows; yearly mean sunspot number (1700-2008) with an
//!    8-lag window.
//!
//! Protocol: every model predicts then updates online on every row, but MSE is
//! scored only after a 20% burn-in (`eval_start = n / 5`), which removes cold-start
//! scaler-prior dominance on unscaled real targets. All models share the same
//! `OnlineScaler` Welford z-scoring as `Graph`.

use std::time::Instant;

use crate::baselines::{
    NoOpMeanBaseline, OnlineMlpBaseline, OnlineRlsBaseline, PersistenceBaseline,
    StdNlmsBaseline, StdResetNlmsBaseline, WideOnlineRlsBaseline, WideStdNlmsBaseline,
};
use crate::graph::Graph;
use crate::stream::{is_missing_token, parse_cell};
use crate::{Predictor, D, MAX_RAW_IN};

/// Pinned smoke reference for the opt-in RLS readout task (`5-diabetes-8-rls`).
pub const P10_DIABETES_RLS_MSE: f64 = 3383.05;
const DIABETES_CSV: &str = include_str!("../data/diabetes.csv");
const CO2_CSV: &str = include_str!("../data/co2.csv");
const SUNSPOTS_CSV: &str = include_str!("../data/sunspots.csv");

#[derive(Clone, Debug)]
pub struct RealDataModelResult {
    pub model: &'static str,
    pub mse: f64,
    pub state_bytes: usize,
}

#[derive(Clone, Debug)]
pub struct RealDataTaskReport {
    pub name: &'static str,
    pub metric_label: &'static str,
    pub rows: usize,
    pub eval_rows: usize,
    pub results: Vec<RealDataModelResult>,
    pub morphcore_mutations: u32,
    pub elapsed_us: u64,
}

/// Parse comma-separated numeric rows (blank lines and `#` comments ignored;
/// `NaN`/missing tokens become NaN; rows with a non-numeric token are dropped).
fn parse_table(text: &str) -> Vec<Vec<f32>> {
    let mut rows = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut row = Vec::new();
        let mut ok = true;
        for tok in line.split(',') {
            let t = tok.trim();
            let missing = is_missing_token(t);
            let v = parse_cell(t);
            if !missing && !v.is_finite() {
                ok = false;
                break;
            }
            row.push(v);
        }
        if ok && !row.is_empty() {
            rows.push(row);
        }
    }
    rows
}

fn diabetes_task() -> (Vec<[f32; D]>, Vec<f32>) {
    let rows = parse_table(DIABETES_CSV);
    let mut xs = Vec::with_capacity(rows.len());
    let mut ys = Vec::with_capacity(rows.len());
    for r in rows {
        if r.len() < D + 1 {
            continue;
        }
        let mut x = [0.0f32; D];
        x.copy_from_slice(&r[..D]);
        xs.push(x);
        ys.push(r[r.len() - 1]);
    }
    (xs, ys)
}

/// All raw diabetes columns as wide vectors: `(xs, ys, raw_dim)` where `raw_dim` is
/// `columns - 1` (10 features + target in `data/diabetes.csv`).
fn diabetes_wide_vectors() -> (Vec<[f32; MAX_RAW_IN]>, Vec<f32>, usize) {
    let rows = parse_table(DIABETES_CSV);
    let mut xs = Vec::with_capacity(rows.len());
    let mut ys = Vec::with_capacity(rows.len());
    let mut dim = 0usize;
    for r in rows {
        if r.len() < 2 {
            continue;
        }
        let d = (r.len() - 1).min(MAX_RAW_IN);
        dim = d;
        let mut x = [0.0f32; MAX_RAW_IN];
        x[..d].copy_from_slice(&r[..d]);
        xs.push(x);
        ys.push(r[r.len() - 1]);
    }
    (xs, ys, dim)
}

/// One-column CO2 series with forward-fill (hold-last) for missing weeks.
fn co2_series() -> Vec<f32> {
    let mut series = Vec::new();
    let mut last = 0.0f32;
    for raw in CO2_CSV.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tok = line.split(',').next().unwrap_or("").trim();
        if !is_missing_token(tok) {
            let v = parse_cell(tok);
            if v.is_finite() {
                last = v;
            }
        }
        series.push(last);
    }
    series
}

fn sunspots_series() -> Vec<f32> {
    parse_table(SUNSPOTS_CSV)
        .into_iter()
        .filter_map(|r| r.first().copied())
        .collect()
}

/// Build lag-window features `[y_{t-1}, ..., y_{t-lags}, 0, ...]` and target `y_t`.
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

fn eval_model<P: Predictor>(
    model: &mut P,
    xs: &[[f32; D]],
    ys: &[f32],
    eval_start: usize,
) -> f64 {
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

fn eval_task(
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

/// Same prequential protocol as `eval_task`, but with the opt-in RLS readout head.
fn eval_rls_task(
    name: &'static str,
    xs: &[[f32; D]],
    ys: &[f32],
    seed: u64,
    floor: &'static str,
) -> RealDataTaskReport {
    let t0 = Instant::now();
    let eval_start = xs.len() / 5;
    let mut mc = Graph::new_rls(seed);
    let mc_mse = eval_model(&mut mc, xs, ys, eval_start);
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
            RealDataModelResult { model: "morphcore", mse: mc_mse, state_bytes: mc.state_bytes() },
            RealDataModelResult { model: "std-nlms", mse: nlms_mse, state_bytes: nlms.state_bytes() },
            RealDataModelResult { model: "std-reset-nlms", mse: reset_mse, state_bytes: reset.state_bytes() },
            RealDataModelResult { model: "online-rls", mse: rls_mse, state_bytes: rls.state_bytes() },
            RealDataModelResult { model: "online-mlp", mse: mlp_mse, state_bytes: mlp.state_bytes() },
            RealDataModelResult { model: floor, mse: floor_mse, state_bytes: floor_bytes },
        ],
        morphcore_mutations: mc.committed_mutations,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

/// Evaluate the wide raw encoder (`raw_dim > D`) against wide linear baselines on the
/// same 20% burn-in prequential protocol.
fn eval_wide_task(
    name: &'static str,
    xs: &[[f32; MAX_RAW_IN]],
    ys: &[f32],
    raw_dim: usize,
    seed: u64,
) -> RealDataTaskReport {
    let t0 = Instant::now();
    let eval_start = xs.len() / 5;
    let mut mc = Graph::new_raw(seed, raw_dim);
    let mut se = 0.0f64;
    let mut n = 0usize;
    for (t, (x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
        let y_hat = mc.predict_raw(&x[..raw_dim], raw_dim);
        if t >= eval_start {
            let e = (y - y_hat) as f64;
            se += e * e;
            n += 1;
        }
        mc.update_raw(&x[..raw_dim], raw_dim, y);
    }
    let mc_mse = se / (n.max(1) as f64);

    let mut nlms = WideStdNlmsBaseline::new(raw_dim, 0.25);
    let mut rls = WideOnlineRlsBaseline::new(raw_dim, 1.0, 1.0);
    let mut floor = NoOpMeanBaseline::default();
    let (mut se_n, mut se_r, mut se_f, mut nn) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    for (t, (x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
        let xi = &x[..raw_dim];
        let yn = nlms.predict_wide(xi);
        let yr = rls.predict_wide(xi);
        let mut xd = [0.0f32; D];
        xd.copy_from_slice(&x[..D]);
        let yf = floor.predict(&xd);
        if t >= eval_start {
            se_n += ((y - yn) as f64).powi(2);
            se_r += ((y - yr) as f64).powi(2);
            se_f += ((y - yf) as f64).powi(2);
            nn += 1;
        }
        nlms.update_wide(xi, y);
        rls.update_wide(xi, y);
        floor.update(&xd, y);
    }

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
                model: "std-nlms",
                mse: se_n / (nn.max(1) as f64),
                state_bytes: nlms.state_bytes(),
            },
            RealDataModelResult {
                model: "online-rls",
                mse: se_r / (nn.max(1) as f64),
                state_bytes: rls.state_bytes(),
            },
            RealDataModelResult {
                model: "mean",
                mse: se_f / (nn.max(1) as f64),
                state_bytes: floor.state_bytes(),
            },
        ],
        morphcore_mutations: mc.committed_mutations,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

/// Run all vendored real-world tasks and return `(reports, total_us)`.
pub fn run_realdata_suite(seed: u64) -> (Vec<RealDataTaskReport>, u64) {
    let t0 = Instant::now();
    let (diab_x, diab_y) = diabetes_task();
    let (diab_wx, diab_wy, diab_dim) = diabetes_wide_vectors();
    let co2 = co2_series();
    let (co2_x, co2_y) = lag_task(&co2, 4);
    let sun = sunspots_series();
    let (sun_x, sun_y) = lag_task(&sun, 8);
    let reports = vec![
        eval_task("1-diabetes-8", &diab_x, &diab_y, seed ^ 0xD1AB, "mean"),
        eval_task("2-co2-lag4", &co2_x, &co2_y, seed ^ 0xC02, "persist"),
        eval_task("3-sunspots-lag8", &sun_x, &sun_y, seed ^ 0x50A, "persist"),
        eval_wide_task(
            "4-diabetes-10-wide",
            &diab_wx,
            &diab_wy,
            diab_dim,
            seed ^ 0xD1AB,
        ),
        eval_rls_task("5-diabetes-8-rls", &diab_x, &diab_y, seed ^ 0xD1AB, "mean"),
        eval_rls_task("6-co2-lag4-rls", &co2_x, &co2_y, seed ^ 0xC02, "persist"),
        eval_rls_task("7-sunspots-lag8-rls", &sun_x, &sun_y, seed ^ 0x50A, "persist"),
    ];
    (reports, t0.elapsed().as_micros() as u64)
}
