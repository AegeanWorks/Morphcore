//! Real-world telemetry validation suite (`morphcore telemetry`):
//! unscaled multi-sensor streams with noise, missing cells, target spikes, regime shifts,
//! coupled multi-output targets, and lagged nonlinear-drift series, compared against
//! scale-normalized online linear baselines and morphcore ablations.

use std::time::Instant;

use crate::baselines::{FlatMoeBaseline, StdNlmsBaseline, StdResetNlmsBaseline};
use crate::graph::Graph;
use crate::prng::SplitMix64;
use crate::scaler::OnlineScaler;
use crate::{Predictor, D};

pub const TELEMETRY_SEEDS: usize = 3;

#[derive(Clone, Debug)]
pub struct TelemetryTaskReport {
    pub name: &'static str,
    pub metric_label: &'static str,
    /// MorphCore metric (lower is better for all 3 tasks).
    pub morphcore_metric: f64,
    /// Strongest scale-normalized linear baseline:
    /// Task 1: min(std-nlms, std-reset-nlms); Task 2: best of 2x std linear heads;
    /// Task 3: min(std-nlms, std-reset-nlms) over AR(4) lag features.
    pub baseline_metric: f64,
    /// Task-specific comparison:
    /// Task 1: same-capacity `FlatMoeBaseline` on z-scored inputs;
    /// Task 2: 2x independent scalar `Graph`s (`37,504 B` vs shared `18,752 B`);
    /// Task 3: naive persistence `y_hat = y_{t-1}`.
    pub ablation_metric: f64,
    pub mutations: u32,
    pub elapsed_us: u64,
}

#[inline]
fn sensor_centers() -> [f32; D] {
    [30.0, 55.0, 3.0, 14.0, 1013.0, 40.0, 1500.0, 0.5]
}

#[inline]
fn sensor_scales() -> [f32; D] {
    [8.0, 12.0, 0.6, 3.0, 12.0, 7.0, 120.0, 0.2]
}

/// Incommensurate angular frequencies for the slow seasonal sensor component.
#[inline]
fn sensor_omega() -> [f32; D] {
    [0.031, 0.047, 0.071, 0.103, 0.137, 0.191, 0.263, 0.337]
}

/// 8-channel unscaled sensor stream: slow seasonal component + fast i.i.d. sensor noise,
/// with 4% missing cells (hold-last imputation shared by all models) and optional drift.
struct SensorState {
    last: [f32; D],
}

impl SensorState {
    fn new() -> Self {
        Self {
            last: sensor_centers(),
        }
    }

    fn row(
        &mut self,
        rng: &mut SplitMix64,
        t: usize,
        drift_on: bool,
        seasonal_amp: f32,
        fast_noise: f32,
    ) -> [f32; D] {
        let centers = sensor_centers();
        let scales = sensor_scales();
        let omegas = sensor_omega();
        let tf = t as f32;
        let mut x = [0.0f32; D];
        for i in 0..D {
            let seasonal = seasonal_amp * (tf * omegas[i] + 0.7 * i as f32).sin();
            let fast = fast_noise * rng.next_normal(1.0);
            let drift = if drift_on && t >= 180 {
                0.35 * ((t - 180) as f32) / 240.0
            } else {
                0.0
            };
            let val = centers[i] + scales[i] * (seasonal + fast + drift);
            if rng.next_f32_unit() < 0.04 {
                x[i] = self.last[i];
            } else {
                self.last[i] = val;
                x[i] = val;
            }
        }
        x
    }
}

#[inline]
fn zscore_row(x: &[f32; D]) -> [f32; D] {
    let centers = sensor_centers();
    let scales = sensor_scales();
    core::array::from_fn(|i| (x[i] - centers[i]) / scales[i])
}

fn gen_drift_stream(seed: u64, n: usize) -> (Vec<[f32; D]>, Vec<f32>) {
    let mut rng = SplitMix64::new(seed);
    let mut sensors = SensorState::new();
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for t in 0..n {
        let x = sensors.row(&mut rng, t, true, 0.85, 0.20);
        let z = zscore_row(&x);
        let noise = rng.next_normal(0.08);
        let spike = if rng.next_f32_unit() < 0.02 {
            if rng.next_f32_unit() < 0.5 {
                4.0
            } else {
                -4.0
            }
        } else {
            0.0
        };
        let y = if t < 180 {
            1.5 * z[0] - 1.2 * z[1] + 0.9 * z[2].abs() + 0.7 * z[3] + noise
        } else {
            1.4 * z[0] * z[1] - 1.3 * z[2] * z[3] + 1.2 * (1.5 * z[4]).tanh() + 0.8 * z[5] + noise
        } + spike;
        xs.push(x);
        ys.push(y);
    }
    (xs, ys)
}

fn eval_morphcore_scalar(seed: u64, xs: &[[f32; D]], ys: &[f32]) -> (f64, u32) {
    let mut g = Graph::new(seed);
    let mut se = 0.0f64;
    for (x, &y) in xs.iter().zip(ys.iter()) {
        let y_hat = g.predict(x);
        let e = (y - y_hat) as f64;
        se += e * e;
        g.update(x, y);
    }
    (se / (xs.len().max(1) as f64), g.committed_mutations)
}

fn eval_std_nlms(xs: &[[f32; D]], ys: &[f32]) -> f64 {
    let mut m = StdNlmsBaseline::default();
    let mut se = 0.0f64;
    for (x, &y) in xs.iter().zip(ys.iter()) {
        let y_hat = m.predict(x);
        let e = (y - y_hat) as f64;
        se += e * e;
        m.update(x, y);
    }
    se / (xs.len().max(1) as f64)
}

fn eval_std_reset_nlms(xs: &[[f32; D]], ys: &[f32]) -> f64 {
    let mut m = StdResetNlmsBaseline::default();
    let mut se = 0.0f64;
    for (x, &y) in xs.iter().zip(ys.iter()) {
        let y_hat = m.predict(x);
        let e = (y - y_hat) as f64;
        se += e * e;
        m.update(x, y);
    }
    se / (xs.len().max(1) as f64)
}

fn eval_flat_moe_std(xs: &[[f32; D]], ys: &[f32]) -> f64 {
    let mut scaler = OnlineScaler::new();
    let mut m = FlatMoeBaseline::default();
    let mut se = 0.0f64;
    for (x, &y) in xs.iter().zip(ys.iter()) {
        let xn = scaler.normalize_x(x);
        let y_hat = m.predict(&xn);
        let e = (y - y_hat) as f64;
        se += e * e;
        m.update(&xn, y);
        scaler.observe(x, y);
    }
    se / (xs.len().max(1) as f64)
}

/// 1. Drifting unscaled multi-sensor fusion with 4% missing cells, 2% target spikes,
///    and a linear/abs -> product/tanh regime shift at t=180.
pub fn run_drift_sensor_missing(seed: u64) -> TelemetryTaskReport {
    let t0 = Instant::now();
    let n = 420usize;
    let (mut mc_sum, mut lin_sum, mut fmoe_sum) = (0.0f64, 0.0f64, 0.0f64);
    let mut total_muts = 0u32;
    for si in 0..TELEMETRY_SEEDS {
        let (xs, ys) = gen_drift_stream(seed.wrapping_add(si as u64 * 0x9E37), n);
        let (mc_mse, muts) = eval_morphcore_scalar(seed ^ 0x1010 ^ (si as u64), &xs, &ys);
        mc_sum += mc_mse;
        total_muts += muts;
        let nlms = eval_std_nlms(&xs, &ys);
        let reset = eval_std_reset_nlms(&xs, &ys);
        lin_sum += nlms.min(reset);
        fmoe_sum += eval_flat_moe_std(&xs, &ys);
    }
    let inv = 1.0 / (TELEMETRY_SEEDS as f64);
    TelemetryTaskReport {
        name: "1-drift-sensor-missing",
        metric_label: "MSE",
        morphcore_metric: mc_sum * inv,
        baseline_metric: lin_sum * inv,
        ablation_metric: fmoe_sum * inv,
        mutations: total_muts,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

fn gen_coupled_stream(seed: u64, n: usize) -> (Vec<[f32; D]>, Vec<[f32; 2]>) {
    let mut rng = SplitMix64::new(seed);
    let mut sensors = SensorState::new();
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for t in 0..n {
        let x = sensors.row(&mut rng, t, false, 0.55, 0.80);
        let z = zscore_row(&x);
        let n0 = rng.next_normal(0.08);
        let n1 = rng.next_normal(0.08);
        let (y0, y1) = (
            1.5 * z[0] * z[1] + 0.4 * z[0] - 0.2 * z[1] + n0,
            1.3 * z[0] * z[1] - 0.5 * z[2] + 0.3 * z[0] + n1,
        );
        xs.push(x);
        ys.push([y0, y1]);
    }
    (xs, ys)
}

fn eval_multi_pair(xs: &[[f32; D]], ys: &[[f32; 2]], seed: u64) -> (f64, u32) {
    let mut g = Graph::new_multi(seed, 2);
    let mut se = 0.0f64;
    for (x, y) in xs.iter().zip(ys.iter()) {
        let p = g.predict_multi(x);
        let e0 = (y[0] - p[0]) as f64;
        let e1 = (y[1] - p[1]) as f64;
        se += 0.5 * (e0 * e0 + e1 * e1);
        g.update_multi(x, &[y[0], y[1], 0.0, 0.0]);
    }
    (se / (xs.len().max(1) as f64), g.committed_mutations)
}

fn eval_two_scalar_graphs(xs: &[[f32; D]], ys: &[[f32; 2]], seed: u64) -> f64 {
    let mut g0 = Graph::new(seed);
    let mut g1 = Graph::new(seed ^ 0x2222);
    let mut se = 0.0f64;
    for (x, y) in xs.iter().zip(ys.iter()) {
        let p0 = g0.predict(x);
        let p1 = g1.predict(x);
        let e0 = (y[0] - p0) as f64;
        let e1 = (y[1] - p1) as f64;
        se += 0.5 * (e0 * e0 + e1 * e1);
        g0.update(x, y[0]);
        g1.update(x, y[1]);
    }
    se / (xs.len().max(1) as f64)
}

fn eval_two_linear_multi(xs: &[[f32; D]], ys: &[[f32; 2]], reset: bool) -> f64 {
    let mut se = 0.0f64;
    if reset {
        let mut h0 = StdResetNlmsBaseline::default();
        let mut h1 = StdResetNlmsBaseline::default();
        for (x, y) in xs.iter().zip(ys.iter()) {
            let e0 = (y[0] - h0.predict(x)) as f64;
            let e1 = (y[1] - h1.predict(x)) as f64;
            se += 0.5 * (e0 * e0 + e1 * e1);
            h0.update(x, y[0]);
            h1.update(x, y[1]);
        }
    } else {
        let mut h0 = StdNlmsBaseline::default();
        let mut h1 = StdNlmsBaseline::default();
        for (x, y) in xs.iter().zip(ys.iter()) {
            let e0 = (y[0] - h0.predict(x)) as f64;
            let e1 = (y[1] - h1.predict(x)) as f64;
            se += 0.5 * (e0 * e0 + e1 * e1);
            h0.update(x, y[0]);
            h1.update(x, y[1]);
        }
    }
    se / (xs.len().max(1) as f64)
}

/// 2. Coupled two-output sensor prediction sharing a nonlinear product (`z0 * z1`):
///    1 shared K=2 `Graph` (`18,752 B`) vs 2 independent scalar `Graph`s (`37,504 B`)
///    vs 2 scale-normalized linear heads.
pub fn run_coupled_multi_sensor(seed: u64) -> TelemetryTaskReport {
    let t0 = Instant::now();
    let n = 420usize;
    let (mut mc_sum, mut lin_sum, mut pair_sum) = (0.0f64, 0.0f64, 0.0f64);
    let mut total_muts = 0u32;
    for si in 0..TELEMETRY_SEEDS {
        let (xs, ys) = gen_coupled_stream(seed.wrapping_add(si as u64 * 0x7F4A), n);
        let (mse, muts) = eval_multi_pair(&xs, &ys, seed ^ 0x2020 ^ (si as u64));
        mc_sum += mse;
        total_muts += muts;
        lin_sum += eval_two_linear_multi(&xs, &ys, false).min(eval_two_linear_multi(
            &xs,
            &ys,
            true,
        ));
        pair_sum += eval_two_scalar_graphs(&xs, &ys, seed ^ 0x2020 ^ (si as u64));
    }
    let inv = 1.0 / (TELEMETRY_SEEDS as f64);
    TelemetryTaskReport {
        name: "2-coupled-multi-sensor",
        metric_label: "MSE",
        morphcore_metric: mc_sum * inv,
        baseline_metric: lin_sum * inv,
        ablation_metric: pair_sum * inv,
        mutations: total_muts,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

/// Nonlinear damped-oscillator telemetry series with quadratic drag, diurnal forcing,
/// 4% missing values (hold-last), and a spring/offset/drag regime shift at t=200.
fn gen_lag_series(seed: u64, n: usize) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed);
    let mut y = 40.0f32;
    let mut vel = 0.0f32;
    let mut last = y;
    let mut out = Vec::with_capacity(n);
    for t in 0..n {
        let (offset, k_spring, damp, quad) = if t < 200 {
            (40.0f32, 0.20f32, 0.95f32, 0.10f32)
        } else {
            (55.0f32, 0.30f32, 0.92f32, 0.16f32)
        };
        let tf = t as f32;
        let force = 6.0 * (tf * core::f32::consts::TAU / 24.0).sin()
            + if t >= 200 {
                3.5 * (tf * core::f32::consts::TAU / 7.0).cos()
            } else {
                0.0
            };
        let accel = force - k_spring * (y - offset) - quad * vel * vel.abs();
        vel = (damp * vel + accel).clamp(-25.0, 25.0);
        y = (y + 0.50 * vel).clamp(0.0, 110.0);
        let mut v = y + rng.next_normal(0.5);
        if rng.next_f32_unit() < 0.04 {
            v = last;
        } else {
            last = v;
        }
        out.push(v);
    }
    out
}

fn lag_features(series: &[f32], t: usize, lags: usize) -> [f32; D] {
    let mut x = [0.0f32; D];
    for lag in 1..=lags.min(D) {
        if t >= lag {
            x[lag - 1] = series[t - lag];
        }
    }
    x
}

fn eval_lag_morphcore(series: &[f32], seed: u64, lags: usize, post_start: usize) -> (f64, u32) {
    let mut g = Graph::new(seed);
    let mut se = 0.0f64;
    let mut count = 0u64;
    for t in lags..series.len() {
        let x = lag_features(series, t, lags);
        let y = series[t];
        let y_hat = g.predict(&x);
        if t >= post_start {
            let e = (y - y_hat) as f64;
            se += e * e;
            count += 1;
        }
        g.update(&x, y);
    }
    (se / (count.max(1) as f64), g.committed_mutations)
}

fn eval_lag_std_nlms(series: &[f32], lags: usize, post_start: usize, reset: bool) -> f64 {
    let mut se = 0.0f64;
    let mut count = 0u64;
    if reset {
        let mut m = StdResetNlmsBaseline::default();
        for t in lags..series.len() {
            let x = lag_features(series, t, lags);
            let y = series[t];
            let y_hat = m.predict(&x);
            if t >= post_start {
                let e = (y - y_hat) as f64;
                se += e * e;
                count += 1;
            }
            m.update(&x, y);
        }
    } else {
        let mut m = StdNlmsBaseline::default();
        for t in lags..series.len() {
            let x = lag_features(series, t, lags);
            let y = series[t];
            let y_hat = m.predict(&x);
            if t >= post_start {
                let e = (y - y_hat) as f64;
                se += e * e;
                count += 1;
            }
            m.update(&x, y);
        }
    }
    se / (count.max(1) as f64)
}

fn eval_lag_persistence(series: &[f32], lags: usize, post_start: usize) -> f64 {
    let mut se = 0.0f64;
    let mut count = 0u64;
    for t in lags.max(post_start)..series.len() {
        let e = (series[t] - series[t - 1]) as f64;
        se += e * e;
        count += 1;
    }
    se / (count.max(1) as f64)
}

/// 3. Lagged nonlinear-drift time-series (`--lags 4` equivalent): post-shift MSE vs
///    scale-normalized linear AR(4) baselines and persistence.
pub fn run_lag_series_drift(seed: u64) -> TelemetryTaskReport {
    let t0 = Instant::now();
    let n = 420usize;
    let lags = 4usize;
    let post_start = 200usize;
    let (mut mc_sum, mut lin_sum, mut pers_sum) = (0.0f64, 0.0f64, 0.0f64);
    let mut total_muts = 0u32;
    for si in 0..TELEMETRY_SEEDS {
        let series = gen_lag_series(seed.wrapping_add(si as u64 * 0xB504), n);
        let (mc_mse, muts) =
            eval_lag_morphcore(&series, seed ^ 0x3030 ^ (si as u64), lags, post_start);
        mc_sum += mc_mse;
        total_muts += muts;
        let nlms = eval_lag_std_nlms(&series, lags, post_start, false);
        let reset = eval_lag_std_nlms(&series, lags, post_start, true);
        lin_sum += nlms.min(reset);
        pers_sum += eval_lag_persistence(&series, lags, post_start);
    }
    let inv = 1.0 / (TELEMETRY_SEEDS as f64);
    TelemetryTaskReport {
        name: "3-lag-series-drift",
        metric_label: "PostShiftMSE",
        morphcore_metric: mc_sum * inv,
        baseline_metric: lin_sum * inv,
        ablation_metric: pers_sum * inv,
        mutations: total_muts,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

/// Run all 3 real-world telemetry tasks on `workers` threads (`0` = auto).
pub fn run_telemetry_suite_with_workers(seed: u64, workers: usize) -> (Vec<TelemetryTaskReport>, u64) {
    use crate::parallel::map_ordered;
    let t0 = Instant::now();
    let reports = map_ordered(3, workers, |i| match i {
        0 => run_drift_sensor_missing(seed),
        1 => run_coupled_multi_sensor(seed.wrapping_add(1)),
        _ => run_lag_series_drift(seed.wrapping_add(2)),
    });
    (reports, t0.elapsed().as_micros() as u64)
}

/// Run all 3 real-world telemetry tasks and return `(reports, total_us)`.
pub fn run_telemetry_suite(seed: u64) -> (Vec<TelemetryTaskReport>, u64) {
    run_telemetry_suite_with_workers(seed, 1)
}
