//! Generated unseen-task stress protocol (`morphcore stress`, P11 M0).
//!
//! Unlike the fixed 7 `bench` scenarios and 3 vendored `realdata` datasets, every
//! task here is generated at run time from a parameterized family and a seed, so a
//! learner tuned to the named suites gains nothing. All models share the same 20%
//! evaluation burn-in and online mean-imputation of missing inputs, so the
//! comparison isolates online adaptation.

use std::time::Instant;

use crate::baselines::{NoOpMeanBaseline, OnlineMlpBaseline, OnlineRlsBaseline, StdNlmsBaseline};
use crate::graph::Graph;
use crate::prng::SplitMix64;
use crate::{Predictor, D};

pub const STRESS_SEEDS: usize = 3;
pub const FAMILY_COUNT: usize = 11;
pub const TABULAR_LEN: usize = 256;
pub const SERIES_LEN: usize = 320;
pub const SHIFT_AT: usize = 128;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum StressFamily {
    LinearMixture = 0,
    NonlinearMixture = 1,
    ScaleShift = 2,
    HeavyTail = 3,
    LabelNoise = 4,
    Missingness = 5,
    Collinear = 6,
    Lags = 7,
    AbruptFlip = 8,
    GradualDrift = 9,
    PeriodicSwitch = 10,
}

impl StressFamily {
    pub const ALL: [StressFamily; FAMILY_COUNT] = [
        StressFamily::LinearMixture,
        StressFamily::NonlinearMixture,
        StressFamily::ScaleShift,
        StressFamily::HeavyTail,
        StressFamily::LabelNoise,
        StressFamily::Missingness,
        StressFamily::Collinear,
        StressFamily::Lags,
        StressFamily::AbruptFlip,
        StressFamily::GradualDrift,
        StressFamily::PeriodicSwitch,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            StressFamily::LinearMixture => "1-linear-mixture",
            StressFamily::NonlinearMixture => "2-nonlinear-mixture",
            StressFamily::ScaleShift => "3-scale-shift",
            StressFamily::HeavyTail => "4-heavy-tail",
            StressFamily::LabelNoise => "5-label-noise",
            StressFamily::Missingness => "6-missingness",
            StressFamily::Collinear => "7-collinear",
            StressFamily::Lags => "8-lags",
            StressFamily::AbruptFlip => "9-abrupt-flip",
            StressFamily::GradualDrift => "10-gradual-drift",
            StressFamily::PeriodicSwitch => "11-periodic-switch",
        }
    }

    pub const fn has_shift(self) -> bool {
        matches!(
            self,
            StressFamily::AbruptFlip | StressFamily::GradualDrift | StressFamily::PeriodicSwitch
        )
    }

    pub const fn sample_count(self) -> usize {
        match self {
            StressFamily::Lags
            | StressFamily::AbruptFlip
            | StressFamily::GradualDrift
            | StressFamily::PeriodicSwitch => SERIES_LEN,
            _ => TABULAR_LEN,
        }
    }
}

#[derive(Clone, Debug)]
pub struct StressTask {
    pub xs: Vec<[f32; D]>,
    pub ys: Vec<f32>,
    pub shift_at: Option<usize>,
    pub recovery_from: Option<usize>,
}

fn rand_weights(rng: &mut SplitMix64) -> [f32; D] {
    let mut w = [0.0f32; D];
    for wi in &mut w {
        *wi = rng.next_f32_signed() * 1.2;
    }
    w
}

fn linear_dot(w: &[f32; D], x: &[f32; D]) -> f32 {
    let mut acc = 0.0f32;
    for i in 0..D {
        acc += w[i] * x[i];
    }
    acc
}

fn rand_input(rng: &mut SplitMix64) -> [f32; D] {
    let mut x = [0.0f32; D];
    for xi in &mut x {
        *xi = rng.next_f32_signed();
    }
    x
}

/// Deterministic generator for `(family, seed_idx)`.
pub fn generate_task(family: StressFamily, seed_idx: usize) -> StressTask {
    let mut rng = SplitMix64::from_scenario(family as u64 + 1, seed_idx as u64 + 1);
    let n = family.sample_count();
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    match family {
        StressFamily::LinearMixture => {
            let w = rand_weights(&mut rng);
            for _ in 0..n {
                let x = rand_input(&mut rng);
                xs.push(x);
                ys.push(linear_dot(&w, &x) + rng.next_normal(0.05));
            }
        }
        StressFamily::NonlinearMixture => {
            let form = (rng.next_u64() % 4) as u8;
            let (a, b, c) = (
                rng.next_f32_signed() * 1.1,
                rng.next_f32_signed() * 1.1,
                rng.next_f32_signed() * 0.9,
            );
            for _ in 0..n {
                let x = rand_input(&mut rng);
                let y = match form {
                    0 => a * (x[0] * x[1]) + b * (x[2] * x[3]) + c * x[4].abs(),
                    1 => {
                        a * x[0]
                            + b * (if x[1] > 0.2 { 1.0 } else { -1.0 })
                            + c * x[2].abs()
                    }
                    2 => a * x[0].abs() + b * (2.0 * x[1]).sin() + c * (x[2] * x[3]),
                    _ => a * (1.5 * x[0]).tanh() + b * (x[1] * x[1]) + c * x[2],
                };
                xs.push(x);
                ys.push(y + rng.next_normal(0.05));
            }
        }
        StressFamily::ScaleShift => {
            let w = rand_weights(&mut rng);
            let mut s = [1.0f32; D];
            let mut o = [0.0f32; D];
            let scales = [0.01f32, 1.0, 100.0, 1000.0];
            for i in 0..D {
                s[i] = scales[(rng.next_u64() % 4) as usize];
                o[i] = rng.next_f32_signed() * 500.0;
            }
            for _ in 0..n {
                let raw = rand_input(&mut rng);
                let mut x = [0.0f32; D];
                for i in 0..D {
                    x[i] = raw[i] * s[i] + o[i];
                }
                let y_raw = linear_dot(&w, &raw) + rng.next_normal(0.05);
                xs.push(x);
                ys.push(1000.0 * y_raw + 2500.0);
            }
        }
        StressFamily::HeavyTail => {
            let w = rand_weights(&mut rng);
            for _ in 0..n {
                let x = rand_input(&mut rng);
                let u = rng.next_f32_unit() - 0.5;
                let heavy = ((u * core::f32::consts::PI).tan() * 0.08).clamp(-6.0, 6.0);
                xs.push(x);
                ys.push(linear_dot(&w, &x) + heavy);
            }
        }
        StressFamily::LabelNoise => {
            let w = rand_weights(&mut rng);
            for _ in 0..n {
                let x = rand_input(&mut rng);
                let mut y = linear_dot(&w, &x) + rng.next_normal(0.05);
                if rng.next_f32_unit() < 0.15 {
                    y = rng.next_f32_signed() * 4.0;
                }
                xs.push(x);
                ys.push(y);
            }
        }
        StressFamily::Missingness => {
            let w = rand_weights(&mut rng);
            for _ in 0..n {
                let clean = rand_input(&mut rng);
                let y = linear_dot(&w, &clean) + rng.next_normal(0.05);
                let mut x = clean;
                for xi in &mut x {
                    if rng.next_f32_unit() < 0.20 {
                        *xi = f32::NAN;
                    }
                }
                xs.push(x);
                ys.push(y);
            }
        }
        StressFamily::Collinear => {
            let w = rand_weights(&mut rng);
            for _ in 0..n {
                let mut x = rand_input(&mut rng);
                let base = x[0];
                x[1] = base;
                x[2] = -base + 0.01 * rng.next_f32_signed();
                x[3] = 0.0;
                x[4] = 2.0;
                let y = linear_dot(&w, &x) + rng.next_normal(0.05);
                xs.push(x);
                ys.push(y);
            }
        }
        StressFamily::Lags => {
            let series = gen_series(&mut rng, n + D);
            for t in D..series.len() {
                let mut x = [0.0f32; D];
                for l in 1..=D {
                    x[l - 1] = series[t - l];
                }
                xs.push(x);
                ys.push(series[t]);
            }
        }
        StressFamily::AbruptFlip => {
            let w1 = rand_weights(&mut rng);
            let w2 = rand_weights(&mut rng);
            for t in 0..n {
                let x = rand_input(&mut rng);
                let w = if t < SHIFT_AT { &w1 } else { &w2 };
                xs.push(x);
                ys.push(linear_dot(w, &x) + rng.next_normal(0.05));
            }
        }
        StressFamily::GradualDrift => {
            let w1 = rand_weights(&mut rng);
            let w2 = rand_weights(&mut rng);
            for t in 0..n {
                let x = rand_input(&mut rng);
                let alpha = if t <= SHIFT_AT {
                    0.0f32
                } else if t >= SHIFT_AT + 64 {
                    1.0f32
                } else {
                    ((t - SHIFT_AT) as f32) / 64.0
                };
                let mut acc = 0.0f32;
                for i in 0..D {
                    acc += ((1.0 - alpha) * w1[i] + alpha * w2[i]) * x[i];
                }
                xs.push(x);
                ys.push(acc + rng.next_normal(0.05));
            }
        }
        StressFamily::PeriodicSwitch => {
            let w1 = rand_weights(&mut rng);
            let w2 = rand_weights(&mut rng);
            for t in 0..n {
                let x = rand_input(&mut rng);
                let w = if (t / 32) % 2 == 0 { &w1 } else { &w2 };
                xs.push(x);
                ys.push(linear_dot(w, &x) + rng.next_normal(0.05));
            }
        }
    }
    let shift_at = if family.has_shift() {
        match family {
            StressFamily::AbruptFlip => Some(SHIFT_AT),
            StressFamily::GradualDrift => Some(SHIFT_AT),
            StressFamily::PeriodicSwitch => Some(32),
            _ => None,
        }
    } else {
        None
    };
    let recovery_from = match family {
        StressFamily::GradualDrift => Some(SHIFT_AT + 64),
        _ => shift_at,
    };
    StressTask {
        xs,
        ys,
        shift_at,
        recovery_from,
    }
}

fn gen_series(rng: &mut SplitMix64, n: usize) -> Vec<f32> {
    let mut s = vec![0.0f32; n];
    for v in s.iter_mut().take(8) {
        *v = rng.next_f32_signed() * 0.5;
    }
    for t in 8..n {
        let v = 0.7 * s[t - 1] - 0.25 * s[t - 2]
            + 0.15 * (s[t - 3] * s[t - 4])
            + rng.next_normal(0.05);
        s[t] = v.clamp(-3.0, 3.0);
    }
    s
}

/// Online column-mean imputer shared by all models for NaN input cells.
#[derive(Clone, Debug)]
struct MeanImputer {
    sums: [f64; D],
    counts: [u64; D],
}

impl MeanImputer {
    fn new() -> Self {
        Self {
            sums: [0.0; D],
            counts: [0; D],
        }
    }

    fn fill(&self, x: &[f32; D]) -> [f32; D] {
        let mut out = *x;
        for i in 0..D {
            if !out[i].is_finite() {
                out[i] = if self.counts[i] > 0 {
                    (self.sums[i] / self.counts[i] as f64) as f32
                } else {
                    0.0
                };
            }
        }
        out
    }

    fn observe(&mut self, x: &[f32; D]) {
        for i in 0..D {
            if x[i].is_finite() {
                self.sums[i] += x[i] as f64;
                self.counts[i] += 1;
            }
        }
    }
}

pub(crate) struct TaskScore {
    pub(crate) mc_mse: f64,
    pub(crate) nlms_mse: f64,
    pub(crate) rls_mse: f64,
    pub(crate) mlp_mse: f64,
    pub(crate) floor_mse: f64,
    pub(crate) recovery: f64,
    pub(crate) mutations: u32,
}

pub(crate) fn mean_or_nan(v: &[f64]) -> f64 {
    if v.is_empty() {
        f64::NAN
    } else {
        v.iter().sum::<f64>() / (v.len() as f64)
    }
}

fn recover_ticks(mc_errs: &[f64], pre_end: usize, measure_from: usize) -> f64 {
    if pre_end == 0 || pre_end >= mc_errs.len() || measure_from >= mc_errs.len() {
        return f64::NAN;
    }
    let pre_start = pre_end.saturating_sub(16);
    let pre = mean_or_nan(&mc_errs[pre_start..pre_end]);
    let threshold = 1.5 * pre + 0.05;
    for t in measure_from..mc_errs.len() {
        let win_start = t.saturating_sub(7);
        let win = mean_or_nan(&mc_errs[win_start..=t]);
        if win <= threshold {
            return (t - measure_from) as f64;
        }
    }
    (mc_errs.len() - 1 - measure_from) as f64
}

fn eval_model(
    model: &mut dyn Predictor,
    xs: &[[f32; D]],
    ys: &[f32],
    eval_start: usize,
    collect_errs: bool,
) -> (f64, Vec<f64>) {
    let mut imputer = MeanImputer::new();
    let mut se = 0.0f64;
    let mut n = 0usize;
    let mut errs = if collect_errs {
        Vec::with_capacity(xs.len())
    } else {
        Vec::new()
    };
    for (t, (x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
        let filled = imputer.fill(x);
        let y_hat = model.step(&filled, y);
        let e = if y.is_finite() && y_hat.is_finite() {
            (y - y_hat) as f64
        } else {
            0.0
        };
        if collect_errs {
            errs.push(e * e);
        }
        if t >= eval_start {
            se += e * e;
            n += 1;
        }
        imputer.observe(x);
    }
    (se / (n.max(1) as f64), errs)
}

/// Stress protocol options. `Default` evaluates the default scalar graph (no opt-in
/// readout or wide encoder).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct StressOptions {
    /// Evaluate the opt-in mixed ridge-RLS readout (`Graph::new_rls`) instead of the
    /// default graph.
    pub rls: bool,
}

pub(crate) fn score_task(task: &StressTask, seed: u64, opts: StressOptions) -> TaskScore {
    let eval_start = task.xs.len() / 5;
    let mut mc = if opts.rls {
        Graph::new_rls(seed)
    } else {
        Graph::new(seed)
    };
    let (mc_mse, mc_errs) = eval_model(&mut mc, &task.xs, &task.ys, eval_start, true);
    let mut nlms = StdNlmsBaseline::default();
    let (nlms_mse, _) = eval_model(&mut nlms, &task.xs, &task.ys, eval_start, false);
    let mut rls = OnlineRlsBaseline::default();
    let (rls_mse, _) = eval_model(&mut rls, &task.xs, &task.ys, eval_start, false);
    let mut mlp = OnlineMlpBaseline::default();
    let (mlp_mse, _) = eval_model(&mut mlp, &task.xs, &task.ys, eval_start, false);
    let mut floor = NoOpMeanBaseline::default();
    let (floor_mse, _) = eval_model(&mut floor, &task.xs, &task.ys, eval_start, false);
    let recovery = match (task.shift_at, task.recovery_from) {
        (Some(pre_end), Some(from)) => recover_ticks(&mc_errs, pre_end, from),
        _ => f64::NAN,
    };
    TaskScore {
        mc_mse,
        nlms_mse,
        rls_mse,
        mlp_mse,
        floor_mse,
        recovery,
        mutations: mc.committed_mutations,
    }
}

#[derive(Clone, Debug)]
pub struct StressFamilyReport {
    pub name: &'static str,
    pub metric: &'static str,
    pub morphcore_mse: f64,
    pub std_nlms_mse: f64,
    pub online_rls_mse: f64,
    pub online_mlp_mse: f64,
    pub mean_floor_mse: f64,
    pub win_rate: f64,
    pub recovery_ticks: f64,
    pub mutations: u32,
    pub elapsed_us: u64,
}

#[derive(Clone, Debug)]
pub struct StressSummary {
    pub tasks: usize,
    pub wins: usize,
    pub mean_ratio: f64,
    pub worst_decile_ratio: f64,
    pub mean_recovery_ticks: f64,
}

/// Run all generated tasks with explicit options, returning one report per family plus
/// a summary.
pub fn run_stress_suite_with_options(
    seed: u64,
    workers: usize,
    opts: StressOptions,
) -> (Vec<StressFamilyReport>, StressSummary, u64) {
    use crate::parallel::map_ordered;
    let t0 = Instant::now();
    let total_tasks = FAMILY_COUNT * STRESS_SEEDS;
    let scores = map_ordered(total_tasks, workers, |idx| {
        let fi = idx / STRESS_SEEDS;
        let si = idx % STRESS_SEEDS;
        let family = StressFamily::ALL[fi];
        let task = generate_task(family, si);
        score_task(
            &task,
            seed ^ (fi as u64 + 1).wrapping_mul(0x9E37_79B9) ^ (si as u64 + 1),
            opts,
        )
    });
    let mut reports = Vec::with_capacity(FAMILY_COUNT);
    let mut ratios = Vec::with_capacity(total_tasks);
    let mut wins = 0usize;
    let mut recoveries = Vec::new();
    for fi in 0..FAMILY_COUNT {
        let family = StressFamily::ALL[fi];
        let slice = &scores[fi * STRESS_SEEDS..(fi + 1) * STRESS_SEEDS];
        let mut mc = Vec::new();
        let mut nlms = Vec::new();
        let mut rls = Vec::new();
        let mut mlp = Vec::new();
        let mut floor = Vec::new();
        let mut rec = Vec::new();
        let mut muts = 0u32;
        for s in slice {
            mc.push(s.mc_mse);
            nlms.push(s.nlms_mse);
            rls.push(s.rls_mse);
            mlp.push(s.mlp_mse);
            floor.push(s.floor_mse);
            muts += s.mutations;
            if family.has_shift() {
                rec.push(s.recovery);
                recoveries.push(s.recovery);
            }
            let best_base = s.nlms_mse.min(s.rls_mse).min(s.mlp_mse);
            let ratio = s.mc_mse / best_base.max(1e-9);
            ratios.push(ratio);
            if s.mc_mse <= best_base {
                wins += 1;
            }
        }
        let win_rate = slice
            .iter()
            .filter(|s| s.mc_mse <= s.nlms_mse.min(s.rls_mse).min(s.mlp_mse))
            .count() as f64
            / (STRESS_SEEDS as f64);
        reports.push(StressFamilyReport {
            name: family.name(),
            metric: "MSE",
            morphcore_mse: mean_or_nan(&mc),
            std_nlms_mse: mean_or_nan(&nlms),
            online_rls_mse: mean_or_nan(&rls),
            online_mlp_mse: mean_or_nan(&mlp),
            mean_floor_mse: mean_or_nan(&floor),
            win_rate,
            recovery_ticks: if rec.is_empty() {
                f64::NAN
            } else {
                mean_or_nan(&rec)
            },
            mutations: muts,
            elapsed_us: 0,
        });
    }
    ratios.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let total_ratio = ratios.iter().sum::<f64>();
    let mean_ratio = total_ratio / (ratios.len().max(1) as f64);
    let decile = ((ratios.len() as f64) * 0.1).ceil().max(1.0) as usize;
    let worst_decile_ratio = mean_or_nan(&ratios[ratios.len().saturating_sub(decile)..]);
    let summary = StressSummary {
        tasks: total_tasks,
        wins,
        mean_ratio,
        worst_decile_ratio,
        mean_recovery_ticks: if recoveries.is_empty() {
            f64::NAN
        } else {
            mean_or_nan(&recoveries)
        },
    };
    (reports, summary, t0.elapsed().as_micros() as u64)
}

/// Run all generated tasks (`StressOptions::default()`), returning one report per
/// family plus a summary.
pub fn run_stress_suite_with_workers(
    seed: u64,
    workers: usize,
) -> (Vec<StressFamilyReport>, StressSummary, u64) {
    run_stress_suite_with_options(seed, workers, StressOptions::default())
}

/// Single-core deterministic stress suite (`workers = 1`).
pub fn run_stress_suite(seed: u64) -> (Vec<StressFamilyReport>, StressSummary, u64) {
    run_stress_suite_with_workers(seed, 1)
}
