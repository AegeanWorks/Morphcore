//! Sealed randomized evaluation protocol (`morphcore sealed`, P11 follow-up M0).
//!
//! Unlike `stress` (11 hand-authored families whose *structure* is fixed: lag
//! depth, shift time, switch period, columns used, ...), `sealed` samples the
//! task structure itself per seed from a distribution: a fresh feature-slot
//! permutation, sample length, lag count and lag offsets, shift/drift timing,
//! switch period, noise scale/tail, missing rate, scaling and transform form.
//! It uses its own seed namespace and reports per-family per-seed spread plus a
//! deterministic bootstrap 90% CI, so a single hand-tuned family win cannot
//! read as systemic adaptivity.
//!
//! The numerical protocol (20% burn-in, online mean imputation of NaN inputs,
//! baselines: `std-nlms`, `online-rls`, `online-mlp`, floor) matches `stress`
//! so the two scoreboards are directly comparable.

use std::time::Instant;

use crate::prng::SplitMix64;
use crate::stress::{mean_or_nan, score_task, StressOptions, StressTask};
use crate::D;

/// Number of sampled seeds per family.
pub const SEALED_SEEDS: usize = 12;
pub const SEALED_FAMILY_COUNT: usize = 11;
pub const SEALED_TABULAR_MIN: usize = 180;
pub const SEALED_TABULAR_MAX: usize = 299;
pub const SEALED_SERIES_MIN: usize = 260;
pub const SEALED_SERIES_MAX: usize = 419;
/// Seed namespace, distinct from `stress` (`0x5EED_57E5`), `bench`, `swarm`.
pub const SEALED_SEED_TAG: u64 = 0x5EA1_ED17_BA5E_0001;
const BOOTSTRAP_ROUNDS: usize = 1000;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SealedFamily {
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

impl SealedFamily {
    pub const ALL: [SealedFamily; SEALED_FAMILY_COUNT] = [
        SealedFamily::LinearMixture,
        SealedFamily::NonlinearMixture,
        SealedFamily::ScaleShift,
        SealedFamily::HeavyTail,
        SealedFamily::LabelNoise,
        SealedFamily::Missingness,
        SealedFamily::Collinear,
        SealedFamily::Lags,
        SealedFamily::AbruptFlip,
        SealedFamily::GradualDrift,
        SealedFamily::PeriodicSwitch,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            SealedFamily::LinearMixture => "1-linear-mixture",
            SealedFamily::NonlinearMixture => "2-nonlinear-mixture",
            SealedFamily::ScaleShift => "3-scale-shift",
            SealedFamily::HeavyTail => "4-heavy-tail",
            SealedFamily::LabelNoise => "5-label-noise",
            SealedFamily::Missingness => "6-missingness",
            SealedFamily::Collinear => "7-collinear",
            SealedFamily::Lags => "8-lags",
            SealedFamily::AbruptFlip => "9-abrupt-flip",
            SealedFamily::GradualDrift => "10-gradual-drift",
            SealedFamily::PeriodicSwitch => "11-periodic-switch",
        }
    }

    pub const fn has_shift(self) -> bool {
        matches!(
            self,
            SealedFamily::AbruptFlip | SealedFamily::GradualDrift | SealedFamily::PeriodicSwitch
        )
    }

    pub const fn is_series(self) -> bool {
        matches!(
            self,
            SealedFamily::Lags
                | SealedFamily::AbruptFlip
                | SealedFamily::GradualDrift
                | SealedFamily::PeriodicSwitch
        )
    }
}

fn rand_perm(rng: &mut SplitMix64) -> [usize; D] {
    let mut p = [0usize, 1, 2, 3, 4, 5, 6, 7];
    for i in (1..D).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        p.swap(i, j);
    }
    p
}

fn apply_perm(x: &mut [f32; D], perm: &[usize; D]) {
    let orig = *x;
    for i in 0..D {
        x[i] = orig[perm[i]];
    }
}

fn rand_weights(rng: &mut SplitMix64) -> [f32; D] {
    let mut w = [0.0f32; D];
    for wi in w.iter_mut() {
        *wi = rng.next_f32_signed() * 1.2;
    }
    w
}

fn rand_input(rng: &mut SplitMix64) -> [f32; D] {
    let mut x = [0.0f32; D];
    for xi in x.iter_mut() {
        *xi = rng.next_f32_signed();
    }
    x
}

fn linear_dot(w: &[f32; D], x: &[f32; D]) -> f32 {
    let mut acc = 0.0f32;
    for i in 0..D {
        acc += w[i] * x[i];
    }
    acc
}

fn sample_noise(rng: &mut SplitMix64, sigma: f32, heavy: bool) -> f32 {
    if heavy {
        let u = rng.next_f32_unit() - 0.5;
        ((u * core::f32::consts::PI).tan() * sigma * 0.5).clamp(-8.0, 8.0)
    } else {
        rng.next_normal(sigma)
    }
}

/// Deterministic generator for `(family, seed_idx)`. Every task samples its own
/// structure: sample length, slot permutation, noise tail/scale, optional light
/// missingness, and the family-specific structural parameters (lag offsets,
/// shift time, drift duration, switch period, scales, collinear pattern, ...).
pub fn generate_task(family: SealedFamily, seed_idx: usize) -> StressTask {
    let mut rng =
        SplitMix64::from_scenario(SEALED_SEED_TAG ^ (family as u64 + 1), seed_idx as u64 + 1);
    let n = if family.is_series() {
        SEALED_SERIES_MIN
            + (rng.next_u64() as usize) % (SEALED_SERIES_MAX - SEALED_SERIES_MIN + 1)
    } else {
        SEALED_TABULAR_MIN
            + (rng.next_u64() as usize) % (SEALED_TABULAR_MAX - SEALED_TABULAR_MIN + 1)
    };
    let perm = rand_perm(&mut rng);
    let noise_sigma = 0.01 + rng.next_f32_unit() * 0.24;
    let extra_missing = if family != SealedFamily::Missingness && rng.next_f32_unit() < 0.15 {
        0.03 + rng.next_f32_unit() * 0.05
    } else {
        0.0
    };
    let mut xs: Vec<[f32; D]> = Vec::with_capacity(n);
    let mut ys: Vec<f32> = Vec::with_capacity(n);
    let mut shift_at: Option<usize> = None;
    let mut recovery_from: Option<usize> = None;

    match family {
        SealedFamily::LinearMixture => {
            let mut w = rand_weights(&mut rng);
            for wi in w.iter_mut() {
                if rng.next_f32_unit() < 0.20 {
                    *wi = 0.0;
                }
            }
            let heavy = rng.next_f32_unit() < 0.15;
            for _ in 0..n {
                let mut x = rand_input(&mut rng);
                let y = linear_dot(&w, &x) + sample_noise(&mut rng, noise_sigma, heavy);
                apply_perm(&mut x, &perm);
                xs.push(x);
                ys.push(y);
            }
        }
        SealedFamily::NonlinearMixture => {
            let form = (rng.next_u64() % 4) as u8;
            let cols = rand_perm(&mut rng);
            let (a, b, c) = (
                rng.next_f32_signed() * 1.1,
                rng.next_f32_signed() * 1.1,
                rng.next_f32_signed() * 0.9,
            );
            let freq = 1.0f32 + (rng.next_u64() % 3) as f32 * 0.5;
            let thr = rng.next_f32_signed() * 0.4;
            for _ in 0..n {
                let mut x = rand_input(&mut rng);
                let y = match form {
                    0 => {
                        a * (x[cols[0]] * x[cols[1]])
                            + b * (x[cols[2]] * x[cols[3]])
                            + c * x[cols[4]].abs()
                    }
                    1 => {
                        a * x[cols[0]]
                            + b * (if x[cols[1]] > thr { 1.0 } else { -1.0 })
                            + c * x[cols[2]].abs()
                    }
                    2 => {
                        a * x[cols[0]].abs()
                            + b * (freq * x[cols[1]]).sin()
                            + c * (x[cols[2]] * x[cols[3]])
                    }
                    _ => {
                        a * (freq * x[cols[0]]).tanh()
                            + b * (x[cols[1]] * x[cols[1]])
                            + c * x[cols[2]]
                    }
                };
                apply_perm(&mut x, &perm);
                xs.push(x);
                ys.push(y + rng.next_normal(noise_sigma));
            }
        }
        SealedFamily::ScaleShift => {
            let w = rand_weights(&mut rng);
            let scales = [0.01f32, 0.1, 1.0, 10.0, 100.0, 1000.0];
            let tscales = [0.1f32, 1.0, 10.0, 100.0, 1000.0];
            let mut s = [1.0f32; D];
            let mut o = [0.0f32; D];
            for i in 0..D {
                s[i] = scales[(rng.next_u64() % 6) as usize];
                o[i] = rng.next_f32_signed() * 500.0;
            }
            let ts = tscales[(rng.next_u64() % 5) as usize] * (0.5 + rng.next_f32_unit());
            let to = rng.next_f32_signed() * 2500.0;
            for _ in 0..n {
                let raw = rand_input(&mut rng);
                let mut x = [0.0f32; D];
                for i in 0..D {
                    x[i] = raw[i] * s[i] + o[i];
                }
                let y = ts * linear_dot(&w, &raw) + to + rng.next_normal(noise_sigma * ts);
                apply_perm(&mut x, &perm);
                xs.push(x);
                ys.push(y);
            }
        }
        SealedFamily::HeavyTail => {
            let w = rand_weights(&mut rng);
            let hscale = 0.03 + rng.next_f32_unit() * 0.12;
            let hclip = 3.0 + rng.next_f32_unit() * 7.0;
            for _ in 0..n {
                let mut x = rand_input(&mut rng);
                let u = rng.next_f32_unit() - 0.5;
                let heavy = ((u * core::f32::consts::PI).tan() * hscale).clamp(-hclip, hclip);
                let y = linear_dot(&w, &x) + heavy + rng.next_normal(noise_sigma * 0.5);
                apply_perm(&mut x, &perm);
                xs.push(x);
                ys.push(y);
            }
        }
        SealedFamily::LabelNoise => {
            let w = rand_weights(&mut rng);
            let p = 0.05 + rng.next_f32_unit() * 0.15;
            let amp = 2.0 + rng.next_f32_unit() * 3.0;
            for _ in 0..n {
                let mut x = rand_input(&mut rng);
                let mut y = linear_dot(&w, &x) + rng.next_normal(noise_sigma);
                if rng.next_f32_unit() < p {
                    y = rng.next_f32_signed() * amp;
                }
                apply_perm(&mut x, &perm);
                xs.push(x);
                ys.push(y);
            }
        }
        SealedFamily::Missingness => {
            let w = rand_weights(&mut rng);
            let p = 0.10 + rng.next_f32_unit() * 0.18;
            for _ in 0..n {
                let mut x = rand_input(&mut rng);
                let y = linear_dot(&w, &x) + rng.next_normal(noise_sigma);
                apply_perm(&mut x, &perm);
                for xi in x.iter_mut() {
                    if rng.next_f32_unit() < p {
                        *xi = f32::NAN;
                    }
                }
                xs.push(x);
                ys.push(y);
            }
        }
        SealedFamily::Collinear => {
            let w = rand_weights(&mut rng);
            let cols = rand_perm(&mut rng);
            let n_zero = 1 + (rng.next_u64() % 3) as usize;
            let n_const = 1 + (rng.next_u64() % 2) as usize;
            let const_val = if rng.next_f32_unit() < 0.5 { 2.0 } else { -1.5 };
            let zero_end = n_zero.min(D - 2);
            let const_end = (zero_end + n_const).min(D - 1);
            let mut src = [0usize; D];
            for j in const_end..D {
                let mut s_idx = (rng.next_u64() as usize) % D;
                if s_idx == cols[j] {
                    s_idx = (s_idx + 1) % D;
                }
                src[j] = s_idx;
            }
            for _ in 0..n {
                let base = rand_input(&mut rng);
                let mut x = base;
                for j in 0..zero_end {
                    x[cols[j]] = 0.0;
                }
                for j in zero_end..const_end {
                    x[cols[j]] = const_val;
                }
                for j in const_end..D {
                    let v = base[src[j]];
                    x[cols[j]] = if rng.next_f32_unit() < 0.5 {
                        v
                    } else {
                        -v + 0.01 * rng.next_f32_signed()
                    };
                }
                let y = linear_dot(&w, &x) + rng.next_normal(noise_sigma);
                apply_perm(&mut x, &perm);
                xs.push(x);
                ys.push(y);
            }
        }
        SealedFamily::Lags => {
            let lag_count = 2 + (rng.next_u64() % 7) as usize;
            let mut pool: [usize; 16] = core::array::from_fn(|i| i + 1);
            let mut lags: Vec<usize> = Vec::with_capacity(lag_count);
            let mut pool_len = pool.len();
            for _ in 0..lag_count {
                let idx = (rng.next_u64() as usize) % pool_len;
                lags.push(pool[idx]);
                pool[idx] = pool[pool_len - 1];
                pool_len -= 1;
            }
            for i in (1..lags.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                lags.swap(i, j);
            }
            let max_lag = *lags.iter().max().unwrap_or(&1);
            let c1 = 0.55 + rng.next_f32_unit() * 0.30;
            let c2 = -(0.10 + rng.next_f32_unit() * 0.30);
            let c3 = rng.next_f32_unit() * 0.25;
            let clip = 3.0 + rng.next_f32_unit();
            let sn = 0.02 + rng.next_f32_unit() * 0.10;
            let mut series = vec![0.0f32; n + max_lag + 8];
            for v in series.iter_mut().take(8) {
                *v = rng.next_f32_signed() * 0.5;
            }
            for t in 8..series.len() {
                let v = c1 * series[t - 1]
                    + c2 * series[t - 2]
                    + c3 * (series[t - 3] * series[t - 4])
                    + rng.next_normal(sn);
                series[t] = v.clamp(-clip, clip);
            }
            for t in (max_lag + 8)..series.len() {
                let mut x = [0.0f32; D];
                for (slot, lag) in lags.iter().enumerate() {
                    x[slot] = series[t - lag];
                }
                xs.push(x);
                ys.push(series[t]);
            }
        }
        SealedFamily::AbruptFlip => {
            let w1 = rand_weights(&mut rng);
            let w2 = rand_weights(&mut rng);
            let lo = (n as f64 * 0.4) as usize;
            let span = ((n as f64 * 0.2) as usize).max(1);
            let shift = lo + (rng.next_u64() as usize) % span;
            for t in 0..n {
                let mut x = rand_input(&mut rng);
                let w = if t < shift { &w1 } else { &w2 };
                let y = linear_dot(w, &x) + rng.next_normal(noise_sigma);
                apply_perm(&mut x, &perm);
                xs.push(x);
                ys.push(y);
            }
            shift_at = Some(shift);
            recovery_from = Some(shift);
        }
        SealedFamily::GradualDrift => {
            let w1 = rand_weights(&mut rng);
            let w2 = rand_weights(&mut rng);
            let lo = (n as f64 * 0.35) as usize;
            let span = ((n as f64 * 0.2) as usize).max(1);
            let shift = lo + (rng.next_u64() as usize) % span;
            let dur = 24 + (rng.next_u64() % 73) as usize;
            for t in 0..n {
                let mut x = rand_input(&mut rng);
                let alpha = if t <= shift {
                    0.0f32
                } else if t >= shift + dur {
                    1.0f32
                } else {
                    ((t - shift) as f32) / (dur as f32)
                };
                let mut acc = 0.0f32;
                for i in 0..D {
                    acc += ((1.0 - alpha) * w1[i] + alpha * w2[i]) * x[i];
                }
                let y = acc + rng.next_normal(noise_sigma);
                apply_perm(&mut x, &perm);
                xs.push(x);
                ys.push(y);
            }
            shift_at = Some(shift);
            recovery_from = Some(shift + dur);
        }
        SealedFamily::PeriodicSwitch => {
            let w1 = rand_weights(&mut rng);
            let w2 = rand_weights(&mut rng);
            let period = 16 + (rng.next_u64() % 33) as usize;
            for t in 0..n {
                let mut x = rand_input(&mut rng);
                let w = if (t / period) % 2 == 0 { &w1 } else { &w2 };
                let y = linear_dot(w, &x) + rng.next_normal(noise_sigma);
                apply_perm(&mut x, &perm);
                xs.push(x);
                ys.push(y);
            }
            shift_at = Some(period);
            recovery_from = Some(period);
        }
    }

    if extra_missing > 0.0 {
        for x in xs.iter_mut() {
            for xi in x.iter_mut() {
                if rng.next_f32_unit() < extra_missing {
                    *xi = f32::NAN;
                }
            }
        }
    }

    StressTask {
        xs,
        ys,
        shift_at,
        recovery_from,
    }
}

#[derive(Clone, Debug)]
pub struct SealedFamilyReport {
    pub name: &'static str,
    pub morphcore_mse: f64,
    pub std_nlms_mse: f64,
    pub online_rls_mse: f64,
    pub online_mlp_mse: f64,
    pub mean_floor_mse: f64,
    pub win_rate: f64,
    pub ratio_mean: f64,
    pub ratio_median: f64,
    pub ratio_min: f64,
    pub ratio_max: f64,
    pub recovery_ticks: f64,
    pub mutations: u32,
}

#[derive(Clone, Debug)]
pub struct SealedSummary {
    pub tasks: usize,
    pub wins: usize,
    pub mean_ratio: f64,
    pub ratio_median: f64,
    pub worst_decile_ratio: f64,
    pub ci90_low: f64,
    pub ci90_high: f64,
    pub mean_recovery_ticks: f64,
}

fn sorted_copy(v: &[f64]) -> Vec<f64> {
    let mut out = v.to_vec();
    out.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    out
}

fn median_sorted(sorted: &[f64]) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let m = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[m]
    } else {
        0.5 * (sorted[m - 1] + sorted[m])
    }
}

/// Deterministic bootstrap 90% CI of the mean ratio (percentile method).
fn bootstrap_ci90(ratios: &[f64]) -> (f64, f64) {
    if ratios.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let mut rng = SplitMix64::from_scenario(SEALED_SEED_TAG ^ 0xB007, 1);
    let n = ratios.len();
    let mut means = Vec::with_capacity(BOOTSTRAP_ROUNDS);
    for _ in 0..BOOTSTRAP_ROUNDS {
        let mut sum = 0.0f64;
        for _ in 0..n {
            let i = (rng.next_u64() as usize) % n;
            sum += ratios[i];
        }
        means.push(sum / (n as f64));
    }
    let sorted = sorted_copy(&means);
    let lo_idx = ((BOOTSTRAP_ROUNDS as f64) * 0.05) as usize;
    let hi_idx = (((BOOTSTRAP_ROUNDS - 1) as f64) * 0.95) as usize;
    (sorted[lo_idx], sorted[hi_idx])
}

/// Run `seeds` sampled tasks per family, returning per-family reports, the overall
/// summary (with bootstrap 90% CI), and elapsed microseconds.
pub fn run_sealed_suite_seeds_with_options(
    seed: u64,
    workers: usize,
    opts: StressOptions,
    seeds: usize,
) -> (Vec<SealedFamilyReport>, SealedSummary, u64) {
    use crate::parallel::map_ordered;
    let seeds = seeds.max(1);
    let t0 = Instant::now();
    let total = SEALED_FAMILY_COUNT * seeds;
    let scores = map_ordered(total, workers, |idx| {
        let fi = idx / seeds;
        let si = idx % seeds;
        let task = generate_task(SealedFamily::ALL[fi], si);
        let task_seed = seed ^ (fi as u64 + 1).wrapping_mul(0x9E37_79B9) ^ (si as u64 + 1);
        score_task(&task, task_seed, opts)
    });

    let mut reports = Vec::with_capacity(SEALED_FAMILY_COUNT);
    let mut all_ratios = Vec::with_capacity(total);
    let mut all_recoveries = Vec::new();
    let mut total_wins = 0usize;
    for fi in 0..SEALED_FAMILY_COUNT {
        let family = SealedFamily::ALL[fi];
        let slice = &scores[fi * seeds..(fi + 1) * seeds];
        let mut mc = Vec::with_capacity(seeds);
        let mut nlms = Vec::with_capacity(seeds);
        let mut rls = Vec::with_capacity(seeds);
        let mut mlp = Vec::with_capacity(seeds);
        let mut floor = Vec::with_capacity(seeds);
        let mut ratios = Vec::with_capacity(seeds);
        let mut rec = Vec::new();
        let mut wins = 0usize;
        let mut muts = 0u32;
        for s in slice {
            mc.push(s.mc_mse);
            nlms.push(s.nlms_mse);
            rls.push(s.rls_mse);
            mlp.push(s.mlp_mse);
            floor.push(s.floor_mse);
            muts += s.mutations;
            let best_base = s.nlms_mse.min(s.rls_mse).min(s.mlp_mse);
            let ratio = s.mc_mse / best_base.max(1e-9);
            ratios.push(ratio);
            all_ratios.push(ratio);
            if s.mc_mse <= best_base {
                wins += 1;
                total_wins += 1;
            }
            if family.has_shift() {
                rec.push(s.recovery);
                all_recoveries.push(s.recovery);
            }
        }
        let sorted = sorted_copy(&ratios);
        reports.push(SealedFamilyReport {
            name: family.name(),
            morphcore_mse: mean_or_nan(&mc),
            std_nlms_mse: mean_or_nan(&nlms),
            online_rls_mse: mean_or_nan(&rls),
            online_mlp_mse: mean_or_nan(&mlp),
            mean_floor_mse: mean_or_nan(&floor),
            win_rate: wins as f64 / (seeds as f64),
            ratio_mean: mean_or_nan(&ratios),
            ratio_median: median_sorted(&sorted),
            ratio_min: sorted.first().copied().unwrap_or(f64::NAN),
            ratio_max: sorted.last().copied().unwrap_or(f64::NAN),
            recovery_ticks: mean_or_nan(&rec),
            mutations: muts,
        });
    }

    let sorted_all = sorted_copy(&all_ratios);
    let mean_ratio = mean_or_nan(&all_ratios);
    let ratio_median = median_sorted(&sorted_all);
    let decile = ((sorted_all.len() as f64) * 0.1).ceil().max(1.0) as usize;
    let worst_decile_ratio = mean_or_nan(&sorted_all[sorted_all.len().saturating_sub(decile)..]);
    let (ci90_low, ci90_high) = bootstrap_ci90(&all_ratios);
    let summary = SealedSummary {
        tasks: total,
        wins: total_wins,
        mean_ratio,
        ratio_median,
        worst_decile_ratio,
        ci90_low,
        ci90_high,
        mean_recovery_ticks: mean_or_nan(&all_recoveries),
    };
    (reports, summary, t0.elapsed().as_micros() as u64)
}

/// Run the full sealed suite (12 seeds per family) with explicit options.
pub fn run_sealed_suite_with_options(
    seed: u64,
    workers: usize,
    opts: StressOptions,
) -> (Vec<SealedFamilyReport>, SealedSummary, u64) {
    run_sealed_suite_seeds_with_options(seed, workers, opts, SEALED_SEEDS)
}

/// Single-core deterministic sealed suite with explicit options.
pub fn run_sealed_suite(seed: u64, opts: StressOptions) -> (Vec<SealedFamilyReport>, SealedSummary, u64) {
    run_sealed_suite_with_options(seed, 1, opts)
}
