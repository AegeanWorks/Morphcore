//! Seven deterministic, anti-gaming continual-learning benchmark scenarios
//! (3 seeds: 1 dev + 2 holdout) and prequential telemetry runner.

use std::time::Instant;

use crate::parallel::map_ordered;
use crate::prng::SplitMix64;
use crate::{Predictor, D};

pub const SEED_COUNT: usize = 3;
pub const SCENARIO_COUNT: usize = 7;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ScenarioId {
    CompositionalShift = 0,
    MultiModalSimultaneity = 1,
    OverlappingConceptSwitch = 2,
    NestedDriftRates = 3,
    RevisitWithTransfer = 4,
    LongHorizonPlasticity = 5,
    StationaryNoisySpikes = 6,
}

impl ScenarioId {
    pub const ALL: [ScenarioId; SCENARIO_COUNT] = [
        ScenarioId::CompositionalShift,
        ScenarioId::MultiModalSimultaneity,
        ScenarioId::OverlappingConceptSwitch,
        ScenarioId::NestedDriftRates,
        ScenarioId::RevisitWithTransfer,
        ScenarioId::LongHorizonPlasticity,
        ScenarioId::StationaryNoisySpikes,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            ScenarioId::CompositionalShift => "1-compositional-shift",
            ScenarioId::MultiModalSimultaneity => "2-multi-modal",
            ScenarioId::OverlappingConceptSwitch => "3-overlapping-switch",
            ScenarioId::NestedDriftRates => "4-nested-drift",
            ScenarioId::RevisitWithTransfer => "5-revisit-transfer",
            ScenarioId::LongHorizonPlasticity => "6-long-horizon-20",
            ScenarioId::StationaryNoisySpikes => "7-stationary-spikes",
        }
    }

    pub const fn sample_count(self) -> usize {
        match self {
            ScenarioId::LongHorizonPlasticity => 20 * 64,
            _ => 256,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct Sample {
    pub x: [f32; D],
    pub y: f32,
}

/// Generate a deterministic stream for `(scenario, seed_idx)`.
pub fn generate_stream(scenario: ScenarioId, seed_idx: usize) -> Vec<Sample> {
    let n = scenario.sample_count();
    let mut rng = SplitMix64::from_scenario(scenario as u64 + 1, seed_idx as u64 + 1);
    let mut out = Vec::with_capacity(n);

    // Pre-generate 20 shift weight vectors for Scenario 6.
    let mut shift_weights = [[0.0f32; D]; 20];
    if scenario == ScenarioId::LongHorizonPlasticity {
        for sw in &mut shift_weights {
            for w in sw.iter_mut() {
                *w = rng.next_f32_signed() * 1.2;
            }
        }
    }

    for t in 0..n {
        let mut x = [0.0f32; D];
        for xi in &mut x {
            *xi = rng.next_f32_signed();
        }
        let noise = rng.next_normal(0.05);

        let y = match scenario {
            ScenarioId::CompositionalShift => {
                if t < 128 {
                    0.9 * x[0] - 0.7 * x[1] + 0.5 * x[2] + noise
                } else {
                    1.4 * (x[0] * x[1]) - 1.1 * (x[2] * x[3]) + 0.8 * x[4].abs() + noise
                }
            }
            ScenarioId::MultiModalSimultaneity => {
                if x[0] >= 0.0 {
                    1.2 * x[1] - 0.8 * x[2] + 0.4 + noise
                } else {
                    -1.1 * x[3] + 0.9 * x[4] - 0.5 + noise
                }
            }
            ScenarioId::OverlappingConceptSwitch => {
                if t < 128 {
                    1.0 * x[0] + 0.8 * x[1] - 0.6 * x[2] + noise
                } else {
                    -1.0 * x[0] - 0.8 * x[1] + 0.9 * x[3] + noise
                }
            }
            ScenarioId::NestedDriftRates => {
                let fast = if (t / 16) % 2 == 0 { 1.1 } else { -1.1 };
                let slow = if (t / 64) % 2 == 0 { 0.8 } else { -0.8 };
                fast * x[0] + slow * x[1] + 0.7 * x[2] - 0.5 * x[3] + 0.4 * x[4] + noise
            }
            ScenarioId::RevisitWithTransfer => {
                let shared = 0.9 * (x[0] * x[1]);
                match t / 64 {
                    0 | 3 => shared + 0.8 * x[2] - 0.6 * x[3] + noise, // Regime A (1st & revisit)
                    1 => shared - 0.9 * x[4] + 0.7 * x[5] + noise,     // Regime B (shares x0*x1)
                    _ => -0.8 * x[6] + 1.0 * x[7] + noise,             // Regime C (disjoint)
                }
            }
            ScenarioId::LongHorizonPlasticity => {
                let phase = (t / 64).min(19);
                let mut acc = 0.0f32;
                for i in 0..D {
                    acc += shift_weights[phase][i] * x[i];
                }
                acc + noise
            }
            ScenarioId::StationaryNoisySpikes => {
                let base = 0.8 * x[0] - 0.6 * x[1] + 0.5 * x[2] - 0.4 * x[3];
                let spike = if rng.next_f32_unit() < 0.05 {
                    if rng.next_f32_unit() < 0.5 {
                        6.0
                    } else {
                        -6.0
                    }
                } else {
                    0.0
                };
                base + noise + spike
            }
        };
        out.push(Sample { x, y });
    }
    out
}

#[derive(Clone, Debug)]
pub struct ModelScenarioResult {
    pub model_name: &'static str,
    pub scenario: ScenarioId,
    pub mean_mse: f64,
    pub worst_mse: f64,
    pub first_phase_mse: f64,
    pub last_phase_mse: f64,
    pub elapsed_us: u64,
    pub ns_per_sample: f64,
    pub state_bytes: usize,
    pub topology_changed: bool,
    pub mean_mutations: f64,
}

/// Evaluate a model factory across all `SEED_COUNT` deterministic seeds on one scenario.
pub fn evaluate_model<P, F>(scenario: ScenarioId, mut factory: F) -> ModelScenarioResult
where
    P: Predictor,
    F: FnMut() -> P,
{
    let n = scenario.sample_count();
    let streams: Vec<Vec<Sample>> = (0..SEED_COUNT)
        .map(|s| generate_stream(scenario, s))
        .collect();

    let mut total_mse = 0.0f64;
    let mut worst_mse = 0.0f64;
    let mut first_phase_sum = 0.0f64;
    let mut last_phase_sum = 0.0f64;
    let mut total_mutations = 0u64;
    let mut any_topo_change = false;
    let mut model_name = "";
    let mut state_bytes = 0usize;

    let t0 = Instant::now();
    for stream in &streams {
        let mut model = factory();
        model_name = model.name();
        state_bytes = model.state_bytes();
        let init_hash = model.topology_hash();

        let mut se_all = 0.0f64;
        let mut se_first = 0.0f64;
        let mut se_last = 0.0f64;
        let phase_len = 64usize.min(n);

        for (t, sample) in stream.iter().enumerate() {
            let y_hat = model.step(&sample.x, sample.y);
            let err = (sample.y - y_hat) as f64;
            let err2 = err * err;
            se_all += err2;
            if t < phase_len {
                se_first += err2;
            }
            if t >= n - phase_len {
                se_last += err2;
            }
        }

        let mse = se_all / (n as f64);
        total_mse += mse;
        if mse > worst_mse {
            worst_mse = mse;
        }
        first_phase_sum += se_first / (phase_len as f64);
        last_phase_sum += se_last / (phase_len as f64);
        total_mutations += model.committed_mutations() as u64;
        if model.topology_hash() != init_hash {
            any_topo_change = true;
        }
    }
    let elapsed_ns = t0.elapsed().as_nanos() as u64;
    let elapsed_us = elapsed_ns / 1_000;
    let total_samples = (n * SEED_COUNT) as f64;

    ModelScenarioResult {
        model_name,
        scenario,
        mean_mse: total_mse / (SEED_COUNT as f64),
        worst_mse,
        first_phase_mse: first_phase_sum / (SEED_COUNT as f64),
        last_phase_mse: last_phase_sum / (SEED_COUNT as f64),
        elapsed_us,
        ns_per_sample: (elapsed_ns as f64) / total_samples,
        state_bytes,
        topology_changed: any_topo_change,
        mean_mutations: (total_mutations as f64) / (SEED_COUNT as f64),
    }
}

/// Run all 4 baselines + MorphCore across all 7 scenarios on `workers` threads
/// (`0` = auto), preserving deterministic scenario-major model order.
pub fn run_full_suite_with_workers(workers: usize) -> (Vec<ModelScenarioResult>, u64) {
    let t0 = Instant::now();
    let results = map_ordered(SCENARIO_COUNT * 5, workers, |idx| {
        evaluate_bench_entry(idx)
    });
    (results, t0.elapsed().as_micros() as u64)
}

fn evaluate_bench_entry(idx: usize) -> ModelScenarioResult {
    use crate::baselines::{
        FixedNlmsBaseline, FlatMoeBaseline, NoOpMeanBaseline, ResetNlmsBaseline,
    };
    use crate::graph::Graph;
    let scenario = ScenarioId::ALL[idx / 5];
    match idx % 5 {
        0 => evaluate_model(scenario, NoOpMeanBaseline::default),
        1 => evaluate_model(scenario, FixedNlmsBaseline::default),
        2 => evaluate_model(scenario, ResetNlmsBaseline::default),
        3 => evaluate_model(scenario, FlatMoeBaseline::default),
        _ => evaluate_model(scenario, || Graph::new(0x5EED_0001)),
    }
}

/// Median-of-`reps` benchmark run: repeats the full suite and reports the per-entry
/// median `ns_per_sample` / `elapsed_us` (MSE fields are deterministic and identical
/// across reps). `benchmark.rs` timing is quantised to whole microseconds per rep, so
/// `reps >= 5` is recommended on noisy hosts.
pub fn run_full_suite_median_with_workers(
    workers: usize,
    reps: usize,
) -> (Vec<ModelScenarioResult>, u64) {
    let reps = reps.max(1);
    if reps == 1 {
        return run_full_suite_with_workers(workers);
    }
    let t0 = Instant::now();
    let mut runs: Vec<Vec<ModelScenarioResult>> = Vec::with_capacity(reps);
    for _ in 0..reps {
        runs.push(map_ordered(SCENARIO_COUNT * 5, workers, evaluate_bench_entry));
    }
    let mut out = runs[0].clone();
    for (idx, entry) in out.iter_mut().enumerate() {
        let mut ns: Vec<f64> = runs.iter().map(|r| r[idx].ns_per_sample).collect();
        ns.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        entry.ns_per_sample = ns[ns.len() / 2];
        let mut us: Vec<u64> = runs.iter().map(|r| r[idx].elapsed_us).collect();
        us.sort_unstable();
        entry.elapsed_us = us[us.len() / 2];
    }
    (out, t0.elapsed().as_micros() as u64)
}

/// Run all 4 baselines + MorphCore across all 7 scenarios and return results + total elapsed microseconds.
pub fn run_full_suite() -> (Vec<ModelScenarioResult>, u64) {
    run_full_suite_with_workers(1)
}

/// Run the 4 baselines across all 7 scenarios and return results + total elapsed microseconds.
pub fn run_baselines_suite() -> (Vec<ModelScenarioResult>, u64) {
    use crate::baselines::{
        FixedNlmsBaseline, FlatMoeBaseline, NoOpMeanBaseline, ResetNlmsBaseline,
    };
    let t0 = Instant::now();
    let mut results = Vec::with_capacity(SCENARIO_COUNT * 4);
    for &scenario in &ScenarioId::ALL {
        results.push(evaluate_model(scenario, NoOpMeanBaseline::default));
        results.push(evaluate_model(scenario, FixedNlmsBaseline::default));
        results.push(evaluate_model(scenario, ResetNlmsBaseline::default));
        results.push(evaluate_model(scenario, FlatMoeBaseline::default));
    }
    (results, t0.elapsed().as_micros() as u64)
}
