//! Multi-world parallel swarm evaluation (`morphcore swarm`, Pillar #4).
//!
//! Each world `w` is an independent self-reshaping run on its own derived seed;
//! the same 9 metrics (4 POMDP memory tasks, 3 telemetry tasks, physics-flip
//! control MPC, causal invariance) are evaluated per world and aggregated into
//! mean / worst / best across worlds. Every `(world, metric)` pair is an
//! independent task executed through `parallel::map_ordered`, so results are
//! deterministic and bit-identical regardless of worker count while scaling
//! across `worlds * 9` tasks on multi-core hosts.

use std::time::Instant;

use crate::parallel::map_ordered;
use crate::pomdp::{
    run_delayed_cue_recall, run_hidden_rule_flip, run_velocity_hidden_physics,
    run_zero_echo_temporal_xor,
};
use crate::telemetry::{run_coupled_multi_sensor, run_drift_sensor_missing, run_lag_series_drift};
use crate::world::{run_causal_invariance_benchmark, run_physics_flip_benchmark};

pub const METRIC_COUNT: usize = 9;

const METRIC_META: [(&str, &str, &str); METRIC_COUNT] = [
    ("memory:1-zero-echo-temporal-xor", "memory", "UnseenMSE"),
    ("memory:2-velocity-hidden-physics", "memory", "UnseenMSE"),
    ("memory:3-delayed-cue-recall", "memory", "QueryMSE"),
    ("memory:4-hidden-rule-flip", "memory", "PostFlipMSE"),
    ("telemetry:1-drift-sensor-missing", "telemetry", "MSE"),
    ("telemetry:2-coupled-multi-sensor", "telemetry", "MSE"),
    ("telemetry:3-lag-series-drift", "telemetry", "PostShiftMSE"),
    ("world:shifting-physics-flip", "world", "PostFlipMSE"),
    ("world:causal-invariance", "world", "PostInterventionMSE"),
];

#[derive(Clone, Debug)]
pub struct SwarmMetric {
    pub name: &'static str,
    pub source: &'static str,
    pub metric_label: &'static str,
    pub mean: f64,
    pub worst: f64,
    pub best: f64,
}

#[derive(Clone, Debug)]
pub struct SwarmReport {
    pub worlds: usize,
    pub workers: usize,
    pub metrics: Vec<SwarmMetric>,
    pub elapsed_us: u64,
}

/// Deterministic per-world seed derived from the base seed via SplitMix64's golden gamma.
#[inline]
pub fn world_seed(base_seed: u64, world: usize) -> u64 {
    base_seed.wrapping_add((world as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// Evaluate one `(world seed, metric index)` task in isolation (matches suite seeds).
fn eval_metric(seed: u64, metric: usize) -> f64 {
    match metric {
        0 => run_zero_echo_temporal_xor(seed).recurrent_mse,
        1 => run_velocity_hidden_physics(seed.wrapping_add(1)).recurrent_mse,
        2 => run_delayed_cue_recall(seed.wrapping_add(2)).recurrent_mse,
        3 => run_hidden_rule_flip(seed.wrapping_add(3)).recurrent_mse,
        4 => run_drift_sensor_missing(seed).morphcore_metric,
        5 => run_coupled_multi_sensor(seed.wrapping_add(1)).morphcore_metric,
        6 => run_lag_series_drift(seed.wrapping_add(2)).morphcore_metric,
        7 => run_physics_flip_benchmark(seed).morphcore_postflip_mse,
        _ => run_causal_invariance_benchmark(seed).morphcore_post_intervention_mse,
    }
}

/// Run `worlds * 9` independent `(world, metric)` tasks on `workers` threads
/// (`workers == 0` = all logical cores) and return mean / worst / best per metric
/// in deterministic metric order.
pub fn run_swarm(base_seed: u64, worlds: usize, workers: usize) -> SwarmReport {
    let t0 = Instant::now();
    let worlds_eff = worlds.max(1);
    let workers_eff = crate::parallel::resolve_workers(workers);
    let values = map_ordered(worlds_eff * METRIC_COUNT, workers_eff, |idx| {
        let w = idx / METRIC_COUNT;
        let m = idx % METRIC_COUNT;
        eval_metric(world_seed(base_seed, w), m)
    });

    let mut metrics = Vec::with_capacity(METRIC_COUNT);
    for m in 0..METRIC_COUNT {
        let mut mean = 0.0f64;
        let mut worst = f64::NEG_INFINITY;
        let mut best = f64::INFINITY;
        for w in 0..worlds_eff {
            let v = values[w * METRIC_COUNT + m];
            mean += v;
            if v > worst {
                worst = v;
            }
            if v < best {
                best = v;
            }
        }
        metrics.push(SwarmMetric {
            name: METRIC_META[m].0,
            source: METRIC_META[m].1,
            metric_label: METRIC_META[m].2,
            mean: mean / (worlds_eff as f64),
            worst,
            best,
        });
    }

    SwarmReport {
        worlds: worlds_eff,
        workers: workers_eff,
        metrics,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}
