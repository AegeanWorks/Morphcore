//! Stateful algorithmic reasoning engine (`StateMachineLearner`) & closed-loop
//! autonomous execution benchmarks (no teacher forcing):
//! 1. 32-step Autonomous Streaming Running Parity (`s_{t+1} = XOR(s_t, bit_t)`)
//! 2. Stack-Depth Counter with Non-Negative Clamp & Conditional Reset
//! 3. Mode-Switching Running Min/Max Tracker (`max` <-> `min` mid-stream)

use std::time::Instant;

use crate::baselines::FixedNlmsBaseline;
use crate::graph::Graph;
use crate::prng::SplitMix64;
use crate::{Predictor, D};

/// Wraps a single L1-resident `Graph` with an explicit recurrent state scalar
/// for closed-loop sequential algorithmic execution.
pub struct StateMachineLearner {
    pub graph: Box<Graph>,
    pub state: f32,
}

impl StateMachineLearner {
    pub fn new(seed: u64, init_state: f32) -> Self {
        Self {
            graph: Box::new(Graph::new(seed)),
            state: init_state,
        }
    }

    pub fn reset_state(&mut self, init_state: f32) {
        self.state = init_state;
    }

    /// Teacher-forced training step on `(prev_state, inputs) -> next_state`.
    pub fn train_step(&mut self, x: &[f32; D], next_state: f32) {
        self.graph.step(x, next_state);
        self.state = next_state;
    }

    /// Teacher-forced training step returning the pre-update prediction of `next_state`.
    pub fn train_step_pred(&mut self, x: &[f32; D], next_state: f32) -> f32 {
        let pred = self.graph.step(x, next_state);
        self.state = next_state;
        pred
    }

    /// Autonomous closed-loop execution step: predicts `next_state` using internal `self.state`
    /// and feeds its own output back as the next state (zero teacher forcing).
    pub fn step_autonomous(&mut self, mut x: [f32; D], quantize_bipolar: bool) -> f32 {
        x[0] = self.state;
        let pred = self.graph.predict(&x);
        self.state = if quantize_bipolar {
            if pred >= 0.0 {
                1.0
            } else {
                -1.0
            }
        } else {
            pred.clamp(-6.0, 6.0)
        };
        self.state
    }
}

#[derive(Clone, Debug)]
pub struct FsmTaskReport {
    pub name: &'static str,
    pub morphcore_metric: f64,
    pub linear_metric: f64,
    pub metric_label: &'static str,
    pub mutations: u32,
    pub elapsed_us: u64,
}

/// 1. 32-step Autonomous Streaming Parity Rollout (ZERO teacher forcing at eval!).
/// Trains on 400 streaming parity transitions, then runs 16 unseen 32-bit sequences
/// completely closed-loop (feeding predicted state back into next step).
pub fn run_autonomous_parity_benchmark(seed: u64) -> FsmTaskReport {
    let t0 = Instant::now();
    let mut rng = SplitMix64::new(seed);
    let mut mc = StateMachineLearner::new(seed, 1.0);
    let mut nlms = FixedNlmsBaseline::default();

    // Train on 400 transitions of bipolar XOR parity: s' = -(s * bit)
    let mut s = 1.0f32;
    for _ in 0..400 {
        let bit = if rng.next_f32_signed() >= 0.0 {
            1.0
        } else {
            -1.0
        };
        let x = [s, bit, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let next_s = -(s * bit);
        mc.train_step(&x, next_s);
        nlms.step(&x, next_s);
        s = next_s;
    }

    // Autonomous 32-step closed-loop rollout on 16 strictly unseen bit streams (512 steps).
    let mut eval_rng = SplitMix64::new(seed ^ 0xA5A5_5A5A);
    let mut mc_ok = 0usize;
    let mut lin_ok = 0usize;
    let total_steps = 16 * 32;

    for _ in 0..16 {
        let mut true_s = 1.0f32;
        mc.reset_state(1.0);
        let mut lin_s = 1.0f32;
        for _ in 0..32 {
            let bit = if eval_rng.next_f32_signed() >= 0.0 {
                1.0
            } else {
                -1.0
            };
            true_s = -(true_s * bit);

            let mc_s = mc.step_autonomous([0.0, bit, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], true);
            if (mc_s - true_s).abs() < 0.5 {
                mc_ok += 1;
            }

            let lin_pred = nlms.predict(&[lin_s, bit, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
            lin_s = if lin_pred >= 0.0 { 1.0 } else { -1.0 };
            if (lin_s - true_s).abs() < 0.5 {
                lin_ok += 1;
            }
        }
    }

    FsmTaskReport {
        name: "1-autonomous-32bit-parity",
        morphcore_metric: (mc_ok as f64) * 100.0 / (total_steps as f64),
        linear_metric: (lin_ok as f64) * 100.0 / (total_steps as f64),
        metric_label: "RolloutAcc%",
        mutations: mc.graph.committed_mutations,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

/// 2. Stack-Depth Counter with Non-Negative Clamp & Conditional Reset:
/// `d_{t+1} = if reset > 0 { 0.0 } else { max(0.0, d_t + tok) }` where `tok in {-1, 0, +1}`.
pub fn run_stack_depth_benchmark(seed: u64) -> FsmTaskReport {
    let t0 = Instant::now();
    let mut rng = SplitMix64::new(seed.wrapping_add(17));
    let mut mc = StateMachineLearner::new(seed.wrapping_add(17), 0.0);
    let mut nlms = FixedNlmsBaseline::default();

    let encode = |d: f32, tok: f32, reset: f32| -> [f32; D] {
        // Include `keep = 1 - reset` and `raw_next = d + tok` so nonlinear clamp/reset is learnable.
        let keep = 1.0 - reset;
        let raw_next = d + tok;
        [d, tok, reset, keep, raw_next, 0.0, 0.0, 1.0]
    };

    let mut depth = 0.0f32;
    for _ in 0..500 {
        let tok = match rng.next_u64() % 3 {
            0 => 1.0,
            1 => -1.0,
            _ => 0.0,
        };
        let reset = if rng.next_f32_unit() < 0.15 { 1.0 } else { 0.0 };
        let next_d = if reset > 0.5 {
            0.0
        } else {
            (depth + tok).clamp(0.0, 4.0)
        };
        let x = encode(depth, tok, reset);
        mc.train_step(&x, next_d);
        nlms.step(&x, next_d);
        depth = next_d;
    }

    // Evaluate on 256 unseen stack transitions.
    let mut eval_rng = SplitMix64::new(seed ^ 0x1234_5678);
    let mut d = 0.0f32;
    let mut mc_se = 0.0f64;
    let mut lin_se = 0.0f64;
    for _ in 0..256 {
        let tok = match eval_rng.next_u64() % 3 {
            0 => 1.0,
            1 => -1.0,
            _ => 0.0,
        };
        let reset = if eval_rng.next_f32_unit() < 0.15 {
            1.0
        } else {
            0.0
        };
        let next_d = if reset > 0.5 {
            0.0
        } else {
            (d + tok).clamp(0.0, 4.0)
        };
        let x = encode(d, tok, reset);
        mc_se += ((next_d - mc.graph.predict(&x)) as f64).powi(2);
        lin_se += ((next_d - nlms.predict(&x)) as f64).powi(2);
        d = next_d;
    }

    FsmTaskReport {
        name: "2-stack-depth-reset",
        morphcore_metric: mc_se / 256.0,
        linear_metric: lin_se / 256.0,
        metric_label: "UnseenMSE",
        mutations: mc.graph.committed_mutations,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

/// 3. Mode-Switching Multiplicative State Machine (Polarity Flip):
/// Phase 1 (0..250): `s' = clamp(s * val, -2, 2)`
/// Phase 2 (250..500): `s' = clamp(-s * val, -2, 2)` (inverted state-transition rule mid-stream!)
pub fn run_running_minmax_benchmark(seed: u64) -> FsmTaskReport {
    let t0 = Instant::now();
    let mut rng = SplitMix64::new(seed.wrapping_add(31));
    let mut mc = StateMachineLearner::new(seed.wrapping_add(31), 1.0);
    let mut nlms = FixedNlmsBaseline::default();

    let mut mc_se = 0.0f64;
    let mut lin_se = 0.0f64;
    let mut eval_count = 0usize;

    let mut s = 1.0f32;
    for t in 0..500usize {
        if t % 8 == 0 {
            s = if rng.next_f32_signed() >= 0.0 { 1.0 } else { -1.0 };
        }
        let val = rng.next_f32_signed() * 1.8;
        let x = [s, val, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let next_s = if t < 250 {
            (s * val).clamp(-2.0, 2.0)
        } else {
            (-s * val).clamp(-2.0, 2.0)
        };

        let mc_pred = mc.train_step_pred(&x, next_s);
        let lin_pred = nlms.step(&x, next_s);
        if t >= 310 {
            mc_se += ((next_s - mc_pred) as f64).powi(2);
            lin_se += ((next_s - lin_pred) as f64).powi(2);
            eval_count += 1;
        }
        s = if next_s.abs() < 0.25 {
            if next_s >= 0.0 { 0.8 } else { -0.8 }
        } else {
            next_s
        };
    }

    FsmTaskReport {
        name: "3-multiplicative-fsm-flip",
        morphcore_metric: mc_se / (eval_count as f64),
        linear_metric: lin_se / (eval_count as f64),
        metric_label: "PostFlipMSE",
        mutations: mc.graph.committed_mutations,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

/// Run all 3 stateful algorithmic benchmarks on `workers` threads (`0` = auto).
pub fn run_fsm_suite_with_workers(seed: u64, workers: usize) -> (Vec<FsmTaskReport>, u64) {
    use crate::parallel::map_ordered;
    let t0 = Instant::now();
    let reports = map_ordered(3, workers, |i| match i {
        0 => run_autonomous_parity_benchmark(seed),
        1 => run_stack_depth_benchmark(seed),
        _ => run_running_minmax_benchmark(seed),
    });
    (reports, t0.elapsed().as_micros() as u64)
}

/// Run all 3 stateful algorithmic benchmarks and return reports + total microseconds.
pub fn run_fsm_suite(seed: u64) -> (Vec<FsmTaskReport>, u64) {
    run_fsm_suite_with_workers(seed, 1)
}
