//! Hidden-State POMDP & Working-Memory Benchmark Suite (`morphcore memory`).
//! Four strictly stateless-unsolvable tasks comparing Recurrent `MorphCore`
//! (`Graph::new_recurrent`) against Stateless `MorphCore` (`Graph::new`) and
//! `FixedNlmsBaseline` on 1 CPU core, 0 GPU (< 15 ms total).

use std::time::Instant;

use crate::assoc::AssocGraph;
use crate::baselines::FixedNlmsBaseline;
use crate::graph::Graph;
use crate::prng::SplitMix64;
use crate::{Predictor, D};

#[derive(Clone, Debug)]
pub struct PomdpTaskReport {
    pub name: &'static str,
    pub metric_label: &'static str,
    pub recurrent_mse: f64,
    pub stateless_mc_mse: f64,
    pub linear_mse: f64,
    /// Opt-in recurrent graph + [`AssocGraph`] associative memory (evaluated on
    /// `5-delayed-cue-recall-8`; `None` on the other tasks).
    pub assoc_mse: Option<f64>,
    pub mutations: u32,
    pub elapsed_us: u64,
}

/// 1. Zero-Echo Temporal XOR: `x = [bit_t, 0..0]`, `y_t = bit_t * bit_{t-1}`.
pub fn run_zero_echo_temporal_xor(seed: u64) -> PomdpTaskReport {
    let t0 = Instant::now();
    let mut rec = Graph::new_recurrent(seed);
    let mut stat = Graph::new(seed);
    let mut lin = FixedNlmsBaseline::default();
    let mut rng = SplitMix64::new(seed ^ 0x1010_0001);

    let mut prev_bit = 1.0f32;
    let (mut r_se, mut s_se, mut l_se, mut n) = (0.0f64, 0.0f64, 0.0f64, 0u64);
    for t in 0..550 {
        let bit = if rng.next_f32_signed() >= 0.0 { 1.0 } else { -1.0 };
        let x = [bit, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let y = bit * prev_bit;
        let pr = rec.step(&x, y);
        let ps = stat.step(&x, y);
        let pl = lin.step(&x, y);
        if t >= 350 {
            let er = (y - pr) as f64;
            let es = (y - ps) as f64;
            let el = (y - pl) as f64;
            r_se += er * er;
            s_se += es * es;
            l_se += el * el;
            n += 1;
        }
        prev_bit = bit;
    }
    PomdpTaskReport {
        name: "1-zero-echo-temporal-xor",
        metric_label: "UnseenMSE",
        recurrent_mse: r_se / (n as f64),
        stateless_mc_mse: s_se / (n as f64),
        linear_mse: l_se / (n as f64),
        assoc_mse: None,
        mutations: rec.committed_mutations,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

/// 2. Velocity-Hidden Physics: `vel` is hidden from `x = [pos_t, a_t, 0..0]`,
///    target `y = vel_{t+1}` must be inferred from temporal position/action history.
pub fn run_velocity_hidden_physics(seed: u64) -> PomdpTaskReport {
    let t0 = Instant::now();
    let mut rec = Graph::new_recurrent(seed);
    let mut stat = Graph::new(seed);
    let mut lin = FixedNlmsBaseline::default();
    let mut rng = SplitMix64::new(seed ^ 0x2020_0002);

    let mut pos = 0.0f32;
    let mut vel = 0.0f32;
    let (mut r_se, mut s_se, mut l_se, mut n) = (0.0f64, 0.0f64, 0.0f64, 0u64);
    for t in 0..600 {
        let a = rng.next_f32_signed();
        let x = [pos, a, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let vel_next = 0.85 * vel + 0.30 * a;
        let pos_next = (pos + vel_next).clamp(-3.0, 3.0);
        let y = vel_next;
        let pr = rec.step(&x, y);
        let ps = stat.step(&x, y);
        let pl = lin.step(&x, y);
        if t >= 350 {
            let er = (y - pr) as f64;
            let es = (y - ps) as f64;
            let el = (y - pl) as f64;
            r_se += er * er;
            s_se += es * es;
            l_se += el * el;
            n += 1;
        }
        vel = vel_next;
        pos = pos_next;
    }
    PomdpTaskReport {
        name: "2-velocity-hidden-physics",
        metric_label: "UnseenMSE",
        recurrent_mse: r_se / (n as f64),
        stateless_mc_mse: s_se / (n as f64),
        linear_mse: l_se / (n as f64),
        assoc_mse: None,
        mutations: rec.committed_mutations,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

/// 3. Delayed-Cue Recall: cue shown at `t % 4 == 0`, distractors on `1..=2`,
///    query on `t % 4 == 3` with target `y = cue * query_val` (evaluated on query ticks).
pub fn run_delayed_cue_recall(seed: u64) -> PomdpTaskReport {
    let t0 = Instant::now();
    let mut rec = Graph::new_recurrent(seed);
    let mut stat = Graph::new(seed);
    let mut lin = FixedNlmsBaseline::default();
    let mut rng = SplitMix64::new(seed ^ 0x3030_0003);

    let mut cue = 1.0f32;
    let (mut r_se, mut s_se, mut l_se, mut n) = (0.0f64, 0.0f64, 0.0f64, 0u64);
    for ep in 0..220 {
        rec.reset_episode_state();
        cue = if rng.next_f32_signed() >= 0.0 { 1.0 } else { -1.0 };
        for step in 0..4 {
            let (x, y, is_query) = match step {
                0 => ([cue, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.0, false),
                1 | 2 => (
                    [rng.next_f32_signed() * 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    0.0,
                    false,
                ),
                _ => {
                    let qv = if rng.next_f32_signed() >= 0.0 { 1.0 } else { -1.0 };
                    ([qv, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], cue * qv, true)
                }
            };
            // Feed the full unbroken chronological episode through `step` so `ring`
            // preserves cue -> distractors -> query continuity for recurrent evolution.
            let pr = rec.step(&x, y);
            let ps = stat.step(&x, y);
            let pl = lin.step(&x, y);
            if is_query && ep >= 120 {
                let er = (y - pr) as f64;
                let es = (y - ps) as f64;
                let el = (y - pl) as f64;
                r_se += er * er;
                s_se += es * es;
                l_se += el * el;
                n += 1;
            }
        }
    }
    let _ = cue;
    PomdpTaskReport {
        name: "3-delayed-cue-recall",
        metric_label: "QueryMSE",
        recurrent_mse: r_se / (n.max(1) as f64),
        stateless_mc_mse: s_se / (n.max(1) as f64),
        linear_mse: l_se / (n.max(1) as f64),
        assoc_mse: None,
        mutations: rec.committed_mutations,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

/// 5. Delayed-Cue Recall (long gap): cue shown at step 0 of an 8-step episode,
///    6 distractor steps (`1..=6`), query at step 7 with `y = cue * query_val`;
///    scored on query ticks. Same signal structure as task 3 with twice the gap
///    (cue-to-query distance 7 vs 3).
pub fn run_delayed_cue_recall_8(seed: u64) -> PomdpTaskReport {
    let t0 = Instant::now();
    let mut rec = Graph::new_recurrent(seed);
    let mut assoc = AssocGraph::new(seed);
    let mut stat = Graph::new(seed);
    let mut lin = FixedNlmsBaseline::default();
    let mut rng = SplitMix64::new(seed ^ 0x5050_0005);

    let (mut r_se, mut a_se, mut s_se, mut l_se, mut n) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0u64);
    for ep in 0..220 {
        rec.reset_episode_state();
        assoc.reset_episode_state();
        let cue = if rng.next_f32_signed() >= 0.0 { 1.0 } else { -1.0 };
        for step in 0..8 {
            let (x, y, is_query) = match step {
                0 => ([cue, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0.0, false),
                1..=6 => (
                    [rng.next_f32_signed() * 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    0.0,
                    false,
                ),
                _ => {
                    let qv = if rng.next_f32_signed() >= 0.0 { 1.0 } else { -1.0 };
                    ([qv, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], cue * qv, true)
                }
            };
            // Feed the full unbroken chronological episode through `step` so `ring`
            // preserves cue -> distractors -> query continuity for recurrent evolution.
            let pr = rec.step(&x, y);
            let pa = assoc.step(&x, y);
            let ps = stat.step(&x, y);
            let pl = lin.step(&x, y);
            if is_query && ep >= 120 {
                let er = (y - pr) as f64;
                let ea = (y - pa) as f64;
                let es = (y - ps) as f64;
                let el = (y - pl) as f64;
                r_se += er * er;
                a_se += ea * ea;
                s_se += es * es;
                l_se += el * el;
                n += 1;
            }
        }
    }
    PomdpTaskReport {
        name: "5-delayed-cue-recall-8",
        metric_label: "QueryMSE",
        recurrent_mse: r_se / (n.max(1) as f64),
        stateless_mc_mse: s_se / (n.max(1) as f64),
        linear_mse: l_se / (n.max(1) as f64),
        assoc_mse: Some(a_se / (n.max(1) as f64)),
        mutations: rec.committed_mutations,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

/// 4. Non-Stationary Hidden-Rule Flip: `y_t = +bit_t * bit_{t-1}` flips to `-bit_t * bit_{t-1}`
///    mid-stream at `t = 350`; scored on post-flip ticks (`t >= 450`).
pub fn run_hidden_rule_flip(seed: u64) -> PomdpTaskReport {
    let t0 = Instant::now();
    let mut rec = Graph::new_recurrent(seed);
    let mut stat = Graph::new(seed);
    let mut lin = FixedNlmsBaseline::default();
    let mut rng = SplitMix64::new(seed ^ 0x4040_0004);

    let mut prev_bit = 1.0f32;
    let (mut r_se, mut s_se, mut l_se, mut n) = (0.0f64, 0.0f64, 0.0f64, 0u64);
    for t in 0..700 {
        let bit = if rng.next_f32_signed() >= 0.0 { 1.0 } else { -1.0 };
        let x = [bit, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let sign = if t < 350 { 1.0 } else { -1.0 };
        let y = sign * bit * prev_bit;
        let pr = rec.step(&x, y);
        let ps = stat.step(&x, y);
        let pl = lin.step(&x, y);
        if t >= 450 {
            let er = (y - pr) as f64;
            let es = (y - ps) as f64;
            let el = (y - pl) as f64;
            r_se += er * er;
            s_se += es * es;
            l_se += el * el;
            n += 1;
        }
        prev_bit = bit;
    }
    PomdpTaskReport {
        name: "4-hidden-rule-flip",
        metric_label: "PostFlipMSE",
        recurrent_mse: r_se / (n as f64),
        stateless_mc_mse: s_se / (n as f64),
        linear_mse: l_se / (n as f64),
        assoc_mse: None,
        mutations: rec.committed_mutations,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

/// Run all 5 hidden-state POMDP tasks on `workers` threads (`0` = auto).
pub fn run_pomdp_suite_with_workers(seed: u64, workers: usize) -> (Vec<PomdpTaskReport>, u64) {
    use crate::parallel::map_ordered;
    let t0 = Instant::now();
    let reports = map_ordered(5, workers, |i| match i {
        0 => run_zero_echo_temporal_xor(seed),
        1 => run_velocity_hidden_physics(seed.wrapping_add(1)),
        2 => run_delayed_cue_recall(seed.wrapping_add(2)),
        3 => run_hidden_rule_flip(seed.wrapping_add(3)),
        _ => run_delayed_cue_recall_8(seed.wrapping_add(4)),
    });
    let _ = D;
    (reports, t0.elapsed().as_micros() as u64)
}

/// Run all 4 hidden-state POMDP tasks and return `(reports, total_elapsed_us)`.
pub fn run_pomdp_suite(seed: u64) -> (Vec<PomdpTaskReport>, u64) {
    run_pomdp_suite_with_workers(seed, 1)
}
