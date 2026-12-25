//! Shared-trunk `WorldModel<S>` physics dynamics engine, microsecond action-sequence
//! MPC lookahead planner, shifting-physics gravity/actuator-flip control benchmark,
//! and multi-environment causal-invariance benchmark (1 CPU core, 0 GPU, L1-cache resident).

use std::time::Instant;

use crate::baselines::FixedNlmsBaseline;
use crate::graph::Graph;
use crate::prng::SplitMix64;
use crate::{Predictor, D, MAX_HEADS};

/// Shared-trunk continual world model: one L1-resident `Graph` (`head_dim = S`, `S <= MAX_HEADS`)
/// predicts next-state components `(s_t, a_t) -> s_{t+1}` through symmetric readouts over a
/// single self-reshaping trunk with one forward pass and combined epistemic uncertainty.
/// For `S = 2` (`pos`, `vel`), live state is `18,752 B` (half of two independent scalar graphs).
pub struct WorldModel<const S: usize> {
    pub graph: Box<Graph>,
}

impl<const S: usize> WorldModel<S> {
    pub fn new(seed: u64) -> Self {
        let k = S.clamp(1, MAX_HEADS) as u8;
        Self {
            graph: Box::new(Graph::new_multi(seed, k)),
        }
    }

    /// Place independent state variables on distinct backbone channels `0, 2, 4, 6`
    /// for tick-0 linear access by every readout head; the action follows on the next
    /// even channel and a constant `1.0` bias on the channel after it (`S <= 2`), or on
    /// channel `1` when all four even channels hold state (`S >= 4`).
    #[inline]
    pub fn encode(state: &[f32; S], action: f32) -> [f32; D] {
        let mut x = [0.0f32; D];
        let s_cap = S.min(MAX_HEADS);
        for i in 0..s_cap {
            x[2 * i] = state[i];
        }
        if 2 * s_cap < D {
            x[2 * s_cap] = action;
            if 2 * s_cap + 2 < D {
                x[2 * s_cap + 2] = 1.0;
            }
        } else {
            x[1] = action;
        }
        x
    }

    /// Predict next state (clamped to `[-10, 10]`) and epistemic uncertainty using a
    /// single shared-trunk forward pass for all `S` state components.
    pub fn predict_next(&self, state: &[f32; S], action: f32) -> ([f32; S], f32) {
        let x = Self::encode(state, action);
        let (yv, unc) = self.graph.predict_multi_with_uncertainty(&x);
        let mut next = [0.0f32; S];
        for i in 0..S.min(MAX_HEADS) {
            next[i] = yv[i].clamp(-10.0, 10.0);
        }
        (next, unc)
    }

    /// Online continual update on observed transition `(state, action) -> next_state`.
    pub fn observe_transition(&mut self, state: &[f32; S], action: f32, next_state: &[f32; S]) {
        let x = Self::encode(state, action);
        let mut y_vec = [0.0f32; MAX_HEADS];
        for i in 0..S.min(MAX_HEADS) {
            y_vec[i] = next_state[i];
        }
        self.graph.update_multi(&x, &y_vec);
    }

    pub fn state_bytes(&self) -> usize {
        core::mem::size_of::<Graph>()
    }

    pub fn total_mutations(&self) -> u32 {
        self.graph.committed_mutations
    }
}

impl WorldModel<2> {
    fn dfs_cost(
        &self,
        sim: [f32; 2],
        target_pos: f32,
        depth: usize,
        max_depth: usize,
        discount: f64,
        candidates: &[f32],
    ) -> f64 {
        let mut best = f64::INFINITY;
        for &a in candidates {
            let (next, unc) = self.predict_next(&sim, a);
            let pos_err = (next[0] - target_pos) as f64;
            let vel = next[1] as f64;
            let step_cost = pos_err * pos_err + 0.10 * vel * vel + 0.04 * (unc as f64);
            let mut total = discount * step_cost;
            if depth + 1 < max_depth {
                total += self.dfs_cost(
                    next,
                    target_pos,
                    depth + 1,
                    max_depth,
                    discount * 0.90,
                    candidates,
                );
            }
            if total < best {
                best = total;
            }
        }
        best
    }

    /// Microsecond Model-Predictive Control (MPC) planner over `horizon` steps of true
    /// action sequences `(a_0, ..., a_{H-1})` via recursive DFS over `candidates`
    /// (`A + A^2 + ... + A^H` simulated transitions per call) on the learned
    /// `WorldModel<2>` dynamics. Penalizes target tracking error, velocity, and
    /// epistemic uncertainty with discount `0.90`.
    pub fn plan_action(
        &self,
        state: [f32; 2],
        target_pos: f32,
        horizon: usize,
        candidates: &[f32],
    ) -> (f32, f32) {
        let h_cap = horizon.clamp(1, 4);
        let mut best_action = candidates.first().copied().unwrap_or(0.0);
        let mut best_cost = f64::INFINITY;
        for &a0 in candidates {
            let (next, unc) = self.predict_next(&state, a0);
            let pos_err = (next[0] - target_pos) as f64;
            let vel = next[1] as f64;
            let step_cost = pos_err * pos_err + 0.10 * vel * vel + 0.04 * (unc as f64);
            let mut total = step_cost;
            if h_cap > 1 {
                total += self.dfs_cost(next, target_pos, 1, h_cap, 0.90, candidates);
            }
            if total < best_cost {
                best_cost = total;
                best_action = a0;
            }
        }
        (best_action, best_cost as f32)
    }
}

/// Static linear world model baseline for apples-to-apples MPC comparison.
struct LinearWorldModel {
    heads: [FixedNlmsBaseline; 2],
}

impl LinearWorldModel {
    fn new() -> Self {
        Self {
            heads: [FixedNlmsBaseline::default(), FixedNlmsBaseline::default()],
        }
    }

    fn predict_next(&self, state: &[f32; 2], action: f32) -> [f32; 2] {
        let x = WorldModel::<2>::encode(state, action);
        [
            self.heads[0].predict(&x).clamp(-10.0, 10.0),
            self.heads[1].predict(&x).clamp(-10.0, 10.0),
        ]
    }

    fn observe(&mut self, state: &[f32; 2], action: f32, next: &[f32; 2]) {
        let x = WorldModel::<2>::encode(state, action);
        self.heads[0].update(&x, next[0]);
        self.heads[1].update(&x, next[1]);
    }

    fn plan_action(&self, state: [f32; 2], target_pos: f32, horizon: usize, candidates: &[f32]) -> f32 {
        let mut best_a = 0.0f32;
        let mut best_cost = f64::INFINITY;
        for &a0 in candidates {
            let mut sim = state;
            let mut cost = 0.0f64;
            for step in 0..horizon {
                let a = if step == 0 { a0 } else { a0 * 0.5 };
                sim = self.predict_next(&sim, a);
                let pos_err = (sim[0] - target_pos) as f64;
                let vel = sim[1] as f64;
                cost += pos_err * pos_err + 0.10 * vel * vel;
            }
            if cost < best_cost {
                best_cost = cost;
                best_a = a0;
            }
        }
        best_a
    }
}

/// True 1-D physics step with mid-run gravity & actuator polarity flip at `t == 200`.
#[inline]
fn physics_step(state: [f32; 2], action: f32, t: usize) -> [f32; 2] {
    let a = action.clamp(-1.0, 1.0);
    let (vel_next, pos_next) = if t < 200 {
        // Phase 1: normal actuator (+0.28), downward gravity (-0.08), mild drag
        let v = (0.90 * state[1] + 0.28 * a - 0.08).clamp(-3.0, 3.0);
        let p = (state[0] + 0.22 * v).clamp(-4.0, 4.0);
        (v, p)
    } else {
        // Phase 2: INVERTED actuator (-0.28) + upward gravity (+0.10)
        let v = (0.88 * state[1] - 0.28 * a + 0.10).clamp(-3.0, 3.0);
        let p = (state[0] + 0.22 * v).clamp(-4.0, 4.0);
        (v, p)
    };
    [pos_next, vel_next]
}

#[derive(Clone, Debug)]
pub struct PhysicsControlReport {
    pub morphcore_phase1_mse: f64,
    pub morphcore_postflip_mse: f64,
    pub linear_mpc_postflip_mse: f64,
    pub zero_action_postflip_mse: f64,
    pub morphcore_mutations: u32,
    pub state_bytes: usize,
    pub elapsed_us: u64,
}

/// Run the 400-step Shifting-Physics Gravity & Actuator-Flip control benchmark:
/// MorphCore MPC vs. Static Linear MPC vs. Zero-Action baseline.
pub fn run_physics_flip_benchmark(seed: u64) -> PhysicsControlReport {
    let t0 = Instant::now();
    let candidates = [-1.0f32, 0.0, 1.0];
    let target_pos = 0.0f32;
    let horizon = 4usize;

    // 1. MorphCore WorldModel<2> MPC with surprise-driven active exploration:
    //    when real physics diverges from the learned world model (high prediction error),
    //    MorphCore probes via bounded noise (`±0.20`) around its greedy plan instead of
    //    taking global random actions. On-policy local probes still excite the dynamics but
    //    avoid driving the plant into saturated position walls where the model cannot learn.
    let mut wm = WorldModel::<2>::new(seed);
    let mut rng_mc = SplitMix64::new(seed);
    let mut s_mc = [1.0f32, 0.0f32];
    let mut mc_pred_err_ema = 0.0f32;
    let mut mc_p1 = 0.0f64;
    let mut mc_p2 = 0.0f64;

    // 2. Linear WorldModel MPC
    let mut lm = LinearWorldModel::new();
    let mut rng_lm = SplitMix64::new(seed);
    let mut s_lm = [1.0f32, 0.0f32];
    let mut lm_p2 = 0.0f64;

    // 3. Zero-action baseline
    let mut s_zero = [1.0f32, 0.0f32];
    let mut zero_p2 = 0.0f64;

    for t in 0..400usize {
        let explore_mc = t < 16 || (mc_pred_err_ema > 0.08 && rng_mc.next_f32_unit() < 0.45);
        let plan_mc = wm.plan_action(s_mc, target_pos, horizon, &candidates).0;
        let a_mc = if explore_mc {
            (plan_mc + 0.20 * rng_mc.next_f32_signed()).clamp(-1.0, 1.0)
        } else {
            plan_mc
        };
        let (pred_mc, _) = wm.predict_next(&s_mc, a_mc);
        let next_mc = physics_step(s_mc, a_mc, t);
        let step_err = ((next_mc[0] - pred_mc[0]).powi(2) + (next_mc[1] - pred_mc[1]).powi(2)).sqrt();
        mc_pred_err_ema = 0.75 * mc_pred_err_ema + 0.25 * step_err;
        wm.observe_transition(&s_mc, a_mc, &next_mc);
        s_mc = next_mc;

        let a_lm = if t < 16 {
            rng_lm.next_f32_signed()
        } else {
            lm.plan_action(s_lm, target_pos, horizon, &candidates)
        };
        let next_lm = physics_step(s_lm, a_lm, t);
        lm.observe(&s_lm, a_lm, &next_lm);
        s_lm = next_lm;

        s_zero = physics_step(s_zero, 0.0, t);

        if (50..200).contains(&t) {
            mc_p1 += (s_mc[0] as f64).powi(2);
        }
        if t >= 260 {
            mc_p2 += (s_mc[0] as f64).powi(2);
            lm_p2 += (s_lm[0] as f64).powi(2);
            zero_p2 += (s_zero[0] as f64).powi(2);
        }
    }

    let elapsed_us = t0.elapsed().as_micros() as u64;
    PhysicsControlReport {
        morphcore_phase1_mse: mc_p1 / 150.0,
        morphcore_postflip_mse: mc_p2 / 140.0,
        linear_mpc_postflip_mse: lm_p2 / 140.0,
        zero_action_postflip_mse: zero_p2 / 140.0,
        morphcore_mutations: wm.total_mutations(),
        state_bytes: wm.state_bytes(),
        elapsed_us,
    }
}

#[derive(Clone, Debug)]
pub struct CausalInvarianceReport {
    pub morphcore_post_intervention_mse: f64,
    pub linear_post_intervention_mse: f64,
    pub morphcore_mutations: u32,
    pub elapsed_us: u64,
}

/// Multi-Environment Causal Invariance Benchmark:
/// Env A (0..200): `y = 0.9*x0 - 0.7*x1 + 0.8*x0*x1`, and spurious feature `x6 = y + noise(0.05)`.
/// Env B (200..400, Intervention): `x6` is inverted (`x6 = -y + noise`), while causal `(x0, x1)` stays invariant.
pub fn run_causal_invariance_benchmark(seed: u64) -> CausalInvarianceReport {
    let t0 = Instant::now();
    let mut rng = SplitMix64::new(seed);
    let mut mc = Graph::new(seed);
    let mut nlms = FixedNlmsBaseline::default();

    let mut mc_post = 0.0f64;
    let mut nlms_post = 0.0f64;
    let mut post_count = 0usize;

    for t in 0..400usize {
        let mut x = [0.0f32; D];
        for xi in &mut x {
            *xi = rng.next_f32_signed();
        }
        let y_causal = 0.9 * x[0] - 0.7 * x[1] + 0.8 * (x[0] * x[1]);
        let y = y_causal + rng.next_normal(0.04);
        // Spurious shortcut feature in Env A, broken/inverted by intervention in Env B!
        x[6] = if t < 200 {
            y_causal + rng.next_normal(0.05)
        } else {
            -y_causal + rng.next_normal(0.05)
        };

        let y_mc = mc.predict(&x);
        let y_lin = nlms.predict(&x);
        if t >= 240 {
            mc_post += ((y - y_mc) as f64).powi(2);
            nlms_post += ((y - y_lin) as f64).powi(2);
            post_count += 1;
        }
        mc.update(&x, y);
        nlms.update(&x, y);
    }

    CausalInvarianceReport {
        morphcore_post_intervention_mse: mc_post / (post_count as f64),
        linear_post_intervention_mse: nlms_post / (post_count as f64),
        morphcore_mutations: mc.committed_mutations,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

enum WorldSuiteTask {
    Physics(PhysicsControlReport),
    Causal(CausalInvarianceReport),
}

/// Run both world-model benchmarks concurrently on `workers` threads (`0` = auto).
pub fn run_world_suite_with_workers(
    seed: u64,
    workers: usize,
) -> (PhysicsControlReport, CausalInvarianceReport, u64) {
    use crate::parallel::map_ordered;
    let t0 = Instant::now();
    let tasks = map_ordered(2, workers, |i| {
        if i == 0 {
            WorldSuiteTask::Physics(run_physics_flip_benchmark(seed))
        } else {
            WorldSuiteTask::Causal(run_causal_invariance_benchmark(seed))
        }
    });
    let mut phys: Option<PhysicsControlReport> = None;
    let mut caus: Option<CausalInvarianceReport> = None;
    for task in tasks {
        match task {
            WorldSuiteTask::Physics(r) => phys = Some(r),
            WorldSuiteTask::Causal(r) => caus = Some(r),
        }
    }
    (
        phys.expect("physics benchmark missing"),
        caus.expect("causal benchmark missing"),
        t0.elapsed().as_micros() as u64,
    )
}
