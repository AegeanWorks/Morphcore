//! Reward-driven control policy and delayed-reward control suite (M5/P22).
//!
//! Two pieces live here, both opt-in and outside [`Graph`] (the default graph, its
//! `21,288 B` state and the `MCRP0010` snapshot are untouched):
//!
//! * [`QPolicy`] — a small scalar Q head: a linear action-value function over the caller's
//!   `D = 8` state features plus an implicit bias, updated online by TD(0) with normalized
//!   LMS (`alpha`, gradient `(target - Q(s, a)) * phi / (1 + ||phi||^2)`). It chooses an
//!   action over the discrete action set [`CONTROL_ACTIONS`] (`-1, 0, +1`) with optional
//!   epsilon-greedy exploration, remembers the pending `(state, action)` and applies a
//!   delayed reward on the next observation (`observe`) or via `td_update`. Used by the
//!   `morphcore serve` JSONL protocol (`op:"act"` / `op:"reward"`) and by the control suite.
//!
//!   Prototyping note: a multi-head `Graph` (`Graph::new_multi(seed, 3)`) as Q head and
//!   per-action scalar `Graph`s were both tried first; online TD(0) against moving targets
//!   with the graph's online y-scaling was unstable across seeds (greedy evaluation cost
//!   ranged up to `5.9-6.5` on single seeds at 800+ episodes vs `0.0675` mean / `0.0756`
//!   max for this linear head over 8 seeds). The linear Q head is the opt-in scalar Q head.
//!
//! * [`run_control_suite`] — the `morphcore control` benchmark with delayed reward:
//!   - `1-physics-terminal-delayed`: 8-step 1-D point-mass physics episodes (mild gravity,
//!     normal actuator, drag); reward arrives only on the final step, `R = -p_T^2`
//!     (delayed by the full episode). State embedding `[p, v, p^2, p*v, v^2, 0, 0, 0]`
//!     (the quadratic value-function basis of a linear-quadratic problem). Compares the
//!     learned [`QPolicy`] (greedy evaluation) against a uniform-random policy and a
//!     model-based MPC baseline (a shared-trunk [`WorldModel`](crate::world::WorldModel)
//!     learned online from its own transitions, receding-horizon DFS minimising the
//!     predicted terminal cost, horizon `CONTROL_MPC_HORIZON`).
//!   - `2-cue-chain-delayed`: 5-state chain `0..4`, cue `c in {-1, +1}`; both ends are
//!     terminal; reward `+1` only when the reached end matches the cue (else `0`), so
//!     reward is delayed to the goal (2+ steps from the start at state 2). State embedding
//!     one-hot state (slots `0..4`) + cue (slot `5`). Compares the learned policy against
//!     uniform random over the same action set.
//!
//! Each task trains `CONTROL_TRAIN_EPISODES` episodes per seed over `CONTROL_NUM_SEEDS`
//! seeds (exploration `CONTROL_TRAIN_EPS_START` for the first
//! `CONTROL_EXPLORE_FRACTION` of episodes, then `CONTROL_TRAIN_EPS_END`) and evaluates
//! greedily on fixed evaluation starts shared by every policy.

use std::time::Instant;

use crate::prng::SplitMix64;
use crate::world::WorldModel;
use crate::D;

/// Discrete action set shared by the policy, the control suite and `serve` (`act`/`reward`).
pub const CONTROL_ACTIONS: [f32; 3] = [-1.0, 0.0, 1.0];
/// Number of actions in [`CONTROL_ACTIONS`].
pub const CONTROL_ACTION_COUNT: usize = 3;
/// TD(0) discount factor.
pub const CONTROL_GAMMA: f64 = 0.95;
/// Normalized-LMS learning rate for the Q head.
pub const CONTROL_ALPHA: f64 = 0.2;
/// Default epsilon for [`QPolicy::act`] (`0.0` = deterministic greedy; `serve` `act` may
/// override per call).
pub const CONTROL_EPSILON: f64 = 0.0;
/// Training exploration rate for the first `CONTROL_EXPLORE_FRACTION` of episodes.
pub const CONTROL_TRAIN_EPS_START: f64 = 0.3;
/// Training exploration rate for the remaining episodes.
pub const CONTROL_TRAIN_EPS_END: f64 = 0.05;
/// Fraction of training episodes that use `CONTROL_TRAIN_EPS_START`.
pub const CONTROL_EXPLORE_FRACTION: f64 = 0.7;
/// Exploration rate for the MPC baseline's world-model learning episodes.
pub const CONTROL_MPC_EXPLORE_EPS: f64 = 0.15;
/// Receding-horizon depth for the MPC baseline (`<= 3` keeps the suite fast).
pub const CONTROL_MPC_HORIZON: usize = 3;
/// Training episodes per task seed.
pub const CONTROL_TRAIN_EPISODES: usize = 300;
/// Evaluation episodes for the physics task per seed.
pub const CONTROL_PHYSICS_EVAL_EPISODES: usize = 200;
/// Evaluation episodes for the cue-chain task per seed.
pub const CONTROL_CHAIN_EVAL_EPISODES: usize = 2000;
/// Seeds the suite averages over (`seed`, `seed+1`, `seed+2`).
pub const CONTROL_NUM_SEEDS: usize = 3;
/// Suite base seed (`0x5EED_C0DE`, same family as the continual suite).
pub const CONTROL_SUITE_SEED: u64 = 0x5EED_C0DE;
/// RNG tag for training start states.
pub const CONTROL_TRAIN_RNG_TAG: u64 = 0xC0FFEE;
/// RNG seed for the random-policy baseline.
pub const CONTROL_RANDOM_RNG_SEED: u64 = 0xDADA;
/// RNG seed for the fixed evaluation starts (shared by every policy).
pub const CONTROL_EVAL_RNG_SEED: u64 = 0xE7A1;
/// Physics episode length (reward is delivered only on the final step).
pub const PHYSICS_EPISODE_LEN: usize = 8;
/// Number of states in the cue-chain task (`0..=4`).
pub const CHAIN_STATES: usize = 5;
/// Start state of the cue-chain task (centre, 2 steps from either end).
pub const CHAIN_START: usize = 2;
/// Maximum steps per cue-chain episode before a non-terminal episode ends with reward 0.
pub const CHAIN_MAX_STEPS: usize = 20;
/// Gate: physics policy cost must be at most `1 / factor` of the random-policy cost.
pub const CONTROL_PHYSICS_RANDOM_FACTOR: f64 = 10.0;
/// Gate: physics policy cost must be at most this factor times the MPC baseline cost.
pub const CONTROL_PHYSICS_MPC_FACTOR: f64 = 2.0;
/// Gate: cue-chain greedy success rate must be at least this value.
pub const CONTROL_CHAIN_MIN_RATE: f64 = 0.98;
/// Gate: cue-chain greedy success rate must beat the random baseline by at least this delta.
pub const CONTROL_CHAIN_RANDOM_DELTA: f64 = 0.4;

/// Linear TD(0) Q head over the caller's state features (opt-in; not part of `Graph`).
#[derive(Clone, Debug)]
pub struct QPolicy {
    /// Per-action weights: `w[a][0]` is the bias for the constant `1.0`, `w[a][i + 1]`
    /// multiplies feature `x[i]`.
    w: [[f64; D + 1]; CONTROL_ACTION_COUNT],
    /// TD(0) discount factor.
    pub gamma: f64,
    /// Normalized-LMS learning rate.
    pub alpha: f64,
    /// Exploration rate used by [`QPolicy::act`].
    pub epsilon: f64,
    rng: SplitMix64,
    pending: Option<([f32; D], usize)>,
    /// Successful TD(0) updates applied so far.
    pub updates: u64,
}

impl QPolicy {
    /// Cold-start policy: zero weights (all Q = 0), `CONTROL_GAMMA`, `CONTROL_ALPHA`,
    /// `CONTROL_EPSILON` and no pending action.
    pub fn new(seed: u64) -> Self {
        Self {
            w: [[0.0; D + 1]; CONTROL_ACTION_COUNT],
            gamma: CONTROL_GAMMA,
            alpha: CONTROL_ALPHA,
            epsilon: CONTROL_EPSILON,
            rng: SplitMix64::new(seed ^ 0x9C7A_11E5_5A3D),
            pending: None,
            updates: 0,
        }
    }

    /// Reset to a fresh policy for `seed` (weights, RNG, pending action, counters).
    pub fn reset(&mut self, seed: u64) {
        *self = Self::new(seed);
    }

    /// Byte size of the policy state (documented opt-in companion budget).
    pub fn state_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
    }

    /// Pending `(state, action_index)` awaiting a reward, if any.
    pub fn pending(&self) -> Option<([f32; D], usize)> {
        self.pending
    }

    #[inline]
    fn phi(x: &[f32; D]) -> [f64; D + 1] {
        let mut f = [0.0f64; D + 1];
        f[0] = 1.0;
        for i in 0..D {
            f[i + 1] = if x[i].is_finite() { x[i] as f64 } else { 0.0 };
        }
        f
    }

    /// Action values `Q(x, a)` for every action in [`CONTROL_ACTIONS`].
    pub fn q_values(&self, x: &[f32; D]) -> [f64; CONTROL_ACTION_COUNT] {
        let f = Self::phi(x);
        let mut out = [0.0f64; CONTROL_ACTION_COUNT];
        for a in 0..CONTROL_ACTION_COUNT {
            let mut acc = 0.0;
            for i in 0..(D + 1) {
                acc += self.w[a][i] * f[i];
            }
            out[a] = acc;
        }
        out
    }

    /// Greedy action index (`argmax_a Q(x, a)`; first index wins ties).
    pub fn argmax(&self, x: &[f32; D]) -> usize {
        let q = self.q_values(x);
        let mut best = 0usize;
        for a in 1..CONTROL_ACTION_COUNT {
            if q[a] > q[best] {
                best = a;
            }
        }
        best
    }

    /// Epsilon-greedy action for state `x`: returns `(action_index, explored)` and records
    /// the pending `(x, action_index)` for a later [`QPolicy::observe`].
    pub fn act_with_epsilon(&mut self, x: &[f32; D], eps: f64) -> (usize, bool) {
        let greedy = self.argmax(x);
        let explore = if (self.rng.next_f32_unit() as f64) < eps.clamp(0.0, 1.0) {
            (self.rng.next_u64() % CONTROL_ACTION_COUNT as u64) as usize
        } else {
            greedy
        };
        let explored = explore != greedy;
        self.pending = Some((*x, explore));
        (explore, explored)
    }

    /// Epsilon-greedy action using the policy's configured `epsilon`.
    pub fn act(&mut self, x: &[f32; D]) -> (usize, bool) {
        let eps = self.epsilon;
        self.act_with_epsilon(x, eps)
    }

    /// One TD(0) update for transition `(x, a_idx, reward, next_x)`:
    /// `target = reward` when `next_x` is `None` (terminal step), otherwise
    /// `target = reward + gamma * max_a' Q(next_x, a')`. Normalized-LMS step
    /// `w[a] += alpha * (target - Q(x, a)) * phi(x) / (1 + ||phi(x)||^2)`.
    /// Returns `(target, td_error)`; non-finite rewards are ignored (`(0.0, 0.0)`).
    pub fn td_update(
        &mut self,
        x: &[f32; D],
        a_idx: usize,
        reward: f64,
        next_x: Option<&[f32; D]>,
    ) -> (f64, f64) {
        if a_idx >= CONTROL_ACTION_COUNT || !reward.is_finite() {
            return (0.0, 0.0);
        }
        let f = Self::phi(x);
        let mut q = 0.0f64;
        let mut norm = 1.0f64;
        for i in 0..(D + 1) {
            q += self.w[a_idx][i] * f[i];
            norm += f[i] * f[i];
        }
        let target = match next_x {
            Some(xn) => {
                let qn = self.q_values(xn);
                let mut mx = qn[0];
                for a in 1..CONTROL_ACTION_COUNT {
                    if qn[a] > mx {
                        mx = qn[a];
                    }
                }
                reward + self.gamma * mx
            }
            None => reward,
        };
        if !target.is_finite() {
            return (0.0, 0.0);
        }
        let err = target - q;
        let step = self.alpha * err / norm;
        if step.is_finite() {
            for i in 0..(D + 1) {
                self.w[a_idx][i] += step * f[i];
            }
            self.updates = self.updates.saturating_add(1);
        }
        (target, err)
    }

    /// Deliver `reward` for the pending action and complete its TD(0) update. `next_x` is
    /// the state reached by that action (`Some`) or `None` for a terminal step (target =
    /// `reward`, no bootstrap). Clears the pending action and returns `(target, td_error)`,
    /// or `None` when there is no pending action.
    pub fn observe(&mut self, reward: f64, next_x: Option<&[f32; D]>) -> Option<(f64, f64)> {
        let (x, a) = self.pending.take()?;
        Some(self.td_update(&x, a, reward, next_x))
    }
}

// ---------------------------------------------------------------------------
// Environment 1: 1-D physics with terminal-only (delayed) reward
// ---------------------------------------------------------------------------

/// One 1-D point-mass step (same dynamics as the `world` suite phase 1: mild downward
/// gravity, normal actuator sign, drag). `a` is clamped to `[-1, 1]`.
#[inline]
pub fn control_physics_step(s: [f32; 2], a: f32) -> [f32; 2] {
    let a = a.clamp(-1.0, 1.0);
    let v = (0.90 * s[1] + 0.28 * a - 0.08).clamp(-3.0, 3.0);
    let p = (s[0] + 0.22 * v).clamp(-4.0, 4.0);
    [p, v]
}

/// Physics state embedding `[p, v, p^2, p*v, v^2, 0, 0, 0]` (the quadratic value-function
/// basis of a linear-quadratic control problem; `QPolicy`'s implicit bias supplies `1`).
#[inline]
pub fn physics_features(s: [f32; 2]) -> [f32; D] {
    let (p, v) = (s[0], s[1]);
    [p, v, p * p, p * v, v * v, 0.0, 0.0, 0.0]
}

/// Fixed evaluation start draw: `p ~ U[-1.5, 1.5]`, `v ~ U[-1, 1]`.
#[inline]
fn physics_start(rng: &mut SplitMix64) -> [f32; 2] {
    [rng.next_f32_signed() * 1.5, rng.next_f32_signed()]
}

/// Terminal reward `R = -p_T^2` (higher is better).
#[inline]
pub fn physics_reward(s: [f32; 2]) -> f64 {
    -(s[0] as f64).powi(2)
}

/// Exploration epsilon for training episode `ep` out of `episodes`.
#[inline]
fn train_eps(ep: usize, episodes: usize) -> f64 {
    if (ep as f64) < (episodes as f64) * CONTROL_EXPLORE_FRACTION {
        CONTROL_TRAIN_EPS_START
    } else {
        CONTROL_TRAIN_EPS_END
    }
}

/// Train one [`QPolicy`] on the physics task for `episodes` episodes and return it.
fn train_physics_policy(episodes: usize, seed: u64) -> QPolicy {
    let mut pol = QPolicy::new(seed);
    let mut rng = SplitMix64::new(seed ^ CONTROL_TRAIN_RNG_TAG);
    for ep in 0..episodes {
        let eps = train_eps(ep, episodes);
        let mut s = physics_start(&mut rng);
        for t in 0..PHYSICS_EPISODE_LEN {
            let x = physics_features(s);
            let (a_idx, _) = pol.act_with_epsilon(&x, eps);
            let sn = control_physics_step(s, CONTROL_ACTIONS[a_idx]);
            let terminal = t + 1 == PHYSICS_EPISODE_LEN;
            let reward = if terminal { physics_reward(sn) } else { 0.0 };
            let next_x = if terminal { None } else { Some(physics_features(sn)) };
            pol.td_update(&x, a_idx, reward, next_x.as_ref());
            s = sn;
        }
    }
    pol
}

/// Greedy evaluation mean terminal cost `p_T^2` on `episodes` fixed starts.
fn eval_physics_greedy(pol: &QPolicy, episodes: usize) -> f64 {
    let mut rng = SplitMix64::new(CONTROL_EVAL_RNG_SEED);
    let mut cost = 0.0f64;
    for _ in 0..episodes {
        let mut s = physics_start(&mut rng);
        for _ in 0..PHYSICS_EPISODE_LEN {
            let x = physics_features(s);
            s = control_physics_step(s, CONTROL_ACTIONS[pol.argmax(&x)]);
        }
        cost += (s[0] as f64).powi(2);
    }
    cost / (episodes.max(1) as f64)
}

/// Random-policy evaluation mean terminal cost `p_T^2` on `episodes` fixed starts.
fn eval_physics_random(episodes: usize) -> f64 {
    let mut rng = SplitMix64::new(CONTROL_EVAL_RNG_SEED);
    let mut act_rng = SplitMix64::new(CONTROL_RANDOM_RNG_SEED);
    let mut cost = 0.0f64;
    for _ in 0..episodes {
        let mut s = physics_start(&mut rng);
        for _ in 0..PHYSICS_EPISODE_LEN {
            let a_idx = (act_rng.next_u64() % CONTROL_ACTION_COUNT as u64) as usize;
            s = control_physics_step(s, CONTROL_ACTIONS[a_idx]);
        }
        cost += (s[0] as f64).powi(2);
    }
    cost / (episodes.max(1) as f64)
}

/// Next-state prediction from the shared-trunk [`WorldModel<2>`] for planning. Uses the
/// same `encode` + `predict_multi` + `[-10, 10]` clamp as `WorldModel::predict_next`, but
/// skips the epistemic-uncertainty term the terminal-cost objective does not use.
#[inline]
fn mpc_predict_next(wm: &WorldModel<2>, s: [f32; 2], a: f32) -> [f32; 2] {
    let p = wm.graph.predict_multi(&WorldModel::<2>::encode(&s, a));
    [p[0].clamp(-10.0, 10.0), p[1].clamp(-10.0, 10.0)]
}

/// Predicted terminal cost `p^2` minimised by DFS over `CONTROL_ACTIONS` for `k` steps.
fn mpc_terminal_cost(wm: &WorldModel<2>, s: [f32; 2], k: usize) -> f64 {
    if k == 0 {
        return (s[0] as f64).powi(2);
    }
    let mut best = f64::INFINITY;
    for &a in &CONTROL_ACTIONS {
        let sn = mpc_predict_next(wm, s, a);
        let v = mpc_terminal_cost(wm, sn, k - 1);
        if v < best {
            best = v;
        }
    }
    best
}

/// Receding-horizon MPC action index: `argmin_a V_mpc(predict(s, a), horizon - 1)`.
fn mpc_physics_choice(wm: &WorldModel<2>, s: [f32; 2], horizon: usize) -> usize {
    let h = horizon.clamp(1, PHYSICS_EPISODE_LEN);
    let mut best = 0usize;
    let mut best_cost = f64::INFINITY;
    for (i, &a) in CONTROL_ACTIONS.iter().enumerate() {
        let sn = mpc_predict_next(wm, s, a);
        let v = mpc_terminal_cost(wm, sn, h - 1);
        if v < best_cost {
            best_cost = v;
            best = i;
        }
    }
    best
}

/// Train a `WorldModel<2>` from `episodes` of MPC-driven experience and return the greedy
/// MPC mean terminal cost on the fixed evaluation starts.
fn eval_physics_mpc(episodes: usize, seed: u64, horizon: usize) -> f64 {
    let mut wm = WorldModel::<2>::new(seed);
    let mut rng = SplitMix64::new(seed ^ CONTROL_TRAIN_RNG_TAG);
    for ep in 0..episodes {
        let eps = if (ep as f64) < (episodes as f64) * CONTROL_EXPLORE_FRACTION {
            CONTROL_MPC_EXPLORE_EPS
        } else {
            0.0
        };
        let mut s = physics_start(&mut rng);
        for t in 0..PHYSICS_EPISODE_LEN {
            let a_idx = if (rng.next_f32_unit() as f64) < eps {
                (rng.next_u64() % CONTROL_ACTION_COUNT as u64) as usize
            } else {
                mpc_physics_choice(&wm, s, horizon.min(PHYSICS_EPISODE_LEN - t))
            };
            let sn = control_physics_step(s, CONTROL_ACTIONS[a_idx]);
            wm.observe_transition(&s, CONTROL_ACTIONS[a_idx], &sn);
            s = sn;
        }
    }
    let mut erng = SplitMix64::new(CONTROL_EVAL_RNG_SEED);
    let mut cost = 0.0f64;
    for _ in 0..episodes {
        let mut s = physics_start(&mut erng);
        for t in 0..PHYSICS_EPISODE_LEN {
            let a_idx = mpc_physics_choice(&wm, s, horizon.min(PHYSICS_EPISODE_LEN - t));
            s = control_physics_step(s, CONTROL_ACTIONS[a_idx]);
        }
        cost += (s[0] as f64).powi(2);
    }
    cost / (episodes.max(1) as f64)
}

// ---------------------------------------------------------------------------
// Environment 2: cue-goal chain with terminal-only (delayed) reward
// ---------------------------------------------------------------------------

/// Cue-chain state embedding: one-hot state (slots `0..CHAIN_STATES`), cue in slot `5`.
#[inline]
pub fn chain_features(s: usize, cue: f32) -> [f32; D] {
    let mut x = [0.0f32; D];
    if s < CHAIN_STATES {
        x[s] = 1.0;
    }
    x[CHAIN_STATES] = cue;
    x
}

/// Chain step: move by action `a` (clamped to `0..=CHAIN_STATES-1`; action `0` stays).
#[inline]
pub fn chain_step(s: usize, a: f32) -> usize {
    let ns = s as i32 + a.round() as i32;
    ns.clamp(0, (CHAIN_STATES - 1) as i32) as usize
}

/// Both ends (`0` and `CHAIN_STATES - 1`) are terminal.
#[inline]
pub fn chain_is_terminal(s: usize) -> bool {
    s == 0 || s == CHAIN_STATES - 1
}

/// Terminal reward: `+1` when the reached end matches the cue (`+1` -> high end, `-1` ->
/// low end), else `0`.
#[inline]
pub fn chain_terminal_reward(s: usize, cue: f32) -> f64 {
    if (s == CHAIN_STATES - 1 && cue > 0.0) || (s == 0 && cue < 0.0) {
        1.0
    } else {
        0.0
    }
}

/// One cue-chain episode driven by `pol` with exploration `eps`; returns the terminal
/// reward (`0` if not terminal within `CHAIN_MAX_STEPS`).
fn run_chain_episode_train(pol: &mut QPolicy, eps: f64, rng: &mut SplitMix64) -> f64 {
    let cue = if rng.next_f32_signed() >= 0.0 { 1.0f32 } else { -1.0 };
    let mut s = CHAIN_START;
    for _ in 0..CHAIN_MAX_STEPS {
        let x = chain_features(s, cue);
        let (a_idx, _) = pol.act_with_epsilon(&x, eps);
        let sn = chain_step(s, CONTROL_ACTIONS[a_idx]);
        let terminal = chain_is_terminal(sn);
        let r = if terminal { chain_terminal_reward(sn, cue) } else { 0.0 };
        let next_x = if terminal { None } else { Some(chain_features(sn, cue)) };
        pol.td_update(&x, a_idx, r, next_x.as_ref());
        s = sn;
        if terminal {
            return r;
        }
    }
    0.0
}

/// Greedy cue-chain evaluation: mean terminal reward over `episodes` fixed (cue, start)
/// draws.
fn eval_chain_greedy(pol: &QPolicy, episodes: usize) -> f64 {
    let mut rng = SplitMix64::new(CONTROL_EVAL_RNG_SEED);
    let mut total = 0.0f64;
    for _ in 0..episodes {
        let cue = if rng.next_f32_signed() >= 0.0 { 1.0f32 } else { -1.0 };
        let mut s = CHAIN_START;
        for _ in 0..CHAIN_MAX_STEPS {
            let x = chain_features(s, cue);
            let sn = chain_step(s, CONTROL_ACTIONS[pol.argmax(&x)]);
            if chain_is_terminal(sn) {
                total += chain_terminal_reward(sn, cue);
                break;
            }
            s = sn;
        }
    }
    total / (episodes.max(1) as f64)
}

/// Random-policy cue-chain evaluation: mean terminal reward over `episodes`.
fn eval_chain_random(episodes: usize) -> f64 {
    let mut rng = SplitMix64::new(CONTROL_EVAL_RNG_SEED);
    let mut act_rng = SplitMix64::new(CONTROL_RANDOM_RNG_SEED);
    let mut total = 0.0f64;
    for _ in 0..episodes {
        let cue = if rng.next_f32_signed() >= 0.0 { 1.0f32 } else { -1.0 };
        let mut s = CHAIN_START;
        for _ in 0..CHAIN_MAX_STEPS {
            let a_idx = (act_rng.next_u64() % CONTROL_ACTION_COUNT as u64) as usize;
            let sn = chain_step(s, CONTROL_ACTIONS[a_idx]);
            if chain_is_terminal(sn) {
                total += chain_terminal_reward(sn, cue);
                break;
            }
            s = sn;
        }
    }
    total / (episodes.max(1) as f64)
}

/// Train one [`QPolicy`] on the cue-chain task for `episodes` episodes and return it.
fn train_chain_policy(episodes: usize, seed: u64) -> QPolicy {
    let mut pol = QPolicy::new(seed);
    let mut rng = SplitMix64::new(seed ^ CONTROL_TRAIN_RNG_TAG);
    for ep in 0..episodes {
        let eps = train_eps(ep, episodes);
        run_chain_episode_train(&mut pol, eps, &mut rng);
    }
    pol
}

// ---------------------------------------------------------------------------
// Suite report
// ---------------------------------------------------------------------------

/// Per-task control benchmark result.
#[derive(Clone, Debug)]
pub struct ControlTaskReport {
    pub name: &'static str,
    /// `"TerminalCost"` (lower is better) or `"SuccessRate"` (higher is better).
    pub metric_label: &'static str,
    /// True for cost metrics (lower is better), false for reward/success metrics.
    pub lower_is_better: bool,
    /// Learned [`QPolicy`] metric (greedy evaluation, mean over suite seeds).
    pub policy_metric: f64,
    /// Uniform-random policy metric.
    pub random_metric: f64,
    /// Model-based MPC baseline metric (`None` when the task has no MPC baseline).
    pub mpc_metric: Option<f64>,
    /// Training episodes per seed.
    pub episodes: usize,
    /// Total TD(0) updates across suite seeds.
    pub policy_updates: u64,
    /// Wall time of this task, microseconds.
    pub elapsed_us: u64,
}

impl ControlTaskReport {
    /// True when the learned policy is better than the random policy on the task's metric.
    pub fn beats_random(&self) -> bool {
        if self.lower_is_better {
            self.policy_metric < self.random_metric
        } else {
            self.policy_metric > self.random_metric
        }
    }

    /// Improvement factor over random along the metric's better direction (`> 1` means the
    /// policy is better): `random / policy` for cost metrics, `policy / random` for reward
    /// metrics.
    pub fn improvement_over_random(&self) -> f64 {
        if self.lower_is_better {
            self.random_metric / self.policy_metric.max(1e-12)
        } else {
            self.policy_metric / self.random_metric.max(1e-12)
        }
    }

    /// Policy metric divided by MPC metric on the same scale (`policy / mpc`; for the
    /// lower-is-better physics cost, `<= 1` would mean the policy matches or beats MPC).
    /// `None` when there is no MPC baseline.
    pub fn ratio_to_mpc(&self) -> Option<f64> {
        let m = self.mpc_metric?;
        Some(self.policy_metric / m.max(1e-12))
    }
}

/// Full control-suite report.
#[derive(Clone, Debug)]
pub struct ControlSuiteReport {
    pub tasks: Vec<ControlTaskReport>,
    /// Wall time of the whole suite, microseconds.
    pub elapsed_us: u64,
    /// [`QPolicy`] state size in bytes.
    pub policy_bytes: usize,
}

/// Run the delayed-reward control suite: `1-physics-terminal-delayed` (learned policy vs
/// random vs MPC) and `2-cue-chain-delayed` (learned policy vs random), averaged over
/// `CONTROL_NUM_SEEDS` seeds. Deterministic; no worker threads.
pub fn run_control_suite(seed: u64) -> ControlSuiteReport {
    let t0 = Instant::now();

    // Task 1: physics with terminal-only reward.
    let t_task = Instant::now();
    let random_cost = eval_physics_random(CONTROL_PHYSICS_EVAL_EPISODES);
    let mut policy_cost = 0.0f64;
    let mut mpc_cost = 0.0f64;
    let mut updates = 0u64;
    for k in 0..CONTROL_NUM_SEEDS {
        let s = seed.wrapping_add(k as u64);
        let pol = train_physics_policy(CONTROL_TRAIN_EPISODES, s);
        updates += pol.updates;
        policy_cost += eval_physics_greedy(&pol, CONTROL_PHYSICS_EVAL_EPISODES);
        mpc_cost += eval_physics_mpc(
            CONTROL_TRAIN_EPISODES,
            s,
            CONTROL_MPC_HORIZON,
        );
    }
    let n_seeds = CONTROL_NUM_SEEDS.max(1) as f64;
    let physics_task = ControlTaskReport {
        name: "1-physics-terminal-delayed",
        metric_label: "TerminalCost",
        lower_is_better: true,
        policy_metric: policy_cost / n_seeds,
        random_metric: random_cost,
        mpc_metric: Some(mpc_cost / n_seeds),
        episodes: CONTROL_TRAIN_EPISODES,
        policy_updates: updates,
        elapsed_us: t_task.elapsed().as_micros() as u64,
    };

    // Task 2: cue-goal chain with terminal-only reward.
    let t_task = Instant::now();
    let random_rate = eval_chain_random(CONTROL_CHAIN_EVAL_EPISODES);
    let mut policy_rate = 0.0f64;
    let mut updates2 = 0u64;
    for k in 0..CONTROL_NUM_SEEDS {
        let s = seed.wrapping_add(k as u64);
        let pol = train_chain_policy(CONTROL_TRAIN_EPISODES, s);
        updates2 += pol.updates;
        policy_rate += eval_chain_greedy(&pol, CONTROL_CHAIN_EVAL_EPISODES);
    }
    let chain_task = ControlTaskReport {
        name: "2-cue-chain-delayed",
        metric_label: "SuccessRate",
        lower_is_better: false,
        policy_metric: policy_rate / n_seeds,
        random_metric: random_rate,
        mpc_metric: None,
        episodes: CONTROL_TRAIN_EPISODES,
        policy_updates: updates2,
        elapsed_us: t_task.elapsed().as_micros() as u64,
    };

    ControlSuiteReport {
        tasks: vec![physics_task, chain_task],
        elapsed_us: t0.elapsed().as_micros() as u64,
        policy_bytes: QPolicy::new(0).state_bytes(),
    }
}
