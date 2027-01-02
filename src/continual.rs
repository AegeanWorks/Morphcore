//! Continual-learning retention protocol with bounded replay consolidation (M3/P20).
//!
//! Three deterministic tasks `A -> B -> C` are streamed in sequence through one
//! [`Graph`] (predict-then-update every tick). Each task is a zero-mean linear map on a
//! disjoint input pair (the other six inputs are zero in that task's stream), so a single
//! additive backbone *can* represent all three tasks at once; without replay the shared
//! online standardization and weight updates overwrite the earlier tasks (catastrophic
//! forgetting), and bounded replay consolidation restores retention.
//!
//! The suite reports, for every task:
//! - `single_task_mse`: fresh graph trained only on that task, evaluated predict-only
//!   on a fixed 300-sample test stream;
//! - `no_replay_mse`: one graph trained sequentially on A, B, C with no replay, then
//!   evaluated predict-only on the same test streams;
//! - `replay_mse`: same sequential training with **replay consolidation** enabled:
//!   a 32-sample evenly spaced buffer per task, round-robin interleaved replay of one
//!   buffered sample from a previous task every `REPLAY_EVERY` ticks during tasks B and
//!   C, plus a final `CONSOLIDATION_TICKS`-tick consolidation window cycling all three
//!   buffers. Every replay is fed through the fused [`Predictor::step`] (which reaches
//!   `learn_normalized`), so a replay tick costs the same as a training tick and the
//!   replay budget is accounted explicitly (`replays / (training ticks + replay ticks)`).
//!
//! The replay companion is deliberately opt-in and lives outside `Graph`: the default
//! hot path, snapshot format (`MCRP0010`) and state size (`21,288 B`) are untouched, and
//! a replay tick only costs what a normal `update` costs.

use std::time::Instant;

use crate::graph::Graph;
use crate::prng::SplitMix64;
use crate::{Predictor, D};

/// Number of sequential tasks (`A`, `B`, `C`).
pub const CONTINUAL_TASK_COUNT: usize = 3;
/// Training ticks per task in each pass.
pub const CONTINUAL_TRAIN_TICKS: usize = 300;
/// Samples in each task's fixed predict-only test stream.
pub const CONTINUAL_EVAL_SAMPLES: usize = 300;
/// Capacity of each task's replay buffer (evenly spaced samples of its training stream).
pub const REPLAY_BUFFER_CAP: usize = 32;
/// During tasks B and C, replay one buffered sample from a previous task every this many
/// training ticks (300/10 = 30 replay ticks per task).
pub const REPLAY_EVERY: usize = 10;
/// Final consolidation window after task C (cycles all task buffers; 8 ticks per task).
pub const CONSOLIDATION_TICKS: usize = 24;
/// Hard cap on the replay budget as a percentage of all ticks (training + replay).
pub const REPLAY_BUDGET_MAX_PCT: f64 = 10.0;

/// Seed offset of the training stream for task index `task`.
#[inline]
pub fn train_stream_seed(task: usize) -> u64 {
    100 + task as u64
}

/// Seed offset of the evaluation stream for task index `task`.
#[inline]
pub fn eval_stream_seed(task: usize) -> u64 {
    20 + task as u64
}

/// Human-readable task name.
pub fn task_name(task: usize) -> &'static str {
    match task {
        0 => "A-linear-pair-01",
        1 => "B-linear-pair-23",
        2 => "C-linear-pair-45",
        _ => "?-invalid",
    }
}

/// Draw one sample `(x, y)` for task `task`: active inputs on the task's disjoint pair are
/// uniform in `[-1, 1]`, all other inputs are zero, target is zero-mean linear.
#[inline]
pub fn sample_continual_task(task: usize, rng: &mut SplitMix64) -> ([f32; D], f32) {
    let mut x = [0.0f32; D];
    let (a, b, y) = match task {
        0 => {
            let x0 = rng.next_f32_signed();
            let x1 = rng.next_f32_signed();
            x[0] = x0;
            x[1] = x1;
            (x0, x1, 0.9 * x0 - 0.7 * x1)
        }
        1 => {
            let x2 = rng.next_f32_signed();
            let x3 = rng.next_f32_signed();
            x[2] = x2;
            x[3] = x3;
            (x2, x3, 0.8 * x2 - 0.4 * x3)
        }
        _ => {
            let x4 = rng.next_f32_signed();
            let x5 = rng.next_f32_signed();
            x[4] = x4;
            x[5] = x5;
            (x4, x5, -0.7 * x4 + 0.5 * x5)
        }
    };
    let _ = (a, b);
    (x, y)
}

/// Deterministic task stream of `n` samples.
pub fn generate_continual_stream(task: usize, n: usize, seed: u64) -> Vec<([f32; D], f32)> {
    let mut rng = SplitMix64::new(seed);
    (0..n).map(|_| sample_continual_task(task, &mut rng)).collect()
}

/// Predict-only MSE of `graph` on a fresh deterministic test stream of `task`.
pub fn predict_only_mse(graph: &Graph, task: usize, n: usize, seed: u64) -> f64 {
    let mut rng = SplitMix64::new(seed);
    let mut se = 0.0f64;
    for _ in 0..n {
        let (x, y) = sample_continual_task(task, &mut rng);
        let y_hat = graph.predict(&x);
        let e = (y - y_hat) as f64;
        se += e * e;
    }
    se / (n.max(1) as f64)
}

/// Bounded replay buffer for one task: `cap` evenly spaced samples of its training stream,
/// returned cyclically in deterministic order.
#[derive(Clone, Debug)]
pub struct ReplayBuffer {
    samples: Vec<([f32; D], f32)>,
    cursor: usize,
}

impl ReplayBuffer {
    /// Build a buffer of at most `cap` evenly spaced samples from `stream`. No allocation
    /// happens per replay; only this constructor allocates once per task.
    pub fn from_stream(stream: &[([f32; D], f32)], cap: usize) -> Self {
        let n = stream.len();
        let cap = cap.min(n);
        let mut samples = Vec::with_capacity(cap);
        if cap > 0 {
            let stride = n / cap;
            for k in 0..cap {
                samples.push(stream[(k * stride).min(n - 1)]);
            }
        }
        Self { samples, cursor: 0 }
    }

    /// Number of stored samples.
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// True when the buffer holds no samples.
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Number of times `next` has been called.
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// Return the next buffered sample, cycling through the buffer. `O(1)`, no allocation.
    #[inline]
    pub fn next_sample(&mut self) -> Option<([f32; D], f32)> {
        if self.samples.is_empty() {
            return None;
        }
        let s = self.samples[self.cursor % self.samples.len()];
        self.cursor = self.cursor.wrapping_add(1);
        Some(s)
    }
}

/// Per-task continual-learning result: single-task reference vs after-sequence with and
/// without replay consolidation.
#[derive(Clone, Debug)]
pub struct ContinualTaskReport {
    pub name: &'static str,
    /// Fresh graph trained only on this task, evaluated predict-only.
    pub single_task_mse: f64,
    /// One graph trained sequentially on A -> B -> C with no replay, evaluated predict-only.
    pub no_replay_mse: f64,
    /// Same sequence with bounded replay consolidation enabled, evaluated predict-only.
    pub replay_mse: f64,
}

impl ContinualTaskReport {
    /// Forgetting ratio without replay (`no_replay_mse / single_task_mse`); `1.0` = no
    /// degradation, large values = catastrophic forgetting.
    pub fn no_replay_ratio(&self) -> f64 {
        self.no_replay_mse / self.single_task_mse.max(1e-12)
    }

    /// Retention ratio with replay (`replay_mse / single_task_mse`).
    pub fn replay_ratio(&self) -> f64 {
        self.replay_mse / self.single_task_mse.max(1e-12)
    }
}

/// Full continual-learning suite report.
#[derive(Clone, Debug)]
pub struct ContinualReport {
    pub tasks: Vec<ContinualTaskReport>,
    /// Replay ticks executed (interleaved + final consolidation window).
    pub replays: usize,
    /// All ticks of the replay-enabled pass (training ticks + replay ticks).
    pub ticks: usize,
    /// Replay budget as a percentage of all ticks (`100 * replays / ticks`).
    pub replay_budget_pct: f64,
    /// Wall time of the whole suite (single-task + no-replay + replay passes), microseconds.
    pub elapsed_us: u64,
    /// Task indices whose `replay_ratio() <= CONTINUAL_RETENTION_MAX` (gate check helper).
    pub retained_tasks: usize,
}

/// Gate threshold: retention ratio accepted as "retained" (`<= 1.25x` single-task MSE).
pub const CONTINUAL_RETENTION_MAX: f64 = 1.25;

/// Run the full continual-learning suite on the given graph seed.
///
/// Passes: single-task references (3 fresh graphs), no-replay sequence (1 graph), and
/// replay-consolidated sequence (1 graph). Deterministic; no worker threads (the three
/// passes are sequential and tiny).
pub fn run_continual_suite(seed: u64) -> ContinualReport {
    let t0 = Instant::now();

    // 1. Single-task reference: fresh graph trained only on each task.
    let mut single = [0.0f64; CONTINUAL_TASK_COUNT];
    for task in 0..CONTINUAL_TASK_COUNT {
        let mut g = Graph::new(seed);
        for (x, y) in generate_continual_stream(
            task,
            CONTINUAL_TRAIN_TICKS,
            train_stream_seed(task),
        ) {
            g.step(&x, y);
        }
        single[task] = predict_only_mse(&g, task, CONTINUAL_EVAL_SAMPLES, eval_stream_seed(task));
    }

    // 2. Sequential training on A -> B -> C without replay.
    let mut g = Graph::new(seed);
    for task in 0..CONTINUAL_TASK_COUNT {
        for (x, y) in generate_continual_stream(
            task,
            CONTINUAL_TRAIN_TICKS,
            train_stream_seed(task),
        ) {
            g.step(&x, y);
        }
    }
    let mut no_replay = [0.0f64; CONTINUAL_TASK_COUNT];
    for task in 0..CONTINUAL_TASK_COUNT {
        no_replay[task] =
            predict_only_mse(&g, task, CONTINUAL_EVAL_SAMPLES, eval_stream_seed(task));
    }

    // 3. Sequential training with bounded replay consolidation.
    let streams: Vec<Vec<([f32; D], f32)>> = (0..CONTINUAL_TASK_COUNT)
        .map(|task| {
            generate_continual_stream(task, CONTINUAL_TRAIN_TICKS, train_stream_seed(task))
        })
        .collect();
    let mut buffers: Vec<ReplayBuffer> = streams
        .iter()
        .map(|s| ReplayBuffer::from_stream(s, REPLAY_BUFFER_CAP))
        .collect();
    let mut g = Graph::new(seed);
    let mut replays = 0usize;
    let mut ticks = 0usize;
    let mut rr = 0usize;
    for task in 0..CONTINUAL_TASK_COUNT {
        for (i, (x, y)) in streams[task].iter().enumerate() {
            g.step(x, *y);
            ticks += 1;
            // Interleaved replay of one buffered sample from a previous task.
            if task > 0 && (i + 1) % REPLAY_EVERY == 0 {
                let slot = rr % task;
                rr += 1;
                if let Some((rx, ry)) = buffers[slot].next_sample() {
                    g.step(&rx, ry);
                    replays += 1;
                    ticks += 1;
                }
            }
        }
    }
    // Final consolidation window: cycle all task buffers once more.
    for k in 0..CONSOLIDATION_TICKS {
        let slot = k % CONTINUAL_TASK_COUNT;
        if let Some((rx, ry)) = buffers[slot].next_sample() {
            g.step(&rx, ry);
            replays += 1;
            ticks += 1;
        }
    }
    let mut replay = [0.0f64; CONTINUAL_TASK_COUNT];
    for task in 0..CONTINUAL_TASK_COUNT {
        replay[task] = predict_only_mse(&g, task, CONTINUAL_EVAL_SAMPLES, eval_stream_seed(task));
    }

    let replay_budget_pct = if ticks > 0 {
        100.0 * (replays as f64) / (ticks as f64)
    } else {
        0.0
    };
    let mut tasks = Vec::with_capacity(CONTINUAL_TASK_COUNT);
    let mut retained_tasks = 0usize;
    for task in 0..CONTINUAL_TASK_COUNT {
        let report = ContinualTaskReport {
            name: task_name(task),
            single_task_mse: single[task],
            no_replay_mse: no_replay[task],
            replay_mse: replay[task],
        };
        if report.replay_ratio() <= CONTINUAL_RETENTION_MAX {
            retained_tasks += 1;
        }
        tasks.push(report);
    }

    ContinualReport {
        tasks,
        replays,
        ticks,
        replay_budget_pct,
        elapsed_us: t0.elapsed().as_micros() as u64,
        retained_tasks,
    }
}
