//! Pure-reasoning curriculum trainer (zero trivia, zero memorization).
//! Trains MorphCore on invariant logic, relational comparison, conditional branching,
//! algebraic invariants, and sequence extrapolation, evaluated on strictly unseen test sets.

use std::time::Instant;

use crate::baselines::FixedNlmsBaseline;
use crate::graph::Graph;
use crate::prng::SplitMix64;
use crate::{Predictor, D};

pub const REASONING_TASK_COUNT: usize = 5;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ReasoningTask {
    BooleanXorParity = 0,
    RelationalOrdering = 1,
    ConditionalBranching = 2,
    AlgebraicInvariant = 3,
    SequenceExtrapolation = 4,
}

impl ReasoningTask {
    pub const ALL: [ReasoningTask; REASONING_TASK_COUNT] = [
        ReasoningTask::BooleanXorParity,
        ReasoningTask::RelationalOrdering,
        ReasoningTask::ConditionalBranching,
        ReasoningTask::AlgebraicInvariant,
        ReasoningTask::SequenceExtrapolation,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            ReasoningTask::BooleanXorParity => "1-boolean-xor-parity",
            ReasoningTask::RelationalOrdering => "2-relational-order",
            ReasoningTask::ConditionalBranching => "3-conditional-branch",
            ReasoningTask::AlgebraicInvariant => "4-algebraic-invariant",
            ReasoningTask::SequenceExtrapolation => "5-sequence-extrap",
        }
    }
}

/// Generate one pure-reasoning `(input, target)` problem from `rng`.
pub fn sample_reasoning_problem(task: ReasoningTask, rng: &mut SplitMix64) -> ([f32; D], f32) {
    let mut x = [0.0f32; D];
    match task {
        ReasoningTask::BooleanXorParity => {
            // Bipolar logical inputs {-1, +1} with slight continuous jitter -> XOR parity.
            for xi in &mut x {
                let bit = if rng.next_f32_signed() >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                *xi = bit + rng.next_normal(0.05);
            }
            // Continuous XOR: -x0*x1 is +1 when signs differ, -1 when signs match.
            let y = -(x[0] * x[1]) + 0.65 * (x[2] * x[3]);
            (x, y)
        }
        ReasoningTask::RelationalOrdering => {
            for xi in &mut x {
                *xi = rng.next_f32_signed();
            }
            let cmp = if x[0] > x[1] { 1.0 } else { -1.0 };
            let y = (x[0] - x[1]).abs() - (x[2] - x[3]).abs() + 0.6 * cmp;
            (x, y)
        }
        ReasoningTask::ConditionalBranching => {
            for xi in &mut x {
                *xi = rng.next_f32_signed();
            }
            // IF (x0 * x1 >= 0) THEN (1.1*x2 - 0.8*x3) ELSE (-0.9*x4 + 1.0*x5)
            let y = if x[0] * x[1] >= 0.0 {
                1.1 * x[2] - 0.8 * x[3]
            } else {
                -0.9 * x[4] + 1.0 * x[5]
            };
            (x, y)
        }
        ReasoningTask::AlgebraicInvariant => {
            for xi in &mut x {
                *xi = rng.next_f32_signed();
            }
            // 2x2 determinant (x0*x1 - x2*x3) + bilinear balance (0.6*x4*x5).
            let y = (x[0] * x[1] - x[2] * x[3]) + 0.6 * (x[4] * x[5]);
            (x, y)
        }
        ReasoningTask::SequenceExtrapolation => {
            // Accelerating quadratic sequence: a(t) = a0 + v*t + 0.5*acc*t^2.
            let a0 = rng.next_f32_signed() * 0.5;
            let v = rng.next_f32_signed() * 0.4;
            let acc = rng.next_f32_signed() * 0.3;
            let a = |t: f32| a0 + v * t + 0.5 * acc * t * t;
            let s0 = a(0.0);
            let s1 = a(1.0);
            let s2 = a(2.0);
            let s3 = a(3.0);
            let d1 = s2 - s1;
            let d2 = s3 - s2;
            let dd = d2 - d1;
            x = [s0, s1, s2, s3, d1, d2, dd, 1.0];
            let y = a(4.0);
            (x, y)
        }
    }
}

#[derive(Clone, Debug)]
pub struct TaskEvalReport {
    pub round: usize,
    pub task: ReasoningTask,
    pub unseen_mse: f64,
    pub unseen_sign_acc: f64,
    pub nlms_mse: f64,
    pub nlms_sign_acc: f64,
    pub nodes: u8,
    pub mutations: u32,
    pub skills: u8,
    pub elapsed_us: u64,
}

#[derive(Clone, Debug)]
pub struct CurriculumSummary {
    pub reports: Vec<TaskEvalReport>,
    pub total_samples: usize,
    pub total_elapsed_us: u64,
}

/// Evaluate any `Predictor` without updating weights on `eval_n` strictly unseen problems.
fn eval_unseen<P: Predictor>(model: &P, task: ReasoningTask, eval_n: usize) -> (f64, f64) {
    let mut rng = SplitMix64::from_scenario(900_000 + task as u64, 777);
    let mut se = 0.0f64;
    let mut sign_ok = 0usize;
    for _ in 0..eval_n {
        let (x, y) = sample_reasoning_problem(task, &mut rng);
        let y_hat = model.predict(&x);
        let err = (y - y_hat) as f64;
        se += err * err;
        if (y >= 0.0 && y_hat >= 0.0) || (y < 0.0 && y_hat < 0.0) {
            sign_ok += 1;
        }
    }
    (
        se / (eval_n as f64),
        (sign_ok as f64) * 100.0 / (eval_n as f64),
    )
}

/// Train `graph` across `rounds` progressive pure-reasoning curriculum rounds,
/// measuring unseen-input generalization vs. a linear NLMS baseline after every task.
pub fn train_reasoning_curriculum(
    graph: &mut Graph,
    rounds: usize,
    samples_per_task: usize,
    eval_n: usize,
) -> CurriculumSummary {
    let t_total = Instant::now();
    let mut reports = Vec::with_capacity(rounds * REASONING_TASK_COUNT);
    let mut total_samples = 0usize;

    for round in 1..=rounds {
        for &task in &ReasoningTask::ALL {
            let t0 = Instant::now();
            let mut rng = SplitMix64::from_scenario(
                (round as u64) * 100 + (task as u64) + 1,
                42,
            );
            let mut nlms = FixedNlmsBaseline::default();
            for _ in 0..samples_per_task {
                let (x, y) = sample_reasoning_problem(task, &mut rng);
                graph.update(&x, y);
                nlms.update(&x, y);
            }
            total_samples += samples_per_task;

            let (unseen_mse, unseen_sign_acc) = eval_unseen(graph, task, eval_n);
            let (nlms_mse, nlms_sign_acc) = eval_unseen(&nlms, task, eval_n);

            reports.push(TaskEvalReport {
                round,
                task,
                unseen_mse,
                unseen_sign_acc,
                nlms_mse,
                nlms_sign_acc,
                nodes: graph.node_count,
                mutations: graph.committed_mutations,
                skills: graph.skill_count,
                elapsed_us: t0.elapsed().as_micros() as u64,
            });
        }
    }

    CurriculumSummary {
        reports,
        total_samples,
        total_elapsed_us: t_total.elapsed().as_micros() as u64,
    }
}
