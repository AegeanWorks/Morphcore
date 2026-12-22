//! Pure-reasoning, math, and coding algorithmic curriculum trainer (zero trivia, zero memorization).
//! Evaluates MorphCore on strictly unseen test problems head-to-head against a linear NLMS learner.

use std::time::Instant;

use crate::baselines::FixedNlmsBaseline;
use crate::graph::Graph;
use crate::prng::SplitMix64;
use crate::{Predictor, D};

pub const REASONING_TASK_COUNT: usize = 11;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TaskSuite {
    All,
    Logic,
    Math,
    Code,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ReasoningTask {
    // Logic & Relational Reasoning (0..5)
    BooleanXorParity = 0,
    RelationalOrdering = 1,
    ConditionalBranching = 2,
    AlgebraicInvariant = 3,
    SequenceExtrapolation = 4,
    // Pure Math Reasoning (5..8)
    MathPolynomialEval = 5,
    MathEuclideanNorm = 6,
    MathModularParity = 7,
    // Pure Coding / Algorithmic Logic (8..11)
    CodeBranchClamp = 8,
    CodeBitwiseAlu = 9,
    CodeLoopInvariant = 10,
}

impl ReasoningTask {
    pub const ALL: [ReasoningTask; REASONING_TASK_COUNT] = [
        ReasoningTask::BooleanXorParity,
        ReasoningTask::RelationalOrdering,
        ReasoningTask::ConditionalBranching,
        ReasoningTask::AlgebraicInvariant,
        ReasoningTask::SequenceExtrapolation,
        ReasoningTask::MathPolynomialEval,
        ReasoningTask::MathEuclideanNorm,
        ReasoningTask::MathModularParity,
        ReasoningTask::CodeBranchClamp,
        ReasoningTask::CodeBitwiseAlu,
        ReasoningTask::CodeLoopInvariant,
    ];

    pub fn for_suite(suite: TaskSuite) -> Vec<ReasoningTask> {
        match suite {
            TaskSuite::All => Self::ALL.to_vec(),
            TaskSuite::Logic => Self::ALL[0..5].to_vec(),
            TaskSuite::Math => Self::ALL[5..8].to_vec(),
            TaskSuite::Code => Self::ALL[8..11].to_vec(),
        }
    }

    pub const fn category(self) -> &'static str {
        match self {
            Self::BooleanXorParity
            | Self::RelationalOrdering
            | Self::ConditionalBranching
            | Self::AlgebraicInvariant
            | Self::SequenceExtrapolation => "logic",
            Self::MathPolynomialEval | Self::MathEuclideanNorm | Self::MathModularParity => "math",
            Self::CodeBranchClamp | Self::CodeBitwiseAlu | Self::CodeLoopInvariant => "code",
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::BooleanXorParity => "1-boolean-xor-parity",
            Self::RelationalOrdering => "2-relational-order",
            Self::ConditionalBranching => "3-conditional-branch",
            Self::AlgebraicInvariant => "4-algebraic-invariant",
            Self::SequenceExtrapolation => "5-sequence-extrap",
            Self::MathPolynomialEval => "6-math-polynomial",
            Self::MathEuclideanNorm => "7-math-euclidean-norm",
            Self::MathModularParity => "8-math-modular-parity",
            Self::CodeBranchClamp => "9-code-branch-clamp",
            Self::CodeBitwiseAlu => "10-code-bitwise-alu",
            Self::CodeLoopInvariant => "11-code-loop-invar",
        }
    }
}

/// Generate one pure-reasoning / math / coding `(input, target)` problem from `rng`.
pub fn sample_reasoning_problem(task: ReasoningTask, rng: &mut SplitMix64) -> ([f32; D], f32) {
    let mut x = [0.0f32; D];
    match task {
        ReasoningTask::BooleanXorParity => {
            for xi in &mut x {
                let bit = if rng.next_f32_signed() >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                *xi = bit + rng.next_normal(0.05);
            }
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
            let y = (x[0] * x[1] - x[2] * x[3]) + 0.6 * (x[4] * x[5]);
            (x, y)
        }
        ReasoningTask::SequenceExtrapolation => {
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
            (x, a(4.0))
        }
        ReasoningTask::MathPolynomialEval => {
            // Quadratic multivariate polynomial: 1.6*x0^2 - 1.2*x1^2 + 1.4*x0*x1 - 0.6*x2
            for xi in &mut x {
                *xi = rng.next_f32_signed();
            }
            let y = 1.6 * x[0] * x[0] - 1.2 * x[1] * x[1] + 1.4 * x[0] * x[1] - 0.6 * x[2];
            (x, y)
        }
        ReasoningTask::MathEuclideanNorm => {
            // Geometric distance: sqrt((x0 - x1)^2 + (x2 - x3)^2) - 1.0 (zero-centered)
            for xi in &mut x {
                *xi = rng.next_f32_signed();
            }
            let dx = x[0] - x[1];
            let dy = x[2] - x[3];
            let y = (dx * dx + dy * dy).sqrt() - 1.0;
            (x, y)
        }
        ReasoningTask::MathModularParity => {
            // Discrete arithmetic parity: inputs a, b in {-2,-1,1,2}; sign of (a*b) XOR parity(a+b)
            for xi in &mut x {
                let v = ((rng.next_u64() % 4) as i32) - 2;
                let nonzero = if v >= 0 { v + 1 } else { v };
                *xi = (nonzero as f32) * 0.5;
            }
            let prod_sign = if x[0] * x[1] >= 0.0 { 1.0 } else { -1.0 };
            let second_sign = if x[2] * x[3] >= 0.0 { 1.0 } else { -1.0 };
            let y = 0.5 * prod_sign - 0.4 * second_sign + 0.3 * (x[0] * x[0] - x[1] * x[1]);
            (x, y)
        }
        ReasoningTask::CodeBranchClamp => {
            // Branchy control-flow primitive: clamp(1.5 * x0 * x1, min(x2, x3), max(x2, x3))
            for xi in &mut x {
                *xi = rng.next_f32_signed();
            }
            let lo = x[2].min(x[3]);
            let hi = x[2].max(x[3]);
            let y = (1.5 * x[0] * x[1]).clamp(lo, hi);
            (x, y)
        }
        ReasoningTask::CodeBitwiseAlu => {
            // 2-op digital ALU: op = x0 >= 0 ? XOR(a, b) : AND(a, b) with bipolar bits {-1, +1}
            let op = if rng.next_f32_signed() >= 0.0 {
                1.0
            } else {
                -1.0
            };
            let a = if rng.next_f32_signed() >= 0.0 {
                1.0
            } else {
                -1.0
            };
            let b = if rng.next_f32_signed() >= 0.0 {
                1.0
            } else {
                -1.0
            };
            let c = if rng.next_f32_signed() >= 0.0 {
                1.0
            } else {
                -1.0
            };
            x = [op, a, b, c, a * b, op * a, op * b, 1.0];
            // XOR(a,b) in {-1,+1} is -(a*b); AND(a,b) in {-1,+1} is +1 iff a>0 && b>0 else -1
            let xor_ab = -(a * b);
            let and_ab = if a > 0.0 && b > 0.0 { 1.0 } else { -1.0 };
            let y = if op >= 0.0 { xor_ab } else { and_ab };
            (x, y)
        }
        ReasoningTask::CodeLoopInvariant => {
            // Simulate `let mut acc = x0; for k in 0..n { acc += x1 + k * x2; }`
            // Closed form: acc = x0 + n*x1 + (n*(n-1)/2)*x2, with n in {1,2,3,4}
            let n = ((rng.next_u64() % 4) + 1) as usize;
            let init = rng.next_f32_signed() * 0.5;
            let step = rng.next_f32_signed() * 0.4;
            let inc = rng.next_f32_signed() * 0.25;
            let mut acc = init;
            for k in 0..n {
                acc += step + (k as f32) * inc;
            }
            let nf = (n as f32) * 0.25; // scaled n in [0.25..1.0]
            x = [init, step, inc, nf, nf * nf, 0.0, 0.0, 1.0];
            (x, acc)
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

/// Train `graph` across `rounds` progressive rounds on the selected `TaskSuite`,
/// measuring unseen-input generalization vs. a linear NLMS baseline after every task.
pub fn train_reasoning_curriculum(
    graph: &mut Graph,
    suite: TaskSuite,
    rounds: usize,
    samples_per_task: usize,
    eval_n: usize,
) -> CurriculumSummary {
    let tasks = ReasoningTask::for_suite(suite);
    let t_total = Instant::now();
    let mut reports = Vec::with_capacity(rounds * tasks.len());
    let mut total_samples = 0usize;

    for round in 1..=rounds {
        for &task in &tasks {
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
