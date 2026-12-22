//! MorphCore: L1-cache-resident, zero-dependency self-reshaping compositional
//! feature graph for continual online numeric prediction.

pub mod baselines;
pub mod benchmark;
pub mod detector;
pub mod graph;
pub mod learner;
pub mod lut;
pub mod plasticity;
pub mod prng;
pub mod scaler;

// Core geometry & arena capacity constants (L1-cache resident).
pub const D: usize = 8;
pub const FANIN: usize = 2;
pub const SEED_NODES: usize = D;
pub const MAX_NODES: usize = 32;
pub const MAX_EDGES: usize = 128;
pub const SKILL_BANK_CAP: usize = 16;
pub const RING_CAP: usize = 64;
pub const PROBE_RING_CAP: usize = 64;
pub const SHADOW_WINDOW: usize = 16;
pub const MIN_RING_FOR_MUTATION: usize = 32;
pub const MUTATION_COOLDOWN: u32 = 32;
pub const MUTATION_WARMUP_TICKS: usize = 2;
pub const RIDGE_LAMBDA: f32 = 1e-3;
pub const MATURITY_TICKS: u32 = 64;
pub const K_SELECT: usize = 2;
pub const PREFILTER_TOP: usize = 4;

// Autostep clamp bounds (f64 traces, f32 weights).
pub const G_MAX: f32 = 1.0;
pub const ALPHA_MIN: f64 = 1e-6;
pub const ALPHA_MAX: f64 = 0.25;
pub const ALPHA_MAX_YOUNG: f64 = 0.5;
pub const ALPHA_FLOOR_YOUNG: f64 = 0.05;
pub const W_MAX: f32 = 4.0;
pub const B_CLAMP: f32 = 4.0;
pub const V_FLOOR: f64 = 1e-8;
pub const V_CAP: f64 = 1e6;
pub const E_CLAMP: f64 = 4.0;
pub const M_FLOOR: f64 = 1.0;
pub const MU: f64 = 0.01;
pub const NU: f64 = 0.01;

// Activation-gated CBP utility constants.
pub const ETA_UTILITY: f64 = 0.99;
pub const THETA_LOW: f64 = 1e-3;
pub const DORMANT_RECLAIM: u32 = 512;
pub const THETA_PROBE: f32 = 0.25;
pub const MATURITY_ACTIVE: u32 = 64;

/// Shared online predictor interface for apples-to-apples prequential evaluation.
pub trait Predictor {
    fn name(&self) -> &'static str;
    fn predict(&self, x: &[f32; D]) -> f32;
    fn update(&mut self, x: &[f32; D], y: f32);
    fn state_bytes(&self) -> usize;

    fn topology_hash(&self) -> u64 {
        0
    }

    fn committed_mutations(&self) -> u32 {
        0
    }
}

/// Returns true iff every element of `x` and `y` is finite (not NaN/Inf).
#[inline]
pub fn is_finite_sample(x: &[f32; D], y: f32) -> bool {
    y.is_finite() && x.iter().all(|v| v.is_finite())
}
