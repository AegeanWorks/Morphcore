//! MorphCore: L1-cache-resident, zero-dependency self-reshaping compositional
//! feature graph for continual online numeric prediction.

pub mod assoc;
pub mod backend;
pub mod baselines;
pub mod benchmark;
pub mod chat;
pub mod continual;
pub mod control;
pub mod detector;
pub mod encoder;
pub mod evolver;
pub mod fsm;
pub mod graph;
pub mod heldout;
pub mod inspect;
pub mod learner;
pub mod llm_bridge;
pub mod lut;
pub mod memory;
pub mod parallel;
pub mod planner;
pub mod plasticity;
pub mod pomdp;
pub mod prng;
pub mod realdata;
pub mod reasoning;
pub mod scaler;
pub mod sealed;
pub mod serve;
pub mod snapshot;
pub mod stream;
pub mod stress;
pub mod swarm;
pub mod typed_input;
pub mod telemetry;
pub mod world;

// Core geometry & arena capacity constants (L1-cache resident).
pub const D: usize = 8;
/// Maximum raw input width accepted by parsers (stack buffers are sized to this).
pub const MAX_RAW_IN: usize = 32;
/// Optional mixed ridge-RLS readout (opt-in, scalar graphs): `D` normalized inputs +
/// top-`RLS_K` selected node activations + bias.
pub const RLS_K: usize = 4;
pub const RLS_DIM: usize = D + RLS_K + 1;
pub const RLS_LAMBDA: f64 = 0.99;
/// Regime-shift RLS re-adaptation: only a strong surprise jump (`global_surprise >
/// RLS_REOPEN_RATIO * global_err_ema`) re-opens the readout, so mild seasonal drift
/// leaves the learned mapping intact.
pub const RLS_REOPEN_RATIO: f64 = 3.0;
/// Covariance-diagonal inflation added on a strong-shift reopen (keeps `P` SPD).
pub const RLS_REOPEN_P_ADD: f64 = 0.5;
/// Readout-weight decay on a strong-shift reopen (old regime is stale, re-learn fast).
pub const RLS_REOPEN_W_SCALE: f64 = 0.2;
/// Held-out MSE acceptance margin for structural mutations proposed while the RLS readout
/// is active. Half the default-scalar margin (0.90) so only large nonlinear gains commit;
/// calibrated on the generated stress suite (0.60-0.70 regressed `sunspots-lag8-rls` by
/// one spurious mutation, 0.50 keeps every realdata RLS task unchanged).
pub const RLS_MUTATION_MARGIN: f64 = 0.50;
/// Upper bound for the largest diagonal entry of the RLS readout covariance `P`.
/// When exceeded (weak/collinear excitation under the 0.99 forgetting factor on long
/// non-stationary streams), the whole matrix is rescaled to this bound (preserves
/// symmetry and positive-semidefiniteness). Without it the covariance diverges, loses
/// SPD through round-off and the readout weights saturate at the ±8 clamp (a twice-
/// repeated CO2 stream gave MSE 15,903 vs 1.34 with the cap).
pub const RLS_P_DIAG_MAX: f64 = 1000.0;
/// Target empirical coverage for the calibrated prediction interval (`y_hat ± half_width`).
pub const UNC_TARGET_COVERAGE: f32 = 0.8;
/// Initial uncertainty quantile multiplier before calibration observations arrive.
pub const UNC_Q_INIT: f32 = 1.0;
/// Online exponential-gradient (Hedge) blend between the scalar backbone output and the
/// RLS readout (`hedge_w`: 0 = backbone only, 1 = pure RLS readout). Used on scalar
/// graphs when `rls_enabled == false`; the weight starts at `HEDGE_W_INIT`, adapts by
/// `HEDGE_ETA * (e_rls^2 - e_backbone^2)` per tick after `HEDGE_WARMUP_TICKS`, and
/// collapses to 0 when the RLS readout is clearly worse.
pub const HEDGE_ETA: f64 = 0.2;
pub const HEDGE_WARMUP_TICKS: u32 = 32;
pub const HEDGE_W_INIT: f32 = 0.5;
pub const HEDGE_W_MAX: f32 = 0.98;
/// Cap on the per-tick downward step of the Hedge weight exponent on feed-forward scalar
/// graphs (P15). The multiplicative update has an absorbing 0: a transient post-shift
/// stretch where the RLS readout is stale used to collapse the weight to 0 in a few ticks
/// and lock the blend on the backbone for good (`11-periodic-switch`), even though a
/// continuously updated readout is the better expert there. Capping the downward step at
/// `e^-0.2` (~0.82/tick) keeps the readout alive through the bad patch so the blend can
/// recover; a persistently worse readout decays geometrically (f32-underflow 0 only after
/// ~515 ticks). Recurrent graphs (`z_enabled`) are exempt: their latent registers are not in the
/// stateless RLS feature vector, so the readout cannot compete on memory tasks and the
/// uncapped Hedge must be able to abandon it quickly (`3-delayed-cue-recall`).
pub const HEDGE_MAX_DOWN: f64 = 0.2;
/// Readout-weight decay at a default-path Stage-1 hard reset (P15). A strong-surprise
/// CUSUM wipe resets the backbone but used to leave the mixed RLS readout stale, so the
/// hedge blend dragged on post-shift recovery; this mirrors the pure-RLS reopen
/// (`RLS_REOPEN_RATIO`, `RLS_REOPEN_P_ADD`) with a gentler weight decay (0.5 vs 0.2) so
/// the readout re-learns the new regime in a few ticks without a full-reset transient.
pub const HEDGE_REOPEN_W_SCALE: f64 = 0.5;
/// Calibrated-uncertainty exceedance gate for Stage-1 hard resets: a CUSUM trigger is
/// cancelled (CUSUM cleared, short cooldown) unless the normalized error exceeds
/// `RESET_UNCERTAINTY_Z * unc_q * uncertainty` (the calibrated 80% interval scaled by this
/// factor). Prevents futile weight wipes on errors inside the model's own calibrated
/// uncertainty (noise/imputation blips). 0.72-0.80 is a stable plateau on sealed.
pub const RESET_UNCERTAINTY_Z: f32 = 0.75;
/// Post-landing Skill Bank recall (P18). After a Stage-1 hard reset (a "landing") the
/// backbone is wiped and the ring still holds pre-shift samples; once this many ticks have
/// elapsed the ring's 16-sample train slice (ticks `R+1..R+16`) and its 16-sample shadow
/// window (`R+17..R+32`) are both post-shift. The bank is matched against the train slice
/// once (`se < LANDING_RECALL_MARGIN * base_se`) and the winning motif must then also cut
/// the (unseen) shadow-window residual sum of squares by `1 - LANDING_RECALL_HOLDOUT_MARGIN`
/// before it is recalled — a two-window pick + held-out validation mirroring `try_mutate`,
/// which removes the in-sample selection bias of a single 16-sample window. Both margins
/// were swept on the 2027-01-02 suites: 0.5-0.6 is the stable plateau (revisit 0.1969,
/// train mean MSE 0.1488 vs 0.1548 baseline); 0.65-0.85 pulls in low-confidence motifs that
/// regress train (0.185-0.186) and 0.85 regresses `2-velocity-hidden-physics`.
pub const LANDING_RECALL_DELAY: u8 = 32;
pub const LANDING_RECALL_WINDOW: usize = 16;
pub const LANDING_RECALL_MARGIN: f64 = 0.6;
pub const LANDING_RECALL_HOLDOUT_MARGIN: f64 = 0.6;
pub const MAX_HEADS: usize = 4;
pub const EXTRA_HEADS: usize = MAX_HEADS - 1;
pub const LATENT_DIM: usize = 4;
pub const LATENT_IN: usize = D + LATENT_DIM + 1;
pub const FANIN: usize = 2;
pub const SEED_NODES: usize = D;
pub const MAX_NODES: usize = 32;
pub const MAX_EDGES: usize = 128;
pub const SKILL_BANK_CAP: usize = 16;
pub const RING_CAP: usize = 64;
pub const PROBE_RING_CAP: usize = 64;
pub const SHADOW_WINDOW: usize = 16;
pub const MIN_RING_FOR_MUTATION: usize = 32;
/// Minimum ring length before multi-node (>=2 added nodes) composite mutations may
/// commit on scalar non-recurrent graphs. At tick 32 the backbone is still converging,
/// so a 2+ node gate can look strong on the tiny holdout/probe and then trap the
/// backbone long-run (sealed `1-linear-mixture`); deferring composites to 48 keeps
/// single-node mutations available early.
pub const MULTI_NODE_MIN_RING: usize = 48;
pub const MUTATION_COOLDOWN: u32 = 24;
pub const MUTATION_WARMUP_TICKS: usize = 1;
pub const RIDGE_LAMBDA: f32 = 1e-3;
pub const MATURITY_TICKS: u32 = 48;
pub const K_SELECT: usize = 3;
pub const PREFILTER_TOP: usize = 6;

// Autostep clamp bounds (f64 traces, f32 weights).
// Linear backbone nodes have convex quadratic curvature and get ALPHA_MAX_BACKBONE=0.68
// (< 1.0) headroom in standardized space; nonlinear specialists stay at ALPHA_MAX=0.45
// to avoid multiplicative overshoot, with G_MAX=2.0 for spike immunity (Scenario 7).
pub const G_MAX: f32 = 2.0;
pub const ALPHA_MIN: f64 = 0.08;
pub const ALPHA_MAX: f64 = 0.45;
pub const ALPHA_MAX_BACKBONE: f64 = 0.68;
pub const ALPHA_MAX_YOUNG: f64 = 0.45;
pub const ALPHA_FLOOR_YOUNG: f64 = 0.25;
pub const W_MAX: f32 = 4.0;
pub const B_CLAMP: f32 = 4.0;
pub const V_FLOOR: f64 = 1e-8;
pub const V_CAP: f64 = 1e6;
pub const E_CLAMP: f64 = 1.5;
pub const M_FLOOR: f64 = 1.0;
pub const MU: f64 = 0.10;
pub const NU: f64 = 0.06;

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

    /// Fused predict-then-update step used by streaming loops: returns exactly
    /// `predict(x)` and leaves state exactly as `update(x, y)` would. Implementations may
    /// fuse work shared by both halves; the default body calls them separately.
    #[inline]
    fn step(&mut self, x: &[f32; D], y: f32) -> f32 {
        let y_hat = self.predict(x);
        self.update(x, y);
        y_hat
    }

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
