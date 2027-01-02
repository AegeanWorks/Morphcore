//! Bounded associative (attention-style) memory companion for recurrent graphs (M2/P19).
//!
//! The default [`Graph`] stays at `21,288 B` / snapshot `MCRP0010`; this module is opt-in
//! and the graph pays zero cost unless wrapped in [`AssocGraph`].
//!
//! Mechanism: an episode-scoped fast-weight association matrix `S = sum_s x_s x_s^T`
//! (keys and queries are the input vector; similarity is the quadratic inner-product
//! kernel `x_t^T S x_s`), plus a learned value readout vector `v` such that the
//! associative prediction is `r(x) = x^T S v = sum_s (x . x_s) (v . x_s)`. `v` is trained
//! online by normalized LMS on the associative residual; a Hedge weight blends the graph
//! prediction with the associative readout (`0` = graph only, `1` = memory only) and
//! adapts by exponential gradient on the two experts' squared errors. The matrix is
//! written every tick with importance `||x||^2` (so salient context dominates) and is
//! cleared at episode boundaries via [`AssocGraph::reset_episode_state`]; an optional
//! `decay < 1` forgets older keys for continuous streams.
//!
//! State: `[f64; D]` column-wise outer sums in a `D x D` symmetric matrix plus a `D`
//! vector and three scalars, `size_of::<AssocMemory>()` well under the 2 KB budget.

use crate::graph::Graph;
use crate::{Predictor, D};

/// Normalized-LMS learning rate for the value readout vector `v`.
pub const ASSOC_LR: f64 = 0.05;
/// Per-tick forgetting factor applied to the episode association matrix `S` before the
/// new outer product is added (`1.0` = exact episode memory, cleared by `reset`).
pub const ASSOC_DECAY: f64 = 1.0;
/// Exponential-gradient rate for the graph/associative Hedge blend weight.
pub const ASSOC_HEDGE_ETA: f64 = 0.2;
/// Initial blend weight (0 = graph only, 1 = associative readout only).
pub const ASSOC_BLEND_INIT: f64 = 0.5;
/// Upper clamp on the blend weight (the graph keeps at least a tiny share).
pub const ASSOC_BLEND_MAX: f64 = 0.98;

/// Per-tick retrieval result of [`AssocMemory`].
#[derive(Clone, Copy, Debug)]
pub struct AssocRead {
    /// Associative readout `r = x^T S v`.
    pub r: f64,
    /// Gradient of `r` with respect to the value vector `v` (`S x`).
    pub grad: [f64; D],
    /// Squared norm of `grad` (normalizer for the normalized-LMS step).
    pub norm_sq: f64,
}

/// Opt-in bounded associative memory (see module docs).
#[derive(Clone, Debug)]
pub struct AssocMemory {
    /// Episode fast-weight association matrix `S = sum_s x_s x_s^T` (`D x D`, symmetric).
    s: [[f64; D]; D],
    /// Learned value readout vector `v`; `r(x) = x^T S v = sum_s (x . x_s)(v . x_s)`.
    v: [f64; D],
    /// Online Hedge blend weight: 0 = graph prediction only, 1 = associative readout.
    blend: f64,
    lr: f64,
    decay: f64,
    eta: f64,
}

impl Default for AssocMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl AssocMemory {
    /// Default configured associative memory (`ASSOC_LR`, `ASSOC_DECAY`, `ASSOC_HEDGE_ETA`).
    pub fn new() -> Self {
        Self::with_params(ASSOC_LR, ASSOC_DECAY, ASSOC_HEDGE_ETA)
    }

    /// Explicit hyperparameters (used by tuning probes and tests).
    pub fn with_params(lr: f64, decay: f64, eta: f64) -> Self {
        Self {
            s: [[0.0; D]; D],
            v: [0.0; D],
            blend: ASSOC_BLEND_INIT,
            lr,
            decay,
            eta,
        }
    }

    /// Clear the episode association matrix at an episode boundary; learned `v` and the
    /// blend weight persist across episodes.
    pub fn reset(&mut self) {
        self.s = [[0.0; D]; D];
    }

    /// Current Hedge blend weight (0 = graph prediction only, 1 = associative readout).
    pub fn blend(&self) -> f64 {
        self.blend
    }

    /// Learned value readout vector `v`.
    pub fn value_weights(&self) -> &[f64; D] {
        &self.v
    }

    /// Byte cost of the companion struct (documented state budget: <= 2 KB target).
    pub fn state_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
    }

    /// Retrieve the associative readout for input `x` from the current episode memory.
    /// `O(D^2)` multiply-adds (64 for `D = 8`).
    pub fn read(&self, x: &[f32; D]) -> AssocRead {
        let mut xf = [0.0f64; D];
        for i in 0..D {
            xf[i] = if x[i].is_finite() { x[i] as f64 } else { 0.0 };
        }
        // grad = S x (S is symmetric, so this is also d r / d v).
        let mut grad = [0.0f64; D];
        for i in 0..D {
            let mut acc = 0.0;
            for j in 0..D {
                acc += self.s[i][j] * xf[j];
            }
            grad[i] = if acc.is_finite() { acc } else { 0.0 };
        }
        let mut r = 0.0f64;
        for i in 0..D {
            r += self.v[i] * grad[i];
        }
        if !r.is_finite() {
            r = 0.0;
        }
        let mut norm_sq = 0.0f64;
        for &g in &grad {
            norm_sq += g * g;
        }
        AssocRead { r, grad, norm_sq }
    }

    /// Blend the graph prediction with the associative readout using the Hedge weight.
    #[inline]
    pub fn blend_out(&self, graph_pred: f32, assoc_r: f64) -> f32 {
        let y = (1.0 - self.blend) * graph_pred as f64 + self.blend * assoc_r;
        if y.is_finite() {
            y as f32
        } else {
            graph_pred
        }
    }

    /// One learning step: update the Hedge blend from the two experts' errors, run a
    /// normalized-LMS update of `v` on the associative error `y - r`, then write the
    /// current input into the association matrix (`S <- decay*S + x x^T`, importance
    /// `||x||^2`).
    pub fn observe(&mut self, x: &[f32; D], read: &AssocRead, y: f64, graph_pred: f64) {
        if !y.is_finite() || !graph_pred.is_finite() || !read.r.is_finite() {
            return;
        }
        let eg = y - graph_pred;
        let ea = y - read.r;
        let diff = (ea * ea - eg * eg).clamp(-1e4, 1e4);
        let next = self.blend * (-self.eta * diff).clamp(-2.0, 2.0).exp();
        if next.is_finite() {
            self.blend = next.clamp(0.0, ASSOC_BLEND_MAX);
        }
        let denom = 1.0 + read.norm_sq;
        for i in 0..D {
            let vn = self.v[i] + self.lr * ea * read.grad[i] / denom;
            if vn.is_finite() {
                self.v[i] = vn.clamp(-8.0, 8.0);
            }
        }
        let mut xf = [0.0f64; D];
        for i in 0..D {
            xf[i] = if x[i].is_finite() { x[i] as f64 } else { 0.0 };
        }
        for i in 0..D {
            for j in 0..D {
                let sn = self.decay * self.s[i][j] + xf[i] * xf[j];
                if sn.is_finite() {
                    self.s[i][j] = sn;
                }
            }
        }
    }
}

/// Recurrent [`Graph`] plus the opt-in [`AssocMemory`]; implements [`Predictor`].
/// `reset_episode_state()` must be called at episode boundaries (it resets the graph
/// transient state and the associative episode matrix).
#[derive(Clone, Debug)]
pub struct AssocGraph {
    pub graph: Graph,
    pub mem: AssocMemory,
}

impl AssocGraph {
    /// Cold-start recurrent graph (`Graph::new_recurrent`) with the associative memory.
    pub fn new(seed: u64) -> Self {
        Self {
            graph: Graph::new_recurrent(seed),
            mem: AssocMemory::new(),
        }
    }

    /// Wrap an existing graph with a fresh associative memory.
    pub fn with_graph(graph: Graph) -> Self {
        Self {
            graph,
            mem: AssocMemory::new(),
        }
    }

    /// Reset recurrent transient state and the episode association matrix while keeping
    /// all learned weights (`v`, blend, graph parameters, Skill Bank).
    pub fn reset_episode_state(&mut self) {
        self.graph.reset_episode_state();
        self.mem.reset();
    }
}

impl Predictor for AssocGraph {
    fn name(&self) -> &'static str {
        "morphcore-assoc"
    }

    fn predict(&self, x: &[f32; D]) -> f32 {
        let g = self.graph.predict(x);
        let read = self.mem.read(x);
        self.mem.blend_out(g, read.r)
    }

    fn update(&mut self, x: &[f32; D], y: f32) {
        let g = self.graph.predict(x);
        let read = self.mem.read(x);
        self.mem.observe(x, &read, y as f64, g as f64);
        self.graph.update(x, y);
    }

    fn step(&mut self, x: &[f32; D], y: f32) -> f32 {
        let read = self.mem.read(x);
        let g = self.graph.step(x, y);
        let y_hat = self.mem.blend_out(g, read.r);
        self.mem.observe(x, &read, y as f64, g as f64);
        y_hat
    }

    fn state_bytes(&self) -> usize {
        self.graph.state_bytes() + self.mem.state_bytes()
    }
}
