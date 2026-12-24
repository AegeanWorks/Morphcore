//! Comparison baselines sharing the `Predictor` trait:
//! 1. `NoOpMeanBaseline` (online running mean sanity floor)
//! 2. `FixedNlmsBaseline` (static online normalized LMS)
//! 3. `ResetNlmsBaseline` (error-triggered reset / sliding-window NLMS)
//! 4. `FlatMoeBaseline` (fair same-capacity flat Mixture-of-Linear-Experts ablation)
//! 5. `StdNlmsBaseline` / `StdResetNlmsBaseline` (scale-normalized NLMS for unscaled telemetry)

use crate::scaler::OnlineScaler;
use crate::{is_finite_sample, Predictor, D, MAX_NODES};

/// 1. Online running-mean baseline (sanity floor).
#[derive(Copy, Clone, Debug)]
pub struct NoOpMeanBaseline {
    mean: f64,
    count: u64,
}

impl NoOpMeanBaseline {
    pub const fn new() -> Self {
        Self {
            mean: 0.0,
            count: 0,
        }
    }
}

impl Default for NoOpMeanBaseline {
    fn default() -> Self {
        Self::new()
    }
}

impl Predictor for NoOpMeanBaseline {
    fn name(&self) -> &'static str {
        "noop-mean"
    }

    fn predict(&self, _x: &[f32; D]) -> f32 {
        self.mean as f32
    }

    fn update(&mut self, x: &[f32; D], y: f32) {
        if !is_finite_sample(x, y) {
            return;
        }
        self.count += 1;
        let inv = 1.0 / (self.count as f64);
        self.mean += (y as f64 - self.mean) * inv;
    }

    fn state_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
    }
}

/// 2. Static online Normalized LMS predictor.
#[derive(Copy, Clone, Debug)]
pub struct FixedNlmsBaseline {
    w: [f32; D],
    b: f32,
    lr: f64,
}

impl FixedNlmsBaseline {
    pub const fn new(lr: f64) -> Self {
        Self {
            w: [0.0; D],
            b: 0.0,
            lr,
        }
    }
}

impl Default for FixedNlmsBaseline {
    fn default() -> Self {
        Self::new(0.25)
    }
}

impl Predictor for FixedNlmsBaseline {
    fn name(&self) -> &'static str {
        "fixed-nlms"
    }

    fn predict(&self, x: &[f32; D]) -> f32 {
        let mut acc = self.b as f64;
        for i in 0..D {
            if x[i].is_finite() {
                acc += (self.w[i] as f64) * (x[i] as f64);
            }
        }
        acc as f32
    }

    fn update(&mut self, x: &[f32; D], y: f32) {
        if !is_finite_sample(x, y) {
            return;
        }
        let y_hat = self.predict(x) as f64;
        let err = (y as f64) - y_hat;
        let mut norm2 = 1.0f64;
        for &xi in x.iter() {
            norm2 += (xi as f64) * (xi as f64);
        }
        let step = (self.lr * err / norm2).clamp(-1.0, 1.0);
        for i in 0..D {
            let next = (self.w[i] as f64) + step * (x[i] as f64);
            if next.is_finite() {
                self.w[i] = next.clamp(-8.0, 8.0) as f32;
            }
        }
        let next_b = (self.b as f64) + step;
        if next_b.is_finite() {
            self.b = next_b.clamp(-8.0, 8.0) as f32;
        }
    }

    fn state_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
    }
}

/// 3. Error-triggered reset NLMS (anti-gaming change-point reset baseline).
#[derive(Copy, Clone, Debug)]
pub struct ResetNlmsBaseline {
    inner: FixedNlmsBaseline,
    short_err: f64,
    long_err: f64,
    ticks: u64,
    cooldown: u32,
}

impl ResetNlmsBaseline {
    pub const fn new(lr: f64) -> Self {
        Self {
            inner: FixedNlmsBaseline::new(lr),
            short_err: 0.0,
            long_err: 0.0,
            ticks: 0,
            cooldown: 0,
        }
    }
}

impl Default for ResetNlmsBaseline {
    fn default() -> Self {
        Self::new(0.35)
    }
}

impl Predictor for ResetNlmsBaseline {
    fn name(&self) -> &'static str {
        "reset-nlms"
    }

    fn predict(&self, x: &[f32; D]) -> f32 {
        self.inner.predict(x)
    }

    fn update(&mut self, x: &[f32; D], y: f32) {
        if !is_finite_sample(x, y) {
            return;
        }
        let err2 = {
            let e = (y - self.inner.predict(x)) as f64;
            e * e
        };
        self.ticks += 1;
        if self.ticks == 1 {
            self.short_err = err2;
            self.long_err = err2.max(1e-3);
        } else {
            self.short_err = 0.75 * self.short_err + 0.25 * err2;
            self.long_err = 0.96 * self.long_err + 0.04 * err2;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
        } else if self.ticks > 16 && self.short_err > 2.5 * self.long_err.max(1e-3) {
            self.inner = FixedNlmsBaseline::new(self.inner.lr);
            self.long_err = self.short_err;
            self.cooldown = 16;
        }
        self.inner.update(x, y);
    }

    fn state_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
    }
}

#[derive(Copy, Clone, Debug)]
struct FlatExpert {
    active: bool,
    centroid: [f32; D],
    w: [f32; D],
    b: f32,
    count: u32,
}

impl FlatExpert {
    const fn empty() -> Self {
        Self {
            active: false,
            centroid: [0.0; D],
            w: [0.0; D],
            b: 0.0,
            count: 0,
        }
    }

    fn predict(&self, x: &[f32; D]) -> f32 {
        let mut acc = self.b as f64;
        for i in 0..D {
            if x[i].is_finite() {
                acc += (self.w[i] as f64) * (x[i] as f64);
            }
        }
        acc as f32
    }

    fn dist2(&self, x: &[f32; D]) -> f64 {
        let mut s = 0.0f64;
        for i in 0..D {
            let d = (self.centroid[i] - x[i]) as f64;
            s += d * d;
        }
        s
    }
}

/// 4. Fair Flat Mixture-of-Linear-Experts ablation (same `MAX_NODES` cap,
/// centroid routing + local NLMS, no compositional DAG / Autostep / Skill Bank).
#[derive(Copy, Clone, Debug)]
pub struct FlatMoeBaseline {
    experts: [FlatExpert; MAX_NODES],
    active_count: usize,
    lr: f64,
    spawn_dist2: f64,
}

impl FlatMoeBaseline {
    pub const fn new(lr: f64, spawn_dist2: f64) -> Self {
        Self {
            experts: [FlatExpert::empty(); MAX_NODES],
            active_count: 0,
            lr,
            spawn_dist2,
        }
    }

    fn nearest_idx(&self, x: &[f32; D]) -> Option<(usize, f64)> {
        let mut best: Option<(usize, f64)> = None;
        for idx in 0..self.active_count {
            let d2 = self.experts[idx].dist2(x);
            match best {
                None => best = Some((idx, d2)),
                Some((_, bd)) if d2 < bd => best = Some((idx, d2)),
                _ => {}
            }
        }
        best
    }
}

impl Default for FlatMoeBaseline {
    fn default() -> Self {
        Self::new(0.25, 3.0)
    }
}

impl Predictor for FlatMoeBaseline {
    fn name(&self) -> &'static str {
        "flat-moe"
    }

    fn predict(&self, x: &[f32; D]) -> f32 {
        match self.nearest_idx(x) {
            Some((idx, _)) => self.experts[idx].predict(x),
            None => 0.0,
        }
    }

    fn update(&mut self, x: &[f32; D], y: f32) {
        if !is_finite_sample(x, y) {
            return;
        }
        let target_idx = match self.nearest_idx(x) {
            Some((idx, d2)) if d2 <= self.spawn_dist2 || self.active_count >= MAX_NODES => idx,
            _ => {
                let idx = self.active_count;
                self.experts[idx].active = true;
                self.experts[idx].centroid = *x;
                self.experts[idx].count = 0;
                self.active_count += 1;
                idx
            }
        };
        let exp = &mut self.experts[target_idx];
        exp.count += 1;
        let c_rate = (1.0 / (exp.count as f64)).max(0.02);
        for i in 0..D {
            exp.centroid[i] += ((x[i] - exp.centroid[i]) as f64 * c_rate) as f32;
        }
        let y_hat = exp.predict(x) as f64;
        let err = (y as f64) - y_hat;
        let mut norm2 = 1.0f64;
        for &xi in x.iter() {
            norm2 += (xi as f64) * (xi as f64);
        }
        let step = (self.lr * err / norm2).clamp(-1.0, 1.0);
        for i in 0..D {
            let next = (exp.w[i] as f64) + step * (x[i] as f64);
            if next.is_finite() {
                exp.w[i] = next.clamp(-8.0, 8.0) as f32;
            }
        }
        let next_b = (exp.b as f64) + step;
        if next_b.is_finite() {
            exp.b = next_b.clamp(-8.0, 8.0) as f32;
        }
    }

    fn state_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
    }
}

/// 5a. Scale-normalized online NLMS: Welford z-scores both inputs and target before
/// NLMS, matching `Graph`'s `OnlineScaler` preprocessing for fair unscaled comparisons.
#[derive(Copy, Clone, Debug)]
pub struct StdNlmsBaseline {
    scaler: OnlineScaler,
    inner: FixedNlmsBaseline,
}

impl StdNlmsBaseline {
    pub const fn new(lr: f64) -> Self {
        Self {
            scaler: OnlineScaler::new(),
            inner: FixedNlmsBaseline::new(lr),
        }
    }
}

impl Default for StdNlmsBaseline {
    fn default() -> Self {
        Self::new(0.25)
    }
}

impl Predictor for StdNlmsBaseline {
    fn name(&self) -> &'static str {
        "std-nlms"
    }

    fn predict(&self, x: &[f32; D]) -> f32 {
        let xn = self.scaler.normalize_x(x);
        self.scaler.unscale_y(self.inner.predict(&xn))
    }

    fn update(&mut self, x: &[f32; D], y: f32) {
        if !is_finite_sample(x, y) {
            return;
        }
        let xn = self.scaler.normalize_x(x);
        let yn = self.scaler.normalize_y(y);
        self.inner.update(&xn, yn);
        self.scaler.observe(x, y);
    }

    fn state_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
    }
}

/// 5b. Scale-normalized error-triggered reset NLMS (stronger adaptive linear baseline).
#[derive(Copy, Clone, Debug)]
pub struct StdResetNlmsBaseline {
    scaler: OnlineScaler,
    inner: ResetNlmsBaseline,
}

impl StdResetNlmsBaseline {
    pub const fn new(lr: f64) -> Self {
        Self {
            scaler: OnlineScaler::new(),
            inner: ResetNlmsBaseline::new(lr),
        }
    }
}

impl Default for StdResetNlmsBaseline {
    fn default() -> Self {
        Self::new(0.35)
    }
}

impl Predictor for StdResetNlmsBaseline {
    fn name(&self) -> &'static str {
        "std-reset-nlms"
    }

    fn predict(&self, x: &[f32; D]) -> f32 {
        let xn = self.scaler.normalize_x(x);
        self.scaler.unscale_y(self.inner.predict(&xn))
    }

    fn update(&mut self, x: &[f32; D], y: f32) {
        if !is_finite_sample(x, y) {
            return;
        }
        let xn = self.scaler.normalize_x(x);
        let yn = self.scaler.normalize_y(y);
        self.inner.update(&xn, yn);
        self.scaler.observe(x, y);
    }

    fn state_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
    }
}
