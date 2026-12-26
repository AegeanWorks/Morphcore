//! Comparison baselines sharing the `Predictor` trait:
//! 1. `NoOpMeanBaseline` (online running mean sanity floor)
//! 2. `FixedNlmsBaseline` (static online normalized LMS)
//! 3. `ResetNlmsBaseline` (error-triggered reset / sliding-window NLMS)
//! 4. `FlatMoeBaseline` (fair same-capacity flat Mixture-of-Linear-Experts ablation)
//! 5. `StdNlmsBaseline` / `StdResetNlmsBaseline` (scale-normalized NLMS for unscaled telemetry)
//! 6. `PersistenceBaseline` (lag-series floor: predicts `y_{t-1}`)
//! 7. `OnlineRlsBaseline` (scale-normalized ridge RLS linear baseline)
//! 8. `OnlineMlpBaseline` (tiny scale-normalized online MLP baseline)

use crate::prng::SplitMix64;
use crate::scaler::OnlineScaler;
use crate::{is_finite_sample, Predictor, D, MAX_NODES, MAX_RAW_IN};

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

/// 6. Persistence baseline for 1-step lag-feature series: predicts `x[0]` (`y_{t-1}`).
#[derive(Copy, Clone, Debug, Default)]
pub struct PersistenceBaseline;

impl Predictor for PersistenceBaseline {
    fn name(&self) -> &'static str {
        "persistence"
    }

    fn predict(&self, x: &[f32; D]) -> f32 {
        x[0]
    }

    fn update(&mut self, _x: &[f32; D], _y: f32) {}

    fn state_bytes(&self) -> usize {
        0
    }
}

/// 7. Scale-normalized online Recursive Least Squares (ridge RLS, `lam = 1.0`,
/// prior `P0 = I`). Uses the same Welford z-scoring as `Graph`/`StdNlmsBaseline`
/// and clips the normalized residual to `[-8, 8]` for robustness to cold-start
/// scale priors on unscaled real targets.
#[derive(Copy, Clone, Debug)]
pub struct OnlineRlsBaseline {
    scaler: OnlineScaler,
    w: [f64; D + 1],
    p: [[f64; D + 1]; D + 1],
    lam: f64,
    p0: f64,
}

impl OnlineRlsBaseline {
    pub fn new(lam: f64, p0: f64) -> Self {
        let mut p = [[0.0f64; D + 1]; D + 1];
        for i in 0..(D + 1) {
            p[i][i] = p0;
        }
        Self {
            scaler: OnlineScaler::new(),
            w: [0.0; D + 1],
            p,
            lam,
            p0,
        }
    }

    #[inline]
    fn dot_phi(&self, xn: &[f32; D]) -> f64 {
        let mut acc = self.w[D];
        for i in 0..D {
            acc += self.w[i] * (xn[i] as f64);
        }
        acc
    }

    fn reset_cov(&mut self) {
        self.p = [[0.0f64; D + 1]; D + 1];
        for i in 0..(D + 1) {
            self.p[i][i] = self.p0;
        }
    }
}

impl Default for OnlineRlsBaseline {
    fn default() -> Self {
        Self::new(1.0, 1.0)
    }
}

impl Predictor for OnlineRlsBaseline {
    fn name(&self) -> &'static str {
        "online-rls"
    }

    fn predict(&self, x: &[f32; D]) -> f32 {
        let xn = self.scaler.normalize_x(x);
        self.scaler.unscale_y(self.dot_phi(&xn) as f32)
    }

    fn update(&mut self, x: &[f32; D], y: f32) {
        if !is_finite_sample(x, y) {
            return;
        }
        let xn = self.scaler.normalize_x(x);
        let yn = self.scaler.normalize_y(y) as f64;
        let mut phi = [0.0f64; D + 1];
        for i in 0..D {
            phi[i] = xn[i] as f64;
        }
        phi[D] = 1.0;
        let pred = self.dot_phi(&xn);
        let e = (yn - pred).clamp(-8.0, 8.0);
        let mut pp = [0.0f64; D + 1];
        for i in 0..=D {
            let mut s = 0.0;
            for j in 0..=D {
                s += self.p[i][j] * phi[j];
            }
            pp[i] = s;
        }
        let mut denom = self.lam;
        for i in 0..=D {
            denom += phi[i] * pp[i];
        }
        if !denom.is_finite() || denom <= 1e-12 {
            self.reset_cov();
        } else {
            let inv = 1.0 / denom;
            let step = e * inv;
            for i in 0..=D {
                self.w[i] += pp[i] * step;
            }
            let inv_lam = 1.0 / self.lam;
            for i in 0..=D {
                for j in 0..=D {
                    self.p[i][j] = (self.p[i][j] - pp[i] * pp[j] * inv) * inv_lam;
                }
            }
            let mut ok = true;
            for i in 0..=D {
                for j in (i + 1)..=D {
                    let s = 0.5 * (self.p[i][j] + self.p[j][i]);
                    self.p[i][j] = s;
                    self.p[j][i] = s;
                }
                if !self.p[i][i].is_finite() || self.p[i][i] > 1e6 || self.p[i][i] < -1e-9 {
                    ok = false;
                }
            }
            if !ok {
                self.reset_cov();
            }
            if self.w.iter().any(|v| !v.is_finite()) {
                self.w = [0.0; D + 1];
                self.reset_cov();
            }
        }
        self.scaler.observe(x, y);
    }

    fn state_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
    }
}

/// Hidden width of the tiny online MLP baseline.
pub const MLP_HIDDEN: usize = 16;

/// 8. Tiny online MLP baseline (`D -> 16 tanh -> 1`) trained with normalized SGD
/// on Welford-scaled inputs/targets (residual clipped to `[-3, 3]`, lr = 0.02).
#[derive(Copy, Clone, Debug)]
pub struct OnlineMlpBaseline {
    scaler: OnlineScaler,
    w1: [[f32; D]; MLP_HIDDEN],
    b1: [f32; MLP_HIDDEN],
    w2: [f32; MLP_HIDDEN],
    b2: f32,
    lr: f32,
}

impl OnlineMlpBaseline {
    pub fn new(seed: u64, lr: f32) -> Self {
        let mut rng = SplitMix64::new(seed);
        let s1 = 1.0 / (D as f32).sqrt();
        let s2 = 1.0 / (MLP_HIDDEN as f32).sqrt();
        let mut w1 = [[0.0f32; D]; MLP_HIDDEN];
        for row in w1.iter_mut() {
            for v in row.iter_mut() {
                *v = rng.next_normal(s1);
            }
        }
        let mut w2 = [0.0f32; MLP_HIDDEN];
        for v in w2.iter_mut() {
            *v = rng.next_normal(s2);
        }
        Self {
            scaler: OnlineScaler::new(),
            w1,
            b1: [0.0; MLP_HIDDEN],
            w2,
            b2: 0.0,
            lr,
        }
    }

    #[inline]
    fn forward(&self, xn: &[f32; D]) -> ([f32; MLP_HIDDEN], f32) {
        let mut h = [0.0f32; MLP_HIDDEN];
        for k in 0..MLP_HIDDEN {
            let mut acc = self.b1[k];
            for i in 0..D {
                acc += self.w1[k][i] * xn[i];
            }
            h[k] = acc.tanh();
        }
        let mut y = self.b2;
        for k in 0..MLP_HIDDEN {
            y += self.w2[k] * h[k];
        }
        (h, y)
    }
}

impl Default for OnlineMlpBaseline {
    fn default() -> Self {
        Self::new(0xBEEF, 0.02)
    }
}

impl Predictor for OnlineMlpBaseline {
    fn name(&self) -> &'static str {
        "online-mlp"
    }

    fn predict(&self, x: &[f32; D]) -> f32 {
        let xn = self.scaler.normalize_x(x);
        let (_, y_norm) = self.forward(&xn);
        self.scaler.unscale_y(y_norm)
    }

    fn update(&mut self, x: &[f32; D], y: f32) {
        if !is_finite_sample(x, y) {
            return;
        }
        let xn = self.scaler.normalize_x(x);
        let yn = self.scaler.normalize_y(y);
        let (h, y_norm) = self.forward(&xn);
        let e = (yn - y_norm).clamp(-3.0, 3.0);
        for k in 0..MLP_HIDDEN {
            let g = e * self.w2[k] * (1.0 - h[k] * h[k]);
            self.w2[k] += self.lr * e * h[k];
            self.b1[k] += self.lr * g;
            for i in 0..D {
                self.w1[k][i] += self.lr * g * xn[i];
            }
        }
        self.b2 += self.lr * e;
        self.scaler.observe(x, y);
    }

    fn state_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
    }
}

/// 9. Scale-normalized NLMS for wide raw inputs (`raw_dim` in `1..=MAX_RAW_IN`).
/// Mirrors `StdNlmsBaseline` (Welford z-scoring of inputs & target, lr 0.25) for
/// apples-to-apples comparison against the opt-in wide raw encoder.
#[derive(Copy, Clone, Debug)]
pub struct WideStdNlmsBaseline {
    dim: usize,
    mu: [f64; MAX_RAW_IN],
    m2: [f64; MAX_RAW_IN],
    mu_y: f64,
    m2_y: f64,
    count: u64,
    w: [f64; MAX_RAW_IN],
    b: f64,
    lr: f64,
}

impl WideStdNlmsBaseline {
    pub fn new(dim: usize, lr: f64) -> Self {
        Self {
            dim: dim.clamp(1, MAX_RAW_IN),
            mu: [0.0; MAX_RAW_IN],
            m2: [0.0; MAX_RAW_IN],
            mu_y: 0.0,
            m2_y: 0.0,
            count: 0,
            w: [0.0; MAX_RAW_IN],
            b: 0.0,
            lr,
        }
    }

    #[inline]
    fn std_x(&self, i: usize) -> f64 {
        let var = ((self.m2[i] + 1.0) / ((self.count + 2) as f64)).max(0.0);
        var.sqrt().max(1e-6)
    }

    #[inline]
    fn std_y(&self) -> f64 {
        let var = ((self.m2_y + 1.0) / ((self.count + 2) as f64)).max(0.0);
        var.sqrt().max(1e-6)
    }

    #[inline]
    fn normalize_x(&self, x: &[f32]) -> [f32; MAX_RAW_IN] {
        let mut out = [0.0f32; MAX_RAW_IN];
        for i in 0..self.dim {
            if x[i].is_finite() {
                let z = ((x[i] as f64) - self.mu[i]) / self.std_x(i);
                out[i] = (z as f32).clamp(-crate::B_CLAMP, crate::B_CLAMP);
            }
        }
        out
    }

    pub fn predict_wide(&self, x: &[f32]) -> f32 {
        let xn = self.normalize_x(x);
        let mut acc = self.b;
        for i in 0..self.dim {
            acc += self.w[i] * (xn[i] as f64);
        }
        (acc * self.std_y() + self.mu_y) as f32
    }

    pub fn update_wide(&mut self, x: &[f32], y: f32) {
        if !y.is_finite() || x.len() < self.dim || !x[..self.dim].iter().all(|v| v.is_finite()) {
            return;
        }
        let xn = self.normalize_x(x);
        let yn = (((y as f64) - self.mu_y) / self.std_y()) as f64;
        let mut y_hat = self.b;
        for i in 0..self.dim {
            y_hat += self.w[i] * (xn[i] as f64);
        }
        let e = yn - y_hat;
        let mut norm2 = 1.0f64;
        for i in 0..self.dim {
            norm2 += (xn[i] as f64) * (xn[i] as f64);
        }
        let step = (self.lr * e / norm2).clamp(-1.0, 1.0);
        for i in 0..self.dim {
            self.w[i] += step * (xn[i] as f64);
            if !self.w[i].is_finite() {
                self.w[i] = 0.0;
            }
        }
        self.b = (self.b + step).clamp(-8.0, 8.0);
        self.observe(x, y);
    }

    fn observe(&mut self, x: &[f32], y: f32) {
        self.count += 1;
        let inv = 1.0 / (self.count as f64);
        for i in 0..self.dim {
            let xi = x[i] as f64;
            let dl = xi - self.mu[i];
            self.mu[i] += dl * inv;
            self.m2[i] = (self.m2[i] + dl * (xi - self.mu[i])).max(0.0);
        }
        let yf = y as f64;
        let dy = yf - self.mu_y;
        self.mu_y += dy * inv;
        self.m2_y = (self.m2_y + dy * (yf - self.mu_y)).max(0.0);
    }

    pub fn state_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
    }
}

/// 10. Scale-normalized ridge RLS for wide raw inputs (`raw_dim` in `1..=MAX_RAW_IN`),
/// matching `OnlineRlsBaseline` (lam=1, P0=I, normalized residual clipped to +-8).
#[derive(Clone, Debug)]
pub struct WideOnlineRlsBaseline {
    dim: usize,
    mu: [f64; MAX_RAW_IN],
    m2: [f64; MAX_RAW_IN],
    mu_y: f64,
    m2_y: f64,
    count: u64,
    w: [f64; MAX_RAW_IN + 1],
    p: Box<[[f64; MAX_RAW_IN + 1]; MAX_RAW_IN + 1]>,
    lam: f64,
}

impl WideOnlineRlsBaseline {
    pub fn new(dim: usize, lam: f64, p0: f64) -> Self {
        let mut p = Box::new([[0.0f64; MAX_RAW_IN + 1]; MAX_RAW_IN + 1]);
        for i in 0..(MAX_RAW_IN + 1) {
            p[i][i] = p0;
        }
        Self {
            dim: dim.clamp(1, MAX_RAW_IN),
            mu: [0.0; MAX_RAW_IN],
            m2: [0.0; MAX_RAW_IN],
            mu_y: 0.0,
            m2_y: 0.0,
            count: 0,
            w: [0.0; MAX_RAW_IN + 1],
            p,
            lam,
        }
    }

    #[inline]
    fn std_x(&self, i: usize) -> f64 {
        let var = ((self.m2[i] + 1.0) / ((self.count + 2) as f64)).max(0.0);
        var.sqrt().max(1e-6)
    }

    #[inline]
    fn std_y(&self) -> f64 {
        let var = ((self.m2_y + 1.0) / ((self.count + 2) as f64)).max(0.0);
        var.sqrt().max(1e-6)
    }

    #[inline]
    fn phi(&self, x: &[f32]) -> [f64; MAX_RAW_IN + 1] {
        let mut phi = [0.0f64; MAX_RAW_IN + 1];
        for i in 0..self.dim {
            if x[i].is_finite() {
                let z = ((x[i] as f64) - self.mu[i]) / self.std_x(i);
                phi[i] = z.clamp(-(crate::B_CLAMP as f64), crate::B_CLAMP as f64);
            }
        }
        phi[self.dim] = 1.0;
        phi
    }

    pub fn predict_wide(&self, x: &[f32]) -> f32 {
        let phi = self.phi(x);
        let mut acc = 0.0f64;
        for i in 0..=self.dim {
            acc += self.w[i] * phi[i];
        }
        (acc * self.std_y() + self.mu_y) as f32
    }

    pub fn update_wide(&mut self, x: &[f32], y: f32) {
        if !y.is_finite() || x.len() < self.dim || !x[..self.dim].iter().all(|v| v.is_finite()) {
            return;
        }
        let phi = self.phi(x);
        let yn = ((y as f64) - self.mu_y) / self.std_y();
        let mut y_hat = 0.0f64;
        for i in 0..=self.dim {
            y_hat += self.w[i] * phi[i];
        }
        let e = (yn - y_hat).clamp(-8.0, 8.0);
        let mut px = [0.0f64; MAX_RAW_IN + 1];
        for i in 0..=self.dim {
            let mut s = 0.0f64;
            for j in 0..=self.dim {
                s += self.p[i][j] * phi[j];
            }
            px[i] = s;
        }
        let mut denom = self.lam;
        for i in 0..=self.dim {
            denom += phi[i] * px[i];
        }
        if denom.is_finite() && denom.abs() > 1e-12 {
            let inv = 1.0 / denom;
            for i in 0..=self.dim {
                let k_i = px[i] * inv;
                let w_next = self.w[i] + k_i * e;
                if w_next.is_finite() {
                    self.w[i] = w_next.clamp(-8.0, 8.0);
                }
                for j in 0..=self.dim {
                    let p_next = (self.p[i][j] - k_i * px[j]) / self.lam;
                    if p_next.is_finite() {
                        self.p[i][j] = p_next.clamp(-1e6, 1e6);
                    }
                }
            }
        }
        self.observe(x, y);
    }

    fn observe(&mut self, x: &[f32], y: f32) {
        self.count += 1;
        let inv = 1.0 / (self.count as f64);
        for i in 0..self.dim {
            let xi = x[i] as f64;
            let dl = xi - self.mu[i];
            self.mu[i] += dl * inv;
            self.m2[i] = (self.m2[i] + dl * (xi - self.mu[i])).max(0.0);
        }
        let yf = y as f64;
        let dy = yf - self.mu_y;
        self.mu_y += dy * inv;
        self.m2_y = (self.m2_y + dy * (yf - self.mu_y)).max(0.0);
    }

    pub fn state_bytes(&self) -> usize {
        core::mem::size_of::<Self>() + core::mem::size_of::<[[f64; MAX_RAW_IN + 1]; MAX_RAW_IN + 1]>()
    }
}
