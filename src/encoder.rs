//! Opt-in learned temporal-window encoder for raw univariate streams (M4/P21).
//!
//! The default [`Graph`] takes `D = 8` hand-fed inputs; the existing `stream --lags K`
//! path feeds hand-built lag windows straight in. This module adds a *learned* perception
//! front-end that lives outside `Graph` (the default graph, its `21,288 B` state and the
//! `MCRP0010` snapshot are untouched):
//!
//! * **Learned projection (`WindowEncoder::forecast_z`)**: an incremental ridge/RLS filter
//!   over the full `W`-lag window of z-scored raw values (`f64`, forgetting `λ = 0.995`,
//!   covariance cap `1000`, weights clamped `±8`) trains online against the next raw value.
//!   It replaces hand-picked lag selection with a learned linear projection of the window
//!   (a dense AR(`W`) filter) — the "learned projection" part of the embedding.
//! * **Pooling (`WindowEncoder::slots`)**: the `D = 8` embedding slots are the learned
//!   forecast plus pooled window descriptors: recent z-level, window mean, window
//!   mean-abs-first-difference (volatility), window slope (recent half minus older half),
//!   fast/slow EWMA of z, and the EWMA momentum (fast − slow).
//! * **Residual composition (`EncoderGraph`)**: the learned base forecast
//!   `base = forecast_z * std + mu` is combined with the graph's residual prediction
//!   `y_hat = base + w_res * graph.step(slots, y - base)`, where `w_res` is an online
//!   Hedge weight between "no correction" (error 0) and the graph residual expert on
//!   z-normalised errors (`ENC_HEDGE_ETA`, `ENC_HEDGE_INIT`, `ENC_HEDGE_WARMUP` ticks of
//!   graph warmup before the weight moves, clamped `[0, ENC_HEDGE_MAX]`).
//!
//! `WindowEncoder` is `O(W²)` per tick (the RLS covariance update; `W <= 32`); the
//! projection itself is `O(W)`. Cost is measured and recorded in `docs/MEASUREMENTS.md`.
//! Disabled (`--encoder` absent) the default path pays zero.

use std::time::Instant;

use crate::graph::Graph;
use crate::prng::SplitMix64;
use crate::{Predictor, D, MAX_RAW_IN};

/// Default temporal window length (lags) for the window encoder.
pub const ENC_WINDOW_DEFAULT: usize = 16;
/// Smallest accepted window length.
pub const ENC_WINDOW_MIN: usize = 2;
/// Largest accepted window length (`MAX_RAW_IN` wide-raw ceiling).
pub const ENC_WINDOW_MAX: usize = 32;
/// RLS forgetting factor for the learned window projection (`0 < λ <= 1`).
pub const ENC_RLS_LAMBDA: f64 = 0.995;
/// Covariance diagonal cap for the learned projection (`P[i][i] <= cap`).
pub const ENC_RLS_P_CAP: f64 = 1000.0;
/// Clamp on the learned projection weights and bias.
pub const ENC_RLS_W_MAX: f64 = 8.0;
/// Exponential-gradient rate of the residual Hedge weight.
pub const ENC_HEDGE_ETA: f64 = 0.05;
/// Initial residual Hedge weight (0 = base forecast only, 1 = graph residual only).
pub const ENC_HEDGE_INIT: f64 = 0.1;
/// Upper clamp on the residual Hedge weight.
pub const ENC_HEDGE_MAX: f64 = 0.98;
/// Ticks of graph warmup before the residual Hedge weight starts moving.
pub const ENC_HEDGE_WARMUP: u64 = 100;
/// Clamp on z-scored window values.
pub const ENC_Z_CLAMP: f64 = 6.0;
/// Fast EWMA smoothing factor (slot 5).
pub const ENC_FAST_ALPHA: f64 = 0.5;
/// Slow EWMA smoothing factor (slot 6).
pub const ENC_SLOW_ALPHA: f64 = 0.1;

/// Opt-in learned temporal-window encoder: turns a raw univariate stream into `D = 8`
/// embedding slots (learned forecast projection + pooled window descriptors).
#[derive(Clone, Debug)]
pub struct WindowEncoder {
    /// Window length `W` (number of lags).
    w: usize,
    /// Running mean of raw values (Welford).
    mu: f64,
    /// Running sum of squared deviations (Welford).
    m2: f64,
    /// Number of values observed.
    n: u64,
    /// Z-scored window: `win[0]` = newest observed value, `win[i]` = `i + 1` lags back.
    win: [f32; ENC_WINDOW_MAX],
    /// Learned projection weights: `f[0]` bias, `f[i + 1]` weight of `win[i]`.
    f: [f64; ENC_WINDOW_MAX + 1],
    /// RLS covariance matrix (symmetric, `(W + 1) x (W + 1)` used).
    p: [[f64; ENC_WINDOW_MAX + 1]; ENC_WINDOW_MAX + 1],
    /// Precomputed `1 / ENC_RLS_LAMBDA`.
    inv_lam: f64,
    /// Fast EWMA of z (`ENC_FAST_ALPHA`).
    ewma_fast: f64,
    /// Slow EWMA of z (`ENC_SLOW_ALPHA`).
    ewma_slow: f64,
}

impl WindowEncoder {
    /// Create an encoder with window length `window` (clamped to
    /// `[ENC_WINDOW_MIN, ENC_WINDOW_MAX]`). The projection initialises to persistence
    /// (`f[1] = 0.9` on the newest lag) with identity covariance.
    pub fn new(window: usize) -> Self {
        let w = window.clamp(ENC_WINDOW_MIN, ENC_WINDOW_MAX);
        let mut f = [0.0f64; ENC_WINDOW_MAX + 1];
        f[1] = 0.9;
        let mut p = [[0.0f64; ENC_WINDOW_MAX + 1]; ENC_WINDOW_MAX + 1];
        for i in 0..=w {
            p[i][i] = 1.0;
        }
        Self {
            w,
            mu: 0.0,
            m2: 0.0,
            n: 0,
            win: [0.0; ENC_WINDOW_MAX],
            f,
            p,
            inv_lam: 1.0 / ENC_RLS_LAMBDA,
            ewma_fast: 0.0,
            ewma_slow: 0.0,
        }
    }

    /// Window length `W`.
    pub fn window(&self) -> usize {
        self.w
    }

    /// Number of values observed.
    pub fn count(&self) -> u64 {
        self.n
    }

    /// Running mean of observed raw values (0.0 before any value).
    pub fn mean(&self) -> f32 {
        self.mu as f32
    }

    /// Running standard deviation of the raw stream (Welford prior-smoothed).
    #[inline]
    pub fn std(&self) -> f64 {
        ((self.m2 + 1.0) / (self.n as f64 + 2.0)).sqrt().max(1e-6)
    }

    /// Learned projection output in z-space: `f · [1, win]`.
    #[inline]
    pub fn forecast_z(&self) -> f64 {
        let filled = (self.n as usize).min(self.w);
        let mut acc = self.f[0];
        for i in 0..filled {
            acc += self.f[i + 1] * (self.win[i] as f64);
        }
        acc
    }

    /// Learned base forecast in raw units (`forecast_z * std + mu`).
    #[inline]
    pub fn base_prediction(&self) -> f32 {
        let y = self.forecast_z() * self.std() + self.mu;
        if y.is_finite() {
            y as f32
        } else {
            0.0
        }
    }

    /// Current `D = 8` embedding slots:
    /// `[learned forecast, recent z, window mean, window volatility, window slope,
    ///   EWMA fast, EWMA slow, EWMA momentum]`.
    pub fn slots(&self) -> [f32; D] {
        let filled = (self.n as usize).min(self.w);
        let mut s = [0.0f32; D];
        s[0] = self.forecast_z() as f32;
        s[1] = self.win[0];
        let m = filled.max(1) as f64;
        let mut mean = 0.0f64;
        for i in 0..filled {
            mean += self.win[i] as f64;
        }
        s[2] = (mean / m) as f32;
        let mut vol = 0.0f64;
        if filled >= 2 {
            for i in 0..filled - 1 {
                vol += (self.win[i] - self.win[i + 1]).abs() as f64;
            }
            vol /= (filled - 1) as f64;
        }
        s[3] = vol as f32;
        let half = (filled / 2).clamp(1, filled.max(1));
        let older_n = filled.saturating_sub(half).max(1);
        let mut newer = 0.0f64;
        let mut older = 0.0f64;
        for i in 0..half {
            newer += self.win[i] as f64;
        }
        for i in half..filled {
            older += self.win[i] as f64;
        }
        s[4] = ((newer / half as f64) - (older / older_n as f64)) as f32;
        s[5] = self.ewma_fast as f32;
        s[6] = self.ewma_slow as f32;
        s[7] = (self.ewma_fast - self.ewma_slow) as f32;
        s
    }

    /// Observe the next raw value `v`: train the learned projection by one RLS step on
    /// the previous window, shift the window, and update the pooled EWMA descriptors.
    /// Non-finite values are ignored. `O(W²)` worst case (covariance update).
    pub fn observe(&mut self, v: f32) {
        if !v.is_finite() {
            return;
        }
        self.n += 1;
        let inv = 1.0 / (self.n as f64);
        let d = v as f64 - self.mu;
        self.mu += d * inv;
        let d2 = v as f64 - self.mu;
        self.m2 = (self.m2 + d * d2).max(0.0);
        let z = ((v as f64 - self.mu) / self.std()).clamp(-ENC_Z_CLAMP, ENC_Z_CLAMP);

        let avail = ((self.n as usize) - 1).min(self.w);
        let dim = avail + 1;
        let mut phi = [0.0f64; ENC_WINDOW_MAX + 1];
        phi[0] = 1.0;
        for i in 0..avail {
            phi[i + 1] = self.win[i] as f64;
        }
        let mut pred = 0.0f64;
        for i in 0..dim {
            pred += self.f[i] * phi[i];
        }
        let err = z - pred;
        let mut pphi = [0.0f64; ENC_WINDOW_MAX + 1];
        for i in 0..dim {
            let row = &self.p[i];
            let mut acc = 0.0;
            for j in 0..dim {
                acc += row[j] * phi[j];
            }
            pphi[i] = acc;
        }
        let mut denom = 1.0 / self.inv_lam;
        for i in 0..dim {
            denom += phi[i] * pphi[i];
        }
        if denom.is_finite() && denom > 1e-12 {
            let invd = 1.0 / denom;
            let mut k = [0.0f64; ENC_WINDOW_MAX + 1];
            for i in 0..dim {
                k[i] = pphi[i] * invd;
            }
            for i in 0..dim {
                let wn = self.f[i] + k[i] * err;
                if wn.is_finite() {
                    self.f[i] = wn.clamp(-ENC_RLS_W_MAX, ENC_RLS_W_MAX);
                }
            }
            // Symmetric lower-triangle P update: P <- (P - k pphi^T) / lambda.
            for i in 0..dim {
                let ki = k[i];
                for j in 0..=i {
                    let pn = (self.p[i][j] - ki * pphi[j]) * self.inv_lam;
                    if pn.is_finite() {
                        self.p[i][j] = pn.clamp(-1e6, 1e6);
                        self.p[j][i] = self.p[i][j];
                    }
                }
            }
            let mut mx = 0.0f64;
            for i in 0..dim {
                mx = mx.max(self.p[i][i]);
            }
            if mx > ENC_RLS_P_CAP {
                let sc = ENC_RLS_P_CAP / mx;
                for i in 0..dim {
                    for j in 0..dim {
                        self.p[i][j] *= sc;
                    }
                }
            }
        }
        for i in (1..self.w).rev() {
            self.win[i] = self.win[i - 1];
        }
        self.win[0] = z as f32;
        self.ewma_fast = ENC_FAST_ALPHA * z + (1.0 - ENC_FAST_ALPHA) * self.ewma_fast;
        self.ewma_slow = ENC_SLOW_ALPHA * z + (1.0 - ENC_SLOW_ALPHA) * self.ewma_slow;
    }

    /// Companion-state size in bytes (documented state budget: opt-in, not in `Graph`).
    pub fn state_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
    }
}

/// Recurrent-free [`Graph`] + [`WindowEncoder`] for raw univariate streams: the graph
/// consumes the encoder's embedding slots and learns a residual correction on top of the
/// encoder's learned base forecast, mixed with an online Hedge weight `w_res`.
#[derive(Clone, Debug)]
pub struct EncoderGraph {
    pub graph: Graph,
    pub enc: WindowEncoder,
    /// Online Hedge weight on the graph residual correction (0 = base forecast only).
    pub w_res: f64,
    /// Values processed so far (drives the Hedge warmup).
    pub ticks: u64,
}

impl EncoderGraph {
    /// Build a default scalar `Graph` (seed) with a window encoder of length `window`.
    pub fn new(seed: u64, window: usize) -> Self {
        Self {
            graph: Graph::new(seed),
            enc: WindowEncoder::new(window),
            w_res: ENC_HEDGE_INIT,
            ticks: 0,
        }
    }

    /// Wrap an existing graph with a fresh window encoder.
    pub fn with_graph(graph: Graph, window: usize) -> Self {
        Self {
            graph,
            enc: WindowEncoder::new(window),
            w_res: ENC_HEDGE_INIT,
            ticks: 0,
        }
    }

    /// Pre-observation prediction for the next raw value (base + hedged graph residual).
    pub fn predict_next(&mut self) -> f32 {
        let slots = self.enc.slots();
        let base = self.enc.base_prediction() as f64;
        let resid_pred = self.graph.predict(&slots) as f64;
        let y = base + self.w_res * resid_pred;
        if y.is_finite() {
            y as f32
        } else {
            base as f32
        }
    }

    /// Advance one raw stream value: predict it from the current window, update the
    /// residual Hedge weight (after `ENC_HEDGE_WARMUP` ticks), train the graph on the
    /// residual `y - base` using the encoder slots, and finally train the encoder
    /// projection on `y`. Returns the pre-observation prediction.
    pub fn step_value(&mut self, y: f32) -> f32 {
        let slots = self.enc.slots();
        let std = self.enc.std();
        let base = self.enc.base_prediction() as f64;
        let resid = (y as f64) - base;
        let resid_pred = self.graph.step(&slots, resid as f32) as f64;
        let mut y_hat = base + self.w_res * resid_pred;
        if !y_hat.is_finite() {
            y_hat = base;
        }
        self.ticks = self.ticks.saturating_add(1);
        if y.is_finite() && resid.is_finite() && resid_pred.is_finite() {
            if self.ticks > ENC_HEDGE_WARMUP {
                let e0 = resid / std;
                let e1 = (resid - resid_pred) / std;
                let diff = (e1 * e1 - e0 * e0).clamp(-1e4, 1e4);
                let next = self.w_res * (-ENC_HEDGE_ETA * diff).clamp(-2.0, 2.0).exp();
                if next.is_finite() {
                    self.w_res = next.clamp(0.0, ENC_HEDGE_MAX);
                }
            }
            self.enc.observe(y);
        }
        y_hat as f32
    }

    /// Companion + graph state in bytes.
    pub fn state_bytes(&self) -> usize {
        self.graph.state_bytes() + self.enc.state_bytes() + core::mem::size_of::<f64>()
    }
}

// ---------------------------------------------------------------------------
// Raw-window benchmark suite (`morphcore encoder`)
// ---------------------------------------------------------------------------

/// Result for one raw-window task: hand-lag baselines vs the learned window encoder.
#[derive(Clone, Debug)]
pub struct EncoderTaskReport {
    pub name: &'static str,
    /// Window length `W` (lags passed to both the wide encoder and the window encoder).
    pub window: usize,
    /// Scored rows (after the 20% burn-in).
    pub rows: usize,
    /// Default graph on 8 hand-built lag features (the hand-lag baseline).
    pub hand8_mse: f64,
    /// Wide raw encoder (`Graph::new_raw`) on `W` hand-built lag features.
    pub wide_mse: f64,
    /// Learned projection alone (base forecast, no graph residual).
    pub base_mse: f64,
    /// Full `EncoderGraph` (base + hedged graph residual on the embedding slots).
    pub enc_mse: f64,
    /// Final residual Hedge weight.
    pub w_res: f64,
}

impl EncoderTaskReport {
    /// `enc_mse / hand8_mse` (< 1 = encoder beats the hand-lag baseline).
    pub fn ratio_hand8(&self) -> f64 {
        self.enc_mse / self.hand8_mse.max(1e-12)
    }
    /// `enc_mse / wide_mse` (< 1 = encoder beats the wide raw encoder on the same window).
    pub fn ratio_wide(&self) -> f64 {
        self.enc_mse / self.wide_mse.max(1e-12)
    }
    /// `base_mse / hand8_mse`.
    pub fn base_ratio_hand8(&self) -> f64 {
        self.base_mse / self.hand8_mse.max(1e-12)
    }
    /// True when the encoder beats the hand-lag 8-lag baseline.
    pub fn wins_hand8(&self) -> bool {
        self.enc_mse < self.hand8_mse
    }
    /// True when the encoder beats the wide encoder on the same `W` lags.
    pub fn wins_wide(&self) -> bool {
        self.enc_mse < self.wide_mse
    }
}

/// Full raw-window encoder suite report.
#[derive(Clone, Debug)]
pub struct EncoderSuiteReport {
    pub tasks: Vec<EncoderTaskReport>,
    /// Tasks where the encoder beat the hand-lag 8-lag baseline.
    pub wins_hand8: usize,
    /// Tasks where the encoder beat the wide raw encoder on the same window.
    pub wins_wide: usize,
    /// Wall time of the suite, microseconds.
    pub elapsed_us: u64,
    /// `WindowEncoder` companion state in bytes.
    pub companion_bytes: usize,
}

/// Training-stream seed for the suite's graph (same constant as the other suites).
pub const ENC_SUITE_SEED: u64 = 0x5EED_0001;

/// Deterministic synthetic nonlinear lag series:
/// `y_t = 1.4 * sin(0.9 y_{t-1} - 0.5 y_{t-4} + 0.45 y_{t-11} + 0.3 y_{t-15}) + N(0, 0.12)`.
fn synth_nonlinear_lag(n: usize) -> Vec<f32> {
    let mut rng = SplitMix64::new(0xA11CE);
    let mut buf = vec![0.0f32; 64];
    let mut out = Vec::with_capacity(n);
    let at = |t: usize, lag: usize, buf: &[f32], out: &[f32]| -> f32 {
        if t >= lag {
            buf[(t - lag) % buf.len()]
        } else {
            out.last().copied().unwrap_or(0.0)
        }
    };
    for t in 0..n + 100 {
        let arg = 0.9 * at(t, 1, &buf, &out)
            - 0.5 * at(t, 4, &buf, &out)
            + 0.45 * at(t, 11, &buf, &out)
            + 0.3 * at(t, 15, &buf, &out);
        let v = 1.4 * arg.sin() + rng.next_normal(0.12);
        let bi = t % buf.len();
        buf[bi] = v;
        if t >= 100 {
            out.push(v);
        }
    }
    out
}

/// Deterministic dense AR(16) series: 16 decay-weighted lag coefficients (sum |a| = 0.75)
/// plus `N(0, 0.1)` noise; lags 9..16 carry real weight so an 8-lag window is truncated.
fn synth_dense_ar16(n: usize) -> Vec<f32> {
    let mut rng = SplitMix64::new(0xBEEF);
    let mut hist = vec![0.0f32; 32];
    let mut out = Vec::with_capacity(n);
    let mut coef = [0.0f32; 16];
    let mut norm = 0.0f32;
    for (i, c) in coef.iter_mut().enumerate() {
        let v = ((i as f32 + 1.0) * 0.37).sin() * 0.55 / (i as f32 + 2.0);
        *c = if i % 2 == 1 { -v } else { v };
        norm += c.abs();
    }
    let scale = 0.75 / norm;
    for c in coef.iter_mut() {
        *c *= scale;
    }
    for t in 0..n + 200 {
        let mut y = 0.0f32;
        for i in 0..16 {
            let idx = (t + 64 - 1 - i) % 32;
            y += coef[i] * hist[idx];
        }
        y += rng.next_normal(0.1);
        let wi = t % 32;
        hist[wi] = y;
        if t >= 200 {
            out.push(y);
        }
    }
    out
}

const SUNSPOTS_CSV: &str = include_str!("../data/sunspots.csv");
const CO2_CSV: &str = include_str!("../data/co2.csv");
const NILE_CSV: &str = include_str!("../data/nile.csv");

fn sunspots_series() -> Vec<f32> {
    let mut out = Vec::new();
    for raw in SUNSPOTS_CSV.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tok = line.split(',').next().unwrap_or("").trim();
        if let Ok(v) = tok.parse::<f32>() {
            if v.is_finite() {
                out.push(v);
            }
        }
    }
    out
}

fn co2_series() -> Vec<f32> {
    let mut out = Vec::new();
    let mut last = 0.0f32;
    for raw in CO2_CSV.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tok = line.split(',').next().unwrap_or("").trim();
        if let Ok(v) = tok.parse::<f32>() {
            if v.is_finite() {
                last = v;
            }
        }
        out.push(last);
    }
    out
}

fn nile_series() -> Vec<f32> {
    let mut out = Vec::new();
    for raw in NILE_CSV.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let tok = line.split(',').nth(1).unwrap_or("").trim();
        if let Ok(v) = tok.parse::<f32>() {
            if v.is_finite() {
                out.push(v);
            }
        }
    }
    out
}

/// Prequential MSE of the default graph on hand-built 8-lag windows (zero-padded before
/// the stream warms up), scored on the last 80% of rows (`t = 1..len`).
fn hand8_prequential_mse(series: &[f32], seed: u64) -> f64 {
    let n_rows = series.len() - 1;
    let burn = n_rows / 5;
    let mut g = Graph::new(seed);
    let mut se = 0.0f64;
    let mut n = 0usize;
    for t in 1..series.len() {
        let mut x = [0.0f32; D];
        for i in 0..D.min(t) {
            x[i] = series[t - 1 - i];
        }
        let y = series[t];
        let yh = g.step(&x, y);
        if t - 1 >= burn {
            se += ((y - yh) as f64).powi(2);
            n += 1;
        }
    }
    se / (n.max(1) as f64)
}

/// Prequential MSE of the wide raw encoder (`Graph::new_raw`) on `W` hand-built lag
/// windows (zero-padded), scored on the last 80% of rows.
fn wide_prequential_mse(series: &[f32], w: usize, seed: u64) -> f64 {
    let n_rows = series.len() - 1;
    let burn = n_rows / 5;
    let mut g = Box::new(Graph::new_raw(seed, w));
    let mut se = 0.0f64;
    let mut n = 0usize;
    for t in 1..series.len() {
        let mut x = [0.0f32; MAX_RAW_IN];
        for i in 0..w {
            x[i] = if t > i { series[t - 1 - i] } else { 0.0 };
        }
        let y = series[t];
        let yh = g.predict_raw(&x[..w], w);
        if t - 1 >= burn {
            se += ((y - yh) as f64).powi(2);
            n += 1;
        }
        g.update_raw(&x[..w], w, y);
    }
    se / (n.max(1) as f64)
}

/// Evaluate one raw-window task: hand-lag 8, wide `W`, encoder base, and encoder+graph.
fn run_encoder_task(name: &'static str, series: &[f32], w: usize, seed: u64) -> EncoderTaskReport {
    let n_rows = series.len() - 1;
    let burn = n_rows / 5;
    let hand8 = hand8_prequential_mse(series, seed);
    let wide = wide_prequential_mse(series, w, seed);

    let mut eg = EncoderGraph::new(seed, w);
    // Feed the first value so the window starts with one real z-value (not scored).
    let _ = eg.step_value(series[0]);
    let mut se_base = 0.0f64;
    let mut se_enc = 0.0f64;
    let mut n = 0usize;
    for t in 1..series.len() {
        let y = series[t];
        let base = eg.enc.base_prediction() as f64;
        let yh = eg.step_value(y);
        if t - 1 >= burn {
            se_base += ((y as f64) - base).powi(2);
            se_enc += ((y - yh) as f64).powi(2);
            n += 1;
        }
    }
    EncoderTaskReport {
        name,
        window: w,
        rows: n,
        hand8_mse: hand8,
        wide_mse: wide,
        base_mse: se_base / (n.max(1) as f64),
        enc_mse: se_enc / (n.max(1) as f64),
        w_res: eg.w_res,
    }
}

/// Run the raw-window encoder benchmark suite: a deterministic synthetic nonlinear lag
/// series, a dense AR(16) series, and three real univariate datasets (sunspots, CO2,
/// Nile) through `EncoderGraph`, compared against the hand-lag 8-lag default graph and
/// the wide raw encoder on the same window.
pub fn run_encoder_suite(seed: u64) -> EncoderSuiteReport {
    let t0 = Instant::now();
    let nonlinear = synth_nonlinear_lag(1500);
    let dense = synth_dense_ar16(1500);
    let sunspots = sunspots_series();
    let co2 = co2_series();
    let nile = nile_series();

    let tasks = vec![
        run_encoder_task("1-synth-nonlinear-lag", &nonlinear, 16, seed),
        run_encoder_task("2-synth-dense-ar16", &dense, 16, seed),
        run_encoder_task("3-sunspots-window16", &sunspots, 16, seed),
        run_encoder_task("4-co2-window16", &co2, 16, seed),
        run_encoder_task("5-nile-window12", &nile, 12, seed),
    ];
    let wins_hand8 = tasks.iter().filter(|t| t.wins_hand8()).count();
    let wins_wide = tasks.iter().filter(|t| t.wins_wide()).count();
    let companion_bytes = WindowEncoder::new(ENC_WINDOW_DEFAULT).state_bytes();
    EncoderSuiteReport {
        tasks,
        wins_hand8,
        wins_wide,
        elapsed_us: t0.elapsed().as_micros() as u64,
        companion_bytes,
    }
}
