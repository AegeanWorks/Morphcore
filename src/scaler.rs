//! Online Welford/EMA input & target standardization (M2 contract).
//! Keeps all internal graph inputs/targets in bounded normalized space
//! while returning unscaled predictions.

use crate::{B_CLAMP, D};

#[derive(Copy, Clone, Debug, PartialEq)]
#[repr(C)]
pub struct OnlineScaler {
    pub mu_x: [f64; D],
    pub m2_x: [f64; D],
    pub mu_y: f64,
    pub m2_y: f64,
    pub count: u64,
}

impl OnlineScaler {
    pub const fn new() -> Self {
        Self {
            mu_x: [0.0; D],
            m2_x: [0.0; D],
            mu_y: 0.0,
            m2_y: 0.0,
            count: 0,
        }
    }

    #[inline]
    pub fn std_x(&self, i: usize) -> f64 {
        if self.count < 2 {
            1.0
        } else {
            let var = (self.m2_x[i] / ((self.count - 1) as f64)).max(0.0);
            var.sqrt().max(1e-6)
        }
    }

    #[inline]
    pub fn std_y(&self) -> f64 {
        if self.count < 2 {
            1.0
        } else {
            let var = (self.m2_y / ((self.count - 1) as f64)).max(0.0);
            var.sqrt().max(1e-6)
        }
    }

    #[inline]
    pub fn normalize_x(&self, x: &[f32; D]) -> [f32; D] {
        let mut out = [0.0f32; D];
        if self.count < 4 {
            for i in 0..D {
                out[i] = if x[i].is_finite() {
                    x[i].clamp(-B_CLAMP, B_CLAMP)
                } else {
                    0.0
                };
            }
            return out;
        }
        for i in 0..D {
            if x[i].is_finite() {
                let z = ((x[i] as f64) - self.mu_x[i]) / self.std_x(i);
                out[i] = (z as f32).clamp(-B_CLAMP, B_CLAMP);
            }
        }
        out
    }

    #[inline]
    pub fn normalize_y(&self, y: f32) -> f32 {
        if self.count < 4 {
            y
        } else {
            (((y as f64) - self.mu_y) / self.std_y()) as f32
        }
    }

    #[inline]
    pub fn unscale_y(&self, y_norm: f32) -> f32 {
        if self.count < 4 {
            y_norm
        } else {
            ((y_norm as f64) * self.std_y() + self.mu_y) as f32
        }
    }

    /// Welford update in f64; guarantees `m2 >= 0.0` (variance never negative).
    pub fn observe(&mut self, x: &[f32; D], y: f32) {
        if !y.is_finite() || !x.iter().all(|v| v.is_finite()) {
            return;
        }
        self.count += 1;
        let inv = 1.0 / (self.count as f64);
        for i in 0..D {
            let xi = x[i] as f64;
            let delta = xi - self.mu_x[i];
            self.mu_x[i] += delta * inv;
            let delta2 = xi - self.mu_x[i];
            self.m2_x[i] = (self.m2_x[i] + delta * delta2).max(0.0);
        }
        let yf = y as f64;
        let dy = yf - self.mu_y;
        self.mu_y += dy * inv;
        let dy2 = yf - self.mu_y;
        self.m2_y = (self.m2_y + dy * dy2).max(0.0);
    }
}

impl Default for OnlineScaler {
    fn default() -> Self {
        Self::new()
    }
}
