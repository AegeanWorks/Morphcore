//! Deterministic 257-entry Tanh lookup table over `[-4.0, 4.0]`
//! with linear interpolation and exact `1 - tanh^2` derivative.

use std::sync::OnceLock;

use crate::B_CLAMP;

const LUT_LEN: usize = 257;
static TANH_TABLE: OnceLock<[f32; LUT_LEN]> = OnceLock::new();

#[inline]
fn table() -> &'static [f32; LUT_LEN] {
    TANH_TABLE.get_or_init(|| {
        let mut arr = [0.0f32; LUT_LEN];
        let step = (2.0 * (B_CLAMP as f64)) / ((LUT_LEN - 1) as f64);
        for (i, slot) in arr.iter_mut().enumerate() {
            let x = -(B_CLAMP as f64) + (i as f64) * step;
            *slot = x.tanh() as f32;
        }
        arr
    })
}

/// Evaluate `tanh(x)` via 257-entry linearly interpolated LUT over `[-4, 4]`.
#[inline]
pub fn tanh_lut(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let clamped = x.clamp(-B_CLAMP, B_CLAMP);
    let pos = ((clamped + B_CLAMP) * ((LUT_LEN - 1) as f32 / (2.0 * B_CLAMP)))
        .clamp(0.0, (LUT_LEN - 1) as f32);
    let idx = pos as usize;
    let tbl = table();
    if idx >= LUT_LEN - 1 {
        return tbl[LUT_LEN - 1];
    }
    let frac = pos - (idx as f32);
    tbl[idx] + frac * (tbl[idx + 1] - tbl[idx])
}

/// Derivative `1 - tanh(x)^2` computed from the LUT value.
#[inline]
pub fn tanh_lut_deriv_from_val(t: f32) -> f32 {
    (1.0 - t * t).max(0.0)
}
