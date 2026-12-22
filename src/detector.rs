//! Per-node and global `f64` EMA/Welford/CUSUM surprise momentum detector
//! with outlier-spike clipping and cooldown gating.

use crate::graph::Graph;
use crate::MIN_RING_FOR_MUTATION;

/// Sustained standardized excess required before proposing a structural mutation.
pub const CUSUM_THRESHOLD: f64 = 2.2;
/// Drift slack subtracted each tick so stationary noise decays CUSUM back to 0.
pub const CUSUM_SLACK: f64 = 0.55;

/// Update global surprise statistics and return `true` iff a structural mutation
/// proposal should be triggered on this tick.
pub fn observe_surprise(graph: &mut Graph, err2: f64) -> bool {
    if !err2.is_finite() {
        return false;
    }
    // Cap per-sample squared error contribution so a single outlier spike
    // (Scenario 7) cannot falsely trigger structural churn.
    let clipped_err2 = err2.clamp(0.0, 9.0);

    if graph.tick <= 1 {
        graph.global_err_ema = clipped_err2;
        graph.global_err_var = 0.25;
        graph.global_surprise = 0.0;
        graph.cusum = 0.0;
        return false;
    }

    let delta = clipped_err2 - graph.global_err_ema;
    let std = graph.global_err_var.max(1e-4).sqrt();
    // Clip single-tick z-score so one spike adds at most +1.4 to CUSUM (< 2.2 threshold).
    let z = (delta / std).clamp(-2.0, 1.4);

    graph.global_err_ema = 0.96 * graph.global_err_ema + 0.04 * clipped_err2;
    graph.global_err_var = (0.96 * graph.global_err_var + 0.04 * delta * delta).max(1e-4);
    graph.global_surprise = 0.7 * graph.global_surprise + 0.3 * z;
    graph.cusum = (graph.cusum + z - CUSUM_SLACK).clamp(0.0, 10.0);

    if graph.cooldown > 0 {
        graph.cooldown -= 1;
        return false;
    }

    (graph.ring_len as usize) >= MIN_RING_FOR_MUTATION && graph.cusum >= CUSUM_THRESHOLD
}
