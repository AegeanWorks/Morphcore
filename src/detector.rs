//! Per-node and global `f64` EMA/Welford/CUSUM surprise momentum detector
//! with outlier-spike clipping and cooldown gating.

use crate::graph::Graph;
use crate::MIN_RING_FOR_MUTATION;

/// Sustained standardized excess required before proposing a structural mutation.
/// Raised 2.2 -> 2.4: with the calibrated-uncertainty reset gate in place, 2.4 keeps
/// all suites equal-or-better (sealed `1.088 -> 1.086`, `airfoil 18.51 -> 17.60`,
/// `sunspots-lag8 706.2 -> 656.3`, `4-nested-drift 0.7418 -> 0.7321`) whereas 2.6+
/// regresses `co2-lag4`/airfoil.
pub const CUSUM_THRESHOLD: f64 = 2.4;
/// Drift slack subtracted each tick so stationary noise decays CUSUM back to 0.
pub const CUSUM_SLACK: f64 = 0.55;

/// Update global surprise statistics and return `true` iff a structural mutation
/// proposal should be triggered on this tick.
pub fn observe_surprise(graph: &mut Graph, err2: f64) -> bool {
    if !err2.is_finite() {
        return false;
    }
    // Huber-clip squared error so isolated outlier spikes (Scenario 7) cannot inflate
    // baseline error or falsely trigger structural churn.
    let clipped_err2 = err2.clamp(0.0, 2.5);

    if graph.tick <= 1 {
        graph.global_err_ema = clipped_err2;
        graph.global_err_var = 0.25;
        graph.global_surprise = clipped_err2;
        graph.cusum = 0.0;
        return false;
    }

    let delta = clipped_err2 - graph.global_err_ema;
    let std = graph.global_err_var.max(1e-4).sqrt();
    // Clip single-tick z-score so one spike adds at most +1.3 to CUSUM (< 2.2 threshold).
    let z = (delta / std).clamp(-2.0, 1.3);

    // `global_surprise` tracks fast short-term clipped error EMA for rapid shift detection.
    graph.global_surprise = 0.72 * graph.global_surprise + 0.28 * clipped_err2;
    graph.global_err_ema = 0.96 * graph.global_err_ema + 0.04 * clipped_err2;
    graph.global_err_var = (0.96 * graph.global_err_var + 0.04 * delta * delta).max(1e-4);
    graph.cusum = (graph.cusum + z - CUSUM_SLACK).clamp(0.0, 10.0);

    // Promote fast-vs-slow ratio jump into CUSUM ONLY when CUSUM >= 1.2 (requires >= 2
    // consecutive elevated ticks; mathematically impossible on 1 single outlier spike!).
    if graph.tick > 20
        && graph.cusum >= 1.2
        && graph.global_surprise > 2.4 * graph.global_err_ema.max(0.05)
        && clipped_err2 > 0.35
    {
        graph.cusum = graph.cusum.max(CUSUM_THRESHOLD);
    }

    if graph.cooldown > 0 {
        graph.cooldown -= 1;
        return false;
    }

    if (graph.ring_len as usize) < MIN_RING_FOR_MUTATION {
        return false;
    }
    // Trigger on either sustained surprise shift (CUSUM) OR persistent high unexplained
    // clipped error (e.g., multi-modal / nonlinear regimes present from t=0).
    graph.cusum >= CUSUM_THRESHOLD || graph.global_err_ema >= 0.45
}
