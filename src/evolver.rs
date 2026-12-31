//! Transactional self-improvement meta-loop (`try_mutate`):
//! `Box<Graph>` atomic snapshot -> <=4 residual-guided candidates (ridge init +
//! W=2 train-slice warmup) -> leak-free dual eval (held-out 16 + probe_ring)
//! -> commit (>=1% gain over re-scored no-op) or field-wise identical rollback.

use crate::graph::{BasisId, Graph, PortRef, BACKBONE_NODES};
use crate::memory::{archive_node_to_bank, recall_best_by_residual, recall_best_by_residual_cached};
use crate::plasticity::{
    recycle_low_utility, ring_is_episode_start, ring_sample_at, spawn_feature,
    spawn_feature_for_head, spawn_feature_with_residuals, split_region,
};
use crate::{
    D, LATENT_DIM, LATENT_IN, MAX_HEADS, MAX_NODES, MIN_RING_FOR_MUTATION, MULTI_NODE_MIN_RING,
    MUTATION_COOLDOWN, MUTATION_WARMUP_TICKS, RLS_MUTATION_MARGIN, SHADOW_WINDOW,
};

#[derive(Clone, Copy)]
struct LatentSnapshot {
    z: [f32; LATENT_DIM],
    z_prev: [f32; LATENT_DIM],
    z_cand: [f32; LATENT_DIM],
    z_gate: [f32; LATENT_DIM],
    u_prev: [f32; LATENT_IN],
    z_elig_w: [[f32; LATENT_IN]; LATENT_DIM],
    z_elig_g: [[f32; LATENT_IN]; LATENT_DIM],
}

impl LatentSnapshot {
    fn capture(g: &Graph) -> Self {
        Self {
            z: g.z,
            z_prev: g.z_prev,
            z_cand: g.z_cand,
            z_gate: g.z_gate,
            u_prev: g.u_prev,
            z_elig_w: g.z_elig_w,
            z_elig_g: g.z_elig_g,
        }
    }

    fn restore(&self, g: &mut Graph) {
        g.z = self.z;
        g.z_prev = self.z_prev;
        g.z_cand = self.z_cand;
        g.z_gate = self.z_gate;
        g.u_prev = self.u_prev;
        g.z_elig_w = self.z_elig_w;
        g.z_elig_g = self.z_elig_g;
    }
}

fn z_weights_unchanged(a: &Graph, b: &Graph) -> bool {
    a.z_w == b.z_w && a.z_gate_w == b.z_gate_w && a.z_gate_b == b.z_gate_b
}

/// Evaluate mean squared normalized error on the untouched held-out slice of `ring`.
/// When `z_enabled`, chronologically rolls `z` in-place via `step_latent_eval` (16 B
/// save/restore, zero heap allocation, bit-identical to full roll). If `pre_heldout_z`
/// is provided (valid when `z` weights match `backup`), skips the `0..start` prefix roll.
#[inline]
fn ring_y_vec(s: &crate::graph::RingSample) -> [f32; MAX_HEADS] {
    [s.y, s.y_extra[0], s.y_extra[1], s.y_extra[2]]
}

fn eval_heldout_mse(graph: &mut Graph, pre_heldout_z: Option<[f32; LATENT_DIM]>) -> f64 {
    let len = graph.ring_len as usize;
    if len < SHADOW_WINDOW {
        return f64::INFINITY;
    }
    let start = len - SHADOW_WINDOW;
    let k_heads = (graph.head_dim as usize).clamp(1, MAX_HEADS);
    if graph.z_enabled {
        let saved_z = graph.z;
        if let Some(z0) = pre_heldout_z {
            graph.z = z0;
        } else {
            graph.z = [0.0; LATENT_DIM];
            for k in 0..start {
                if ring_is_episode_start(graph, k) {
                    graph.z = [0.0; LATENT_DIM];
                }
                let s = graph.ring[ring_sample_at(graph, k)];
                graph.step_latent_eval(&s.x);
            }
        }
        let mut se = 0.0f64;
        for k in start..len {
            if ring_is_episode_start(graph, k) {
                graph.z = [0.0; LATENT_DIM];
            }
            let s = graph.ring[ring_sample_at(graph, k)];
            if k_heads <= 1 {
                let fwd = graph.forward(&s.x);
                let e = (s.y - fwd.y_norm) as f64;
                se += e * e;
            } else {
                let (yh, _) = graph.forward_multi(&s.x);
                let yv = ring_y_vec(&s);
                let mut hse = 0.0f64;
                for h in 0..k_heads {
                    let e = (yv[h] - yh[h]) as f64;
                    hse += e * e;
                }
                se += hse / (k_heads as f64);
            }
            graph.step_latent_eval(&s.x);
        }
        graph.z = saved_z;
        return se / (SHADOW_WINDOW as f64);
    }
    let mut se = 0.0f64;
    for k in start..len {
        let s = graph.ring[ring_sample_at(graph, k)];
        if k_heads <= 1 {
            let fwd = graph.forward(&s.x);
            let e = (s.y - fwd.y_norm) as f64;
            // Huber-cap squared error (`|r| <= 3 sigma`): an isolated target spike in the
            // 16-sample shadow window (P = 1 - 0.95^16 = 56% on 5% spikes) must not dominate
            // structural mutation acceptance and admit spurious features.
            se += (e * e).min(9.0);
        } else {
            let (yh, _) = graph.forward_multi(&s.x);
            let yv = ring_y_vec(&s);
            let mut hse = 0.0f64;
            for h in 0..k_heads {
                let e = (yv[h] - yh[h]) as f64;
                hse += (e * e).min(9.0);
            }
            se += hse / (k_heads as f64);
        }
    }
    se / (SHADOW_WINDOW as f64)
}

/// Evaluate mean squared normalized error on a 16-sample strided slice of `probe_ring`.
fn eval_probe_mse(graph: &Graph) -> f64 {
    let len = graph.probe_len as usize;
    if len == 0 {
        return 0.0;
    }
    let k_heads = (graph.head_dim as usize).clamp(1, MAX_HEADS);
    let step = (len / 16).max(1);
    let mut se = 0.0f64;
    let mut count = 0usize;
    let mut k = 0usize;
    while k < len {
        let s = graph.probe_ring[k];
        if k_heads <= 1 {
            let fwd = graph.forward(&s.x);
            let e = (s.y - fwd.y_norm) as f64;
            se += e * e;
        } else {
            let (yh, _) = graph.forward_multi(&s.x);
            let yv = ring_y_vec(&s);
            let mut hse = 0.0f64;
            for h in 0..k_heads {
                let e = (yv[h] - yh[h]) as f64;
                hse += e * e;
            }
            se += hse / (k_heads as f64);
        }
        count += 1;
        k += step;
    }
    se / (count.max(1) as f64)
}

/// Micro-warmup over `ring`'s train slice (`[0..ring_len - SHADOW_WINDOW]`), never
/// touching the held-out slice or `probe_ring`.
fn warmup_train_slice(
    graph: &mut Graph,
    backup: &Graph,
    pre_train_snap: Option<&LatentSnapshot>,
) {
    let len = graph.ring_len as usize;
    if len <= SHADOW_WINDOW {
        return;
    }
    let train_len = len - SHADOW_WINDOW;
    let start = train_len.saturating_sub(16);
    if graph.z_enabled {
        let saved = LatentSnapshot::capture(graph);
        for tick_idx in 0..MUTATION_WARMUP_TICKS {
            if let Some(snap) = pre_train_snap {
                if tick_idx == 0 || z_weights_unchanged(graph, backup) {
                    snap.restore(graph);
                } else {
                    graph.reset_episode_state_transient();
                    for k in 0..start {
                        if ring_is_episode_start(graph, k) {
                            graph.reset_episode_state_transient();
                        }
                        let s = graph.ring[ring_sample_at(graph, k)];
                        graph.step_latent(&s.x);
                    }
                }
            } else {
                graph.reset_episode_state_transient();
                for k in 0..start {
                    if ring_is_episode_start(graph, k) {
                        graph.reset_episode_state_transient();
                    }
                    let s = graph.ring[ring_sample_at(graph, k)];
                    graph.step_latent(&s.x);
                }
            }
            for k in start..train_len {
                if ring_is_episode_start(graph, k) {
                    graph.reset_episode_state_transient();
                }
                let s = graph.ring[ring_sample_at(graph, k)];
                if graph.head_dim <= 1 {
                    let fwd = graph.forward(&s.x);
                    graph.backward_and_update(&fwd, s.y);
                } else {
                    let (yh, fwd) = graph.forward_multi(&s.x);
                    let yv = ring_y_vec(&s);
                    graph.backward_and_update_multi(&fwd, &yh, &yv);
                }
                graph.step_latent(&s.x);
            }
        }
        saved.restore(graph);
        return;
    }
    for _ in 0..MUTATION_WARMUP_TICKS {
        for k in start..train_len {
            let s = graph.ring[ring_sample_at(graph, k)];
            if graph.head_dim <= 1 {
                let fwd = graph.forward(&s.x);
                graph.backward_and_update(&fwd, s.y);
            } else {
                let (yh, fwd) = graph.forward_multi(&s.x);
                let yv = ring_y_vec(&s);
                graph.backward_and_update_multi(&fwd, &yh, &yv);
            }
        }
    }
}

struct ResidualAnalysis {
    prod_pair: (u8, u8),
    cross_pair: (u8, u8),
    feat_pair: (u8, u8),
    split_feat: u8,
    raw_target_feat: u8,
    prod_target_feat: u8,
    use_prod_split: bool,
    err_centroid: [f32; D],
    lat_reg: u8,
    lat_prod_pair: (u8, u8),
    target_head: usize,
    xs: [[f32; D]; 16],
    zs: [[f32; LATENT_DIM]; 16],
    rs: [f64; 16],
    z_at_heldout: [f32; LATENT_DIM],
    n_cached: usize,
}

/// Find an existing active `Threshold` node anchored on `PortRef::Raw(feat)`.
fn find_raw_threshold(graph: &Graph, feat: u8) -> Option<usize> {
    let target = PortRef::Raw(feat.min((D - 1) as u8));
    for i in BACKBONE_NODES..MAX_NODES {
        let n = &graph.nodes[i];
        if n.active && n.basis == BasisId::Threshold && n.ports[0] == target {
            return Some(i);
        }
    }
    None
}

/// Find an existing active `Sin` node anchored on `PortRef::Raw(feat)`.
fn find_raw_sin(graph: &Graph, feat: u8) -> Option<usize> {
    let target = PortRef::Raw(feat.min((D - 1) as u8));
    for i in BACKBONE_NODES..MAX_NODES {
        let n = &graph.nodes[i];
        if n.active && n.basis == BasisId::Sin && n.ports[0] == target {
            return Some(i);
        }
    }
    None
}

/// True when the residual over the cached train window supports a sinusoid at a
/// consistent frequency: the best grid frequency on the first and second halves of the
/// window must agree. Rejects `sin(w*x+b)` proposals that only fit a transient arc
/// (the two halves pick different frequencies) — e.g. a cycle rising phase.
fn sin_frequency_consistent(feat: u8, xs: &[[f32; D]], rs: &[f64]) -> bool {
    const FREQS: [f64; 6] = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
    let n = xs.len().min(rs.len());
    if n < 8 {
        return false;
    }
    let half = n / 2;
    let fi = (feat as usize).min(D - 1);
    let best_w = |a: usize, b: usize| -> f64 {
        let mut best = 0.0f64;
        let mut best_e = -1.0f64;
        for &w in &FREQS {
            let (mut s, mut c) = (0.0f64, 0.0f64);
            for k in a..b {
                let arg = w * (xs[k][fi] as f64);
                s += arg.sin() * rs[k];
                c += arg.cos() * rs[k];
            }
            let e = s * s + c * c;
            if e > best_e {
                best_e = e;
                best = w;
            }
        }
        best
    };
    best_w(0, half) == best_w(half, n)
}

/// True iff `x_i * x_j` is near-linearly dependent on one of its own factors over
/// the cached train window (`|corr| > 0.98` or zero variance). A square such as `a^2`
/// over a two-level action window is collinear with `a`; admitting it lets a transient
/// linear re-scaling masquerade as a quadratic law and later mispredicts off-level actions.
fn pair_collinear_with_factor(xs: &[[f32; D]; 16], n: usize, i: usize, j: usize) -> bool {
    if n < 4 {
        return false;
    }
    let inv_n = 1.0 / (n as f64);
    let (mut mean_p, mut mean_i, mut mean_j) = (0.0f64, 0.0f64, 0.0f64);
    for m in 0..n {
        let (xi, xj) = (xs[m][i] as f64, xs[m][j] as f64);
        mean_p += xi * xj;
        mean_i += xi;
        mean_j += xj;
    }
    mean_p *= inv_n;
    mean_i *= inv_n;
    mean_j *= inv_n;
    let (mut var_p, mut var_i, mut var_j) = (0.0f64, 0.0f64, 0.0f64);
    let (mut cov_i, mut cov_j) = (0.0f64, 0.0f64);
    for m in 0..n {
        let (xi, xj) = (xs[m][i] as f64, xs[m][j] as f64);
        let dp = xi * xj - mean_p;
        let di = xi - mean_i;
        let dj = xj - mean_j;
        var_p += dp * dp;
        var_i += di * di;
        var_j += dj * dj;
        cov_i += dp * di;
        cov_j += dp * dj;
    }
    if var_p <= 1e-12 {
        return true;
    }
    if var_i > 1e-12 && cov_i * cov_i >= 0.98 * 0.98 * var_p * var_i {
        return true;
    }
    if j != i && var_j > 1e-12 && cov_j * cov_j >= 0.98 * 0.98 * var_p * var_j {
        return true;
    }
    false
}

/// Returns true iff an active `Product(Node(th_idx), Raw(feat))` already exists.
fn has_gated_product(graph: &Graph, th_idx: usize, feat: u8) -> bool {
    let p_node = PortRef::Node(th_idx as u8);
    let p_raw = PortRef::Raw(feat.min((D - 1) as u8));
    for i in BACKBONE_NODES..MAX_NODES {
        let n = &graph.nodes[i];
        if n.active
            && n.basis == BasisId::Product
            && ((n.ports[0] == p_node && n.ports[1] == p_raw)
                || (n.ports[1] == p_node && n.ports[0] == p_raw))
        {
            return true;
        }
    }
    false
}

/// Analyze `ring`'s train slice to pick the highest-residual feature pair (including `x_i^2`),
/// top single features, optimal raw vs. product split condition for depth-1/depth-2 gating,
/// and the centroid of high-error samples.
fn analyze_residuals(graph: &mut Graph) -> ResidualAnalysis {
    let len = graph.ring_len as usize;
    let train_len = len.saturating_sub(SHADOW_WINDOW);
    let start = train_len.saturating_sub(16);
    let mut feat_corr = [0.0f64; D];
    let mut abs_corr = [0.0f64; D];
    let mut prod_corr = [[0.0f64; D]; D];
    let mut centroid = [0.0f64; D];
    let mut w_sum = 0.0f64;

    // Track residual & sample cache for data-driven split selection (<= 16 samples).
    let mut xs = [[0.0f32; D]; 16];
    let mut zs = [[0.0f32; LATENT_DIM]; 16];
    let mut rs = [0.0f64; 16];
    let mut n_cached = 0usize;

    let mut lat_corr = [0.0f64; LATENT_DIM];
    let mut lat_prod_corr = [[0.0f64; D]; LATENT_DIM];
    let saved_z = graph.z;
    if graph.z_enabled {
        graph.z = [0.0; LATENT_DIM];
        for k in 0..start {
            if ring_is_episode_start(graph, k) {
                graph.z = [0.0; LATENT_DIM];
            }
            let s = graph.ring[ring_sample_at(graph, k)];
            graph.step_latent_eval(&s.x);
        }
    }

    let k_heads = (graph.head_dim as usize).clamp(1, MAX_HEADS);
    let mut target_head = 0usize;
    let mut abs_feat = 0u8;
    let mut mh_prod = [[[0.0f64; MAX_HEADS]; D]; D];
    let mut mh_abs = [[0.0f64; MAX_HEADS]; D];
    let mut mh_head_se = [0.0f64; MAX_HEADS];

    for k in start..train_len {
        if graph.z_enabled && ring_is_episode_start(graph, k) {
            graph.z = [0.0; LATENT_DIM];
        }
        let s = graph.ring[ring_sample_at(graph, k)];
        let r = if k_heads <= 1 {
            let fwd = graph.forward(&s.x);
            (s.y - fwd.y_norm) as f64
        } else {
            let (yh, _) = graph.forward_multi(&s.x);
            let yv = ring_y_vec(&s);
            let mut r_all = [0.0f64; MAX_HEADS];
            let mut r_sum = 0.0f64;
            for h in 0..k_heads {
                let rh = (yv[h] - yh[h]) as f64;
                r_all[h] = rh;
                mh_head_se[h] += rh * rh;
                r_sum += rh;
            }
            for i in 0..D {
                let xi = s.x[i] as f64;
                let ai = xi.abs() - 0.8;
                for h in 0..k_heads {
                    mh_abs[i][h] += ai * r_all[h];
                }
                for j in i..D {
                    let xij = xi * (s.x[j] as f64);
                    for h in 0..k_heads {
                        mh_prod[i][j][h] += xij * r_all[h];
                    }
                }
            }
            r_sum / (k_heads as f64)
        };
        let z_cur = graph.z;
        if graph.z_enabled {
            graph.step_latent_eval(&s.x);
        }
        if n_cached < 16 {
            xs[n_cached] = s.x;
            zs[n_cached] = z_cur;
            rs[n_cached] = r;
            n_cached += 1;
        }
        let w = (r * r).min(9.0);
        w_sum += w;
        for i in 0..D {
            let xi = s.x[i] as f64;
            centroid[i] += w * xi;
            feat_corr[i] += xi * r;
            abs_corr[i] += (xi.abs() - 0.8) * r;
            for j in i..D {
                prod_corr[i][j] += (xi * (s.x[j] as f64)) * r;
            }
        }
        if graph.z_enabled {
            for lr in 0..LATENT_DIM {
                let zr = z_cur[lr] as f64;
                lat_corr[lr] += zr * r;
                for i in 0..D {
                    lat_prod_corr[lr][i] += (zr * (s.x[i] as f64)) * r;
                }
            }
        }
    }
    let z_at_heldout = graph.z;
    if graph.z_enabled {
        graph.z = saved_z;
    }

    let mut best_lat_reg = 0u8;
    let mut best_lat_val = -1.0f64;
    let mut best_lat_prod = (0u8, 0u8);
    let mut best_lp_val = -1.0f64;
    if graph.z_enabled {
        for lr in 0..LATENT_DIM {
            let v = lat_corr[lr].abs();
            if v > best_lat_val {
                best_lat_val = v;
                best_lat_reg = lr as u8;
            }
            for i in 0..D {
                let pv = lat_prod_corr[lr][i].abs();
                if pv > best_lp_val {
                    best_lp_val = pv;
                    best_lat_prod = (lr as u8, i as u8);
                }
            }
        }
    }

    let mut c_out = [0.0f32; D];
    if w_sum > 1e-9 {
        for i in 0..D {
            c_out[i] = (centroid[i] / w_sum) as f32;
        }
    }

    // Best product pair including self-products `x_i^2` (for Candidate 0) AND best
    // distinct cross-pair `i < j` (for Depth-2 sign-product gating, never shadowed by `x_i^2`).
    let mut best_pair = (0u8, 1u8);
    let mut best_p_val = -1.0f64;
    let mut best_cross_pair = (0u8, 1u8);
    let mut best_cross_val = -1.0f64;
    for i in 0..D {
        for j in i..D {
            let v = prod_corr[i][j].abs();
            if v > best_p_val {
                best_p_val = v;
                best_pair = (i as u8, j as u8);
            }
            if j > i && v > best_cross_val {
                best_cross_val = v;
                best_cross_pair = (i as u8, j as u8);
            }
        }
    }

    // Top-2 single features by residual correlation.
    let mut f0 = 0u8;
    let mut f1 = 1u8;
    let mut v0 = -1.0f64;
    let mut v1 = -1.0f64;
    for i in 0..D {
        let v = feat_corr[i].abs();
        if v > v0 {
            v1 = v0;
            f1 = f0;
            v0 = v;
            f0 = i as u8;
        } else if v > v1 {
            v1 = v;
            f1 = i as u8;
        }
    }

    // Scan conditional split correlation `|E[x_t * r | x0 >= 0] - E[x_t * r | x0 < 0]|`
    // over `t in 1..D` (unconditional E[x_t * r] vanishes on piecewise regimes). Skip
    // targets already wired to an existing `Threshold(Raw(0))` so successive mutations
    // discover additional branch features instead of duplicating the first one.
    let existing_th0 = find_raw_threshold(graph, 0);
    let mut raw0_score = -1.0f64;
    let mut best_raw_target = f0;
    for t in 1..D {
        if let Some(th) = existing_th0 {
            if has_gated_product(graph, th, t as u8) {
                continue;
            }
        }
        let mut pos_c = 0.0f64;
        let mut neg_c = 0.0f64;
        for m in 0..n_cached {
            let term = (xs[m][t] as f64) * rs[m];
            if xs[m][0] >= 0.0 {
                pos_c += term;
            } else {
                neg_c += term;
            }
        }
        let score = (pos_c - neg_c).abs();
        if score > raw0_score {
            raw0_score = score;
            best_raw_target = t as u8;
        }
    }

    // Test whether a nonlinear product split `x[p0] * x[p1] >= 0` strongly dominates
    // raw feature 0 split (high 2.5x bar prevents 16-sample multiple-testing overfit).
    let mut best_prod_score = -1.0f64;
    let mut best_prod_target = f0;
    let (p0, p1) = (best_cross_pair.0 as usize, best_cross_pair.1 as usize);
    if p0 != p1 {
        for t in 0..D {
            if t == p0 || t == p1 {
                continue;
            }
            let mut pos_c = 0.0f64;
            let mut neg_c = 0.0f64;
            for m in 0..n_cached {
                let term = (xs[m][t] as f64) * rs[m];
                if xs[m][p0] * xs[m][p1] >= 0.0 {
                    pos_c += term;
                } else {
                    neg_c += term;
                }
            }
            let score = (pos_c - neg_c).abs();
            if score > best_prod_score {
                best_prod_score = score;
                best_prod_target = t as u8;
            }
        }
    }

    let use_prod_split = best_prod_score > raw0_score.max(0.5) * 1.35;

    if k_heads > 1 {
        let mut best_se = mh_head_se[0];
        for h in 1..k_heads {
            if mh_head_se[h] > best_se {
                best_se = mh_head_se[h];
                target_head = h;
            }
        }
        // Frobenius multi-head residual score `sum_h (Cov(phi, r_h))^2` discovers
        // features shared across multiple heads first, then remaining per-head features.
        best_p_val = -1.0;
        for i in 0..D {
            for j in i..D {
                if pair_collinear_with_factor(&xs, n_cached, i, j) {
                    continue;
                }
                let mut f2 = 0.0f64;
                for h in 0..k_heads {
                    f2 += mh_prod[i][j][h] * mh_prod[i][j][h];
                }
                if f2 > best_p_val {
                    best_p_val = f2;
                    best_pair = (i as u8, j as u8);
                }
            }
        }
        let mut best_av = -1.0f64;
        for i in 0..D {
            let mut f2 = 0.0f64;
            for h in 0..k_heads {
                f2 += mh_abs[i][h] * mh_abs[i][h];
            }
            if f2 > best_av {
                best_av = f2;
                abs_feat = i as u8;
            }
        }
    } else {
        // Scalar Abs candidate: a symmetric magnitude law `|x_i|` has `E[x_i |x_i|] == 0`,
        // so linear `feat_corr` cannot see it. Switch to the `|x_i|`-correlation winner only
        // when it clearly dominates the best linear correlation (1.5x bar keeps every
        // linear-driven suite bit-identical).
        let mut best_a = 0.0f64;
        let mut best_ai = f0;
        for i in 0..D {
            let v = abs_corr[i].abs();
            if v > best_a {
                best_a = v;
                best_ai = i as u8;
            }
        }
        abs_feat = if best_a > 1.5 * v0 { best_ai } else { f0 };
    }

    ResidualAnalysis {
        prod_pair: best_pair,
        cross_pair: best_cross_pair,
        feat_pair: (abs_feat, f1),
        split_feat: 0,
        raw_target_feat: best_raw_target,
        prod_target_feat: best_prod_target,
        use_prod_split,
        err_centroid: c_out,
        lat_reg: best_lat_reg,
        lat_prod_pair: best_lat_prod,
        target_head,
        xs,
        zs,
        rs,
        z_at_heldout,
        n_cached,
    }
}

/// If the arena is full, archive the highest-probe dormant non-backbone node to the
/// Skill Bank and free one slot so new regimes can always spawn.
fn make_room_if_full(graph: &mut Graph) -> bool {
    if graph.free_node_count > 0 {
        return true;
    }
    if recycle_low_utility(graph).is_some() {
        return true;
    }
    // Archive & free the oldest dormant non-backbone node.
    let mut victim: Option<(usize, u32)> = None;
    for i in BACKBONE_NODES..MAX_NODES {
        let n = &graph.nodes[i];
        if !n.active || n.is_backbone {
            continue;
        }
        let dormant = graph.tick.saturating_sub(n.last_active_tick);
        match victim {
            None => victim = Some((i, dormant)),
            Some((_, bd)) if dormant > bd => victim = Some((i, dormant)),
            _ => {}
        }
    }
    if let Some((idx, _)) = victim {
        let score = (1.0 / (1.0 + graph.nodes[idx].err_ema)) as f32;
        let _ = archive_node_to_bank(graph, idx, score);
        return graph.free_node(idx);
    }
    false
}

/// Attempt a transactional structural mutation. Returns `true` iff a candidate
/// beat the re-scored no-op baseline by >= 1% on held-out MSE without regressing
/// `probe_ring` beyond tolerance. On failure, restores `*graph` identically.
pub fn try_mutate(graph: &mut Graph) -> bool {
    if (graph.ring_len as usize) < MIN_RING_FOR_MUTATION {
        return false;
    }

    // Heap-allocated Copy snapshot (prevents stack blowup; covers embedded SkillBank).
    let backup = Box::new(*graph);

    // Analyze train-slice residuals first so `z_at_heldout` is available for `base_held`.
    let ra = analyze_residuals(graph);
    let base_held = eval_heldout_mse(
        graph,
        if backup.z_enabled {
            Some(ra.z_at_heldout)
        } else {
            None
        },
    );
    if !base_held.is_finite() || base_held <= 1e-6 {
        return false;
    }
    let is_shift = backup.cusum >= crate::detector::CUSUM_THRESHOLD;
    let mut base_probe_cache: Option<f64> = None;

    // Pre-compute the exact `0..start` recurrent prefix state once for warmup ticks
    // across all candidates (bit-identical, eliminates redundant prefix rolls).
    let pre_train_snap = if backup.z_enabled {
        let len = graph.ring_len as usize;
        let train_len = len.saturating_sub(SHADOW_WINDOW);
        let start = train_len.saturating_sub(16);
        let saved = LatentSnapshot::capture(graph);
        graph.reset_episode_state_transient();
        for k in 0..start {
            if ring_is_episode_start(graph, k) {
                graph.reset_episode_state_transient();
            }
            let s = graph.ring[ring_sample_at(graph, k)];
            graph.step_latent(&s.x);
        }
        let snap = LatentSnapshot::capture(graph);
        saved.restore(graph);
        Some(snap)
    } else {
        None
    };
    let prod_pair = ra.prod_pair;
    let feat_pair = ra.feat_pair;
    let err_centroid = ra.err_centroid;
    let cached_xs = &ra.xs[..ra.n_cached];
    let cached_zs = &ra.zs[..ra.n_cached];
    let cached_rs = &ra.rs[..ra.n_cached];
    let can_use_cache = backup.free_node_count > 0 && ra.n_cached > 0 && backup.head_dim <= 1;
    let can_use_bank_cache = can_use_cache && !backup.z_enabled;
    let target_head = ra.target_head;
    let num_cands: u8 = if backup.z_enabled { 8 } else { 6 };

    let mut best_graph: Option<Box<Graph>> = None;
    // Require >= 8% relative held-out MSE reduction over re-scored no-op so structural
    // mutations only commit for genuine nonlinear/compositional gains (not 1% noise).
    // Scalar graphs need a slightly stricter held-out gate (10% vs 8% relative MSE gain);
    // multi-head shared-trunk graphs keep 8% because plan tasks depend on fast head rewiring.
    let margin = if backup.rls_enabled {
        RLS_MUTATION_MARGIN
    } else if backup.head_dim > 1 {
        0.92
    } else {
        0.90
    };
    let mut best_held = base_held * margin;
    let mut dirty = false;

    for cand_idx in 0..num_cands {
        if dirty {
            *graph = *backup;
            dirty = false;
        }
        let applied = match cand_idx {
            0 => {
                dirty = true;
                // Candidate 0: Product interaction of highest-residual pair (including x_i^2).
                if can_use_cache {
                    spawn_feature_with_residuals(
                        graph,
                        BasisId::Product,
                        [PortRef::Raw(prod_pair.0), PortRef::Raw(prod_pair.1)],
                        err_centroid,
                        cached_xs,
                        cached_zs,
                        cached_rs,
                    )
                    .is_some()
                } else {
                    make_room_if_full(graph)
                        && spawn_feature_for_head(
                            graph,
                            BasisId::Product,
                            [PortRef::Raw(prod_pair.0), PortRef::Raw(prod_pair.1)],
                            err_centroid,
                            target_head,
                        )
                        .is_some()
                }
            }
            1 => {
                dirty = true;
                // Candidate 1: Nonlinear Abs feature on top residual feature.
                if can_use_cache {
                    spawn_feature_with_residuals(
                        graph,
                        BasisId::Abs,
                        [PortRef::Raw(feat_pair.0), PortRef::Raw(feat_pair.1)],
                        err_centroid,
                        cached_xs,
                        cached_zs,
                        cached_rs,
                    )
                    .is_some()
                } else {
                    make_room_if_full(graph)
                        && spawn_feature_for_head(
                            graph,
                            BasisId::Abs,
                            [PortRef::Raw(feat_pair.0), PortRef::Raw(feat_pair.1)],
                            err_centroid,
                            target_head,
                        )
                        .is_some()
                }
            }
            2 => {
                // Candidate 2: Data-driven Depth-1 gated composition
                // `Threshold(split_feat) -> Product(thresh, raw_target_feat)`.
                // Reuse existing `Threshold(split_feat)` to avoid duplicate +1.0 offsets.
                if let Some(th_idx) = find_raw_threshold(graph, ra.split_feat) {
                    if !has_gated_product(graph, th_idx, ra.raw_target_feat) {
                        dirty = true;
                        make_room_if_full(graph)
                            && spawn_feature(
                                graph,
                                BasisId::Product,
                                [
                                    PortRef::Node(th_idx as u8),
                                    PortRef::Raw(ra.raw_target_feat),
                                ],
                                err_centroid,
                            )
                            .is_some()
                    } else {
                        false
                    }
                } else if (graph.free_node_count as usize) >= 2 {
                    dirty = true;
                    if let Some(th_idx) = split_region(graph, ra.split_feat, err_centroid) {
                        spawn_feature(
                            graph,
                            BasisId::Product,
                            [
                                PortRef::Node(th_idx as u8),
                                PortRef::Raw(ra.raw_target_feat),
                            ],
                            err_centroid,
                        )
                        .is_some()
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            3 => {
                // Candidate 3: Residual-guided Skill Bank recall (when populated).
                if graph.skill_count > 0 {
                    dirty = true;
                    if can_use_bank_cache {
                        recall_best_by_residual_cached(graph, &err_centroid, cached_xs, cached_rs)
                            .is_some()
                    } else {
                        make_room_if_full(graph)
                            && recall_best_by_residual(graph, &err_centroid).is_some()
                    }
                } else {
                    false
                }
            }
            4 => {
                // Candidate 4: Un-shadowed Depth-2 nonlinear gate
                // `Product(p0,p1) -> Threshold -> Product(thresh, target)` whenever
                // `ra.use_prod_split` fires (even after Skill Bank populates); fall back
                // to `TanhLut` only while Skill Bank is empty to avoid TanhLut churn.
                if ra.use_prod_split && (graph.free_node_count as usize) >= 3 {
                    dirty = true;
                    if let Some(p_idx) = spawn_feature(
                        graph,
                        BasisId::Product,
                        [PortRef::Raw(ra.cross_pair.0), PortRef::Raw(ra.cross_pair.1)],
                        err_centroid,
                    ) {
                        graph.nodes[p_idx].w = [1.0, 1.0, 0.0];
                        if let Some(th_idx) = spawn_feature(
                            graph,
                            BasisId::Threshold,
                            [PortRef::Node(p_idx as u8), PortRef::Node(p_idx as u8)],
                            err_centroid,
                        ) {
                            spawn_feature(
                                graph,
                                BasisId::Product,
                                [
                                    PortRef::Node(th_idx as u8),
                                    PortRef::Raw(ra.prod_target_feat),
                                ],
                                err_centroid,
                            )
                            .is_some()
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else if graph.skill_count == 0 {
                    dirty = true;
                    if can_use_cache {
                        spawn_feature_with_residuals(
                            graph,
                            BasisId::TanhLut,
                            [PortRef::Raw(feat_pair.0), PortRef::Raw(feat_pair.1)],
                            err_centroid,
                            cached_xs,
                            cached_zs,
                            cached_rs,
                        )
                        .is_some()
                    } else {
                        make_room_if_full(graph)
                            && spawn_feature(
                                graph,
                                BasisId::TanhLut,
                                [PortRef::Raw(feat_pair.0), PortRef::Raw(feat_pair.1)],
                                err_centroid,
                            )
                            .is_some()
                    }
                } else {
                    false
                }
            }
            5 => {
                // Candidate 5: scalar graphs propose a unit-amplitude Sin feature on the
                // top residual raw feature (captures periodic components such as sin(k*x));
                // recurrent graphs keep the Linear latent readout `Linear(z_r0, z_r1)`.
                if backup.z_enabled {
                    dirty = true;
                    let r0 = ra.lat_reg;
                    let r1 = (r0 + 1) % (LATENT_DIM as u8);
                    if can_use_cache {
                        spawn_feature_with_residuals(
                            graph,
                            BasisId::Linear,
                            [PortRef::Latent(r0), PortRef::Latent(r1)],
                            err_centroid,
                            cached_xs,
                            cached_zs,
                            cached_rs,
                        )
                        .is_some()
                    } else {
                        make_room_if_full(graph)
                            && spawn_feature_for_head(
                                graph,
                                BasisId::Linear,
                                [PortRef::Latent(r0), PortRef::Latent(r1)],
                                err_centroid,
                                target_head,
                            )
                            .is_some()
                    }
                } else if find_raw_sin(&backup, ra.feat_pair.0).is_none()
                    && sin_frequency_consistent(ra.feat_pair.0, cached_xs, cached_rs)
                {
                    dirty = true;
                    if can_use_cache {
                        spawn_feature_with_residuals(
                            graph,
                            BasisId::Sin,
                            [PortRef::Raw(ra.feat_pair.0), PortRef::Raw(ra.feat_pair.1)],
                            err_centroid,
                            cached_xs,
                            cached_zs,
                            cached_rs,
                        )
                        .is_some()
                    } else {
                        make_room_if_full(graph)
                            && spawn_feature_for_head(
                                graph,
                                BasisId::Sin,
                                [PortRef::Raw(ra.feat_pair.0), PortRef::Raw(ra.feat_pair.1)],
                                err_centroid,
                                target_head,
                            )
                            .is_some()
                    }
                } else {
                    false
                }
            }
            6 => {
                // Candidate 6 (recurrent only): Temporal product `Product(z_r, x_f)`.
                dirty = true;
                if can_use_cache {
                    spawn_feature_with_residuals(
                        graph,
                        BasisId::Product,
                        [
                            PortRef::Latent(ra.lat_prod_pair.0),
                            PortRef::Raw(ra.lat_prod_pair.1),
                        ],
                        err_centroid,
                        cached_xs,
                        cached_zs,
                        cached_rs,
                    )
                    .is_some()
                } else {
                    make_room_if_full(graph)
                        && spawn_feature_for_head(
                            graph,
                            BasisId::Product,
                            [
                                PortRef::Latent(ra.lat_prod_pair.0),
                                PortRef::Raw(ra.lat_prod_pair.1),
                            ],
                            err_centroid,
                            target_head,
                        )
                        .is_some()
                }
            }
            _ => {
                // Candidate 7 (recurrent only): Sin on the top residual raw feature.
                if find_raw_sin(&backup, ra.feat_pair.0).is_none()
                    && sin_frequency_consistent(ra.feat_pair.0, cached_xs, cached_rs)
                {
                    dirty = true;
                    if can_use_cache {
                        spawn_feature_with_residuals(
                            graph,
                            BasisId::Sin,
                            [PortRef::Raw(ra.feat_pair.0), PortRef::Raw(ra.feat_pair.1)],
                            err_centroid,
                            cached_xs,
                            cached_zs,
                            cached_rs,
                        )
                        .is_some()
                    } else {
                        make_room_if_full(graph)
                            && spawn_feature_for_head(
                                graph,
                                BasisId::Sin,
                                [PortRef::Raw(ra.feat_pair.0), PortRef::Raw(ra.feat_pair.1)],
                                err_centroid,
                                target_head,
                            )
                            .is_some()
                    }
                } else {
                    false
                }
            }
        };

        if !applied {
            continue;
        }

        warmup_train_slice(graph, &backup, pre_train_snap.as_ref());
        let pre_held_z = if backup.z_enabled && z_weights_unchanged(graph, &backup) {
            Some(ra.z_at_heldout)
        } else {
            None
        };
        let cand_held = eval_heldout_mse(graph, pre_held_z);

        // MDL / Occam's Razor complexity penalty scaled by added structural nodes
        // (1 node: 1.00, 2-node new split: 1.05, 3-node depth-2 chain: 1.11).
        let added_nodes = graph.node_count.saturating_sub(backup.node_count);
        if added_nodes >= 2
            && !backup.z_enabled
            && backup.head_dim <= 1
            && !backup.rls_enabled
            && (backup.ring_len as usize) < MULTI_NODE_MIN_RING
        {
            continue;
        }
        let mdl_factor = if added_nodes >= 3 {
            1.11
        } else if added_nodes == 2 {
            1.05
        } else {
            1.0
        };
        let adj_held = cand_held * mdl_factor;

        // Short-circuit BEFORE evaluating 64-sample `probe_ring` if held-out MSE failed.
        if !adj_held.is_finite() || adj_held >= best_held {
            continue;
        }

        // Enforce probe_ring retention lazily only for modest gains when not on a CUSUM shift.
        // Skip strided probe_ring when `z_enabled` because probe_ring is captured every 2nd tick
        // and is not chronologically contiguous for recurrent state rolling.
        let strong_gain = cand_held < base_held * 0.50;
        let probe_ok = if backup.z_enabled || is_shift || strong_gain {
            true
        } else {
            let base_probe = *base_probe_cache.get_or_insert_with(|| eval_probe_mse(&backup));
            base_probe <= 1e-6 || eval_probe_mse(graph) <= base_probe * 1.15 + 0.05
        };
        if probe_ok {
            best_held = adj_held;
            if let Some(ref mut bg) = best_graph {
                **bg = *graph;
            } else {
                best_graph = Some(Box::new(*graph));
            }
        }
    }

    if let Some(mut winner) = best_graph {
        // Archive highest-performing dormant node if bank has room, so revisit can recall it.
        if winner.node_count as usize > BACKBONE_NODES + 2 {
            let mut best_specialist: Option<(usize, f64)> = None;
            for i in BACKBONE_NODES..MAX_NODES {
                let n = &winner.nodes[i];
                if n.active && n.active_age >= 16 {
                    let s = 1.0 / (1.0 + n.err_ema);
                    match best_specialist {
                        None => best_specialist = Some((i, s)),
                        Some((_, bs)) if s > bs => best_specialist = Some((i, s)),
                        _ => {}
                    }
                }
            }
            if let Some((idx, s)) = best_specialist {
                let _ = archive_node_to_bank(&mut winner, idx, s as f32);
            }
        }
        winner.committed_mutations = winner.committed_mutations.saturating_add(1);
        winner.cooldown = MUTATION_COOLDOWN;
        winner.cusum = 0.0;
        *graph = *winner;
        true
    } else {
        *graph = *backup;
        graph.cooldown = MUTATION_COOLDOWN;
        graph.cusum *= 0.5;
        false
    }
}
