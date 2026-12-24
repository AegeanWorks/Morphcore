//! Structural plasticity operators (`spawn_feature`, `split_region`, `add_edge`,
//! `recycle_low_utility`) with ridge residual-projection initialization and
//! dormant-specialist protection.

use crate::graph::{BasisId, Graph, PortRef, BACKBONE_NODES};
use crate::{
    ALPHA_FLOOR_YOUNG, B_CLAMP, D, DORMANT_RECLAIM, FANIN, LATENT_DIM, MATURITY_ACTIVE,
    MATURITY_TICKS, MAX_NODES, RIDGE_LAMBDA, RING_CAP, SHADOW_WINDOW, THETA_LOW, THETA_PROBE,
    W_MAX,
};

/// Compute chronological index into `graph.ring` for offset `k` from oldest stored sample.
#[inline]
pub fn ring_sample_at(graph: &Graph, k: usize) -> usize {
    let len = graph.ring_len as usize;
    let start = (graph.ring_head as usize + RING_CAP - len) % RING_CAP;
    (start + k) % RING_CAP
}

/// Spawn a new compositional or nonlinear feature node with 1-step ridge
/// residual-projection initialization over `ring`'s training slice.
pub fn spawn_feature(
    graph: &mut Graph,
    basis: BasisId,
    ports: [PortRef; FANIN],
    centroid: [f32; D],
) -> Option<usize> {
    // Compute depth from child ports; enforce depth <= 2 DAG acyclicity.
    let mut depth = 0u8;
    for p in ports {
        if let PortRef::Node(src) = p {
            let s = src as usize;
            if s >= MAX_NODES || !graph.nodes[s].active || graph.nodes[s].depth >= 2 {
                return None;
            }
            depth = depth.max(graph.nodes[s].depth + 1);
        }
    }
    if depth > 2 {
        return None;
    }

    let idx = graph.alloc_node()?;
    {
        let n = &mut graph.nodes[idx];
        n.depth = depth;
        n.basis = basis;
        n.is_backbone = false;
        n.ports = ports;
        n.centroid = centroid;
        n.alpha = [ALPHA_FLOOR_YOUNG; FANIN + 1];
        n.err_ema = graph.global_err_ema.max(0.05);
        n.baseline_err_ema = n.err_ema;
        n.last_active_tick = graph.tick;
        n.w = match basis {
            BasisId::Product => [1.0, 1.0, 0.0],
            BasisId::Abs | BasisId::TanhLut => [1.0, 0.0, 0.0],
            BasisId::Linear => [0.25, 0.25, 0.0],
            BasisId::Threshold => [1.0, 0.0, 0.0],
        };
    }

    // Attach checked edges for node ports.
    for p in ports {
        if let PortRef::Node(src) = p {
            let _ = graph.add_edge_checked(src, idx as u8);
        }
    }

    // 1-step ridge residual-projection init on train slice `[0..ring_len - SHADOW_WINDOW]`.
    ridge_init_node(graph, idx);
    Some(idx)
}

/// Spawn a raw-port feature node using precomputed `(xs, rs)` train-slice residuals
/// (avoids re-running 16 `forward()` passes inside `try_mutate`; 100% bit-identical
/// when `graph` matches the backup from which `(xs, rs)` were computed).
pub fn spawn_feature_with_residuals(
    graph: &mut Graph,
    basis: BasisId,
    ports: [PortRef; FANIN],
    centroid: [f32; D],
    xs: &[[f32; D]],
    rs: &[f64],
) -> Option<usize> {
    if !matches!(ports[0], PortRef::Raw(_)) || !matches!(ports[1], PortRef::Raw(_)) {
        return spawn_feature(graph, basis, ports, centroid);
    }
    let idx = graph.alloc_node()?;
    {
        let n = &mut graph.nodes[idx];
        n.depth = 0;
        n.basis = basis;
        n.is_backbone = false;
        n.ports = ports;
        n.centroid = centroid;
        n.alpha = [ALPHA_FLOOR_YOUNG; FANIN + 1];
        n.err_ema = graph.global_err_ema.max(0.05);
        n.baseline_err_ema = n.err_ema;
        n.last_active_tick = graph.tick;
        n.w = match basis {
            BasisId::Product => [1.0, 1.0, 0.0],
            BasisId::Abs | BasisId::TanhLut => [1.0, 0.0, 0.0],
            BasisId::Linear => [0.25, 0.25, 0.0],
            BasisId::Threshold => [1.0, 0.0, 0.0],
        };
    }

    let f0 = match ports[0] {
        PortRef::Raw(f) => (f as usize).min(D - 1),
        PortRef::Node(_) | PortRef::Latent(_) => 0,
    };
    let f1 = match ports[1] {
        PortRef::Raw(f) => (f as usize).min(D - 1),
        PortRef::Node(_) | PortRef::Latent(_) => 0,
    };

    let mut num = [0.0f64; FANIN + 1];
    let mut den = [RIDGE_LAMBDA as f64; FANIN + 1];
    let mut sum_act_r = 0.0f64;
    let mut sum_act2 = RIDGE_LAMBDA as f64;
    let n_samples = xs.len().min(rs.len());

    for k in 0..n_samples {
        let v0 = xs[k][f0] as f64;
        let v1 = xs[k][f1] as f64;
        let r = rs[k];
        match basis {
            BasisId::Linear => {
                num[0] += v0 * r;
                den[0] += v0 * v0;
                num[1] += v1 * r;
                den[1] += v1 * v1;
                num[2] += r;
                den[2] += 1.0;
            }
            BasisId::Product => {
                let prod = (v0 * v1).clamp(-(B_CLAMP as f64), B_CLAMP as f64);
                sum_act_r += prod * r;
                sum_act2 += prod * prod;
                num[2] += r;
                den[2] += 1.0;
            }
            BasisId::Abs => {
                let a = v0.abs();
                sum_act_r += a * r;
                sum_act2 += a * a;
                num[2] += r;
                den[2] += 1.0;
            }
            BasisId::TanhLut => {
                let t = v0.tanh();
                sum_act_r += t * r;
                sum_act2 += t * t;
                num[2] += r;
                den[2] += 1.0;
            }
            BasisId::Threshold => {
                num[0] += v0;
                den[0] += 1.0;
            }
        }
    }

    let n = &mut graph.nodes[idx];
    match basis {
        BasisId::Linear => {
            for j in 0..(FANIN + 1) {
                n.w[j] = ((num[j] / den[j]) as f32).clamp(-W_MAX, W_MAX);
            }
        }
        BasisId::Product => {
            let scale = (sum_act_r / sum_act2).clamp(-(W_MAX as f64), W_MAX as f64) as f32;
            n.w[0] = scale.clamp(-W_MAX, W_MAX);
            n.w[1] = 0.0;
            n.w[2] = ((num[2] / den[2]) as f32).clamp(-W_MAX, W_MAX);
        }
        BasisId::Abs | BasisId::TanhLut => {
            let scale = (sum_act_r / sum_act2).clamp(-(W_MAX as f64), W_MAX as f64) as f32;
            n.w[0] = scale.clamp(-W_MAX, W_MAX);
            n.w[1] = 0.0;
            n.w[2] = 0.0;
        }
        BasisId::Threshold => {
            let mean_v0 = (num[0] / den[0]) as f32;
            n.w[0] = 1.0;
            n.w[1] = 0.0;
            n.w[2] = (-mean_v0).clamp(-W_MAX, W_MAX);
        }
    }
    Some(idx)
}

/// 1-step ridge projection of a newly spawned node's weights onto the current
/// graph's unexplained residual over `ring`'s train slice (never touches held-out slice).
pub fn ridge_init_node(graph: &mut Graph, idx: usize) {
    let len = graph.ring_len as usize;
    if len <= SHADOW_WINDOW || idx >= MAX_NODES || !graph.nodes[idx].active {
        return;
    }
    let train_len = len - SHADOW_WINDOW;
    let start = train_len.saturating_sub(16);
    let basis = graph.nodes[idx].basis;
    let ports = graph.nodes[idx].ports;

    // Temporarily disable `idx` so `forward` measures the existing graph's residual.
    // When `z_enabled`, save & chronologically roll `z` across the ring so `Latent` ports
    // receive realistic temporal states without corrupting live `z`.
    let saved_z = graph.z;
    let saved_z_prev = graph.z_prev;
    let saved_z_cand = graph.z_cand;
    let saved_z_gate = graph.z_gate;
    let saved_u_prev = graph.u_prev;
    let saved_ew = graph.z_elig_w;
    let saved_eg = graph.z_elig_g;
    if graph.z_enabled {
        graph.reset_episode_state();
        for k in 0..start {
            let s = graph.ring[ring_sample_at(graph, k)];
            graph.step_latent(&s.x);
        }
    }

    graph.nodes[idx].active = false;
    let mut num = [0.0f64; FANIN + 1];
    let mut den = [RIDGE_LAMBDA as f64; FANIN + 1];
    let mut sum_act_r = 0.0f64;
    let mut sum_act2 = RIDGE_LAMBDA as f64;

    for k in start..train_len {
        let s = graph.ring[ring_sample_at(graph, k)];
        let fwd = graph.forward(&s.x);
        let r = (s.y - fwd.y_norm) as f64;
        let v0 = match ports[0] {
            PortRef::Raw(f) => s.x[(f as usize).min(D - 1)] as f64,
            PortRef::Node(src) => fwd.out[src as usize] as f64,
            PortRef::Latent(reg) => graph.z[(reg as usize).min(LATENT_DIM - 1)] as f64,
        };
        let v1 = match ports[1] {
            PortRef::Raw(f) => s.x[(f as usize).min(D - 1)] as f64,
            PortRef::Node(src) => fwd.out[src as usize] as f64,
            PortRef::Latent(reg) => graph.z[(reg as usize).min(LATENT_DIM - 1)] as f64,
        };
        match basis {
            BasisId::Linear => {
                num[0] += v0 * r;
                den[0] += v0 * v0;
                num[1] += v1 * r;
                den[1] += v1 * v1;
                num[2] += r;
                den[2] += 1.0;
            }
            BasisId::Product => {
                let prod = (v0 * v1).clamp(-(B_CLAMP as f64), B_CLAMP as f64);
                sum_act_r += prod * r;
                sum_act2 += prod * prod;
                num[2] += r;
                den[2] += 1.0;
            }
            BasisId::Abs => {
                let a = v0.abs();
                sum_act_r += a * r;
                sum_act2 += a * a;
                num[2] += r;
                den[2] += 1.0;
            }
            BasisId::TanhLut => {
                let t = v0.tanh();
                sum_act_r += t * r;
                sum_act2 += t * t;
                num[2] += r;
                den[2] += 1.0;
            }
            BasisId::Threshold => {
                num[0] += v0;
                den[0] += 1.0;
            }
        }
        if graph.z_enabled {
            graph.step_latent(&s.x);
        }
    }

    if graph.z_enabled {
        graph.z = saved_z;
        graph.z_prev = saved_z_prev;
        graph.z_cand = saved_z_cand;
        graph.z_gate = saved_z_gate;
        graph.u_prev = saved_u_prev;
        graph.z_elig_w = saved_ew;
        graph.z_elig_g = saved_eg;
    }
    graph.nodes[idx].active = true;
    let n = &mut graph.nodes[idx];
    match basis {
        BasisId::Linear => {
            for j in 0..(FANIN + 1) {
                n.w[j] = ((num[j] / den[j]) as f32).clamp(-W_MAX, W_MAX);
            }
        }
        BasisId::Product => {
            let scale = (sum_act_r / sum_act2).clamp(-(W_MAX as f64), W_MAX as f64) as f32;
            n.w[0] = scale.clamp(-W_MAX, W_MAX);
            n.w[1] = 0.0;
            n.w[2] = ((num[2] / den[2]) as f32).clamp(-W_MAX, W_MAX);
        }
        BasisId::Abs | BasisId::TanhLut => {
            let scale = (sum_act_r / sum_act2).clamp(-(W_MAX as f64), W_MAX as f64) as f32;
            n.w[0] = scale.clamp(-W_MAX, W_MAX);
            n.w[1] = 0.0;
            n.w[2] = 0.0;
        }
        BasisId::Threshold => {
            // Set bias to negative mean activation so split sits near data median.
            let mean_v0 = (num[0] / den[0]) as f32;
            n.w[0] = 1.0;
            n.w[1] = 0.0;
            n.w[2] = (-mean_v0).clamp(-W_MAX, W_MAX);
        }
    }
}

/// Spawn a `Threshold` split node anchored on `feature_idx` using recent ring data.
pub fn split_region(graph: &mut Graph, feature_idx: u8, centroid: [f32; D]) -> Option<usize> {
    let f = feature_idx.min((D - 1) as u8);
    spawn_feature(
        graph,
        BasisId::Threshold,
        [PortRef::Raw(f), PortRef::Raw(f)],
        centroid,
    )
}

/// Add a deduplicated, acyclicity-preserving edge `src -> dst` and wire `dst`'s
/// second port to `PortRef::Node(src)` if `dst` is a non-backbone node.
pub fn add_edge_op(graph: &mut Graph, src: u8, dst: u8) -> bool {
    let d = dst as usize;
    if d >= MAX_NODES || !graph.nodes[d].active || graph.nodes[d].is_backbone {
        return false;
    }
    if !graph.add_edge_checked(src, dst) {
        return false;
    }
    graph.nodes[d].ports[1] = PortRef::Node(src);
    true
}

/// Returns true iff `centroid` is within L2 distance `0.1` (dist2 <= 0.01) of any sample in `ring`.
fn centroid_near_ring(graph: &Graph, centroid: &[f32; D]) -> bool {
    let len = graph.ring_len as usize;
    for k in 0..len {
        let s = graph.ring[ring_sample_at(graph, k)];
        let mut d2 = 0.0f64;
        for i in 0..D {
            let diff = (centroid[i] - s.x[i]) as f64;
            d2 += diff * diff;
        }
        if d2 <= 0.01 {
            return true;
        }
    }
    false
}

/// Find the lowest-utility non-backbone node that meets ALL CBP reclaim criteria
/// (protects young nodes, active nodes, dormant specialists with `u >= THETA_LOW`,
/// historically valuable nodes with `hist_probe_score >= THETA_PROBE`, and ring-proximate nodes).
pub fn find_reclaimable_node(graph: &Graph) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for i in BACKBONE_NODES..MAX_NODES {
        let n = &graph.nodes[i];
        if !n.active || n.is_backbone {
            continue;
        }
        let dormant = graph.tick.saturating_sub(n.last_active_tick);
        if n.age < MATURITY_TICKS
            || n.active_age < MATURITY_ACTIVE
            || n.utility >= THETA_LOW
            || dormant < DORMANT_RECLAIM
            || n.hist_probe_score >= THETA_PROBE
        {
            continue;
        }
        if centroid_near_ring(graph, &n.centroid) {
            continue;
        }
        match best {
            None => best = Some((i, n.utility)),
            Some((_, bu)) if n.utility < bu => best = Some((i, n.utility)),
            _ => {}
        }
    }
    best.map(|(idx, _)| idx)
}

/// Reclaim one dead low-utility node back to the arena free-list.
pub fn recycle_low_utility(graph: &mut Graph) -> Option<usize> {
    let idx = find_reclaimable_node(graph)?;
    if graph.free_node(idx) {
        Some(idx)
    } else {
        None
    }
}
