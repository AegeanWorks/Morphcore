//! Tier 2 deconsolidatable plasticity gating and Tier 3 self-contained
//! episodic Skill Bank (`MotifPort::{Raw, Local}` — zero raw slot aliasing).

use crate::graph::{BasisId, Graph, MotifNode, MotifPort, PortRef, SkillMotif, BACKBONE_NODES};
use crate::{ALPHA_MAX, ALPHA_MIN, D, FANIN, LATENT_DIM, MATURITY_TICKS, MAX_NODES, SKILL_BANK_CAP};

/// Update Tier 2 deconsolidatable plasticity resistance for mature non-backbone nodes.
/// Proven low-error nodes build resistance (up to 4.0); sustained high error decays
/// resistance down to 0.1 so they deconsolidate instead of ossifying.
pub fn update_consolidation(graph: &mut Graph) {
    for i in BACKBONE_NODES..MAX_NODES {
        let n = &mut graph.nodes[i];
        if !n.active || n.age < MATURITY_TICKS {
            continue;
        }
        let base = n.baseline_err_ema.max(0.05);
        if n.err_ema > 2.0 * base {
            n.resistance = (n.resistance * 0.99).max(0.1);
        } else if n.err_ema <= base {
            n.resistance = (n.resistance + 0.02).min(4.0);
        }
    }
}

#[inline]
fn same_motif_ports(basis: BasisId, a: [MotifPort; FANIN], b: [MotifPort; FANIN]) -> bool {
    if a == b {
        return true;
    }
    matches!(basis, BasisId::Product | BasisId::Linear) && a[0] == b[1] && a[1] == b[0]
}

fn same_motif_structure(a: &SkillMotif, b: &SkillMotif) -> bool {
    if a.node_count != b.node_count || a.edge_count != b.edge_count {
        return false;
    }
    for i in 0..(a.node_count as usize).min(2) {
        if a.nodes[i].basis != b.nodes[i].basis
            || !same_motif_ports(a.nodes[i].basis, a.nodes[i].ports, b.nodes[i].ports)
        {
            return false;
        }
    }
    true
}

/// Archive an active non-backbone node (and its optional depth-0 parent) into the
/// embedded Skill Bank as a self-contained 1-2 node `SkillMotif` with zero raw slot refs.
pub fn archive_node_to_bank(graph: &mut Graph, idx: usize, probe_score: f32) -> bool {
    if idx < BACKBONE_NODES || idx >= MAX_NODES || !graph.nodes[idx].active {
        return false;
    }
    let n = graph.nodes[idx];

    // Check if `n` references a live depth-0 node (pack as a 2-node self-contained motif).
    let mut parent_slot: Option<usize> = None;
    for p in n.ports {
        if let PortRef::Node(src) = p {
            let s = src as usize;
            if s < MAX_NODES && graph.nodes[s].active && graph.nodes[s].depth == 0 {
                parent_slot = Some(s);
                break;
            }
        }
    }

    let mut motif = SkillMotif::empty();
    motif.active = true;
    motif.centroid = n.centroid;
    motif.probe_score = probe_score;
    motif.created_tick = graph.tick;

    if let Some(ps) = parent_slot {
        let pn = graph.nodes[ps];
        let mut p_ports = [MotifPort::Raw(0); FANIN];
        for k in 0..FANIN {
            p_ports[k] = match pn.ports[k] {
                PortRef::Raw(f) => MotifPort::Raw(f),
                PortRef::Latent(r) => MotifPort::Latent(r),
                PortRef::Node(_) => MotifPort::Raw(0),
            };
        }
        let mut c_ports = [MotifPort::Raw(0); FANIN];
        for k in 0..FANIN {
            c_ports[k] = match n.ports[k] {
                PortRef::Raw(f) => MotifPort::Raw(f),
                PortRef::Latent(r) => MotifPort::Latent(r),
                PortRef::Node(s) if s as usize == ps => MotifPort::Local(0),
                PortRef::Node(_) => MotifPort::Raw(0),
            };
        }
        motif.node_count = 2;
        motif.edge_count = 1;
        motif.internal_edge = (0, 1);
        motif.nodes[0] = MotifNode {
            basis: pn.basis,
            ports: p_ports,
            w: pn.w,
            alpha_init: (pn.alpha[0] as f32).clamp(ALPHA_MIN as f32, ALPHA_MAX as f32),
        };
        motif.nodes[1] = MotifNode {
            basis: n.basis,
            ports: c_ports,
            w: n.w,
            alpha_init: (n.alpha[0] as f32).clamp(ALPHA_MIN as f32, ALPHA_MAX as f32),
        };
    } else {
        let mut c_ports = [MotifPort::Raw(0); FANIN];
        for k in 0..FANIN {
            c_ports[k] = match n.ports[k] {
                PortRef::Raw(f) => MotifPort::Raw(f),
                PortRef::Latent(r) => MotifPort::Latent(r),
                PortRef::Node(_) => return false, // cannot self-contain depth-2 without parent
            };
        }
        motif.node_count = 1;
        motif.edge_count = 0;
        motif.nodes[0] = MotifNode {
            basis: n.basis,
            ports: c_ports,
            w: n.w,
            alpha_init: (n.alpha[0] as f32).clamp(ALPHA_MIN as f32, ALPHA_MAX as f32),
        };
    }

    // Deduplicate by canonical structure so repeated archiving of the same motif
    // never floods the 16-slot Skill Bank and evicts genuinely diverse skills.
    for existing in graph.skills.iter_mut() {
        if existing.active && same_motif_structure(existing, &motif) {
            motif.probe_score = existing.probe_score.max(motif.probe_score);
            *existing = motif;
            return true;
        }
    }

    // Insert into an empty bank slot or replace lowest probe_score slot.
    let mut target = None;
    for (slot, existing) in graph.skills.iter().enumerate() {
        if !existing.active {
            target = Some(slot);
            break;
        }
    }
    let slot = match target {
        Some(s) => {
            graph.skill_count = (graph.skill_count + 1).min(SKILL_BANK_CAP as u8);
            s
        }
        None => {
            let mut worst = 0usize;
            for s in 1..SKILL_BANK_CAP {
                if graph.skills[s].probe_score < graph.skills[worst].probe_score {
                    worst = s;
                }
            }
            if probe_score < graph.skills[worst].probe_score {
                return false;
            }
            worst
        }
    };
    graph.skills[slot] = motif;
    true
}

/// Recall the closest archived motif to `centroid` from the embedded Skill Bank,
/// allocating fresh slot(s) and re-binding `Raw`/`Local` ports with zero aliasing.
pub fn recall_best_from_bank(graph: &mut Graph, centroid: &[f32; D]) -> Option<usize> {
    if graph.skill_count == 0 {
        return None;
    }
    let mut best_slot: Option<(usize, f64)> = None;
    for (i, m) in graph.skills.iter().enumerate() {
        if !m.active || m.node_count == 0 || (graph.free_node_count as usize) < m.node_count as usize
        {
            continue;
        }
        let mut d2 = 0.0f64;
        for k in 0..D {
            let diff = (m.centroid[k] - centroid[k]) as f64;
            d2 += diff * diff;
        }
        match best_slot {
            None => best_slot = Some((i, d2)),
            Some((_, bd)) if d2 < bd => best_slot = Some((i, d2)),
            _ => {}
        }
    }
    let (slot, _) = best_slot?;
    let motif = graph.skills[slot];

    let mut allocated = [0usize; 2];
    for k in 0..(motif.node_count as usize) {
        allocated[k] = graph.alloc_node()?;
    }

    for k in 0..(motif.node_count as usize) {
        let mn = motif.nodes[k];
        let mut ports = [PortRef::Raw(0); FANIN];
        let mut depth = 0u8;
        for p_idx in 0..FANIN {
            ports[p_idx] = match mn.ports[p_idx] {
                MotifPort::Raw(f) => PortRef::Raw(f.min((D - 1) as u8)),
                MotifPort::Latent(r) => PortRef::Latent(r.min((LATENT_DIM - 1) as u8)),
                MotifPort::Local(l) => {
                    let src = allocated[(l as usize).min(k)];
                    depth = (graph.nodes[src].depth + 1).min(2);
                    PortRef::Node(src as u8)
                }
            };
        }
        let dst = allocated[k];
        let n = &mut graph.nodes[dst];
        n.depth = depth;
        n.basis = mn.basis;
        n.is_backbone = false;
        n.ports = ports;
        n.centroid = motif.centroid;
        n.w = mn.w;
        let a = (mn.alpha_init as f64).clamp(ALPHA_MIN, ALPHA_MAX);
        n.alpha = [a; FANIN + 1];
        n.h = [0.0; FANIN + 1];
        n.v = [0.0; FANIN + 1];
        n.err_ema = graph.global_err_ema.max(0.05) * 0.8;
        n.baseline_err_ema = n.err_ema;
        n.last_active_tick = graph.tick;
        n.hist_probe_score = motif.probe_score;

        for p in ports {
            if let PortRef::Node(src) = p {
                let _ = graph.add_edge_checked(src, dst as u8);
            }
        }
    }

    Some(allocated[(motif.node_count as usize) - 1])
}

/// Evaluate a `SkillMotif`'s output on one normalized input vector `x` without mutating `graph`.
fn eval_motif_output(motif: &SkillMotif, x: &[f32; D], z: &[f32; LATENT_DIM]) -> f32 {
    use crate::graph::BasisId;
    use crate::lut::tanh_lut;
    use crate::B_CLAMP;

    let mut local_out = [0.0f32; 2];
    for k in 0..(motif.node_count as usize).min(2) {
        let mn = motif.nodes[k];
        let mut v = [0.0f32; FANIN];
        for p_idx in 0..FANIN {
            v[p_idx] = match mn.ports[p_idx] {
                MotifPort::Raw(f) => x[(f as usize).min(D - 1)],
                MotifPort::Latent(r) => z[(r as usize).min(LATENT_DIM - 1)],
                MotifPort::Local(l) => local_out[(l as usize).min(k)],
            };
        }
        let s0 = (mn.w[0] * v[0]).clamp(-B_CLAMP, B_CLAMP);
        let s1 = (mn.w[1] * v[1]).clamp(-B_CLAMP, B_CLAMP);
        let b = mn.w[2].clamp(-B_CLAMP, B_CLAMP);
        let raw = match mn.basis {
            BasisId::Linear => s0 + s1 + b,
            BasisId::Abs => (s0 + b).abs(),
            BasisId::TanhLut => tanh_lut(s0 + b),
            BasisId::Product => mn.w[0] * (v[0] * v[1]).clamp(-B_CLAMP, B_CLAMP) + b,
            BasisId::Threshold => {
                if s0 + b >= 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            BasisId::Sin => (mn.w[0] * v[0] + b).sin(),
        };
        local_out[k] = if raw.is_finite() {
            raw.clamp(-B_CLAMP, B_CLAMP)
        } else {
            0.0
        };
    }
    local_out[(motif.node_count as usize).saturating_sub(1).min(1)]
}

/// Recall the archived `SkillMotif` that best reduces the current unexplained residual
/// over `ring`'s train slice (handles overlapping-x regime revisits where centroid distance
/// alone cannot distinguish regimes). Falls back to centroid recall if `ring` is too short.
pub fn recall_best_by_residual(graph: &mut Graph, centroid: &[f32; D]) -> Option<usize> {
    use crate::plasticity::ring_sample_at;
    use crate::SHADOW_WINDOW;

    if graph.skill_count == 0 {
        return None;
    }
    let len = graph.ring_len as usize;
    if len <= SHADOW_WINDOW {
        return recall_best_from_bank(graph, centroid);
    }
    let train_len = len - SHADOW_WINDOW;
    let start = train_len.saturating_sub(16);

    let mut xs = [[0.0f32; D]; 16];
    let mut rs = [0.0f64; 16];
    let mut n_s = 0usize;
    for k in start..train_len {
        let s = graph.ring[ring_sample_at(graph, k)];
        let fwd = graph.forward(&s.x);
        let r = (s.y - fwd.y_norm) as f64;
        if n_s < 16 {
            xs[n_s] = s.x;
            rs[n_s] = r;
            n_s += 1;
        }
    }
    recall_best_by_residual_cached(graph, centroid, &xs[..n_s], &rs[..n_s])
}

/// Recall the archived `SkillMotif` that best reduces precomputed train-slice residuals
/// `(xs, rs)` without re-running `forward()` (100% bit-identical to `recall_best_by_residual`).
pub fn recall_best_by_residual_cached(
    graph: &mut Graph,
    centroid: &[f32; D],
    xs: &[[f32; D]],
    rs: &[f64],
) -> Option<usize> {
    if graph.skill_count == 0 {
        return None;
    }
    let n_s = xs.len().min(rs.len());
    if n_s == 0 {
        return recall_best_from_bank(graph, centroid);
    }
    let mut base_se = 0.0f64;
    for &r in &rs[..n_s] {
        base_se += r * r;
    }

    let mut best_slot: Option<(usize, f64)> = None;
    for (i, m) in graph.skills.iter().enumerate() {
        if !m.active || m.node_count == 0 || (graph.free_node_count as usize) < m.node_count as usize
        {
            continue;
        }
        let mut se = 0.0f64;
        for k in 0..n_s {
            let mo = eval_motif_output(m, &xs[k], &graph.z) as f64;
            let e = rs[k] - mo;
            se += e * e;
        }
        if se < base_se {
            match best_slot {
                None => best_slot = Some((i, se)),
                Some((_, bse)) if se < bse => best_slot = Some((i, se)),
                _ => {}
            }
        }
    }

    let (slot, _) = match best_slot {
        Some(v) => v,
        None => return recall_best_from_bank(graph, centroid),
    };
    let motif = graph.skills[slot];

    let mut allocated = [0usize; 2];
    for k in 0..(motif.node_count as usize) {
        allocated[k] = graph.alloc_node()?;
    }

    for k in 0..(motif.node_count as usize) {
        let mn = motif.nodes[k];
        let mut ports = [PortRef::Raw(0); FANIN];
        let mut depth = 0u8;
        for p_idx in 0..FANIN {
            ports[p_idx] = match mn.ports[p_idx] {
                MotifPort::Raw(f) => PortRef::Raw(f.min((D - 1) as u8)),
                MotifPort::Latent(r) => PortRef::Latent(r.min((LATENT_DIM - 1) as u8)),
                MotifPort::Local(l) => {
                    let src = allocated[(l as usize).min(k)];
                    depth = (graph.nodes[src].depth + 1).min(2);
                    PortRef::Node(src as u8)
                }
            };
        }
        let dst = allocated[k];
        let n = &mut graph.nodes[dst];
        n.depth = depth;
        n.basis = mn.basis;
        n.is_backbone = false;
        n.ports = ports;
        n.centroid = *centroid;
        n.w = mn.w;
        let a = (mn.alpha_init as f64).clamp(ALPHA_MIN, ALPHA_MAX);
        n.alpha = [a; FANIN + 1];
        n.h = [0.0; FANIN + 1];
        n.v = [0.0; FANIN + 1];
        n.err_ema = graph.global_err_ema.max(0.05) * 0.6;
        n.baseline_err_ema = n.err_ema;
        n.last_active_tick = graph.tick;
        n.hist_probe_score = motif.probe_score;

        for p in ports {
            if let PortRef::Node(src) = p {
                let _ = graph.add_edge_checked(src, dst as u8);
            }
        }
    }

    Some(allocated[(motif.node_count as usize) - 1])
}
