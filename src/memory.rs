//! Tier 2 deconsolidatable plasticity gating and Tier 3 self-contained
//! episodic Skill Bank (`MotifPort::{Raw, Local}` — zero raw slot aliasing).

use crate::graph::{Graph, MotifNode, MotifPort, PortRef, SkillMotif, BACKBONE_NODES};
use crate::{ALPHA_MAX, ALPHA_MIN, D, FANIN, MATURITY_TICKS, MAX_NODES, SKILL_BANK_CAP};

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
                PortRef::Node(_) => MotifPort::Raw(0),
            };
        }
        let mut c_ports = [MotifPort::Raw(0); FANIN];
        for k in 0..FANIN {
            c_ports[k] = match n.ports[k] {
                PortRef::Raw(f) => MotifPort::Raw(f),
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
