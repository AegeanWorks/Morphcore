//! Human-readable DAG-to-Math & English brain narrator (`morphcore inspect`).
//! Lives strictly outside the hot path (`+0 B` added to `Graph`).

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::graph::{BasisId, Graph, MotifPort, PortRef, SkillMotif, BACKBONE_NODES};
use crate::typed_input::TypedInput;
use crate::{D, EXTRA_HEADS, LATENT_DIM, MAX_HEADS, MAX_NODES, SKILL_BANK_CAP};

/// Session-level human-readable feature/target names (`+0 B` in `Graph`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FeatureSchema {
    pub features: [String; D],
    pub target: String,
    /// Optional typed-input layout declared via `serve`'s `schema` op (`+0 B` in Graph).
    pub typed: TypedInput,
}

impl FeatureSchema {
    pub fn default_indexed() -> Self {
        Self {
            features: core::array::from_fn(|i| format!("x{i}")),
            target: "y".to_string(),
            typed: TypedInput::default(),
        }
    }

    /// Bind human-readable names to leading features `0..names.len().min(D)` and optional target.
    pub fn bind(&mut self, names: &[&str], target: Option<&str>) {
        for (i, &name) in names.iter().take(D).enumerate() {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                self.features[i] = trimmed.to_string();
            }
        }
        if let Some(t) = target {
            let trimmed = t.trim();
            if !trimmed.is_empty() {
                self.target = trimmed.to_string();
            }
        }
    }

    /// Resolve a feature name (case-insensitive) or `x0..x7` alias to its column index.
    pub fn resolve_feature(&self, name: &str) -> Option<usize> {
        let key = name.trim();
        for (i, f) in self.features.iter().enumerate() {
            if f.eq_ignore_ascii_case(key) {
                return Some(i);
            }
        }
        if let Some(rest) = key.strip_prefix('x').or_else(|| key.strip_prefix('X')) {
            if let Ok(idx) = rest.parse::<usize>() {
                if idx < D {
                    return Some(idx);
                }
            }
        }
        None
    }

    #[inline]
    pub fn feature_name(&self, idx: usize) -> &str {
        &self.features[idx.min(D - 1)]
    }

    /// Returns true iff all feature names and target are still default `x0..x7 -> y`
    /// and no typed input layout is declared.
    pub fn is_default(&self) -> bool {
        self.target == "y"
            && self.typed.is_empty()
            && self
                .features
                .iter()
                .enumerate()
                .all(|(i, f)| f == &format!("x{i}"))
    }

    /// Sidecar path `<snap>.schema` alongside a `.mcrp` snapshot (`+0 B` in `Graph`).
    pub fn sidecar_path(snap: &Path) -> PathBuf {
        let mut s = snap.as_os_str().to_os_string();
        s.push(".schema");
        PathBuf::from(s)
    }

    /// Atomically persist custom feature/target names to `<snap>.schema` (temp + fsync + rename).
    /// Skips writing if schema is still default.
    pub fn save_sidecar(&self, snap: &Path) -> Result<(), String> {
        if self.is_default() {
            return Ok(());
        }
        let sidecar = Self::sidecar_path(snap);
        let tmp = sidecar.with_extension("tmp_schema");
        let mut body = String::new();
        for f in &self.features {
            body.push_str(f);
            body.push('\n');
        }
        body.push_str(&self.target);
        body.push('\n');
        for line in self.typed.serialize_lines() {
            body.push_str(&line);
            body.push('\n');
        }
        {
            let mut f = File::create(&tmp).map_err(|e| format!("Failed creating schema temp: {e}"))?;
            f.write_all(body.as_bytes()).map_err(|e| e.to_string())?;
            f.sync_all().map_err(|e| e.to_string())?;
        }
        if sidecar.exists() {
            let _ = fs::remove_file(&sidecar);
        }
        fs::rename(&tmp, &sidecar).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("Failed finalizing schema sidecar: {e}")
        })?;
        Ok(())
    }

    /// Load optional `<snap>.schema` sidecar if present; falls back to `x0..x7 -> y`.
    pub fn load_sidecar(snap: &Path) -> Self {
        let sidecar = Self::sidecar_path(snap);
        let Ok(text) = fs::read_to_string(&sidecar) else {
            return Self::default_indexed();
        };
        let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        let mut schema = Self::default_indexed();
        if lines.len() >= D {
            schema.bind(&lines[..D], lines.get(D).copied());
        }
        // Optional `@type` lines (P11 M1 typed input layout) follow the target line.
        if lines.len() > D + 1 {
            let mut typed = TypedInput::default();
            let mut ok = true;
            for line in &lines[D + 1..] {
                match TypedInput::parse_line(line, &mut schema.features) {
                    Ok(Some(field)) => typed.fields.push(field),
                    Ok(None) => {}
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                schema.typed = typed;
            } else {
                schema = Self::default_indexed();
            }
        }
        schema
    }
}

impl Default for FeatureSchema {
    fn default() -> Self {
        Self::default_indexed()
    }
}

/// Escape a string for safe inclusion inside a JSON string literal.
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

/// Map an epistemic uncertainty scalar into a human-readable confidence tier.
pub fn confidence_label(uncertainty: f32) -> &'static str {
    if !uncertainty.is_finite() || uncertainty >= 1.25 {
        "low (OOD)"
    } else if uncertainty >= 0.55 {
        "medium"
    } else {
        "high"
    }
}

/// Format a node's standardized-space mathematical expression (recursively up to depth 2).
pub fn format_node_formula(graph: &Graph, idx: usize, schema: &FeatureSchema) -> String {
    format_node_inner(graph, idx, schema, 0)
}

fn format_port(graph: &Graph, port: PortRef, schema: &FeatureSchema, depth: u8) -> String {
    match port {
        PortRef::Raw(f) => schema.feature_name(f as usize).to_string(),
        PortRef::Latent(r) => format!("z{r}"),
        PortRef::Node(src) => {
            let s = src as usize;
            if depth >= 2 || s >= MAX_NODES || !graph.nodes[s].active {
                format!("n{s}")
            } else {
                format!("({})", format_node_inner(graph, s, schema, depth + 1))
            }
        }
    }
}

fn format_node_inner(graph: &Graph, idx: usize, schema: &FeatureSchema, depth: u8) -> String {
    if idx >= MAX_NODES || !graph.nodes[idx].active {
        return "0".to_string();
    }
    let n = &graph.nodes[idx];
    let p0 = format_port(graph, n.ports[0], schema, depth);
    let p1 = format_port(graph, n.ports[1], schema, depth);
    let (w0, w1, b) = (n.w[0], n.w[1], n.w[2]);
    match n.basis {
        BasisId::Linear => {
            if n.is_backbone && idx > 0 {
                format!("{w0:+.3}*{p0} {w1:+.3}*{p1}")
            } else {
                format!("{w0:+.3}*{p0} {w1:+.3}*{p1} {b:+.3}")
            }
        }
        BasisId::Product => format!("{w0:+.3}*({p0}*{p1}) {b:+.3}"),
        BasisId::Abs => format!("|{w0:+.3}*{p0} {b:+.3}|"),
        BasisId::TanhLut => format!("tanh({w0:+.3}*{p0} {b:+.3})"),
        BasisId::Threshold => format!("if ({w0:+.3}*{p0} {b:+.3}) >= 0 then 1 else 0"),
        BasisId::Sin => format!("sin({w0:+.3}*{p0} {b:+.3})"),
    }
}

/// Format an archived 1-node or 2-node self-contained Skill Bank motif.
pub fn format_motif_formula(motif: &SkillMotif, schema: &FeatureSchema) -> String {
    if !motif.active || motif.node_count == 0 {
        return String::new();
    }
    let fmt_mp = |mp: MotifPort, local0: Option<&str>| -> String {
        match mp {
            MotifPort::Raw(f) => schema.feature_name(f as usize).to_string(),
            MotifPort::Latent(r) => format!("z{r}"),
            MotifPort::Local(_) => local0.unwrap_or("m0").to_string(),
        }
    };
    let fmt_mn = |mn: &crate::graph::MotifNode, local0: Option<&str>| -> String {
        let p0 = fmt_mp(mn.ports[0], local0);
        let p1 = fmt_mp(mn.ports[1], local0);
        let (w0, w1, b) = (mn.w[0], mn.w[1], mn.w[2]);
        match mn.basis {
            BasisId::Linear => format!("{w0:+.3}*{p0} {w1:+.3}*{p1} {b:+.3}"),
            BasisId::Product => format!("{w0:+.3}*({p0}*{p1}) {b:+.3}"),
            BasisId::Abs => format!("|{w0:+.3}*{p0} {b:+.3}|"),
            BasisId::TanhLut => format!("tanh({w0:+.3}*{p0} {b:+.3})"),
            BasisId::Threshold => format!("if ({w0:+.3}*{p0} {b:+.3}) >= 0 then 1 else 0"),
            BasisId::Sin => format!("sin({w0:+.3}*{p0} {b:+.3})"),
        }
    };
    let s0 = fmt_mn(&motif.nodes[0], None);
    if motif.node_count >= 2 {
        let wrapped = format!("({s0})");
        fmt_mn(&motif.nodes[1], Some(&wrapped))
    } else {
        s0
    }
}

#[derive(Clone, Debug)]
pub struct NodeContribution {
    pub node_idx: usize,
    pub is_backbone: bool,
    pub depth: u8,
    pub formula: String,
    pub contrib_norm: f32,
    pub contrib_raw: f64,
}

#[derive(Clone, Debug)]
pub struct PredictionTrace {
    pub y_hat: f32,
    pub y_hat_vec: [f32; MAX_HEADS],
    pub uncertainty: f32,
    pub confidence: &'static str,
    pub mu_y: f64,
    pub std_y: f64,
    pub contributions: Vec<NodeContribution>,
}

/// Explain a prediction on raw input `x` with a single trunk forward pass, returning
/// exact unscaled per-node contributions such that `mu_y + sum(contrib_raw) == y_hat`
/// (when unclamped and scalar).
pub fn explain_prediction(
    graph: &Graph,
    x: &[f32; D],
    schema: &FeatureSchema,
) -> PredictionTrace {
    let x_norm = graph.scaler.normalize_x(x);
    let fwd = graph.forward(&x_norm);
    let k = (graph.head_dim as usize).clamp(1, MAX_HEADS);
    let y_norm = graph.readout_multi(&fwd);
    let mut y_hat_vec = [0.0f32; MAX_HEADS];
    for h in 0..k {
        y_hat_vec[h] = graph.unscale_y_head(h, y_norm[h]);
    }
    let rls_on = graph.rls_enabled && graph.head_dim <= 1;
    if rls_on {
        y_hat_vec[0] = graph.scaler.unscale_y(graph.rls_predict_norm(&x_norm, &fwd));
    }
    let hedge_on = !graph.rls_enabled && graph.head_dim <= 1 && graph.hedge_w > 0.0;
    let mut hedge_delta_norm = 0.0f64;
    if hedge_on {
        let y_blend = (1.0 - graph.hedge_w) * fwd.y_norm
            + graph.hedge_w * graph.rls_predict_norm(&x_norm, &fwd);
        y_hat_vec[0] = graph.scaler.unscale_y(y_blend);
        hedge_delta_norm = (y_blend - fwd.y_norm) as f64;
    }
    let y_hat = y_hat_vec[0];
    let uncertainty = graph.uncertainty_from_forward(&fwd, x, &x_norm);
    let mu_y = graph.scaler.mu_y;
    let std_y = graph.scaler.std_y();
    let multi_head = graph.head_dim > 1;

    let mut contributions = Vec::new();
    for i in 0..MAX_NODES {
        if fwd.selected[i] && graph.nodes[i].active {
            let w0 = if multi_head { graph.head_w[0][i] as f64 } else { 1.0 };
            let cn = (fwd.out[i] as f64) * w0;
            contributions.push(NodeContribution {
                node_idx: i,
                is_backbone: graph.nodes[i].is_backbone,
                depth: graph.nodes[i].depth,
                formula: format_node_formula(graph, i, schema),
                contrib_norm: cn as f32,
                contrib_raw: cn * std_y,
            });
        }
    }
    if rls_on {
        let delta_norm = (graph.rls_predict_norm(&x_norm, &fwd) - fwd.y_norm) as f64;
        contributions.push(NodeContribution {
            node_idx: MAX_NODES,
            is_backbone: false,
            depth: 0,
            formula: "rls-readout(8 inputs + 3 activations + bias)".to_string(),
            contrib_norm: delta_norm as f32,
            contrib_raw: delta_norm * std_y,
        });
    }
    if hedge_on && hedge_delta_norm != 0.0 {
        contributions.push(NodeContribution {
            node_idx: MAX_NODES,
            is_backbone: false,
            depth: 0,
            formula: "hedge-blend(backbone + RLS readout)".to_string(),
            contrib_norm: hedge_delta_norm as f32,
            contrib_raw: hedge_delta_norm * std_y,
        });
    }
    contributions.sort_by(|a, b| {
        b.contrib_raw
            .abs()
            .partial_cmp(&a.contrib_raw.abs())
            .unwrap_or(core::cmp::Ordering::Equal)
    });

    PredictionTrace {
        y_hat,
        y_hat_vec,
        uncertainty,
        confidence: confidence_label(uncertainty),
        mu_y,
        std_y,
        contributions,
    }
}

#[derive(Clone, Debug)]
pub struct NodeSummary {
    pub idx: usize,
    pub is_backbone: bool,
    pub depth: u8,
    pub formula: String,
    pub utility: f64,
    pub err_ema: f64,
    pub active_age: u32,
}

#[derive(Clone, Debug)]
pub struct SkillSummary {
    pub slot: usize,
    pub formula: String,
    pub probe_score: f32,
}

#[derive(Clone, Debug)]
pub struct BrainReport {
    pub tick: u32,
    pub state_bytes: usize,
    pub active_nodes: u8,
    pub specialist_nodes: usize,
    pub max_depth: u8,
    pub committed_mutations: u32,
    pub skill_count: u8,
    pub ring_len: u8,
    pub global_err_ema: f64,
    pub cusum: f64,
    pub mu_y: f64,
    pub std_y: f64,
    pub z_enabled: bool,
    pub z_state: [f32; LATENT_DIM],
    pub head_dim: u8,
    pub head_err_ema: [f64; EXTRA_HEADS],
    pub raw_dim: u8,
    pub raw_encoder_active: bool,
    pub raw_selected: bool,
    pub raw_sel: [u8; D],
    pub rls_enabled: bool,
    pub unc_q: f32,
    pub target_name: String,
    pub nodes: Vec<NodeSummary>,
    pub skills: Vec<SkillSummary>,
    pub summary: String,
}

/// Build a full human-readable & JSON-serializable report of the live `Graph`.
pub fn narrate_graph(graph: &Graph, schema: &FeatureSchema) -> BrainReport {
    let mut nodes = Vec::new();
    let mut max_depth = 0u8;
    let mut specialist_nodes = 0usize;

    for i in 0..MAX_NODES {
        let n = &graph.nodes[i];
        if !n.active {
            continue;
        }
        max_depth = max_depth.max(n.depth);
        if i >= BACKBONE_NODES && !n.is_backbone {
            specialist_nodes += 1;
        }
        nodes.push(NodeSummary {
            idx: i,
            is_backbone: n.is_backbone,
            depth: n.depth,
            formula: format_node_formula(graph, i, schema),
            utility: n.utility,
            err_ema: n.err_ema,
            active_age: n.active_age,
        });
    }

    let mut skills = Vec::new();
    for (slot, m) in graph.skills.iter().enumerate().take(SKILL_BANK_CAP) {
        if m.active && m.node_count > 0 {
            skills.push(SkillSummary {
                slot,
                formula: format_motif_formula(m, schema),
                probe_score: m.probe_score,
            });
        }
    }

    let summary = format!(
        "MorphCore ({} B, tick {}) predicting '{}' with {} active nodes ({} learned specialists, max depth {}), {} structural mutations, and {} archived skills.",
        core::mem::size_of::<Graph>(),
        graph.tick,
        schema.target,
        graph.node_count,
        specialist_nodes,
        max_depth,
        graph.committed_mutations,
        graph.skill_count
    );

    BrainReport {
        tick: graph.tick,
        state_bytes: core::mem::size_of::<Graph>(),
        active_nodes: graph.node_count,
        specialist_nodes,
        max_depth,
        committed_mutations: graph.committed_mutations,
        skill_count: graph.skill_count,
        ring_len: graph.ring_len,
        global_err_ema: graph.global_err_ema,
        cusum: graph.cusum,
        mu_y: graph.scaler.mu_y,
        std_y: graph.scaler.std_y(),
        z_enabled: graph.z_enabled,
        z_state: graph.z,
        head_dim: graph.head_dim,
        head_err_ema: graph.head_err_ema,
        raw_dim: graph.raw_dim,
        raw_encoder_active: graph.raw_encoder_active(),
        raw_selected: graph.raw_selected,
        raw_sel: graph.raw_sel,
        rls_enabled: graph.rls_enabled,
        unc_q: graph.unc_q,
        target_name: schema.target.clone(),
        nodes,
        skills,
        summary,
    }
}

impl BrainReport {
    /// Render a crisp human-readable report for terminal output or `chat`.
    pub fn render_text(&self) -> String {
        let mut out = String::new();
        out.push_str(&self.summary);
        out.push_str(&format!(
            "\nScaler: {} = {:.4} + {:.4} * z_sum | err_ema={:.4} | cusum={:.2} | ring={}/64\n",
            self.target_name, self.mu_y, self.std_y, self.global_err_ema, self.cusum, self.ring_len
        ));
        if self.z_enabled {
            out.push_str(&format!(
                "Working Memory (z): [z0={:+.3}, z1={:+.3}, z2={:+.3}, z3={:+.3}]\n",
                self.z_state[0], self.z_state[1], self.z_state[2], self.z_state[3]
            ));
        }
        if self.head_dim > 1 {
            out.push_str(&format!(
                "Multi-Head Readout: K={} | extra_err_ema=[{:.4}, {:.4}, {:.4}]\n",
                self.head_dim, self.head_err_ema[0], self.head_err_ema[1], self.head_err_ema[2]
            ));
        }
        if self.rls_enabled {
            out.push_str(&format!(
                "RLS Readout: enabled (8 inputs + {} node activations + bias, lambda=0.99)\n",
                crate::RLS_K
            ));
        }
        out.push_str(&format!(
            "Uncertainty Calibration: q={:.4} (target {:.0}% interval coverage, n={})\n",
            self.unc_q,
            crate::UNC_TARGET_COVERAGE * 100.0,
            self.tick
        ));
        if self.raw_encoder_active {
            out.push_str(&format!(
                "Raw Input Encoder: raw_dim={} -> D=8 | selected={:?} | selected_once={}\n",
                self.raw_dim, self.raw_sel, self.raw_selected
            ));
        }
        out.push_str("Active Nodes (standardized z-space):\n");
        for n in &self.nodes {
            let role = if n.is_backbone { "backbone" } else { "specialist" };
            out.push_str(&format!(
                "  [n{:02} {:<10} d={}] {}  (err={:.4}, util={:.3})\n",
                n.idx, role, n.depth, n.formula, n.err_ema, n.utility
            ));
        }
        if !self.skills.is_empty() {
            out.push_str("Archived Skill Bank:\n");
            for s in &self.skills {
                out.push_str(&format!(
                    "  [s{:02} score={:.2}] {}\n",
                    s.slot, s.probe_score, s.formula
                ));
            }
        }
        out
    }

    /// Render a single-line JSON object (zero external deps).
    pub fn render_json(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push_str(&format!(
            "{{\"ok\":true,\"tick\":{},\"state_bytes\":{},\"active_nodes\":{},\"specialist_nodes\":{},\"max_depth\":{},\"mutations\":{},\"skill_count\":{},\"ring_len\":{},\"global_err_ema\":{:.6},\"cusum\":{:.4},\"mu_y\":{:.6},\"std_y\":{:.6},\"z_enabled\":{},\"z\":[{:.5},{:.5},{:.5},{:.5}],\"head_dim\":{},\"head_err_ema\":[{:.6},{:.6},{:.6}],\"raw_dim\":{},\"raw_encoder_active\":{},\"rls_enabled\":{},\"unc_q\":{:.6},\"raw_selected\":{},\"raw_sel\":[{},{},{},{},{},{},{},{}],\"target\":\"{}\",\"summary\":\"{}\",\"nodes\":[",
            self.tick,
            self.state_bytes,
            self.active_nodes,
            self.specialist_nodes,
            self.max_depth,
            self.committed_mutations,
            self.skill_count,
            self.ring_len,
            self.global_err_ema,
            self.cusum,
            self.mu_y,
            self.std_y,
            self.z_enabled,
            self.z_state[0],
            self.z_state[1],
            self.z_state[2],
            self.z_state[3],
            self.head_dim,
            self.head_err_ema[0],
            self.head_err_ema[1],
            self.head_err_ema[2],
            self.raw_dim,
            self.raw_encoder_active,
            self.rls_enabled,
            self.unc_q,
            self.raw_selected,
            self.raw_sel[0],
            self.raw_sel[1],
            self.raw_sel[2],
            self.raw_sel[3],
            self.raw_sel[4],
            self.raw_sel[5],
            self.raw_sel[6],
            self.raw_sel[7],
            json_escape(&self.target_name),
            json_escape(&self.summary)
        ));
        for (i, n) in self.nodes.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"idx\":{},\"backbone\":{},\"depth\":{},\"formula\":\"{}\",\"err_ema\":{:.6},\"utility\":{:.6}}}",
                n.idx,
                n.is_backbone,
                n.depth,
                json_escape(&n.formula),
                n.err_ema,
                n.utility
            ));
        }
        out.push_str("],\"skills\":[");
        for (i, s) in self.skills.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"slot\":{},\"score\":{:.4},\"formula\":\"{}\"}}",
                s.slot,
                s.probe_score,
                json_escape(&s.formula)
            ));
        }
        out.push_str("]}");
        out
    }
}
