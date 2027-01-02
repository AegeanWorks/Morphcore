//! Sparse DAG forward pass, hybrid routing, Jacobi reverse-topological backward pass,
//! bounded Autostep (`f64` traces, exact `f64::exp()`), NaN/Inf firewall, and
//! activation-gated CBP contribution utility.

use crate::graph::{BasisId, Graph, PortRef, BACKBONE_NODES};
use crate::lut::{tanh_lut, tanh_lut_deriv_from_val};
use crate::{
    is_finite_sample, Predictor, ALPHA_FLOOR_YOUNG, ALPHA_MAX, ALPHA_MAX_BACKBONE,
    ALPHA_MAX_YOUNG, ALPHA_MIN, B_CLAMP, D, ETA_UTILITY, E_CLAMP, FANIN, G_MAX, K_SELECT,
    LATENT_DIM, LATENT_IN, LANDING_RECALL_DELAY, MATURITY_TICKS, MAX_HEADS, MAX_NODES, MAX_RAW_IN,
    M_FLOOR, MU, NU,
    HEDGE_ETA, HEDGE_MAX_DOWN, HEDGE_REOPEN_W_SCALE, HEDGE_WARMUP_TICKS, HEDGE_W_MAX, RLS_DIM,
    RLS_K, RLS_LAMBDA, RLS_P_DIAG_MAX, RLS_REOPEN_P_ADD, RLS_REOPEN_RATIO, RLS_REOPEN_W_SCALE,
    PREFILTER_TOP, RESET_UNCERTAINTY_Z, UNC_TARGET_COVERAGE, V_CAP, V_FLOOR, W_MAX,
};

/// Raw observations before the wide-input encoder performs its one-shot relevance selection.
const RAW_SELECT_AT: usize = 24;

/// Result of a forward pass using separate scratch buffers (zero borrow aliasing).
pub struct ForwardPass {
    pub out: [f32; MAX_NODES],
    pub in_vals: [[f32; FANIN]; MAX_NODES],
    pub selected: [bool; MAX_NODES],
    pub y_norm: f32,
}

impl Graph {
    #[inline]
    fn eval_node_basis(basis: BasisId, w: &[f32; FANIN + 1], v0: f32, v1: f32) -> f32 {
        let s0 = (w[0] * v0).clamp(-B_CLAMP, B_CLAMP);
        let s1 = (w[1] * v1).clamp(-B_CLAMP, B_CLAMP);
        let b = w[2].clamp(-B_CLAMP, B_CLAMP);
        let raw = match basis {
            BasisId::Linear => s0 + s1 + b,
            BasisId::Abs => (s0 + b).abs(),
            BasisId::TanhLut => tanh_lut(s0 + b),
            // Single signed scale `w[0] * (v0 * v1) + b` eliminates the `w[0] == w[1]`
            // symmetric saddle point so Product nodes can smoothly flip sign across 0.
            BasisId::Product => w[0] * (v0 * v1).clamp(-B_CLAMP, B_CLAMP) + b,
            BasisId::Threshold => {
                if s0 + b >= 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            // Unit-amplitude sinusoid over the unclamped argument so frequencies
            // `w0 > 1` do not flatten when `|w0 * v0| > B_CLAMP`; `sin` itself is
            // bounded, so the final clamp is a no-op for finite arguments.
            BasisId::Sin => {
                let arg = w[0] * v0 + b;
                if arg.is_finite() {
                    arg.sin()
                } else {
                    0.0
                }
            }
        };
        if raw.is_finite() {
            raw.clamp(-B_CLAMP, B_CLAMP)
        } else {
            0.0
        }
    }

    #[inline]
    fn basis_derivs(basis: BasisId, w: &[f32; FANIN + 1], v0: f32, v1: f32, a: f32) -> (f32, f32, f32) {
        let s0 = (w[0] * v0).clamp(-B_CLAMP, B_CLAMP);
        let s1 = (w[1] * v1).clamp(-B_CLAMP, B_CLAMP);
        let b = w[2].clamp(-B_CLAMP, B_CLAMP);
        match basis {
            BasisId::Linear => (1.0, 1.0, 1.0),
            BasisId::Abs => {
                let z = s0 + b;
                let sgn = if z > 0.0 {
                    1.0
                } else if z < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                (sgn, 0.0, sgn)
            }
            BasisId::TanhLut => {
                let d = tanh_lut_deriv_from_val(a);
                (d, 0.0, d)
            }
            BasisId::Product => (s1, s0, 1.0),
            BasisId::Threshold => (0.0, 0.0, 0.0), // non-trainable split point
            BasisId::Sin => {
                let arg = w[0] * v0 + b;
                let c = if arg.is_finite() { arg.cos() } else { 0.0 };
                (c, 0.0, c) // d/ds0 and d/db both cos(arg)
            }
        }
    }

    /// Hybrid router: always includes the `BACKBONE_NODES` linear backbone, plus up to
    /// `K_SELECT` plastic specialist nodes chosen via top-4 centroid prefilter + lowest EMA error.
    fn select_active(&self, x_norm: &[f32; D]) -> [bool; MAX_NODES] {
        let mut selected = [false; MAX_NODES];
        for i in 0..BACKBONE_NODES {
            if self.nodes[i].active {
                selected[i] = true;
            }
        }
        // Fast path: when only backbone nodes exist, skip scanning 28 inactive slots.
        if (self.node_count as usize) <= BACKBONE_NODES {
            return selected;
        }

        // Prefilter top-PREFILTER_TOP non-backbone active nodes by centroid distance (lowest-idx tie-break).
        let mut top_idx = [usize::MAX; PREFILTER_TOP];
        let mut top_dist = [f64::INFINITY; PREFILTER_TOP];
        let mut top_len = 0usize;

        for i in BACKBONE_NODES..MAX_NODES {
            let n = &self.nodes[i];
            if !n.active {
                continue;
            }
            let d2 = n.dist2(x_norm);
            if top_len < PREFILTER_TOP {
                top_idx[top_len] = i;
                top_dist[top_len] = d2;
                top_len += 1;
            } else {
                // Find worst slot in top_dist.
                let mut worst = 0usize;
                for j in 1..PREFILTER_TOP {
                    if top_dist[j] > top_dist[worst] {
                        worst = j;
                    }
                }
                if d2 < top_dist[worst] {
                    top_idx[worst] = i;
                    top_dist[worst] = d2;
                }
            }
        }

        // From prefiltered candidates, pick up to K_SELECT with lowest err_ema (lowest-idx tie-break).
        let mut chosen = 0usize;
        while chosen < K_SELECT && chosen < top_len {
            let mut best_slot = usize::MAX;
            let mut best_err = f64::INFINITY;
            let mut best_node = usize::MAX;
            for j in 0..top_len {
                let ni = top_idx[j];
                if ni == usize::MAX || selected[ni] {
                    continue;
                }
                let e = self.nodes[ni].err_ema;
                if e < best_err || (e == best_err && ni < best_node) {
                    best_err = e;
                    best_node = ni;
                    best_slot = j;
                }
            }
            if best_slot == usize::MAX {
                break;
            }
            selected[best_node] = true;
            chosen += 1;
        }
        selected
    }

    /// Forward pass over depth 0 -> 1 -> 2 into separate `out[]` buffer (zero aliasing).
    pub fn forward(&self, x_norm: &[f32; D]) -> ForwardPass {
        let mut out = [0.0f32; MAX_NODES];
        let mut in_vals = [[0.0f32; FANIN]; MAX_NODES];
        let mut selected = [false; MAX_NODES];

        // Bit-identical backbone-only fast path (skips 28 inactive slots + depth 1/2 loops).
        if (self.node_count as usize) <= BACKBONE_NODES {
            let mut y_sum = 0.0f64;
            for i in 0..BACKBONE_NODES {
                let n = &self.nodes[i];
                if !n.active {
                    continue;
                }
                selected[i] = true;
                let v0 = match n.ports[0] {
                    PortRef::Raw(f) => x_norm[(f as usize).min(D - 1)],
                    PortRef::Latent(r) => self.z[(r as usize).min(LATENT_DIM - 1)],
                    PortRef::Node(_) => 0.0,
                };
                let v1 = match n.ports[1] {
                    PortRef::Raw(f) => x_norm[(f as usize).min(D - 1)],
                    PortRef::Latent(r) => self.z[(r as usize).min(LATENT_DIM - 1)],
                    PortRef::Node(_) => 0.0,
                };
                in_vals[i] = [v0, v1];
                let a = Self::eval_node_basis(n.basis, &n.w, v0, v1);
                out[i] = a;
                y_sum += a as f64;
            }
            let y_norm = (y_sum as f32).clamp(-B_CLAMP * 4.0, B_CLAMP * 4.0);
            return ForwardPass {
                out,
                in_vals,
                selected,
                y_norm,
            };
        }

        selected = self.select_active(x_norm);
        let mut max_depth = 0u8;
        for i in BACKBONE_NODES..MAX_NODES {
            if selected[i] && self.nodes[i].active {
                max_depth = max_depth.max(self.nodes[i].depth);
            }
        }

        // Mark dependency closure of selected nodes so depth-0/1 providers are evaluated.
        let mut needed = selected;
        if max_depth > 0 {
            for depth in (1u8..=max_depth).rev() {
                for i in 0..MAX_NODES {
                    if self.nodes[i].active && self.nodes[i].depth == depth && needed[i] {
                        for p in self.nodes[i].ports {
                            if let PortRef::Node(src) = p {
                                let s = src as usize;
                                if s < MAX_NODES
                                    && self.nodes[s].active
                                    && self.nodes[s].depth < depth
                                {
                                    needed[s] = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Depth-ordered evaluation: 0 -> max_depth.
        for depth in 0u8..=max_depth {
            for i in 0..MAX_NODES {
                let n = &self.nodes[i];
                if !n.active || n.depth != depth || !needed[i] {
                    continue;
                }
                let mut v = [0.0f32; FANIN];
                for p_idx in 0..FANIN {
                    v[p_idx] = match n.ports[p_idx] {
                        PortRef::Raw(f) => x_norm[(f as usize).min(D - 1)],
                        PortRef::Latent(r) => self.z[(r as usize).min(LATENT_DIM - 1)],
                        PortRef::Node(src) => {
                            let s = src as usize;
                            if s < MAX_NODES && self.nodes[s].active && self.nodes[s].depth < depth
                            {
                                out[s]
                            } else {
                                0.0
                            }
                        }
                    };
                }
                in_vals[i] = v;
                out[i] = Self::eval_node_basis(n.basis, &n.w, v[0], v[1]);
            }
        }

        // Additive residual sum over selected nodes (ascending node-index order).
        let mut y_sum = 0.0f64;
        for i in 0..MAX_NODES {
            if selected[i] && self.nodes[i].active {
                y_sum += out[i] as f64;
            }
        }
        let y_norm = (y_sum as f32).clamp(-B_CLAMP * 4.0, B_CLAMP * 4.0);

        ForwardPass {
            out,
            in_vals,
            selected,
            y_norm,
        }
    }

    /// Jacobi reverse-topological backward pass + bounded Autostep + NaN firewall + CBP utility.
    pub fn backward_and_update(&mut self, fwd: &ForwardPass, y_norm: f32) {
        let r = ((y_norm - fwd.y_norm) as f64).clamp(-8.0, 8.0);

        // 1. Reverse-topological gradient accumulation (depth 2 -> 1 -> 0).
        let mut upstream = [0.0f32; MAX_NODES];
        let mut upstream_z = [0.0f64; LATENT_DIM];
        let mut phi = [[0.0f32; FANIN + 1]; MAX_NODES];

        let backbone_only = (self.node_count as usize) <= BACKBONE_NODES;
        let active_limit = if backbone_only {
            BACKBONE_NODES
        } else {
            MAX_NODES
        };
        let mut max_depth = 0u8;
        for i in 0..active_limit {
            if fwd.selected[i] && self.nodes[i].active {
                upstream[i] = 1.0;
                max_depth = max_depth.max(self.nodes[i].depth);
            }
        }

        for depth in (0u8..=max_depth).rev() {
            for i in 0..active_limit {
                let n = &self.nodes[i];
                if !n.active || n.depth != depth || upstream[i] == 0.0 {
                    continue;
                }
                let u = upstream[i];
                let v0 = fwd.in_vals[i][0];
                let v1 = fwd.in_vals[i][1];
                if n.basis == BasisId::Product {
                    let prod = (v0 * v1).clamp(-B_CLAMP, B_CLAMP);
                    phi[i][0] = u * prod;
                    phi[i][1] = 0.0;
                    phi[i][2] = u;
                    match n.ports[0] {
                        PortRef::Node(src) => {
                            let s = src as usize;
                            if s < MAX_NODES && self.nodes[s].active && self.nodes[s].depth < depth {
                                upstream[s] += u * n.w[0] * v1;
                            }
                        }
                        PortRef::Latent(reg) => {
                            upstream_z[(reg as usize).min(LATENT_DIM - 1)] +=
                                (u * n.w[0] * v1) as f64;
                        }
                        PortRef::Raw(_) => {}
                    }
                    match n.ports[1] {
                        PortRef::Node(src) => {
                            let s = src as usize;
                            if s < MAX_NODES && self.nodes[s].active && self.nodes[s].depth < depth {
                                upstream[s] += u * n.w[0] * v0;
                            }
                        }
                        PortRef::Latent(reg) => {
                            upstream_z[(reg as usize).min(LATENT_DIM - 1)] +=
                                (u * n.w[0] * v0) as f64;
                        }
                        PortRef::Raw(_) => {}
                    }
                    continue;
                }
                let (ds0, ds1, db) = Self::basis_derivs(n.basis, &n.w, v0, v1, fwd.out[i]);
                phi[i][0] = u * ds0 * v0;
                phi[i][1] = u * ds1 * v1;
                phi[i][2] = u * db;

                // Propagate downstream to input nodes and recurrent latent registers.
                match n.ports[0] {
                    PortRef::Node(src) => {
                        let s = src as usize;
                        if s < MAX_NODES && self.nodes[s].active && self.nodes[s].depth < depth {
                            upstream[s] += u * ds0 * n.w[0];
                        }
                    }
                    PortRef::Latent(reg) => {
                        upstream_z[(reg as usize).min(LATENT_DIM - 1)] +=
                            (u * ds0 * n.w[0]) as f64;
                    }
                    PortRef::Raw(_) => {}
                }
                match n.ports[1] {
                    PortRef::Node(src) => {
                        let s = src as usize;
                        if s < MAX_NODES && self.nodes[s].active && self.nodes[s].depth < depth {
                            upstream[s] += u * ds1 * n.w[1];
                        }
                    }
                    PortRef::Latent(reg) => {
                        upstream_z[(reg as usize).min(LATENT_DIM - 1)] +=
                            (u * ds1 * n.w[1]) as f64;
                    }
                    PortRef::Raw(_) => {}
                }
            }
        }

        // 2. Normalized NLMS + Autostep energy denominator: norm2 = 1.0 + sum_{active}(phi_j^2).
        //    Guarantees sum(alpha_j * phi_j^2 / norm2) < ALPHA_MAX < 1.0 (zero overshoot, no alpha collapse).
        let mut energy = 1.0f64;
        for i in 0..active_limit {
            if self.nodes[i].active && upstream[i] != 0.0 {
                let is_non_zero_backbone = self.nodes[i].is_backbone && i > 0;
                for k in 0..(FANIN + 1) {
                    if is_non_zero_backbone && k == FANIN {
                        continue;
                    }
                    let pk = phi[i][k] as f64;
                    energy += pk * pk;
                }
            }
        }
        let inv_energy = 1.0 / energy.max(M_FLOOR);

        // 3. Apply Jacobi Autostep updates + NaN firewall + activation-gated CBP utility.
        let tick = self.tick;
        let err2 = r * r;
        for i in 0..active_limit {
            if !self.nodes[i].active {
                continue;
            }
            self.nodes[i].age = self.nodes[i].age.saturating_add(1);
            if upstream[i] == 0.0 {
                // Dormant node: utility frozen, no gradient update.
                continue;
            }

            let backup_node = self.nodes[i];
            let n = &mut self.nodes[i];
            let is_non_zero_backbone = n.is_backbone && i > 0;
            let young = n.age < MATURITY_TICKS;
            let resist_scale = (1.0 / (n.resistance.max(0.1) as f64)).min(1.0);

            let mut phi_abs_sum = 0.0f64;
            let mut poisoned = false;

            for k in 0..(FANIN + 1) {
                if is_non_zero_backbone && k == FANIN {
                    n.w[k] = 0.0;
                    continue;
                }
                let p = phi[i][k] as f64;
                phi_abs_sum += p.abs();
                let g_raw = -r * p;
                if !g_raw.is_finite() {
                    poisoned = true;
                    break;
                }
                let g_hat = g_raw.clamp(-(G_MAX as f64), G_MAX as f64);
                let g_norm = g_hat * inv_energy;
                // Meta-gradient alignment trace: grows alpha on consistently drifting weights,
                // shrinks alpha on noisy/stationary weights.
                n.v[k] = ((1.0 - NU) * n.v[k] + NU * (g_norm * n.h[k]).abs())
                    .clamp(V_FLOOR, V_CAP);
                let meta = (-g_norm) * n.h[k];
                let e = (MU * meta / n.v[k].max(V_FLOOR)).clamp(-E_CLAMP, E_CLAMP);
                let alpha_cap = if n.is_backbone {
                    ALPHA_MAX_BACKBONE
                } else {
                    ALPHA_MAX
                };
                if young {
                    n.alpha[k] = n.alpha[k].clamp(ALPHA_FLOOR_YOUNG, ALPHA_MAX_YOUNG);
                } else {
                    n.alpha[k] = (n.alpha[k] * e.exp()).clamp(ALPHA_MIN, alpha_cap);
                }
                let step = n.alpha[k] * resist_scale;
                let w_next = (n.w[k] as f64) - step * g_norm;
                // Eligibility trace update (Mahmood & Sutton 2012):
                n.h[k] = (n.h[k] * (1.0 - step * p * p * inv_energy).max(0.0) - step * g_norm)
                    .clamp(-4.0, 4.0);
                if !w_next.is_finite() || !n.alpha[k].is_finite() || !n.h[k].is_finite() {
                    poisoned = true;
                    break;
                }
                n.w[k] = (w_next as f32).clamp(-W_MAX, W_MAX);
            }

            if poisoned {
                *n = backup_node;
                n.alpha = [ALPHA_MIN; FANIN + 1];
                n.h = [0.0; FANIN + 1];
                n.v = [V_FLOOR; FANIN + 1];
                continue;
            }

            // Activation-gated CBP contribution utility (only on active/selected ticks).
            let c_i = (fwd.out[i].abs() as f64) * phi_abs_sum;
            n.utility = (ETA_UTILITY * n.utility + (1.0 - ETA_UTILITY) * c_i).max(0.0);
            n.active_age = n.active_age.saturating_add(1);
            n.last_active_tick = tick;
            n.err_ema = 0.9 * n.err_ema + 0.1 * err2;
            n.baseline_err_ema = 0.98 * n.baseline_err_ema + 0.02 * err2;
        }

        // 4. Diagonal-RTRL recurrent update for `z_w`, `z_gate_w`, and `z_gate_b`
        //    (strictly gated by `self.z_enabled` -> 0 ns overhead on stateless graphs).
        if self.z_enabled {
            for reg in 0..LATENT_DIM {
                let uz = upstream_z[reg];
                if !uz.is_finite() || uz.abs() <= 1e-12 {
                    continue;
                }
                let grad_z = (-r * uz).clamp(-(G_MAX as f64), G_MAX as f64);
                let mut z_energy = 1.0f64;
                for j in 0..LATENT_IN {
                    let ew = self.z_elig_w[reg][j] as f64;
                    let eg = self.z_elig_g[reg][j] as f64;
                    z_energy += ew * ew + eg * eg;
                }
                let step_z = 0.25 / z_energy.max(1.0);
                let backup_w = self.z_w[reg];
                let backup_gw = self.z_gate_w[reg];
                let backup_gb = self.z_gate_b[reg];
                let mut poisoned = false;

                for j in 0..LATENT_IN {
                    let wn = (self.z_w[reg][j] as f64) - step_z * grad_z * (self.z_elig_w[reg][j] as f64);
                    let gwn = (self.z_gate_w[reg][j] as f64)
                        - step_z * grad_z * (self.z_elig_g[reg][j] as f64);
                    if !wn.is_finite() || !gwn.is_finite() {
                        poisoned = true;
                        break;
                    }
                    self.z_w[reg][j] = (wn as f32).clamp(-W_MAX, W_MAX);
                    self.z_gate_w[reg][j] = (gwn as f32).clamp(-W_MAX, W_MAX);
                }
                let gbn = (self.z_gate_b[reg] as f64)
                    - step_z * grad_z * (self.z_elig_g[reg][D + LATENT_DIM] as f64);
                if poisoned || !gbn.is_finite() {
                    self.z_w[reg] = backup_w;
                    self.z_gate_w[reg] = backup_gw;
                    self.z_gate_b[reg] = backup_gb;
                    self.z_elig_w[reg] = [0.0; LATENT_IN];
                    self.z_elig_g[reg] = [0.0; LATENT_IN];
                } else {
                    self.z_gate_b[reg] = (gbn as f32).clamp(-3.0, 3.0);
                }
            }
        }
    }

    /// Zero-byte epistemic uncertainty derived from an already-computed forward pass.
    /// Combines selected nodes' local error & immaturity with normalized distance
    /// from the training manifold / nearest specialist centroid (~20 ns, 0 extra bytes).
    pub fn uncertainty_from_forward(
        &self,
        fwd: &ForwardPass,
        x: &[f32; D],
        x_norm: &[f32; D],
    ) -> f32 {
        // 1. Local error + immaturity over selected nodes.
        let mut err_sum = 0.0f64;
        let mut immat_sum = 0.0f64;
        let mut sel_count = 0usize;
        let mut min_dist2 = f64::INFINITY;
        for i in 0..MAX_NODES {
            if fwd.selected[i] && self.nodes[i].active {
                err_sum += self.nodes[i].err_ema.max(0.0);
                immat_sum += 1.0 / (1.0 + self.nodes[i].active_age as f64);
                sel_count += 1;
                let d2 = self.nodes[i].dist2(x_norm);
                if d2 < min_dist2 {
                    min_dist2 = d2;
                }
            }
        }
        let mean_err = if sel_count > 0 {
            err_sum / (sel_count as f64)
        } else {
            1.0
        };
        let mean_immat = if sel_count > 0 {
            immat_sum / (sel_count as f64)
        } else {
            1.0
        };

        // 2. Out-of-distribution radial distance in standardized feature space.
        let mut z2_sum = 0.0f64;
        for i in 0..D {
            if x[i].is_finite() {
                let z = ((x[i] as f64) - self.scaler.mu_x[i]) / self.scaler.std_x(i);
                z2_sum += z * z;
            } else {
                z2_sum += 16.0;
            }
        }
        let radial_ood = (z2_sum / (D as f64)).sqrt();
        let centroid_ood = if min_dist2.is_finite() {
            (min_dist2 / (D as f64)).sqrt()
        } else {
            radial_ood
        };

        let unc = (mean_err.sqrt() + 0.5 * mean_immat + 0.45 * radial_ood + 0.25 * centroid_ood)
            as f32;
        if unc.is_finite() {
            unc.max(0.0)
        } else {
            10.0
        }
    }

    /// Online uncertainty quantile calibration (Robbins-Monro on `|e_norm|` vs `unc`):
    /// adjusts `unc_q` so that `|e_norm| <= unc_q * unc` holds for approximately
    /// `UNC_TARGET_COVERAGE` (80%) of observations. `+8 B` state, called once per update.
    #[inline]
    pub fn observe_calibration(&mut self, unc: f32, abs_err_norm: f32) {
        if !unc.is_finite() || !abs_err_norm.is_finite() {
            return;
        }
        let u = unc.max(1e-3);
        let q = self.unc_q.max(1e-3);
        let target = UNC_TARGET_COVERAGE;
        let covered = abs_err_norm <= q * u;
        let t = if covered { target - 1.0 } else { target };
        let lr = (1.0 / (8.0 + self.unc_n as f32)).max(0.01);
        self.unc_q = (q * (1.0 + lr * t)).clamp(0.1, 20.0);
        self.unc_n = self.unc_n.saturating_add(1);
    }

    /// Calibrated half-width for a raw `uncertainty` value in original target units.
    #[inline]
    pub fn interval_half_width(&self, unc: f32) -> f32 {
        let hw = self.unc_q * unc.max(0.0) * (self.scaler.std_y() as f32);
        if hw.is_finite() {
            hw.max(0.0)
        } else {
            0.0
        }
    }

    /// `(y_hat, half_width)` where `[y_hat - half_width, y_hat + half_width]` targets
    /// `UNC_TARGET_COVERAGE` (~80%) empirical coverage after online calibration.
    pub fn predict_with_interval(&self, x: &[f32; D]) -> (f32, f32) {
        let (y_hat, unc) = self.predict_with_uncertainty(x);
        (y_hat, self.interval_half_width(unc))
    }

    /// Zero-byte epistemic uncertainty estimate `(y_hat, uncertainty >= 0.0)`.
    pub fn predict_with_uncertainty(&self, x: &[f32; D]) -> (f32, f32) {
        if self.head_dim > 1 {
            let (y_vec, unc) = self.predict_multi_with_uncertainty(x);
            return (y_vec[0], unc);
        }
        let x_norm = self.scaler.normalize_x(x);
        let fwd = self.forward(&x_norm);
        let y_norm = self.scalar_readout_norm(&x_norm, &fwd);
        let y_hat = self.scaler.unscale_y(y_norm);
        let unc = self.uncertainty_from_forward(&fwd, x, &x_norm);
        (y_hat, unc)
    }

    /// Advance the gated recurrent latent working memory `z_t -> z_{t+1}` using
    /// normalized input `x_norm`, caching `(u_prev, z_prev, z_cand, z_gate)` and
    /// updating exact linearized diagonal-RTRL eligibility traces `z_elig_w` / `z_elig_g`.
    /// Guaranteed bounded in `[-1.0, 1.0]` with an inline NaN/Inf firewall.
    pub fn step_latent(&mut self, x_norm: &[f32; D]) {
        let mut u = [0.0f32; LATENT_IN];
        for i in 0..D {
            u[i] = if x_norm[i].is_finite() {
                x_norm[i].clamp(-B_CLAMP, B_CLAMP)
            } else {
                0.0
            };
        }
        for r in 0..LATENT_DIM {
            u[D + r] = if self.z[r].is_finite() {
                self.z[r].clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }
        u[D + LATENT_DIM] = 1.0;

        let z_old = self.z;
        let mut z_next = [0.0f32; LATENT_DIM];
        let mut c_next = [0.0f32; LATENT_DIM];
        let mut g_next = [0.0f32; LATENT_DIM];

        for r in 0..LATENT_DIM {
            let mut drive = 0.0f64;
            let mut gate_logit = self.z_gate_b[r] as f64;
            for j in 0..LATENT_IN {
                let uj = u[j] as f64;
                drive += (self.z_w[r][j] as f64) * uj;
                gate_logit += (self.z_gate_w[r][j] as f64) * uj;
            }
            let cand = tanh_lut((drive as f32).clamp(-B_CLAMP, B_CLAMP));
            let gate = (0.5 * (tanh_lut((gate_logit as f32).clamp(-4.0, 4.0)) + 1.0))
                .clamp(0.03, 1.0 - 0.03);
            let zn = (1.0 - gate) * z_old[r] + gate * cand;
            if zn.is_finite() {
                z_next[r] = zn.clamp(-1.0, 1.0);
                c_next[r] = cand;
                g_next[r] = gate;

                // Exact linearized diagonal-RTRL eligibility update (every tick when z_enabled).
                let d_cand = tanh_lut_deriv_from_val(cand);
                let dg_dlogit = 2.0 * gate * (1.0 - gate);
                let a_t = ((1.0 - gate)
                    + gate * d_cand * self.z_w[r][D + r]
                    + (cand - z_old[r]) * dg_dlogit * self.z_gate_w[r][D + r])
                    .clamp(-0.99, 0.99);
                let bw = gate * d_cand;
                let bg = (cand - z_old[r]) * dg_dlogit;
                for j in 0..LATENT_IN {
                    let ew = a_t * self.z_elig_w[r][j] + bw * u[j];
                    let eg = a_t * self.z_elig_g[r][j] + bg * u[j];
                    self.z_elig_w[r][j] = if ew.is_finite() { ew.clamp(-8.0, 8.0) } else { 0.0 };
                    self.z_elig_g[r][j] = if eg.is_finite() { eg.clamp(-8.0, 8.0) } else { 0.0 };
                }
            } else {
                // NaN/Inf firewall: reset poisoned register & its traces cleanly.
                z_next[r] = 0.0;
                c_next[r] = 0.0;
                g_next[r] = 0.15;
                self.z_elig_w[r] = [0.0; LATENT_IN];
                self.z_elig_g[r] = [0.0; LATENT_IN];
            }
        }

        self.u_prev = u;
        self.z_prev = z_old;
        self.z = z_next;
        self.z_cand = c_next;
        self.z_gate = g_next;
    }

    /// Forward-only gated recurrent step `z_t -> z_{t+1}` (bit-identical `self.z` to
    /// `step_latent`, skipping eligibility trace updates for pure eval / ridge-init rolls).
    pub fn step_latent_eval(&mut self, x_norm: &[f32; D]) {
        let mut u = [0.0f32; LATENT_IN];
        for i in 0..D {
            u[i] = if x_norm[i].is_finite() {
                x_norm[i].clamp(-B_CLAMP, B_CLAMP)
            } else {
                0.0
            };
        }
        for r in 0..LATENT_DIM {
            u[D + r] = if self.z[r].is_finite() {
                self.z[r].clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }
        u[D + LATENT_DIM] = 1.0;

        let z_old = self.z;
        let mut z_next = [0.0f32; LATENT_DIM];
        for r in 0..LATENT_DIM {
            let mut drive = 0.0f64;
            let mut gate_logit = self.z_gate_b[r] as f64;
            for j in 0..LATENT_IN {
                let uj = u[j] as f64;
                drive += (self.z_w[r][j] as f64) * uj;
                gate_logit += (self.z_gate_w[r][j] as f64) * uj;
            }
            let cand = tanh_lut((drive as f32).clamp(-B_CLAMP, B_CLAMP));
            let gate = (0.5 * (tanh_lut((gate_logit as f32).clamp(-4.0, 4.0)) + 1.0))
                .clamp(0.03, 1.0 - 0.03);
            let zn = (1.0 - gate) * z_old[r] + gate * cand;
            z_next[r] = if zn.is_finite() {
                zn.clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }
        self.z = z_next;
    }

    /// Update cold-start centroids from the first 4 incoming normalized samples.
    pub fn seed_centroids_if_needed(&mut self, x_norm: &[f32; D]) {
        if (self.centroid_seeded as usize) < BACKBONE_NODES {
            let idx = self.centroid_seeded as usize;
            self.nodes[idx].centroid = *x_norm;
            self.centroid_seeded += 1;
        }
    }

    /// Apply symmetric multi-head readouts to an already-computed trunk forward pass.
    /// When `head_dim <= 1`, returns the exact legacy scalar output in slot 0.
    pub fn readout_multi(&self, fwd: &ForwardPass) -> [f32; MAX_HEADS] {
        let k = (self.head_dim as usize).clamp(1, MAX_HEADS);
        let mut y_hat = [0.0f32; MAX_HEADS];
        if k <= 1 {
            y_hat[0] = fwd.y_norm;
            return y_hat;
        }
        if self.scaler.count == 0 {
            // Uncalibrated cold start: emit the zero prior mean (matches scalar `Graph::new`).
            return y_hat;
        }
        let active_limit = if (self.node_count as usize) <= BACKBONE_NODES {
            BACKBONE_NODES
        } else {
            MAX_NODES
        };
        for h in 0..k {
            let mut acc = self.head_b[h] as f64;
            for i in 0..active_limit {
                if fwd.selected[i] && self.nodes[i].active {
                    acc += (self.head_w[h][i] as f64) * (fwd.out[i] as f64);
                }
            }
            y_hat[h] = if acc.is_finite() {
                (acc as f32).clamp(-B_CLAMP * 4.0, B_CLAMP * 4.0)
            } else {
                0.0
            };
        }
        y_hat
    }

    /// Multi-output forward pass over the shared DAG trunk.
    /// When `head_dim <= 1`, returns the exact legacy scalar output in slot 0.
    /// When `head_dim > 1`, computes symmetric readouts `head_w[h] · a_selected + head_b[h]`.
    pub fn forward_multi(&self, x_norm: &[f32; D]) -> ([f32; MAX_HEADS], ForwardPass) {
        let fwd = self.forward(x_norm);
        let y_hat = self.readout_multi(&fwd);
        (y_hat, fwd)
    }

    /// Predict unscaled vector `y_hat[0..head_dim]` (delegates to legacy scalar when `head_dim <= 1`).
    pub fn predict_multi(&self, x: &[f32; D]) -> [f32; MAX_HEADS] {
        let k = (self.head_dim as usize).clamp(1, MAX_HEADS);
        if k <= 1 {
            return [self.predict(x), 0.0, 0.0, 0.0];
        }
        let x_norm = self.scaler.normalize_x(x);
        let (y_norm, _) = self.forward_multi(&x_norm);
        let mut out = [0.0f32; MAX_HEADS];
        for h in 0..k {
            out[h] = self.unscale_y_head(h, y_norm[h]);
        }
        out
    }

    /// Single-pass multi-output prediction with epistemic uncertainty (avoids double `forward()`).
    pub fn predict_multi_with_uncertainty(&self, x: &[f32; D]) -> ([f32; MAX_HEADS], f32) {
        let k = (self.head_dim as usize).clamp(1, MAX_HEADS);
        let x_norm = self.scaler.normalize_x(x);
        let fwd = self.forward(&x_norm);
        let y_norm = if k <= 1 {
            let mut single = [0.0f32; MAX_HEADS];
            single[0] = self.scalar_readout_norm(&x_norm, &fwd);
            single
        } else {
            self.readout_multi(&fwd)
        };
        let mut out = [0.0f32; MAX_HEADS];
        for h in 0..k {
            out[h] = self.unscale_y_head(h, y_norm[h]);
        }
        let unc = self.uncertainty_from_forward(&fwd, x, &x_norm);
        (out, unc)
    }

    /// Audited decoupled-feature-energy multi-head Jacobi backward pass + Autostep +
    /// NaN/Inf firewall + diagonal-RTRL recurrent `z` update.
    pub fn backward_and_update_multi(
        &mut self,
        fwd: &ForwardPass,
        y_hat_norm: &[f32; MAX_HEADS],
        y_norm: &[f32; MAX_HEADS],
    ) {
        let k_heads = (self.head_dim as usize).clamp(1, MAX_HEADS);
        if k_heads <= 1 {
            self.backward_and_update(fwd, y_norm[0]);
            return;
        }

        let backbone_only = (self.node_count as usize) <= BACKBONE_NODES;
        let active_limit = if backbone_only {
            BACKBONE_NODES
        } else {
            MAX_NODES
        };

        // 1. Snapshot pre-update readout weights (Jacobi) & compute per-head residuals.
        let old_head_w = self.head_w;
        let mut r = [0.0f64; MAX_HEADS];
        let mut mean_err2 = 0.0f64;
        for h in 0..k_heads {
            r[h] = ((y_norm[h] - y_hat_norm[h]) as f64).clamp(-8.0, 8.0);
            let e2 = r[h] * r[h];
            mean_err2 += e2;
            if h >= 1 {
                self.head_err_ema[h - 1] = 0.9 * self.head_err_ema[h - 1] + 0.1 * e2;
            }
        }
        mean_err2 /= k_heads as f64;

        // 2. Normalized LMS readout update for all `h in 0..k_heads` with NaN firewall.
        let mut act_energy = 1.0f64;
        for i in 0..active_limit {
            if fwd.selected[i] && self.nodes[i].active {
                let a = fwd.out[i] as f64;
                act_energy += a * a;
            }
        }
        let step_h = 0.25 / act_energy.max(1.0);
        for h in 0..k_heads {
            let backup_w = self.head_w[h];
            let backup_b = self.head_b[h];
            let mut poisoned = false;
            for i in 0..active_limit {
                if fwd.selected[i] && self.nodes[i].active {
                    let wn = (self.head_w[h][i] as f64) + step_h * r[h] * (fwd.out[i] as f64);
                    if !wn.is_finite() {
                        poisoned = true;
                        break;
                    }
                    self.head_w[h][i] = (wn as f32).clamp(-W_MAX, W_MAX);
                }
            }
            let bn = (self.head_b[h] as f64) + step_h * r[h];
            if poisoned || !bn.is_finite() {
                self.head_w[h] = backup_w;
                self.head_b[h] = backup_b;
            } else {
                self.head_b[h] = (bn as f32).clamp(-W_MAX, W_MAX);
            }
        }

        // 3. Reverse-topological trunk backprop with decoupled `feat` (r-independent) and
        //    actual combined loss gradient `upstream_grad`.
        let mut upstream_grad = [0.0f64; MAX_NODES];
        let mut upstream_z = [0.0f64; LATENT_DIM];
        let mut feat = [[0.0f64; FANIN + 1]; MAX_NODES];
        let mut g_raw = [[0.0f64; FANIN + 1]; MAX_NODES];

        let mut max_depth = 0u8;
        for i in 0..active_limit {
            if fwd.selected[i] && self.nodes[i].active {
                let mut ug = 0.0f64;
                for h in 0..k_heads {
                    ug += -r[h] * (old_head_w[h][i] as f64);
                }
                upstream_grad[i] = ug;
                max_depth = max_depth.max(self.nodes[i].depth);
            }
        }

        for depth in (0u8..=max_depth).rev() {
            for i in 0..active_limit {
                let n = &self.nodes[i];
                if !n.active || n.depth != depth || upstream_grad[i] == 0.0 {
                    continue;
                }
                let u = upstream_grad[i];
                let v0 = fwd.in_vals[i][0];
                let v1 = fwd.in_vals[i][1];
                if n.basis == BasisId::Product {
                    let prod = (v0 * v1).clamp(-B_CLAMP, B_CLAMP) as f64;
                    feat[i] = [prod, 0.0, 1.0];
                    g_raw[i] = [u * prod, 0.0, u];
                    match n.ports[0] {
                        PortRef::Node(src) => {
                            let s = src as usize;
                            if s < MAX_NODES && self.nodes[s].active && self.nodes[s].depth < depth
                            {
                                upstream_grad[s] += u * (n.w[0] as f64) * (v1 as f64);
                            }
                        }
                        PortRef::Latent(reg) => {
                            upstream_z[(reg as usize).min(LATENT_DIM - 1)] +=
                                u * (n.w[0] as f64) * (v1 as f64);
                        }
                        PortRef::Raw(_) => {}
                    }
                    match n.ports[1] {
                        PortRef::Node(src) => {
                            let s = src as usize;
                            if s < MAX_NODES && self.nodes[s].active && self.nodes[s].depth < depth
                            {
                                upstream_grad[s] += u * (n.w[0] as f64) * (v0 as f64);
                            }
                        }
                        PortRef::Latent(reg) => {
                            upstream_z[(reg as usize).min(LATENT_DIM - 1)] +=
                                u * (n.w[0] as f64) * (v0 as f64);
                        }
                        PortRef::Raw(_) => {}
                    }
                    continue;
                }
                let (ds0, ds1, db) = Self::basis_derivs(n.basis, &n.w, v0, v1, fwd.out[i]);
                let f0 = (ds0 * v0) as f64;
                let f1 = (ds1 * v1) as f64;
                let fb = db as f64;
                feat[i] = [f0, f1, fb];
                g_raw[i] = [u * f0, u * f1, u * fb];

                match n.ports[0] {
                    PortRef::Node(src) => {
                        let s = src as usize;
                        if s < MAX_NODES && self.nodes[s].active && self.nodes[s].depth < depth {
                            upstream_grad[s] += u * (ds0 as f64) * (n.w[0] as f64);
                        }
                    }
                    PortRef::Latent(reg) => {
                        upstream_z[(reg as usize).min(LATENT_DIM - 1)] +=
                            u * (ds0 as f64) * (n.w[0] as f64);
                    }
                    PortRef::Raw(_) => {}
                }
                match n.ports[1] {
                    PortRef::Node(src) => {
                        let s = src as usize;
                        if s < MAX_NODES && self.nodes[s].active && self.nodes[s].depth < depth {
                            upstream_grad[s] += u * (ds1 as f64) * (n.w[1] as f64);
                        }
                    }
                    PortRef::Latent(reg) => {
                        upstream_z[(reg as usize).min(LATENT_DIM - 1)] +=
                            u * (ds1 as f64) * (n.w[1] as f64);
                    }
                    PortRef::Raw(_) => {}
                }
            }
        }

        // 4. Decoupled feature energy `E_feat = 1 + sum(feat^2)` guarantees trace decay
        //    `step * feat^2 * inv_energy <= step <= 1` (zero Autostep explosion).
        let mut e_feat = 1.0f64;
        for i in 0..active_limit {
            if self.nodes[i].active && upstream_grad[i] != 0.0 {
                let is_non_zero_backbone = self.nodes[i].is_backbone && i > 0;
                for k in 0..(FANIN + 1) {
                    if is_non_zero_backbone && k == FANIN {
                        continue;
                    }
                    let fk = feat[i][k];
                    e_feat += fk * fk;
                }
            }
        }
        let inv_energy = 1.0 / e_feat.max(M_FLOOR);

        // 5. Jacobi Autostep update + NaN firewall + CBP utility.
        let tick = self.tick;
        for i in 0..active_limit {
            let n = &mut self.nodes[i];
            if !n.active {
                continue;
            }
            n.age = n.age.saturating_add(1);
            if upstream_grad[i] == 0.0 {
                continue;
            }
            if n.basis == BasisId::Threshold {
                n.active_age = n.active_age.saturating_add(1);
                n.last_active_tick = tick;
                n.err_ema = 0.9 * n.err_ema + 0.1 * mean_err2;
                continue;
            }

            let backup_node = *n;
            let young = n.age < MATURITY_TICKS;
            let resist_scale = (1.0 / (n.resistance.max(0.1) as f64)).min(1.0);
            let mut poisoned = false;
            let mut feat_abs_sum = 0.0f64;

            let is_non_zero_backbone = n.is_backbone && i > 0;
            for k in 0..(FANIN + 1) {
                if is_non_zero_backbone && k == FANIN {
                    n.w[k] = 0.0;
                    continue;
                }
                let fk = feat[i][k];
                if fk == 0.0 {
                    continue;
                }
                feat_abs_sum += fk.abs();
                let g_hat = g_raw[i][k].clamp(-(G_MAX as f64), G_MAX as f64);
                let g_norm = g_hat * inv_energy;
                let meta = -g_norm * n.h[k];
                let v_cand = (1.0 - NU) * n.v[k] + NU * meta.abs();
                n.v[k] = v_cand.max(meta.abs()).clamp(V_FLOOR, V_CAP);
                let e = (MU * meta / n.v[k].max(V_FLOOR)).clamp(-E_CLAMP, E_CLAMP);
                let alpha_cap = if n.is_backbone {
                    ALPHA_MAX_BACKBONE
                } else {
                    ALPHA_MAX
                };
                if young {
                    n.alpha[k] = n.alpha[k].clamp(ALPHA_FLOOR_YOUNG, ALPHA_MAX_YOUNG);
                } else {
                    n.alpha[k] = (n.alpha[k] * e.exp()).clamp(ALPHA_MIN, alpha_cap);
                }
                let step = n.alpha[k] * resist_scale;
                let w_next = (n.w[k] as f64) - step * g_norm;
                n.h[k] = (n.h[k] * (1.0 - step * fk * fk * inv_energy).max(0.0) - step * g_norm)
                    .clamp(-4.0, 4.0);
                if !w_next.is_finite() || !n.alpha[k].is_finite() || !n.h[k].is_finite() {
                    poisoned = true;
                    break;
                }
                n.w[k] = (w_next as f32).clamp(-W_MAX, W_MAX);
            }

            if poisoned {
                *n = backup_node;
                n.alpha = [ALPHA_MIN; FANIN + 1];
                n.h = [0.0; FANIN + 1];
                n.v = [V_FLOOR; FANIN + 1];
                continue;
            }

            let c_i = (fwd.out[i].abs() as f64) * feat_abs_sum;
            n.utility = (ETA_UTILITY * n.utility + (1.0 - ETA_UTILITY) * c_i).max(0.0);
            n.active_age = n.active_age.saturating_add(1);
            n.last_active_tick = tick;
            n.err_ema = 0.9 * n.err_ema + 0.1 * mean_err2;
            n.baseline_err_ema = 0.98 * n.baseline_err_ema + 0.02 * mean_err2;
        }

        // 6. Diagonal-RTRL recurrent update: `upstream_z` already carries actual `dL/dz`
        //    (no extra `-r` multiplier!).
        if self.z_enabled {
            for reg in 0..LATENT_DIM {
                let uz = upstream_z[reg];
                if !uz.is_finite() || uz.abs() <= 1e-12 {
                    continue;
                }
                let grad_z = uz.clamp(-(G_MAX as f64), G_MAX as f64);
                let mut z_energy = 1.0f64;
                for j in 0..LATENT_IN {
                    let ew = self.z_elig_w[reg][j] as f64;
                    let eg = self.z_elig_g[reg][j] as f64;
                    z_energy += ew * ew + eg * eg;
                }
                let step_z = 0.25 / z_energy.max(1.0);
                let backup_w = self.z_w[reg];
                let backup_gw = self.z_gate_w[reg];
                let backup_gb = self.z_gate_b[reg];
                let mut poisoned = false;

                for j in 0..LATENT_IN {
                    let wn = (self.z_w[reg][j] as f64)
                        - step_z * grad_z * (self.z_elig_w[reg][j] as f64);
                    let gwn = (self.z_gate_w[reg][j] as f64)
                        - step_z * grad_z * (self.z_elig_g[reg][j] as f64);
                    if !wn.is_finite() || !gwn.is_finite() {
                        poisoned = true;
                        break;
                    }
                    self.z_w[reg][j] = (wn as f32).clamp(-W_MAX, W_MAX);
                    self.z_gate_w[reg][j] = (gwn as f32).clamp(-W_MAX, W_MAX);
                }
                let gbn = (self.z_gate_b[reg] as f64)
                    - step_z * grad_z * (self.z_elig_g[reg][D + LATENT_DIM] as f64);
                if poisoned || !gbn.is_finite() {
                    self.z_w[reg] = backup_w;
                    self.z_gate_w[reg] = backup_gw;
                    self.z_gate_b[reg] = backup_gb;
                    self.z_elig_w[reg] = [0.0; LATENT_IN];
                    self.z_elig_g[reg] = [0.0; LATENT_IN];
                } else {
                    self.z_gate_b[reg] = (gbn as f32).clamp(-3.0, 3.0);
                }
            }
        }
    }

    /// Online continual update on multi-output vector `y_vec[0..head_dim]`.
    /// Fast-paths directly to `self.update(x, y_vec[0])` when `head_dim <= 1`.
    pub fn update_multi(&mut self, x: &[f32; D], y_vec: &[f32; MAX_HEADS]) {
        let k_heads = (self.head_dim as usize).clamp(1, MAX_HEADS);
        if k_heads <= 1 {
            self.update(x, y_vec[0]);
            return;
        }
        if !x.iter().all(|v| v.is_finite()) || !y_vec[..k_heads].iter().all(|v| v.is_finite()) {
            return;
        }
        self.tick = self.tick.saturating_add(1);
        let x_norm = self.scaler.normalize_x(x);
        let mut y_norm = [0.0f32; MAX_HEADS];
        for h in 0..k_heads {
            y_norm[h] = self.normalize_y_head(h, y_vec[h]);
        }

        self.seed_centroids_if_needed(&x_norm);
        let (y_hat_norm, fwd) = self.forward_multi(&x_norm);
        let mut mean_err2 = 0.0f64;
        for h in 0..k_heads {
            let e = (y_norm[h] - y_hat_norm[h]) as f64;
            mean_err2 += e * e;
        }
        mean_err2 /= k_heads as f64;
        let unc_multi = self.uncertainty_from_forward(&fwd, x, &x_norm);
        self.observe_calibration(unc_multi, mean_err2.sqrt() as f32);

        self.backward_and_update_multi(&fwd, &y_hat_norm, &y_norm);
        self.push_ring_multi(x_norm, y_norm);

        // Observe online Welford stats for x, head 0, and extra heads 1..k_heads.
        self.scaler.observe(x, y_vec[0]);
        let inv = 1.0 / (self.scaler.count.max(1) as f64);
        for h in 1..k_heads {
            let yf = y_vec[h] as f64;
            let dy = yf - self.head_mu_y[h - 1];
            self.head_mu_y[h - 1] += dy * inv;
            let dy2 = yf - self.head_mu_y[h - 1];
            self.head_m2_y[h - 1] = (self.head_m2_y[h - 1] + dy * dy2).max(0.0);
        }

        if self.z_enabled {
            self.step_latent(&x_norm);
        }

        crate::memory::update_consolidation(self);
        if crate::detector::observe_surprise(self, mean_err2) {
            if self.cusum >= crate::detector::CUSUM_THRESHOLD {
                for i in BACKBONE_NODES..MAX_NODES {
                    if self.nodes[i].active
                        && self.nodes[i].err_ema > self.nodes[i].baseline_err_ema * 1.5 + 0.30
                    {
                        let score = (1.0 / (1.0 + self.nodes[i].baseline_err_ema)) as f32;
                        let _ = crate::memory::archive_node_to_bank(self, i, score);
                        let _ = self.free_node(i);
                    }
                }
                for i in 0..BACKBONE_NODES {
                    let n = &mut self.nodes[i];
                    if n.active {
                        // Keep multi-head backbone feature carriers alive so `head_w`
                        // receives full-amplitude signal to flip sign within ticks.
                        n.w = [0.5, 0.0, 0.0];
                        for k in 0..(FANIN + 1) {
                            n.alpha[k] = ALPHA_MAX_BACKBONE;
                            n.h[k] = 0.0;
                        }
                    }
                }
                // Stage-1 CUSUM readout decay so actuator flips / label permutations adapt fast.
                for h in 0..k_heads {
                    for i in 0..BACKBONE_NODES {
                        self.head_w[h][i] *= 0.10;
                    }
                    self.head_b[h] *= 0.10;
                }
                self.cusum = 0.0;
                self.global_err_ema = 0.25;
                self.global_err_var = 0.15;
                self.global_surprise = 0.25;
                self.cooldown = 12;
            } else {
                let _ = crate::evolver::try_mutate(self);
            }
        }
    }
}

impl Graph {
    /// Build the mixed RLS feature vector `[x_norm(8), top-K node activations, bias]`.
    pub fn rls_phi(&self, x_norm: &[f32; D], fwd: &ForwardPass) -> [f64; RLS_DIM] {
        let mut phi = [0.0f64; RLS_DIM];
        for i in 0..D {
            phi[i] = if x_norm[i].is_finite() { x_norm[i] as f64 } else { 0.0 };
        }
        // Fill the RLS activation columns with the `RLS_K` selected active nodes with the
        // lowest slow `err_ema` (tie: lowest node index). Selecting by a slow score keeps
        // each column bound to the same node across ticks; ranking by the current output
        // magnitude swaps column identities whenever activations reorder (label switching
        // that scrambles the learned RLS weights once specialist nodes are active).
        // Eligible candidates are exactly the selected active nodes (at most
        // BACKBONE_NODES + K_SELECT); collecting them once avoids re-scanning all
        // MAX_NODES slots for each of the RLS_K columns. The (err_ema, index) selection
        // order is identical to scanning the full array.
        let mut cand = [0usize; MAX_NODES];
        let mut n_cand = 0usize;
        for i in 0..MAX_NODES {
            if fwd.selected[i] && self.nodes[i].active {
                cand[n_cand] = i;
                n_cand += 1;
            }
        }
        let mut used = [false; MAX_NODES];
        let mut slot = 0usize;
        while slot < RLS_K && slot < n_cand {
            let mut best_slot = usize::MAX;
            let mut best_err = f64::INFINITY;
            let mut best_node = usize::MAX;
            for j in 0..n_cand {
                if used[j] {
                    continue;
                }
                let ni = cand[j];
                let e = self.nodes[ni].err_ema;
                if e < best_err || (e == best_err && ni < best_node) {
                    best_err = e;
                    best_node = ni;
                    best_slot = j;
                }
            }
            if best_slot == usize::MAX {
                break;
            }
            used[best_slot] = true;
            phi[D + slot] = fwd.out[best_node] as f64;
            slot += 1;
        }
        phi[RLS_DIM - 1] = 1.0;
        phi
    }

    /// Unclamped RLS dot product `w · phi` in f64 (shared by predict and update).
    #[inline]
    fn rls_dot_f64(&self, phi: &[f64; RLS_DIM]) -> f64 {
        let mut acc = 0.0f64;
        for i in 0..RLS_DIM {
            acc += self.rls_w[i] * phi[i];
        }
        acc
    }

    /// Clamped f32 normalized RLS prediction from a raw f64 dot product.
    #[inline]
    fn rls_norm_from_dot(acc: f64) -> f32 {
        if acc.is_finite() {
            (acc as f32).clamp(-B_CLAMP * 4.0, B_CLAMP * 4.0)
        } else {
            0.0
        }
    }

    #[inline]
    fn hedge_blend(w: f32, yb: f32, yr: f32) -> f32 {
        let y = (1.0 - w) * yb + w * yr;
        if y.is_finite() {
            y.clamp(-B_CLAMP * 4.0, B_CLAMP * 4.0)
        } else {
            yb
        }
    }

    /// Normalized RLS readout on a precomputed forward pass.
    #[inline]
    pub fn rls_predict_norm(&self, x_norm: &[f32; D], fwd: &ForwardPass) -> f32 {
        let phi = self.rls_phi(x_norm, fwd);
        Self::rls_norm_from_dot(self.rls_dot_f64(&phi))
    }

    /// Scalar normalized readout: pure RLS when `rls_enabled`; otherwise the online
    /// Hedge blend of the backbone output and the RLS readout weighted by `hedge_w`
    /// (0 = backbone only, 1 = pure RLS). Multi-head graphs keep their own readout.
    #[inline]
    pub fn scalar_readout_norm(&self, x_norm: &[f32; D], fwd: &ForwardPass) -> f32 {
        if self.head_dim > 1 {
            return fwd.y_norm;
        }
        if self.rls_enabled {
            return self.rls_predict_norm(x_norm, fwd);
        }
        if self.hedge_w <= 0.0 {
            return fwd.y_norm;
        }
        let yr = self.rls_predict_norm(x_norm, fwd);
        Self::hedge_blend(self.hedge_w, fwd.y_norm, yr)
    }

    /// Online Hedge weight update for the default scalar readout blend plus one RLS
    /// readout step. Multiplicative update: `w *= exp(-HEDGE_ETA * (e_rls^2 - e_base^2))`,
    /// clamped to `[0, HEDGE_W_MAX]`; once the weight collapses to 0 the RLS readout is
    /// bypassed on this graph (the backbone is clearly better). On feed-forward scalar
    /// graphs the downward exponent step is capped (`HEDGE_MAX_DOWN`) so a transient bad
    /// patch cannot collapse the weight to the absorbing 0 before the readout catches up.
    fn hedge_step(&mut self, x_norm: &[f32; D], y_norm: f32) {
        if self.head_dim > 1 || self.rls_enabled || self.hedge_w <= 0.0 {
            return;
        }
        let fwd = self.forward(x_norm);
        let yb = fwd.y_norm;
        let yr = self.rls_predict_norm(x_norm, &fwd);
        let phi = self.rls_phi(x_norm, &fwd);
        let eb = (y_norm - yb) as f64;
        let er = (y_norm - yr) as f64;
        if self.tick >= HEDGE_WARMUP_TICKS {
            let diff = (er * er - eb * eb).clamp(-1e4, 1e4);
            let down = if self.z_enabled { 2.0 } else { HEDGE_MAX_DOWN };
            let next = (self.hedge_w as f64) * ((-HEDGE_ETA * diff).clamp(-down, 2.0)).exp();
            self.hedge_w = next.clamp(0.0, HEDGE_W_MAX as f64) as f32;
        }
        self.rls_update(&phi, y_norm);
    }

    /// One damped recursive-least-squares step on the mixed feature vector.
    pub fn rls_update(&mut self, phi: &[f64; RLS_DIM], y_norm: f32) {
        let y_hat = self.rls_dot_f64(phi);
        self.rls_update_with_dot(phi, y_norm, y_hat);
    }

    /// RLS update reusing a precomputed f64 dot product `y_hat = w · phi`.
    fn rls_update_with_dot(&mut self, phi: &[f64; RLS_DIM], y_norm: f32, y_hat: f64) {
        let raw_e = (y_norm as f64) - y_hat;
        if !raw_e.is_finite() {
            return;
        }
        // Robust adaptive gate: skip the RLS update on outliers/spikes relative to the
        // running absolute-residual EMA (keeps the spike-robustness of the base learner).
        self.rls_err_ema = 0.95 * self.rls_err_ema + 0.05 * raw_e.abs().min(8.0);
        if raw_e.abs() > 3.0 * self.rls_err_ema.max(0.25) {
            return;
        }
        let e = raw_e.clamp(-8.0, 8.0);
        let mut px = [0.0f64; RLS_DIM];
        for i in 0..RLS_DIM {
            let mut s = 0.0f64;
            for j in 0..RLS_DIM {
                s += self.rls_p[i][j] * phi[j];
            }
            px[i] = s;
        }
        let mut denom = RLS_LAMBDA;
        for i in 0..RLS_DIM {
            denom += phi[i] * px[i];
        }
        if !denom.is_finite() || denom.abs() <= 1e-12 {
            return;
        }
        let inv = 1.0 / denom;
        for i in 0..RLS_DIM {
            let k_i = px[i] * inv;
            let w_next = self.rls_w[i] + k_i * e;
            if w_next.is_finite() {
                self.rls_w[i] = w_next.clamp(-8.0, 8.0);
            }
            for j in 0..RLS_DIM {
                let p_next = (self.rls_p[i][j] - k_i * px[j]) / RLS_LAMBDA;
                if p_next.is_finite() {
                    self.rls_p[i][j] = p_next.clamp(-1e6, 1e6);
                }
            }
        }
        // Covariance cap: bound exponential growth under weak/collinear excitation.
        let mut max_diag = 0.0f64;
        for i in 0..RLS_DIM {
            if self.rls_p[i][i] > max_diag {
                max_diag = self.rls_p[i][i];
            }
        }
        if max_diag > RLS_P_DIAG_MAX {
            let scale = RLS_P_DIAG_MAX / max_diag;
            for i in 0..RLS_DIM {
                for j in 0..RLS_DIM {
                    self.rls_p[i][j] *= scale;
                }
            }
        }
    }
}

impl Graph {
    #[inline]
    pub fn raw_encoder_active(&self) -> bool {
        (self.raw_dim as usize) > D
    }

    #[inline]
    fn raw_norm_value(&self, v: f32, i: usize) -> f32 {
        let n = self.raw_count as f64;
        let sd = ((self.raw_m2[i] + 1.0) / (n + 2.0) + 1e-12).sqrt();
        (((v as f64) - self.raw_mu[i]) / sd).clamp(-4.0, 4.0) as f32
    }

    /// Predict from a wide raw input slice (delegates to the exact 8-wide path when `raw_dim <= D`).
    pub fn predict_raw(&self, raw: &[f32], raw_dim: usize) -> f32 {
        let rd = raw_dim.clamp(D, MAX_RAW_IN);
        if rd <= D {
            if raw.len() < D {
                return 0.0;
            }
            let mut x = [0.0f32; D];
            x.copy_from_slice(&raw[..D]);
            return self.predict(&x);
        }
        let mut x_norm = [0.0f32; D];
        for j in 0..D {
            let idx = (self.raw_sel[j] as usize).min(rd - 1);
            x_norm[j] = self.raw_norm_value(raw[idx], idx);
        }
        let fwd = self.forward(&x_norm);
        let y_norm = self.scalar_readout_norm(&x_norm, &fwd);
        self.scaler.unscale_y(y_norm)
    }

    /// Online update from a wide raw input slice (`raw_dim > D`), or delegates to the
    /// exact legacy 8-wide update when `raw_dim <= D`.
    pub fn update_raw(&mut self, raw: &[f32], raw_dim: usize, y: f32) {
        let rd = raw_dim.clamp(D, MAX_RAW_IN);
        if rd <= D {
            if raw.len() < D {
                return;
            }
            let mut x = [0.0f32; D];
            x.copy_from_slice(&raw[..D]);
            self.update(&x, y);
            return;
        }
        if self.head_dim > 1 || raw.len() < rd || !y.is_finite() {
            return;
        }
        for v in raw.iter().take(rd) {
            if !v.is_finite() {
                return;
            }
        }
        let mut rnorm = [0.0f32; MAX_RAW_IN];
        for i in 0..rd {
            rnorm[i] = self.raw_norm_value(raw[i], i);
        }
        let mut x_norm = [0.0f32; D];
        let mut x_obs = [0.0f32; D];
        for j in 0..D {
            let idx = (self.raw_sel[j] as usize).min(rd - 1);
            x_norm[j] = rnorm[idx];
            x_obs[j] = raw[idx];
        }
        let y_norm = self.scaler.normalize_y(y);
        if self.rls_enabled && self.head_dim <= 1 {
            let fwd = self.forward(&x_norm);
            let y_hat_pre = self.rls_predict_norm(&x_norm, &fwd);
            let unc = self.uncertainty_from_forward(&fwd, &x_obs, &x_norm);
            self.observe_calibration(unc, (y_norm - y_hat_pre).abs());
            let phi = self.rls_phi(&x_norm, &fwd);
            self.rls_update(&phi, y_norm);
        } else if !self.rls_enabled && self.head_dim <= 1 {
            self.hedge_step(&x_norm, y_norm);
        }
        self.learn_normalized(&x_norm, &x_obs, y, y_norm);

        let yf = y_norm as f64;
        let inv = 1.0 / ((self.raw_count + 1) as f64);
        for i in 0..rd {
            let v = raw[i] as f64;
            let dl = v - self.raw_mu[i];
            self.raw_mu[i] += dl * inv;
            let dl2 = v - self.raw_mu[i];
            self.raw_m2[i] = (self.raw_m2[i] + dl * dl2).max(0.0);
            let xr = rnorm[i] as f64;
            self.raw_cov[i] = 0.98 * self.raw_cov[i] + xr * yf;
            self.raw_var[i] = 0.98 * self.raw_var[i] + xr * xr;
        }
        self.raw_y_var = 0.98 * self.raw_y_var + yf * yf;
        self.raw_count = self.raw_count.saturating_add(1);
        if !self.raw_selected
            && (self.raw_count as usize) >= RAW_SELECT_AT
            && (self.ring_len as usize) < crate::MIN_RING_FOR_MUTATION
            && (self.node_count as usize) <= BACKBONE_NODES
        {
            self.select_raw_features(rd);
        }
    }

    /// One-shot top-`D` raw-column selection by EWMA |corr(raw_i, y)|, chosen before any
    /// structural mutation is permitted. If the mapping changes, the backbone and ring are
    /// reset so subsequent rolls only observe post-selection features.
    fn select_raw_features(&mut self, rd: usize) {
        let yv = (self.raw_y_var + 1e-9).sqrt();
        let mut used = [false; MAX_RAW_IN];
        let mut new_sel = [0u8; D];
        for slot in 0..D {
            let mut best = usize::MAX;
            let mut best_score = f64::NEG_INFINITY;
            for i in 0..rd {
                if used[i] {
                    continue;
                }
                let denom = (self.raw_var[i] + 1e-9).sqrt() * yv;
                let score = self.raw_cov[i].abs() / denom;
                if score > best_score {
                    best_score = score;
                    best = i;
                }
            }
            if best == usize::MAX {
                best = slot.min(rd - 1);
            }
            used[best] = true;
            new_sel[slot] = best as u8;
        }
        let changed = new_sel != self.raw_sel;
        self.raw_sel = new_sel;
        self.raw_selected = true;
        if changed {
            for i in 0..BACKBONE_NODES {
                let n = &mut self.nodes[i];
                n.w = [0.0, 0.0, 0.0];
                n.alpha = [0.1, 0.1, 0.05];
                n.h = [0.0; FANIN + 1];
                n.v = [0.0; FANIN + 1];
            }
            self.ring_head = 0;
            self.ring_len = 0;
            self.probe_len = 0;
            self.ring_ep_start = 0;
            self.probe_ep_start = 0;
            self.centroid_seeded = 0;
            self.cooldown = self.cooldown.max(16);
        }
    }

    /// Shared scalar learning core after `x_norm` / `y_norm` have been produced.
    fn learn_normalized(&mut self, x_norm: &[f32; D], x_obs: &[f32; D], y_raw: f32, y_norm: f32) {
        self.tick = self.tick.saturating_add(1);
        self.seed_centroids_if_needed(x_norm);
        let fwd = self.forward(x_norm);
        self.learn_with_fwd(x_norm, x_obs, y_raw, y_norm, &fwd);
    }

    /// Fused variant: reuse a forward pass computed before the tick/centroid bookkeeping.
    /// Centroid seeding only touches backbone centroids during the first `BACKBONE_NODES`
    /// ticks, when the backbone-only forward fast path never reads centroids, so the
    /// reused forward pass is identical to the one `learn_normalized` would compute.
    fn learn_normalized_with_fwd(
        &mut self,
        x_norm: &[f32; D],
        x_obs: &[f32; D],
        y_raw: f32,
        y_norm: f32,
        fwd: &ForwardPass,
    ) {
        self.tick = self.tick.saturating_add(1);
        self.seed_centroids_if_needed(x_norm);
        self.learn_with_fwd(x_norm, x_obs, y_raw, y_norm, fwd);
    }

    fn learn_with_fwd(
        &mut self,
        x_norm: &[f32; D],
        x_obs: &[f32; D],
        y_raw: f32,
        y_norm: f32,
        fwd: &ForwardPass,
    ) {
        let err = (y_norm - fwd.y_norm) as f64;
        let mut unc_now = 0.0f32;
        if !self.rls_enabled {
            let unc = self.uncertainty_from_forward(fwd, x_obs, x_norm);
            self.observe_calibration(unc, (err as f32).abs());
            unc_now = unc;
        }
        self.backward_and_update(fwd, y_norm);
        self.push_ring(*x_norm, y_norm);
        self.scaler.observe(x_obs, y_raw);
        if self.z_enabled {
            self.step_latent(x_norm);
        }

        crate::memory::update_consolidation(self);
        let triggered = crate::detector::observe_surprise(self, err * err);
        // Post-landing Skill Bank recall countdown (P18): armed by the Stage-1 hard reset
        // below, decremented on each later tick; fires once after `LANDING_RECALL_DELAY`
        // ticks when both post-shift windows are in the ring.
        if self.bank_recall_pending > 0 {
            self.bank_recall_pending -= 1;
            if self.bank_recall_pending == 0 {
                let _ = crate::memory::recall_after_landing(self);
            }
        }
        if triggered && self.rls_enabled {
            // RLS regime-shift reopen: the readout replaces the backbone as the predictor,
            // so hard backbone resets stay disabled while it is active.
            // On a CUSUM shift only a strong surprise jump (surprise > RLS_REOPEN_RATIO *
            // ema) re-opens the readout: inflate the covariance diagonal (keeps P SPD, raises
            // gains) and decay readout weights so the new regime is learned in a few ticks.
            // Mild/seasonal drift keeps the accumulated mapping. Clearing CUSUM/cooldown avoids
            // repeated firing on the high-error plateau after a genuine flip.
            // High-EMA triggers without a CUSUM shift instead propose structural mutations so
            // the readout gets nonlinear specialist activation columns to mix in (accepted
            // only on a large held-out gain, `RLS_MUTATION_MARGIN`).
            if self.cusum >= crate::detector::CUSUM_THRESHOLD {
                if self.global_surprise
                    > RLS_REOPEN_RATIO * self.global_err_ema.max(0.05)
                {
                    for i in 0..RLS_DIM {
                        self.rls_p[i][i] += RLS_REOPEN_P_ADD;
                        self.rls_w[i] *= RLS_REOPEN_W_SCALE;
                    }
                }
                self.cusum = 0.0;
                self.cooldown = 12;
            } else {
                let _ = crate::evolver::try_mutate(self);
            }
        } else if triggered {
            // Two-stage plasticity hierarchy:
            // Stage 1 (Fast Synaptic Deconsolidation): on an abrupt CUSUM shift, archive
            // high-value specialists to the Skill Bank, clear stale specialist interference,
            // and re-open backbone plasticity; give Autostep a short settling window (12 ticks)
            // before invoking structural search so pure linear shifts adapt at sub-us speed.
            if self.cusum >= crate::detector::CUSUM_THRESHOLD {
                // Calibrated-uncertainty gate: only wipe weights when the error actually
                // exceeds the model's own calibrated interval (`unc_q * unc`); a trigger
                // inside the predicted uncertainty is noise/imputation, not a regime shift.
                let z_now =
                    (err.abs() / (self.unc_q.max(1e-3) as f64 * unc_now.max(1e-3) as f64)).max(0.0);
                if z_now < RESET_UNCERTAINTY_Z as f64 {
                    self.cusum = 0.0;
                    self.cooldown = 12;
                } else {
                    for i in BACKBONE_NODES..MAX_NODES {
                        if self.nodes[i].active && self.nodes[i].err_ema > 0.30 {
                            let score = (1.0 / (1.0 + self.nodes[i].baseline_err_ema)) as f32;
                            let _ = crate::memory::archive_node_to_bank(self, i, score);
                            let _ = self.free_node(i);
                        }
                    }
                    for i in 0..BACKBONE_NODES {
                        let n = &mut self.nodes[i];
                        if n.active {
                            for k in 0..(FANIN + 1) {
                                n.w[k] *= 0.05;
                                n.alpha[k] = ALPHA_MAX_BACKBONE;
                                n.h[k] = 0.0;
                            }
                        }
                    }
                    // The Stage-1 wipe resets the backbone but the mixed RLS readout would
                    // otherwise stay stale on the old regime; on a strong-surprise shift
                    // mirror the pure-RLS reopen (covariance inflation + partial weight
                    // decay) so the blend expert re-learns the new mapping in a few ticks.
                    if self.global_surprise > RLS_REOPEN_RATIO * self.global_err_ema.max(0.05) {
                        for i in 0..RLS_DIM {
                            self.rls_p[i][i] += RLS_REOPEN_P_ADD;
                            self.rls_w[i] *= HEDGE_REOPEN_W_SCALE;
                        }
                    }
                    self.cusum = 0.0;
                    self.global_err_ema = 0.25;
                    self.global_err_var = 0.15;
                    self.global_surprise = 0.25;
                    self.cooldown = 12;
                    // Arm the post-landing Skill Bank recall once the recent ring window
                    // holds post-shift samples (P18).
                    self.bank_recall_pending = LANDING_RECALL_DELAY;
                }
            } else {
                // Stage 2 (Structural Plasticity): synaptic Autostep alone could not reduce
                // persistent unexplained error -> spawn/compose/recall structural features.
                let _ = crate::evolver::try_mutate(self);
            }
        }
    }
}

impl Predictor for Graph {
    fn name(&self) -> &'static str {
        "morphcore"
    }

    fn predict(&self, x: &[f32; D]) -> f32 {
        if self.head_dim > 1 {
            return self.predict_multi(x)[0];
        }
        let x_norm = self.scaler.normalize_x(x);
        let fwd = self.forward(&x_norm);
        let y_norm = self.scalar_readout_norm(&x_norm, &fwd);
        self.scaler.unscale_y(y_norm)
    }

    fn update(&mut self, x: &[f32; D], y: f32) {
        if !is_finite_sample(x, y) {
            return;
        }
        if self.head_dim > 1 {
            let mut y_vec = self.predict_multi(x);
            y_vec[0] = y;
            self.update_multi(x, &y_vec);
            return;
        }
        let x_norm = self.scaler.normalize_x(x);
        let y_norm = self.scaler.normalize_y(y);
        if self.rls_enabled && self.head_dim <= 1 {
            let fwd = self.forward(&x_norm);
            let y_hat_pre = self.rls_predict_norm(&x_norm, &fwd);
            let unc = self.uncertainty_from_forward(&fwd, x, &x_norm);
            self.observe_calibration(unc, (y_norm - y_hat_pre).abs());
            let phi = self.rls_phi(&x_norm, &fwd);
            self.rls_update(&phi, y_norm);
        } else if !self.rls_enabled && self.head_dim <= 1 {
            self.hedge_step(&x_norm, y_norm);
        }
        self.learn_normalized(&x_norm, x, y, y_norm);
    }

    /// Fused predict+update: one normalization, one forward pass, one `rls_phi` and one
    /// RLS dot shared by the prediction, the Hedge/RLS readout update and the backbone
    /// update. The operation order matches `predict(x)` followed by `update(x, y)`
    /// bit-for-bit, including early return on non-finite samples.
    fn step(&mut self, x: &[f32; D], y: f32) -> f32 {
        if self.head_dim > 1 {
            let y_hat = self.predict(x);
            self.update(x, y);
            return y_hat;
        }
        let x_norm = self.scaler.normalize_x(x);
        let fwd = self.forward(&x_norm);
        if self.rls_enabled {
            let phi = self.rls_phi(&x_norm, &fwd);
            let acc = self.rls_dot_f64(&phi);
            let yr = Self::rls_norm_from_dot(acc);
            let y_hat = self.scaler.unscale_y(yr);
            if !is_finite_sample(x, y) {
                return y_hat;
            }
            let y_norm = self.scaler.normalize_y(y);
            let unc = self.uncertainty_from_forward(&fwd, x, &x_norm);
            self.observe_calibration(unc, (y_norm - yr).abs());
            self.rls_update_with_dot(&phi, y_norm, acc);
            self.learn_normalized_with_fwd(&x_norm, x, y, y_norm, &fwd);
            return y_hat;
        }
        if self.hedge_w <= 0.0 {
            let y_hat = self.scaler.unscale_y(fwd.y_norm);
            if !is_finite_sample(x, y) {
                return y_hat;
            }
            let y_norm = self.scaler.normalize_y(y);
            self.learn_normalized_with_fwd(&x_norm, x, y, y_norm, &fwd);
            return y_hat;
        }
        let phi = self.rls_phi(&x_norm, &fwd);
        let acc = self.rls_dot_f64(&phi);
        let yr = Self::rls_norm_from_dot(acc);
        let y_blend = Self::hedge_blend(self.hedge_w, fwd.y_norm, yr);
        let y_hat = self.scaler.unscale_y(y_blend);
        if !is_finite_sample(x, y) {
            return y_hat;
        }
        let y_norm = self.scaler.normalize_y(y);
        let yb = fwd.y_norm;
        let eb = (y_norm - yb) as f64;
        let er = (y_norm - yr) as f64;
        if self.tick >= HEDGE_WARMUP_TICKS {
            let diff = (er * er - eb * eb).clamp(-1e4, 1e4);
            let down = if self.z_enabled { 2.0 } else { HEDGE_MAX_DOWN };
            let next = (self.hedge_w as f64) * ((-HEDGE_ETA * diff).clamp(-down, 2.0)).exp();
            self.hedge_w = next.clamp(0.0, HEDGE_W_MAX as f64) as f32;
        }
        self.rls_update_with_dot(&phi, y_norm, acc);
        self.learn_normalized_with_fwd(&x_norm, x, y, y_norm, &fwd);
        y_hat
    }

    fn state_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
    }

    fn topology_hash(&self) -> u64 {
        self.compute_topology_hash()
    }

    fn committed_mutations(&self) -> u32 {
        self.committed_mutations
    }
}
