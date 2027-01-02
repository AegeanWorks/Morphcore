//! L1-cache-resident flat-arena compositional DAG (`Copy`, `#[repr(C)]`, zero hot-loop allocs).

use crate::prng::SplitMix64;
use crate::scaler::OnlineScaler;
use crate::{
    ALPHA_FLOOR_YOUNG, D, EXTRA_HEADS, FANIN, LATENT_DIM, LATENT_IN, MAX_EDGES, MAX_HEADS,
    HEDGE_W_INIT, MAX_NODES, MAX_RAW_IN, PROBE_RING_CAP, RING_CAP, RLS_DIM, SKILL_BANK_CAP, UNC_Q_INIT,
};

/// Number of paired linear backbone nodes covering all `D = 8` raw features (`4 × 2 = 8`).
pub const BACKBONE_NODES: usize = D / FANIN;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BasisId {
    Linear = 0,
    Abs = 1,
    TanhLut = 2,
    Product = 3,
    Threshold = 4,
    /// Unit-amplitude sinusoid `sin(w0 * v0 + b)` on port 0 (learned frequency/phase).
    Sin = 5,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PortRef {
    Raw(u8) = 0,
    Node(u8) = 1,
    Latent(u8) = 2,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MotifPort {
    Raw(u8) = 0,
    Local(u8) = 1,
    Latent(u8) = 2,
}

const _: () = assert!(core::mem::size_of::<PortRef>() == 2);
const _: () = assert!(core::mem::size_of::<MotifPort>() == 2);

#[derive(Copy, Clone, Debug, PartialEq)]
#[repr(C)]
pub struct Node {
    // HOT fields (first cache lines: routing, depth, utility, centroid)
    pub active: bool,
    pub depth: u8,
    pub basis: BasisId,
    pub is_backbone: bool,
    pub ports: [PortRef; FANIN],
    pub gen: u16,
    pub age: u32,
    pub active_age: u32,
    pub last_active_tick: u32,
    pub centroid: [f32; D],
    pub err_ema: f64,
    pub baseline_err_ema: f64,
    pub utility: f64,
    pub hist_probe_score: f32,
    pub resistance: f32,
    // COLD fields (Autostep parameters & traces)
    pub w: [f32; FANIN + 1],
    pub alpha: [f64; FANIN + 1],
    pub h: [f64; FANIN + 1],
    pub v: [f64; FANIN + 1],
    pub surprise_ema: f64,
}

impl Node {
    pub const fn empty() -> Self {
        Self {
            active: false,
            depth: 0,
            basis: BasisId::Linear,
            is_backbone: false,
            ports: [PortRef::Raw(0); FANIN],
            gen: 0,
            age: 0,
            active_age: 0,
            last_active_tick: 0,
            centroid: [0.0; D],
            err_ema: 0.0,
            baseline_err_ema: 0.0,
            utility: 0.0,
            hist_probe_score: 0.0,
            resistance: 1.0,
            w: [0.0; FANIN + 1],
            alpha: [ALPHA_FLOOR_YOUNG; FANIN + 1],
            h: [0.0; FANIN + 1],
            v: [0.0; FANIN + 1],
            surprise_ema: 0.0,
        }
    }

    #[inline]
    pub fn dist2(&self, x: &[f32; D]) -> f64 {
        let mut s = 0.0f64;
        for i in 0..D {
            let d = (self.centroid[i] - x[i]) as f64;
            s += d * d;
        }
        s
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
#[repr(C)]
pub struct Edge {
    pub active: bool,
    pub dst: u8,
    pub src: u8,
    pub src_gen: u16,
    pub gate: f32,
    pub err_ema: f64,
}

impl Edge {
    pub const fn empty() -> Self {
        Self {
            active: false,
            dst: 0,
            src: 0,
            src_gen: 0,
            gate: 1.0,
            err_ema: 0.0,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
#[repr(C)]
pub struct MotifNode {
    pub basis: BasisId,
    pub ports: [MotifPort; FANIN],
    pub w: [f32; FANIN + 1],
    pub alpha_init: f32,
}

impl MotifNode {
    pub const fn empty() -> Self {
        Self {
            basis: BasisId::Linear,
            ports: [MotifPort::Raw(0); FANIN],
            w: [0.0; FANIN + 1],
            alpha_init: ALPHA_FLOOR_YOUNG as f32,
        }
    }
}

/// Self-contained 1-2 node motif (zero raw slot indices; immune to recycling aliasing).
#[derive(Copy, Clone, Debug, PartialEq)]
#[repr(C)]
pub struct SkillMotif {
    pub active: bool,
    pub node_count: u8,
    pub edge_count: u8,
    pub internal_edge: (u8, u8),
    pub nodes: [MotifNode; 2],
    pub centroid: [f32; D],
    pub probe_score: f32,
    pub created_tick: u32,
}

impl SkillMotif {
    pub const fn empty() -> Self {
        Self {
            active: false,
            node_count: 0,
            edge_count: 0,
            internal_edge: (0, 0),
            nodes: [MotifNode::empty(); 2],
            centroid: [0.0; D],
            probe_score: 0.0,
            created_tick: 0,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
#[repr(C)]
pub struct RingSample {
    pub x: [f32; D],
    pub y: f32,
    pub y_extra: [f32; EXTRA_HEADS],
}

impl RingSample {
    pub const fn empty() -> Self {
        Self {
            x: [0.0; D],
            y: 0.0,
            y_extra: [0.0; EXTRA_HEADS],
        }
    }
}

const _: () = assert!(core::mem::size_of::<RingSample>() == 48);

#[derive(Copy, Clone, Debug, PartialEq)]
#[repr(C)]
pub struct Graph {
    pub nodes: [Node; MAX_NODES],
    pub node_count: u8,
    pub free_nodes: [u8; MAX_NODES],
    pub free_node_count: u8,
    pub edges: [Edge; MAX_EDGES],
    pub edge_count: u16,
    pub free_edges: [u16; MAX_EDGES],
    pub free_edge_count: u16,
    pub skills: [SkillMotif; SKILL_BANK_CAP],
    pub skill_count: u8,
    pub ring: [RingSample; RING_CAP],
    pub ring_head: u8,
    pub ring_len: u8,
    pub probe_ring: [RingSample; PROBE_RING_CAP],
    pub probe_len: u8,
    // Episode-boundary bitmasks (bit i set iff ring/probe slot i starts an episode after reset_episode_state()).
    pub ring_ep_start: u64,
    pub probe_ep_start: u64,
    pub ep_reset_pending: bool,
    // Post-landing Skill Bank recall countdown (P18): set to `LANDING_RECALL_DELAY` on a
    // Stage-1 hard reset, decremented each tick; when it reaches 0 the post-shift train
    // slice is matched against the bank and the winner validated on the shadow window.
    pub bank_recall_pending: u8,
    pub scaler: OnlineScaler,
    pub centroid_seeded: u8,
    pub cooldown: u32,
    pub tick: u32,
    pub committed_mutations: u32,
    pub global_surprise: f64,
    pub global_err_ema: f64,
    pub global_err_var: f64,
    pub cusum: f64,
    pub rng: SplitMix64,
    // Internal recurrent working memory (L1-resident, bounded in [-1, 1], opt-in via z_enabled).
    pub z: [f32; LATENT_DIM],
    pub z_prev: [f32; LATENT_DIM],
    pub z_cand: [f32; LATENT_DIM],
    pub z_gate: [f32; LATENT_DIM],
    pub u_prev: [f32; LATENT_IN],
    pub z_w: [[f32; LATENT_IN]; LATENT_DIM],
    pub z_gate_w: [[f32; LATENT_IN]; LATENT_DIM],
    pub z_gate_b: [f32; LATENT_DIM],
    pub z_elig_w: [[f32; LATENT_IN]; LATENT_DIM],
    pub z_elig_g: [[f32; LATENT_IN]; LATENT_DIM],
    pub z_enabled: bool,
    // Shared-trunk multi-output readout (`head_dim == 1` uses exact legacy scalar fast-path).
    pub head_dim: u8,
    pub head_w: [[f32; MAX_NODES]; MAX_HEADS],
    pub head_b: [f32; MAX_HEADS],
    pub head_mu_y: [f64; EXTRA_HEADS],
    pub head_m2_y: [f64; EXTRA_HEADS],
    pub head_err_ema: [f64; EXTRA_HEADS],
    // Opt-in wide raw-input encoder (inactive while `raw_dim == D`): Welford stats,
    // EWMA relevance moments, and a one-shot slot->raw-column selection chosen before
    // the first structural mutation is allowed.
    pub raw_dim: u8,
    pub raw_count: u32,
    pub raw_mu: [f64; MAX_RAW_IN],
    pub raw_m2: [f64; MAX_RAW_IN],
    pub raw_cov: [f64; MAX_RAW_IN],
    pub raw_var: [f64; MAX_RAW_IN],
    pub raw_y_var: f64,
    pub raw_sel: [u8; D],
    pub raw_selected: bool,
    // Opt-in mixed ridge-RLS readout (scalar graphs; inactive while false).
    // `w`/`p` are maintained in f64 and never touched when disabled.
    pub rls_enabled: bool,
    pub rls_w: [f64; RLS_DIM],
    pub rls_p: [[f64; RLS_DIM]; RLS_DIM],
    pub rls_err_ema: f64,
    // Online uncertainty calibration (P11 M5): `unc_q` is the running quantile multiplier
    // so that `[y_hat - unc_q * unc * std_y, y_hat + unc_q * unc * std_y]` reaches the
    // target empirical coverage; `unc_n` counts observations for the annealing rate.
    pub unc_q: f32,
    pub unc_n: u32,
    // Online exponential-gradient blend weight between the scalar backbone output and the
    // RLS readout (0 = backbone only, 1 = pure RLS readout); see `HEDGE_ETA`.
    pub hedge_w: f32,
    // Cumulative Skill Bank event counters (saturating, live in the existing tail padding,
    // so `size_of::<Graph>()` stays 21,288 B): successful motif archives and committed
    // motif recalls since creation.
    pub bank_archives: u16,
    pub bank_recalls: u16,
}

// Compile-time L1-cache guarantee (<= 24,576 bytes).
const _: () = assert!(core::mem::size_of::<Graph>() <= 24_576);

impl Graph {
    /// Deterministic cold-start bootstrap with `BACKBONE_NODES = 4` paired depth-0
    /// linear nodes covering all `D = 8` raw input features.
    pub fn new(seed: u64) -> Self {
        let mut g = Self {
            nodes: [Node::empty(); MAX_NODES],
            node_count: BACKBONE_NODES as u8,
            free_nodes: [0u8; MAX_NODES],
            free_node_count: (MAX_NODES - BACKBONE_NODES) as u8,
            edges: [Edge::empty(); MAX_EDGES],
            edge_count: 0,
            free_edges: [0u16; MAX_EDGES],
            free_edge_count: MAX_EDGES as u16,
            skills: [SkillMotif::empty(); SKILL_BANK_CAP],
            skill_count: 0,
            ring: [RingSample::empty(); RING_CAP],
            ring_head: 0,
            ring_len: 0,
            probe_ring: [RingSample::empty(); PROBE_RING_CAP],
            probe_len: 0,
            ring_ep_start: 0,
            probe_ep_start: 0,
            ep_reset_pending: false,
            bank_recall_pending: 0,
            scaler: OnlineScaler::new(),
            centroid_seeded: 0,
            cooldown: 0,
            tick: 0,
            committed_mutations: 0,
            global_surprise: 0.0,
            global_err_ema: 0.0,
            global_err_var: 1e-3,
            cusum: 0.0,
            rng: SplitMix64::new(seed),
            z: [0.0; LATENT_DIM],
            z_prev: [0.0; LATENT_DIM],
            z_cand: [0.0; LATENT_DIM],
            z_gate: [0.15; LATENT_DIM],
            u_prev: [0.0; LATENT_IN],
            z_w: [[0.0; LATENT_IN]; LATENT_DIM],
            z_gate_w: [[0.0; LATENT_IN]; LATENT_DIM],
            z_gate_b: [-1.2; LATENT_DIM],
            z_elig_w: [[0.0; LATENT_IN]; LATENT_DIM],
            z_elig_g: [[0.0; LATENT_IN]; LATENT_DIM],
            z_enabled: false,
            head_dim: 1,
            head_w: [[0.0; MAX_NODES]; MAX_HEADS],
            head_b: [0.0; MAX_HEADS],
            head_mu_y: [0.0; EXTRA_HEADS],
            head_m2_y: [0.0; EXTRA_HEADS],
            head_err_ema: [0.0; EXTRA_HEADS],
            raw_dim: D as u8,
            raw_count: 0,
            raw_mu: [0.0; MAX_RAW_IN],
            raw_m2: [0.0; MAX_RAW_IN],
            raw_cov: [0.0; MAX_RAW_IN],
            raw_var: [0.0; MAX_RAW_IN],
            raw_y_var: 0.0,
            raw_sel: [0, 1, 2, 3, 4, 5, 6, 7],
            raw_selected: false,
            rls_enabled: false,
            rls_w: [0.0; RLS_DIM],
            rls_p: core::array::from_fn(|i| core::array::from_fn(|j| if i == j { 1.0 } else { 0.0 })),
            rls_err_ema: 0.5,
            unc_q: UNC_Q_INIT,
            unc_n: 0,
            hedge_w: HEDGE_W_INIT,
            bank_archives: 0,
            bank_recalls: 0,
        };

        // Symmetry-breaking SplitMix64 init for recurrent drive/gate weights (prevents z===0 deadlock).
        let mut init_rng = SplitMix64::new(seed ^ 0x9E37_79B9_7F4A_7C15);
        for r in 0..LATENT_DIM {
            for j in 0..LATENT_IN {
                g.z_w[r][j] = init_rng.next_f32_signed() * 0.35;
                g.z_gate_w[r][j] = init_rng.next_f32_signed() * 0.25;
            }
            // Seed gentle distinct input affinity per register for fast cold-start temporal capture.
            g.z_w[r][r % D] = 0.65;
            g.z_gate_b[r] = -1.2 + 0.35 * (r as f32);
        }

        for i in 0..BACKBONE_NODES {
            let f0 = (i * FANIN) as u8;
            let f1 = (i * FANIN + 1) as u8;
            let n = &mut g.nodes[i];
            n.active = true;
            n.depth = 0;
            n.basis = BasisId::Linear;
            n.is_backbone = true;
            n.ports = [PortRef::Raw(f0), PortRef::Raw(f1)];
            n.gen = 1;
            n.w = [0.0, 0.0, 0.0];
            n.alpha = [0.1, 0.1, 0.05];
            n.baseline_err_ema = 0.25;
            n.err_ema = 0.25;
        }

        // Fill free-node stack in descending order so pop() returns lowest index first.
        for k in 0..(MAX_NODES - BACKBONE_NODES) {
            g.free_nodes[k] = (MAX_NODES - 1 - k) as u8;
        }
        for k in 0..MAX_EDGES {
            g.free_edges[k] = (MAX_EDGES - 1 - k) as u16;
        }
        g
    }

    /// Cold-start `Graph` with internal recurrent working memory enabled from tick 0.
    pub fn new_recurrent(seed: u64) -> Self {
        let mut g = Self::new(seed);
        g.z_enabled = true;
        g
    }

    /// Cold-start scalar `Graph` with the opt-in mixed ridge-RLS readout enabled.
    pub fn new_rls(seed: u64) -> Self {
        let mut g = Self::new(seed);
        g.rls_enabled = true;
        g
    }

    /// Cold-start scalar `Graph` with the wide raw-input encoder enabled when
    /// `raw_dim > D` (`raw_dim` clamped to `D..=MAX_RAW_IN`; `<= D` stays the exact
    /// legacy 8-wide path). Uses `predict_raw`/`update_raw` for wide streams.
    pub fn new_raw(seed: u64, raw_dim: usize) -> Self {
        let mut g = Self::new(seed);
        let rd = raw_dim.clamp(D, MAX_RAW_IN);
        g.raw_dim = rd as u8;
        for j in 0..D {
            g.raw_sel[j] = j as u8;
        }
        g
    }

    /// Cold-start shared-trunk multi-output `Graph` (`head_dim` clamped to `1..=MAX_HEADS`).
    /// Does not perturb `g.rng`; seeds symmetric `head_w[0..K]` backbone readouts via local PRNG.
    pub fn new_multi(seed: u64, head_dim: u8) -> Self {
        let mut g = Self::new(seed);
        let k = (head_dim as usize).clamp(1, MAX_HEADS);
        g.head_dim = k as u8;
        if k > 1 {
            for i in 0..BACKBONE_NODES {
                g.nodes[i].w = [0.5, 0.0, 0.0];
                g.head_w[0][i] = 1.0;
            }
            let mut hrng = SplitMix64::new(seed ^ 0xBF58_476D_1CE4_E5B9);
            for h in 1..k {
                for i in 0..BACKBONE_NODES {
                    let v = hrng.next_f32_signed() * 0.15;
                    g.head_w[h][i] = if v.abs() < 0.03 { 0.08 } else { v };
                }
            }
        }
        g
    }

    /// Cold-start recurrent + multi-output `Graph` (`z_enabled = true`, `head_dim` in `1..=MAX_HEADS`).
    pub fn new_recurrent_multi(seed: u64, head_dim: u8) -> Self {
        let mut g = Self::new_multi(seed, head_dim);
        g.z_enabled = true;
        g
    }

    #[inline]
    pub fn head_mu_y_at(&self, h: usize) -> f64 {
        if h == 0 {
            self.scaler.mu_y
        } else {
            self.head_mu_y[(h - 1).min(EXTRA_HEADS - 1)]
        }
    }

    #[inline]
    pub fn head_std_y_at(&self, h: usize) -> f64 {
        if h == 0 {
            self.scaler.std_y()
        } else {
            let m2 = self.head_m2_y[(h - 1).min(EXTRA_HEADS - 1)];
            let var = ((m2 + 1.0) / ((self.scaler.count + 2) as f64)).max(0.0);
            var.sqrt().max(1e-6)
        }
    }

    #[inline]
    pub fn normalize_y_head(&self, h: usize, y: f32) -> f32 {
        (((y as f64) - self.head_mu_y_at(h)) / self.head_std_y_at(h)) as f32
    }

    #[inline]
    pub fn unscale_y_head(&self, h: usize, y_norm: f32) -> f32 {
        ((y_norm as f64) * self.head_std_y_at(h) + self.head_mu_y_at(h)) as f32
    }

    /// Reset transient recurrent working memory & eligibility traces between independent
    /// episodes while preserving all learned weights, DAG nodes, and Skill Bank motifs.
    /// Also marks the next pushed `ring` sample as an episode boundary so offline
    /// evolver rolls (`analyze_residuals`, warmup, held-out eval) mirror episode resets.
    pub fn reset_episode_state(&mut self) {
        self.reset_episode_state_transient();
        self.ep_reset_pending = true;
    }

    /// Clear transient recurrent state without marking an episode boundary (used by
    /// synthetic offline rolls at recorded boundary samples).
    #[inline]
    pub fn reset_episode_state_transient(&mut self) {
        self.z = [0.0; LATENT_DIM];
        self.z_prev = [0.0; LATENT_DIM];
        self.z_cand = [0.0; LATENT_DIM];
        self.z_gate = [0.15; LATENT_DIM];
        self.u_prev = [0.0; LATENT_IN];
        self.z_elig_w = [[0.0; LATENT_IN]; LATENT_DIM];
        self.z_elig_g = [[0.0; LATENT_IN]; LATENT_DIM];
    }

    /// Allocate a free node slot (deterministic lowest-available-index).
    pub fn alloc_node(&mut self) -> Option<usize> {
        if self.free_node_count == 0 {
            return None;
        }
        self.free_node_count -= 1;
        let idx = self.free_nodes[self.free_node_count as usize] as usize;
        let next_gen = self.nodes[idx].gen.wrapping_add(1).max(1);
        self.nodes[idx] = Node::empty();
        self.nodes[idx].active = true;
        self.nodes[idx].gen = next_gen;
        for h in 0..MAX_HEADS {
            self.head_w[h][idx] = 0.0;
        }
        self.node_count += 1;
        Some(idx)
    }

    /// Free a non-backbone node slot and deactivate any edges referencing it.
    pub fn free_node(&mut self, idx: usize) -> bool {
        if idx >= MAX_NODES || !self.nodes[idx].active || self.nodes[idx].is_backbone {
            return false;
        }
        self.nodes[idx].active = false;
        for h in 0..MAX_HEADS {
            self.head_w[h][idx] = 0.0;
        }
        self.node_count -= 1;
        self.free_nodes[self.free_node_count as usize] = idx as u8;
        self.free_node_count += 1;
        // Clean up incident edges.
        for e_idx in 0..MAX_EDGES {
            if self.edges[e_idx].active
                && (self.edges[e_idx].src as usize == idx || self.edges[e_idx].dst as usize == idx)
            {
                self.edges[e_idx].active = false;
                self.edge_count -= 1;
                self.free_edges[self.free_edge_count as usize] = e_idx as u16;
                self.free_edge_count += 1;
            }
        }
        true
    }

    /// Add a deduplicated, depth-checked edge `src -> dst` (`dst.depth > src.depth`).
    pub fn add_edge_checked(&mut self, src: u8, dst: u8) -> bool {
        let s = src as usize;
        let d = dst as usize;
        if s >= MAX_NODES || d >= MAX_NODES || !self.nodes[s].active || !self.nodes[d].active {
            return false;
        }
        if self.nodes[d].depth <= self.nodes[s].depth || self.free_edge_count == 0 {
            return false;
        }
        for e in &self.edges {
            if e.active && e.src == src && e.dst == dst {
                return false;
            }
        }
        self.free_edge_count -= 1;
        let e_idx = self.free_edges[self.free_edge_count as usize] as usize;
        self.edges[e_idx] = Edge {
            active: true,
            dst,
            src,
            src_gen: self.nodes[s].gen,
            gate: 1.0,
            err_ema: 0.0,
        };
        self.edge_count += 1;
        true
    }

    /// Push a normalized sample into `ring` (and capture early anchor samples into `probe_ring`).
    pub fn push_ring(&mut self, x_norm: [f32; D], y_norm: f32) {
        self.push_ring_multi(x_norm, [y_norm, 0.0, 0.0, 0.0]);
    }

    /// Push a normalized multi-head sample into `ring` (and `probe_ring`).
    pub fn push_ring_multi(&mut self, x_norm: [f32; D], y_norm: [f32; MAX_HEADS]) {
        let sample = RingSample {
            x: x_norm,
            y: y_norm[0],
            y_extra: [y_norm[1], y_norm[2], y_norm[3]],
        };
        let slot = self.ring_head as usize;
        self.ring[slot] = sample;
        let is_ep_start = self.ep_reset_pending;
        if is_ep_start {
            self.ring_ep_start |= 1u64 << slot;
        } else {
            self.ring_ep_start &= !(1u64 << slot);
        }
        self.ep_reset_pending = false;
        self.ring_head = ((slot + 1) % RING_CAP) as u8;
        if (self.ring_len as usize) < RING_CAP {
            self.ring_len += 1;
        }
        // Capture anchor samples spaced across early stream into fixed probe_ring.
        if (self.probe_len as usize) < PROBE_RING_CAP && (self.tick % 2 == 0) {
            let pslot = self.probe_len as usize;
            self.probe_ring[pslot] = sample;
            if is_ep_start {
                self.probe_ep_start |= 1u64 << pslot;
            } else {
                self.probe_ep_start &= !(1u64 << pslot);
            }
            self.probe_len += 1;
        }
    }

    /// Deterministic structural topology hash (changes whenever nodes/bases/ports/edges change).
    pub fn compute_topology_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mix = |acc: &mut u64, v: u64| {
            *acc ^= v;
            *acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
        };
        mix(&mut h, self.node_count as u64);
        mix(&mut h, self.edge_count as u64);
        for (i, n) in self.nodes.iter().enumerate() {
            if n.active {
                mix(&mut h, i as u64);
                mix(&mut h, n.depth as u64);
                mix(&mut h, n.basis as u64);
                for p in n.ports {
                    let pv = match p {
                        PortRef::Raw(r) => r as u64,
                        PortRef::Node(k) => 256 + k as u64,
                        PortRef::Latent(r) => 512 + r as u64,
                    };
                    mix(&mut h, pv);
                }
            }
        }
        h
    }
}
