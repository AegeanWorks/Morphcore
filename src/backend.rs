//! Pluggable execution backend boundary (PRINCIPLE-009).
//! Today `CpuL1Backend` runs the `19,808 B` `#[repr(C)] Copy` `Graph` directly
//! inside CPU L1 cache; future batched GPU swarms/rollouts can implement
//! `ReasoningBackend` behind `--features gpu` without touching `inspect`,
//! `serve`, or `chat`.

use crate::graph::Graph;
use crate::{Predictor, D};

/// Pluggable execution backend for communication layers (`inspect`, `serve`, `chat`).
pub trait ReasoningBackend {
    fn backend_name(&self) -> &'static str;
    fn predict_with_uncertainty(&self, x: &[f32; D]) -> (f32, f32);
    fn update(&mut self, x: &[f32; D], y: f32);
    fn graph(&self) -> &Graph;
    fn graph_mut(&mut self) -> &mut Graph;
    fn reset(&mut self, seed: u64);
    fn reset_episode(&mut self) {
        self.graph_mut().reset_episode_state();
    }
}

/// Default single-core L1-cache-resident CPU backend (`Box<Graph>` keeps the
/// `19,808 B` state off thread stacks).
pub struct CpuL1Backend {
    graph: Box<Graph>,
}

impl CpuL1Backend {
    pub fn new(seed: u64) -> Self {
        Self {
            graph: Box::new(Graph::new(seed)),
        }
    }

    pub fn new_recurrent(seed: u64) -> Self {
        Self {
            graph: Box::new(Graph::new_recurrent(seed)),
        }
    }

    pub fn new_multi(seed: u64, head_dim: u8) -> Self {
        Self {
            graph: Box::new(Graph::new_multi(seed, head_dim)),
        }
    }

    pub fn new_recurrent_multi(seed: u64, head_dim: u8) -> Self {
        Self {
            graph: Box::new(Graph::new_recurrent_multi(seed, head_dim)),
        }
    }

    pub fn from_graph(graph: Box<Graph>) -> Self {
        Self { graph }
    }
}

impl Default for CpuL1Backend {
    fn default() -> Self {
        Self::new(0x5EED_0001)
    }
}

impl ReasoningBackend for CpuL1Backend {
    fn backend_name(&self) -> &'static str {
        "cpu-l1"
    }

    fn predict_with_uncertainty(&self, x: &[f32; D]) -> (f32, f32) {
        self.graph.predict_with_uncertainty(x)
    }

    fn update(&mut self, x: &[f32; D], y: f32) {
        self.graph.update(x, y);
    }

    fn graph(&self) -> &Graph {
        &self.graph
    }

    fn graph_mut(&mut self) -> &mut Graph {
        &mut self.graph
    }

    fn reset(&mut self, seed: u64) {
        let recurrent = self.graph.z_enabled;
        let rls = self.graph.rls_enabled;
        let head_dim = self.graph.head_dim;
        *self.graph = if recurrent && head_dim > 1 {
            Graph::new_recurrent_multi(seed, head_dim)
        } else if head_dim > 1 {
            Graph::new_multi(seed, head_dim)
        } else if recurrent {
            Graph::new_recurrent(seed)
        } else if rls {
            Graph::new_rls(seed)
        } else {
            Graph::new(seed)
        };
    }
}
