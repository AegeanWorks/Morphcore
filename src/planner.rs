//! Active Multi-Step World-Model Planner (`H = 3` tree-shared stack DFS) and
//! 3-task anti-gaming planning benchmark suite (`morphcore plan`, 1 CPU core, 0 GPU).

use std::time::Instant;

use crate::baselines::FixedNlmsBaseline;
use crate::graph::Graph;
use crate::prng::SplitMix64;
use crate::{Predictor, D, MAX_HEADS};

const ACTIONS: [f32; 3] = [-1.0, 0.0, 1.0];
const GAMMA: f64 = 0.90;

#[derive(Clone, Debug)]
pub struct PlanTaskReport {
    pub name: &'static str,
    pub metric_label: &'static str,
    pub morphcore_metric: f64,
    pub greedy_or_ablation_metric: f64,
    pub linear_metric: f64,
    pub mutations: u32,
    pub elapsed_us: u64,
}

#[inline]
fn encode_physics_input(pos: f32, vel: f32, action: f32) -> [f32; D] {
    // Place independent state/action variables on distinct backbone channels (0, 2, 4, 6)
    // so a single shared-trunk Graph gives each head independent linear access to pos, vel, action.
    [pos, 0.0, vel, 0.0, action, 0.0, 1.0, 0.0]
}

/// Tree-shared stack DFS over `ACTIONS` (`A = 3`) up to `horizon` (`H <= 3`, `39` evals/tick).
/// Uses `step_latent_eval` (forward-only) and restores `graph.z` on every exit path.
pub fn plan_action_dfs(
    graph: &mut Graph,
    pos: f32,
    vel: f32,
    target_pos: f32,
    horizon: usize,
    lambda_unc: f64,
    use_learned_cost: bool,
) -> f32 {
    let h_cap = horizon.clamp(1, 3);
    let saved_z = graph.z;
    let mut best_action = 0.0f32;
    let mut best_cost = f64::INFINITY;

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        graph: &mut Graph,
        pos: f32,
        vel: f32,
        target_pos: f32,
        depth: usize,
        max_depth: usize,
        discount: f64,
        lambda_unc: f64,
        use_learned_cost: bool,
    ) -> f64 {
        let mut min_branch = f64::INFINITY;
        let z_here = graph.z;
        for &a in &ACTIONS {
            graph.z = z_here;
            let x = encode_physics_input(pos, vel, a);
            let (pred, unc) = graph.predict_multi_with_uncertainty(&x);
            let npos = pred[0].clamp(-4.0, 4.0);
            let nvel = pred[1].clamp(-4.0, 4.0);
            let ncost = pred[2].clamp(-2.0, 10.0);

            let err = (npos - target_pos) as f64;
            let step_cost = if use_learned_cost {
                err * err + 0.05 * (nvel as f64) * (nvel as f64) + (ncost.max(0.0) as f64)
                    + lambda_unc * (unc as f64)
            } else {
                err * err + 0.08 * (nvel as f64) * (nvel as f64) + lambda_unc * (unc as f64)
            };
            let mut total = discount * step_cost;
            if depth + 1 < max_depth {
                if graph.z_enabled {
                    let x_norm = graph.scaler.normalize_x(&x);
                    graph.step_latent_eval(&x_norm);
                }
                total += dfs(
                    graph,
                    npos,
                    nvel,
                    target_pos,
                    depth + 1,
                    max_depth,
                    discount * GAMMA,
                    lambda_unc,
                    use_learned_cost,
                );
            }
            if total < min_branch {
                min_branch = total;
            }
        }
        graph.z = z_here;
        min_branch
    }

    for &a0 in &ACTIONS {
        graph.z = saved_z;
        let x = encode_physics_input(pos, vel, a0);
        let (pred, unc) = graph.predict_multi_with_uncertainty(&x);
        let npos = pred[0].clamp(-4.0, 4.0);
        let nvel = pred[1].clamp(-4.0, 4.0);
        let ncost = pred[2].clamp(-2.0, 10.0);

        let err = (npos - target_pos) as f64;
        let step_cost = if use_learned_cost {
            err * err + 0.05 * (nvel as f64) * (nvel as f64) + (ncost.max(0.0) as f64)
                + lambda_unc * (unc as f64)
        } else {
            err * err + 0.08 * (nvel as f64) * (nvel as f64) + lambda_unc * (unc as f64)
        };
        let mut total = step_cost;
        if h_cap > 1 {
            if graph.z_enabled {
                let x_norm = graph.scaler.normalize_x(&x);
                graph.step_latent_eval(&x_norm);
            }
            total += dfs(
                graph,
                npos,
                nvel,
                target_pos,
                1,
                h_cap,
                GAMMA,
                lambda_unc,
                use_learned_cost,
            );
        }
        if total < best_cost {
            best_cost = total;
            best_action = a0;
        }
    }
    graph.z = saved_z;
    best_action
}

fn plan_linear_mpc(
    lins: &[FixedNlmsBaseline; 3],
    pos: f32,
    vel: f32,
    target_pos: f32,
    use_learned_cost: bool,
) -> f32 {
    let mut best_a = 0.0f32;
    let mut best_c = f64::INFINITY;
    for &a0 in &ACTIONS {
        let mut sp = pos;
        let mut sv = vel;
        let mut cost = 0.0f64;
        let mut disc = 1.0f64;
        for step in 0..3 {
            let a = if step == 0 { a0 } else { 0.0 };
            let x = encode_physics_input(sp, sv, a);
            sp = lins[0].predict(&x).clamp(-4.0, 4.0);
            sv = lins[1].predict(&x).clamp(-4.0, 4.0);
            let c_pred = lins[2].predict(&x).clamp(-2.0, 10.0);
            let err = (sp - target_pos) as f64;
            cost += disc
                * (err * err
                    + 0.06 * (sv as f64) * (sv as f64)
                    + if use_learned_cost {
                        c_pred.max(0.0) as f64
                    } else {
                        0.0
                    });
            disc *= GAMMA;
        }
        if cost < best_c {
            best_c = cost;
            best_a = a0;
        }
    }
    best_a
}

/// 1. Coupled 2D Euler Physics + Unobserved Actuator Lag + Mid-Episode Actuator Flip.
///    Single `18,728 B` recurrent multi-output `Graph` (`head_dim=3`, `H=3`) vs
///    `H=1` greedy MorphCore and 3-head Linear MPC (identical exploration schedule).
fn run_coupled_2d_physics_flip(seed: u64) -> PlanTaskReport {
    let t0 = Instant::now();
    let target = 0.60f32;
    let total_ticks = 260usize;
    let flip_tick = 110usize;
    let eval_start = 155usize;

    let run_mc = |horizon: usize, recurrent: bool| -> (f64, u32) {
        let mut g = if recurrent {
            Graph::new_recurrent_multi(seed, 3)
        } else {
            Graph::new_multi(seed, 3)
        };
        let mut rng = SplitMix64::new(seed ^ 0xA101);
        let (mut pos, mut vel, mut eff_a) = (0.0f32, 0.0f32, 0.0f32);
        let (mut se, mut n) = (0.0f64, 0u64);
        for t in 0..total_ticks {
            let sign = if t < flip_tick { 1.0f32 } else { -1.0f32 };
            let a = if t < 24 || (t >= flip_tick && t < flip_tick + 12) {
                ACTIONS[(rng.next_u64() as usize) % 3]
            } else {
                plan_action_dfs(&mut g, pos, vel, target, horizon, 0.03, false)
            };
            let x = encode_physics_input(pos, vel, a);
            // Euler position integration + unobserved 1st-order actuator lag.
            let pos_next = (pos + 0.25 * vel).clamp(-3.0, 3.0);
            eff_a = 0.55 * eff_a + 0.45 * sign * a;
            let vel_next = (0.88 * vel + 0.55 * eff_a).clamp(-3.0, 3.0);
            let err = pos_next - target;
            let cost_next = err * err;

            g.update_multi(&x, &[pos_next, vel_next, cost_next, 0.0]);
            pos = pos_next;
            vel = vel_next;
            if t >= eval_start {
                let e = (pos - target) as f64;
                se += e * e;
                n += 1;
            }
        }
        (se / (n.max(1) as f64), g.committed_mutations)
    };

    let (mc_mse, muts) = run_mc(3, true);
    let (greedy_mse, _) = run_mc(1, true);

    // 3-head Linear MPC baseline (identical exploration schedule).
    let mut lins = [
        FixedNlmsBaseline::default(),
        FixedNlmsBaseline::default(),
        FixedNlmsBaseline::default(),
    ];
    let mut rng = SplitMix64::new(seed ^ 0xA101);
    let (mut pos, mut vel, mut eff_a) = (0.0f32, 0.0f32, 0.0f32);
    let (mut lin_se, mut n) = (0.0f64, 0u64);
    for t in 0..total_ticks {
        let sign = if t < flip_tick { 1.0f32 } else { -1.0f32 };
        let a = if t < 24 || (t >= flip_tick && t < flip_tick + 12) {
            ACTIONS[(rng.next_u64() as usize) % 3]
        } else {
            plan_linear_mpc(&lins, pos, vel, target, false)
        };
        let x = encode_physics_input(pos, vel, a);
        let pos_next = (pos + 0.25 * vel).clamp(-3.0, 3.0);
        eff_a = 0.55 * eff_a + 0.45 * sign * a;
        let vel_next = (0.88 * vel + 0.55 * eff_a).clamp(-3.0, 3.0);
        let cost_next = (pos_next - target) * (pos_next - target);
        lins[0].update(&x, pos_next);
        lins[1].update(&x, vel_next);
        lins[2].update(&x, cost_next);
        pos = pos_next;
        vel = vel_next;
        if t >= eval_start {
            let e = (pos - target) as f64;
            lin_se += e * e;
            n += 1;
        }
    }

    PlanTaskReport {
        name: "1-coupled-2d-physics-flip",
        metric_label: "PostFlipMSE",
        morphcore_metric: mc_mse,
        greedy_or_ablation_metric: greedy_mse,
        linear_metric: lin_se / (n.max(1) as f64),
        mutations: muts,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

/// 2. 4-Class 2D-XOR Nonlinear Routing (`(sign(x0*x1), sign(x2*x3))` — strictly 25% linear ceiling)
///    with mid-stream class permutation at `t = 360`.
fn run_4class_nonlinear_routing(seed: u64) -> PlanTaskReport {
    let t0 = Instant::now();
    let mut g = Graph::new_multi(seed, 4);
    let mut lins = [
        FixedNlmsBaseline::default(),
        FixedNlmsBaseline::default(),
        FixedNlmsBaseline::default(),
        FixedNlmsBaseline::default(),
    ];
    let mut rng = SplitMix64::new(seed ^ 0xB202);

    let (mut mc_ok, mut lin_ok, mut n) = (0u64, 0u64, 0u64);
    let (mut pre_mc_ok, mut pre_n) = (0u64, 0u64);
    for t in 0..680 {
        let mut x = [0.0f32; D];
        for xi in &mut x {
            let s = if rng.next_f32_signed() >= 0.0 { 1.0 } else { -1.0 };
            *xi = s + rng.next_normal(0.08);
        }
        let b0 = if x[0] * x[1] >= 0.0 { 1usize } else { 0usize };
        let b1 = if x[2] * x[3] >= 0.0 { 1usize } else { 0usize };
        let raw_cls = (b0 << 1) | b1;
        // Mid-stream class permutation at t = 360.
        let cls = if t < 360 { raw_cls } else { (raw_cls + 1) % 4 };
        let mut y = [-1.0f32; MAX_HEADS];
        y[cls] = 1.0;

        let p_mc = g.predict_multi(&x);
        let mc_pred = (0..4)
            .max_by(|&a, &b| p_mc[a].total_cmp(&p_mc[b]))
            .unwrap_or(0);
        let lin_preds = [
            lins[0].predict(&x),
            lins[1].predict(&x),
            lins[2].predict(&x),
            lins[3].predict(&x),
        ];
        let lin_pred = (0..4)
            .max_by(|&a, &b| lin_preds[a].total_cmp(&lin_preds[b]))
            .unwrap_or(0);

        if (220..360).contains(&t) {
            if mc_pred == cls {
                pre_mc_ok += 1;
            }
            pre_n += 1;
        }
        if t >= 480 {
            if mc_pred == cls {
                mc_ok += 1;
            }
            if lin_pred == cls {
                lin_ok += 1;
            }
            n += 1;
        }

        g.update_multi(&x, &y);
        for h in 0..4 {
            lins[h].update(&x, y[h]);
        }
    }

    PlanTaskReport {
        name: "2-4class-xor-routing",
        metric_label: "PostPermAcc%",
        morphcore_metric: 100.0 * (mc_ok as f64) / (n.max(1) as f64),
        greedy_or_ablation_metric: 100.0 * (pre_mc_ok as f64) / (pre_n.max(1) as f64),
        linear_metric: 100.0 * (lin_ok as f64) / (n.max(1) as f64),
        mutations: g.committed_mutations,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

/// 3. Multi-Step Cliff Avoidance: momentum cart (`pos += 0.30*vel`, `vel = 0.85*vel + 0.50*a`)
///    tracking `target = 0.90` with an online-learned nonlinear cliff penalty (`+5.0` if `pos > 1.20`).
///    `H = 3` lookahead brakes before overshooting; `H = 1` greedy and Linear MPC overshoot into the cliff.
fn run_multi_step_avoidance(seed: u64) -> PlanTaskReport {
    let t0 = Instant::now();
    let target = 0.90f32;
    let cliff_pos = 1.20f32;
    let total_ticks = 240usize;
    let eval_start = 80usize;

    let run_mc = |horizon: usize| -> (f64, u32) {
        let mut g = Graph::new_multi(seed, 3);
        let mut rng = SplitMix64::new(seed ^ 0xC303);
        let (mut pos, mut vel) = (0.6f32, 0.4f32);
        let (mut total_cost, mut n) = (0.0f64, 0u64);
        for t in 0..total_ticks {
            let a = if t < 40 {
                ACTIONS[(rng.next_u64() as usize) % 3]
            } else {
                plan_action_dfs(&mut g, pos, vel, target, horizon, 0.02, true)
            };
            let x = encode_physics_input(pos, vel, a);
            let pos_next = (pos + 0.30 * vel).clamp(-2.5, 2.5);
            let vel_next = (0.85 * vel + 0.50 * a).clamp(-2.5, 2.5);
            let cliff_pen = if pos_next > cliff_pos { 5.0f32 } else { 0.0f32 };
            let err = pos_next - target;
            let step_cost = (err * err + cliff_pen) as f64;

            g.update_multi(&x, &[pos_next, vel_next, cliff_pen, 0.0]);
            pos = pos_next;
            vel = vel_next;
            if t >= eval_start {
                total_cost += step_cost;
                n += 1;
            }
        }
        (total_cost / (n.max(1) as f64), g.committed_mutations)
    };

    let (h3_cost, muts) = run_mc(3);
    let (h1_cost, _) = run_mc(1);

    let mut lins = [
        FixedNlmsBaseline::default(),
        FixedNlmsBaseline::default(),
        FixedNlmsBaseline::default(),
    ];
    let mut rng = SplitMix64::new(seed ^ 0xC303);
    let (mut pos, mut vel) = (0.6f32, 0.4f32);
    let (mut lin_cost, mut n) = (0.0f64, 0u64);
    for t in 0..total_ticks {
        let a = if t < 40 {
            ACTIONS[(rng.next_u64() as usize) % 3]
        } else {
            plan_linear_mpc(&lins, pos, vel, target, true)
        };
        let x = encode_physics_input(pos, vel, a);
        let pos_next = (pos + 0.30 * vel).clamp(-2.5, 2.5);
        let vel_next = (0.85 * vel + 0.50 * a).clamp(-2.5, 2.5);
        let cliff_pen = if pos_next > cliff_pos { 5.0f32 } else { 0.0f32 };
        let err = pos_next - target;
        lins[0].update(&x, pos_next);
        lins[1].update(&x, vel_next);
        lins[2].update(&x, cliff_pen);
        pos = pos_next;
        vel = vel_next;
        if t >= eval_start {
            lin_cost += (err * err + cliff_pen) as f64;
            n += 1;
        }
    }

    PlanTaskReport {
        name: "3-multi-step-avoidance",
        metric_label: "MeanCost",
        morphcore_metric: h3_cost,
        greedy_or_ablation_metric: h1_cost,
        linear_metric: lin_cost / (n.max(1) as f64),
        mutations: muts,
        elapsed_us: t0.elapsed().as_micros() as u64,
    }
}

/// Run all 3 multi-output & active multi-step planning benchmarks on `workers` threads (`0` = auto).
pub fn run_plan_suite_with_workers(seed: u64, workers: usize) -> (Vec<PlanTaskReport>, u64) {
    use crate::parallel::map_ordered;
    let t0 = Instant::now();
    let reports = map_ordered(3, workers, |i| match i {
        0 => run_coupled_2d_physics_flip(seed),
        1 => run_4class_nonlinear_routing(seed.wrapping_add(1)),
        _ => run_multi_step_avoidance(seed.wrapping_add(2)),
    });
    (reports, t0.elapsed().as_micros() as u64)
}

/// Run all 3 multi-output & active multi-step planning benchmarks and return `(reports, total_us)`.
pub fn run_plan_suite(seed: u64) -> (Vec<PlanTaskReport>, u64) {
    run_plan_suite_with_workers(seed, 1)
}
