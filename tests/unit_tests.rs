use std::time::Instant;

use morphcore::baselines::{
    FixedNlmsBaseline, FlatMoeBaseline, NoOpMeanBaseline, ResetNlmsBaseline,
};
use morphcore::benchmark::{generate_stream, run_baselines_suite, ScenarioId};
use morphcore::prng::SplitMix64;
use morphcore::{Predictor, D};

#[test]
fn prng_is_deterministic_and_bounded() {
    let mut a = SplitMix64::from_scenario(1, 1);
    let mut b = SplitMix64::from_scenario(1, 1);
    for _ in 0..256 {
        assert_eq!(a.next_u64(), b.next_u64());
        let s = a.next_f32_signed();
        assert!((-1.0..=1.0).contains(&s));
        let _ = b.next_f32_signed();
    }
}

#[test]
fn all_seven_scenarios_are_finite_and_locked_length() {
    for &sc in &ScenarioId::ALL {
        let s0 = generate_stream(sc, 0);
        let s1 = generate_stream(sc, 0);
        assert_eq!(s0.len(), sc.sample_count());
        for (a, b) in s0.iter().zip(s1.iter()) {
            assert_eq!(a.x, b.x);
            assert_eq!(a.y, b.y);
            assert!(a.y.is_finite());
            assert!(a.x.iter().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn baselines_handle_nan_and_inf_without_poisoning() {
    let mut models: Vec<Box<dyn Predictor>> = vec![
        Box::new(NoOpMeanBaseline::default()),
        Box::new(FixedNlmsBaseline::default()),
        Box::new(ResetNlmsBaseline::default()),
        Box::new(FlatMoeBaseline::default()),
    ];
    let bad_x = [f32::NAN, f32::INFINITY, 0.5, -0.5, 0.0, 0.1, -0.2, 0.3];
    let good_x = [0.5f32; D];
    for m in &mut models {
        m.update(&bad_x, 1.0);
        m.update(&good_x, f32::NAN);
        m.update(&good_x, f32::INFINITY);
        m.update(&good_x, 1.5);
        assert!(m.predict(&good_x).is_finite(), "{} poisoned", m.name());
    }
}

#[test]
fn baseline_suite_runs_under_35ms_gate() {
    let t0 = Instant::now();
    let (results, suite_us) = run_baselines_suite();
    let wall_ms = t0.elapsed().as_millis();
    assert_eq!(results.len(), 7 * 4);
    for r in &results {
        assert!(r.mean_mse.is_finite(), "non-finite MSE on {}", r.model_name);
        assert!(r.mean_mse >= 0.0);
    }
    assert!(
        suite_us < 35_000,
        "M1 baseline suite took {} us (gate < 35000 us, wall {} ms)",
        suite_us,
        wall_ms
    );
}

#[test]
fn m2_graph_size_under_24kb_l1_cap() {
    use morphcore::graph::Graph;
    let sz = core::mem::size_of::<Graph>();
    assert!(sz <= 24_576, "Graph size {} exceeds 24576 B L1 cap", sz);
}

#[test]
fn m2_converges_on_unscaled_stationary_stream_and_under_5us_step() {
    use morphcore::graph::Graph;
    let mut g = Graph::new(42);
    let mut rng = SplitMix64::new(123);

    // Unscaled inputs in [100..500] and target in [-200..600] to test OnlineScaler!
    let mut early_se = 0.0f64;
    let mut late_se = 0.0f64;
    let n = 300usize;
    let t0 = Instant::now();
    for t in 0..n {
        let mut x = [0.0f32; D];
        for xi in &mut x {
            *xi = 300.0 + rng.next_f32_signed() * 200.0;
        }
        let y = 0.6 * x[0] - 0.4 * x[1] + 0.3 * x[2] - 0.2 * x[3] + 50.0;
        let y_hat = g.predict(&x);
        let err = (y - y_hat) as f64;
        if (20..60).contains(&t) {
            early_se += err * err;
        }
        if t >= n - 60 {
            late_se += err * err;
        }
        g.update(&x, y);
    }
    let elapsed_us = t0.elapsed().as_micros() as f64;
    let us_per_sample = elapsed_us / (n as f64);
    assert!(
        late_se < early_se * 0.25,
        "M2 failed to converge on unscaled stream: early_se={:.1}, late_se={:.1}",
        early_se,
        late_se
    );
    assert!(
        us_per_sample < 5.0,
        "M2 hot step {:.2} us/sample exceeds 5 us gate",
        us_per_sample
    );
}

#[test]
fn m2_nan_and_inf_firewall_1000_samples() {
    use morphcore::graph::Graph;
    let mut g = Graph::new(7);
    let mut rng = SplitMix64::new(99);
    for t in 0..1000 {
        let mut x = [0.0f32; D];
        for xi in &mut x {
            *xi = rng.next_f32_signed();
        }
        let mut y = 0.8 * x[0] - 0.5 * x[1];
        if t % 17 == 0 {
            x[t % D] = f32::NAN;
        } else if t % 23 == 0 {
            y = f32::INFINITY;
        } else if t % 31 == 0 {
            x[(t + 1) % D] = f32::NEG_INFINITY;
        }
        g.update(&x, y);
    }
    for n in &g.nodes {
        if n.active {
            assert!(n.w.iter().all(|v| v.is_finite()), "NaN weight found");
            assert!(n.alpha.iter().all(|v| v.is_finite()), "NaN alpha found");
            assert!(n.utility >= 0.0 && n.utility.is_finite());
        }
    }
    assert!(g.scaler.m2_y >= 0.0 && g.scaler.m2_x.iter().all(|&v| v >= 0.0));
}
