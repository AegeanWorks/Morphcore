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
