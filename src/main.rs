use morphcore::benchmark::{run_baselines_suite, ScenarioId};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("bench");

    match cmd {
        "--help" | "-h" | "help" => {
            println!("morphcore - L1-cache-resident self-reshaping continual predictor");
            println!("Usage: morphcore [bench|--help]");
        }
        "bench" => {
            let (results, total_us) = run_baselines_suite();
            println!(
                "{:<24} {:<12} {:>10} {:>10} {:>8} {:>8}",
                "Scenario", "Model", "MeanMSE", "WorstMSE", "ns/smp", "Bytes"
            );
            println!("{}", "-".repeat(78));
            for &scenario in &ScenarioId::ALL {
                for r in results.iter().filter(|r| r.scenario == scenario) {
                    println!(
                        "{:<24} {:<12} {:>10.4} {:>10.4} {:>8.1} {:>8}",
                        r.scenario.name(),
                        r.model_name,
                        r.mean_mse,
                        r.worst_mse,
                        r.ns_per_sample,
                        r.state_bytes
                    );
                }
            }
            println!("{}", "-".repeat(78));
            println!(
                "Baseline suite total: {:.2} ms (7 scenarios x 4 baselines x 3 seeds)",
                (total_us as f64) / 1_000.0
            );
        }
        other => {
            eprintln!("Unknown command: {other}\nWhy: morphcore supports 'bench' and '--help'.\nFix: run 'morphcore bench' or 'morphcore --help'.");
            std::process::exit(2);
        }
    }
}
