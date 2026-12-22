use morphcore::benchmark::{run_full_suite, ScenarioId};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("bench");

    match cmd {
        "--help" | "-h" | "help" => {
            println!("morphcore - L1-cache-resident self-reshaping continual predictor");
            println!("Usage: morphcore [bench|--help]");
        }
        "bench" => {
            let (results, total_us) = run_full_suite();
            println!(
                "{:<24} {:<12} {:>9} {:>9} {:>8} {:>6} {:>5} {:>7}",
                "Scenario", "Model", "MeanMSE", "WorstMSE", "ns/smp", "Muts", "Topo", "Bytes"
            );
            println!("{}", "-".repeat(88));
            for &scenario in &ScenarioId::ALL {
                for r in results.iter().filter(|r| r.scenario == scenario) {
                    println!(
                        "{:<24} {:<12} {:>9.4} {:>9.4} {:>8.1} {:>6.1} {:>5} {:>7}",
                        r.scenario.name(),
                        r.model_name,
                        r.mean_mse,
                        r.worst_mse,
                        r.ns_per_sample,
                        r.mean_mutations,
                        if r.topology_changed { "yes" } else { "no" },
                        r.state_bytes
                    );
                }
            }
            println!("{}", "-".repeat(88));
            println!(
                "Full suite total: {:.2} ms (7 scenarios x 5 models x 3 seeds)",
                (total_us as f64) / 1_000.0
            );
        }
        other => {
            eprintln!("Unknown command: {other}\nWhy: morphcore supports 'bench' and '--help'.\nFix: run 'morphcore bench' or 'morphcore --help'.");
            std::process::exit(2);
        }
    }
}
