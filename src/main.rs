use std::fs::File;
use std::io::{self, BufReader};
use std::path::PathBuf;

use morphcore::backend::{CpuL1Backend, ReasoningBackend};
use morphcore::benchmark::{run_full_suite_median_with_workers, ScenarioId};
use morphcore::chat::{run_chat_loop, ChatSession};
use morphcore::continual::run_continual_suite;
use morphcore::control::{run_control_suite, CONTROL_SUITE_SEED};
use morphcore::encoder::{
    run_encoder_suite, EncoderGraph, ENC_SUITE_SEED, ENC_WINDOW_MAX, ENC_WINDOW_MIN,
};
use morphcore::fsm::run_fsm_suite_with_workers;
use morphcore::graph::Graph;
use morphcore::heldout::run_heldout_suite;
use morphcore::inspect::{narrate_graph, FeatureSchema};
use morphcore::llm_bridge::{parse_http_endpoint, run_llm_chat_loop, LlmVoiceBox};
use morphcore::parallel::resolve_workers;
use morphcore::planner::run_plan_suite_with_workers;
use morphcore::pomdp::run_pomdp_suite_with_workers;
use morphcore::realdata::run_realdata_suite;
use morphcore::reasoning::{train_reasoning_curriculum, TaskSuite};
use morphcore::serve::{run_serve, ServeSession};
use morphcore::snapshot::{load_snapshot, save_snapshot_atomic};
use morphcore::stream::{
    run_stream_encoder, run_stream_with_options, MissingPolicy, StreamOptions,
};
use morphcore::sealed::run_sealed_suite_with_options;
use morphcore::stress::{run_stress_suite_with_options, StressOptions};
use morphcore::swarm::run_swarm;
use morphcore::telemetry::run_telemetry_suite_with_workers;
use morphcore::world::run_world_suite_with_workers;
use morphcore::{D, MAX_HEADS, MAX_RAW_IN};

fn print_help() {
    println!("morphcore - L1-cache-resident self-reshaping continual predictor");
    println!("Usage:");
    println!("  morphcore bench [--workers <N|auto>] [--reps <N>] [--json]");
    println!("  morphcore train [--suite all|logic|math|code] [--rounds <N>] [--samples <N>] [--recurrent] [--load <snap>] [--save <snap>]");
    println!("  morphcore world [--workers <N|auto>]");
    println!("  morphcore fsm [--workers <N|auto>]");
    println!("  morphcore memory [--workers <N|auto>]");
    println!("  morphcore continual");
    println!("  morphcore encoder");
    println!("  morphcore control");
    println!("  morphcore plan [--workers <N|auto>]");
    println!("  morphcore telemetry [--workers <N|auto>]");
    println!("  morphcore realdata");
    println!("  morphcore heldout");
    println!("  morphcore stress [--rls] [--workers <N|auto>]");
    println!("  morphcore sealed [--rls] [--workers <N|auto>]");
    println!("  morphcore swarm [--worlds <N>] [--workers <N|auto>]");
    println!("  morphcore inspect [--load <snap>] [--json]");
    println!("  morphcore serve [--head-dim <1..=4>] [--recurrent] [--load <snap>] [--save <snap>]");
    println!("  morphcore chat [--recurrent] [--load <snap>] [--save <snap>] [--quiet] [--llm <http://host:port>] [--model <name>]");
    println!("  morphcore stream [--file <path>] [--lags <1..=32>] [--missing skip|hold|mean] [--head-dim <1..=4>] [--raw-dim <9..=32>] [--recurrent] [--rls] [--log-target] [--diff] [--encoder window] [--load <snap>] [--save <snap>]");
    println!("  morphcore --help");
    println!();
    println!("--workers: 1 (default, single-core deterministic) .. 256, or 'auto' (all logical cores).");
}

fn parse_workers_value(raw: &str, cmd: &str) -> Result<usize, i32> {
    if raw == "auto" {
        return Ok(0);
    }
    match raw.parse::<usize>() {
        Ok(v) if (1..=256).contains(&v) => Ok(v),
        _ => {
            eprintln!(
                "Invalid --workers value '{raw}'.\nWhy: must be an integer in 1..=256 or 'auto'.\nFix: pass e.g. `{cmd} --workers 4` or `{cmd} --workers auto`."
            );
            Err(2)
        }
    }
}

/// Parse `--workers <N|auto>` for a benchmark suite command (default 1 = single-core).
fn parse_suite_args(args: &[String], cmd: &str) -> Result<usize, i32> {
    let mut workers = 1usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--workers" if i + 1 < args.len() => {
                workers = parse_workers_value(&args[i + 1], cmd)?;
                i += 2;
            }
            "--workers" => {
                eprintln!(
                    "Missing value for --workers.\nWhy: flag requires a count or 'auto'.\nFix: pass e.g. `{cmd} --workers 4`."
                );
                return Err(2);
            }
            other => {
                eprintln!("Unknown {cmd} option: {other}\nWhy: unsupported flag.\nFix: run `morphcore --help`.");
                return Err(2);
            }
        }
    }
    Ok(workers)
}

/// Parse `bench [--workers <N|auto>] [--reps <N>] [--json]` (default workers 1, reps 5).
fn parse_bench_args(args: &[String]) -> Result<(usize, usize, bool), i32> {
    let mut workers = 1usize;
    let mut reps = 5usize;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--workers" if i + 1 < args.len() => {
                workers = parse_workers_value(&args[i + 1], "bench")?;
                i += 2;
            }
            "--workers" => {
                eprintln!(
                    "Missing value for --workers.\nWhy: flag requires a count or 'auto'.\nFix: pass e.g. `bench --workers 4`."
                );
                return Err(2);
            }
            "--reps" if i + 1 < args.len() => {
                match args[i + 1].parse::<usize>() {
                    Ok(v) if (1..=99).contains(&v) => reps = v,
                    _ => {
                        eprintln!(
                            "Invalid --reps value '{}'.\nWhy: must be an integer in 1..=99.\nFix: pass e.g. `bench --reps 5`.",
                            args[i + 1]
                        );
                        return Err(2);
                    }
                }
                i += 2;
            }
            "--reps" => {
                eprintln!(
                    "Missing value for --reps.\nWhy: flag requires a repetition count.\nFix: pass e.g. `bench --reps 5`."
                );
                return Err(2);
            }
            "--json" => {
                json = true;
                i += 1;
            }
            other => {
                eprintln!("Unknown bench option: {other}\nWhy: unsupported flag.\nFix: run `morphcore --help`.");
                return Err(2);
            }
        }
    }
    Ok((workers, reps, json))
}

fn json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "null".to_string()
    }
}

fn print_bench_json(
    results: &[morphcore::benchmark::ModelScenarioResult],
    total_us: u64,
    workers: usize,
    reps: usize,
) {
    println!("{{");
    println!("  \"workers\": {workers},");
    println!("  \"reps\": {reps},");
    println!("  \"total_ms\": {},", json_f64((total_us as f64) / 1_000.0));
    println!("  \"results\": [");
    for (i, r) in results.iter().enumerate() {
        let comma = if i + 1 == results.len() { "" } else { "," };
        println!(
            "    {{\"scenario\": \"{}\", \"model\": \"{}\", \"mean_mse\": {}, \"worst_mse\": {}, \"first_phase_mse\": {}, \"last_phase_mse\": {}, \"elapsed_us\": {}, \"ns_per_sample\": {}, \"state_bytes\": {}, \"topology_changed\": {}, \"mean_mutations\": {}}}{}",
            r.scenario.name(),
            r.model_name,
            json_f64(r.mean_mse),
            json_f64(r.worst_mse),
            json_f64(r.first_phase_mse),
            json_f64(r.last_phase_mse),
            r.elapsed_us,
            json_f64(r.ns_per_sample),
            r.state_bytes,
            if r.topology_changed { "true" } else { "false" },
            json_f64(r.mean_mutations),
            comma
        );
    }
    println!("  ]");
    println!("}}");
}

fn workers_suffix(workers: usize) -> String {
    let resolved = resolve_workers(workers);
    if resolved > 1 {
        format!(" | workers={resolved}")
    } else {
        String::new()
    }
}

fn build_graph(seed: u64, recurrent: bool, head_dim: u8) -> Box<Graph> {
    let k = (head_dim as usize).clamp(1, MAX_HEADS) as u8;
    Box::new(if k > 1 {
        if recurrent {
            Graph::new_recurrent_multi(seed, k)
        } else {
            Graph::new_multi(seed, k)
        }
    } else if recurrent {
        Graph::new_recurrent(seed)
    } else {
        Graph::new(seed)
    })
}

fn check_loaded_head_dim(loaded: &Graph, explicit: Option<u8>) -> Result<(), String> {
    if let Some(h) = explicit {
        if loaded.head_dim != h {
            return Err(format!(
                "Snapshot head_dim={} does not match --head-dim {}.\nWhy: saved readout weights target {} output(s).\nFix: omit --head-dim or load a matching snapshot.",
                loaded.head_dim, h, loaded.head_dim
            ));
        }
    }
    Ok(())
}

fn run_train_cli(args: &[String]) -> i32 {
    let mut suite = TaskSuite::All;
    let mut rounds: usize = 4;
    let mut samples: usize = 500;
    let mut load_path: Option<PathBuf> = None;
    let mut save_path: Option<PathBuf> = None;
    let mut recurrent = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--suite" if i + 1 < args.len() => {
                suite = match args[i + 1].as_str() {
                    "all" => TaskSuite::All,
                    "logic" => TaskSuite::Logic,
                    "math" => TaskSuite::Math,
                    "code" => TaskSuite::Code,
                    other => {
                        eprintln!("Unknown --suite '{other}'.\nWhy: must be all, logic, math, or code.\nFix: pass e.g. --suite math.");
                        return 2;
                    }
                };
                i += 2;
            }
            "--rounds" if i + 1 < args.len() => {
                match args[i + 1].parse::<usize>() {
                    Ok(v) if v >= 1 => rounds = v,
                    _ => {
                        eprintln!("Invalid --rounds value.\nWhy: must be >= 1.\nFix: pass e.g. --rounds 5.");
                        return 2;
                    }
                }
                i += 2;
            }
            "--samples" if i + 1 < args.len() => {
                match args[i + 1].parse::<usize>() {
                    Ok(v) if v >= 32 => samples = v,
                    _ => {
                        eprintln!("Invalid --samples value.\nWhy: must be >= 32.\nFix: pass e.g. --samples 400.");
                        return 2;
                    }
                }
                i += 2;
            }
            "--load" if i + 1 < args.len() => {
                load_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--save" if i + 1 < args.len() => {
                save_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--head-dim" => {
                eprintln!(
                    "--head-dim is not supported by train.\nWhy: the reasoning curriculum trains scalar targets, so extra heads would never receive targets.\nFix: use `morphcore serve --head-dim K` or `morphcore stream --head-dim K` for multi-output brains."
                );
                return 2;
            }
            "--recurrent" => {
                recurrent = true;
                i += 1;
            }
            other => {
                eprintln!("Unknown train option: {other}\nWhy: unsupported flag.\nFix: run `morphcore --help`.");
                return 2;
            }
        }
    }

    let mut graph = match load_path {
        Some(ref p) => match load_snapshot(p) {
            Ok(mut g) => {
                if recurrent {
                    g.z_enabled = true;
                }
                g
            }
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        },
        None => build_graph(0x5EED_0001, recurrent, 1),
    };

    let summary = train_reasoning_curriculum(&mut graph, suite, rounds, samples, 256);

    println!(
        "{:<4} {:<6} {:<22} {:>9} {:>7} {:>9} {:>7} {:>4} {:>5} {:>5} {:>6}",
        "Rnd", "Cat", "Task", "MC_MSE", "MC_Acc", "Lin_MSE", "LinAcc", "Nod", "Muts", "Skl", "ms"
    );
    println!("{}", "-".repeat(98));
    for r in &summary.reports {
        println!(
            "{:<4} {:<6} {:<22} {:>9.4} {:>6.1}% {:>9.4} {:>6.1}% {:>4} {:>5} {:>5} {:>6.2}",
            r.round,
            r.task.category(),
            r.task.name(),
            r.unseen_mse,
            r.unseen_sign_acc,
            r.nlms_mse,
            r.nlms_sign_acc,
            r.nodes,
            r.mutations,
            r.skills,
            (r.elapsed_us as f64) / 1_000.0
        );
    }
    println!("{}", "-".repeat(98));
    println!(
        "Trained {} reasoning problems in {:.2} ms | state={} B | final nodes={} | mutations={} | skills={}",
        summary.total_samples,
        (summary.total_elapsed_us as f64) / 1_000.0,
        core::mem::size_of::<Graph>(),
        graph.node_count,
        graph.committed_mutations,
        graph.skill_count
    );

    if let Some(ref p) = save_path {
        if let Err(e) = save_snapshot_atomic(&graph, p) {
            eprintln!("{e}");
            return 1;
        }
        println!("Saved trained reasoning brain -> {}", p.display());
    }
    0
}

fn run_stream_cli(args: &[String]) -> i32 {
    let mut file_path: Option<PathBuf> = None;
    let mut load_path: Option<PathBuf> = None;
    let mut save_path: Option<PathBuf> = None;
    let mut lags: usize = 0;
    let mut recurrent = false;
    let mut rls = false;
    let mut head_dim_opt: Option<u8> = None;
    let mut raw_dim_opt: Option<usize> = None;
    let mut encoder_opt: Option<String> = None;
    let mut missing_policy = MissingPolicy::Skip;
    let mut stream_opts = StreamOptions::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--encoder" if i + 1 < args.len() => {
                encoder_opt = Some(args[i + 1].clone());
                i += 2;
            }
            "--encoder" => {
                eprintln!("Missing value for --encoder.\nWhy: flag requires an encoder name.\nFix: pass --encoder window.");
                return 2;
            }
            "--file" if i + 1 < args.len() => {
                file_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--load" if i + 1 < args.len() => {
                load_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--save" if i + 1 < args.len() => {
                save_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--lags" if i + 1 < args.len() => {
                match args[i + 1].parse::<usize>() {
                    Ok(v) if (1..=MAX_RAW_IN).contains(&v) => lags = v,
                    _ => {
                        eprintln!("Invalid --lags value.\nWhy: lags must be an integer in 1..={MAX_RAW_IN} (values > {D} use the wide raw encoder).\nFix: pass e.g. --lags 4 or --lags 16.");
                        return 2;
                    }
                }
                i += 2;
            }
            "--missing" if i + 1 < args.len() => {
                missing_policy = match args[i + 1].as_str() {
                    "skip" => MissingPolicy::Skip,
                    "hold" => MissingPolicy::Hold,
                    "mean" => MissingPolicy::Mean,
                    other => {
                        eprintln!("Unknown --missing policy '{other}'.\nWhy: must be skip, hold, or mean.\nFix: pass e.g. --missing hold.");
                        return 2;
                    }
                };
                i += 2;
            }
            "--head-dim" if i + 1 < args.len() => {
                match args[i + 1].parse::<u8>() {
                    Ok(v) if (1..=MAX_HEADS as u8).contains(&v) => head_dim_opt = Some(v),
                    _ => {
                        eprintln!("Invalid --head-dim value.\nWhy: must be an integer in 1..={}.\nFix: pass e.g. --head-dim 3.", MAX_HEADS);
                        return 2;
                    }
                }
                i += 2;
            }
            "--raw-dim" if i + 1 < args.len() => {
                match args[i + 1].parse::<usize>() {
                    Ok(v) if (1..=MAX_RAW_IN).contains(&v) => raw_dim_opt = Some(v),
                    _ => {
                        eprintln!("Invalid --raw-dim value.\nWhy: must be an integer in 1..={MAX_RAW_IN} (values > {D} enable the wide raw encoder).\nFix: pass e.g. --raw-dim 12.");
                        return 2;
                    }
                }
                i += 2;
            }
            "--raw-dim" => {
                eprintln!("Missing value for --raw-dim.\nWhy: flag requires raw feature count.\nFix: pass e.g. --raw-dim 12.");
                return 2;
            }
            "--recurrent" => {
                recurrent = true;
                i += 1;
            }
            "--rls" => {
                rls = true;
                i += 1;
            }
            "--log-target" => {
                stream_opts.log_target = true;
                i += 1;
            }
            "--diff" => {
                stream_opts.diff = true;
                i += 1;
            }
            other => {
                eprintln!("Unknown stream option: {other}\nWhy: unsupported flag.\nFix: run `morphcore --help`.");
                return 2;
            }
        }
    }

    if raw_dim_opt.map(|rd| rd > D).unwrap_or(false) && head_dim_opt.unwrap_or(1) > 1 {
        eprintln!("--raw-dim > {D} cannot be combined with multi-head (--head-dim > 1).\nWhy: the wide raw encoder supports scalar graphs only.\nFix: omit --head-dim or use --raw-dim <= {D}.");
        return 2;
    }
    if rls && head_dim_opt.unwrap_or(1) > 1 {
        eprintln!("--rls cannot be combined with multi-head (--head-dim > 1).\nWhy: the RLS readout replaces the scalar head only.\nFix: omit --rls or use --head-dim 1.");
        return 2;
    }

    // Long lag windows (--lags > D) feed the wide raw encoder, one raw column per lag.
    // With --encoder window, --lags is the encoder window length instead.
    if lags > D && encoder_opt.is_none() {
        match raw_dim_opt {
            Some(rd) if rd != lags => {
                eprintln!("--lags {lags} requires --raw-dim {lags} (got {rd}).\nWhy: long lag windows feed the wide raw encoder, one raw column per lag.\nFix: pass --raw-dim {lags}, or omit --raw-dim.");
                return 2;
            }
            _ => raw_dim_opt = Some(lags),
        }
    }

    let mut graph = match load_path {
        Some(ref p) => match load_snapshot(p) {
            Ok(mut g) => {
                if let Err(e) = check_loaded_head_dim(&g, head_dim_opt) {
                    eprintln!("{e}");
                    return 2;
                }
                if let Some(rd) = raw_dim_opt {
                    let want = rd.clamp(D, MAX_RAW_IN);
                    if g.raw_dim as usize != want {
                        eprintln!(
                            "Snapshot raw_dim={} does not match --raw-dim {}.\nWhy: the saved encoder selected different raw inputs.\nFix: omit --raw-dim or load a matching snapshot.",
                            g.raw_dim, rd
                        );
                        return 2;
                    }
                }
                if rls && !g.rls_enabled {
                    eprintln!(
                        "Snapshot was saved without the RLS readout (rls_enabled=false), but --rls was requested.\nWhy: the RLS readout state is stored in the snapshot.\nFix: omit --rls to use the saved graph, or use a snapshot saved with --rls."
                    );
                    return 2;
                }
                if recurrent {
                    g.z_enabled = true;
                }
                g
            }
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        },
        None => match raw_dim_opt {
            Some(rd) if rd > D => {
                let mut g = Box::new(Graph::new_raw(0x5EED_0001, rd));
                if rls {
                    g.rls_enabled = true;
                }
                if recurrent {
                    g.z_enabled = true;
                }
                g
            }
            _ if rls => {
                let mut g = Box::new(Graph::new_rls(0x5EED_0001));
                if recurrent {
                    g.z_enabled = true;
                }
                g
            }
            _ => build_graph(0x5EED_0001, recurrent, head_dim_opt.unwrap_or(1)),
        },
    };

    if lags > 0 && graph.head_dim > 1 {
        eprintln!(
            "--lags cannot be combined with multi-head head_dim={}.\nWhy: lag windows are univariate (head 0 only).\nFix: omit --lags or use --head-dim 1.",
            graph.head_dim
        );
        return 2;
    }
    if lags > 0 && graph.raw_encoder_active() {
        let rd = graph.raw_dim as usize;
        if lags != rd {
            eprintln!(
                "--lags {lags} does not match wide raw encoder raw_dim={rd}.\nWhy: long lag windows feed the wide raw encoder, one raw column per lag.\nFix: pass --lags {rd}, or use --lags <1..={D}> without --raw-dim."
            );
            return 2;
        }
    }
    if stream_opts.diff && lags == 0 && encoder_opt.is_none() {
        eprintln!("--diff requires --lags <1..={MAX_RAW_IN}>.\nWhy: first differencing only applies to a univariate lag series.\nFix: pass --lags K or omit --diff.");
        return 2;
    }

    if let Some(enc_name) = encoder_opt.as_deref() {
        if enc_name != "window" {
            eprintln!("Unknown --encoder value '{enc_name}'.\nWhy: supported encoders: window.\nFix: pass --encoder window.");
            return 2;
        }
        if raw_dim_opt.is_some() {
            eprintln!("--encoder window cannot be combined with --raw-dim.\nWhy: the window encoder consumes one raw column per row and produces its own D={D} embedding slots.\nFix: omit --raw-dim and use --lags <W> for the window length.");
            return 2;
        }
        if head_dim_opt.unwrap_or(1) > 1 {
            eprintln!("--encoder window cannot be combined with --head-dim > 1.\nWhy: the window encoder is a scalar univariate front-end.\nFix: omit --head-dim or use --head-dim 1.");
            return 2;
        }
        if rls {
            eprintln!("--encoder window cannot be combined with --rls.\nWhy: the encoder owns the learned linear projection; the graph only learns the residual.\nFix: omit --rls.");
            return 2;
        }
        if recurrent {
            eprintln!("--encoder window cannot be combined with --recurrent.\nWhy: the window encoder already summarises temporal context; the inner graph is a default scalar graph.\nFix: omit --recurrent.");
            return 2;
        }
        if stream_opts.log_target || stream_opts.diff {
            eprintln!("--encoder window cannot be combined with --log-target/--diff.\nWhy: target transforms apply to the hand-lag stream path.\nFix: omit --log-target/--diff or omit --encoder window.");
            return 2;
        }
        if load_path.is_some() || save_path.is_some() {
            eprintln!("--encoder window cannot be combined with --load/--save.\nWhy: the window encoder state is a session companion and is not stored in MCRP0010 snapshots.\nFix: omit --load/--save.");
            return 2;
        }
        if lags < ENC_WINDOW_MIN || lags > ENC_WINDOW_MAX {
            eprintln!("--encoder window requires --lags <W> with W in {ENC_WINDOW_MIN}..={ENC_WINDOW_MAX}.\nWhy: --lags sets the temporal window length for the learned projection.\nFix: pass e.g. --lags 16 (or --lags 8 .. --lags 32).");
            return 2;
        }
        let mut eg = EncoderGraph::new(0x5EED_0001, lags);
        let summary = match file_path {
            Some(ref p) => match File::open(p) {
                Ok(f) => run_stream_encoder(&mut eg, BufReader::new(f), missing_policy),
                Err(e) => {
                    eprintln!(
                        "Failed to open stream file: {e}\nWhy: file could not be read.\nFix: check path '{}'.",
                        p.display()
                    );
                    return 1;
                }
            },
            None => {
                let stdin = io::stdin();
                run_stream_encoder(&mut eg, stdin.lock(), missing_policy)
            }
        };
        return match summary {
            Ok(s) => {
                println!(
                    "rows={} skipped={} imputed={} mse={:.5} encoder=window window={} w_res={:.2} nodes={} mutations={} skills={} elapsed={:.2}ms state={}B companion={}B",
                    s.rows,
                    s.skipped_bad,
                    s.missing_imputed,
                    s.mean_mse,
                    lags,
                    eg.w_res,
                    s.final_nodes,
                    s.committed_mutations,
                    s.skill_count,
                    (s.elapsed_us as f64) / 1_000.0,
                    core::mem::size_of::<Graph>(),
                    eg.enc.state_bytes()
                );
                0
            }
            Err(e) => {
                if e.kind() == io::ErrorKind::InvalidData {
                    eprintln!("{e}");
                    2
                } else {
                    eprintln!("Stream read failed: {e}\nWhy: I/O error while reading input.\nFix: verify input stream.");
                    1
                }
            }
        };
    }

    let summary = match file_path {
        Some(ref p) => match File::open(p) {
            Ok(f) => run_stream_with_options(
                &mut graph,
                BufReader::new(f),
                lags,
                missing_policy,
                stream_opts,
            ),
            Err(e) => {
                eprintln!("Failed to open stream file: {e}\nWhy: file could not be read.\nFix: check path '{}'.", p.display());
                return 1;
            }
        },
        None => {
            let stdin = io::stdin();
            run_stream_with_options(&mut graph, stdin.lock(), lags, missing_policy, stream_opts)
        }
    };

    match summary {
        Ok(s) => {
            if let Some(ref p) = save_path {
                if let Err(e) = save_snapshot_atomic(&graph, p) {
                    eprintln!("{e}");
                    return 1;
                }
            }
            println!(
                "rows={} skipped={} imputed={} mse={:.5} heads={} nodes={} mutations={} skills={} elapsed={:.2}ms state={}B",
                s.rows,
                s.skipped_bad,
                s.missing_imputed,
                s.mean_mse,
                graph.head_dim,
                s.final_nodes,
                s.committed_mutations,
                s.skill_count,
                (s.elapsed_us as f64) / 1_000.0,
                core::mem::size_of::<Graph>()
            );
            0
        }
        Err(e) => {
            if e.kind() == io::ErrorKind::InvalidData {
                eprintln!("{e}");
                2
            } else {
                eprintln!("Stream read failed: {e}\nWhy: I/O error while reading input.\nFix: verify input stream.");
                1
            }
        }
    }
}

fn run_inspect_cli(args: &[String]) -> i32 {
    let mut load_path: Option<PathBuf> = None;
    let mut as_json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--load" if i + 1 < args.len() => {
                load_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            other => {
                eprintln!("Unknown inspect option: {other}\nWhy: unsupported flag.\nFix: run `morphcore --help`.");
                return 2;
            }
        }
    }

    let backend = match load_path {
        Some(ref p) => match load_snapshot(p) {
            Ok(g) => CpuL1Backend::from_graph(g),
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        },
        None => CpuL1Backend::new(0x5EED_0001),
    };

    let schema = load_path
        .as_ref()
        .map(|p| FeatureSchema::load_sidecar(p))
        .unwrap_or_default();
    let report = narrate_graph(backend.graph(), &schema);
    if as_json {
        println!("{}", report.render_json());
    } else {
        print!("{}", report.render_text());
    }
    0
}

fn run_serve_cli(args: &[String]) -> i32 {
    let mut load_path: Option<PathBuf> = None;
    let mut save_path: Option<PathBuf> = None;
    let mut recurrent = false;
    let mut head_dim_opt: Option<u8> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--load" if i + 1 < args.len() => {
                load_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--save" if i + 1 < args.len() => {
                save_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--head-dim" if i + 1 < args.len() => {
                match args[i + 1].parse::<u8>() {
                    Ok(v) if (1..=MAX_HEADS as u8).contains(&v) => head_dim_opt = Some(v),
                    _ => {
                        eprintln!("Invalid --head-dim value.\nWhy: must be an integer in 1..={}.\nFix: pass e.g. --head-dim 3.", MAX_HEADS);
                        return 2;
                    }
                }
                i += 2;
            }
            "--recurrent" => {
                recurrent = true;
                i += 1;
            }
            other => {
                eprintln!("Unknown serve option: {other}\nWhy: unsupported flag.\nFix: run `morphcore --help`.");
                return 2;
            }
        }
    }

    let backend = match load_path {
        Some(ref p) => match load_snapshot(p) {
            Ok(mut g) => {
                if let Err(e) = check_loaded_head_dim(&g, head_dim_opt) {
                    eprintln!("{e}");
                    return 2;
                }
                if recurrent {
                    g.z_enabled = true;
                }
                CpuL1Backend::from_graph(g)
            }
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        },
        None => CpuL1Backend::from_graph(build_graph(
            0x5EED_0001,
            recurrent,
            head_dim_opt.unwrap_or(1),
        )),
    };

    let mut session = ServeSession::new(backend);
    if let Some(ref p) = load_path {
        session.schema = FeatureSchema::load_sidecar(p);
    }
    let stdin = io::stdin();
    let stdout = io::stdout();
    if let Err(e) = run_serve(&mut session, stdin.lock(), stdout.lock()) {
        eprintln!("Serve I/O error: {e}\nWhy: stream interrupted.\nFix: verify stdin/stdout pipe.");
        return 1;
    }
    if let Some(ref p) = save_path {
        if let Err(e) = save_snapshot_atomic(session.backend.graph(), p) {
            eprintln!("{e}");
            return 1;
        }
        let _ = session.schema.save_sidecar(p);
    }
    0
}

fn run_chat_cli(args: &[String]) -> i32 {
    let mut load_path: Option<PathBuf> = None;
    let mut save_path: Option<PathBuf> = None;
    let mut llm_url: Option<String> = None;
    let mut llm_model = "local".to_string();
    let mut quiet = false;
    let mut recurrent = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--load" if i + 1 < args.len() => {
                load_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--save" if i + 1 < args.len() => {
                save_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--llm" if i + 1 < args.len() => {
                llm_url = Some(args[i + 1].clone());
                i += 2;
            }
            "--model" if i + 1 < args.len() => {
                llm_model = args[i + 1].clone();
                i += 2;
            }
            "--head-dim" => {
                eprintln!(
                    "--head-dim is not supported by chat.\nWhy: `teach` takes a scalar target; extra heads would never receive targets.\nFix: use `morphcore serve --head-dim K` or `morphcore stream --head-dim K` for multi-output brains."
                );
                return 2;
            }
            "--quiet" => {
                quiet = true;
                i += 1;
            }
            "--recurrent" => {
                recurrent = true;
                i += 1;
            }
            other => {
                eprintln!("Unknown chat option: {other}\nWhy: unsupported flag.\nFix: run `morphcore --help`.");
                return 2;
            }
        }
    }

    let backend = match load_path {
        Some(ref p) => match load_snapshot(p) {
            Ok(mut g) => {
                if recurrent {
                    g.z_enabled = true;
                }
                CpuL1Backend::from_graph(g)
            }
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        },
        None => CpuL1Backend::from_graph(build_graph(0x5EED_0001, recurrent, 1)),
    };

    let mut session = ChatSession::new(backend);
    if let Some(ref p) = load_path {
        session.schema = FeatureSchema::load_sidecar(p);
    }
    let stdin = io::stdin();
    let stdout = io::stdout();
    let run_res = if let Some(ref url) = llm_url {
        match parse_http_endpoint(url) {
            Ok(ep) => {
                let mut voice = LlmVoiceBox::new(ep, llm_model);
                run_llm_chat_loop(&mut session, &mut voice, stdin.lock(), stdout.lock(), !quiet)
            }
            Err(e) => {
                eprintln!("{e}");
                return 2;
            }
        }
    } else {
        run_chat_loop(&mut session, stdin.lock(), stdout.lock(), !quiet)
    };
    if let Err(e) = run_res {
        eprintln!("Chat I/O error: {e}\nWhy: stream interrupted.\nFix: verify terminal or stdin pipe.");
        return 1;
    }
    if let Some(ref p) = save_path {
        if let Err(e) = save_snapshot_atomic(session.backend.graph(), p) {
            eprintln!("{e}");
            return 1;
        }
        let _ = session.schema.save_sidecar(p);
    }
    0
}

fn run_swarm_cli(args: &[String]) -> i32 {
    let mut worlds: usize = 4;
    let mut workers: usize = 0;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--worlds" if i + 1 < args.len() => {
                match args[i + 1].parse::<usize>() {
                    Ok(v) if (1..=256).contains(&v) => worlds = v,
                    _ => {
                        eprintln!("Invalid --worlds value.\nWhy: must be an integer in 1..=256.\nFix: pass e.g. --worlds 8.");
                        return 2;
                    }
                }
                i += 2;
            }
            "--workers" if i + 1 < args.len() => {
                match parse_workers_value(&args[i + 1], "swarm") {
                    Ok(w) => workers = w,
                    Err(code) => return code,
                }
                i += 2;
            }
            "--workers" => {
                eprintln!("Missing value for --workers.\nWhy: flag requires a count or 'auto'.\nFix: pass e.g. `swarm --workers 8`.");
                return 2;
            }
            other => {
                eprintln!("Unknown swarm option: {other}\nWhy: unsupported flag.\nFix: run `morphcore --help`.");
                return 2;
            }
        }
    }

    let report = run_swarm(0x5EED_5A3D, worlds, workers);
    println!(
        "{:<38} {:<20} {:>10} {:>10} {:>10}",
        "Swarm Metric (across worlds)", "Metric", "Mean", "Worst", "Best"
    );
    println!("{}", "-".repeat(92));
    for m in &report.metrics {
        println!(
            "{:<38} {:<20} {:>10.4} {:>10.4} {:>10.4}",
            m.name, m.metric_label, m.mean, m.worst, m.best
        );
    }
    println!("{}", "-".repeat(92));
    println!(
        "Swarm: {} worlds on {} workers in {:.2} ms | state={} B per world",
        report.worlds,
        report.workers,
        (report.elapsed_us as f64) / 1_000.0,
        core::mem::size_of::<Graph>()
    );
    0
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("bench");

    match cmd {
        "--help" | "-h" | "help" => print_help(),
        "bench" => {
            let (workers, reps, json) = match parse_bench_args(&args[2..]) {
                Ok(v) => v,
                Err(code) => std::process::exit(code),
            };
            let (results, total_us) = run_full_suite_median_with_workers(workers, reps);
            if json {
                print_bench_json(&results, total_us, workers, reps);
            } else {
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
                let reps_suffix = if reps > 1 {
                    format!(" | median of {reps} reps")
                } else {
                    String::new()
                };
                println!(
                    "Full suite total: {:.2} ms (7 scenarios x 5 models x 3 seeds){}{}",
                    (total_us as f64) / 1_000.0,
                    workers_suffix(workers),
                    reps_suffix
                );
            }
        }
        "train" => {
            let code = run_train_cli(&args[2..]);
            if code != 0 {
                std::process::exit(code);
            }
        }
        "world" => {
            let workers = match parse_suite_args(&args[2..], "world") {
                Ok(w) => w,
                Err(code) => std::process::exit(code),
            };
            let (phys, caus, total_us) = run_world_suite_with_workers(0x5EED_CAFE, workers);
            println!("=== Shifting-Physics Gravity & Actuator-Flip MPC Control ===");
            println!(
                "MorphCore MPC  | Phase1 MSE: {:.4} | Post-Flip MSE: {:.4} | Muts: {} | State: {} B | Time: {:.2} ms",
                phys.morphcore_phase1_mse,
                phys.morphcore_postflip_mse,
                phys.morphcore_mutations,
                phys.state_bytes,
                (phys.elapsed_us as f64) / 1_000.0
            );
            println!(
                "Linear MPC     | Post-Flip MSE: {:.4}",
                phys.linear_mpc_postflip_mse
            );
            println!(
                "Zero-Action    | Post-Flip MSE: {:.4}",
                phys.zero_action_postflip_mse
            );
            println!("\n=== Multi-Environment Causal Invariance (Spurious Intervention) ===");
            println!(
                "MorphCore      | Post-Intervention MSE: {:.4} | Muts: {} | Time: {:.2} ms",
                caus.morphcore_post_intervention_mse,
                caus.morphcore_mutations,
                (caus.elapsed_us as f64) / 1_000.0
            );
            println!(
                "Fixed NLMS     | Post-Intervention MSE: {:.4}",
                caus.linear_post_intervention_mse
            );
            println!(
                "World suite wall: {:.2} ms{}",
                (total_us as f64) / 1_000.0,
                workers_suffix(workers)
            );
        }
        "fsm" => {
            let workers = match parse_suite_args(&args[2..], "fsm") {
                Ok(w) => w,
                Err(code) => std::process::exit(code),
            };
            let (reports, total_us) = run_fsm_suite_with_workers(0x5EED_F511, workers);
            println!(
                "{:<26} {:<12} {:>10} {:>10} {:>6} {:>7}",
                "Stateful Algorithmic Task", "Metric", "MorphCore", "Linear", "Muts", "ms"
            );
            println!("{}", "-".repeat(76));
            for r in &reports {
                println!(
                    "{:<26} {:<12} {:>10.4} {:>10.4} {:>6} {:>7.2}",
                    r.name,
                    r.metric_label,
                    r.morphcore_metric,
                    r.linear_metric,
                    r.mutations,
                    (r.elapsed_us as f64) / 1_000.0
                );
            }
            println!("{}", "-".repeat(76));
            println!(
                "FSM suite total: {:.2} ms | state={} B{}",
                (total_us as f64) / 1_000.0,
                core::mem::size_of::<Graph>(),
                workers_suffix(workers)
            );
        }
        "memory" => {
            let workers = match parse_suite_args(&args[2..], "memory") {
                Ok(w) => w,
                Err(code) => std::process::exit(code),
            };
            let (reports, total_us) = run_pomdp_suite_with_workers(0x5EED_909D, workers);
            println!(
                "{:<26} {:<11} {:>10} {:>10} {:>10} {:>10} {:>5} {:>6}",
                "Hidden-State POMDP Task", "Metric", "Recurrent", "Stateless", "Linear", "Assoc",
                "Muts", "ms"
            );
            println!("{}", "-".repeat(98));
            for r in &reports {
                let assoc = match r.assoc_mse {
                    Some(v) => format!("{:>10.4}", v),
                    None => format!("{:>10}", "-"),
                };
                println!(
                    "{:<26} {:<11} {:>10.4} {:>10.4} {:>10.4} {} {:>5} {:>6.2}",
                    r.name,
                    r.metric_label,
                    r.recurrent_mse,
                    r.stateless_mc_mse,
                    r.linear_mse,
                    assoc,
                    r.mutations,
                    (r.elapsed_us as f64) / 1_000.0
                );
            }
            println!("{}", "-".repeat(98));
            println!(
                "POMDP memory suite total: {:.2} ms | state={} B{}",
                (total_us as f64) / 1_000.0,
                core::mem::size_of::<Graph>(),
                workers_suffix(workers)
            );
        }
        "continual" => {
            if let Some(extra) = args.get(2) {
                eprintln!("Unknown continual option: {extra}\nWhy: `continual` takes no options.\nFix: run `morphcore continual`.");
                std::process::exit(2);
            }
            let report = run_continual_suite(0x5EED_C0DE);
            println!(
                "{:<20} {:>11} {:>13} {:>10} {:>11} {:>10}",
                "Continual Task", "SingleMSE", "NoReplayMSE", "Ratio", "ReplayMSE", "Ratio"
            );
            println!("{}", "-".repeat(80));
            for r in &report.tasks {
                println!(
                    "{:<20} {:>11.5} {:>13.5} {:>9.2}x {:>11.5} {:>9.2}x",
                    r.name,
                    r.single_task_mse,
                    r.no_replay_mse,
                    r.no_replay_ratio(),
                    r.replay_mse,
                    r.replay_ratio()
                );
            }
            println!("{}", "-".repeat(80));
            println!(
                "Continual suite total: {:.2} ms | retained(tasks)={}/{} (<= {:.2}x gate) | replay budget: {}/{} ticks ({:.1}%, cap {:.0}%) | state={} B",
                (report.elapsed_us as f64) / 1_000.0,
                report.retained_tasks,
                report.tasks.len(),
                morphcore::continual::CONTINUAL_RETENTION_MAX,
                report.replays,
                report.ticks,
                report.replay_budget_pct,
                morphcore::continual::REPLAY_BUDGET_MAX_PCT,
                core::mem::size_of::<Graph>()
            );
        }
        "encoder" => {
            if let Some(extra) = args.get(2) {
                eprintln!("Unknown encoder option: {extra}\nWhy: `encoder` takes no options.\nFix: run `morphcore encoder`.");
                std::process::exit(2);
            }
            let report = run_encoder_suite(ENC_SUITE_SEED);
            println!(
                "{:<24} {:>3} {:>10} {:>10} {:>10} {:>10} {:>8} {:>7} {:>6}",
                "Raw-Window Task", "W", "HandLag8", "WideW", "Base", "Encoder", "VsHand8", "VsWide", "w_res"
            );
            println!("{}", "-".repeat(96));
            for r in &report.tasks {
                println!(
                    "{:<24} {:>3} {:>10.4} {:>10.4} {:>10.4} {:>10.4} {:>7.3}x {:>6.3}x {:>6.2}",
                    r.name,
                    r.window,
                    r.hand8_mse,
                    r.wide_mse,
                    r.base_mse,
                    r.enc_mse,
                    r.ratio_hand8(),
                    r.ratio_wide(),
                    r.w_res
                );
            }
            println!("{}", "-".repeat(96));
            println!(
                "Encoder suite total: {:.2} ms | tasks={} wins_hand8={} wins_wide={} | graph_state={} B | companion={} B",
                (report.elapsed_us as f64) / 1_000.0,
                report.tasks.len(),
                report.wins_hand8,
                report.wins_wide,
                core::mem::size_of::<Graph>(),
                report.companion_bytes
            );
        }
        "control" => {
            if let Some(extra) = args.get(2) {
                eprintln!("Unknown control option: {extra}\nWhy: `control` takes no options.\nFix: run `morphcore control`.");
                std::process::exit(2);
            }
            let report = run_control_suite(CONTROL_SUITE_SEED);
            println!(
                "{:<28} {:<12} {:>9} {:>9} {:>9} {:>10} {:>8} {:>7} {:>7}",
                "Control Task", "Metric", "Policy", "Random", "MPC", "vsRandom", "Pol/MPC", "Updates", "ms"
            );
            println!("{}", "-".repeat(106));
            for r in &report.tasks {
                let mpc = match r.mpc_metric {
                    Some(v) => format!("{:>9.4}", v),
                    None => format!("{:>9}", "-"),
                };
                let vs_mpc = match r.ratio_to_mpc() {
                    Some(v) => format!("{:>7.2}x", v),
                    None => format!("{:>8}", "-"),
                };
                println!(
                    "{:<28} {:<12} {:>9.4} {:>9.4} {} {:>9.1}x {} {:>7} {:>7.2}",
                    r.name,
                    r.metric_label,
                    r.policy_metric,
                    r.random_metric,
                    mpc,
                    r.improvement_over_random(),
                    vs_mpc,
                    r.policy_updates,
                    (r.elapsed_us as f64) / 1_000.0
                );
            }
            println!("{}", "-".repeat(106));
            println!(
                "Control suite total: {:.2} ms | tasks={} | policy={} B | graph={} B | episodes/seed={}",
                (report.elapsed_us as f64) / 1_000.0,
                report.tasks.len(),
                report.policy_bytes,
                core::mem::size_of::<Graph>(),
                report.tasks.first().map(|t| t.episodes).unwrap_or(0)
            );
        }
        "plan" => {
            let workers = match parse_suite_args(&args[2..], "plan") {
                Ok(w) => w,
                Err(code) => std::process::exit(code),
            };
            let (reports, total_us) = run_plan_suite_with_workers(0x5EED_91A4, workers);
            println!(
                "{:<26} {:<12} {:>10} {:>10} {:>10} {:>5} {:>6}",
                "Multi-Head / Plan Task", "Metric", "MorphCore", "H1/Pre", "Linear", "Muts", "ms"
            );
            println!("{}", "-".repeat(85));
            for r in &reports {
                println!(
                    "{:<26} {:<12} {:>10.4} {:>10.4} {:>10.4} {:>5} {:>6.2}",
                    r.name,
                    r.metric_label,
                    r.morphcore_metric,
                    r.greedy_or_ablation_metric,
                    r.linear_metric,
                    r.mutations,
                    (r.elapsed_us as f64) / 1_000.0
                );
            }
            println!("{}", "-".repeat(85));
            println!(
                "Multi-head plan suite total: {:.2} ms | state={} B{}",
                (total_us as f64) / 1_000.0,
                core::mem::size_of::<Graph>(),
                workers_suffix(workers)
            );
        }
        "telemetry" => {
            let workers = match parse_suite_args(&args[2..], "telemetry") {
                Ok(w) => w,
                Err(code) => std::process::exit(code),
            };
            let (reports, total_us) = run_telemetry_suite_with_workers(0x5EED_7E1E, workers);
            println!(
                "{:<26} {:<12} {:>10} {:>10} {:>10} {:>5} {:>6}",
                "Real-World Telemetry Task", "Metric", "MorphCore", "BestBase", "Alt", "Muts", "ms"
            );
            println!("{}", "-".repeat(85));
            for r in &reports {
                println!(
                    "{:<26} {:<12} {:>10.4} {:>10.4} {:>10.4} {:>5} {:>6.2}",
                    r.name,
                    r.metric_label,
                    r.morphcore_metric,
                    r.baseline_metric,
                    r.ablation_metric,
                    r.mutations,
                    (r.elapsed_us as f64) / 1_000.0
                );
            }
            println!("{}", "-".repeat(85));
            println!(
                "Telemetry suite total: {:.2} ms | shared state={} B (2x scalar={} B){}",
                (total_us as f64) / 1_000.0,
                core::mem::size_of::<Graph>(),
                2 * core::mem::size_of::<Graph>(),
                workers_suffix(workers)
            );
        }
        "realdata" => {
            let (reports, total_us) = run_realdata_suite(0x5EED_7EA1);
            println!(
                "{:<18} {:>5} {:>5} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>5} {:>6}",
                "Real-World Dataset",
                "Rows",
                "Eval",
                "MorphCore",
                "StdNLMS",
                "StdReset",
                "OnlineRLS",
                "OnlineMLP",
                "Floor",
                "Muts",
                "ms"
            );
            println!("{}", "-".repeat(110));
            for r in &reports {
                let get = |name: &str| {
                    r.results
                        .iter()
                        .find(|x| x.model == name)
                        .map(|x| x.mse)
                        .unwrap_or(f64::NAN)
                };
                let floor = r
                    .results
                    .iter()
                    .find(|x| x.model == "mean" || x.model == "persist")
                    .map(|x| x.mse)
                    .unwrap_or(f64::NAN);
                let col = |v: f64| {
                    if v.is_finite() {
                        format!("{:>10.4}", v)
                    } else {
                        format!("{:>10}", "-")
                    }
                };
                println!(
                    "{:<18} {:>5} {:>5} {} {} {} {} {} {} {:>5} {:>6.2}",
                    r.name,
                    r.rows,
                    r.eval_rows,
                    col(get("morphcore")),
                    col(get("std-nlms")),
                    col(get("std-reset-nlms")),
                    col(get("online-rls")),
                    col(get("online-mlp")),
                    col(floor),
                    r.morphcore_mutations,
                    (r.elapsed_us as f64) / 1_000.0
                );
            }
            println!("{}", "-".repeat(110));
            println!(
                "Real-data suite total: {:.2} ms | state={} B | MSE scored on last 80% after 20% online burn-in | Floor = online mean (diabetes-8 tasks) or persistence y_(t-1) (lag tasks); wide task compares 10-feature Graph::new_raw vs wide linear baselines",
                (total_us as f64) / 1_000.0,
                core::mem::size_of::<Graph>()
            );
        }
        "heldout" => {
            let (reports, total_us) = run_heldout_suite(0x5EED_7EA2);
            println!(
                "{:<18} {:>5} {:>5} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>5} {:>6}",
                "Held-Out Dataset",
                "Rows",
                "Eval",
                "MorphCore",
                "MorphRLS",
                "StdNLMS",
                "OnlineRLS",
                "OnlineMLP",
                "Floor",
                "Muts",
                "ms"
            );
            println!("{}", "-".repeat(120));
            for r in &reports {
                let get = |name: &str| {
                    r.results
                        .iter()
                        .find(|x| x.model == name)
                        .map(|x| x.mse)
                        .unwrap_or(f64::NAN)
                };
                let floor = r
                    .results
                    .iter()
                    .find(|x| x.model == "mean" || x.model == "persist")
                    .map(|x| x.mse)
                    .unwrap_or(f64::NAN);
                let col = |v: f64| {
                    if v.is_finite() {
                        format!("{:>10.4}", v)
                    } else {
                        format!("{:>10}", "-")
                    }
                };
                println!(
                    "{:<18} {:>5} {:>5} {} {} {} {} {} {} {:>5} {:>6.2}",
                    r.name,
                    r.rows,
                    r.eval_rows,
                    col(get("morphcore")),
                    col(get("morphcore-rls")),
                    col(get("std-nlms")),
                    col(get("online-rls")),
                    col(get("online-mlp")),
                    col(floor),
                    r.morphcore_mutations,
                    (r.elapsed_us as f64) / 1_000.0
                );
            }
            println!("{}", "-".repeat(120));
            println!(
                "Held-out suite total: {:.2} ms | state={} B | MSE scored on last 80% after 20% online burn-in | Floor = online mean (airfoil) or persistence y_(t-1) (nile lag4)",
                (total_us as f64) / 1_000.0,
                core::mem::size_of::<Graph>()
            );
        }
        "stress" => {
            let mut workers = 1usize;
            let mut stress_opts = StressOptions::default();
            let mut ai = 0usize;
            while ai < args[2..].len() {
                match args[2 + ai].as_str() {
                    "--workers" if ai + 1 < args[2..].len() => {
                        workers = match parse_workers_value(&args[3 + ai], "stress") {
                            Ok(w) => w,
                            Err(code) => std::process::exit(code),
                        };
                        ai += 2;
                    }
                    "--workers" => {
                        eprintln!("Missing value for --workers.\nWhy: flag requires a count or 'auto'.\nFix: pass e.g. `stress --workers 4`.");
                        std::process::exit(2);
                    }
                    "--rls" => {
                        stress_opts.rls = true;
                        ai += 1;
                    }
                    other => {
                        eprintln!("Unknown stress option: {other}\nWhy: unsupported flag.\nFix: run `morphcore --help`.");
                        std::process::exit(2);
                    }
                }
            }
            let (reports, summary, total_us) =
                run_stress_suite_with_options(0x5EED_57E5, workers, stress_opts);
            println!(
                "{:<22} {:>10} {:>10} {:>10} {:>10} {:>10} {:>6} {:>7}",
                "Stress Family", "MorphCore", "StdNLMS", "OnlineRLS", "OnlineMLP", "Floor", "Win%", "RecTicks"
            );
            println!("{}", "-".repeat(95));
            for r in &reports {
                let rec = if r.recovery_ticks.is_finite() {
                    format!("{:>7.1}", r.recovery_ticks)
                } else {
                    format!("{:>7}", "-")
                };
                println!(
                    "{:<22} {:>10.4} {:>10.4} {:>10.4} {:>10.4} {:>10.4} {:>5.0}% {}",
                    r.name,
                    r.morphcore_mse,
                    r.std_nlms_mse,
                    r.online_rls_mse,
                    r.online_mlp_mse,
                    r.mean_floor_mse,
                    r.win_rate * 100.0,
                    rec
                );
            }
            println!("{}", "-".repeat(95));
            println!(
                "Stress suite total: {:.2} ms | tasks={} wins={} mean_ratio={:.3} worst_decile_ratio={:.3} recovery={:.1} ticks | state={} B{}",
                (total_us as f64) / 1_000.0,
                summary.tasks,
                summary.wins,
                summary.mean_ratio,
                summary.worst_decile_ratio,
                summary.mean_recovery_ticks,
                core::mem::size_of::<Graph>(),
                format!("{}{}", workers_suffix(workers), if stress_opts.rls { " | rls" } else { "" })
            );
        }
        "sealed" => {
            let mut workers = 1usize;
            let mut sealed_opts = StressOptions::default();
            let mut ai = 0usize;
            while ai < args[2..].len() {
                match args[2 + ai].as_str() {
                    "--workers" if ai + 1 < args[2..].len() => {
                        workers = match parse_workers_value(&args[3 + ai], "sealed") {
                            Ok(w) => w,
                            Err(code) => std::process::exit(code),
                        };
                        ai += 2;
                    }
                    "--workers" => {
                        eprintln!("Missing value for --workers.\nWhy: flag requires a count or 'auto'.\nFix: pass e.g. `sealed --workers 4`.");
                        std::process::exit(2);
                    }
                    "--rls" => {
                        sealed_opts.rls = true;
                        ai += 1;
                    }
                    other => {
                        eprintln!("Unknown sealed option: {other}\nWhy: unsupported flag.\nFix: run `morphcore --help`.");
                        std::process::exit(2);
                    }
                }
            }
            let (reports, summary, total_us) =
                run_sealed_suite_with_options(0x5EA1_ED17_BA5E_0001, workers, sealed_opts);
            println!(
                "{:<22} {:>10} {:>10} {:>10} {:>10} {:>10} {:>5} {:>7} {:>19}",
                "Sealed Family",
                "MorphCore",
                "StdNLMS",
                "OnlineRLS",
                "OnlineMLP",
                "Floor",
                "Win%",
                "RecTick",
                "Ratio med[min..max]"
            );
            println!("{}", "-".repeat(112));
            for r in &reports {
                let rec = if r.recovery_ticks.is_finite() {
                    format!("{:>7.1}", r.recovery_ticks)
                } else {
                    format!("{:>7}", "-")
                };
                println!(
                    "{:<22} {:>10.4} {:>10.4} {:>10.4} {:>10.4} {:>10.4} {:>5.0}% {} {:>6.2}[{:.2}..{:.2}]",
                    r.name,
                    r.morphcore_mse,
                    r.std_nlms_mse,
                    r.online_rls_mse,
                    r.online_mlp_mse,
                    r.mean_floor_mse,
                    r.win_rate * 100.0,
                    rec,
                    r.ratio_median,
                    r.ratio_min,
                    r.ratio_max
                );
            }
            println!("{}", "-".repeat(112));
            println!(
                "Sealed suite total: {:.2} ms | tasks={} wins={} mean_ratio={:.3} [90% CI {:.3}..{:.3}] median={:.3} worst_decile={:.3} recovery={:.1} ticks | state={} B{}",
                (total_us as f64) / 1_000.0,
                summary.tasks,
                summary.wins,
                summary.mean_ratio,
                summary.ci90_low,
                summary.ci90_high,
                summary.ratio_median,
                summary.worst_decile_ratio,
                summary.mean_recovery_ticks,
                core::mem::size_of::<Graph>(),
                format!("{}{}", workers_suffix(workers), if sealed_opts.rls { " | rls" } else { "" })
            );
        }
        "swarm" => {
            let code = run_swarm_cli(&args[2..]);
            if code != 0 {
                std::process::exit(code);
            }
        }
        "inspect" => {
            let code = run_inspect_cli(&args[2..]);
            if code != 0 {
                std::process::exit(code);
            }
        }
        "serve" => {
            let code = run_serve_cli(&args[2..]);
            if code != 0 {
                std::process::exit(code);
            }
        }
        "chat" => {
            let code = run_chat_cli(&args[2..]);
            if code != 0 {
                std::process::exit(code);
            }
        }
        "stream" => {
            let code = run_stream_cli(&args[2..]);
            if code != 0 {
                std::process::exit(code);
            }
        }
        other => {
            eprintln!("Unknown command: {other}\nWhy: morphcore supports 'bench', 'train', 'world', 'fsm', 'memory', 'plan', 'telemetry', 'realdata', 'heldout', 'stress', 'sealed', 'swarm', 'inspect', 'serve', 'chat', 'stream', and '--help'.\nFix: run 'morphcore --help'.");
            std::process::exit(2);
        }
    }
}
