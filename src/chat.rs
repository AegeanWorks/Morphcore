//! Offline zero-GPU conversational REPL (`morphcore chat`).
//! Parses natural English intents (`bind`, `teach`, `teach_file`, `predict`,
//! `why`, `explain`, `train`, `save`, `load`, `reset`) into exact `Graph` ops
//! and narrates real predictions, uncertainty, and self-reshaped formulas.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;

use crate::backend::ReasoningBackend;
use crate::inspect::{explain_prediction, narrate_graph, FeatureSchema, PredictionTrace};
use crate::reasoning::{train_reasoning_curriculum, TaskSuite};
use crate::snapshot::{load_snapshot, save_snapshot_atomic};
use crate::stream::run_stream;
use crate::{D, MIN_RING_FOR_MUTATION};

/// Stateful conversational session over any `ReasoningBackend`.
pub struct ChatSession<B: ReasoningBackend> {
    pub backend: B,
    pub schema: FeatureSchema,
    pub last_trace: Option<PredictionTrace>,
    pub last_event: Option<String>,
}

impl<B: ReasoningBackend> ChatSession<B> {
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            schema: FeatureSchema::default(),
            last_trace: None,
            last_event: None,
        }
    }

    /// Handle one user utterance and return `(reply_text, should_quit)`.
    pub fn handle_message(&mut self, input: &str) -> (String, bool) {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return (String::new(), false);
        }
        let lower = trimmed.to_ascii_lowercase();

        if matches!(lower.as_str(), "quit" | "exit" | "bye" | "/quit" | "/exit") {
            return (
                format!(
                    "Goodbye! (state={} B, tick={}, nodes={}, mutations={}, skills={})",
                    core::mem::size_of::<crate::graph::Graph>(),
                    self.backend.graph().tick,
                    self.backend.graph().node_count,
                    self.backend.graph().committed_mutations,
                    self.backend.graph().skill_count
                ),
                true,
            );
        }

        if matches!(lower.as_str(), "help" | "/help" | "?") {
            return (chat_help_text().to_string(), false);
        }

        if lower.starts_with("bind ") || lower.starts_with("schema ") {
            return (self.handle_bind(trimmed), false);
        }

        if lower.starts_with("teach_file ") || lower.starts_with("learn_file ") {
            return (self.handle_teach_file(trimmed), false);
        }

        if lower.starts_with("teach")
            || lower.starts_with("learn")
            || (lower.contains("->") && !lower.starts_with("bind"))
            || lower.contains("answer is")
            || lower.contains("output ")
        {
            return (self.handle_teach(trimmed), false);
        }

        if lower.starts_with("predict")
            || lower.starts_with("estimate")
            || lower.starts_with("test ")
            || lower.starts_with("what do you")
            || lower.starts_with("what if")
        {
            return (self.handle_predict(trimmed), false);
        }

        if lower == "why" || lower == "why?" || lower.starts_with("why ") {
            return (self.handle_why(), false);
        }

        if lower.contains("explain")
            || lower.contains("learned")
            || lower.contains("inspect")
            || lower.contains("show brain")
            || lower == "brain"
            || lower == "skills"
            || lower.contains("show skills")
        {
            let report = narrate_graph(self.backend.graph(), &self.schema);
            return (report.render_text(), false);
        }

        if lower.starts_with("train") {
            return (self.handle_train(&lower), false);
        }

        if lower.starts_with("save ") {
            let path = trimmed[5..].trim();
            let p = Path::new(path);
            return match save_snapshot_atomic(self.backend.graph(), p) {
                Ok(()) => {
                    let _ = self.schema.save_sidecar(p);
                    (format!("Saved brain snapshot ({} B) to '{path}'.", core::mem::size_of::<crate::graph::Graph>()), false)
                }
                Err(e) => (format!("Could not save '{path}': {e}"), false),
            };
        }

        if lower.starts_with("load ") {
            let path = trimmed[5..].trim();
            let p = Path::new(path);
            return match load_snapshot(p) {
                Ok(g) => {
                    *self.backend.graph_mut() = *g;
                    self.schema = FeatureSchema::load_sidecar(p);
                    self.last_trace = None;
                    let g = self.backend.graph();
                    (
                        format!(
                            "Loaded brain from '{path}' (tick={}, nodes={}, mutations={}, skills={}).",
                            g.tick, g.node_count, g.committed_mutations, g.skill_count
                        ),
                        false,
                    )
                }
                Err(e) => (format!("Could not load '{path}': {e}"), false),
            };
        }

        if matches!(
            lower.as_str(),
            "reset_episode" | "/reset-episode" | "reset episode" | "new episode"
        ) {
            self.backend.reset_episode();
            self.last_trace = None;
            self.last_event = Some("reset recurrent episode state".to_string());
            return (
                format!(
                    "Reset recurrent episode working memory z=[0, 0, 0, 0] (weights & skills preserved, z_enabled={}).",
                    self.backend.graph().z_enabled
                ),
                false,
            );
        }

        if lower.starts_with("reset") {
            let seed = extract_numbers(trimmed)
                .first()
                .map(|&v| v as u64)
                .unwrap_or(0x5EED_0001);
            self.backend.reset(seed);
            self.last_trace = None;
            self.last_event = Some("reset brain to cold start".to_string());
            return (format!("Reset brain to fresh cold start (seed={seed})."), false);
        }

        // Fallback: if the user pasted raw numbers, treat it as a prediction query.
        if let Some(msg) = positional_too_wide(trimmed, &self.schema) {
            return (msg, false);
        }
        if let Some(x) = parse_feature_vector(trimmed, &self.schema) {
            return (self.predict_and_narrate(&x), false);
        }

        (
            "I didn't catch a numeric input or command. Try:\n  teach [1, -1, 0.5] -> -0.5\n  predict [1, 1, 0.8]\n  bind temp, humidity -> power\n  explain | why | train math | help".to_string(),
            false,
        )
    }

    fn handle_bind(&mut self, input: &str) -> String {
        let rest = input
            .split_once(' ')
            .map(|(_, r)| r.trim())
            .unwrap_or("");
        let (feat_part, target_part) = if let Some((l, r)) = rest.split_once("->") {
            (l.trim(), Some(r.trim()))
        } else {
            (rest, None)
        };
        let names: Vec<&str> = feat_part
            .split(|c: char| c == ',' || c.is_ascii_whitespace())
            .filter(|s| !s.is_empty())
            .collect();
        if names.len() > D {
            return format!(
                "Got {} feature names but this brain accepts at most D={} features.\nWhy: the graph input width is fixed at {} without an encoder.\nFix: bind at most {} names (extra input columns cannot be consumed yet).",
                names.len(),
                D,
                D,
                D
            );
        }
        self.schema.bind(&names, target_part);
        format!(
            "Bound schema: features=[{}] -> target='{}'.",
            self.schema.features.join(", "),
            self.schema.target
        )
    }

    fn handle_teach(&mut self, input: &str) -> String {
        let (x_part, y_part) = if let Some((l, r)) = input.split_once("->") {
            (l, r)
        } else if let Some(pos) = input.to_ascii_lowercase().find("answer is") {
            (&input[..pos], &input[pos + 9..])
        } else if let Some(pos) = input.to_ascii_lowercase().find("output ") {
            (&input[..pos], &input[pos + 7..])
        } else {
            return "To teach an example, give inputs and target, e.g. `teach [1, -1] -> -1` or `teach temp=30, humidity=80 -> 4.2`.".to_string();
        };

        if let Some(msg) = positional_too_wide(x_part, &self.schema) {
            return msg;
        }
        let x = match parse_feature_vector(x_part, &self.schema) {
            Some(v) => v,
            None => return "Could not parse input features before '->'. Try `teach [1, -1, 0.5] -> -0.5`.".to_string(),
        };
        let y = match extract_numbers(y_part).first().copied() {
            Some(v) if v.is_finite() => v,
            _ => return "Could not parse target value after '->'. Try `teach [1, -1] -> -1.0`.".to_string(),
        };

        let muts_before = self.backend.graph().committed_mutations;
        let skills_before = self.backend.graph().skill_count;
        let (y_before, _) = self.backend.predict_with_uncertainty(&x);
        let err_before = (y - y_before).abs();
        self.backend.update(&x, y);
        let (y_after, _) = self.backend.predict_with_uncertainty(&x);
        let err_after = (y - y_after).abs();
        let g = self.backend.graph();

        let status = if g.committed_mutations > muts_before {
            format!(
                "I reshaped my graph! (mutations={}, active nodes={}, archived skills={})",
                g.committed_mutations, g.node_count, g.skill_count
            )
        } else if g.skill_count > skills_before {
            format!("Archived a specialist into my Skill Bank (skills={}).", g.skill_count)
        } else if (g.ring_len as usize) < MIN_RING_FOR_MUTATION {
            format!(
                "Warming up online (ring {}/{} samples until structural reshaping unlocks).",
                g.ring_len, MIN_RING_FOR_MUTATION
            )
        } else {
            format!("Updated synaptic weights online (nodes={}, mutations={}).", g.node_count, g.committed_mutations)
        };
        self.last_event = Some(status.clone());
        format!(
            "Learned {}={:.4} (prediction moved {:.4} -> {:.4}; |err| {:.4} -> {:.4}). {}",
            self.schema.target, y, y_before, y_after, err_before, err_after, status
        )
    }

    fn handle_teach_file(&mut self, input: &str) -> String {
        let path = input
            .split_once(' ')
            .map(|(_, r)| r.trim())
            .unwrap_or("");
        if path.is_empty() {
            return "Specify a numeric CSV/whitespace file path, e.g. `teach_file data.csv`.".to_string();
        }
        let file = match File::open(path) {
            Ok(f) => f,
            Err(e) => return format!("Could not open '{path}': {e}"),
        };
        let muts_before = self.backend.graph().committed_mutations;
        match run_stream(self.backend.graph_mut(), BufReader::new(file), 0) {
            Ok(s) => {
                let added = s.committed_mutations.saturating_sub(muts_before);
                let msg = format!(
                    "Streamed {} rows from '{}' in {:.2} ms (mean MSE={:.4}, +{} structural mutations, nodes={}, skills={}).",
                    s.rows,
                    path,
                    (s.elapsed_us as f64) / 1_000.0,
                    s.mean_mse,
                    added,
                    s.final_nodes,
                    s.skill_count
                );
                self.last_event = Some(msg.clone());
                msg
            }
            Err(e) => format!("Failed reading '{path}': {e}"),
        }
    }

    fn handle_predict(&mut self, input: &str) -> String {
        if let Some(msg) = positional_too_wide(input, &self.schema) {
            return msg;
        }
        match parse_feature_vector(input, &self.schema) {
            Some(x) => self.predict_and_narrate(&x),
            None => "Give me numbers to predict on, e.g. `predict [1, -1, 0.5]` or `predict temp=30, humidity=80`.".to_string(),
        }
    }

    fn predict_and_narrate(&mut self, x: &[f32; D]) -> String {
        let trace = explain_prediction(self.backend.graph(), x, &self.schema);
        let mut drivers = String::new();
        for (i, c) in trace.contributions.iter().take(2).enumerate() {
            if i > 0 {
                drivers.push_str(", ");
            }
            drivers.push_str(&format!("n{}({:+.3}: {})", c.node_idx, c.contrib_raw, c.formula));
        }
        let reply = format!(
            "Predicted {} = {:.4} (confidence: {}, uncertainty: {:.3}). Top drivers: {}",
            self.schema.target, trace.y_hat, trace.confidence, trace.uncertainty, drivers
        );
        self.last_trace = Some(trace);
        reply
    }

    fn handle_why(&self) -> String {
        if let Some(ref tr) = self.last_trace {
            let mut out = format!(
                "Last prediction: {} = {:.4} (confidence: {}, uncertainty: {:.3})\n  baseline mean ({}) = {:+.4}\n",
                self.schema.target, tr.y_hat, tr.confidence, tr.uncertainty, self.schema.target, tr.mu_y
            );
            for c in tr.contributions.iter().take(5) {
                let role = if c.is_backbone { "backbone" } else { "specialist" };
                out.push_str(&format!(
                    "  [n{:02} {:<10}] {:+.4}  via  {}\n",
                    c.node_idx, role, c.contrib_raw, c.formula
                ));
            }
            return out;
        }
        if let Some(ref ev) = self.last_event {
            return format!("Last learning event: {ev}");
        }
        "No predictions or updates yet — ask `predict [...]` or `teach [...] -> y` first.".to_string()
    }

    fn handle_train(&mut self, lower: &str) -> String {
        let suite = if lower.contains("logic") {
            TaskSuite::Logic
        } else if lower.contains("math") {
            TaskSuite::Math
        } else if lower.contains("code") {
            TaskSuite::Code
        } else {
            TaskSuite::All
        };
        let muts_before = self.backend.graph().committed_mutations;
        let sum = train_reasoning_curriculum(self.backend.graph_mut(), suite, 1, 250, 128);
        let g = self.backend.graph();
        let msg = format!(
            "Trained {} reasoning problems in {:.2} ms (+{} mutations -> total {}, nodes={}, skills={}). Ask `explain` to see my formulas.",
            sum.total_samples,
            (sum.total_elapsed_us as f64) / 1_000.0,
            g.committed_mutations.saturating_sub(muts_before),
            g.committed_mutations,
            g.node_count,
            g.skill_count
        );
        self.last_event = Some(msg.clone());
        msg
    }
}

/// Return a clear error when positional input has more than `D` numbers (never truncate).
fn positional_too_wide(text: &str, schema: &FeatureSchema) -> Option<String> {
    let has_named = text
        .split(|c: char| matches!(c, ',' | ';' | '[' | ']' | '(' | ')' | '{' | '}') || c.is_ascii_whitespace())
        .any(|tok| {
            tok.split_once('=')
                .is_some_and(|(k, _)| schema.resolve_feature(k).is_some())
        });
    if has_named {
        return None;
    }
    let n = extract_numbers(text).len();
    if n > D {
        Some(format!(
            "Got {n} input numbers but this brain accepts at most D={D} features.\nWhy: the graph input width is fixed at {D} without an encoder.\nFix: pass at most {D} numbers (in x0..x7 order) or use named `feature=value` pairs."
        ))
    } else {
        None
    }
}

/// Parse either named `key=value` pairs (resolved via `schema`) or positional floats
/// (auto-padded to `D = 8` with `0.0`). Returns `None` when more than `D` positional
/// numbers are given (callers report the width error via `positional_too_wide`).
pub fn parse_feature_vector(text: &str, schema: &FeatureSchema) -> Option<[f32; D]> {
    let mut x = [0.0f32; D];
    let mut named_hits = 0usize;

    for tok in text.split(|c: char| matches!(c, ',' | ';' | '[' | ']' | '(' | ')' | '{' | '}') || c.is_ascii_whitespace()) {
        if let Some((k, v)) = tok.split_once('=') {
            if let Some(idx) = schema.resolve_feature(k) {
                if let Ok(num) = v.trim_end_matches('?').parse::<f32>() {
                    if num.is_finite() {
                        x[idx] = num;
                        named_hits += 1;
                    }
                }
            }
        }
    }
    if named_hits > 0 {
        return Some(x);
    }

    let nums = extract_numbers(text);
    if nums.is_empty() || nums.len() > D {
        return None;
    }
    for (i, &v) in nums.iter().enumerate() {
        x[i] = v;
    }
    Some(x)
}

fn extract_numbers(text: &str) -> Vec<f32> {
    let mut out = Vec::new();
    for tok in text.split(|c: char| {
        matches!(c, ',' | ';' | '[' | ']' | '(' | ')' | '{' | '}' | '?' | '!' | ':')
            || c.is_ascii_whitespace()
    }) {
        if tok.is_empty() {
            continue;
        }
        let cleaned = tok.split('=').next_back().unwrap_or(tok);
        if let Ok(v) = cleaned.parse::<f32>() {
            if v.is_finite() {
                out.push(v);
            }
        }
    }
    out
}

fn chat_help_text() -> &'static str {
    "MorphCore Offline Chat Commands (0 GPU, <1 ms):\n  bind temp, humidity -> power     Name input features & target\n  teach [1, -1, 0.5] -> -0.5       Learn 1 example online (auto-pads to 8)\n  teach temp=30, humidity=80 -> 4  Learn using bound feature names\n  teach_file data.csv              Stream a numeric CSV file online\n  predict [1, 1, 0.8]              Predict with epistemic uncertainty\n  why                              Show exact per-node drivers of last prediction\n  explain | skills                 Inspect live DAG formulas & Skill Bank\n  train logic|math|code|all        Run live reasoning curriculum\n  save <file> | load <file>        Atomic checksummed brain snapshots\n  reset_episode | reset | quit     Clear episode memory, reset brain, or exit"
}

/// Run the interactive or piped-stdin chat loop over any `BufRead` / `Write`.
pub fn run_chat_loop<R: BufRead, W: Write, B: ReasoningBackend>(
    session: &mut ChatSession<B>,
    mut reader: R,
    mut writer: W,
    show_prompt: bool,
) -> io::Result<u64> {
    if show_prompt {
        writeln!(
            writer,
            "MorphCore Chat (backend={}, state={} B, 0 GPU). Type 'help' or 'quit'.",
            session.backend.backend_name(),
            core::mem::size_of::<crate::graph::Graph>()
        )?;
        writer.flush()?;
    }
    let mut line = String::new();
    let mut turns = 0u64;
    loop {
        if show_prompt {
            write!(writer, "morphcore> ")?;
            writer.flush()?;
        }
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (reply, quit) = session.handle_message(trimmed);
        if !reply.is_empty() {
            writeln!(writer, "{reply}")?;
            writer.flush()?;
        }
        turns += 1;
        if quit {
            break;
        }
    }
    Ok(turns)
}
