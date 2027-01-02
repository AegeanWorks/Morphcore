//! Zero-dependency line-delimited JSON (JSONL) live protocol (`morphcore serve`)
//! and minimal `std`-only JSON parser (reused by `llm_bridge`).

use std::io::{self, BufRead, Write};
use std::path::Path;

use crate::backend::ReasoningBackend;
use crate::control::{QPolicy, CONTROL_ACTIONS, CONTROL_ACTION_COUNT};
use crate::graph::Graph;
use crate::inspect::{explain_prediction, json_escape, narrate_graph, FeatureSchema};
use crate::reasoning::{train_reasoning_curriculum, TaskSuite};
use crate::snapshot::{load_snapshot, save_snapshot_atomic};
use crate::typed_input::{FieldKind, TypedInput};
use crate::{is_finite_sample, D, MAX_HEADS, MIN_RING_FOR_MUTATION};

/// Minimal JSON value AST (zero external crates).
#[derive(Clone, Debug, PartialEq)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    pub fn get(&self, key: &str) -> Option<&JsonVal> {
        if let JsonVal::Obj(entries) = self {
            for (k, v) in entries {
                if k == key {
                    return Some(v);
                }
            }
        }
        None
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Num(n) if n.is_finite() => Some(*n),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_obj(&self) -> Option<&[(String, JsonVal)]> {
        match self {
            JsonVal::Obj(o) => Some(o.as_slice()),
            _ => None,
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        if self.depth > 32 {
            return Err("JSON nesting depth exceeded".to_string());
        }
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JsonVal::Str),
            Some(b't') => self.expect_lit(b"true", JsonVal::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", JsonVal::Bool(false)),
            Some(b'n') => self.expect_lit(b"null", JsonVal::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_num(),
            Some(c) => Err(format!("unexpected character '{}'", c as char)),
            None => Err("unexpected end of JSON".to_string()),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err("invalid JSON literal".to_string())
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err("expected '\"'".to_string());
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err("unterminated escape".to_string());
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err("short \\u escape".to_string());
                            }
                            let hex = core::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|_| "invalid utf8 in \\u".to_string())?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| "invalid hex in \\u".to_string())?;
                            self.pos += 4;
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            }
                        }
                        _ => out.push(esc as char),
                    }
                }
                _ if b < 0x80 => out.push(b as char),
                _ => {
                    // Multi-byte UTF-8 sequence.
                    let start = self.pos - 1;
                    let rest = core::str::from_utf8(&self.bytes[start..])
                        .map_err(|_| "invalid UTF-8 in string".to_string())?;
                    let ch = rest.chars().next().ok_or("invalid UTF-8")?;
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = core::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid number".to_string())?;
        let v: f64 = s.parse().map_err(|_| format!("invalid number '{s}'"))?;
        if !v.is_finite() {
            return Err("non-finite number".to_string());
        }
        Ok(JsonVal::Num(v))
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        self.depth += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err("expected ',' or ']' in array".to_string()),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.pos += 1;
        self.depth += 1;
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonVal::Obj(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err("expected ':' in object".to_string());
            }
            self.pos += 1;
            let val = self.parse_val()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonVal::Obj(entries));
                }
                _ => return Err("expected ',' or '}' in object".to_string()),
            }
        }
    }
}

/// Parse a JSON document into a `JsonVal` (zero external crates, finite-number validated).
pub fn parse_json(s: &str) -> Result<JsonVal, String> {
    let mut p = Parser::new(s);
    let val = p.parse_val()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err("trailing characters after JSON value".to_string());
    }
    Ok(val)
}

fn err_json(msg: &str, fix: &str) -> String {
    format!(
        "{{\"ok\":false,\"error\":\"{}\",\"fix\":\"{}\"}}",
        json_escape(msg),
        json_escape(fix)
    )
}

/// Extract a `[f32; D]` vector from `"x": [...]` or `"features": {"name": val, ...}`
/// using `schema`. Missing entries (`null`, omitted keys, short arrays) are represented
/// as `f32::NAN` so callers can mean-impute or predict with mean-imputation.
/// Arrays wider than `D` are rejected with an explicit error (no silent truncation).
fn extract_x(obj: &JsonVal, schema: &FeatureSchema) -> Result<[f32; D], String> {
    let mut x = [f32::NAN; D];
    if let Some(arr) = obj.get("x").and_then(JsonVal::as_arr) {
        if arr.is_empty() {
            return Err("empty feature array 'x'".to_string());
        }
        if arr.len() > D {
            return Err(format!(
                "'x' has {} values but this graph accepts at most D={} features",
                arr.len(),
                D
            ));
        }
        for (i, item) in arr.iter().enumerate() {
            if *item == JsonVal::Null {
                x[i] = f32::NAN;
                continue;
            }
            let v = item
                .as_f64()
                .ok_or_else(|| format!("non-numeric or non-finite element at x[{i}]"))?
                as f32;
            if !v.is_finite() {
                return Err(format!("non-finite float at x[{i}]"));
            }
            x[i] = v;
        }
        return Ok(x);
    }
    if let Some(entries) = obj.get("features").and_then(JsonVal::as_obj) {
        if entries.is_empty() {
            return Err("empty 'features' map".to_string());
        }
        if !schema.typed.is_empty() {
            return schema.typed.encode(obj);
        }
        for (k, v) in entries {
            let idx = schema
                .resolve_feature(k)
                .ok_or_else(|| format!("unknown feature '{k}'"))?;
            if *v == JsonVal::Null {
                x[idx] = f32::NAN;
                continue;
            }
            let num = v
                .as_f64()
                .ok_or_else(|| format!("non-numeric value for feature '{k}'"))?
                as f32;
            if !num.is_finite() {
                return Err(format!("non-finite value for feature '{k}'"));
            }
            x[idx] = num;
        }
        return Ok(x);
    }
    Err("missing 'x' array or 'features' object".to_string())
}

/// Replace missing (`NaN`) feature entries with the online mean (`0.0` before warmup).
fn impute_x(graph: &Graph, x: &[f32; D]) -> [f32; D] {
    let mut out = *x;
    for i in 0..D {
        if !out[i].is_finite() {
            out[i] = if graph.scaler.count > 0 {
                graph.scaler.mu_x[i] as f32
            } else {
                0.0
            };
        }
    }
    out
}

/// Parse scalar (`head_dim == 1`) or vector (`head_dim > 1`) target `y` for `head_dim` heads.
fn parse_y_vec(y: Option<&JsonVal>, head_dim: usize) -> Result<[f32; MAX_HEADS], String> {
    let mut y_vec = [0.0f32; MAX_HEADS];
    match y {
        Some(JsonVal::Arr(arr)) => {
            if arr.len() != head_dim {
                return Err(format!(
                    "'y' array length {} does not match head_dim {}",
                    arr.len(),
                    head_dim
                ));
            }
            for (h, item) in arr.iter().enumerate() {
                match item.as_f64() {
                    Some(v) if (v as f32).is_finite() => y_vec[h] = v as f32,
                    _ => return Err("non-finite element in 'y'".to_string()),
                }
            }
            Ok(y_vec)
        }
        Some(v) => {
            if head_dim > 1 {
                return Err(format!(
                    "graph has head_dim={} and requires array 'y'",
                    head_dim
                ));
            }
            match v.as_f64() {
                Some(f) if (f as f32).is_finite() => {
                    y_vec[0] = f as f32;
                    Ok(y_vec)
                }
                _ => Err("missing or non-finite 'y'".to_string()),
            }
        }
        None => Err("missing or non-finite 'y'".to_string()),
    }
}

/// Stateful JSONL serving session backed by any `ReasoningBackend`.
pub struct ServeSession<B: ReasoningBackend> {
    pub backend: B,
    pub schema: FeatureSchema,
    /// Opt-in reward-driven control policy used by `op:"act"` / `op:"reward"` (M5/P22).
    pub policy: QPolicy,
}

impl<B: ReasoningBackend> ServeSession<B> {
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            schema: FeatureSchema::default(),
            policy: QPolicy::new(0x5EED_0001),
        }
    }

    /// Process a single JSONL request line and return `(json_reply, should_quit)`.
    pub fn handle_line(&mut self, line: &str) -> (String, bool) {
        let val = match parse_json(line) {
            Ok(v) => v,
            Err(e) => {
                return (
                    err_json(
                        &format!("invalid JSON: {e}"),
                        "send a valid JSON object like {\"op\":\"inspect\"}",
                    ),
                    false,
                );
            }
        };
        let op = match val.get("op").and_then(JsonVal::as_str) {
            Some(s) => s,
            None => {
                return (
                    err_json(
                        "missing string field 'op'",
                        "set op to predict, teach, teach_batch, bind, schema, inspect, train, save, load, reset, act, reward, or quit",
                    ),
                    false,
                );
            }
        };

        match op {
            "predict" => {
                let x = match extract_x(&val, &self.schema) {
                    Ok(x) => x,
                    Err(e) => {
                        return (
                            err_json(
                                &e,
                                "pass at most D=8 finite numeric values in 'x' or a 'features' map",
                            ),
                            false,
                        )
                    }
                };
                let g = self.backend.graph();
                let trace = explain_prediction(g, &x, &self.schema);
                let half80 = g.interval_half_width(trace.uncertainty);
                let mut out = if g.head_dim > 1 {
                    let k = (g.head_dim as usize).clamp(1, MAX_HEADS);
                    let mut v_str = String::new();
                    for h in 0..k {
                        if h > 0 {
                            v_str.push(',');
                        }
                        v_str.push_str(&format!("{:.6}", trace.y_hat_vec[h]));
                    }
                    format!(
                        "{{\"ok\":true,\"y_hat\":{:.6},\"y_hat_vec\":[{v_str}],\"uncertainty\":{:.6},\"half_width_80\":{:.6},\"confidence\":\"{}\",\"mu_y\":{:.6},\"contributions\":[",
                        trace.y_hat_vec[0], trace.uncertainty, half80, trace.confidence, trace.mu_y
                    )
                } else {
                    format!(
                        "{{\"ok\":true,\"y_hat\":{:.6},\"uncertainty\":{:.6},\"half_width_80\":{:.6},\"confidence\":\"{}\",\"mu_y\":{:.6},\"contributions\":[",
                        trace.y_hat, trace.uncertainty, half80, trace.confidence, trace.mu_y
                    )
                };
                for (i, c) in trace.contributions.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&format!(
                        "{{\"node\":{},\"backbone\":{},\"contrib_raw\":{:.6},\"formula\":\"{}\"}}",
                        c.node_idx,
                        c.is_backbone,
                        c.contrib_raw,
                        json_escape(&c.formula)
                    ));
                }
                out.push_str("]}");
                (out, false)
            }
            "teach" => {
                let x_raw = match extract_x(&val, &self.schema) {
                    Ok(x) => x,
                    Err(e) => {
                        return (
                            err_json(
                                &e,
                                "pass at most D=8 finite numeric values in 'x' or a 'features' map",
                            ),
                            false,
                        )
                    }
                };
                let k = (self.backend.graph().head_dim as usize).clamp(1, MAX_HEADS);
                let y_vec = match parse_y_vec(val.get("y"), k) {
                    Ok(v) => v,
                    Err(msg) => {
                        return (
                            err_json(&msg, "pass finite numeric 'y' (array of length head_dim for multi-head brains)"),
                            false,
                        )
                    }
                };
                let y = y_vec[0];
                let x = impute_x(self.backend.graph(), &x_raw);
                if !is_finite_sample(&x, y) {
                    return (err_json("non-finite sample", "remove NaN/Inf values"), false);
                }
                let use_multi = k > 1;
                let muts_before = self.backend.graph().committed_mutations;
                let skills_before = self.backend.graph().skill_count;
                let (y_before, y_before_vec) = if use_multi {
                    let v = self.backend.graph().predict_multi(&x);
                    (v[0], v)
                } else {
                    (self.backend.predict_with_uncertainty(&x).0, [0.0f32; MAX_HEADS])
                };
                let err_before = (y - y_before).abs();
                if use_multi {
                    self.backend.graph_mut().update_multi(&x, &y_vec);
                } else {
                    self.backend.update(&x, y);
                }
                let (y_after, y_after_vec) = if use_multi {
                    let v = self.backend.graph().predict_multi(&x);
                    (v[0], v)
                } else {
                    (self.backend.predict_with_uncertainty(&x).0, [0.0f32; MAX_HEADS])
                };
                let err_after = (y - y_after).abs();
                let vec_fields = if use_multi {
                    let mut before_s = String::new();
                    let mut after_s = String::new();
                    for h in 0..k {
                        if h > 0 {
                            before_s.push(',');
                            after_s.push(',');
                        }
                        before_s.push_str(&format!("{:.6}", y_before_vec[h]));
                        after_s.push_str(&format!("{:.6}", y_after_vec[h]));
                    }
                    format!(",\"y_hat_before_vec\":[{before_s}],\"y_hat_after_vec\":[{after_s}]")
                } else {
                    String::new()
                };
                let g = self.backend.graph();
                let mutated = g.committed_mutations > muts_before;
                let skill_added = g.skill_count > skills_before;
                let event = if mutated {
                    format!(
                        "reshaped graph (mutations={}, active_nodes={}, skills={})",
                        g.committed_mutations, g.node_count, g.skill_count
                    )
                } else if skill_added {
                    format!("archived new skill (skills={})", g.skill_count)
                } else if (g.ring_len as usize) < MIN_RING_FOR_MUTATION {
                    format!(
                        "online update (ring {}/{} until structural reshaping unlocks)",
                        g.ring_len, MIN_RING_FOR_MUTATION
                    )
                } else {
                    "online synaptic update".to_string()
                };
                (
                    format!(
                        "{{\"ok\":true,\"y_hat_before\":{:.6},\"y_hat_after\":{:.6}{},\"err_before\":{:.6},\"err_after\":{:.6},\"mutated\":{},\"mutations\":{},\"nodes\":{},\"skills\":{},\"ring_len\":{},\"event\":\"{}\"}}",
                        y_before,
                        y_after,
                        vec_fields,
                        err_before,
                        err_after,
                        mutated,
                        g.committed_mutations,
                        g.node_count,
                        g.skill_count,
                        g.ring_len,
                        json_escape(&event)
                    ),
                    false,
                )
            }
            "teach_batch" => {
                let rows = match val.get("rows").and_then(JsonVal::as_arr) {
                    Some(r) if !r.is_empty() => r,
                    _ => return (err_json("missing non-empty 'rows' array", "pass \"rows\":[{\"x\":[...],\"y\":...}]"), false),
                };
                let k = (self.backend.graph().head_dim as usize).clamp(1, MAX_HEADS);
                let use_multi = k > 1;
                let mut parsed_rows: Vec<([f32; D], [f32; MAX_HEADS])> = Vec::with_capacity(rows.len());
                for row in rows {
                    let (x, y_opt) = if let Some(arr) = row.as_arr() {
                        if arr.len() < 2 {
                            continue;
                        }
                        let n_feat = arr.len() - 1;
                        if n_feat > D {
                            return (
                                err_json(
                                    &format!(
                                        "teach_batch array row has {n_feat} feature values but this graph accepts at most D={D}"
                                    ),
                                    "pass rows with at most D=8 feature values followed by target(s)",
                                ),
                                false,
                            );
                        }
                        let mut xv = [f32::NAN; D];
                        let mut ok = true;
                        for (i, item) in arr.iter().take(n_feat).enumerate() {
                            if *item == JsonVal::Null {
                                continue;
                            }
                            match item.as_f64() {
                                Some(v) if (v as f32).is_finite() => xv[i] = v as f32,
                                _ => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if !ok {
                            continue;
                        }
                        (xv, arr.last())
                    } else {
                        let xv = match extract_x(row, &self.schema) {
                            Ok(v) => v,
                            Err(_) => continue,
                        };
                        (xv, row.get("y"))
                    };
                    let y_vec = match parse_y_vec(y_opt, k) {
                        Ok(v) => v,
                        Err(msg) => {
                            return (
                                err_json(&msg, "pass rows with scalar 'y' for head_dim=1 or array 'y' of length head_dim"),
                                false,
                            )
                        }
                    };
                    parsed_rows.push((x, y_vec));
                }
                let muts_before = self.backend.graph().committed_mutations;
                let mut count = 0u64;
                let mut se_sum = 0.0f64;
                for (x_raw, y_vec) in &parsed_rows {
                    let x_imp = impute_x(self.backend.graph(), x_raw);
                    if !is_finite_sample(&x_imp, y_vec[0]) {
                        continue;
                    }
                    if use_multi {
                        let yh = self.backend.graph().predict_multi(&x_imp);
                        let mut mse = 0.0f64;
                        for h in 0..k {
                            let e = (y_vec[h] - yh[h]) as f64;
                            mse += e * e;
                        }
                        se_sum += mse / (k as f64);
                        self.backend.graph_mut().update_multi(&x_imp, y_vec);
                    } else {
                        let y = y_vec[0];
                        let (yh, _) = self.backend.predict_with_uncertainty(&x_imp);
                        let e = (y - yh) as f64;
                        se_sum += e * e;
                        self.backend.update(&x_imp, y);
                    }
                    count += 1;
                }
                let mean_mse = if count > 0 { se_sum / (count as f64) } else { 0.0 };
                let g = self.backend.graph();
                (
                    format!(
                        "{{\"ok\":true,\"rows\":{},\"mean_mse\":{:.6},\"mutations_added\":{},\"mutations\":{},\"nodes\":{},\"skills\":{}}}",
                        count,
                        mean_mse,
                        g.committed_mutations.saturating_sub(muts_before),
                        g.committed_mutations,
                        g.node_count,
                        g.skill_count
                    ),
                    false,
                )
            }
            "schema" => {
                // Declare a typed input layout (P11 M1): `num`, `cyclic` (sin/cos over
                // `period`) and `cat` (stable hash in [-1, 1]) fields with an optional
                // missingness indicator slot. Replaces any previous typed layout.
                if matches!(val.get("reset"), Some(JsonVal::Bool(true))) {
                    let target = self.schema.target.clone();
                    self.schema = FeatureSchema::default_indexed();
                    self.schema.target = target;
                }
                let fields = match val.get("fields").and_then(JsonVal::as_arr) {
                    Some(f) if !f.is_empty() => f,
                    _ => {
                        return (
                            err_json(
                                "missing non-empty 'fields' array",
                                "pass {\"op\":\"schema\",\"fields\":[{\"name\":\"hour\",\"type\":\"cyclic\",\"period\":24},{\"name\":\"region\",\"type\":\"cat\"}]}",
                            ),
                            false,
                        )
                    }
                };
                let mut slot_names = core::array::from_fn(|i| format!("x{i}"));
                let mut typed = TypedInput::default();
                for item in fields {
                    let name = match item.get("name").and_then(JsonVal::as_str) {
                        Some(n) => n,
                        None => {
                            return (
                                err_json(
                                    "schema field missing string 'name'",
                                    "give every field a 'name'",
                                ),
                                false,
                            )
                        }
                    };
                    let kind = match item.get("type").and_then(JsonVal::as_str) {
                        Some(t) => match FieldKind::parse(t) {
                            Some(k) => k,
                            None => {
                                return (
                                    err_json(
                                        &format!("unknown field type '{t}'"),
                                        "use 'num', 'cyclic' or 'cat'",
                                    ),
                                    false,
                                )
                            }
                        },
                        None => {
                            return (
                                err_json(
                                    &format!("schema field '{name}' missing string 'type'"),
                                    "use 'num', 'cyclic' or 'cat'",
                                ),
                                false,
                            )
                        }
                    };
                    let period = item
                        .get("period")
                        .and_then(JsonVal::as_f64)
                        .map(|v| v as f32)
                        .unwrap_or(0.0);
                    let indicator = matches!(item.get("indicator"), Some(JsonVal::Bool(true)));
                    if let Err(e) = typed.declare(&mut slot_names, name, kind, period, indicator) {
                        return (err_json(&e, "declare at most D=8 slots across fields and indicators"), false);
                    }
                }
                self.schema.features = slot_names;
                self.schema.typed = typed;
                if let Some(t) = val.get("target").and_then(JsonVal::as_str) {
                    if !t.trim().is_empty() {
                        self.schema.target = t.trim().to_string();
                    }
                }
                let mut fields_json = String::new();
                for (i, f) in self.schema.typed.fields.iter().enumerate() {
                    if i > 0 {
                        fields_json.push(',');
                    }
                    let mut slots = format!("[{}", f.slot);
                    if f.width() == 2 {
                        slots.push_str(&format!(",{}", f.slot + 1));
                    }
                    slots.push(']');
                    let ind = f
                        .indicator
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| "null".to_string());
                    let period = if f.kind == FieldKind::Cyclic {
                        format!("{:.6}", f.period())
                    } else {
                        "null".to_string()
                    };
                    fields_json.push_str(&format!(
                        "{{\"name\":\"{}\",\"kind\":\"{}\",\"slots\":{},\"period\":{},\"indicator\":{}}}",
                        json_escape(&f.name),
                        f.kind.tag(),
                        slots,
                        period,
                        ind
                    ));
                }
                (
                    format!(
                        "{{\"ok\":true,\"fields\":[{fields_json}],\"used_slots\":{},\"target\":\"{}\"}}",
                        self.schema.typed.next_free_slot(),
                        json_escape(&self.schema.target)
                    ),
                    false,
                )
            }
            "bind" => {
                let mut names: Vec<&str> = Vec::new();
                if let Some(arr) = val.get("features").and_then(JsonVal::as_arr) {
                    for item in arr.iter() {
                        if let Some(s) = item.as_str() {
                            names.push(s);
                        }
                    }
                }
                if names.len() > D {
                    return (
                        err_json(
                            &format!(
                                "bind has {} feature names but this graph accepts at most D={} features",
                                names.len(),
                                D
                            ),
                            "bind at most D=8 feature names",
                        ),
                        false,
                    );
                }
                let target = val.get("target").and_then(JsonVal::as_str);
                self.schema.bind(&names, target);
                let mut f_json = String::new();
                for (i, f) in self.schema.features.iter().enumerate() {
                    if i > 0 {
                        f_json.push(',');
                    }
                    f_json.push('"');
                    f_json.push_str(&json_escape(f));
                    f_json.push('"');
                }
                (
                    format!(
                        "{{\"ok\":true,\"features\":[{f_json}],\"target\":\"{}\"}}",
                        json_escape(&self.schema.target)
                    ),
                    false,
                )
            }
            "inspect" => (narrate_graph(self.backend.graph(), &self.schema).render_json(), false),
            "train" => {
                let suite = match val.get("suite").and_then(JsonVal::as_str).unwrap_or("all") {
                    "all" => TaskSuite::All,
                    "logic" => TaskSuite::Logic,
                    "math" => TaskSuite::Math,
                    "code" => TaskSuite::Code,
                    other => return (err_json(&format!("unknown suite '{other}'"), "use all, logic, math, or code"), false),
                };
                let rounds = val
                    .get("rounds")
                    .and_then(JsonVal::as_f64)
                    .map(|v| (v as usize).clamp(1, 10))
                    .unwrap_or(1);
                let samples = val
                    .get("samples")
                    .and_then(JsonVal::as_f64)
                    .map(|v| (v as usize).clamp(32, 2000))
                    .unwrap_or(250);
                let sum = train_reasoning_curriculum(self.backend.graph_mut(), suite, rounds, samples, 128);
                let g = self.backend.graph();
                (
                    format!(
                        "{{\"ok\":true,\"samples\":{},\"elapsed_ms\":{:.3},\"nodes\":{},\"mutations\":{},\"skills\":{}}}",
                        sum.total_samples,
                        (sum.total_elapsed_us as f64) / 1_000.0,
                        g.node_count,
                        g.committed_mutations,
                        g.skill_count
                    ),
                    false,
                )
            }
            "save" => {
                let path = match val.get("path").and_then(JsonVal::as_str) {
                    Some(p) if !p.trim().is_empty() => p,
                    _ => return (err_json("missing 'path'", "pass {\"op\":\"save\",\"path\":\"brain.mcrp\"}"), false),
                };
                let p = Path::new(path);
                match save_snapshot_atomic(self.backend.graph(), p) {
                    Ok(()) => {
                        let _ = self.schema.save_sidecar(p);
                        (format!("{{\"ok\":true,\"saved\":\"{}\"}}", json_escape(path)), false)
                    }
                    Err(e) => (err_json(&e, "check directory permissions and disk space"), false),
                }
            }
            "load" => {
                let path = match val.get("path").and_then(JsonVal::as_str) {
                    Some(p) if !p.trim().is_empty() => p,
                    _ => return (err_json("missing 'path'", "pass {\"op\":\"load\",\"path\":\"brain.mcrp\"}"), false),
                };
                let p = Path::new(path);
                match load_snapshot(p) {
                    Ok(g) => {
                        *self.backend.graph_mut() = *g;
                        self.schema = FeatureSchema::load_sidecar(p);
                        // Snapshots do not carry the opt-in control policy (M5/P22); a load
                        // resets it to a cold policy so no stale pending action survives.
                        self.policy.reset(0x5EED_0001);
                        (
                            format!(
                                "{{\"ok\":true,\"loaded\":\"{}\",\"tick\":{},\"nodes\":{},\"skills\":{}}}",
                                json_escape(path),
                                self.backend.graph().tick,
                                self.backend.graph().node_count,
                                self.backend.graph().skill_count
                            ),
                            false,
                        )
                    }
                    Err(e) => (err_json(&e, "verify snapshot path exists and checksum is valid"), false),
                }
            }
            "act" => {
                let x = match extract_x(&val, &self.schema) {
                    Ok(x) => x,
                    Err(e) => {
                        return (
                            err_json(
                                &e,
                                "pass at most D=8 finite numeric values in 'x' or a 'features' map",
                            ),
                            false,
                        )
                    }
                };
                let mut reward_applied = String::new();
                if let Some(rv) = val.get("reward") {
                    let r = match rv.as_f64() {
                        Some(v) if v.is_finite() => v,
                        _ => {
                            return (
                                err_json(
                                    "'reward' must be a finite number",
                                    "pass e.g. \"reward\":-1.0 or omit the field",
                                ),
                                false,
                            )
                        }
                    };
                    let done = matches!(val.get("done"), Some(JsonVal::Bool(true)));
                    let next_x = if done { None } else { Some(&x) };
                    match self.policy.observe(r, next_x) {
                        Some((target, err)) => {
                            reward_applied = format!(
                                "\"reward_applied\":{r:.6},\"td_target\":{target:.6},\"td_error\":{err:.6},"
                            );
                        }
                        None => {
                            return (
                                err_json(
                                    "no pending action to reward",
                                    "call {\"op\":\"act\",\"x\":[...]} before sending a reward",
                                ),
                                false,
                            )
                        }
                    }
                }
                let eps = match val.get("epsilon") {
                    Some(v) => match v.as_f64() {
                        Some(e) if e.is_finite() => e.clamp(0.0, 1.0),
                        _ => {
                            return (
                                err_json(
                                    "'epsilon' must be a number in [0, 1]",
                                    "pass e.g. \"epsilon\":0.1 or omit the field",
                                ),
                                false,
                            )
                        }
                    },
                    None => self.policy.epsilon,
                };
                let (a_idx, explored) = self.policy.act_with_epsilon(&x, eps);
                let q = self.policy.q_values(&x);
                let mut q_str = String::new();
                for (i, qi) in q.iter().enumerate() {
                    if i > 0 {
                        q_str.push(',');
                    }
                    q_str.push_str(&format!("{qi:.6}"));
                }
                (
                    format!(
                        "{{\"ok\":true,{reward_applied}\"action\":{:.6},\"action_index\":{a_idx},\"q\":[{q_str}],\"exploring\":{explored},\"epsilon\":{eps:.4},\"updates\":{}}}",
                        CONTROL_ACTIONS[a_idx.min(CONTROL_ACTION_COUNT - 1)],
                        self.policy.updates
                    ),
                    false,
                )
            }
            "reward" => {
                let r = match val.get("reward").and_then(JsonVal::as_f64) {
                    Some(v) if v.is_finite() => v,
                    _ => {
                        return (
                            err_json(
                                "missing or non-finite numeric 'reward'",
                                "pass {\"op\":\"reward\",\"reward\":-1.0}",
                            ),
                            false,
                        )
                    }
                };
                match self.policy.observe(r, None) {
                    Some((target, err)) => (
                        format!(
                            "{{\"ok\":true,\"reward_applied\":{r:.6},\"td_target\":{target:.6},\"td_error\":{err:.6},\"updates\":{}}}",
                            self.policy.updates
                        ),
                        false,
                    ),
                    None => (
                        err_json(
                            "no pending action to reward",
                            "call {\"op\":\"act\",\"x\":[...]} before sending a reward",
                        ),
                        false,
                    ),
                }
            }
            "reset_episode" => {
                self.backend.reset_episode();
                (
                    format!(
                        "{{\"ok\":true,\"reset_episode\":true,\"z_enabled\":{}}}",
                        self.backend.graph().z_enabled
                    ),
                    false,
                )
            }
            "reset" => {
                let seed = val
                    .get("seed")
                    .and_then(JsonVal::as_f64)
                    .map(|v| v as u64)
                    .unwrap_or(0x5EED_0001);
                if let Some(JsonVal::Bool(rec)) = val.get("recurrent") {
                    self.backend.graph_mut().z_enabled = *rec;
                }
                if let Some(hd) = val.get("head_dim").and_then(JsonVal::as_f64) {
                    self.backend.graph_mut().head_dim = (hd as usize).clamp(1, MAX_HEADS) as u8;
                }
                self.backend.reset(seed);
                self.policy.reset(seed);
                (
                    format!(
                        "{{\"ok\":true,\"reset\":true,\"seed\":{seed},\"z_enabled\":{},\"head_dim\":{}}}",
                        self.backend.graph().z_enabled,
                        self.backend.graph().head_dim
                    ),
                    false,
                )
            }
            "quit" => ("{\"ok\":true,\"bye\":true}".to_string(), true),
            other => (
                err_json(
                    &format!("unknown op '{other}'"),
                    "use predict, teach, teach_batch, bind, schema, inspect, train, save, load, reset, reset_episode, act, reward, or quit",
                ),
                false,
            ),
        }
    }
}

/// Run the line-delimited JSONL server loop over any `BufRead` / `Write` pair.
pub fn run_serve<R: BufRead, W: Write, B: ReasoningBackend>(
    session: &mut ServeSession<B>,
    mut reader: R,
    mut writer: W,
) -> io::Result<u64> {
    let mut line = String::new();
    let mut handled = 0u64;
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (reply, quit) = session.handle_line(trimmed);
        writeln!(writer, "{reply}")?;
        writer.flush()?;
        handled += 1;
        if quit {
            break;
        }
    }
    Ok(handled)
}
