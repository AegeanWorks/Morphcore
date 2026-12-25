//! Pure-`std` HTTP/1.1 split-brain bridge to OpenAI-compatible local LLM servers
//! (`llama-server`, Ollama `/v1/chat/completions`, LM Studio on `http://127.0.0.1:...`).
//! Zero external crates, strict socket timeout (10s), <= 16k-char payload cap with
//! static KV-cache prefix, chunked + Content-Length decoding, `MAX_LLM_STEPS = 2`,
//! grounded `[morphcore]` footer, and automatic fallback to offline zero-GPU mode.

use std::io::{self, BufRead, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use crate::backend::ReasoningBackend;
use crate::chat::ChatSession;
use crate::inspect::json_escape;
use crate::serve::parse_json;

const MAX_PAYLOAD_CHARS: usize = 16_000;
const MAX_HISTORY_MSGS: usize = 6;
const MAX_LLM_STEPS: usize = 2;
const SOCKET_TIMEOUT_SECS: u64 = 10;

const STATIC_SYSTEM_PROMPT: &str = "You are the natural-language voice box for MorphCore, an 18.8 KB L1-resident self-reshaping continual learning AI. \
NEVER invent predictions, uncertainty scores, or formulas yourself. \
When the user asks to predict, teach, bind feature names, inspect/explain, train, save, load, or reset, reply with a SINGLE line starting with `ACTION: ` followed by one command:\n\
- ACTION: bind <f0>, <f1> -> <target>\n\
- ACTION: teach [v0, v1, ...] -> <y>\n\
- ACTION: predict [v0, v1, ...]\n\
- ACTION: why\n\
- ACTION: explain\n\
- ACTION: train logic|math|code|all\n\
After receiving `[MORPHCORE_RESULT]`, explain the exact result concisely in plain English without altering any number.";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HttpEndpoint {
    pub host: String,
    pub port: u16,
    pub path: String,
}

/// Parse a local `http://host[:port][/path]` URL (rejects `https://` cleanly since
/// zero-dependency builds do not link a TLS crate).
pub fn parse_http_endpoint(url: &str) -> Result<HttpEndpoint, String> {
    let trimmed = url.trim();
    if trimmed.starts_with("https://") {
        return Err(
            "HTTPS endpoint is not supported.\nWhy: zero-dependency build uses std::net::TcpStream without a TLS crate.\nFix: point --llm at a local http://127.0.0.1:... llama-server or Ollama endpoint.".to_string(),
        );
    }
    let rest = trimmed.strip_prefix("http://").ok_or_else(|| {
        "Invalid --llm URL.\nWhy: URL must start with http://.\nFix: pass e.g. --llm http://127.0.0.1:8080".to_string()
    })?;
    let (authority, raw_path) = match rest.split_once('/') {
        Some((a, p)) => (a, format!("/{p}")),
        None => (rest, String::new()),
    };
    if authority.is_empty() {
        return Err("Empty host in --llm URL.\nWhy: missing host.\nFix: pass e.g. http://127.0.0.1:8080".to_string());
    }
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p_str)) => {
            let p = p_str.parse::<u16>().map_err(|_| {
                format!("Invalid port '{p_str}' in --llm URL.\nWhy: port must be 1..65535.\nFix: pass e.g. http://127.0.0.1:8080")
            })?;
            (h.to_string(), p)
        }
        None => (authority.to_string(), 80),
    };
    let path = if raw_path.is_empty() || raw_path == "/" {
        "/v1/chat/completions".to_string()
    } else if raw_path.ends_with("/v1") {
        format!("{raw_path}/chat/completions")
    } else {
        raw_path
    };
    Ok(HttpEndpoint { host, port, path })
}

/// Decode an HTTP/1.1 `Transfer-Encoding: chunked` body.
pub fn decode_chunked_body(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let crlf = raw[pos..]
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| "malformed chunked header".to_string())?;
        let size_line = core::str::from_utf8(&raw[pos..pos + crlf])
            .map_err(|_| "non-UTF8 chunk size".to_string())?;
        let hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(hex, 16)
            .map_err(|_| format!("invalid chunk size '{hex}'"))?;
        pos += crlf + 2;
        if chunk_len == 0 {
            break;
        }
        if pos + chunk_len > raw.len() {
            return Err("truncated chunked payload".to_string());
        }
        out.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len;
        if pos + 2 <= raw.len() && &raw[pos..pos + 2] == b"\r\n" {
            pos += 2;
        }
    }
    Ok(out)
}

/// Send a bounded `/v1/chat/completions` POST request over pure-`std` `TcpStream`.
pub fn post_chat_completion(
    endpoint: &HttpEndpoint,
    model: &str,
    messages: &[(&str, &str)],
    timeout: Duration,
) -> Result<String, String> {
    let mut body = String::with_capacity(1024);
    body.push_str(&format!(
        "{{\"model\":\"{}\",\"temperature\":0.2,\"max_tokens\":256,\"messages\":[",
        json_escape(model)
    ));
    for (i, (role, content)) in messages.iter().enumerate() {
        if i > 0 {
            body.push(',');
        }
        body.push_str(&format!(
            "{{\"role\":\"{}\",\"content\":\"{}\"}}",
            json_escape(role),
            json_escape(content)
        ));
    }
    body.push_str("]}");
    if body.len() > MAX_PAYLOAD_CHARS {
        return Err(format!(
            "LLM payload {} chars exceeds {} cap",
            body.len(),
            MAX_PAYLOAD_CHARS
        ));
    }

    let addr = format!("{}:{}", endpoint.host, endpoint.port)
        .to_socket_addrs()
        .map_err(|e| format!("DNS/address error: {e}"))?
        .next()
        .ok_or_else(|| "could not resolve endpoint address".to_string())?;
    let mut stream =
        TcpStream::connect_timeout(&addr, timeout).map_err(|e| format!("connect failed: {e}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let req = format!(
        "POST {} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        endpoint.path,
        endpoint.host,
        endpoint.port,
        body.len(),
        body
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("HTTP write failed: {e}"))?;
    stream
        .flush()
        .map_err(|e| format!("HTTP flush failed: {e}"))?;

    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| format!("HTTP read failed: {e}"))?;

    let header_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response (missing header separator)".to_string())?;
    let header_str = core::str::from_utf8(&raw[..header_end])
        .map_err(|_| "non-UTF8 HTTP headers".to_string())?;
    let status_line = header_str.lines().next().unwrap_or("");
    if !status_line.contains(" 200 ") && !status_line.ends_with(" 200") {
        return Err(format!("HTTP error status: {status_line}"));
    }

    let raw_body = &raw[header_end + 4..];
    let is_chunked = header_str
        .lines()
        .any(|l| l.to_ascii_lowercase().starts_with("transfer-encoding:") && l.to_ascii_lowercase().contains("chunked"));
    let decoded = if is_chunked {
        decode_chunked_body(raw_body)?
    } else {
        raw_body.to_vec()
    };
    let json_text =
        String::from_utf8(decoded).map_err(|_| "non-UTF8 JSON response body".to_string())?;

    let parsed = parse_json(&json_text)?;
    let content = parsed
        .get("choices")
        .and_then(|v| v.as_arr())
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|s| s.as_str())
        .ok_or_else(|| "missing choices[0].message.content in LLM JSON".to_string())?;
    Ok(content.trim().to_string())
}

/// Split-brain voice-box session: local LLM handles English while `ChatSession`
/// executes all real reasoning, learning, uncertainty, and self-reshaping.
pub struct LlmVoiceBox {
    pub endpoint: HttpEndpoint,
    pub model: String,
    pub timeout: Duration,
    history: Vec<(String, String)>,
}

impl LlmVoiceBox {
    pub fn new(endpoint: HttpEndpoint, model: String) -> Self {
        Self {
            endpoint,
            model,
            timeout: Duration::from_secs(SOCKET_TIMEOUT_SECS),
            history: Vec::new(),
        }
    }

    fn push_history(&mut self, role: &str, content: &str) {
        self.history.push((role.to_string(), content.to_string()));
        if self.history.len() > MAX_HISTORY_MSGS {
            let drop_n = self.history.len() - MAX_HISTORY_MSGS;
            self.history.drain(0..drop_n);
        }
    }

    /// Execute one split-brain turn with `MAX_LLM_STEPS = 2` and automatic offline fallback.
    pub fn chat_turn<B: ReasoningBackend>(
        &mut self,
        session: &mut ChatSession<B>,
        user_input: &str,
    ) -> (String, bool) {
        let trimmed = user_input.trim();
        let lower = trimmed.to_ascii_lowercase();
        if matches!(lower.as_str(), "quit" | "exit" | "bye" | "/quit" | "/exit") {
            return session.handle_message(trimmed);
        }

        let schema_ctx = format!(
            "Current MorphCore schema: features=[{}], target='{}', tick={}, nodes={}, mutations={}, skills={}.",
            session.schema.features.join(", "),
            session.schema.target,
            session.backend.graph().tick,
            session.backend.graph().node_count,
            session.backend.graph().committed_mutations,
            session.backend.graph().skill_count
        );

        let mut msgs: Vec<(&str, &str)> = Vec::with_capacity(self.history.len() + 3);
        msgs.push(("system", STATIC_SYSTEM_PROMPT));
        msgs.push(("system", &schema_ctx));
        for (r, c) in &self.history {
            msgs.push((r.as_str(), c.as_str()));
        }
        msgs.push(("user", trimmed));

        let step1 = match post_chat_completion(&self.endpoint, &self.model, &msgs, self.timeout) {
            Ok(s) => s,
            Err(e) => {
                // Graceful fallback to offline zero-GPU mode.
                let (offline_reply, quit) = session.handle_message(trimmed);
                return (
                    format!(
                        "[offline fallback: local LLM unreachable ({e})]\n{offline_reply}"
                    ),
                    quit,
                );
            }
        };

        // Check if the LLM emitted a grounded `ACTION: <cmd>` tool call (capped at MAX_LLM_STEPS=2).
        if let Some(action_cmd) = extract_action_line(&step1) {
            let (mc_reply, quit) = session.handle_message(action_cmd);
            if quit {
                return (mc_reply, true);
            }
            let tool_msg = format!("[MORPHCORE_RESULT]\n{mc_reply}");
            let mut msgs2: Vec<(&str, &str)> = Vec::with_capacity(msgs.len() + 2);
            msgs2.extend_from_slice(&msgs);
            msgs2.push(("assistant", &step1));
            msgs2.push(("user", &tool_msg));
            let _ = MAX_LLM_STEPS; // explicitly bounded to 2 LLM calls max

            let narrated = post_chat_completion(&self.endpoint, &self.model, &msgs2, self.timeout)
                .unwrap_or_else(|_| mc_reply.clone());
            self.push_history("user", trimmed);
            self.push_history("assistant", &narrated);
            // Always append grounded `[morphcore]` footer so numbers can never be misquoted.
            return (format!("{narrated}\n[morphcore] {mc_reply}"), false);
        }

        self.push_history("user", trimmed);
        self.push_history("assistant", &step1);
        (step1, false)
    }
}

fn extract_action_line(reply: &str) -> Option<&str> {
    for line in reply.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("ACTION:").or_else(|| t.strip_prefix("action:")) {
            let cmd = rest.trim();
            if !cmd.is_empty() {
                return Some(cmd);
            }
        }
    }
    None
}

/// Run an interactive or piped-stdin split-brain chat loop using `LlmVoiceBox`.
pub fn run_llm_chat_loop<R: BufRead, W: Write, B: ReasoningBackend>(
    session: &mut ChatSession<B>,
    voice: &mut LlmVoiceBox,
    mut reader: R,
    mut writer: W,
    show_prompt: bool,
) -> io::Result<u64> {
    if show_prompt {
        writeln!(
            writer,
            "MorphCore Split-Brain Chat (core={} B CPU-L1, voice=http://{}:{}{} model='{}'). Type 'quit' to exit.",
            core::mem::size_of::<crate::graph::Graph>(),
            voice.endpoint.host,
            voice.endpoint.port,
            voice.endpoint.path,
            voice.model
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
        let (reply, quit) = voice.chat_turn(session, trimmed);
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
