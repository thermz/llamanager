//! Minimal stand-in for `llama-server` used by the tests (D2/D3/D4 headless UI tests and core
//! chat tests): a real native executable that listens on `--host`/`--port` and answers:
//!
//! * `GET /health` – `200 {"status":"ok"}`;
//! * `GET /v1/models` – OpenAI-style list with the `--alias` model id (or `fake-model`);
//! * `POST /v1/chat/completions` – streaming SSE (HTTP chunked) or non-streaming JSON. The
//!   reply echoes the last user message and the sampling parameters it received.
//!
//! It ignores every other argument, so tests can also start it with an unparseable
//! `llama-server` invocation (e.g. no `-m`). Behavior can be tuned through environment
//! variables (inherited from the test process):
//!
//! * `FAKE_LLAMA_DELAY_MS` – delay between streamed tokens (default 0);
//! * `FAKE_LLAMA_TOKENS` – force the reply to contain exactly N tokens;
//! * `FAKE_LLAMA_TIMINGS` – `0` omits the final llama.cpp `timings` chunk (client-side
//!   estimated speed fallback), default includes timings;
//! * `FAKE_LLAMA_ECHO_PARAMS` – `0` disables echoing request params / system prompt;
//! * `FAKE_LLAMA_REASONING` – when non-empty, stream these words as `reasoning_content`
//!   deltas before the answer tokens (models with thinking output);
//! * `FAKE_LLAMA_ERROR` – when non-empty, chat completions fail with HTTP 500 and this message;
//! * `FAKE_LLAMA_REQUEST_LOG` – file path where each received request body is appended as a
//!   JSON line.
//!
//! It is a test fixture only (workspace member so `cargo test --workspace` builds it).

use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (host, port, alias) = parse_args(&args);
    let bind_host = if host == "localhost" { "127.0.0.1" } else { host.as_str() };
    let listener = match TcpListener::bind((bind_host, port)) {
        Ok(listener) => listener,
        Err(e) => {
            eprintln!("fake-llama-server: cannot bind {bind_host}:{port}: {e}");
            std::process::exit(1);
        }
    };
    for stream in listener.incoming().flatten() {
        let alias = alias.clone();
        std::thread::spawn(move || handle(stream, alias));
    }
}

/// Best-effort extraction of `--host`, `--port` and `--alias` / `-a` (`--flag value` and
/// `--flag=value`).
fn parse_args(args: &[String]) -> (String, u16, String) {
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 9931;
    let mut alias = "fake-model".to_string();
    let mut i = 0;
    while i < args.len() {
        let token = args[i].as_str();
        let (name, inline): (&str, Option<&str>) = match token.find('=') {
            Some(eq) if token.starts_with('-') => (&token[..eq], Some(&token[eq + 1..])),
            _ => (token, None),
        };
        let value = |i: &mut usize| -> Option<String> {
            if let Some(v) = inline {
                *i += 1;
                Some(v.to_string())
            } else if *i + 1 < args.len() {
                let v = args[*i + 1].clone();
                *i += 2;
                Some(v)
            } else {
                None
            }
        };
        let before = i;
        match name {
            "--host" => {
                if let Some(v) = value(&mut i) {
                    host = v;
                }
            }
            "--port" => {
                if let Some(v) = value(&mut i)
                    && let Ok(parsed) = v.parse::<u16>()
                {
                    port = parsed;
                }
            }
            "--alias" | "-a" => {
                if let Some(v) = value(&mut i) {
                    // llama.cpp accepts comma-separated aliases: advertise the first one.
                    let first = v.split(',').map(str::trim).find(|s| !s.is_empty());
                    if let Some(first) = first {
                        alias = first.to_string();
                    }
                }
            }
            _ => {}
        }
        if i == before {
            i += 1;
        }
    }
    (host, port, alias)
}

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_request(stream: &mut TcpStream) -> Option<HttpRequest> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 4096];
    let head_end = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > 64 * 1024 {
            return None;
        }
        let n = stream.read(&mut tmp).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let request_line = lines.next()?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let content_length = lines
        .filter_map(|l| l.split_once(':'))
        .find(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
        .and_then(|(_, value)| value.trim().parse::<usize>().ok())
        .unwrap_or(0);
    let mut body = buf[head_end + 4..].to_vec();
    while body.len() < content_length {
        let n = stream.read(&mut tmp).ok()?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_length);
    Some(HttpRequest { method, path, body })
}

fn handle(mut stream: TcpStream, alias: String) {
    let Some(request) = read_request(&mut stream) else {
        return;
    };
    let path = request.path.split('?').next().unwrap_or(&request.path);
    match (request.method.as_str(), path) {
        ("GET", "/health") => {
            respond_json(&mut stream, 200, r#"{"status":"ok"}"#);
        }
        ("GET", "/v1/models") => {
            let body = serde_json::json!({
                "object": "list",
                "models": [{"name": alias, "model": alias}],
                "data": [{"id": alias, "object": "model", "owned_by": "fake-llama-server", "aliases": [alias]}],
            })
            .to_string();
            respond_json(&mut stream, 200, &body);
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat(&mut stream, &request.body, &alias);
        }
        _ => {
            respond_json(&mut stream, 404, r#"{"error":{"message":"not found"}}"#);
        }
    }
    let _ = stream.flush();
}

fn respond_json(stream: &mut TcpStream, status: u16, body: &str) {
    let reason = match status {
        200 => "OK",
        404 => "Not Found",
        500 => "Internal Server Error",
        _ => "Error",
    };
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(response.as_bytes());
}

fn env_u64(key: &str) -> Option<u64> {
    std::env::var(key).ok().and_then(|v| v.trim().parse::<u64>().ok())
}

fn env_enabled(key: &str) -> bool {
    !matches!(std::env::var(key).as_deref(), Ok("0") | Ok("false") | Ok("off") | Ok("no"))
}

fn value_text(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn truncate(text: &str, max: usize) -> String {
    let mut out: String = text.chars().take(max).collect();
    if text.chars().count() > max {
        out.push('…');
    }
    out
}

/// Builds the deterministic reply tokens for a chat request: `Fake reply to: <user text>`
/// followed by the request parameters and system prompt echo (for end-to-end assertions).
fn reply_tokens(body: &serde_json::Value) -> Vec<String> {
    let messages = body.get("messages").and_then(|m| m.as_array());
    let last_user = messages
        .and_then(|list| {
            list.iter()
                .rev()
                .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
                .and_then(|m| m.get("content").and_then(|c| c.as_str()))
        })
        .unwrap_or("");
    let system = messages
        .and_then(|list| {
            list.iter()
                .find(|m| m.get("role").and_then(|r| r.as_str()) == Some("system"))
                .and_then(|m| m.get("content").and_then(|c| c.as_str()))
        })
        .unwrap_or("");
    let mut tokens: Vec<String> = vec!["Fake".into(), " reply".into(), " to:".into()];
    for word in last_user.split_whitespace() {
        tokens.push(format!(" {word}"));
    }
    if env_enabled("FAKE_LLAMA_ECHO_PARAMS") {
        let mut parts: Vec<String> = Vec::new();
        if let Some(model) = body.get("model").map(value_text) {
            parts.push(format!("model={model}"));
        }
        for key in ["temperature", "top_p", "top_k", "min_p", "repeat_penalty", "max_tokens"] {
            if let Some(value) = body.get(key) {
                parts.push(format!("{key}={}", value_text(value)));
            }
        }
        if !parts.is_empty() {
            tokens.push(format!(" [{}]", parts.join(" ")));
        }
        if !system.trim().is_empty() {
            tokens.push(format!(" [system={}]", truncate(system.trim(), 80)));
        }
    }
    if let Some(target) = env_u64("FAKE_LLAMA_TOKENS").map(|n| n.max(1) as usize) {
        if tokens.len() < target {
            let mut i = 0;
            while tokens.len() < target {
                tokens.push(format!(" tok{i}"));
                i += 1;
            }
        } else {
            tokens.truncate(target);
        }
    }
    tokens
}

/// Thinking/reasoning tokens for `FAKE_LLAMA_REASONING` (empty when unset): the words of the
/// variable, each prefixed with a space except the first.
fn reasoning_tokens() -> Vec<String> {
    let Ok(raw) = std::env::var("FAKE_LLAMA_REASONING") else {
        return Vec::new();
    };
    raw.split_whitespace()
        .enumerate()
        .map(|(i, word)| if i == 0 { word.to_string() } else { format!(" {word}") })
        .collect()
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn handle_chat(stream: &mut TcpStream, raw_body: &[u8], alias: &str) {
    let body_text = String::from_utf8_lossy(raw_body).into_owned();
    if let Ok(log_path) = std::env::var("FAKE_LLAMA_REQUEST_LOG") {
        if !log_path.trim().is_empty() {
            let one_line = body_text.replace(['\n', '\r'], " ");
            if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(log_path.trim()) {
                let _ = writeln!(file, "{one_line}");
            }
        }
    }
    let body: serde_json::Value = match serde_json::from_str(&body_text) {
        Ok(v) => v,
        Err(e) => {
            let message = serde_json::json!({"error": {"message": format!("invalid JSON request: {e}")}});
            respond_json(stream, 400, &message.to_string());
            return;
        }
    };
    if let Ok(message) = std::env::var("FAKE_LLAMA_ERROR") {
        if !message.trim().is_empty() {
            let body = serde_json::json!({"error": {"message": message, "type": "server_error"}});
            respond_json(stream, 500, &body.to_string());
            return;
        }
    }
    let model = body
        .get("model")
        .and_then(|m| m.as_str())
        .filter(|m| !m.is_empty())
        .unwrap_or(alias)
        .to_string();
    let tokens = reply_tokens(&body);
    let reasoning = reasoning_tokens();
    let delay_ms = env_u64("FAKE_LLAMA_DELAY_MS").unwrap_or(0);
    let include_timings = env_enabled("FAKE_LLAMA_TIMINGS");
    let completion_tokens = (tokens.len() + reasoning.len()) as u64;
    let predicted_ms = if delay_ms > 0 {
        (completion_tokens * delay_ms) as f64
    } else {
        (completion_tokens as f64 * 4.0).max(1.0)
    };
    let predicted_per_second = completion_tokens as f64 / (predicted_ms / 1000.0);
    let created = now_secs();
    let full_text: String = tokens.concat();
    let full_reasoning: String = reasoning.concat();
    let stream_mode = body.get("stream").and_then(|s| s.as_bool()).unwrap_or(false);

    if !stream_mode {
        let mut message = serde_json::json!({"role": "assistant", "content": full_text});
        if !full_reasoning.is_empty() {
            message["reasoning_content"] = serde_json::json!(full_reasoning);
        }
        let mut response = serde_json::json!({
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": completion_tokens, "total_tokens": completion_tokens + 10}
        });
        if include_timings {
            response["timings"] = serde_json::json!({
                "prompt_n": 10,
                "prompt_ms": 12.5,
                "prompt_per_second": 800.0,
                "predicted_n": completion_tokens,
                "predicted_ms": predicted_ms,
                "predicted_per_second": predicted_per_second
            });
        }
        respond_json(stream, 200, &response.to_string());
        return;
    }

    // ----- SSE streaming over HTTP chunked transfer encoding -----
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    if stream.write_all(head.as_bytes()).is_err() || stream.flush().is_err() {
        return;
    }
    let role = serde_json::json!({
        "id": "chatcmpl-fake", "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": null}, "finish_reason": null}]
    });
    if write_sse(stream, &format!("data: {role}\n\n")).is_err() {
        return;
    }
    let mut emitted = 0usize;
    for token in &reasoning {
        if emitted > 0 && delay_ms > 0 {
            std::thread::sleep(Duration::from_millis(delay_ms));
        }
        emitted += 1;
        let chunk = serde_json::json!({
            "id": "chatcmpl-fake", "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": {"reasoning_content": token}, "finish_reason": null}]
        });
        if write_sse(stream, &format!("data: {chunk}\n\n")).is_err() {
            return;
        }
    }
    for token in &tokens {
        if emitted > 0 && delay_ms > 0 {
            std::thread::sleep(Duration::from_millis(delay_ms));
        }
        emitted += 1;
        let chunk = serde_json::json!({
            "id": "chatcmpl-fake", "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": null}]
        });
        if write_sse(stream, &format!("data: {chunk}\n\n")).is_err() {
            return;
        }
    }
    let finish = serde_json::json!({
        "id": "chatcmpl-fake", "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
    });
    if write_sse(stream, &format!("data: {finish}\n\n")).is_err() {
        return;
    }
    if include_timings {
        let final_chunk = serde_json::json!({
            "id": "chatcmpl-fake", "object": "chat.completion.chunk", "created": created, "model": model,
            "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": completion_tokens, "total_tokens": completion_tokens + 10},
            "timings": {
                "prompt_n": 10,
                "prompt_ms": 12.5,
                "prompt_per_second": 800.0,
                "predicted_n": completion_tokens,
                "predicted_ms": predicted_ms,
                "predicted_per_second": predicted_per_second
            }
        });
        if write_sse(stream, &format!("data: {final_chunk}\n\n")).is_err() {
            return;
        }
    }
    let _ = write_sse(stream, "data: [DONE]\n\n");
    let _ = stream.write_all(b"0\r\n\r\n");
    let _ = stream.flush();
}

fn write_sse(stream: &mut TcpStream, payload: &str) -> std::io::Result<()> {
    stream.write_all(format!("{:x}\r\n{payload}\r\n", payload.len()).as_bytes())?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parses_host_port_and_alias_forms() {
        assert_eq!(
            parse_args(&args(&[
                "fake-llama-server", "-m", "x.gguf", "--host", "127.0.0.1", "--port", "18090", "--alias", "qwen-ui"
            ])),
            ("127.0.0.1".to_string(), 18090, "qwen-ui".to_string())
        );
        assert_eq!(
            parse_args(&args(&["fake-llama-server", "--port=18100", "--host=localhost", "-a", "a,b"])),
            ("localhost".to_string(), 18100, "a".to_string())
        );
        assert_eq!(parse_args(&args(&["fake-llama-server"])), ("127.0.0.1".to_string(), 9931, "fake-model".to_string()));
        assert_eq!(parse_args(&args(&["fake-llama-server", "--port"])), ("127.0.0.1".to_string(), 9931, "fake-model".to_string()));
        assert_eq!(parse_args(&args(&["fake-llama-server", "--port", "nope"])), ("127.0.0.1".to_string(), 9931, "fake-model".to_string()));
    }

    #[test]
    fn reply_tokens_echo_user_message_params_and_system_prompt() {
        let body = serde_json::json!({
            "model": "qwen-alias",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hello there"},
                {"role": "assistant", "content": "Hi"},
                {"role": "user", "content": "Count to two"}
            ],
            "temperature": 0.5,
            "top_k": 20,
            "max_tokens": 32
        });
        let tokens = reply_tokens(&body);
        let text = tokens.concat();
        assert_eq!(
            text,
            "Fake reply to: Count to two [model=qwen-alias temperature=0.5 top_k=20 max_tokens=32] [system=Be brief.]"
        );
        assert!(tokens.len() >= 6);
    }
}
