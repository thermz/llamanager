//! OpenAI-compatible chat client (SPEC §6.3, §7) — completely Slint-free.
//!
//! Contents:
//! * [`ChatParams`] – sampling/thinking parameters (`temperature`, `top_p`, `top_k`, `min_p`,
//!   `repeat_penalty`, MLX-specific `repetition_penalty`, `enable_thinking`, `thinking_budget`,
//!   `max_tokens`), initialized from profile options + adapter defaults;
//! * [`ChatRequest`] / [`build_request_body`] – request builder for `POST /v1/chat/completions`
//!   with `stream: true`;
//! * [`SseParser`] / [`parse_sse_data`] / [`ServerTimings`] – incremental Server-Sent-Events
//!   parser for the OpenAI / llama.cpp streaming format and llama.cpp `timings`;
//! * [`SpeedTracker`] – client-side decode-speed fallback (tokens received divided by the
//!   time between the first and the last token, excluding TTFT);
//! * [`stream_chat`] / [`ChatStream`] – minimal blocking HTTP/1.1 client (direct `TcpStream`,
//!   chunked transfer decoding) with a stop/abort handle;
//! * [`Conversation`] – in-memory conversation state (system prompt + messages + params).

use std::collections::BTreeMap;
use std::fmt;
use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{Map, Value};

use crate::adapter::{format_float, Adapter};
use crate::model::Profile;

/// Timeout for establishing the TCP connection to the local backend.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// Poll interval of blocking reads so cancellation is noticed even without a shutdown.
const READ_POLL: Duration = Duration::from_millis(100);
/// Timeout while waiting for the response headers after sending the request.
const HEAD_TIMEOUT: Duration = Duration::from_secs(60);
/// Maximum number of bytes kept from an error response body.
const MAX_ERROR_BODY: usize = 64 * 1024;

// ---------------------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------------------

/// The six chat parameters exposed in the sidebar (SPEC §6.3).
pub const PARAM_KEYS: [&str; 6] = [
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repeat_penalty",
    "max_tokens",
];

/// Human readable label of a chat parameter key.
pub fn param_label(key: &str) -> &'static str {
    match key {
        "temperature" => "Temperature",
        "top_p" => "Top-p",
        "top_k" => "Top-k",
        "min_p" => "Min-p",
        "repeat_penalty" => "Repeat penalty",
        "repetition_penalty" => "Repetition penalty",
        "enable_thinking" => "Thinking",
        "thinking_budget" => "Thinking budget",
        "max_tokens" => "Max tokens",
        _ => "Parameter",
    }
}

/// Sampling/thinking parameters sent with each chat request. `None` means "omit from the
/// request" (the server default applies). Overrides live only in the chat session.
///
/// `repeat_penalty` is llama.cpp's field; `repetition_penalty` is MLX-VLM's separate field,
/// kept independent so runtime capabilities and request names remain explicit.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ChatParams {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub min_p: Option<f64>,
    pub repeat_penalty: Option<f64>,
    pub repetition_penalty: Option<f64>,
    pub enable_thinking: Option<bool>,
    pub thinking_budget: Option<i64>,
    pub max_tokens: Option<i64>,
}

fn json_as_f64(v: &Value) -> Option<f64> {
    let f = v.as_f64()?;
    f.is_finite().then_some(f)
}

fn json_as_i64(v: &Value) -> Option<i64> {
    if let Some(i) = v.as_i64() {
        return Some(i);
    }
    let f = v.as_f64()?;
    (f.is_finite() && f.fract() == 0.0 && f >= i64::MIN as f64 && f < -(i64::MIN as f64))
        .then_some(f as i64)
}

fn parse_opt_f64(text: &str, min: f64, max: f64) -> Result<Option<f64>, String> {
    if text.is_empty() {
        return Ok(None);
    }
    let value: f64 = text.parse().map_err(|_| "must be a number".to_string())?;
    if !value.is_finite() {
        return Err("must be a finite number".to_string());
    }
    if value < min || value > max {
        return Err(format!("must be between {min} and {max}"));
    }
    Ok(Some(value))
}

fn parse_opt_i64(text: &str, min: i64, max: i64) -> Result<Option<i64>, String> {
    if text.is_empty() {
        return Ok(None);
    }
    let value: i64 = text.parse().map_err(|_| "must be an integer".to_string())?;
    if value < min || value > max {
        return Err(format!("must be an integer between {min} and {max}"));
    }
    Ok(Some(value))
}

impl ChatParams {
    /// Builds chat parameters from a profile's `options` map: a key present in the profile
    /// wins; otherwise the adapter's schema default is used when there is one
    /// (llama.cpp: temperature 0.80, top_p 0.95, top_k 40, min_p 0.05, repeat_penalty 1.0).
    /// `max_tokens` has no adapter default: it stays unset unless present in the profile.
    pub fn from_values(values: &BTreeMap<String, Value>, adapter: Option<&dyn Adapter>) -> Self {
        let schema = adapter.map(|a| a.option_schema()).unwrap_or(&[]);
        let supported: Vec<&str> = match adapter {
            Some(adapter) => adapter.supported_chat_params().to_vec(),
            None => PARAM_KEYS.to_vec(),
        };
        let is_supported = |key: &str| supported.contains(&key);
        let default_json = |key: &str| -> Option<Value> {
            schema
                .iter()
                .find(|o| o.key == key)
                .and_then(|o| o.default_json())
        };
        let float = |key: &str| -> Option<f64> {
            if !is_supported(key) {
                return None;
            }
            values
                .get(key)
                .and_then(json_as_f64)
                .or_else(|| default_json(key).and_then(|v| json_as_f64(&v)))
        };
        let int = |key: &str| -> Option<i64> {
            if !is_supported(key) {
                return None;
            }
            values
                .get(key)
                .and_then(json_as_i64)
                .or_else(|| default_json(key).and_then(|v| json_as_i64(&v)))
        };
        let boolean = |key: &str| -> Option<bool> {
            if !is_supported(key) {
                return None;
            }
            values
                .get(key)
                .and_then(Value::as_bool)
                .or_else(|| default_json(key).and_then(|v| v.as_bool()))
        };
        Self {
            temperature: float("temperature"),
            top_p: float("top_p"),
            top_k: int("top_k"),
            min_p: float("min_p"),
            repeat_penalty: float("repeat_penalty"),
            repetition_penalty: float("repetition_penalty"),
            enable_thinking: boolean("enable_thinking"),
            thinking_budget: int("thinking_budget"),
            max_tokens: if is_supported("max_tokens") {
                values.get("max_tokens").and_then(json_as_i64).filter(|v| *v > 0)
            } else {
                None
            },
        }
    }

    /// Convenience wrapper around [`ChatParams::from_values`] for a saved profile.
    pub fn from_profile(profile: &Profile, adapter: Option<&dyn Adapter>) -> Self {
        Self::from_values(&profile.options, adapter)
    }

    /// Parses and applies one parameter from the sidebar text field. An empty string clears
    /// the value (the parameter is omitted from the request). Out-of-range / unparsable
    /// values are rejected and leave the current value untouched.
    pub fn set_from_text(&mut self, key: &str, text: &str) -> Result<(), String> {
        let text = text.trim();
        match key {
            "temperature" => self.temperature = parse_opt_f64(text, 0.0, 5.0)?,
            "top_p" => self.top_p = parse_opt_f64(text, 0.0, 1.0)?,
            "top_k" => self.top_k = parse_opt_i64(text, 0, 1_000_000)?,
            "min_p" => self.min_p = parse_opt_f64(text, 0.0, 1.0)?,
            "repeat_penalty" => self.repeat_penalty = parse_opt_f64(text, 0.0, 10.0)?,
            "repetition_penalty" => self.repetition_penalty = parse_opt_f64(text, 0.0, 10.0)?,
            "thinking_budget" => self.thinking_budget = parse_opt_i64(text, 1, 1_000_000)?,
            "max_tokens" => self.max_tokens = parse_opt_i64(text, 1, 1_000_000)?,
            other => return Err(format!("unknown parameter \"{other}\"")),
        }
        Ok(())
    }

    /// Sets the boolean per-request thinking override.
    pub fn set_enable_thinking(&mut self, enabled: bool) {
        self.enable_thinking = Some(enabled);
    }

    /// Text shown in the sidebar field for one parameter (empty when unset).
    pub fn format_param(&self, key: &str) -> String {
        match key {
            "temperature" => self.temperature.map(format_float).unwrap_or_default(),
            "top_p" => self.top_p.map(format_float).unwrap_or_default(),
            "top_k" => self.top_k.map(|v| v.to_string()).unwrap_or_default(),
            "min_p" => self.min_p.map(format_float).unwrap_or_default(),
            "repeat_penalty" => self.repeat_penalty.map(format_float).unwrap_or_default(),
            "repetition_penalty" => self.repetition_penalty.map(format_float).unwrap_or_default(),
            "enable_thinking" => self.enable_thinking.map(|v| v.to_string()).unwrap_or_default(),
            "thinking_budget" => self.thinking_budget.map(|v| v.to_string()).unwrap_or_default(),
            "max_tokens" => self.max_tokens.map(|v| v.to_string()).unwrap_or_default(),
            _ => String::new(),
        }
    }

    /// Inserts the parameters that are set into a JSON object.
    pub fn insert_into(&self, map: &mut Map<String, Value>) {
        self.insert_into_supported(map, &PARAM_KEYS);
    }

    /// Inserts only the parameters present in `supported` (runtime capability declaration).
    pub fn insert_into_supported(&self, map: &mut Map<String, Value>, supported: &[&str]) {
        let allowed = |key: &str| supported.contains(&key);
        if allowed("temperature")
            && let Some(v) = self.temperature
        {
            map.insert("temperature".into(), Value::from(v));
        }
        if allowed("top_p")
            && let Some(v) = self.top_p
        {
            map.insert("top_p".into(), Value::from(v));
        }
        if allowed("top_k")
            && let Some(v) = self.top_k
        {
            map.insert("top_k".into(), Value::from(v));
        }
        if allowed("min_p")
            && let Some(v) = self.min_p
        {
            map.insert("min_p".into(), Value::from(v));
        }
        if allowed("repeat_penalty")
            && let Some(v) = self.repeat_penalty
        {
            map.insert("repeat_penalty".into(), Value::from(v));
        }
        if allowed("repetition_penalty")
            && let Some(v) = self.repetition_penalty
        {
            map.insert("repetition_penalty".into(), Value::from(v));
        }
        if allowed("enable_thinking")
            && let Some(v) = self.enable_thinking
        {
            map.insert("enable_thinking".into(), Value::Bool(v));
        }
        if allowed("thinking_budget")
            && let Some(v) = self.thinking_budget
        {
            map.insert("thinking_budget".into(), Value::from(v));
        }
        if allowed("max_tokens")
            && let Some(v) = self.max_tokens
        {
            map.insert("max_tokens".into(), Value::from(v));
        }
    }
}

// ---------------------------------------------------------------------------------------
// Request builder
// ---------------------------------------------------------------------------------------

/// One message of the OpenAI chat format.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ApiMessage {
    pub role: String,
    pub content: String,
}

impl ApiMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self { role: role.into(), content: content.into() }
    }
    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }
}

/// Builds the JSON body for `POST /v1/chat/completions` with `stream: true`.
///
/// Only parameters that are set are included. `model` is the profile alias or the first
/// model returned by `GET /v1/models` (resolved by the caller).
pub fn build_request_body(model: &str, messages: &[ApiMessage], params: &ChatParams) -> Value {
    let mut map = Map::new();
    map.insert("model".into(), Value::String(model.to_string()));
    map.insert(
        "messages".into(),
        serde_json::to_value(messages).unwrap_or_else(|_| Value::Array(Vec::new())),
    );
    map.insert("stream".into(), Value::Bool(true));
    params.insert_into(&mut map);
    Value::Object(map)
}

/// Everything needed to run one streaming chat completion.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatRequest {
    pub host: String,
    pub port: u16,
    /// Profile alias (`options.alias`) or Fermion `served_model_name`; when absent/empty the
    /// first model from `GET /v1/models` is used.
    pub alias: Option<String>,
    pub messages: Vec<ApiMessage>,
    pub params: ChatParams,
    /// Runtime-declared supported chat parameters (defaults to the llama.cpp six).
    pub supported_params: Vec<&'static str>,
}

impl ChatRequest {
    /// Request body using an explicitly resolved model name.
    pub fn build_body(&self, model: &str) -> Value {
        let mut map = Map::new();
        map.insert("model".into(), Value::String(model.to_string()));
        map.insert(
            "messages".into(),
            serde_json::to_value(&self.messages).unwrap_or_else(|_| Value::Array(Vec::new())),
        );
        map.insert("stream".into(), Value::Bool(true));
        self.params.insert_into_supported(&mut map, &self.supported_params);
        Value::Object(map)
    }
}

// ---------------------------------------------------------------------------------------
// /v1/models fallback
// ---------------------------------------------------------------------------------------

/// Extracts the first model id from a `/v1/models` response. Understands the OpenAI shape
/// (`data[].id`) and llama.cpp's extra `models[].name` / `models[].model` list.
pub fn first_model_id(json_text: &str) -> Option<String> {
    let value: Value = serde_json::from_str(json_text).ok()?;
    if let Some(items) = value.get("data").and_then(Value::as_array) {
        for item in items {
            if let Some(id) = item.get("id").and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
                return Some(id.to_string());
            }
        }
    }
    if let Some(items) = value.get("models").and_then(Value::as_array) {
        for item in items {
            for key in ["name", "model"] {
                if let Some(id) = item.get(key).and_then(Value::as_str).filter(|s| !s.trim().is_empty()) {
                    return Some(id.to_string());
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------------------

/// Errors of the chat client (all non-fatal: shown in the chat window).
#[derive(Debug, Clone, PartialEq)]
pub enum ChatError {
    /// Connection refused / reset / DNS failure.
    Connection(String),
    /// Non-200 HTTP response with the message extracted from the body when possible.
    Http { status: u16, message: String },
    /// Malformed response or server-reported error inside a stream.
    Protocol(String),
    /// The request was cancelled through the [`CancelHandle`].
    Aborted,
}

impl fmt::Display for ChatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ChatError::Connection(m) => write!(f, "{m}"),
            ChatError::Http { status, message } if message.is_empty() => {
                write!(f, "The server answered HTTP {status}.")
            }
            ChatError::Http { status, message } => write!(f, "HTTP {status}: {message}"),
            ChatError::Protocol(m) => write!(f, "{m}"),
            ChatError::Aborted => write!(f, "Generation stopped."),
        }
    }
}

impl std::error::Error for ChatError {}

fn io_connection_error(err: io::Error) -> ChatError {
    ChatError::Connection(format!("Connection error: {err}"))
}

// ---------------------------------------------------------------------------------------
// Cancellation
// ---------------------------------------------------------------------------------------

/// Shared stop handle: sets a flag and shuts the active socket down so a blocked read returns
/// immediately. Cheap to clone (used by the UI and the reader thread).
#[derive(Clone, Default)]
pub struct CancelHandle {
    flag: Arc<AtomicBool>,
    socket: Arc<Mutex<Option<TcpStream>>>,
}

impl CancelHandle {
    pub fn new() -> Self {
        Self::default()
    }

    /// Requests cancellation and wakes any blocked read by shutting the socket down.
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
        let socket = self
            .socket
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().and_then(|s| s.try_clone().ok()));
        if let Some(socket) = socket {
            let _ = socket.shutdown(Shutdown::Both);
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    /// Registers the socket of the current request so [`CancelHandle::cancel`] can wake it.
    fn attach(&self, stream: &TcpStream) {
        if let Ok(mut guard) = self.socket.lock() {
            *guard = stream.try_clone().ok();
        }
        if self.is_cancelled() {
            self.cancel();
        }
    }
}

// ---------------------------------------------------------------------------------------
// Server timings + SSE parsing
// ---------------------------------------------------------------------------------------

/// llama.cpp `timings` object (present in the final streaming chunk and in non-streaming
/// responses). `predicted_per_second` is the server-reported decode speed.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ServerTimings {
    pub predicted_n: Option<u64>,
    pub predicted_ms: Option<f64>,
    pub predicted_per_second: Option<f64>,
    pub prompt_ms: Option<f64>,
    pub prompt_per_second: Option<f64>,
}

impl ServerTimings {
    /// Parses a `timings` JSON object. Returns `None` when none of the known numeric fields
    /// is present.
    pub fn from_json(value: &Value) -> Option<Self> {
        let obj = value.as_object()?;
        let num = |key: &str| obj.get(key).and_then(Value::as_f64).filter(|v| v.is_finite());
        let timings = Self {
            predicted_n: obj
                .get("predicted_n")
                .and_then(|v| v.as_u64().or_else(|| v.as_f64().filter(|f| *f >= 0.0).map(|f| f as u64))),
            predicted_ms: num("predicted_ms"),
            predicted_per_second: num("predicted_per_second"),
            prompt_ms: num("prompt_ms"),
            prompt_per_second: num("prompt_per_second"),
        };
        let any = timings.predicted_n.is_some()
            || timings.predicted_ms.is_some()
            || timings.predicted_per_second.is_some()
            || timings.prompt_ms.is_some()
            || timings.prompt_per_second.is_some();
        any.then_some(timings)
    }

    /// Decode speed in tokens/second: `predicted_per_second` when present and positive,
    /// otherwise derived from `predicted_n / predicted_ms`.
    pub fn decode_speed(&self) -> Option<f64> {
        if let Some(tps) = self.predicted_per_second {
            if tps.is_finite() && tps > 0.0 {
                return Some(tps);
            }
        }
        match (self.predicted_n, self.predicted_ms) {
            (Some(n), Some(ms)) if n > 0 && ms > 0.0 && ms.is_finite() => {
                let tps = n as f64 / (ms / 1000.0);
                (tps.is_finite() && tps > 0.0).then_some(tps)
            }
            _ => None,
        }
    }
}

/// One decoded SSE `data:` payload.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SseChunk {
    /// Text delta (`choices[0].delta.content` or `choices[0].message.content`).
    pub content: Option<String>,
    /// Reasoning delta (`delta.reasoning_content`, llama.cpp `reasoning_format=deepseek`).
    pub reasoning: Option<String>,
    pub finish_reason: Option<String>,
    pub timings: Option<ServerTimings>,
    pub completion_tokens: Option<u64>,
    /// Error message carried inside the stream (`{"error": ...}` or a malformed chunk).
    pub error: Option<String>,
    /// `data: [DONE]`.
    pub done: bool,
}

fn truncate_text(text: &str, max: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max {
        return trimmed.to_string();
    }
    let mut out: String = trimmed.chars().take(max).collect();
    out.push('…');
    out
}

/// Parses one SSE `data:` payload (llama.cpp / OpenAI streaming chunk format).
pub fn parse_sse_data(data: &str) -> SseChunk {
    let mut chunk = SseChunk::default();
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return chunk;
    }
    if trimmed == "[DONE]" {
        chunk.done = true;
        return chunk;
    }
    let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
        chunk.error = Some(format!(
            "Invalid JSON in stream chunk: {}",
            truncate_text(trimmed, 120)
        ));
        return chunk;
    };
    if let Some(err) = value.get("error") {
        let message = err
            .get("message")
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| err.as_str().map(str::to_string))
            .unwrap_or_else(|| err.to_string());
        chunk.error = Some(message);
    }
    if let Some(choices) = value.get("choices").and_then(Value::as_array) {
        if let Some(choice) = choices.first() {
            if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                if !reason.is_empty() {
                    chunk.finish_reason = Some(reason.to_string());
                }
            }
            if let Some(delta) = choice.get("delta").or_else(|| choice.get("message")) {
                if let Some(content) = delta.get("content").and_then(Value::as_str) {
                    if !content.is_empty() {
                        chunk.content = Some(content.to_string());
                    }
                }
                if let Some(reasoning) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(Value::as_str)
                {
                    if !reasoning.is_empty() {
                        chunk.reasoning = Some(reasoning.to_string());
                    }
                }
            }
            if chunk.content.is_none() && chunk.reasoning.is_none() {
                if let Some(text) = choice.get("text").and_then(Value::as_str) {
                    if !text.is_empty() {
                        chunk.content = Some(text.to_string());
                    }
                }
            }
        }
    }
    if let Some(timings) = value.get("timings").and_then(ServerTimings::from_json) {
        chunk.timings = Some(timings);
    }
    if let Some(tokens) = value
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Value::as_u64)
    {
        chunk.completion_tokens = Some(tokens);
    }
    chunk
}

/// Incremental Server-Sent-Events parser: accepts arbitrary byte slices (lines may be split
/// across reads) and emits the `data` payload of each dispatched event (blank line or EOF).
#[derive(Debug, Default)]
pub struct SseParser {
    buf: Vec<u8>,
    data_lines: Vec<String>,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds raw bytes from the HTTP body; returns the payloads of the events completed by
    /// this chunk.
    pub fn feed(&mut self, bytes: &[u8]) -> Vec<String> {
        self.buf.extend_from_slice(bytes);
        let mut out = Vec::new();
        while let Some(pos) = self.buf.iter().position(|b| *b == b'\n') {
            let mut line: Vec<u8> = self.buf.drain(..=pos).collect();
            line.pop(); // '\n'
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            let line = String::from_utf8_lossy(&line).into_owned();
            self.process_line(&line, &mut out);
        }
        out
    }

    /// Flushes a trailing line without newline and any pending event at end of stream.
    pub fn finish(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        if !self.buf.is_empty() {
            let bytes = std::mem::take(&mut self.buf);
            let text = String::from_utf8_lossy(&bytes);
            let line = text.trim_end_matches('\r').to_string();
            self.process_line(&line, &mut out);
        }
        self.dispatch(&mut out);
        out
    }

    fn process_line(&mut self, line: &str, out: &mut Vec<String>) {
        if line.is_empty() {
            self.dispatch(out);
            return;
        }
        if line.starts_with(':') {
            return; // comment / keep-alive
        }
        let (field, value) = match line.find(':') {
            Some(i) => (&line[..i], &line[i + 1..]),
            None => (line, ""),
        };
        let value = value.strip_prefix(' ').unwrap_or(value);
        if field == "data" {
            self.data_lines.push(value.to_string());
        }
    }

    fn dispatch(&mut self, out: &mut Vec<String>) {
        if self.data_lines.is_empty() {
            return;
        }
        let data = self.data_lines.join("\n");
        self.data_lines.clear();
        out.push(data);
    }
}

// ---------------------------------------------------------------------------------------
// Decode speed
// ---------------------------------------------------------------------------------------

/// Where the displayed decode speed comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeedSource {
    /// `timings.predicted_per_second` (or derived from `predicted_n`/`predicted_ms`) provided
    /// by the backend.
    Server,
    /// Estimated client-side from the stream (tokens received / decode time).
    Estimated,
}

/// Client-side speed estimate: tokens received divided by the time between the first and
/// the last token (TTFT excluded).
#[derive(Debug, Clone, PartialEq)]
pub struct EstimatedSpeed {
    pub tokens_per_second: f64,
    pub tokens: u64,
    pub decode_ms: f64,
}

/// Records token arrival instants and computes the client-side decode-speed fallback.
#[derive(Debug, Clone)]
pub struct SpeedTracker {
    started: Instant,
    first: Option<Instant>,
    last: Option<Instant>,
    deltas: u64,
}

impl SpeedTracker {
    /// `started` is the timestamp of the request (used for TTFT).
    pub fn new(started: Instant) -> Self {
        Self { started, first: None, last: None, deltas: 0 }
    }

    /// Records one non-empty text delta arriving at `at`.
    pub fn on_token(&mut self, at: Instant) {
        if self.first.is_none() {
            self.first = Some(at);
        }
        self.last = Some(at);
        self.deltas += 1;
    }

    /// Number of non-empty text deltas received.
    pub fn deltas(&self) -> u64 {
        self.deltas
    }

    pub fn first_token_at(&self) -> Option<Instant> {
        self.first
    }

    pub fn last_token_at(&self) -> Option<Instant> {
        self.last
    }

    /// Time from the request start to the first token, in milliseconds.
    pub fn ttft_ms(&self) -> Option<f64> {
        let first = self.first?;
        Some(first.saturating_duration_since(self.started).as_secs_f64() * 1000.0)
    }

    /// Estimated decode speed. Requires at least two token events and a positive decode
    /// window (first token → last token); otherwise `None`.
    pub fn estimate(&self) -> Option<EstimatedSpeed> {
        let (first, last) = (self.first?, self.last?);
        if self.deltas < 2 {
            return None;
        }
        let decode = last.saturating_duration_since(first);
        if decode.is_zero() {
            return None;
        }
        let decode_ms = decode.as_secs_f64() * 1000.0;
        let tps = self.deltas as f64 / (decode_ms / 1000.0);
        if !tps.is_finite() || tps <= 0.0 {
            return None;
        }
        Some(EstimatedSpeed { tokens_per_second: tps, tokens: self.deltas, decode_ms })
    }
}

/// Statistics of one assistant response (decode speed, TTFT, token count, finish reason).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ResponseStats {
    pub speed_tps: Option<f64>,
    pub speed_source: Option<SpeedSource>,
    pub tokens: Option<u64>,
    pub decode_ms: Option<f64>,
    /// Time to first token in milliseconds: server `prompt_ms` when available, otherwise the
    /// client-measured delay from request start to the first streamed token.
    pub ttft_ms: Option<f64>,
    pub finish_reason: Option<String>,
    /// True when the user stopped the generation.
    pub cancelled: bool,
}

impl ResponseStats {
    pub fn cancelled() -> Self {
        Self { cancelled: true, ..Self::default() }
    }
}

fn build_stats(
    tracker: &SpeedTracker,
    timings: Option<&ServerTimings>,
    completion_tokens: Option<u64>,
    finish_reason: Option<String>,
    cancelled: bool,
) -> ResponseStats {
    let mut stats = ResponseStats { finish_reason, cancelled, ..ResponseStats::default() };
    if let Some(timings) = timings {
        if let Some(tps) = timings.decode_speed() {
            stats.speed_tps = Some(tps);
            stats.speed_source = Some(SpeedSource::Server);
        }
        stats.tokens = timings.predicted_n.or(completion_tokens).or(match tracker.deltas() {
            0 => None,
            n => Some(n),
        });
        stats.decode_ms = timings.predicted_ms;
        stats.ttft_ms = timings.prompt_ms.or_else(|| tracker.ttft_ms());
        return stats;
    }
    stats.tokens = completion_tokens.or(match tracker.deltas() {
        0 => None,
        n => Some(n),
    });
    if let Some(estimate) = tracker.estimate() {
        stats.speed_tps = Some(estimate.tokens_per_second);
        stats.speed_source = Some(SpeedSource::Estimated);
        stats.decode_ms = Some(estimate.decode_ms);
    }
    stats.ttft_ms = tracker.ttft_ms();
    stats
}

// ---------------------------------------------------------------------------------------
// Minimal HTTP client (POST + streaming body, chunked transfer decoding)
// ---------------------------------------------------------------------------------------

fn host_header(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

fn connect(host: &str, port: u16, timeout: Duration) -> Result<TcpStream, ChatError> {
    let addrs: Vec<_> = (host, port)
        .to_socket_addrs()
        .map_err(|e| ChatError::Connection(format!("Cannot resolve {host}:{port}: {e}")))?
        .collect();
    if addrs.is_empty() {
        return Err(ChatError::Connection(format!("Cannot resolve {host}:{port}")));
    }
    let mut last_err = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(stream) => {
                let _ = stream.set_nodelay(true);
                return Ok(stream);
            }
            Err(e) => last_err = Some(e),
        }
    }
    let reason = last_err.map(|e| e.to_string()).unwrap_or_else(|| "no address".to_string());
    Err(ChatError::Connection(format!("Cannot connect to {host}:{port}: {reason}")))
}

#[allow(clippy::too_many_arguments)]
fn write_request(
    stream: &mut TcpStream,
    host: &str,
    port: u16,
    method: &str,
    path: &str,
    accept: &str,
    content_type: Option<&str>,
    body: &[u8],
) -> Result<(), ChatError> {
    stream.set_write_timeout(Some(Duration::from_secs(10))).map_err(io_connection_error)?;
    let mut request = format!(
        "{method} {path} HTTP/1.1\r\nHost: {}\r\nUser-Agent: llamanager\r\nAccept: {accept}\r\nConnection: close\r\n",
        host_header(host, port)
    );
    if let Some(ct) = content_type {
        request.push_str(&format!("Content-Type: {ct}\r\nContent-Length: {}\r\n", body.len()));
    }
    request.push_str("\r\n");
    stream.write_all(request.as_bytes()).map_err(io_connection_error)?;
    if !body.is_empty() {
        stream.write_all(body).map_err(io_connection_error)?;
    }
    stream.flush().map_err(io_connection_error)
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[derive(Debug, Clone)]
struct ResponseHead {
    status: u16,
    headers: Vec<(String, String)>,
    leftover: Vec<u8>,
}

impl ResponseHead {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

fn parse_head(text: &str, leftover: Vec<u8>) -> Result<ResponseHead, ChatError> {
    let mut lines = text.split('\n').map(|l| l.trim_end_matches('\r'));
    let status_line = lines.next().unwrap_or("");
    let mut parts = status_line.split_whitespace();
    let version = parts.next().unwrap_or("");
    if !version.starts_with("HTTP/") {
        return Err(ChatError::Protocol(format!("Invalid HTTP response: {status_line:?}")));
    }
    let status = parts
        .next()
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| ChatError::Protocol(format!("Invalid HTTP status line: {status_line:?}")))?;
    let mut headers = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        if let Some((name, value)) = line.split_once(':') {
            headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
        }
    }
    Ok(ResponseHead { status, headers, leftover })
}

fn read_head(stream: &mut TcpStream, cancel: &CancelHandle) -> Result<ResponseHead, ChatError> {
    stream.set_read_timeout(Some(READ_POLL)).map_err(io_connection_error)?;
    let started = Instant::now();
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 4096];
    loop {
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..pos]).into_owned();
            let leftover = buf[pos + 4..].to_vec();
            return parse_head(&head, leftover);
        }
        if cancel.is_cancelled() {
            return Err(ChatError::Aborted);
        }
        if started.elapsed() > HEAD_TIMEOUT {
            return Err(ChatError::Protocol("Timed out waiting for the HTTP response headers.".into()));
        }
        if buf.len() > 64 * 1024 {
            return Err(ChatError::Protocol("HTTP response headers too large.".into()));
        }
        match stream.read(&mut tmp) {
            Ok(0) => {
                if cancel.is_cancelled() {
                    return Err(ChatError::Aborted);
                }
                return Err(ChatError::Protocol(
                    "The connection closed before the HTTP response headers.".into(),
                ));
            }
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted) => {
                continue;
            }
            Err(e) => {
                if cancel.is_cancelled() {
                    return Err(ChatError::Aborted);
                }
                return Err(io_connection_error(e));
            }
        }
    }
}

/// Streaming decoder of the HTTP chunked transfer encoding.
#[derive(Debug)]
pub struct ChunkedDecoder {
    buf: Vec<u8>,
    state: ChunkState,
    done: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChunkState {
    Size,
    Data(usize),
    DataCrlf,
    Trailer,
}

impl Default for ChunkedDecoder {
    fn default() -> Self {
        Self { buf: Vec::new(), state: ChunkState::Size, done: false }
    }
}

impl ChunkedDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    fn line_end(&self) -> Option<usize> {
        self.buf.windows(2).position(|w| w == b"\r\n")
    }

    /// Feeds raw encoded bytes; decoded payload bytes are appended to `out`.
    pub fn feed(&mut self, data: &[u8], out: &mut Vec<u8>) {
        if self.done {
            return;
        }
        self.buf.extend_from_slice(data);
        loop {
            match self.state {
                ChunkState::Size => {
                    let Some(pos) = self.line_end() else {
                        // A chunk-size line longer than this cannot be valid.
                        if self.buf.len() > 4096 {
                            self.done = true;
                        }
                        break;
                    };
                    let line = String::from_utf8_lossy(&self.buf[..pos]).into_owned();
                    self.buf.drain(..pos + 2);
                    let size_text = line.split(';').next().unwrap_or("").trim();
                    match usize::from_str_radix(size_text, 16) {
                        Ok(0) => self.state = ChunkState::Trailer,
                        Ok(size) => self.state = ChunkState::Data(size),
                        Err(_) => {
                            self.done = true;
                            break;
                        }
                    }
                }
                ChunkState::Data(remaining) => {
                    if self.buf.is_empty() {
                        break;
                    }
                    let take = remaining.min(self.buf.len());
                    out.extend(self.buf.drain(..take));
                    let left = remaining - take;
                    self.state = if left == 0 { ChunkState::DataCrlf } else { ChunkState::Data(left) };
                }
                ChunkState::DataCrlf => {
                    if self.buf.len() < 2 {
                        break;
                    }
                    if self.buf.starts_with(b"\r\n") {
                        self.buf.drain(..2);
                    } else {
                        self.buf.drain(..1);
                    }
                    self.state = ChunkState::Size;
                }
                ChunkState::Trailer => {
                    let Some(pos) = self.line_end() else {
                        if self.buf.len() > 4096 {
                            self.done = true;
                        }
                        break;
                    };
                    self.buf.drain(..pos + 2);
                    if pos == 0 {
                        self.done = true;
                        break;
                    }
                }
            }
        }
    }
}

enum BodyKind {
    Identity { remaining: Option<u64> },
    Chunked(ChunkedDecoder),
}

/// Decodes an HTTP response body (chunked or identity/content-length/close-delimited).
struct BodyReader {
    kind: BodyKind,
    raw: Vec<u8>,
    decoded: Vec<u8>,
    finished: bool,
}

impl BodyReader {
    fn new(head: &ResponseHead) -> Self {
        let chunked = head
            .header("transfer-encoding")
            .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
        let kind = if chunked {
            BodyKind::Chunked(ChunkedDecoder::new())
        } else {
            let length = head.header("content-length").and_then(|v| v.trim().parse::<u64>().ok());
            BodyKind::Identity { remaining: length }
        };
        Self { kind, raw: head.leftover.clone(), decoded: Vec::new(), finished: false }
    }

    fn decode(&mut self, data: &[u8]) {
        match &mut self.kind {
            BodyKind::Identity { remaining } => match remaining {
                Some(left) => {
                    let take = (*left as usize).min(data.len());
                    self.decoded.extend_from_slice(&data[..take]);
                    *left -= take as u64;
                    if *left == 0 {
                        self.finished = true;
                    }
                }
                None => self.decoded.extend_from_slice(data),
            },
            BodyKind::Chunked(decoder) => {
                decoder.feed(data, &mut self.decoded);
                if decoder.is_done() {
                    self.finished = true;
                }
            }
        }
    }

    /// Returns the next decoded body chunk, or `None` at end of body. Cancellation is checked
    /// between reads (reads themselves use a short poll timeout).
    fn next_chunk(
        &mut self,
        stream: &mut TcpStream,
        cancel: &CancelHandle,
    ) -> Result<Option<Vec<u8>>, ChatError> {
        let mut tmp = [0u8; 8192];
        loop {
            if !self.decoded.is_empty() {
                return Ok(Some(std::mem::take(&mut self.decoded)));
            }
            if self.finished {
                return Ok(None);
            }
            if cancel.is_cancelled() {
                return Err(ChatError::Aborted);
            }
            if !self.raw.is_empty() {
                let raw = std::mem::take(&mut self.raw);
                self.decode(&raw);
                continue;
            }
            match stream.read(&mut tmp) {
                Ok(0) => {
                    self.finished = true;
                }
                Ok(n) => self.decode(&tmp[..n]),
                Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted) => {
                    continue;
                }
                Err(e) => {
                    if cancel.is_cancelled() {
                        return Err(ChatError::Aborted);
                    }
                    return Err(io_connection_error(e));
                }
            }
        }
    }
}

fn read_body_bounded(
    stream: &mut TcpStream,
    head: &ResponseHead,
    cancel: &CancelHandle,
    limit: usize,
) -> Result<Vec<u8>, ChatError> {
    let mut reader = BodyReader::new(head);
    let mut body = Vec::new();
    while let Some(chunk) = reader.next_chunk(stream, cancel)? {
        let take = limit.saturating_sub(body.len()).min(chunk.len());
        body.extend_from_slice(&chunk[..take]);
        if body.len() >= limit {
            break;
        }
    }
    Ok(body)
}

/// Extracts a readable message from an error response body (OpenAI `{"error":{"message":..}}`
/// or a truncated raw body).
fn http_error_message(body: &[u8]) -> String {
    let text = String::from_utf8_lossy(body);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        if let Some(err) = value.get("error") {
            if let Some(message) = err.get("message").and_then(Value::as_str) {
                return truncate_text(message, 400);
            }
            if let Some(message) = err.as_str() {
                return truncate_text(message, 400);
            }
        }
    }
    truncate_text(trimmed, 400)
}

/// Resolves the `model` field of the request: the profile alias when present, otherwise the
/// first model id returned by `GET /v1/models` (SPEC §6.3).
pub fn resolve_model(
    host: &str,
    port: u16,
    alias: Option<&str>,
    cancel: &CancelHandle,
) -> Result<String, ChatError> {
    if let Some(alias) = alias.map(str::trim).filter(|a| !a.is_empty()) {
        return Ok(alias.to_string());
    }
    if cancel.is_cancelled() {
        return Err(ChatError::Aborted);
    }
    let mut stream = connect(host, port, CONNECT_TIMEOUT)?;
    cancel.attach(&stream);
    write_request(&mut stream, host, port, "GET", "/v1/models", "application/json", None, b"")?;
    let head = read_head(&mut stream, cancel)?;
    let body = read_body_bounded(&mut stream, &head, cancel, MAX_ERROR_BODY * 4)?;
    if head.status != 200 {
        return Err(ChatError::Http { status: head.status, message: http_error_message(&body) });
    }
    let text = String::from_utf8_lossy(&body);
    first_model_id(&text)
        .ok_or_else(|| ChatError::Protocol("GET /v1/models returned no model id.".to_string()))
}

// ---------------------------------------------------------------------------------------
// Streaming chat
// ---------------------------------------------------------------------------------------

/// Events emitted by a running chat completion.
#[derive(Debug, Clone, PartialEq)]
pub enum ChatEvent {
    /// A non-empty answer text delta (`choices[0].delta.content`).
    Delta { text: String },
    /// A non-empty model thinking/reasoning delta (`reasoning_content` / `reasoning`), kept
    /// separate from the answer text.
    ThinkingDelta { text: String },
    /// Terminal event: the response finished (normally or because it was cancelled).
    Done { stats: ResponseStats },
    /// Terminal event: non-fatal error (connection, HTTP status, protocol, server error).
    Error { message: String },
}

/// Runs a streaming chat completion on the calling thread. Answer deltas are reported through
/// `on_event` as [`ChatEvent::Delta`] and reasoning deltas as [`ChatEvent::ThinkingDelta`];
/// the final [`ResponseStats`] is returned. Cancellation through `cancel` returns `Ok(stats)`
/// with `stats.cancelled == true`.
pub fn stream_chat(
    request: &ChatRequest,
    cancel: &CancelHandle,
    on_event: &mut dyn FnMut(ChatEvent),
) -> Result<ResponseStats, ChatError> {
    let started = Instant::now();
    if cancel.is_cancelled() {
        return Err(ChatError::Aborted);
    }
    let model = resolve_model(&request.host, request.port, request.alias.as_deref(), cancel)?;
    if cancel.is_cancelled() {
        return Err(ChatError::Aborted);
    }
    let body = request.build_body(&model);
    let body_bytes = serde_json::to_vec(&body)
        .map_err(|e| ChatError::Protocol(format!("Cannot serialize request: {e}")))?;
    let mut stream = connect(&request.host, request.port, CONNECT_TIMEOUT)?;
    cancel.attach(&stream);
    if cancel.is_cancelled() {
        return Err(ChatError::Aborted);
    }
    write_request(
        &mut stream,
        &request.host,
        request.port,
        "POST",
        "/v1/chat/completions",
        "text/event-stream",
        Some("application/json"),
        &body_bytes,
    )?;
    let head = read_head(&mut stream, cancel)?;
    if head.status != 200 {
        let body = read_body_bounded(&mut stream, &head, cancel, MAX_ERROR_BODY).unwrap_or_default();
        return Err(ChatError::Http { status: head.status, message: http_error_message(&body) });
    }

    let mut reader = BodyReader::new(&head);
    let mut parser = SseParser::new();
    let mut tracker = SpeedTracker::new(started);
    let mut timings: Option<ServerTimings> = None;
    let mut completion_tokens: Option<u64> = None;
    let mut finish_reason: Option<String> = None;
    let mut saw_done = false;
    let mut cancelled = false;

    'outer: loop {
        if cancel.is_cancelled() {
            cancelled = true;
            break;
        }
        let bytes = match reader.next_chunk(&mut stream, cancel) {
            Ok(Some(bytes)) => bytes,
            Ok(None) => {
                for data in parser.finish() {
                    if process_sse_payload(
                        &data,
                        &mut tracker,
                        &mut timings,
                        &mut completion_tokens,
                        &mut finish_reason,
                        &mut saw_done,
                        on_event,
                    )
                    .is_err()
                    {
                        break 'outer;
                    }
                    if saw_done {
                        break 'outer;
                    }
                }
                break;
            }
            Err(ChatError::Aborted) => {
                cancelled = true;
                break;
            }
            Err(e) => return Err(e),
        };
        for data in parser.feed(&bytes) {
            if cancel.is_cancelled() {
                cancelled = true;
                break 'outer;
            }
            process_sse_payload(
                &data,
                &mut tracker,
                &mut timings,
                &mut completion_tokens,
                &mut finish_reason,
                &mut saw_done,
                on_event,
            )?;
            if saw_done {
                break 'outer;
            }
        }
    }
    if cancel.is_cancelled() {
        cancelled = true;
    }
    Ok(build_stats(&tracker, timings.as_ref(), completion_tokens, finish_reason, cancelled))
}

#[allow(clippy::too_many_arguments)]
fn process_sse_payload(
    data: &str,
    tracker: &mut SpeedTracker,
    timings: &mut Option<ServerTimings>,
    completion_tokens: &mut Option<u64>,
    finish_reason: &mut Option<String>,
    saw_done: &mut bool,
    on_event: &mut dyn FnMut(ChatEvent),
) -> Result<(), ChatError> {
    let chunk = parse_sse_data(data);
    if chunk.done {
        *saw_done = true;
        return Ok(());
    }
    if let Some(message) = chunk.error {
        return Err(ChatError::Protocol(message));
    }
    if chunk.timings.is_some() {
        *timings = chunk.timings;
    }
    if chunk.completion_tokens.is_some() {
        *completion_tokens = chunk.completion_tokens;
    }
    if chunk.finish_reason.is_some() {
        *finish_reason = chunk.finish_reason;
    }
    // Reasoning and answer deltas are reported separately: a model that emits thinking never
    // has that text mixed into the answer. Both count as generated tokens for speed/TTFT.
    if let Some(text) = chunk.reasoning {
        if !text.is_empty() {
            tracker.on_token(Instant::now());
            on_event(ChatEvent::ThinkingDelta { text });
        }
    }
    if let Some(text) = chunk.content {
        if !text.is_empty() {
            tracker.on_token(Instant::now());
            on_event(ChatEvent::Delta { text });
        }
    }
    Ok(())
}

/// Handle of a streaming chat completion running on a background thread.
pub struct ChatStream {
    events: Receiver<ChatEvent>,
    cancel: CancelHandle,
}

impl ChatStream {
    /// Spawns the reader thread. Events arrive through [`ChatStream::try_recv`] /
    /// [`ChatStream::recv_timeout`]; the stream always ends with exactly one `Done` or
    /// `Error` event unless the receiver is dropped.
    pub fn spawn(request: ChatRequest) -> Self {
        let (tx, rx) = mpsc::channel();
        let cancel = CancelHandle::new();
        let thread_cancel = cancel.clone();
        let _ = std::thread::Builder::new()
            .name("llamanager-chat".into())
            .spawn(move || {
                let mut forward = |event: ChatEvent| {
                    let _ = tx.send(event);
                };
                match stream_chat(&request, &thread_cancel, &mut forward) {
                    Ok(stats) => {
                        let _ = tx.send(ChatEvent::Done { stats });
                    }
                    Err(ChatError::Aborted) => {
                        let _ = tx.send(ChatEvent::Done { stats: ResponseStats::cancelled() });
                    }
                    Err(e) => {
                        let _ = tx.send(ChatEvent::Error { message: e.to_string() });
                    }
                }
            });
        Self { events: rx, cancel }
    }

    /// Stops generation: the socket is shut down and the reader thread reports `Done` with
    /// `cancelled == true` (and the partial statistics).
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    pub fn try_recv(&self) -> Result<ChatEvent, TryRecvError> {
        self.events.try_recv()
    }

    pub fn recv_timeout(&self, timeout: Duration) -> Result<ChatEvent, RecvTimeoutError> {
        self.events.recv_timeout(timeout)
    }
}

// ---------------------------------------------------------------------------------------
// Conversation state (in memory only)
// ---------------------------------------------------------------------------------------

/// Author of a chat message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }
}

/// One message of the ephemeral conversation.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatMessage {
    pub role: Role,
    /// Answer text (`content` deltas); never includes model thinking.
    pub content: String,
    /// Model thinking/reasoning text (`reasoning_content` / `reasoning` deltas), stored
    /// separately from the answer. Empty for user messages and models without thinking.
    pub thinking: String,
    pub stats: Option<ResponseStats>,
    pub error: Option<String>,
    pub streaming: bool,
}

/// In-memory conversation: system prompt, params and messages. Nothing is persisted.
#[derive(Debug, Clone, PartialEq)]
pub struct Conversation {
    pub system_prompt: String,
    pub params: ChatParams,
    pub messages: Vec<ChatMessage>,
    streaming: bool,
}

impl Conversation {
    pub fn new(system_prompt: impl Into<String>, params: ChatParams) -> Self {
        Self {
            system_prompt: system_prompt.into(),
            params,
            messages: Vec::new(),
            streaming: false,
        }
    }

    /// Replaces the editable system prompt (session only; the library is never modified).
    pub fn set_system_prompt(&mut self, text: impl Into<String>) {
        self.system_prompt = text.into();
    }

    /// Clears the conversation (New chat). Keeps the current system prompt and parameters.
    pub fn new_chat(&mut self) {
        self.messages.clear();
        self.streaming = false;
    }

    pub fn is_streaming(&self) -> bool {
        self.streaming
    }

    /// Ready-to-send messages built from the editable system prompt, the completed history
    /// and `user_text`. A new turn is rejected while another response is streaming or when
    /// the text is blank.
    pub fn request_messages(&self, user_text: &str) -> Result<Vec<ApiMessage>, String> {
        if self.streaming {
            return Err("A response is already being generated.".to_string());
        }
        if user_text.trim().is_empty() {
            return Err("The message is empty.".to_string());
        }
        let mut out = Vec::new();
        if !self.system_prompt.trim().is_empty() {
            out.push(ApiMessage::system(self.system_prompt.clone()));
        }
        for message in &self.messages {
            // Skip any streaming placeholder and assistant messages without answer text
            // (failed turn, or stopped while it was still thinking): they have nothing to
            // contribute to the API history. Thinking text is never sent back as content.
            if message.role == Role::Assistant
                && (message.streaming || message.content.is_empty())
            {
                continue;
            }
            out.push(ApiMessage::new(message.role.as_str(), message.content.clone()));
        }
        out.push(ApiMessage::user(user_text.to_string()));
        Ok(out)
    }

    /// Starts a user turn: pushes the user message and an empty streaming assistant message,
    /// and returns the API messages to send (system prompt + history + new user message).
    pub fn begin_turn(&mut self, user_text: &str) -> Result<Vec<ApiMessage>, String> {
        let messages = self.request_messages(user_text)?;
        self.messages.push(ChatMessage {
            role: Role::User,
            content: user_text.to_string(),
            thinking: String::new(),
            stats: None,
            error: None,
            streaming: false,
        });
        self.messages.push(ChatMessage {
            role: Role::Assistant,
            content: String::new(),
            thinking: String::new(),
            stats: None,
            error: None,
            streaming: true,
        });
        self.streaming = true;
        Ok(messages)
    }

    /// Appends a streamed answer delta to the current assistant message.
    pub fn push_delta(&mut self, text: &str) {
        if !self.streaming {
            return;
        }
        if let Some(last) = self.messages.last_mut() {
            if last.role == Role::Assistant && last.streaming {
                last.content.push_str(text);
            }
        }
    }

    /// Appends a streamed thinking/reasoning delta to the current assistant message.
    pub fn push_thinking(&mut self, text: &str) {
        if !self.streaming {
            return;
        }
        if let Some(last) = self.messages.last_mut() {
            if last.role == Role::Assistant && last.streaming {
                last.thinking.push_str(text);
            }
        }
    }

    /// Finalizes the current assistant message with its statistics (also used when the
    /// generation was stopped: `stats.cancelled == true`).
    pub fn finish_turn(&mut self, stats: ResponseStats) {
        if let Some(last) = self.messages.last_mut() {
            if last.role == Role::Assistant && last.streaming {
                last.streaming = false;
                last.stats = Some(stats);
            }
        }
        self.streaming = false;
    }

    /// Ends the current turn with an error: removes the assistant placeholder when nothing
    /// was received, otherwise keeps the partial answer/thinking and marks the error on it.
    pub fn fail_turn(&mut self, error: &str) {
        let remove = match self.messages.last() {
            Some(last) if last.role == Role::Assistant && last.streaming => {
                last.content.is_empty() && last.thinking.is_empty()
            }
            _ => false,
        };
        if remove {
            self.messages.pop();
        } else if let Some(last) = self.messages.last_mut() {
            if last.role == Role::Assistant && last.streaming {
                last.streaming = false;
                last.error = Some(error.to_string());
            }
        }
        self.streaming = false;
    }
}

// ---------------------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::llama_cpp::LlamaCppAdapter;
    use crate::adapter::FermionAdapter;
    use serde_json::json;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::thread;

    // ----- request builder / params -----

    #[test]
    fn request_body_includes_only_set_parameters() {
        let messages = vec![ApiMessage::system("Be brief."), ApiMessage::user("Hi")];
        let params = ChatParams {
            temperature: Some(0.2),
            top_p: Some(0.9),
            top_k: Some(20),
            max_tokens: Some(64),
            ..ChatParams::default()
        };
        let body = build_request_body("qwen-alias", &messages, &params);
        assert_eq!(body["model"], json!("qwen-alias"));
        assert_eq!(body["stream"], json!(true));
        assert_eq!(body["messages"][0]["role"], json!("system"));
        assert_eq!(body["messages"][0]["content"], json!("Be brief."));
        assert_eq!(body["messages"][1]["role"], json!("user"));
        assert_eq!(body["temperature"], json!(0.2));
        assert_eq!(body["top_p"], json!(0.9));
        assert_eq!(body["top_k"], json!(20));
        assert_eq!(body["max_tokens"], json!(64));
        assert!(body.get("min_p").is_none(), "unset params must be omitted");
        assert!(body.get("repeat_penalty").is_none());
        assert!(body.get("n_predict").is_none(), "only the OpenAI keys are sent");

        let empty = build_request_body("m", &[ApiMessage::user("x")], &ChatParams::default());
        let obj = empty.as_object().unwrap();
        assert_eq!(obj.len(), 3, "only model, messages and stream: {obj:?}");
    }

    #[test]
    fn params_default_from_profile_then_adapter() {
        let adapter = LlamaCppAdapter;
        let mut profile = Profile::new("p", "P", "b", "m.gguf", "127.0.0.1", 8080);
        profile.options.insert("temperature".into(), json!(0.3));
        profile.options.insert("top_k".into(), json!(12));
        let params = ChatParams::from_profile(&profile, Some(&adapter));
        assert_eq!(params.temperature, Some(0.3), "profile value wins");
        assert_eq!(params.top_k, Some(12));
        assert_eq!(params.top_p, Some(0.95), "adapter default");
        assert_eq!(params.min_p, Some(0.05), "adapter default");
        assert_eq!(params.repeat_penalty, Some(1.0), "adapter default");
        assert_eq!(params.max_tokens, None, "no adapter default for max_tokens");

        let empty = Profile::new("p", "P", "b", "m.gguf", "127.0.0.1", 8080);
        let params = ChatParams::from_profile(&empty, Some(&adapter));
        assert_eq!(params.temperature, Some(0.8));
        assert_eq!(params.top_p, Some(0.95));
        assert_eq!(params.top_k, Some(40));
        assert_eq!(params.min_p, Some(0.05));
        assert_eq!(params.repeat_penalty, Some(1.0));

        // Without an adapter only values present in the map are used.
        let mut values = BTreeMap::new();
        values.insert("temperature".to_string(), json!(1.0));
        values.insert("max_tokens".to_string(), json!(128));
        let params = ChatParams::from_values(&values, None);
        assert_eq!(params.temperature, Some(1.0));
        assert_eq!(params.top_p, None);
        assert_eq!(params.max_tokens, Some(128));
    }

    #[test]
    fn fermion_declares_three_chat_params_and_body_only_sends_supported() {
        let adapter = FermionAdapter;
        assert_eq!(
            adapter.supported_chat_params(),
            &["temperature", "top_p", "max_tokens"]
        );
        let mut profile = Profile::new("p", "P", "b", "neutrino-2", "127.0.0.1", 8080);
        profile.options.insert("temperature".into(), json!(0.4));
        profile.options.insert("top_p".into(), json!(0.9));
        // Unsupported keys are ignored even if present in a raw options map.
        profile.options.insert("top_k".into(), json!(20));
        let params = ChatParams::from_profile(&profile, Some(&adapter));
        assert_eq!(params.temperature, Some(0.4));
        assert_eq!(params.top_p, Some(0.9));
        assert_eq!(params.top_k, None);
        assert_eq!(params.min_p, None);
        assert_eq!(params.repeat_penalty, None);
        assert_eq!(params.max_tokens, None);

        // Request body filters to declared supported params.
        let params = ChatParams {
            temperature: Some(0.4),
            top_p: Some(0.9),
            top_k: Some(20),
            min_p: Some(0.05),
            repeat_penalty: Some(1.1),
            repetition_penalty: Some(1.2),
            enable_thinking: Some(true),
            thinking_budget: Some(512),
            max_tokens: Some(64),
        };
        let request = ChatRequest {
            host: "127.0.0.1".into(),
            port: 8000,
            alias: Some("neutrino-2".into()),
            messages: vec![ApiMessage::user("hi")],
            params,
            supported_params: adapter.supported_chat_params().to_vec(),
        };
        let body = request.build_body("neutrino-2");
        assert_eq!(body["temperature"], json!(0.4));
        assert_eq!(body["top_p"], json!(0.9));
        assert_eq!(body["max_tokens"], json!(64));
        assert!(body.get("top_k").is_none());
        assert!(body.get("min_p").is_none());
        assert!(body.get("repeat_penalty").is_none());
        assert!(body.get("repetition_penalty").is_none());
        assert!(body.get("enable_thinking").is_none());
        assert!(body.get("thinking_budget").is_none());
    }

    #[test]
    fn mlx_declares_thinking_and_repetition_penalty_and_sends_only_its_fields() {
        use crate::adapter::MlxVlmAdapter;
        let adapter = MlxVlmAdapter;
        assert_eq!(
            adapter.supported_chat_params(),
            &[
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "repetition_penalty",
                "enable_thinking",
                "thinking_budget",
                "max_tokens"
            ]
        );
        let mut profile = Profile::new("p", "P", "b", "models/minicpm5-mlx", "127.0.0.1", 8084);
        profile.options.insert("temperature".into(), json!(1.0));
        profile.options.insert("repetition_penalty".into(), json!(1.05));
        profile.options.insert("enable_thinking".into(), json!(true));
        profile.options.insert("thinking_budget".into(), json!(512));
        profile.options.insert("max_tokens".into(), json!(4096));
        // llama.cpp-only field must not leak into MLX defaults.
        profile.options.insert("repeat_penalty".into(), json!(1.3));
        let params = ChatParams::from_profile(&profile, Some(&adapter));
        assert_eq!(params.temperature, Some(1.0));
        assert_eq!(params.repetition_penalty, Some(1.05));
        assert_eq!(params.repeat_penalty, None);
        assert_eq!(params.enable_thinking, Some(true));
        assert_eq!(params.thinking_budget, Some(512));
        assert_eq!(params.max_tokens, Some(4096));

        let request = ChatRequest {
            host: "127.0.0.1".into(),
            port: 8084,
            alias: None,
            messages: vec![ApiMessage::user("Ciao")],
            params: ChatParams {
                repeat_penalty: Some(1.2),
                repetition_penalty: Some(1.05),
                enable_thinking: Some(false),
                thinking_budget: Some(256),
                max_tokens: Some(1024),
                ..ChatParams::default()
            },
            supported_params: adapter.supported_chat_params().to_vec(),
        };
        let body = request.build_body("models/minicpm5-15b-mlx");
        assert_eq!(body["repetition_penalty"], json!(1.05));
        assert_eq!(body["enable_thinking"], json!(false));
        assert_eq!(body["thinking_budget"], json!(256));
        assert_eq!(body["max_tokens"], json!(1024));
        assert!(body.get("repeat_penalty").is_none());
    }

    #[test]
    fn params_text_parsing_validation_and_formatting() {
        let mut params = ChatParams::default();
        for (key, text) in [
            ("temperature", " 0.25 "),
            ("top_p", "0.9"),
            ("top_k", "20"),
            ("min_p", "0.05"),
            ("repeat_penalty", "1.1"),
            ("repetition_penalty", "1.05"),
            ("thinking_budget", "512"),
            ("max_tokens", "64"),
        ] {
            params.set_from_text(key, text).unwrap();
        }
        params.set_enable_thinking(false);
        assert_eq!(params.temperature, Some(0.25));
        assert_eq!(params.top_k, Some(20));
        assert_eq!(params.max_tokens, Some(64));
        assert_eq!(params.repetition_penalty, Some(1.05));
        assert_eq!(params.thinking_budget, Some(512));
        assert_eq!(params.enable_thinking, Some(false));
        assert_eq!(params.format_param("temperature"), "0.25");
        assert_eq!(params.format_param("repeat_penalty"), "1.1");
        assert_eq!(params.format_param("repetition_penalty"), "1.05");
        assert_eq!(params.format_param("enable_thinking"), "false");
        assert_eq!(params.format_param("thinking_budget"), "512");
        assert_eq!(params.format_param("top_k"), "20");
        assert_eq!(params.format_param("max_tokens"), "64");

        // Empty text clears the value (omitted from the request).
        params.set_from_text("temperature", "  ").unwrap();
        assert_eq!(params.temperature, None);
        assert_eq!(params.format_param("temperature"), "");

        // Invalid values are rejected and leave the previous value untouched.
        let before = params.clone();
        assert!(params.set_from_text("top_p", "1.5").unwrap_err().contains("between 0 and 1"));
        assert!(params.set_from_text("top_k", "1.5").unwrap_err().contains("integer"));
        assert!(params.set_from_text("max_tokens", "0").unwrap_err().contains("between 1 and 1000000"));
        assert!(params.set_from_text("temperature", "abc").unwrap_err().contains("number"));
        assert!(params.set_from_text("repeat_penalty", "11").unwrap_err().contains("between 0 and 10"));
        assert!(params.set_from_text("bogus", "1").is_err());
        assert_eq!(params, before);
    }

    // ----- /v1/models -----

    #[test]
    fn first_model_id_openai_and_llamacpp_shapes() {
        let openai = r#"{"object":"list","data":[{"id":"qwen-alias","object":"model"},{"id":"second"}]}"#;
        assert_eq!(first_model_id(openai).as_deref(), Some("qwen-alias"));
        let llama = r#"{"models":[{"name":"qwen-probe","model":"qwen-probe"}],"data":[]}"#;
        assert_eq!(first_model_id(llama).as_deref(), Some("qwen-probe"));
        assert_eq!(first_model_id(r#"{"data":[]}"#), None);
        assert_eq!(first_model_id("not json"), None);
        assert_eq!(first_model_id(r#"{"data":[{"id":""}]}"#), None);
    }

    // ----- SSE parsing -----

    #[test]
    fn parses_llamacpp_stream_chunks() {
        // Arrival chunk with a null content delta.
        let role = parse_sse_data(
            r#"{"choices":[{"finish_reason":null,"index":0,"delta":{"role":"assistant","content":null}}],"created":1,"id":"x","model":"m","object":"chat.completion.chunk"}"#,
        );
        assert_eq!(role.content, None);
        assert_eq!(role.finish_reason, None);
        assert!(!role.done && role.error.is_none());

        // Text delta.
        let delta = parse_sse_data(
            r#"{"choices":[{"finish_reason":null,"index":0,"delta":{"content":"Hello"}}],"object":"chat.completion.chunk"}"#,
        );
        assert_eq!(delta.content.as_deref(), Some("Hello"));
        assert_eq!(delta.reasoning, None);

        // Reasoning delta (llama.cpp reasoning_format=deepseek) and the `reasoning` alias.
        let reasoning = parse_sse_data(
            r#"{"choices":[{"index":0,"delta":{"reasoning_content":"thinking..."}}]}"#,
        );
        assert_eq!(reasoning.reasoning.as_deref(), Some("thinking..."));
        assert_eq!(reasoning.content, None);
        let reasoning_alias = parse_sse_data(
            r#"{"choices":[{"index":0,"delta":{"reasoning":"plan"}}]}"#,
        );
        assert_eq!(reasoning_alias.reasoning.as_deref(), Some("plan"));
        assert_eq!(reasoning_alias.content, None);
        // A chunk carrying both keeps them separate.
        let both = parse_sse_data(
            r#"{"choices":[{"index":0,"delta":{"reasoning_content":"think","content":"answer"}}]}"#,
        );
        assert_eq!(both.reasoning.as_deref(), Some("think"));
        assert_eq!(both.content.as_deref(), Some("answer"));

        // Finish chunk without timings.
        let finish = parse_sse_data(r#"{"choices":[{"finish_reason":"stop","index":0,"delta":{}}]}"#);
        assert_eq!(finish.finish_reason.as_deref(), Some("stop"));
        assert_eq!(finish.timings, None);

        // Final llama.cpp chunk with usage + timings.
        let final_chunk = parse_sse_data(
            r#"{"choices":[],"usage":{"completion_tokens":9,"prompt_tokens":15,"total_tokens":24},"timings":{"cache_n":0,"prompt_n":15,"prompt_ms":171.095,"prompt_per_second":87.67,"predicted_n":9,"predicted_ms":198.876,"predicted_per_second":40.22607051630161}}"#,
        );
        assert_eq!(final_chunk.completion_tokens, Some(9));
        let timings = final_chunk.timings.expect("timings parsed");
        assert_eq!(timings.predicted_n, Some(9));
        assert_eq!(timings.predicted_ms, Some(198.876));
        assert!((timings.decode_speed().unwrap() - 40.22607051630161).abs() < 1e-9);
        assert_eq!(timings.prompt_ms, Some(171.095));

        // [DONE]
        assert!(parse_sse_data("[DONE]").done);
        assert!(parse_sse_data("  [DONE] \n").done);

        // Error object (OpenAI shape and string shape).
        let err = parse_sse_data(r#"{"error":{"message":"model not found","type":"invalid_request_error"}}"#);
        assert_eq!(err.error.as_deref(), Some("model not found"));
        let err = parse_sse_data(r#"{"error":"boom"}"#);
        assert_eq!(err.error.as_deref(), Some("boom"));

        // Malformed JSON surfaces an error.
        assert!(parse_sse_data("data: nope").error.is_some());

        // Non-streaming completion fallback (message.content).
        let full = parse_sse_data(r#"{"choices":[{"message":{"role":"assistant","content":"Full answer"},"finish_reason":"stop"}],"timings":{"predicted_per_second":42.0}}"#);
        assert_eq!(full.content.as_deref(), Some("Full answer"));
        assert_eq!(full.finish_reason.as_deref(), Some("stop"));
        assert_eq!(full.timings.unwrap().decode_speed(), Some(42.0));
    }

    #[test]
    fn server_timings_derive_speed_from_counts_when_per_second_missing() {
        let t = ServerTimings::from_json(&json!({"predicted_n": 20, "predicted_ms": 500.0})).unwrap();
        assert_eq!(t.decode_speed(), Some(40.0));
        let t = ServerTimings::from_json(&json!({"predicted_n": 20, "predicted_ms": 0.0}));
        assert_eq!(t.unwrap().decode_speed(), None);
        // A zero/negative predicted_per_second falls back to n/ms.
        let t = ServerTimings::from_json(&json!({"predicted_per_second": 0.0, "predicted_n": 10, "predicted_ms": 250.0})).unwrap();
        assert_eq!(t.decode_speed(), Some(40.0));
        // Non-timings objects are ignored.
        assert_eq!(ServerTimings::from_json(&json!({"cache_n": 0})), None);
        assert_eq!(ServerTimings::from_json(&json!("nope")), None);
    }

    #[test]
    fn sse_parser_handles_split_lines_crlf_comments_and_multiline_data() {
        let mut parser = SseParser::new();
        let stream = concat!(
            ": keep-alive\r\n\r\n",
            "event: message\r\n",
            "data: {\"a\":1}\r\n\r\n",
            "data: {\"b\":\r\n",
            "data: 2}\r\n\r\n",
            "data: [DONE]\r\n\r\n",
        );
        let mut events = Vec::new();
        // Feed one byte at a time: lines and events are split across reads.
        for byte in stream.as_bytes() {
            events.extend(parser.feed(std::slice::from_ref(byte)));
        }
        events.extend(parser.finish());
        assert_eq!(events, vec!["{\"a\":1}", "{\"b\":\n2}", "[DONE]"]);
    }

    #[test]
    fn sse_parser_flushes_last_event_without_trailing_blank_line() {
        let mut parser = SseParser::new();
        assert!(parser.feed(b"data: {\"x\":1}").is_empty());
        assert!(parser.feed(b"\r\n").is_empty());
        let events = parser.finish();
        assert_eq!(events, vec!["{\"x\":1}"]);
        assert!(parser.finish().is_empty(), "finish is idempotent");
    }

    // ----- speed fallback -----

    #[test]
    fn speed_tracker_estimates_decode_speed_excluding_ttft() {
        let start = Instant::now();
        let base = start + Duration::from_millis(100);
        let mut tracker = SpeedTracker::new(start);
        // One token: no speed yet (decode window is zero).
        tracker.on_token(base);
        assert_eq!(tracker.estimate(), None);
        assert_eq!(tracker.ttft_ms(), Some(100.0));
        // Four tokens at 0, 50, 100, 150 ms after the first: 4 tokens / 0.15 s.
        tracker.on_token(base + Duration::from_millis(50));
        tracker.on_token(base + Duration::from_millis(100));
        tracker.on_token(base + Duration::from_millis(150));
        let estimate = tracker.estimate().expect("estimate");
        assert_eq!(estimate.tokens, 4);
        assert!((estimate.decode_ms - 150.0).abs() < 1e-6);
        assert!((estimate.tokens_per_second - 4.0 / 0.15).abs() < 1e-6);
        assert_eq!(tracker.ttft_ms(), Some(100.0), "TTFT is measured from request start");
        assert_eq!(tracker.deltas(), 4);
    }

    #[test]
    fn stats_prefer_server_timings_and_fall_back_to_estimate() {
        let start = Instant::now();
        let mut tracker = SpeedTracker::new(start);
        for ms in [10u64, 20, 30, 40] {
            tracker.on_token(start + Duration::from_millis(ms + 100));
        }
        let timings = ServerTimings {
            predicted_n: Some(50),
            predicted_ms: Some(1000.0),
            predicted_per_second: Some(50.0),
            prompt_ms: Some(123.0),
            prompt_per_second: None,
        };
        let stats = build_stats(&tracker, Some(&timings), Some(50), Some("stop".into()), false);
        assert_eq!(stats.speed_tps, Some(50.0));
        assert_eq!(stats.speed_source, Some(SpeedSource::Server));
        assert_eq!(stats.tokens, Some(50));
        assert_eq!(stats.ttft_ms, Some(123.0), "server prompt_ms used for TTFT");
        assert_eq!(stats.finish_reason.as_deref(), Some("stop"));
        assert!(!stats.cancelled);

        let stats = build_stats(&tracker, None, None, Some("stop".into()), false);
        assert_eq!(stats.speed_source, Some(SpeedSource::Estimated));
        let tps = stats.speed_tps.unwrap();
        assert!((tps - 4.0 / 0.03).abs() < 1e-6, "4 tokens over 30 ms: {tps}");
        assert_eq!(stats.tokens, Some(4));
        assert!((stats.ttft_ms.unwrap() - 110.0).abs() < 1e-6);

        // A single token cannot be estimated (decode window is empty).
        let mut one = SpeedTracker::new(start);
        one.on_token(start + Duration::from_millis(10));
        let stats = build_stats(&one, None, None, None, false);
        assert_eq!(stats.speed_tps, None);
        assert_eq!(stats.speed_source, None);
    }

    // ----- chunked transfer decoding -----

    #[test]
    fn chunked_decoder_handles_arbitrary_splits_and_trailers() {
        let encoded = b"5\r\nHello\r\n6;ext=1\r\n world\r\n0\r\nX-Trailer: yes\r\n\r\n";
        for split in 1..=encoded.len() {
            let mut decoder = ChunkedDecoder::new();
            let mut out = Vec::new();
            for piece in encoded.chunks(split) {
                decoder.feed(piece, &mut out);
            }
            assert!(decoder.is_done(), "split {split}");
            assert_eq!(out, b"Hello world", "split {split}");
        }
        // Feeding one byte at a time.
        let mut decoder = ChunkedDecoder::new();
        let mut out = Vec::new();
        for byte in encoded {
            decoder.feed(std::slice::from_ref(byte), &mut out);
        }
        assert!(decoder.is_done());
        assert_eq!(out, b"Hello world");
    }

    // ----- conversation state -----

    #[test]
    fn conversation_builds_history_with_system_prompt_and_resets() {
        let mut conv = Conversation::new("You are strict.", ChatParams::default());
        let first = conv.begin_turn("Hello").unwrap();
        assert_eq!(
            first,
            vec![ApiMessage::system("You are strict."), ApiMessage::user("Hello")]
        );
        assert!(conv.is_streaming());
        // A second turn while streaming is rejected.
        assert!(conv.begin_turn("Again").is_err());
        conv.push_delta("Hi ");
        conv.push_delta("there");
        conv.finish_turn(ResponseStats { speed_tps: Some(40.0), ..ResponseStats::default() });
        assert!(!conv.is_streaming());
        assert_eq!(conv.messages.len(), 2);
        assert_eq!(conv.messages[1].content, "Hi there");
        assert_eq!(conv.messages[1].stats.as_ref().unwrap().speed_tps, Some(40.0));

        // Second turn includes the whole history; system prompt edits apply on the fly.
        conv.set_system_prompt("Edited prompt");
        let second = conv.begin_turn("Next?").unwrap();
        assert_eq!(
            second,
            vec![
                ApiMessage::system("Edited prompt"),
                ApiMessage::user("Hello"),
                ApiMessage::assistant("Hi there"),
                ApiMessage::user("Next?"),
            ]
        );
        conv.push_delta("Sure");
        conv.finish_turn(ResponseStats::default());
        assert_eq!(conv.messages.len(), 4);

        // Blank messages are rejected and do not change the history.
        assert!(conv.begin_turn("   ").is_err());
        assert_eq!(conv.messages.len(), 4);

        // New chat clears messages but keeps the current prompt and params.
        let mut params = ChatParams::default();
        params.set_from_text("temperature", "0.5").unwrap();
        conv.params = params.clone();
        conv.new_chat();
        assert!(conv.messages.is_empty());
        assert_eq!(conv.system_prompt, "Edited prompt");
        assert_eq!(conv.params, params);

        // An empty system prompt is not sent at all.
        conv.set_system_prompt("   ");
        let third = conv.begin_turn("No system").unwrap();
        assert_eq!(third, vec![ApiMessage::user("No system")]);
    }

    #[test]
    fn conversation_stores_thinking_separately_and_keeps_it_out_of_history() {
        let mut conv = Conversation::new("", ChatParams::default());
        conv.begin_turn("Question").unwrap();
        conv.push_thinking("Plan ");
        conv.push_thinking("first.");
        conv.push_delta("Answer");
        assert_eq!(conv.messages.last().unwrap().thinking, "Plan first.");
        assert_eq!(conv.messages.last().unwrap().content, "Answer");
        conv.finish_turn(ResponseStats::default());
        let next = conv.begin_turn("Next").unwrap();
        assert_eq!(
            next,
            vec![
                ApiMessage::user("Question"),
                ApiMessage::assistant("Answer"),
                ApiMessage::user("Next"),
            ],
            "thinking stays out of the API history; only the answer is sent back"
        );
        // A model without thinking output leaves `thinking` empty.
        conv.push_delta("Plain");
        conv.finish_turn(ResponseStats::default());
        assert_eq!(conv.messages.last().unwrap().content, "Plain");
        assert_eq!(conv.messages.last().unwrap().thinking, "");

        // Stopped while still thinking: thinking is kept for display, but the empty answer is
        // not sent back as an assistant message on the next turn.
        conv.new_chat();
        conv.begin_turn("Hard question").unwrap();
        conv.push_thinking("Only thinking so far");
        conv.finish_turn(ResponseStats::cancelled());
        let last = conv.messages.last().unwrap();
        assert_eq!(last.thinking, "Only thinking so far");
        assert_eq!(last.content, "");
        assert!(last.stats.as_ref().unwrap().cancelled);
        let history = conv.request_messages("Retry").unwrap();
        assert_eq!(
            history,
            vec![ApiMessage::user("Hard question"), ApiMessage::user("Retry")]
        );

        // Failure after thinking only: placeholder kept (thinking visible) and skipped in history.
        conv.new_chat();
        conv.begin_turn("Broken").unwrap();
        conv.push_thinking("partial thought");
        conv.fail_turn("connection lost");
        let last = conv.messages.last().unwrap();
        assert_eq!(last.thinking, "partial thought");
        assert_eq!(last.error.as_deref(), Some("connection lost"));
        let history = conv.request_messages("Again").unwrap();
        assert_eq!(history, vec![ApiMessage::user("Broken"), ApiMessage::user("Again")]);
    }

    #[test]
    fn failed_and_aborted_turns_keep_the_conversation_consistent() {
        let mut conv = Conversation::new("", ChatParams::default());
        // Failure before any token: placeholder removed, user message kept for context.
        conv.begin_turn("First").unwrap();
        conv.fail_turn("HTTP 500");
        assert!(!conv.is_streaming());
        assert_eq!(conv.messages.len(), 1);
        assert_eq!(conv.messages[0].role, Role::User);
        let next = conv.begin_turn("Second").unwrap();
        assert_eq!(
            next,
            vec![ApiMessage::user("First"), ApiMessage::user("Second")],
            "the failed empty assistant turn is not part of the history"
        );

        // Failure after partial text: partial answer is kept and marked with the error.
        conv.push_delta("Partial");
        conv.fail_turn("connection lost");
        assert!(!conv.is_streaming());
        assert_eq!(conv.messages.len(), 3);
        assert_eq!(conv.messages[2].content, "Partial");
        assert_eq!(conv.messages[2].error.as_deref(), Some("connection lost"));
        assert!(!conv.messages[2].streaming);
        // The partial assistant message stays in history.
        let third = conv.begin_turn("Third").unwrap();
        assert_eq!(
            third,
            vec![
                ApiMessage::user("First"),
                ApiMessage::user("Second"),
                ApiMessage::assistant("Partial"),
                ApiMessage::user("Third"),
            ]
        );

        // Aborted turn: Done with cancelled stats keeps the partial text.
        conv.push_delta("Par");
        conv.finish_turn(ResponseStats { cancelled: true, ..ResponseStats::default() });
        let last = conv.messages.last().unwrap();
        assert_eq!(last.role, Role::Assistant);
        assert_eq!(last.content, "Par");
        assert!(last.stats.as_ref().unwrap().cancelled);
        // Deltas after the turn ended are ignored.
        conv.push_delta("late");
        assert_eq!(conv.messages.last().unwrap().content, "Par");
    }

    // ----- full client against an in-process HTTP server -----

    /// Minimal one-shot HTTP server helper: reads the request (headers + Content-Length body)
    /// and calls `respond` to write the raw HTTP response.
    fn serve_once(
        respond: impl FnOnce(String, &mut TcpStream) + Send + 'static,
    ) -> (u16, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut head = String::new();
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                if line == "\r\n" || line == "\n" {
                    break;
                }
                head.push_str(&line);
            }
            let length: usize = head
                .lines()
                .find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse().unwrap_or(0)))
                .unwrap_or(0);
            let mut body = Vec::with_capacity(length);
            let _ = reader.by_ref().take(length as u64).read_to_end(&mut body);
            let request = format!("{head}\r\n{}", String::from_utf8_lossy(&body));
            let mut stream = stream;
            respond(request, &mut stream);
        });
        (port, handle)
    }

    fn request(alias: Option<&str>) -> ChatRequest {
        ChatRequest {
            host: "127.0.0.1".into(),
            port: 1,
            alias: alias.map(str::to_string),
            messages: vec![ApiMessage::user("Say hi")],
            params: ChatParams { temperature: Some(0.2), max_tokens: Some(8), ..ChatParams::default() },
            supported_params: PARAM_KEYS.to_vec(),
        }
    }

    #[test]
    fn stream_chat_parses_chunked_sse_with_server_timings() {
        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":null}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"completion_tokens\":2},\"timings\":{\"predicted_n\":2,\"predicted_ms\":50.0,\"predicted_per_second\":40.0,\"prompt_ms\":12.0}}\n\n",
            "data: [DONE]\n\n",
        );
        let (port, handle) = serve_once(move |req, stream| {
            assert!(req.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"), "{req}");
            assert!(req.to_ascii_lowercase().contains("content-type: application/json"), "{req}");
            let body = req.split("\r\n\r\n").nth(1).unwrap();
            let json: Value = serde_json::from_str(body).unwrap();
            assert_eq!(json["model"], json!("qwen-alias"));
            assert_eq!(json["stream"], json!(true));
            assert_eq!(json["temperature"], json!(0.2));
            assert_eq!(json["max_tokens"], json!(8));
            assert_eq!(json["messages"][0]["content"], json!("Say hi"));
            let mut response = String::from(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
            );
            // Split the SSE payload into two HTTP chunks at an awkward boundary.
            let (a, b) = sse.split_at(37);
            for piece in [a, b] {
                response.push_str(&format!("{:x}\r\n{piece}\r\n", piece.len()));
            }
            response.push_str("0\r\n\r\n");
            stream.write_all(response.as_bytes()).unwrap();
            stream.flush().unwrap();
        });
        let mut req = request(Some("qwen-alias"));
        req.port = port;
        let cancel = CancelHandle::new();
        let mut deltas = Vec::new();
        let stats = stream_chat(&req, &cancel, &mut |ev| {
            if let ChatEvent::Delta { text } = ev {
                deltas.push(text);
            }
        })
        .unwrap();
        handle.join().unwrap();
        assert_eq!(deltas, vec!["Hello", " world"]);
        assert_eq!(stats.speed_tps, Some(40.0));
        assert_eq!(stats.speed_source, Some(SpeedSource::Server));
        assert_eq!(stats.tokens, Some(2));
        assert_eq!(stats.ttft_ms, Some(12.0));
        assert_eq!(stats.finish_reason.as_deref(), Some("stop"));
        assert!(!stats.cancelled);
    }

    #[test]
    fn stream_chat_separates_reasoning_deltas_from_answer_deltas() {
        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":null}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Let me \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think.\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"completion_tokens\":4},\"timings\":{\"predicted_n\":4,\"predicted_ms\":100.0,\"predicted_per_second\":40.0,\"prompt_ms\":10.0}}\n\n",
            "data: [DONE]\n\n",
        );
        let (port, handle) = serve_once(move |_req, stream| {
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                sse.len()
            );
            stream.write_all(response.as_bytes()).unwrap();
            stream.flush().unwrap();
        });
        let mut req = request(Some("thinking-model"));
        req.port = port;
        let cancel = CancelHandle::new();
        let mut answer = String::new();
        let mut thinking = String::new();
        let stats = stream_chat(&req, &cancel, &mut |ev| match ev {
            ChatEvent::Delta { text } => answer.push_str(&text),
            ChatEvent::ThinkingDelta { text } => thinking.push_str(&text),
            _ => {}
        })
        .unwrap();
        handle.join().unwrap();
        assert_eq!(thinking, "Let me think.", "thinking deltas are kept separate");
        assert_eq!(answer, "Hello world", "answer contains only content deltas");
        // Thinking tokens still count for speed/token/TTFT statistics.
        assert_eq!(stats.tokens, Some(4));
        assert_eq!(stats.speed_tps, Some(40.0));
        assert_eq!(stats.speed_source, Some(SpeedSource::Server));
        assert_eq!(stats.ttft_ms, Some(10.0));
        assert_eq!(stats.finish_reason.as_deref(), Some("stop"));
    }

    #[test]
    fn stream_chat_estimates_speed_when_timings_are_missing() {
        let (port, handle) = serve_once(|_req, stream| {
            let mut response = String::from(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            );
            for token in ["A", "B", "C"] {
                response.push_str(&format!(
                    "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{token}\"}}}}]}}\n\n"
                ));
                stream.write_all(response.as_bytes()).unwrap();
                response.clear();
                stream.flush().unwrap();
                thread::sleep(Duration::from_millis(25));
            }
            stream.write_all(b"data: [DONE]\n\n").unwrap();
            stream.flush().unwrap();
        });
        let mut req = request(Some("m"));
        req.port = port;
        let cancel = CancelHandle::new();
        let mut text = String::new();
        let stats = stream_chat(&req, &cancel, &mut |ev| {
            if let ChatEvent::Delta { text: t } = ev {
                text.push_str(&t);
            }
        })
        .unwrap();
        handle.join().unwrap();
        assert_eq!(text, "ABC");
        assert_eq!(stats.speed_source, Some(SpeedSource::Estimated));
        let tps = stats.speed_tps.expect("client-side estimate");
        assert!(tps > 0.0 && tps.is_finite(), "speed {tps}");
        assert_eq!(stats.tokens, Some(3));
        assert!(stats.ttft_ms.is_some());
    }

    #[test]
    fn stream_chat_reports_http_errors_and_connection_failures() {
        let (port, handle) = serve_once(|_req, stream| {
            let body = r#"{"error":{"message":"model is not loaded","type":"server_error"}}"#;
            let response = format!(
                "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes()).unwrap();
        });
        let mut req = request(Some("m"));
        req.port = port;
        let cancel = CancelHandle::new();
        let err = stream_chat(&req, &cancel, &mut |_| {}).unwrap_err();
        handle.join().unwrap();
        match &err {
            ChatError::Http { status, message } => {
                assert_eq!(*status, 503);
                assert!(message.contains("model is not loaded"), "{message}");
                let text = err.to_string();
                assert!(text.contains("503") && text.contains("model is not loaded"), "{text}");
            }
            other => panic!("expected HTTP error, got {other:?}"),
        }

        // Nothing listens on the port after the listener was dropped.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let dead_port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut req = request(Some("m"));
        req.port = dead_port;
        let err = stream_chat(&req, &cancel, &mut |_| {}).unwrap_err();
        assert!(matches!(err, ChatError::Connection(_)), "unexpected: {err:?}");
        assert!(err.to_string().to_lowercase().contains("connect"), "{err}");
    }

    #[test]
    fn stream_chat_resolves_model_from_v1_models_when_alias_is_missing() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = thread::spawn(move || {
            // First connection: GET /v1/models.
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 1024];
            let n = stream.read(&mut buf).unwrap();
            let req = String::from_utf8_lossy(&buf[..n]).into_owned();
            assert!(req.starts_with("GET /v1/models HTTP/1.1\r\n"), "{req}");
            let body = r#"{"object":"list","data":[{"id":"first-model"},{"id":"second-model"}]}"#;
            stream
                .write_all(format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                ).as_bytes())
                .unwrap();
            drop(stream);
            // Second connection: POST /v1/chat/completions.
            let (mut stream, _) = listener.accept().unwrap();
            let mut head = Vec::new();
            let mut tmp = [0u8; 2048];
            let mut body_text = String::new();
            // Read headers then body until we can parse the JSON model field.
            let mut length = 0usize;
            let mut seen_body = 0usize;
            loop {
                let n = stream.read(&mut tmp).unwrap();
                if n == 0 {
                    break;
                }
                let text = String::from_utf8_lossy(&tmp[..n]).into_owned();
                if length == 0 {
                    head.extend_from_slice(&tmp[..n]);
                    let head_text = String::from_utf8_lossy(&head).into_owned();
                    if let Some(pos) = head_text.find("\r\n\r\n") {
                        length = head_text
                            .lines()
                            .find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse().unwrap_or(0)))
                            .unwrap_or(0);
                        let body_part = &head_text[pos + 4..];
                        body_text.push_str(body_part);
                        seen_body += body_part.len();
                    }
                } else {
                    body_text.push_str(&text);
                    seen_body += n;
                }
                if length > 0 && seen_body >= length {
                    break;
                }
            }
            assert!(
                head.starts_with(b"POST /v1/chat/completions"),
                "second request: {}",
                String::from_utf8_lossy(&head)
            );
            let json: Value = serde_json::from_str(&body_text).unwrap();
            assert_eq!(json["model"], json!("first-model"), "fallback model from /v1/models");
            let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n";
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                sse.len()
            );
            stream.write_all(response.as_bytes()).unwrap();
        });
        let mut req = request(None);
        req.port = port;
        let cancel = CancelHandle::new();
        let mut deltas = Vec::new();
        let stats = stream_chat(&req, &cancel, &mut |ev| {
            if let ChatEvent::Delta { text } = ev {
                deltas.push(text);
            }
        })
        .unwrap();
        handle.join().unwrap();
        assert_eq!(deltas, vec!["ok"]);
        assert!(!stats.cancelled);
    }

    #[test]
    fn chat_stream_can_be_stopped_mid_generation() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")
                .unwrap();
            // Emit tokens slowly until the client disconnects (write fails or 5 s elapse).
            let start = Instant::now();
            for i in 0..200 {
                if start.elapsed() > Duration::from_secs(5) {
                    break;
                }
                let payload = format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"t{i} \"}}}}]}}\n\n");
                let chunk = format!("{:x}\r\n{payload}\r\n", payload.len());
                if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(30));
            }
            let _ = stream.write_all(b"0\r\n\r\n");
        });
        let mut req = request(Some("m"));
        req.port = port;
        let stream = ChatStream::spawn(req);
        // Collect deltas until a few have arrived, then stop.
        let mut text = String::new();
        let mut stats = None;
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            match stream.recv_timeout(Duration::from_millis(500)) {
                Ok(ChatEvent::Delta { text: t }) => {
                    text.push_str(&t);
                    if t.contains("t2") {
                        stream.cancel();
                    }
                }
                Ok(ChatEvent::ThinkingDelta { .. }) => {}
                Ok(ChatEvent::Done { stats: s }) => {
                    stats = Some(s);
                    break;
                }
                Ok(ChatEvent::Error { message }) => panic!("unexpected error: {message}"),
                Err(_) => {}
            }
        }
        let stats = stats.expect("stream must finish with Done after cancel");
        server.join().unwrap();
        assert!(stats.cancelled, "cancelled flag must be set");
        assert!(text.starts_with("t0 t1 t2"), "partial text kept: {text:?}");
        assert!(text.len() < 200, "generation stopped early: {} chars", text.len());
        assert_eq!(stats.tokens, Some(3), "partial token count reported: {stats:?}");
        // The handle stays cancelled.
        assert!(stream.is_cancelled());
    }

    #[test]
    fn chat_stream_reports_error_events_for_bad_endpoint() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut req = request(Some("m"));
        req.port = port;
        let stream = ChatStream::spawn(req);
        let event = stream.recv_timeout(Duration::from_secs(5)).expect("terminal event");
        match event {
            ChatEvent::Error { message } => assert!(message.to_lowercase().contains("connect"), "{message}"),
            other => panic!("expected error event, got {other:?}"),
        }
        // A cancelled stream that never connected maps to Done(cancelled).
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let _keep = listener; // accepts but never answers -> read_head loops until cancelled
        let mut req = request(Some("m"));
        req.port = port;
        let stream = ChatStream::spawn(req);
        thread::sleep(Duration::from_millis(50));
        stream.cancel();
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut done = false;
        while Instant::now() < deadline {
            if let Ok(ev) = stream.recv_timeout(Duration::from_millis(200)) {
                match ev {
                    ChatEvent::Done { stats } => {
                        assert!(stats.cancelled);
                        done = true;
                        break;
                    }
                    ChatEvent::Error { message } => panic!("cancel must not surface as error: {message}"),
                    ChatEvent::Delta { .. } | ChatEvent::ThinkingDelta { .. } => {}
                }
            }
        }
        assert!(done, "cancelled pending request must end with Done(cancelled)");
    }
}
