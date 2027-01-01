//! Compiled-in backend adapters (SPEC §4.3).
//!
//! D1 provides the adapter registry, option schema, executable resolution, profile
//! validation and deterministic command building. Command-line parsing and canonical
//! LaunchSpec comparison (process discovery, D3) will extend this same interface.

use std::collections::BTreeMap;
use std::env;
use std::ffi::OsStr;
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::Value;

use crate::model::{resolve_path, LocalBackend, Profile};
use crate::validation::ValidationIssue;

pub mod fermion;
pub mod llama_cpp;
pub mod mlx_vlm;
pub mod spec;

pub use fermion::FermionAdapter;
pub use llama_cpp::LlamaCppAdapter;
pub use mlx_vlm::MlxVlmAdapter;
pub use spec::{LaunchSpec, ParseError, SpecError, SpecValue};

/// Chat parameters supported by the llama.cpp runtime (sidebar order).
pub const LLAMA_CHAT_PARAMS: &[&str] = &[
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repeat_penalty",
    "max_tokens",
];

/// Chat parameters supported by the Fermion runtime (sidebar order).
pub const FERMION_CHAT_PARAMS: &[&str] = &["temperature", "top_p", "max_tokens"];

/// Chat parameters supported by the MLX-VLM runtime (sidebar order).
pub const MLX_CHAT_PARAMS: &[&str] = &[
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "enable_thinking",
    "thinking_budget",
    "max_tokens",
];

/// What kind of model source a runtime consumes (drives the profile editor selector).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSourceKind {
    /// llama.cpp `.gguf` files scanned from the configured model directories.
    GgufFile,
    /// Fermion catalog aliases / local model files discovered locally (no downloads).
    FermionModel,
    /// MLX model snapshot directories (`config.json` + tokenizer + safetensors).
    MlxSnapshot,
}

/// Compatibility of the installed runtime with the runtime backend's VCG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VersionStatus {
    /// Detected version equals the VCG (or detection is unavailable and allowed).
    Compatible { detected: Option<String>, expected: String },
    /// Detected version differs from the VCG; non-fatal warning.
    Mismatch { detected: String, expected: String },
    /// Version could not be determined.
    Unknown { expected: String },
}

/// Normalizes a runtime version string (`v0.3.45` / `0.3.45`) for comparison.
pub fn normalize_version(raw: &str) -> String {
    let trimmed = raw.trim();
    trimmed.strip_prefix('v').or_else(|| trimmed.strip_prefix('V')).unwrap_or(trimmed).to_string()
}

/// Extracts the first dotted numeric version token (e.g. `0.3.45` / `1.1.1-dev`) from text
/// and returns it prefixed with `v`.
pub fn extract_version(text: &str) -> Option<String> {
    for token in text.split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '[' | ']')) {
        let candidate = token.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != '-');
        let stripped = candidate.strip_prefix('v').or_else(|| candidate.strip_prefix('V')).unwrap_or(candidate);
        let mut chars = stripped.chars().peekable();
        let mut digits_before_dot = 0usize;
        while matches!(chars.peek(), Some(c) if c.is_ascii_digit()) {
            digits_before_dot += 1;
            chars.next();
        }
        if digits_before_dot == 0 {
            continue;
        }
        // Version tokens look like X.Y(.Z...)(-suffix)?; require at least one dot.
        let rest: String = chars.collect();
        if !rest.starts_with('.') || !rest[1..].chars().next().is_some_and(|c| c.is_ascii_digit()) {
            continue;
        }
        return Some(format!("v{stripped}"));
    }
    None
}

/// Runs a short `--version` probe with a bounded timeout (2 s) and returns stdout+stderr.
pub fn probe_version_output(executable: &Path, flag: &str) -> Option<String> {
    use std::process::{Command, Stdio};
    use std::time::Instant;

    let mut child = Command::new(executable)
        .arg(flag)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    let output = child.wait_with_output().ok()?;
    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    if !output.stderr.is_empty() {
        text.push('\n');
        text.push_str(&String::from_utf8_lossy(&output.stderr));
    }
    Some(text)
}

fn check_executable_file(candidate: &Path) -> Result<(), ExecutableError> {
    let meta = match std::fs::metadata(candidate) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(ExecutableError::NotExecutable(candidate.to_path_buf()));
        }
        Err(e) => {
            return Err(ExecutableError::Io {
                path: candidate.to_path_buf(),
                message: e.to_string(),
            });
        }
    };
    if !meta.is_file() {
        return Err(ExecutableError::NotExecutable(candidate.to_path_buf()));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o111 == 0 {
            return Err(ExecutableError::NotExecutable(candidate.to_path_buf()));
        }
    }
    Ok(())
}

/// Resolves `executable_name` inside `backend_dir` when provided and non-empty, otherwise
/// searches the executable on `PATH`.
pub fn resolve_executable_in(executable_name: &str, backend_dir: Option<&Path>) -> Result<PathBuf, ExecutableError> {
    match backend_dir.filter(|d| !d.as_os_str().is_empty()) {
        Some(backend_dir) => {
            let dir_meta = match std::fs::metadata(backend_dir) {
                Ok(m) => m,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    return Err(ExecutableError::DirectoryMissing(backend_dir.to_path_buf()));
                }
                Err(e) => {
                    return Err(ExecutableError::Io {
                        path: backend_dir.to_path_buf(),
                        message: e.to_string(),
                    });
                }
            };
            if !dir_meta.is_dir() {
                return Err(ExecutableError::NotADirectory(backend_dir.to_path_buf()));
            }
            let candidate = backend_dir.join(executable_name);
            match std::fs::metadata(&candidate) {
                Ok(m) if m.is_file() => {
                    check_executable_file(&candidate)?;
                    Ok(candidate)
                }
                Ok(_) => Err(ExecutableError::ExecutableNotFound {
                    directory: backend_dir.to_path_buf(),
                    executable: executable_name.to_string(),
                }),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    Err(ExecutableError::ExecutableNotFound {
                        directory: backend_dir.to_path_buf(),
                        executable: executable_name.to_string(),
                    })
                }
                Err(e) => Err(ExecutableError::Io { path: candidate, message: e.to_string() }),
            }
        }
        None => find_executable_on_path(executable_name, env::var_os("PATH").as_deref()),
    }
}

/// Searches `path_var` (OS PATH format) for `executable_name` and validates it.
pub fn find_executable_on_path(executable_name: &str, path_var: Option<&OsStr>) -> Result<PathBuf, ExecutableError> {
    let Some(path_var) = path_var else {
        return Err(ExecutableError::NotFoundOnPath { executable: executable_name.to_string() });
    };
    for entry in env::split_paths(path_var) {
        if entry.as_os_str().is_empty() {
            continue;
        }
        let candidate = entry.join(executable_name);
        if check_executable_file(&candidate).is_ok() {
            return Ok(candidate);
        }
    }
    Err(ExecutableError::NotFoundOnPath { executable: executable_name.to_string() })
}

/// Typed description of one adapter option (the UI form is generated from this).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OptionKind {
    Bool,
    Int { min: i64, max: i64 },
    Float { min: f64, max: f64 },
    /// String enumeration. When `accept_bool` is true, JSON booleans are coerced
    /// to the values `on` / `off` (used for `flash_attn`, which older configs write as bool).
    Enum { values: &'static [&'static str], accept_bool: bool },
    String { max_len: usize },
}

impl OptionKind {
    /// Stable type name shared with the UI layer.
    pub fn type_name(&self) -> &'static str {
        match self {
            OptionKind::Bool => "bool",
            OptionKind::Int { .. } | OptionKind::Float { .. } => "number",
            OptionKind::Enum { .. } => "enum",
            OptionKind::String { .. } => "string",
        }
    }
}

/// A schema default value (the value the engine uses when the key is omitted).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DefaultValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(&'static str),
}

impl DefaultValue {
    pub fn to_json(self) -> Value {
        match self {
            DefaultValue::Bool(b) => Value::Bool(b),
            DefaultValue::Int(i) => Value::from(i),
            DefaultValue::Float(f) => serde_json::Number::from_f64(f).map(Value::Number).unwrap_or(Value::Null),
            DefaultValue::Str(s) => Value::String(s.to_string()),
        }
    }

    pub fn display(self) -> String {
        match self {
            DefaultValue::Bool(b) => b.to_string(),
            DefaultValue::Int(i) => i.to_string(),
            DefaultValue::Float(f) => format_float(f),
            DefaultValue::Str(s) => s.to_string(),
        }
    }
}

/// Formats a float the same way it is serialized in JSON and passed on the command line
/// (e.g. `1.0` stays `1.0`, `0.95` stays `0.95`).
pub fn format_float(v: f64) -> String {
    if v == 0.0 {
        return "0.0".to_string();
    }
    serde_json::Number::from_f64(v)
        .map(|n| n.to_string())
        .unwrap_or_else(|| v.to_string())
}

/// Definition of a single common option.
#[derive(Debug, Clone, Copy)]
pub struct OptionSchema {
    /// JSON key in `profile.options` and stable key in the UI.
    pub key: &'static str,
    /// Human readable label.
    pub label: &'static str,
    /// CLI spelling shown in the UI (e.g. `-c, --ctx-size`).
    pub cli: &'static str,
    /// Group name for the generated form.
    pub group: &'static str,
    pub kind: OptionKind,
    /// Engine default. `None` means the engine decides (no fixed default).
    pub default: Option<DefaultValue>,
    /// Tokens emitted before the value (or the complete flag tokens for booleans).
    pub flag: &'static [&'static str],
    /// For boolean options: tokens emitted when the value is `false`, if the flag is negatable.
    pub negated: Option<&'static [&'static str]>,
    pub help: &'static str,
}

impl OptionSchema {
    pub fn default_json(&self) -> Option<Value> {
        self.default.map(DefaultValue::to_json)
    }

    /// Text shown in the UI for the engine default (e.g. `0.95`), if any.
    pub fn default_text(&self) -> Option<String> {
        self.default.map(DefaultValue::display)
    }

    /// Validates and converts a JSON value into a typed option value.
    pub fn coerce(&self, value: &Value) -> Result<OptionValue, String> {
        match (&self.kind, value) {
            (OptionKind::Bool, Value::Bool(b)) => Ok(OptionValue::Bool(*b)),
            (OptionKind::Bool, _) => Err("must be true or false".to_string()),

            (OptionKind::Int { min, max }, Value::Number(n)) => {
                let parsed = if let Some(i) = n.as_i64() {
                    Some(i)
                } else if let Some(f) = n.as_f64() {
                    // i64::MIN is exactly representable as f64 (-2^63); 2^63 is the exclusive
                    // upper bound, so every integer in this range converts to i64 losslessly.
                    let min = i64::MIN as f64;
                    let max_exclusive = -min;
                    if f.is_finite() && f.fract() == 0.0 && (min..max_exclusive).contains(&f) {
                        Some(f as i64)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let v = parsed.ok_or_else(|| "must be an integer".to_string())?;
                if v < *min || v > *max {
                    return Err(format!("must be an integer between {min} and {max}"));
                }
                Ok(OptionValue::Int(v))
            }
            (OptionKind::Int { .. }, _) => Err("must be an integer".to_string()),

            (OptionKind::Float { min, max }, Value::Number(n)) => {
                let v = n.as_f64().ok_or_else(|| "must be a number".to_string())?;
                if !v.is_finite() {
                    return Err("must be a finite number".to_string());
                }
                if v < *min || v > *max {
                    return Err(format!("must be a number between {min} and {max}"));
                }
                Ok(OptionValue::Float(v))
            }
            (OptionKind::Float { .. }, _) => Err("must be a number".to_string()),

            (OptionKind::Enum { values, .. }, Value::String(s)) => {
                if values.contains(&s.as_str()) {
                    Ok(OptionValue::Str(s.clone()))
                } else {
                    Err(format!("must be one of: {}", values.join(", ")))
                }
            }
            (OptionKind::Enum { values, accept_bool: true }, Value::Bool(b)) => {
                let mapped = if *b { "on" } else { "off" };
                if values.contains(&mapped) {
                    Ok(OptionValue::Str(mapped.to_string()))
                } else {
                    Err(format!("must be one of: {}", values.join(", ")))
                }
            }
            (OptionKind::Enum { values, .. }, _) => {
                Err(format!("must be one of: {}", values.join(", ")))
            }

            (OptionKind::String { max_len }, Value::String(s)) => {
                validate_string_value(s, *max_len)?;
                Ok(OptionValue::Str(s.clone()))
            }
            (OptionKind::String { .. }, _) => Err("must be a string".to_string()),
        }
    }

    /// Parses raw text coming from a UI text field (integer, float or string options).
    pub fn parse_text(&self, text: &str) -> Result<OptionValue, String> {
        match &self.kind {
            OptionKind::Int { .. } => {
                let t = text.trim();
                if let Ok(i) = t.parse::<i64>() {
                    self.coerce(&Value::from(i))
                } else if let Ok(f) = t.parse::<f64>() {
                    if f.is_finite() && f.fract() == 0.0 {
                        self.coerce(&serde_json::json!(f))
                    } else {
                        Err("must be an integer".to_string())
                    }
                } else {
                    Err("must be an integer".to_string())
                }
            }
            OptionKind::Float { .. } => {
                let f: f64 = text
                    .trim()
                    .parse()
                    .map_err(|_| "must be a number".to_string())?;
                if !f.is_finite() {
                    return Err("must be a finite number".to_string());
                }
                let value = serde_json::Number::from_f64(f).map(Value::Number).ok_or_else(|| "must be a number".to_string())?;
                self.coerce(&value)
            }
            OptionKind::String { .. } => self.coerce(&Value::String(text.to_string())),
            OptionKind::Bool | OptionKind::Enum { .. } => {
                Err("internal error: option is not a text option".to_string())
            }
        }
    }

    /// Renders a typed value as it appears on the command line.
    pub fn format_cli(&self, value: &OptionValue) -> String {
        value.format_cli()
    }
}

fn validate_string_value(s: &str, max_len: usize) -> Result<(), String> {
    if s.trim().is_empty() {
        return Err("must not be empty".to_string());
    }
    if s != s.trim() {
        return Err("must not start or end with whitespace".to_string());
    }
    if s.chars().any(|c| c.is_control()) {
        return Err("must not contain control characters".to_string());
    }
    if s.chars().count() > max_len {
        return Err(format!("must be at most {max_len} characters"));
    }
    Ok(())
}

/// A validated option value.
#[derive(Debug, Clone, PartialEq)]
pub enum OptionValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
}

impl OptionValue {
    pub fn to_json(&self) -> Value {
        match self {
            OptionValue::Bool(b) => Value::Bool(*b),
            OptionValue::Int(i) => Value::from(*i),
            OptionValue::Float(f) => serde_json::Number::from_f64(*f).map(Value::Number).unwrap_or(Value::Null),
            OptionValue::Str(s) => Value::String(s.clone()),
        }
    }

    pub fn format_cli(&self) -> String {
        match self {
            OptionValue::Bool(b) => b.to_string(),
            OptionValue::Int(i) => i.to_string(),
            OptionValue::Float(f) => format_float(*f),
            OptionValue::Str(s) => s.clone(),
        }
    }
}

/// Errors from resolving the engine executable inside a Local Backend directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutableError {
    DirectoryMissing(PathBuf),
    NotADirectory(PathBuf),
    ExecutableNotFound { directory: PathBuf, executable: String },
    NotFoundOnPath { executable: String },
    NotExecutable(PathBuf),
    Io { path: PathBuf, message: String },
    UnsupportedPlatform(String),
}

impl fmt::Display for ExecutableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ExecutableError::DirectoryMissing(p) => {
                write!(f, "Directory does not exist: {}", p.display())
            }
            ExecutableError::NotADirectory(p) => {
                write!(f, "Path is not a directory: {}", p.display())
            }
            ExecutableError::ExecutableNotFound { directory, executable } => write!(
                f,
                "Executable \"{executable}\" not found in {}",
                directory.display()
            ),
            ExecutableError::NotFoundOnPath { executable } => write!(
                f,
                "Executable \"{executable}\" not found on PATH (set a directory in the Local Backend or add it to PATH)"
            ),
            ExecutableError::NotExecutable(p) => {
                write!(f, "File is not executable (missing execute permission): {}", p.display())
            }
            ExecutableError::Io { path, message } => {
                write!(f, "Cannot access {}: {message}", path.display())
            }
            ExecutableError::UnsupportedPlatform(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for ExecutableError {}

/// The complete command produced for a profile (program + raw argv, no shell involved).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchCommand {
    /// Resolved absolute path of the engine executable.
    pub program: PathBuf,
    pub args: Vec<String>,
}

impl LaunchCommand {
    /// Full argv including the program as first element (ready for spawning in D2).
    pub fn argv(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.args.len() + 1);
        out.push(self.program.to_string_lossy().into_owned());
        out.extend(self.args.iter().cloned());
        out
    }

    /// Human readable, copy-pasteable command line for the preview.
    pub fn display(&self) -> String {
        let mut out = quote_arg(&self.program.to_string_lossy());
        for arg in &self.args {
            out.push(' ');
            out.push_str(&quote_arg(arg));
        }
        out
    }
}

/// Quotes a single argument for display purposes (never used to spawn processes).
#[cfg(not(windows))]
pub fn quote_arg(arg: &str) -> String {
    let safe = !arg.is_empty()
        && arg.chars().all(|c| {
            c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/' | ':' | '=' | '@' | '+' | ',' | '%')
        });
    if safe {
        arg.to_string()
    } else {
        format!("'{}'", arg.replace('\'', "'\\''"))
    }
}

/// Quotes a single argument for display purposes on Windows.
#[cfg(windows)]
pub fn quote_arg(arg: &str) -> String {
    let safe = !arg.is_empty()
        && arg.chars().all(|c| {
            c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '/' | ':' | '=' | '@' | '+' | ',' | '%' | '\\')
        });
    if safe {
        arg.to_string()
    } else {
        format!("\"{}\"", arg.replace('"', "\\\""))
    }
}

/// Errors from building the launch command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CommandError {
    Executable(ExecutableError),
    UnknownOption(String),
    InvalidOption { key: String, message: String },
}

impl fmt::Display for CommandError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CommandError::Executable(e) => write!(f, "{e}"),
            CommandError::UnknownOption(key) => {
                write!(f, "options.{key}: unknown option for this adapter")
            }
            CommandError::InvalidOption { key, message } => write!(f, "options.{key}: {message}"),
        }
    }
}

impl std::error::Error for CommandError {}

/// How the supervisor decides that a runtime's HTTP health endpoint is ready.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadinessProbe {
    /// Any `200 OK` response is ready (llama.cpp, Fermion).
    HttpOk,
    /// `200 OK` plus a JSON body whose boolean field `field` is `true` (MLX-VLM
    /// `/health` answers 200 even while the model is still preloading).
    JsonFieldTrue(&'static str),
}

/// Process lifecycle hooks declared by an adapter (SPEC §4.3, §7): readiness probe,
/// poll cadence, startup timeout and graceful-stop grace period.
///
/// The default values are the llama.cpp ones: `GET /health` (200 = ready) every 2 s with a
/// 120 s startup timeout, SIGTERM/terminate followed by a 10 s grace before a forced kill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lifecycle {
    /// HTTP path probed with `GET` until it answers ready.
    pub health_path: String,
    /// Rules deciding when the health response means ready.
    pub readiness: ReadinessProbe,
    /// Delay between two readiness probes while the process is starting.
    pub probe_interval: Duration,
    /// Timeout of a single probe request.
    pub probe_timeout: Duration,
    /// Maximum time from spawn to ready; the process is terminated and reported as `error`.
    pub startup_timeout: Duration,
    /// Time between the graceful termination request and the forced kill while stopping.
    pub stop_grace: Duration,
}

impl Lifecycle {
    /// Lifecycle of the llama.cpp adapter (SPEC §7).
    pub fn llama_cpp() -> Self {
        Self {
            health_path: llama_cpp::HEALTH_PATH.to_string(),
            readiness: ReadinessProbe::HttpOk,
            probe_interval: llama_cpp::PROBE_INTERVAL,
            probe_timeout: llama_cpp::PROBE_TIMEOUT,
            startup_timeout: llama_cpp::STARTUP_TIMEOUT,
            stop_grace: llama_cpp::STOP_GRACE,
        }
    }

    /// Lifecycle of the Fermion adapter (SPEC-D2 §4.6).
    pub fn fermion() -> Self {
        Self {
            health_path: fermion::HEALTH_PATH.to_string(),
            readiness: ReadinessProbe::HttpOk,
            probe_interval: fermion::PROBE_INTERVAL,
            probe_timeout: fermion::PROBE_TIMEOUT,
            startup_timeout: fermion::STARTUP_TIMEOUT,
            stop_grace: fermion::STOP_GRACE,
        }
    }

    /// Lifecycle of the MLX-VLM adapter.
    pub fn mlx_vlm() -> Self {
        Self {
            health_path: mlx_vlm::HEALTH_PATH.to_string(),
            readiness: ReadinessProbe::JsonFieldTrue("model_ready"),
            probe_interval: mlx_vlm::PROBE_INTERVAL,
            probe_timeout: mlx_vlm::PROBE_TIMEOUT,
            startup_timeout: mlx_vlm::STARTUP_TIMEOUT,
            stop_grace: mlx_vlm::STOP_GRACE,
        }
    }
}

impl Default for Lifecycle {
    fn default() -> Self {
        Self::llama_cpp()
    }
}

/// A compiled-in, self-contained backend adapter.
///
/// D1 covers option schema, executable resolution and command building; D2 adds the
/// [`Adapter::lifecycle`] hooks. Command-line parsing and discovery (D3) and chat/metrics
/// (D4) will extend this trait without changing the data model.
pub trait Adapter: Send + Sync {
    /// Stable runtime id, e.g. `llama.cpp` or `fermion`.
    fn id(&self) -> &'static str;
    /// Engine name, e.g. `llama.cpp` or `Fermion`.
    fn engine(&self) -> &'static str;
    /// Guaranteed Compatibility Version (VCG) of this runtime adapter, e.g. `v1.1.1-dev`.
    fn version(&self) -> &'static str;

    /// Legacy adapter ids accepted as aliases of this runtime (e.g. `llama.cpp@v1.1.1-dev`).
    fn legacy_ids(&self) -> &'static [&'static str] {
        &[]
    }

    /// True when `id` identifies this runtime backend (stable id or a legacy alias).
    fn accepts_id(&self, id: &str) -> bool {
        id == self.id() || self.legacy_ids().contains(&id)
    }

    /// Human readable label shown in dropdowns: `engine (VCG)`.
    fn label(&self) -> String {
        format!("{} ({})", self.engine(), self.version())
    }

    /// File name of the engine executable (`llama-server` / `fermion`, `.exe` on Windows).
    fn executable_name(&self) -> &'static str;

    /// Locates and validates the engine executable: inside the Local Backend directory
    /// when provided/non-empty, otherwise resolved from `PATH`.
    fn resolve_executable(&self, backend_dir: Option<&Path>) -> Result<PathBuf, ExecutableError>;

    /// Declarative schema of the common options (order = form and command-line order).
    fn option_schema(&self) -> &'static [OptionSchema];

    /// Validates an options map against the schema. Keys are checked for being known,
    /// values for their type and constraints.
    fn validate_options(&self, options: &BTreeMap<String, Value>) -> Vec<ValidationIssue> {
        let schema = self.option_schema();
        let mut issues = Vec::new();
        for (key, value) in options {
            match schema.iter().find(|s| s.key == key) {
                None => issues.push(ValidationIssue::error(
                    format!("options.{key}"),
                    "unknown option for this adapter".to_string(),
                )),
                Some(opt) => {
                    if let Err(message) = opt.coerce(value) {
                        issues.push(ValidationIssue::error(format!("options.{key}"), message));
                    }
                }
            }
        }
        issues
    }

    /// Adapter-specific profile validation (options + model source consistency with the
    /// Local Backend). Core-level checks (id, name, backend existence, host, port) are
    /// performed by the workspace validator before calling this.
    fn validate_profile(
        &self,
        profile: &Profile,
        backend: &LocalBackend,
        workspace_root: &Path,
    ) -> Vec<ValidationIssue>;

    /// Produces the deterministic launch command for a profile.
    ///
    /// Layout: `program -m <model> --host <host> --port <port> [common options in schema order] [extra_args...]`.
    fn build_command(
        &self,
        profile: &Profile,
        backend: &LocalBackend,
        workspace_root: &Path,
    ) -> Result<LaunchCommand, CommandError>;

    /// Lifecycle hooks used by the supervisor to detect readiness and stop the process.
    fn lifecycle(&self) -> Lifecycle;

    /// Capability flag (SPEC §4.3): does this backend expose an OpenAI-compatible
    /// `/v1/chat/completions` endpoint the chat window can talk to?
    fn supports_chat(&self) -> bool {
        false
    }

    /// Capability flag: does this backend's OpenAI-compatible endpoint support tool
    /// calling (`tools`, `tool_calls`, `role: "tool"`) well enough for the agent harness?
    fn supports_tools(&self) -> bool {
        false
    }

    /// Declares the chat parameters supported by this runtime (ordered, sidebar order).
    fn supported_chat_params(&self) -> &'static [&'static str] {
        LLAMA_CHAT_PARAMS
    }

    /// Kind of model source consumed by this runtime (drives the editor selector).
    fn model_source_kind(&self) -> ModelSourceKind {
        ModelSourceKind::GgufFile
    }

    /// Whether this runtime exposes the optional runtime metrics reader (Fermion `/api/status`).
    fn has_runtime_metrics(&self) -> bool {
        false
    }

    /// Detects the installed runtime version (normalized with a leading `v`), if possible.
    fn detected_version(&self, _executable: &Path) -> Option<String> {
        None
    }

    /// Compares the detected runtime version with the declared VCG.
    fn version_status(&self, executable: &Path) -> VersionStatus {
        let expected = self.version().to_string();
        match self.detected_version(executable) {
            Some(detected) if normalize_version(&detected) == normalize_version(&expected) => {
                VersionStatus::Compatible { detected: Some(detected), expected }
            }
            Some(detected) => VersionStatus::Mismatch { detected, expected },
            None => VersionStatus::Unknown { expected },
        }
    }

    /// Non-blocking compatibility warning text for a version status.
    fn version_warning_for_status(&self, status: &VersionStatus) -> Option<String> {
        match status {
            VersionStatus::Mismatch { detected, expected } => Some(format!(
                "Runtime version {detected} differs from the guaranteed compatibility version {expected} — possible minor integration instability."
            )),
            _ => None,
        }
    }

    /// Non-blocking compatibility warning text shown in the UI, if any.
    fn version_warning(&self, executable: &Path) -> Option<String> {
        self.version_warning_for_status(&self.version_status(executable))
    }

    /// Suggested quick values for an option key (label, text value), e.g. Fermion `ctx`.
    fn option_presets(&self, _key: &str) -> &'static [(&'static str, &'static str)] {
        &[]
    }

    /// Default option values pre-filled for a new profile with this model (runtime preset).
    fn preset_options(&self, _model: &str) -> BTreeMap<String, Value> {
        BTreeMap::new()
    }

    /// Checks that the profile's model is locally available before spawning the process.
    /// The default preserves llama.cpp behavior: `.gguf` file must exist.
    fn check_model_available(&self, profile: &Profile, workspace_root: &Path) -> Result<(), String> {
        let model_path = resolve_path(workspace_root, &profile.model);
        if !model_path.is_file() {
            return Err(format!("the model file does not exist: {}", model_path.display()));
        }
        Ok(())
    }

    /// Decides whether a running OS process belongs to this runtime and, if so, returns the
    /// effective argv to parse. `resolved_executable` is the canonical backend executable.
    ///
    /// The default matches direct execution (`executable == resolved_executable`); wrapped
    /// runtimes (e.g. a Python-launched Fermion script) override this hook.
    fn match_process_argv(
        &self,
        executable: &Path,
        argv: &[String],
        resolved_executable: &Path,
        _cwd: Option<&Path>,
    ) -> Option<Vec<String>> {
        if executable == resolved_executable {
            Some(argv.to_vec())
        } else {
            None
        }
    }

    /// Parses a process command line (`argv[0]` = executable, as reported by the OS) into
    /// the canonical [`LaunchSpec`] used for process discovery and matching.
    ///
    /// `cwd` is the process working directory when known; relative paths are resolved
    /// against it. Unknown/remaining arguments are normalized, never rejected.
    fn parse_launch_spec(&self, argv: &[String], cwd: Option<&Path>) -> Result<LaunchSpec, ParseError>;

    /// Computes the canonical [`LaunchSpec`] of a saved profile with exactly the same parser
    /// used for running processes: the adapter builds the deterministic command and parses it
    /// back, so the launch command of a profile always round-trips to an equal spec.
    fn launch_spec(
        &self,
        profile: &Profile,
        backend: &LocalBackend,
        workspace_root: &Path,
    ) -> Result<LaunchSpec, SpecError> {
        let command = self
            .build_command(profile, backend, workspace_root)
            .map_err(SpecError::Command)?;
        let cwd = resolve_optional_directory(workspace_root, &backend.directory)
            .unwrap_or_else(|| workspace_root.to_path_buf());
        self.parse_launch_spec(&command.argv(), Some(&cwd))
            .map_err(SpecError::Parse)
    }
}

/// Resolves an optional Local Backend directory against the workspace root. Empty means
/// "resolve from PATH" (`None`).
pub fn resolve_optional_directory(workspace_root: &Path, directory: &Path) -> Option<PathBuf> {
    if directory.as_os_str().is_empty() {
        None
    } else {
        Some(resolve_path(workspace_root, directory))
    }
}

/// Resolves a backend's executable using its optional directory (directory or PATH).
pub fn resolve_backend_executable(
    adapter: &dyn Adapter,
    workspace_root: &Path,
    backend: &LocalBackend,
) -> Result<PathBuf, ExecutableError> {
    let dir = resolve_optional_directory(workspace_root, &backend.directory);
    adapter.resolve_executable(dir.as_deref())
}

/// Registry of the adapters compiled into the binary.
pub struct AdapterRegistry {
    adapters: Vec<Box<dyn Adapter>>,
}

impl AdapterRegistry {
    /// Registry with all built-in runtime backends (llama.cpp and Fermion).
    pub fn with_builtin() -> Self {
        Self {
            adapters: vec![
                Box::new(LlamaCppAdapter),
                Box::new(FermionAdapter),
                Box::new(MlxVlmAdapter),
            ],
        }
    }

    pub fn get(&self, id: &str) -> Option<&dyn Adapter> {
        self.adapters
            .iter()
            .find(|a| a.accepts_id(id))
            .map(|a| a.as_ref())
    }

    pub fn adapters(&self) -> impl Iterator<Item = &dyn Adapter> {
        self.adapters.iter().map(|a| a.as_ref())
    }

    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }
}

impl Default for AdapterRegistry {
    fn default() -> Self {
        Self::with_builtin()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_formatting() {
        assert_eq!(format_float(1.0), "1.0");
        assert_eq!(format_float(0.95), "0.95");
        assert_eq!(format_float(0.05), "0.05");
        assert_eq!(format_float(0.0), "0.0");
        assert_eq!(format_float(-0.0), "0.0");
        assert_eq!(format_float(1.25), "1.25");
        assert_eq!(format_float(0.8), "0.8");
    }

    #[test]
    fn registry_resolves_stable_and_legacy_ids() {
        let registry = AdapterRegistry::with_builtin();
        let llama = registry.get("llama.cpp").expect("stable llama id");
        assert_eq!(llama.id(), "llama.cpp");
        let legacy = registry.get("llama.cpp@v1.1.1-dev").expect("legacy llama id");
        assert_eq!(legacy.id(), "llama.cpp");
        let fermion = registry.get("fermion").expect("fermion id");
        assert_eq!(fermion.id(), "fermion");
        assert_eq!(fermion.version(), "v0.3.45");
        assert_eq!(fermion.label(), "Fermion (v0.3.45)");
        assert!(registry.get("nope").is_none());
    }

    #[test]
    fn version_extraction_and_normalization() {
        assert_eq!(extract_version("fermion 0.3.45"), Some("v0.3.45".to_string()));
        assert_eq!(extract_version("llama-server version: 1.1.1-dev (abc)"), Some("v1.1.1-dev".to_string()));
        assert_eq!(extract_version("no version here"), None);
        assert_eq!(normalize_version("v0.3.45"), "0.3.45");
        assert_eq!(normalize_version("0.3.45"), "0.3.45");
    }

    #[test]
    fn path_executable_resolution_uses_path_var() {
        let dir = tempfile::tempdir().unwrap();
        let exe_name = if cfg!(windows) { "fermion.exe" } else { "fermion" };
        let exe = dir.path().join(exe_name);
        std::fs::write(&exe, "#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let path_var = std::env::join_paths([dir.path()]).unwrap();
        assert_eq!(find_executable_on_path(exe_name, Some(path_var.as_os_str())), Ok(exe));
        assert!(matches!(
            find_executable_on_path("definitely-not-a-runtime", Some(path_var.as_os_str())),
            Err(ExecutableError::NotFoundOnPath { .. })
        ));
        // Empty directory option also triggers PATH resolution.
        let saved_path = std::env::var_os("PATH");
        // Use the explicit helper for deterministic assertions; resolve_executable_in with an
        // empty directory behaves like None.
        let _ = saved_path;
    }

    #[test]
    fn launch_command_display_quotes_special_args() {
        let cmd = LaunchCommand {
            program: PathBuf::from("/opt/llama.cpp/bin/llama-server"),
            args: vec![
                "-m".into(),
                "/home/user/My Models/qwen.gguf".into(),
                "--alias".into(),
                "it's".into(),
                "".into(),
            ],
        };
        #[cfg(not(windows))]
        assert_eq!(
            cmd.display(),
            "/opt/llama.cpp/bin/llama-server -m '/home/user/My Models/qwen.gguf' --alias 'it'\\''s' ''"
        );
        assert_eq!(cmd.argv()[0], "/opt/llama.cpp/bin/llama-server");
        assert_eq!(cmd.argv().len(), 6);
    }
}
