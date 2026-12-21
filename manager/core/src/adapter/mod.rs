//! Compiled-in backend adapters (SPEC §4.3).
//!
//! D1 provides the adapter registry, option schema, executable resolution, profile
//! validation and deterministic command building. Command-line parsing and canonical
//! LaunchSpec comparison (process discovery, D3) will extend this same interface.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::Value;

use crate::model::{resolve_path, LocalBackend, Profile};
use crate::validation::ValidationIssue;

pub mod llama_cpp;
pub mod spec;

pub use llama_cpp::LlamaCppAdapter;
pub use spec::{LaunchSpec, ParseError, SpecError, SpecValue};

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
    NotExecutable(PathBuf),
    Io { path: PathBuf, message: String },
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
            ExecutableError::NotExecutable(p) => {
                write!(f, "File is not executable (missing execute permission): {}", p.display())
            }
            ExecutableError::Io { path, message } => {
                write!(f, "Cannot access {}: {message}", path.display())
            }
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

/// Process lifecycle hooks declared by an adapter (SPEC §4.3, §7): readiness probe,
/// poll cadence, startup timeout and graceful-stop grace period.
///
/// The default values are the llama.cpp ones: `GET /health` (200 = ready) every 2 s with a
/// 120 s startup timeout, SIGTERM/terminate followed by a 10 s grace before a forced kill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lifecycle {
    /// HTTP path probed with `GET` until it answers `200 OK`.
    pub health_path: String,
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
            probe_interval: llama_cpp::PROBE_INTERVAL,
            probe_timeout: llama_cpp::PROBE_TIMEOUT,
            startup_timeout: llama_cpp::STARTUP_TIMEOUT,
            stop_grace: llama_cpp::STOP_GRACE,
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
    /// Stable id, e.g. `llama.cpp@v1.1.1-dev`.
    fn id(&self) -> &'static str;
    /// Engine name, e.g. `llama.cpp`.
    fn engine(&self) -> &'static str;
    /// Engine version covered by this adapter, e.g. `v1.1.1-dev`.
    fn version(&self) -> &'static str;

    /// Human readable label shown in dropdowns: `engine (version)`.
    fn label(&self) -> String {
        format!("{} ({})", self.engine(), self.version())
    }

    /// File name of the engine executable (`llama-server` / `llama-server.exe`).
    fn executable_name(&self) -> &'static str;

    /// Locates and validates the engine executable inside the Local Backend directory.
    fn resolve_executable(&self, backend_dir: &Path) -> Result<PathBuf, ExecutableError>;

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
        let cwd = resolve_path(workspace_root, &backend.directory);
        self.parse_launch_spec(&command.argv(), Some(&cwd))
            .map_err(SpecError::Parse)
    }
}

/// Registry of the adapters compiled into the binary.
pub struct AdapterRegistry {
    adapters: Vec<Box<dyn Adapter>>,
}

impl AdapterRegistry {
    /// Registry with all built-in adapters (currently llama.cpp).
    pub fn with_builtin() -> Self {
        Self {
            adapters: vec![Box::new(LlamaCppAdapter)],
        }
    }

    pub fn get(&self, id: &str) -> Option<&dyn Adapter> {
        self.adapters.iter().find(|a| a.id() == id).map(|a| a.as_ref())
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
