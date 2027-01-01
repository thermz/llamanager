//! Compiled-in adapter for the MLX-VLM runtime on Apple Silicon.
//!
//! MLX-VLM is a Python package rather than a single native server binary: the Local Backend
//! directory points to the Python environment's `bin` folder (typically a project `.venv/bin`)
//! and the server is launched as `<python> -m mlx_vlm.server ...`.
//!
//! VCG: `mlx-vlm` 0.8.6 (upstream `main`, commit `d2fb697`), which includes the MiniCPM5 MoE
//! loader and the native MiniCPM5 tool parser.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::Value;

use super::spec::{self, LaunchSpec, ParseError, SpecValue};
use super::{
    Adapter, CommandError, DefaultValue, ExecutableError, LaunchCommand, Lifecycle,
    ModelSourceKind, OptionKind, OptionSchema, OptionValue,
};
use crate::model::{resolve_path, LocalBackend, Profile};
use crate::models_scan::validate_mlx_snapshot;
use crate::validation::ValidationIssue;

/// Stable runtime id.
pub const ADAPTER_ID: &str = "mlx-vlm";
/// Engine display name.
pub const ENGINE: &str = "MLX-VLM";
/// Guaranteed Compatibility Version (VCG) this adapter is coupled to.
pub const VERSION: &str = "v0.8.6";

/// Default host when `--host` is omitted (MLX-VLM itself defaults to 0.0.0.0).
pub const DEFAULT_HOST: &str = "127.0.0.1";
/// Default port of `mlx_vlm.server`.
pub const DEFAULT_PORT: u16 = 8080;

/// Readiness endpoint: `GET /health` returns JSON, including `model_ready`.
pub const HEALTH_PATH: &str = "/health";
pub const PROBE_INTERVAL: Duration = Duration::from_secs(1);
pub const PROBE_TIMEOUT: Duration = Duration::from_millis(1500);
pub const STARTUP_TIMEOUT: Duration = Duration::from_secs(180);
pub const STOP_GRACE: Duration = Duration::from_secs(10);

const GROUP_SERVER: &str = "Server";
const GROUP_SAMPLING: &str = "Sampling defaults";

const FLAG_ENABLE_THINKING: &[&str] = &["--enable-thinking"];
const FLAG_THINKING_BUDGET: &[&str] = &["--thinking-budget"];
const FLAG_MAX_TOKENS: &[&str] = &["--max-tokens"];
const FLAG_PREFILL_STEP_SIZE: &[&str] = &["--prefill-step-size"];
const FLAG_MAX_KV_SIZE: &[&str] = &["--max-kv-size"];

/// Sampling defaults are stored in the profile and sent in chat requests; the MLX-VLM server
/// CLI does not accept them, so they are not emitted in the launch command.
const CHAT_ONLY_KEYS: &[&str] = &["temperature", "top_p", "top_k", "min_p", "repetition_penalty"];

/// Supported options in form and command-line order.
static OPTION_SCHEMA: &[OptionSchema] = &[
    // ----- Server -----
    OptionSchema {
        key: "enable_thinking",
        label: "Enable thinking by default",
        cli: "--enable-thinking",
        group: GROUP_SERVER,
        kind: OptionKind::Bool,
        default: Some(DefaultValue::Bool(false)),
        flag: FLAG_ENABLE_THINKING,
        negated: None,
        help: "Enable thinking mode by default for requests that do not set enable_thinking explicitly.",
    },
    OptionSchema {
        key: "thinking_budget",
        label: "Thinking budget",
        cli: "--thinking-budget",
        group: GROUP_SERVER,
        kind: OptionKind::Int { min: 1, max: 1_000_000 },
        default: None,
        flag: FLAG_THINKING_BUDGET,
        negated: None,
        help: "Maximum number of tokens allowed inside a thinking block (requests may override).",
    },
    OptionSchema {
        key: "max_tokens",
        label: "Max tokens",
        cli: "--max-tokens",
        group: GROUP_SERVER,
        kind: OptionKind::Int { min: 1, max: 1_000_000 },
        default: None,
        flag: FLAG_MAX_TOKENS,
        negated: None,
        help: "Server default maximum number of tokens to generate (chat sidebar can override).",
    },
    OptionSchema {
        key: "prefill_step_size",
        label: "Prefill step size",
        cli: "--prefill-step-size",
        group: GROUP_SERVER,
        kind: OptionKind::Int { min: 1, max: 1_000_000 },
        default: None,
        flag: FLAG_PREFILL_STEP_SIZE,
        negated: None,
        help: "Prompt-token budget per batch step (MLX-VLM default: 2048).",
    },
    OptionSchema {
        key: "max_kv_size",
        label: "Max KV cache size",
        cli: "--max-kv-size",
        group: GROUP_SERVER,
        kind: OptionKind::Int { min: 1, max: 10_000_000 },
        default: None,
        flag: FLAG_MAX_KV_SIZE,
        negated: None,
        help: "Maximum KV cache size in tokens (leave unset for the runtime default).",
    },
    // ----- Sampling defaults (chat requests only) -----
    OptionSchema {
        key: "temperature",
        label: "Temperature",
        cli: "chat request",
        group: GROUP_SAMPLING,
        kind: OptionKind::Float { min: 0.0, max: 5.0 },
        default: None,
        flag: &[],
        negated: None,
        help: "Default sampling temperature sent with chat requests (leave unset for the model default).",
    },
    OptionSchema {
        key: "top_p",
        label: "Top-p",
        cli: "chat request",
        group: GROUP_SAMPLING,
        kind: OptionKind::Float { min: 0.0, max: 1.0 },
        default: None,
        flag: &[],
        negated: None,
        help: "Default nucleus sampling probability sent with chat requests.",
    },
    OptionSchema {
        key: "top_k",
        label: "Top-k",
        cli: "chat request",
        group: GROUP_SAMPLING,
        kind: OptionKind::Int { min: 0, max: 1_000_000 },
        default: None,
        flag: &[],
        negated: None,
        help: "Default top-k sampling value sent with chat requests.",
    },
    OptionSchema {
        key: "min_p",
        label: "Min-p",
        cli: "chat request",
        group: GROUP_SAMPLING,
        kind: OptionKind::Float { min: 0.0, max: 1.0 },
        default: None,
        flag: &[],
        negated: None,
        help: "Default min-p sampling value sent with chat requests (MLX-VLM default is 0.0).",
    },
    OptionSchema {
        key: "repetition_penalty",
        label: "Repetition penalty",
        cli: "chat request",
        group: GROUP_SAMPLING,
        kind: OptionKind::Float { min: 0.0, max: 10.0 },
        default: None,
        flag: &[],
        negated: None,
        help: "Default MLX-VLM repetition_penalty sent with chat requests (1.0 disables it).",
    },
];

/// True only on Apple Silicon macOS, the only platform supported by MLX.
pub fn platform_supported() -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
}

const UNSUPPORTED_PLATFORM_MESSAGE: &str =
    "MLX-VLM is only supported on macOS Apple Silicon (arm64)";

fn invalid_value(flag: &str, value: &str, expected: &str) -> ParseError {
    ParseError::InvalidValue {
        flag: flag.to_string(),
        value: value.to_string(),
        expected: expected.to_string(),
    }
}

fn parse_int(flag: &str, value: &str) -> Result<i64, ParseError> {
    value
        .trim()
        .parse::<i64>()
        .map_err(|_| invalid_value(flag, value, "an integer"))
}

fn parse_bool_word(value: &str) -> Option<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "on" | "1" | "yes" | "enabled" => Some(true),
        "false" | "off" | "0" | "no" | "disabled" => Some(false),
        _ => None,
    }
}

fn schema_default_spec(opt: &OptionSchema) -> Option<SpecValue> {
    match opt.default? {
        DefaultValue::Bool(b) => Some(SpecValue::Bool(b)),
        DefaultValue::Int(i) => Some(SpecValue::Int(i)),
        DefaultValue::Float(f) => Some(SpecValue::Float(f)),
        DefaultValue::Str(s) => Some(SpecValue::Str(s.to_string())),
    }
}

fn probe_mlx_version(executable: &Path) -> Option<String> {
    const SCRIPT: &str = "import importlib.metadata as m; print(m.version('mlx-vlm'))";
    let mut child = Command::new(executable)
        .args(["-c", SCRIPT])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    let deadline = Instant::now() + Duration::from_secs(5);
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
    if !output.status.success() {
        return None;
    }
    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    if !output.stderr.is_empty() {
        text.push('\n');
        text.push_str(&String::from_utf8_lossy(&output.stderr));
    }
    super::extract_version(&text)
}

/// The compiled-in MLX-VLM adapter (VCG `v0.8.6`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MlxVlmAdapter;

impl MlxVlmAdapter {
    /// File name of the Python interpreter inside the backend directory.
    pub fn executable_file_name() -> &'static str {
        if cfg!(windows) { "python.exe" } else { "python" }
    }

    fn check_model_source(&self, profile: &Profile, workspace_root: &Path) -> Result<(), String> {
        if !platform_supported() {
            return Err(UNSUPPORTED_PLATFORM_MESSAGE.to_string());
        }
        let model = profile.model.as_str();
        if model.trim().is_empty() {
            return Err("Model is required.".to_string());
        }
        if model != model.trim() {
            return Err("Model path must not start or end with whitespace.".to_string());
        }
        let resolved = resolve_path(workspace_root, model);
        validate_mlx_snapshot(&resolved)
    }
}

impl Adapter for MlxVlmAdapter {
    fn id(&self) -> &'static str {
        ADAPTER_ID
    }

    fn engine(&self) -> &'static str {
        ENGINE
    }

    fn version(&self) -> &'static str {
        VERSION
    }

    fn executable_name(&self) -> &'static str {
        Self::executable_file_name()
    }

    fn resolve_executable(&self, backend_dir: Option<&Path>) -> Result<PathBuf, ExecutableError> {
        if !platform_supported() {
            return Err(ExecutableError::UnsupportedPlatform(
                UNSUPPORTED_PLATFORM_MESSAGE.to_string(),
            ));
        }
        super::resolve_executable_in(self.executable_name(), backend_dir)
    }

    fn detected_version(&self, executable: &Path) -> Option<String> {
        if !platform_supported() {
            return None;
        }
        probe_mlx_version(executable)
    }

    fn version_warning_for_status(&self, status: &super::VersionStatus) -> Option<String> {
        match status {
            super::VersionStatus::Mismatch { detected, expected } => Some(format!(
                "Runtime version {detected} differs from the guaranteed compatibility version {expected} — possible minor integration instability."
            )),
            super::VersionStatus::Unknown { expected } => Some(format!(
                "MLX-VLM version could not be detected (expected {expected}). Point the Local Backend directory to the bin folder of a Python venv with mlx-vlm installed."
            )),
            super::VersionStatus::Compatible { .. } => None,
        }
    }

    fn preset_options(&self, model: &str) -> BTreeMap<String, Value> {
        let mut out = BTreeMap::new();
        let name = Path::new(model)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(model)
            .to_ascii_lowercase();
        if name.contains("minicpm5") {
            // MiniCPM5 thinking-mode recommendations (OpenBMB) plus a bounded reasoning budget
            // that leaves headroom for the final answer before max_tokens is reached.
            out.insert("enable_thinking".to_string(), Value::Bool(true));
            out.insert("thinking_budget".to_string(), Value::from(512));
            out.insert("max_tokens".to_string(), Value::from(4096));
            out.insert("temperature".to_string(), Value::from(1.0));
            out.insert("top_p".to_string(), Value::from(0.95));
            out.insert("top_k".to_string(), Value::from(20));
            out.insert("min_p".to_string(), Value::from(0.0));
        }
        out
    }

    fn model_source_kind(&self) -> ModelSourceKind {
        ModelSourceKind::MlxSnapshot
    }

    fn supported_chat_params(&self) -> &'static [&'static str] {
        super::MLX_CHAT_PARAMS
    }

    fn option_schema(&self) -> &'static [OptionSchema] {
        OPTION_SCHEMA
    }

    fn validate_profile(
        &self,
        profile: &Profile,
        backend: &LocalBackend,
        workspace_root: &Path,
    ) -> Vec<ValidationIssue> {
        let mut issues = self.validate_options(&profile.options);
        if !self.accepts_id(&backend.adapter) {
            issues.push(ValidationIssue::error(
                "backend",
                format!(
                    "Local Backend uses adapter \"{}\", which is not compatible with \"{}\"",
                    backend.adapter,
                    self.id()
                ),
            ));
        }
        if let Err(message) = self.check_model_source(profile, workspace_root) {
            issues.push(ValidationIssue::error("model", message));
        }
        issues
    }

    fn check_model_available(&self, profile: &Profile, workspace_root: &Path) -> Result<(), String> {
        self.check_model_source(profile, workspace_root)
    }

    fn build_command(
        &self,
        profile: &Profile,
        backend: &LocalBackend,
        workspace_root: &Path,
    ) -> Result<LaunchCommand, CommandError> {
        for key in profile.options.keys() {
            if !OPTION_SCHEMA.iter().any(|s| s.key == key) {
                return Err(CommandError::UnknownOption(key.clone()));
            }
        }
        let dir = super::resolve_optional_directory(workspace_root, &backend.directory);
        let program = self
            .resolve_executable(dir.as_deref())
            .map_err(CommandError::Executable)?;

        let model_path = resolve_path(workspace_root, &profile.model);
        let mut args: Vec<String> = vec![
            "-m".to_string(),
            "mlx_vlm.server".to_string(),
            "--model".to_string(),
            model_path.to_string_lossy().into_owned(),
            "--host".to_string(),
            profile.host.clone(),
            "--port".to_string(),
            profile.port.to_string(),
        ];

        for opt in OPTION_SCHEMA {
            let Some(raw) = profile.options.get(opt.key) else {
                continue;
            };
            let value = opt.coerce(raw).map_err(|message| CommandError::InvalidOption {
                key: opt.key.to_string(),
                message,
            })?;
            if CHAT_ONLY_KEYS.contains(&opt.key) {
                continue;
            }
            match &value {
                OptionValue::Bool(true) => args.extend(opt.flag.iter().map(|s| s.to_string())),
                OptionValue::Bool(false) => {
                    if let Some(negated) = opt.negated {
                        args.extend(negated.iter().map(|s| s.to_string()));
                    }
                }
                other => {
                    args.extend(opt.flag.iter().map(|s| s.to_string()));
                    args.push(opt.format_cli(other));
                }
            }
        }

        args.extend(profile.extra_args.iter().cloned());
        Ok(LaunchCommand { program, args })
    }

    fn lifecycle(&self) -> Lifecycle {
        Lifecycle::mlx_vlm()
    }

    fn supports_chat(&self) -> bool {
        true
    }

    fn supports_tools(&self) -> bool {
        true
    }

    fn match_process_argv(
        &self,
        executable: &Path,
        argv: &[String],
        resolved_executable: &Path,
        cwd: Option<&Path>,
    ) -> Option<Vec<String>> {
        if argv.len() < 3 || argv.get(1).map(String::as_str) != Some("-m") || argv.get(2).map(String::as_str) != Some("mlx_vlm.server") {
            return None;
        }
        let same_exe = executable == resolved_executable
            || argv
                .first()
                .map(|p| PathBuf::from(spec::canonicalize_path(p, cwd)) == resolved_executable)
                .unwrap_or(false);
        same_exe.then(|| argv.to_vec())
    }

    fn parse_launch_spec(&self, argv: &[String], cwd: Option<&Path>) -> Result<LaunchSpec, ParseError> {
        self.parse_argv(argv, cwd)
    }
}

impl MlxVlmAdapter {
    /// Parses a `<python> -m mlx_vlm.server ...` command line into the canonical LaunchSpec.
    pub fn parse_argv(&self, argv: &[String], cwd: Option<&Path>) -> Result<LaunchSpec, ParseError> {
        let Some(first) = argv.first() else {
            return Err(ParseError::EmptyArgv);
        };
        let program = first.clone();
        let mut i = 1usize;
        if argv.get(1).map(String::as_str) == Some("-m")
            && argv.get(2).map(String::as_str) == Some("mlx_vlm.server")
        {
            i = 3;
        }

        let mut model: Option<String> = None;
        let mut host: Option<String> = None;
        let mut port: Option<u16> = None;
        let mut explicit: BTreeMap<&'static str, SpecValue> = BTreeMap::new();
        let mut extra_tokens: Vec<String> = Vec::new();

        while i < argv.len() {
            let token = argv[i].as_str();
            if token == "--" {
                extra_tokens.extend(argv[i + 1..].iter().cloned());
                break;
            }
            if !(token.starts_with('-') && token.len() > 1) {
                extra_tokens.push(token.to_string());
                i += 1;
                continue;
            }
            let (name, inline): (&str, Option<&str>) = match token.find('=') {
                Some(eq) => (&token[..eq], Some(&token[eq + 1..])),
                None => (token, None),
            };
            let take_value = |i: &mut usize| -> Result<String, ParseError> {
                if let Some(v) = inline {
                    *i += 1;
                    Ok(v.to_string())
                } else if *i + 1 < argv.len() {
                    let v = argv[*i + 1].clone();
                    *i += 2;
                    Ok(v)
                } else {
                    Err(ParseError::MissingValue { flag: name.to_string() })
                }
            };
            match name {
                "-m" | "--model" => {
                    model = Some(take_value(&mut i)?);
                }
                "--host" => {
                    let value = take_value(&mut i)?;
                    host = Some(spec::normalize_host_value(&value));
                }
                "--port" => {
                    let value = take_value(&mut i)?;
                    let parsed = value
                        .trim()
                        .parse::<u32>()
                        .ok()
                        .and_then(|p| u16::try_from(p).ok())
                        .filter(|p| *p >= 1)
                        .ok_or_else(|| {
                            invalid_value(name, &value, "a port number between 1 and 65535")
                        })?;
                    port = Some(parsed);
                }
                "--enable-thinking" => {
                    let value = match inline {
                        Some(v) => parse_bool_word(v)
                            .ok_or_else(|| invalid_value(name, v, "true or false"))?,
                        None => true,
                    };
                    explicit.insert("enable_thinking", SpecValue::Bool(value));
                    i += 1;
                }
                "--thinking-budget" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("thinking_budget", SpecValue::Int(parse_int(name, &value)?));
                }
                "--max-tokens" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("max_tokens", SpecValue::Int(parse_int(name, &value)?));
                }
                "--prefill-step-size" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("prefill_step_size", SpecValue::Int(parse_int(name, &value)?));
                }
                "--max-kv-size" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("max_kv_size", SpecValue::Int(parse_int(name, &value)?));
                }
                _ => {
                    extra_tokens.push(name.to_string());
                    if let Some(v) = inline {
                        extra_tokens.push(v.to_string());
                        i += 1;
                    } else {
                        i += 1;
                    }
                }
            }
        }

        let model = model.ok_or(ParseError::MissingModel)?;
        let canonical_model = spec::canonicalize_path(&model, cwd);
        let executable = PathBuf::from(spec::canonicalize_path(&program, cwd));

        let mut options: BTreeMap<String, SpecValue> = BTreeMap::new();
        for opt in OPTION_SCHEMA {
            if CHAT_ONLY_KEYS.contains(&opt.key) {
                continue;
            }
            let Some(value) = explicit.get(opt.key) else { continue };
            if schema_default_spec(opt).as_ref() == Some(value) {
                continue;
            }
            options.insert(opt.key.to_string(), value.clone());
        }

        Ok(LaunchSpec {
            adapter_id: ADAPTER_ID.to_string(),
            executable,
            model: canonical_model,
            host: host.unwrap_or_else(|| DEFAULT_HOST.to_string()),
            port: port.unwrap_or(DEFAULT_PORT),
            options,
            extra: spec::normalize_extra_tokens(&extra_tokens),
        })
    }
}

/// Option groups in declaration order.
pub fn option_groups() -> Vec<&'static str> {
    let mut groups: Vec<&'static str> = Vec::new();
    for opt in OPTION_SCHEMA {
        if !groups.contains(&opt.group) {
            groups.push(opt.group);
        }
    }
    groups
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models_scan::scan_mlx_model_directories;
    use crate::validation::Severity;
    use std::fs;

    fn make_snapshot(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"minicpm5_moe","architectures":["MiniCPM5MoEForCausalLM"]}"#,
        )
        .unwrap();
        fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
        fs::write(dir.join("tokenizer_config.json"), b"{}").unwrap();
        fs::write(dir.join("model.safetensors"), b"weights").unwrap();
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn temp_python_dir() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join(MlxVlmAdapter::executable_file_name());
        fs::write(
            &exe,
            "#!/bin/sh\nif [ \"$1\" = \"-c\" ]; then echo 0.8.6; exit 0; fi\nexit 0\n",
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        }
        dir
    }

    fn sample_backend(dir: &Path) -> LocalBackend {
        LocalBackend::new("mlx", "MLX-VLM (v0.8.6)", ADAPTER_ID, dir)
    }

    #[test]
    fn identity_schema_and_chat_params() {
        let a = MlxVlmAdapter;
        assert_eq!(a.id(), "mlx-vlm");
        assert_eq!(a.engine(), "MLX-VLM");
        assert_eq!(a.version(), "v0.8.6");
        assert_eq!(a.label(), "MLX-VLM (v0.8.6)");
        assert_eq!(a.model_source_kind(), ModelSourceKind::MlxSnapshot);
        assert_eq!(
            a.supported_chat_params(),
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
        assert!(a.supports_chat());
        assert!(!a.has_runtime_metrics());
        assert_eq!(a.lifecycle(), Lifecycle::mlx_vlm());
        assert_eq!(a.lifecycle().readiness, super::super::ReadinessProbe::JsonFieldTrue("model_ready"));
    }

    #[test]
    fn registry_includes_mlx_adapter() {
        let registry = super::super::AdapterRegistry::with_builtin();
        let mlx = registry.get("mlx-vlm").expect("mlx adapter");
        assert_eq!(mlx.id(), "mlx-vlm");
    }

    #[test]
    fn parse_and_build_roundtrip() {
        let _ws = tempfile::tempdir().unwrap();
        let ws = _ws.path();
        let model_dir = ws.join("models/minicpm5-15b-a2.5b-mlx");
        make_snapshot(&model_dir);
        let argv: Vec<String> = [
            "/bin/true",
            "-m",
            "mlx_vlm.server",
            "--model",
            model_dir.to_str().unwrap(),
            "--host",
            "localhost",
            "--port",
            "8092",
            "--enable-thinking",
            "--thinking-budget",
            "8192",
            "--max-tokens",
            "2048",
            "--prefill-step-size",
            "1024",
            "--max-kv-size",
            "65536",
            "--draft-model",
            "/tmp/draft",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let spec = MlxVlmAdapter.parse_argv(&argv, None).unwrap();
        assert_eq!(spec.adapter_id, ADAPTER_ID);
        assert_eq!(spec.host, "127.0.0.1");
        assert_eq!(spec.port, 8092);
        assert_eq!(spec.model, crate::adapter::spec::canonicalize_path(model_dir.to_str().unwrap(), None));
        assert_eq!(spec.options.get("enable_thinking"), Some(&SpecValue::Bool(true)));
        assert_eq!(spec.options.get("thinking_budget"), Some(&SpecValue::Int(8192)));
        assert_eq!(spec.options.get("max_tokens"), Some(&SpecValue::Int(2048)));
        assert_eq!(spec.options.get("prefill_step_size"), Some(&SpecValue::Int(1024)));
        assert_eq!(spec.options.get("max_kv_size"), Some(&SpecValue::Int(65536)));
        assert_eq!(spec.extra_args(), vec!["--draft-model", "/tmp/draft"]);

        // Defaults normalize away.
        let minimal: Vec<String> = [
            "/bin/true",
            "-m",
            "mlx_vlm.server",
            "--model",
            model_dir.to_str().unwrap(),
            "--enable-thinking=false",
            "--port",
            "8080",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let spec = MlxVlmAdapter.parse_argv(&minimal, None).unwrap();
        assert!(spec.options.is_empty());
        assert_eq!(spec.port, DEFAULT_PORT);
        assert_eq!(spec.host, DEFAULT_HOST);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn build_command_skips_chat_only_options_and_roundtrips() {
        let ws = tempfile::tempdir().unwrap();
        let bin = temp_python_dir();
        let model_dir = ws.path().join("models/minicpm5-mlx");
        make_snapshot(&model_dir);
        let backend = sample_backend(bin.path());
        let mut profile = Profile::new(
            "mlx-minicpm5",
            "MiniCPM5 MLX",
            ADAPTER_ID,
            "models/minicpm5-mlx",
            "127.0.0.1",
            8092,
        );
        profile.options.insert("enable_thinking".into(), Value::Bool(true));
        profile.options.insert("thinking_budget".into(), Value::from(8192));
        profile.options.insert("max_tokens".into(), Value::from(2048));
        profile.options.insert("temperature".into(), Value::from(1.0));
        profile.options.insert("top_p".into(), Value::from(0.95));
        profile.options.insert("top_k".into(), Value::from(20));
        profile.options.insert("min_p".into(), Value::from(0.0));

        let cmd = MlxVlmAdapter.build_command(&profile, &backend, ws.path()).unwrap();
        assert_eq!(cmd.program, bin.path().join(MlxVlmAdapter::executable_file_name()));
        assert_eq!(&cmd.args[..3], ["-m", "mlx_vlm.server", "--model"]);
        assert!(cmd.args.windows(5).any(|w| w == ["--enable-thinking", "--thinking-budget", "8192", "--max-tokens", "2048"]));
        assert!(!cmd.args.iter().any(|a| a == "--temperature"));
        assert!(!cmd.args.iter().any(|a| a == "--top-p"));
        assert!(!cmd.args.iter().any(|a| a == "--top-k"));
        assert!(!cmd.args.iter().any(|a| a == "--min-p"));
        let spec = MlxVlmAdapter.launch_spec(&profile, &backend, ws.path()).unwrap();
        assert_eq!(spec.options.get("enable_thinking"), Some(&SpecValue::Bool(true)));
        assert_eq!(spec.options.get("thinking_budget"), Some(&SpecValue::Int(8192)));
        assert!(spec.options.get("temperature").is_none());
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn version_probe_and_process_matching() {
        let bin = temp_python_dir();
        let exe = bin.path().join(MlxVlmAdapter::executable_file_name());
        assert_eq!(MlxVlmAdapter.detected_version(&exe), Some("v0.8.6".to_string()));
        let resolved = std::fs::canonicalize(&exe).unwrap();
        let argv: Vec<String> = [
            exe.to_str().unwrap(),
            "-m",
            "mlx_vlm.server",
            "--model",
            "/models/x",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        assert!(MlxVlmAdapter
            .match_process_argv(&resolved, &argv, &resolved, None)
            .is_some());
        let other = vec!["/usr/bin/python3".to_string(), "-m".into(), "http.server".into()];
        assert!(MlxVlmAdapter.match_process_argv(&resolved, &other, &resolved, None).is_none());
    }

    #[test]
    fn model_validation_and_preset() {
        let ws = tempfile::tempdir().unwrap();
        let model_dir = ws.path().join("models/minicpm5-15b-mlx");
        make_snapshot(&model_dir);
        let backend = sample_backend(ws.path());
        let profile = Profile::new(
            "p",
            "P",
            ADAPTER_ID,
            "models/minicpm5-15b-mlx",
            "127.0.0.1",
            8092,
        );
        let issues = MlxVlmAdapter.validate_profile(&profile, &backend, ws.path());
        assert!(!issues.iter().any(|i| i.is_error()), "{issues:?}");
        assert!(MlxVlmAdapter.check_model_available(&profile, ws.path()).is_ok());

        let missing = Profile::new("p2", "P2", ADAPTER_ID, "models/missing", "127.0.0.1", 8092);
        let issues = MlxVlmAdapter.validate_profile(&missing, &backend, ws.path());
        assert!(issues.iter().any(|i| i.field == "model" && i.severity == Severity::Error));

        let presets = MlxVlmAdapter.preset_options("models/minicpm5-15b-mlx");
        assert_eq!(presets.get("enable_thinking"), Some(&Value::Bool(true)));
        assert_eq!(presets.get("thinking_budget"), Some(&Value::from(512)));
        assert_eq!(presets.get("max_tokens"), Some(&Value::from(4096)));
        assert_eq!(presets.get("temperature"), Some(&Value::from(1.0)));
        assert!(MlxVlmAdapter.preset_options("models/other-mlx").is_empty());

        let scanned = scan_mlx_model_directories(ws.path(), &[PathBuf::from("models")]);
        assert_eq!(scanned.len(), 1);
    }
}
