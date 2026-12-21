//! Compiled-in adapter for llama.cpp `v1.1.1-dev` (SPEC §7).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::Value;

use super::spec::{self, LaunchSpec, ParseError, SpecValue};
use super::{
    Adapter, CommandError, DefaultValue, ExecutableError, LaunchCommand, Lifecycle, OptionKind,
    OptionSchema, OptionValue,
};
use crate::model::{resolve_path, LocalBackend, Profile};
use crate::validation::ValidationIssue;

/// Default host of `llama-server` when `--host` is omitted.
pub const DEFAULT_HOST: &str = "127.0.0.1";
/// Default port of `llama-server` v1.1.1-dev when `--port` is omitted (`--help`: default 9931).
pub const DEFAULT_PORT: u16 = 9931;

/// Stable adapter id.
pub const ADAPTER_ID: &str = "llama.cpp@v1.1.1-dev";
/// Engine name.
pub const ENGINE: &str = "llama.cpp";
/// Engine version this adapter is coupled to (matches the lab build `1.1.1-dev`, commit e1d0e16).
pub const VERSION: &str = "v1.1.1-dev";

/// Readiness probe (SPEC §7): `GET /health`, `200` = ready, connection refused / any other
/// status while the process is alive = still starting.
pub const HEALTH_PATH: &str = "/health";
/// Health polling cadence while starting (about every 2 s, SPEC §6.2).
pub const PROBE_INTERVAL: Duration = Duration::from_secs(2);
/// Timeout of one probe request.
pub const PROBE_TIMEOUT: Duration = Duration::from_millis(1500);
/// Startup timeout: a process that is not ready within 120 s is terminated and reported as error.
pub const STARTUP_TIMEOUT: Duration = Duration::from_secs(120);
/// Graceful stop: SIGTERM/terminate, wait up to 10 s, then forced kill.
pub const STOP_GRACE: Duration = Duration::from_secs(10);

const GROUP_SERVER: &str = "Server";
const GROUP_SAMPLING: &str = "Sampling defaults";

const FLASH_ATTN_VALUES: &[&str] = &["auto", "on", "off"];
const REASONING_FORMAT_VALUES: &[&str] = &["auto", "none", "deepseek", "deepseek-legacy"];

const FLAG_ALIAS: &[&str] = &["--alias"];
const FLAG_CTX_SIZE: &[&str] = &["-c"];
const FLAG_N_GPU_LAYERS: &[&str] = &["-ngl"];
const FLAG_FLASH_ATTN: &[&str] = &["-fa"];
const FLAG_JINJA: &[&str] = &["--jinja"];
const FLAG_NO_JINJA: &[&str] = &["--no-jinja"];
const FLAG_REASONING_FORMAT: &[&str] = &["--reasoning-format"];
const FLAG_PARALLEL: &[&str] = &["-np"];
const FLAG_THREADS: &[&str] = &["-t"];
const FLAG_THREADS_BATCH: &[&str] = &["-tb"];
const FLAG_BATCH_SIZE: &[&str] = &["-b"];
const FLAG_UBATCH_SIZE: &[&str] = &["-ub"];
/// llama.cpp 1.1.1-dev replaced the old `--mlock` switch with `-lm mlock`
/// (`--mlock` is rejected with "invalid argument" by the v1.1.1-dev binary).
const FLAG_MLOCK: &[&str] = &["-lm", "mlock"];
const FLAG_METRICS: &[&str] = &["--metrics"];
const FLAG_TEMP: &[&str] = &["--temp"];
const FLAG_TOP_P: &[&str] = &["--top-p"];
const FLAG_TOP_K: &[&str] = &["--top-k"];
const FLAG_MIN_P: &[&str] = &["--min-p"];
const FLAG_REPEAT_PENALTY: &[&str] = &["--repeat-penalty"];

/// Common options in form and command-line order.
static OPTION_SCHEMA: &[OptionSchema] = &[
    // ----- Server -----
    OptionSchema {
        key: "alias",
        label: "Alias",
        cli: "-a, --alias",
        group: GROUP_SERVER,
        kind: OptionKind::String { max_len: 256 },
        default: None,
        flag: FLAG_ALIAS,
        negated: None,
        help: "Model name exposed by the API (comma-separated aliases allowed).",
    },
    OptionSchema {
        key: "ctx_size",
        label: "Context size",
        cli: "-c, --ctx-size",
        group: GROUP_SERVER,
        kind: OptionKind::Int { min: 0, max: 100_000_000 },
        default: Some(DefaultValue::Int(0)),
        flag: FLAG_CTX_SIZE,
        negated: None,
        help: "Size of the prompt context in tokens (0 = loaded from the model).",
    },
    OptionSchema {
        key: "n_gpu_layers",
        label: "GPU layers",
        cli: "-ngl, --n-gpu-layers",
        group: GROUP_SERVER,
        kind: OptionKind::Int { min: 0, max: 100_000 },
        default: None,
        flag: FLAG_N_GPU_LAYERS,
        negated: None,
        help: "Number of layers to offload to the GPU. Leave empty for the engine default (auto), or set 99 to offload (almost) everything.",
    },
    OptionSchema {
        key: "flash_attn",
        label: "Flash attention",
        cli: "-fa, --flash-attn",
        group: GROUP_SERVER,
        kind: OptionKind::Enum { values: FLASH_ATTN_VALUES, accept_bool: true },
        default: Some(DefaultValue::Str("auto")),
        flag: FLAG_FLASH_ATTN,
        negated: None,
        help: "Flash Attention mode. JSON booleans are accepted too (true = on, false = off).",
    },
    OptionSchema {
        key: "jinja",
        label: "Jinja chat template",
        cli: "--jinja, --no-jinja",
        group: GROUP_SERVER,
        kind: OptionKind::Bool,
        default: Some(DefaultValue::Bool(true)),
        flag: FLAG_JINJA,
        negated: Some(FLAG_NO_JINJA),
        help: "Use the model's Jinja chat template. Enabled by default in llama.cpp 1.1.1-dev; set to off to emit --no-jinja.",
    },
    OptionSchema {
        key: "reasoning_format",
        label: "Reasoning format",
        cli: "--reasoning-format",
        group: GROUP_SERVER,
        kind: OptionKind::Enum { values: REASONING_FORMAT_VALUES, accept_bool: false },
        default: Some(DefaultValue::Str("auto")),
        flag: FLAG_REASONING_FORMAT,
        negated: None,
        help: "How reasoning/thinking tags are returned in chat responses (deepseek puts them in reasoning_content).",
    },
    OptionSchema {
        key: "parallel",
        label: "Parallel slots",
        cli: "-np, --parallel",
        group: GROUP_SERVER,
        kind: OptionKind::Int { min: -1, max: 1024 },
        default: Some(DefaultValue::Int(-1)),
        flag: FLAG_PARALLEL,
        negated: None,
        help: "Number of parallel server slots (-1 = auto).",
    },
    OptionSchema {
        key: "threads",
        label: "Threads",
        cli: "-t, --threads",
        group: GROUP_SERVER,
        kind: OptionKind::Int { min: -1, max: 1024 },
        default: Some(DefaultValue::Int(-1)),
        flag: FLAG_THREADS,
        negated: None,
        help: "CPU threads used during generation (-1 = auto).",
    },
    OptionSchema {
        key: "threads_batch",
        label: "Batch threads",
        cli: "-tb, --threads-batch",
        group: GROUP_SERVER,
        kind: OptionKind::Int { min: -1, max: 1024 },
        default: None,
        flag: FLAG_THREADS_BATCH,
        negated: None,
        help: "CPU threads used during batch and prompt processing. Leave empty for the same as threads.",
    },
    OptionSchema {
        key: "batch_size",
        label: "Batch size",
        cli: "-b, --batch-size",
        group: GROUP_SERVER,
        kind: OptionKind::Int { min: 1, max: 1_000_000 },
        default: Some(DefaultValue::Int(2048)),
        flag: FLAG_BATCH_SIZE,
        negated: None,
        help: "Logical maximum batch size.",
    },
    OptionSchema {
        key: "ubatch_size",
        label: "Micro-batch size",
        cli: "-ub, --ubatch-size",
        group: GROUP_SERVER,
        kind: OptionKind::Int { min: 1, max: 1_000_000 },
        default: Some(DefaultValue::Int(512)),
        flag: FLAG_UBATCH_SIZE,
        negated: None,
        help: "Physical maximum micro-batch size.",
    },
    OptionSchema {
        key: "mlock",
        label: "Lock model in RAM",
        cli: "-lm mlock",
        group: GROUP_SERVER,
        kind: OptionKind::Bool,
        default: Some(DefaultValue::Bool(false)),
        flag: FLAG_MLOCK,
        negated: None,
        help: "Keep the model weights in RAM instead of swapping. Emits -lm mlock (llama.cpp 1.1.1-dev has no --mlock switch).",
    },
    OptionSchema {
        key: "metrics",
        label: "Metrics endpoint",
        cli: "--metrics",
        group: GROUP_SERVER,
        kind: OptionKind::Bool,
        default: Some(DefaultValue::Bool(false)),
        flag: FLAG_METRICS,
        negated: None,
        help: "Expose Prometheus-compatible metrics at /metrics.",
    },
    // ----- Sampling defaults -----
    OptionSchema {
        key: "temperature",
        label: "Temperature",
        cli: "--temp, --temperature",
        group: GROUP_SAMPLING,
        kind: OptionKind::Float { min: 0.0, max: 5.0 },
        default: Some(DefaultValue::Float(0.80)),
        flag: FLAG_TEMP,
        negated: None,
        help: "Sampling temperature (higher = more random).",
    },
    OptionSchema {
        key: "top_p",
        label: "Top-p",
        cli: "--top-p",
        group: GROUP_SAMPLING,
        kind: OptionKind::Float { min: 0.0, max: 1.0 },
        default: Some(DefaultValue::Float(0.95)),
        flag: FLAG_TOP_P,
        negated: None,
        help: "Nucleus sampling probability threshold (1.0 = disabled).",
    },
    OptionSchema {
        key: "top_k",
        label: "Top-k",
        cli: "--top-k",
        group: GROUP_SAMPLING,
        kind: OptionKind::Int { min: 0, max: 1_000_000 },
        default: Some(DefaultValue::Int(40)),
        flag: FLAG_TOP_K,
        negated: None,
        help: "Keep only the k most likely tokens (0 = disabled).",
    },
    OptionSchema {
        key: "min_p",
        label: "Min-p",
        cli: "--min-p",
        group: GROUP_SAMPLING,
        kind: OptionKind::Float { min: 0.0, max: 1.0 },
        default: Some(DefaultValue::Float(0.05)),
        flag: FLAG_MIN_P,
        negated: None,
        help: "Minimum probability relative to the most likely token (0.0 = disabled).",
    },
    OptionSchema {
        key: "repeat_penalty",
        label: "Repeat penalty",
        cli: "--repeat-penalty",
        group: GROUP_SAMPLING,
        kind: OptionKind::Float { min: 0.0, max: 10.0 },
        default: Some(DefaultValue::Float(1.0)),
        flag: FLAG_REPEAT_PENALTY,
        negated: None,
        help: "Penalty applied to repeated tokens (1.0 = disabled).",
    },
];

/// The compiled-in llama.cpp adapter (`llama.cpp@v1.1.1-dev`).
#[derive(Debug, Clone, Copy, Default)]
pub struct LlamaCppAdapter;

impl LlamaCppAdapter {
    /// File name of the engine executable for the current platform.
    pub fn executable_file_name() -> &'static str {
        if cfg!(windows) { "llama-server.exe" } else { "llama-server" }
    }

    /// Parses a `llama-server` command line (`argv[0]` = executable) into the canonical
    /// [`LaunchSpec`] (SPEC §4.5, §7):
    ///
    /// * base: `-m/--model`, `--host` (default 127.0.0.1), `--port` (default 9931);
    /// * schema options with every documented alias (`-a/--alias`, `-c/--ctx-size`,
    ///   `-ngl/--n-gpu-layers/--gpu-layers`, `-fa/--flash-attn [on|off|auto]` incl. bare
    ///   `-fa`, `--jinja/--no-jinja`, `--reasoning-format`, `-np/--parallel`,
    ///   `-t/--threads`, `-tb/--threads-batch`, `-b/--batch-size`, `-ub/--ubatch-size`,
    ///   `-lm mlock`, legacy `--mlock`, `--metrics`, `--temp/--temperature`, `--top-p`,
    ///   `--top-k`, `--min-p`, `--repeat-penalty`);
    /// * `--flag=value` and `--flag value` are equivalent; repeated flags use the last value;
    /// * explicit values equal to the engine default are normalized away;
    /// * every other token is kept as normalized `extra` (sorted items, values preserved).
    pub fn parse_argv(&self, argv: &[String], cwd: Option<&Path>) -> Result<LaunchSpec, ParseError> {
        let Some(program) = argv.first() else {
            return Err(ParseError::EmptyArgv);
        };
        let mut model: Option<String> = None;
        let mut host: Option<String> = None;
        let mut port: Option<u16> = None;
        let mut explicit: BTreeMap<&'static str, SpecValue> = BTreeMap::new();
        let mut extra_tokens: Vec<String> = Vec::new();

        let mut i = 1;
        while i < argv.len() {
            let token = argv[i].as_str();
            if token == "--" {
                extra_tokens.extend(argv[i + 1..].iter().cloned());
                break;
            }
            let (name, inline): (&str, Option<&str>) = if token.starts_with('-') && token.len() > 1 {
                match token.find('=') {
                    Some(eq) => (&token[..eq], Some(&token[eq + 1..])),
                    None => (token, None),
                }
            } else {
                extra_tokens.push(token.to_string());
                i += 1;
                continue;
            };

            // `i` is the index of the current token; `take_value` advances it.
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
                // ----- base profile fields -----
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
                        .ok_or_else(|| invalid_value(name, &value, "a port number between 1 and 65535"))?;
                    port = Some(parsed);
                }

                // ----- common options -----
                "-a" | "--alias" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("alias", SpecValue::Str(value));
                }
                "-c" | "--ctx-size" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("ctx_size", SpecValue::Int(parse_int(name, &value)?));
                }
                "-ngl" | "--n-gpu-layers" | "--gpu-layers" => {
                    let value = take_value(&mut i)?;
                    let lower = value.to_ascii_lowercase();
                    if lower == "auto" || lower == "all" {
                        explicit.insert("n_gpu_layers", SpecValue::Str(lower));
                    } else {
                        explicit.insert("n_gpu_layers", SpecValue::Int(parse_int(name, &value)?));
                    }
                }
                "-fa" | "--flash-attn" => {
                    // Optional value: `[on|off|auto]`; a bare `-fa` means `on` (old style).
                    let value: Option<String> = if let Some(v) = inline {
                        i += 1;
                        Some(v.to_string())
                    } else if i + 1 < argv.len() {
                        let next = argv[i + 1].as_str();
                        let lower = next.to_ascii_lowercase();
                        if matches!(lower.as_str(), "on" | "off" | "auto" | "true" | "false" | "1" | "0") {
                            i += 2;
                            Some(next.to_string())
                        } else if looks_like_flag(next) {
                            i += 1;
                            None
                        } else {
                            return Err(invalid_value(name, next, "'on', 'off' or 'auto'"));
                        }
                    } else {
                        i += 1;
                        None
                    };
                    let mode = match value.as_deref().map(str::to_ascii_lowercase).as_deref() {
                        None | Some("on") | Some("true") | Some("1") => "on",
                        Some("off") | Some("false") | Some("0") => "off",
                        _ => "auto",
                    };
                    explicit.insert("flash_attn", SpecValue::Str(mode.to_string()));
                }
                "--jinja" => {
                    let value = match inline {
                        Some(v) => parse_bool_word(v).ok_or_else(|| invalid_value(name, v, "true or false"))?,
                        None => true,
                    };
                    explicit.insert("jinja", SpecValue::Bool(value));
                    i += 1;
                }
                "--no-jinja" => {
                    let value = match inline {
                        Some(v) => !parse_bool_word(v).ok_or_else(|| invalid_value(name, v, "true or false"))?,
                        None => false,
                    };
                    explicit.insert("jinja", SpecValue::Bool(value));
                    i += 1;
                }
                "--reasoning-format" => {
                    let value = take_value(&mut i)?;
                    let lower = value.to_ascii_lowercase();
                    if !REASONING_FORMAT_VALUES.contains(&lower.as_str()) {
                        return Err(invalid_value(name, &value, &REASONING_FORMAT_VALUES.join(", ")));
                    }
                    explicit.insert("reasoning_format", SpecValue::Str(lower));
                }
                "-np" | "--parallel" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("parallel", SpecValue::Int(parse_int(name, &value)?));
                }
                "-t" | "--threads" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("threads", SpecValue::Int(parse_int(name, &value)?));
                }
                "-tb" | "--threads-batch" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("threads_batch", SpecValue::Int(parse_int(name, &value)?));
                }
                "-b" | "--batch-size" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("batch_size", SpecValue::Int(parse_int(name, &value)?));
                }
                "-ub" | "--ubatch-size" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("ubatch_size", SpecValue::Int(parse_int(name, &value)?));
                }
                "-lm" | "--load-mode" => {
                    let value = take_value(&mut i)?;
                    let locked = match value.to_ascii_lowercase().as_str() {
                        "mlock" | "mmap+mlock" => true,
                        "auto" | "none" | "mmap" | "dio" => false,
                        _ => {
                            return Err(invalid_value(
                                name,
                                &value,
                                "one of auto, none, mmap, mlock, mmap+mlock, dio",
                            ));
                        }
                    };
                    explicit.insert("mlock", SpecValue::Bool(locked));
                }
                "--mlock" | "--no-mlock" => {
                    let base = name == "--mlock";
                    let value = match inline {
                        Some(v) => {
                            let parsed = parse_bool_word(v).ok_or_else(|| invalid_value(name, v, "true or false"))?;
                            if base { parsed } else { !parsed }
                        }
                        None => base,
                    };
                    explicit.insert("mlock", SpecValue::Bool(value));
                    i += 1;
                }
                "--metrics" | "--no-metrics" => {
                    let base = name == "--metrics";
                    let value = match inline {
                        Some(v) => {
                            let parsed = parse_bool_word(v).ok_or_else(|| invalid_value(name, v, "true or false"))?;
                            if base { parsed } else { !parsed }
                        }
                        None => base,
                    };
                    explicit.insert("metrics", SpecValue::Bool(value));
                    i += 1;
                }
                "--temp" | "--temperature" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("temperature", SpecValue::Float(parse_float(name, &value)?));
                }
                "--top-p" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("top_p", SpecValue::Float(parse_float(name, &value)?));
                }
                "--top-k" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("top_k", SpecValue::Int(parse_int(name, &value)?));
                }
                "--min-p" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("min_p", SpecValue::Float(parse_float(name, &value)?));
                }
                "--repeat-penalty" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("repeat_penalty", SpecValue::Float(parse_float(name, &value)?));
                }

                // ----- unknown / remaining arguments: kept, normalized later -----
                _ => {
                    extra_tokens.push(name.to_string());
                    if let Some(v) = inline {
                        extra_tokens.push(v.to_string());
                    }
                    i += 1;
                }
            }
        }

        let model = model.ok_or(ParseError::MissingModel)?;
        let executable = PathBuf::from(spec::canonicalize_path(program, cwd));
        let canonical_model = spec::canonicalize_path(&model, cwd);

        // Defaults normalization: an explicit value equal to the engine default is the same
        // as omitting the option, so only effective non-default values remain.
        let mut options = BTreeMap::new();
        for opt in OPTION_SCHEMA {
            let Some(value) = explicit.get(opt.key) else { continue };
            if opt.key == "n_gpu_layers" && value == &SpecValue::Str("auto".to_string()) {
                // `-ngl auto` is the engine default (same as omitting the flag).
                continue;
            }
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

fn looks_like_flag(token: &str) -> bool {
    token.starts_with('-') && token.len() > 1
}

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

fn parse_float(flag: &str, value: &str) -> Result<f64, ParseError> {
    match value.trim().parse::<f64>() {
        Ok(v) if v.is_finite() => Ok(v),
        _ => Err(invalid_value(flag, value, "a number")),
    }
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

impl Adapter for LlamaCppAdapter {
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

    fn resolve_executable(&self, backend_dir: &Path) -> Result<PathBuf, ExecutableError> {
        let dir_meta = match fs::metadata(backend_dir) {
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

        let exe_name = self.executable_name();
        let candidate = backend_dir.join(exe_name);
        let exe_meta = match fs::metadata(&candidate) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(ExecutableError::ExecutableNotFound {
                    directory: backend_dir.to_path_buf(),
                    executable: exe_name.to_string(),
                });
            }
            Err(e) => {
                return Err(ExecutableError::Io {
                    path: candidate,
                    message: e.to_string(),
                });
            }
        };
        if !exe_meta.is_file() {
            return Err(ExecutableError::ExecutableNotFound {
                directory: backend_dir.to_path_buf(),
                executable: exe_name.to_string(),
            });
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if exe_meta.permissions().mode() & 0o111 == 0 {
                return Err(ExecutableError::NotExecutable(candidate));
            }
        }
        Ok(candidate)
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

        if backend.adapter != self.id() {
            issues.push(ValidationIssue::error(
                "backend",
                format!(
                    "Local Backend uses adapter \"{}\", which is not compatible with \"{}\"",
                    backend.adapter,
                    self.id()
                ),
            ));
        }

        let model = profile.model.as_str();
        if model.trim().is_empty() {
            issues.push(ValidationIssue::error("model", "Model is required."));
        } else if model != model.trim() {
            issues.push(ValidationIssue::error(
                "model",
                "Model path must not start or end with whitespace.",
            ));
        } else {
            let resolved = resolve_path(workspace_root, model);
            match fs::metadata(&resolved) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    issues.push(ValidationIssue::warning(
                        "model",
                        format!(
                            "Model file does not exist (required to start): {}",
                            resolved.display()
                        ),
                    ));
                }
                Err(e) => issues.push(ValidationIssue::error(
                    "model",
                    format!("Cannot access model file {}: {e}", resolved.display()),
                )),
                Ok(meta) if meta.is_dir() => issues.push(ValidationIssue::error(
                    "model",
                    format!(
                        "Model path is a directory, expected a .gguf file: {}",
                        resolved.display()
                    ),
                )),
                Ok(_) => {
                    let is_gguf = resolved
                        .extension()
                        .map(|e| e.to_string_lossy().eq_ignore_ascii_case("gguf"))
                        .unwrap_or(false);
                    if !is_gguf {
                        issues.push(ValidationIssue::error(
                            "model",
                            format!(
                                "Model file must have the .gguf extension: {}",
                                resolved.display()
                            ),
                        ));
                    }
                }
            }
        }
        issues
    }

    fn build_command(
        &self,
        profile: &Profile,
        backend: &LocalBackend,
        workspace_root: &Path,
    ) -> Result<LaunchCommand, CommandError> {
        // Reject unknown keys first so the error is deterministic (BTreeMap = sorted keys).
        for key in profile.options.keys() {
            if !OPTION_SCHEMA.iter().any(|s| s.key == key) {
                return Err(CommandError::UnknownOption(key.clone()));
            }
        }

        let program = self
            .resolve_executable(&resolve_path(workspace_root, &backend.directory))
            .map_err(CommandError::Executable)?;

        let mut args: Vec<String> = Vec::new();
        let push = |args: &mut Vec<String>, s: &str| args.push(s.to_string());

        // Base arguments: -m <model> --host <host> --port <port>
        let model_path = resolve_path(workspace_root, &profile.model);
        push(&mut args, "-m");
        push(&mut args, &model_path.to_string_lossy());
        push(&mut args, "--host");
        push(&mut args, &profile.host);
        push(&mut args, "--port");
        push(&mut args, &profile.port.to_string());

        // Common options in schema order. A key present in `options` is always emitted;
        // absent keys are left to the engine default.
        for opt in OPTION_SCHEMA {
            let Some(raw) = profile.options.get(opt.key) else {
                continue;
            };
            let value = opt.coerce(raw).map_err(|message| CommandError::InvalidOption {
                key: opt.key.to_string(),
                message,
            })?;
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

        // Extra arguments are appended verbatim, in order, without reinterpretation.
        args.extend(profile.extra_args.iter().cloned());

        Ok(LaunchCommand { program, args })
    }

    fn lifecycle(&self) -> Lifecycle {
        Lifecycle::llama_cpp()
    }

    /// llama.cpp exposes the OpenAI-compatible `POST /v1/chat/completions` endpoint (SPEC §7).
    fn supports_chat(&self) -> bool {
        true
    }

    fn parse_launch_spec(&self, argv: &[String], cwd: Option<&Path>) -> Result<LaunchSpec, ParseError> {
        self.parse_argv(argv, cwd)
    }
}

/// Helper used by the UI: groups of the option schema in declaration order.
pub fn option_groups() -> Vec<&'static str> {
    let mut groups: Vec<&'static str> = Vec::new();
    for opt in OPTION_SCHEMA {
        if !groups.contains(&opt.group) {
            groups.push(opt.group);
        }
    }
    groups
}

/// Builds a `profile.options` map from typed entries (used in tests and helper code).
pub fn options_from_pairs(pairs: impl IntoIterator<Item = (&'static str, Value)>) -> BTreeMap<String, Value> {
    pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::validation::Severity;

    fn temp_dir_with_exe() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join(LlamaCppAdapter::executable_file_name());
        fs::write(&exe, b"#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        }
        dir
    }

    fn sample_backend(dir: &Path) -> LocalBackend {
        LocalBackend::new("llama-cpp", "llama.cpp (v1.1.1-dev)", ADAPTER_ID, dir)
    }

    #[test]
    fn identity_and_label() {
        let a = LlamaCppAdapter;
        assert_eq!(a.id(), "llama.cpp@v1.1.1-dev");
        assert_eq!(a.label(), "llama.cpp (v1.1.1-dev)");
        assert_eq!(a.executable_name(), LlamaCppAdapter::executable_file_name());
    }

    #[test]
    fn schema_keys_match_spec() {
        let keys: Vec<&str> = OPTION_SCHEMA.iter().map(|o| o.key).collect();
        assert_eq!(
            keys,
            vec![
                "alias",
                "ctx_size",
                "n_gpu_layers",
                "flash_attn",
                "jinja",
                "reasoning_format",
                "parallel",
                "threads",
                "threads_batch",
                "batch_size",
                "ubatch_size",
                "mlock",
                "metrics",
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "repeat_penalty",
            ]
        );
        assert_eq!(option_groups(), vec!["Server", "Sampling defaults"]);
        // Keys are unique and each group is declared before it is used contiguously.
        let mut seen = std::collections::HashSet::new();
        for opt in OPTION_SCHEMA {
            assert!(seen.insert(opt.key), "duplicate key {}", opt.key);
            assert!(!opt.label.is_empty() && !opt.cli.is_empty() && !opt.help.is_empty());
        }
    }

    #[test]
    fn resolve_executable_errors() {
        let a = LlamaCppAdapter;
        let dir = tempfile::tempdir().unwrap();

        let missing = dir.path().join("nope");
        assert!(matches!(
            a.resolve_executable(&missing),
            Err(ExecutableError::DirectoryMissing(_))
        ));

        let file = dir.path().join("file.txt");
        fs::write(&file, "x").unwrap();
        assert!(matches!(a.resolve_executable(&file), Err(ExecutableError::NotADirectory(_))));

        let err = a.resolve_executable(dir.path()).unwrap_err();
        match &err {
            ExecutableError::ExecutableNotFound { executable, .. } => {
                assert_eq!(executable, LlamaCppAdapter::executable_file_name());
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert!(err.to_string().contains("not found"));
    }

    #[cfg(unix)]
    #[test]
    fn resolve_executable_requires_execute_permission() {
        use std::os::unix::fs::PermissionsExt;
        let a = LlamaCppAdapter;
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join(LlamaCppAdapter::executable_file_name());
        fs::write(&exe, "binary").unwrap();
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o644)).unwrap();
        assert_eq!(a.resolve_executable(dir.path()), Err(ExecutableError::NotExecutable(exe.clone())));
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(a.resolve_executable(dir.path()), Ok(exe));
    }

    #[test]
    fn build_command_full_example() {
        let dir = temp_dir_with_exe();
        let backend = sample_backend(dir.path());
        let model_dir = tempfile::tempdir().unwrap();
        let model = model_dir.path().join("MiniCPM5.gguf");
        fs::write(&model, b"gguf").unwrap();

        let mut profile = Profile::new(
            "minicpm5-15b-uncensored",
            "MiniCPM5 15B Uncensored",
            "llama-cpp",
            model.to_string_lossy(),
            "127.0.0.1",
            8084,
        );
        profile.options = options_from_pairs([
            ("alias", serde_json::json!("minicpm5-15b-uncensored")),
            ("ctx_size", serde_json::json!(131072)),
            ("n_gpu_layers", serde_json::json!(99)),
            ("flash_attn", serde_json::json!("on")),
            ("jinja", serde_json::json!(true)),
            ("reasoning_format", serde_json::json!("deepseek")),
            ("temperature", serde_json::json!(1.0)),
            ("top_p", serde_json::json!(0.95)),
            ("top_k", serde_json::json!(20)),
            ("parallel", serde_json::json!(1)),
            ("threads", serde_json::json!(10)),
            ("threads_batch", serde_json::json!(10)),
            ("batch_size", serde_json::json!(2048)),
            ("ubatch_size", serde_json::json!(512)),
            ("mlock", serde_json::json!(true)),
            ("metrics", serde_json::json!(true)),
        ]);
        profile.extra_args = vec!["--verbose".into(), "--cache-type-k".into(), "q8_0".into()];

        let cmd = LlamaCppAdapter
            .build_command(&profile, &backend, model_dir.path())
            .unwrap();
        let exe = dir.path().join(LlamaCppAdapter::executable_file_name());
        assert_eq!(cmd.program, exe);
        assert_eq!(
            cmd.args,
            vec![
                "-m",
                model.to_str().unwrap(),
                "--host",
                "127.0.0.1",
                "--port",
                "8084",
                "--alias",
                "minicpm5-15b-uncensored",
                "-c",
                "131072",
                "-ngl",
                "99",
                "-fa",
                "on",
                "--jinja",
                "--reasoning-format",
                "deepseek",
                "-np",
                "1",
                "-t",
                "10",
                "-tb",
                "10",
                "-b",
                "2048",
                "-ub",
                "512",
                "-lm",
                "mlock",
                "--metrics",
                "--temp",
                "1.0",
                "--top-p",
                "0.95",
                "--top-k",
                "20",
                "--verbose",
                "--cache-type-k",
                "q8_0",
            ]
        );
        // Deterministic: same inputs, same argv.
        let again = LlamaCppAdapter
            .build_command(&profile, &backend, model_dir.path())
            .unwrap();
        assert_eq!(cmd, again);
    }

    #[test]
    fn build_command_minimal_and_boolean_negation() {
        let dir = temp_dir_with_exe();
        let backend = sample_backend(dir.path());
        let profile = Profile::new("p", "P", "llama-cpp", "/models/m.gguf", "127.0.0.1", 8080);
        let cmd = LlamaCppAdapter.build_command(&profile, &backend, Path::new("/ws")).unwrap();
        assert_eq!(
            cmd.args,
            vec!["-m", "/models/m.gguf", "--host", "127.0.0.1", "--port", "8080"]
        );

        let mut p2 = profile.clone();
        p2.options = options_from_pairs([
            ("jinja", serde_json::json!(false)),
            ("mlock", serde_json::json!(false)),
            ("metrics", serde_json::json!(false)),
            ("flash_attn", serde_json::json!(false)),
        ]);
        let cmd2 = LlamaCppAdapter.build_command(&p2, &backend, Path::new("/ws")).unwrap();
        assert_eq!(
            cmd2.args,
            vec![
                "-m", "/models/m.gguf", "--host", "127.0.0.1", "--port", "8080", "-fa", "off",
                "--no-jinja"
            ]
        );
    }

    #[test]
    fn build_command_relative_paths_resolve_against_workspace() {
        let root = tempfile::tempdir().unwrap();
        let bin = root.path().join("llama.cpp/bin");
        fs::create_dir_all(&bin).unwrap();
        let exe = bin.join(LlamaCppAdapter::executable_file_name());
        fs::write(&exe, "x").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let backend = sample_backend(Path::new("llama.cpp/bin"));
        let profile = Profile::new("p", "P", "llama-cpp", "models/x.gguf", "127.0.0.1", 8080);
        let cmd = LlamaCppAdapter.build_command(&profile, &backend, root.path()).unwrap();
        assert_eq!(cmd.program, exe);
        assert_eq!(cmd.args[1], root.path().join("models/x.gguf").to_string_lossy());
    }

    #[test]
    fn build_command_reports_unknown_and_invalid_options() {
        let dir = temp_dir_with_exe();
        let backend = sample_backend(dir.path());
        let mut profile = Profile::new("p", "P", "llama-cpp", "/m.gguf", "127.0.0.1", 8080);
        profile.options = options_from_pairs([("bogus", serde_json::json!(1))]);
        assert_eq!(
            LlamaCppAdapter.build_command(&profile, &backend, Path::new("/")),
            Err(CommandError::UnknownOption("bogus".into()))
        );

        profile.options = options_from_pairs([("ctx_size", serde_json::json!("big"))]);
        match LlamaCppAdapter.build_command(&profile, &backend, Path::new("/")).unwrap_err() {
            CommandError::InvalidOption { key, message } => {
                assert_eq!(key, "ctx_size");
                assert!(message.contains("integer"), "{message}");
            }
            other => panic!("unexpected: {other:?}"),
        }

        let missing_backend = sample_backend(Path::new("/definitely/missing"));
        profile.options.clear();
        assert!(matches!(
            LlamaCppAdapter.build_command(&profile, &missing_backend, Path::new("/")),
            Err(CommandError::Executable(ExecutableError::DirectoryMissing(_)))
        ));
    }

    #[test]
    fn option_coercion_and_constraints() {
        let schema = |key: &str| OPTION_SCHEMA.iter().find(|o| o.key == key).unwrap();

        // Bool
        assert!(schema("metrics").coerce(&serde_json::json!(true)).is_ok());
        assert!(schema("metrics").coerce(&serde_json::json!("yes")).is_err());
        assert!(schema("metrics").coerce(&serde_json::json!(1)).is_err());

        // Int
        assert_eq!(schema("ctx_size").coerce(&serde_json::json!(131072)), Ok(OptionValue::Int(131072)));
        assert_eq!(schema("ctx_size").coerce(&serde_json::json!(2048.0)), Ok(OptionValue::Int(2048)));
        assert!(schema("ctx_size").coerce(&serde_json::json!(2048.5)).is_err());
        assert!(schema("ctx_size").coerce(&serde_json::json!(-1)).is_err());
        assert!(schema("ctx_size").coerce(&serde_json::json!("2048")).is_err());
        assert!(schema("parallel").coerce(&serde_json::json!(-1)).is_ok());
        assert!(schema("parallel").coerce(&serde_json::json!(-2)).is_err());

        // Float
        assert_eq!(schema("temperature").coerce(&serde_json::json!(1)), Ok(OptionValue::Float(1.0)));
        assert_eq!(schema("temperature").coerce(&serde_json::json!(0.6)), Ok(OptionValue::Float(0.6)));
        assert!(schema("temperature").coerce(&serde_json::json!(-0.1)).is_err());
        assert!(schema("top_p").coerce(&serde_json::json!(1.2)).is_err());
        assert!(schema("top_p").coerce(&serde_json::json!("0.9")).is_err());

        // Enum, including bool coercion for flash_attn
        let fa = schema("flash_attn");
        assert_eq!(fa.coerce(&serde_json::json!(true)), Ok(OptionValue::Str("on".into())));
        assert_eq!(fa.coerce(&serde_json::json!(false)), Ok(OptionValue::Str("off".into())));
        assert_eq!(fa.coerce(&serde_json::json!("auto")), Ok(OptionValue::Str("auto".into())));
        assert!(fa.coerce(&serde_json::json!("yes")).is_err());
        assert!(fa.coerce(&serde_json::json!(1)).is_err());
        let rf = schema("reasoning_format");
        assert!(rf.coerce(&serde_json::json!("deepseek")).is_ok());
        assert!(rf.coerce(&serde_json::json!(true)).is_err());

        // String
        let alias = schema("alias");
        assert!(alias.coerce(&serde_json::json!("my-model")).is_ok());
        assert!(alias.coerce(&serde_json::json!("")).is_err());
        assert!(alias.coerce(&serde_json::json!(" padded ")).is_err());
        assert!(alias.coerce(&serde_json::json!("a\nb")).is_err());
        assert!(alias.coerce(&serde_json::json!(5)).is_err());

        // Text parsing used by the UI
        assert_eq!(schema("ctx_size").parse_text("131072"), Ok(OptionValue::Int(131072)));
        assert!(schema("ctx_size").parse_text("12x").is_err());
        assert!(schema("ctx_size").parse_text("1.5").is_err());
        assert!(schema("ctx_size").parse_text("-5").is_err());
        assert_eq!(schema("top_p").parse_text("0.95"), Ok(OptionValue::Float(0.95)));
        assert!(schema("top_p").parse_text("2").is_err());
        assert!(schema("top_p").parse_text("abc").is_err());
        assert!(schema("temperature").parse_text("1e999").is_err());
    }

    #[test]
    fn validate_options_reports_all_bad_keys_sorted() {
        let options = options_from_pairs([
            ("zeta", serde_json::json!(1)),
            ("ctx_size", serde_json::json!(-4)),
            ("alpha", serde_json::json!(true)),
            ("top_p", serde_json::json!(0.9)),
        ]);
        let issues = LlamaCppAdapter.validate_options(&options);
        let fields: Vec<&str> = issues.iter().map(|i| i.field.as_str()).collect();
        assert_eq!(fields, vec!["options.alpha", "options.ctx_size", "options.zeta"]);
        assert!(issues.iter().all(|i| i.severity == Severity::Error));
    }

    // -----------------------------------------------------------------------------------
    // D3: command-line parsing → canonical LaunchSpec
    // -----------------------------------------------------------------------------------

    fn argv(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|s| s.to_string()).collect()
    }

    fn parse(parts: &[&str]) -> Result<LaunchSpec, ParseError> {
        LlamaCppAdapter.parse_argv(&argv(parts), None)
    }

    #[test]
    fn parse_minimal_and_defaults() {
        let spec = parse(&["/bin/llama-server", "-m", "/models/a.gguf"]).unwrap();
        assert_eq!(spec.adapter_id, ADAPTER_ID);
        assert_eq!(spec.executable, PathBuf::from("/bin/llama-server"));
        assert_eq!(spec.model, "/models/a.gguf");
        assert_eq!(spec.host, "127.0.0.1");
        assert_eq!(spec.port, 9931, "llama-server default port");
        assert!(spec.options.is_empty(), "no explicit options: {:?}", spec.options);
        assert!(spec.extra.is_empty());

        let spec = parse(&["llama-server", "--model=/m/b.gguf", "--host", "localhost", "--port=8082"]).unwrap();
        assert_eq!(spec.model, "/m/b.gguf");
        assert_eq!(spec.host, "127.0.0.1");
        assert_eq!(spec.port, 8082);
    }

    #[test]
    fn parse_short_long_and_equals_forms_are_equivalent() {
        let short = parse(&[
            "llama-server", "-m", "/m/a.gguf", "--host", "localhost", "--port", "8080", "-a", "my-alias",
            "-c", "4096", "-ngl", "99", "-fa", "on", "--reasoning-format", "deepseek", "-np", "2",
            "-t", "8", "-tb", "8", "-b", "1024", "-ub", "256", "-lm", "mlock", "--metrics",
            "--temp", "0.7", "--top-p", "0.9", "--top-k", "20", "--min-p", "0.1", "--repeat-penalty", "1.1",
        ])
        .unwrap();
        let long = parse(&[
            "llama-server", "--model", "/m/a.gguf", "--host=127.0.0.1", "--port=8080", "--alias=my-alias",
            "--ctx-size=4096", "--n-gpu-layers=99", "--flash-attn=on", "--reasoning-format=deepseek",
            "--parallel=2", "--threads=8", "--threads-batch=8", "--batch-size=1024", "--ubatch-size=256",
            "-lm", "mlock", "--metrics", "--temperature", "0.70", "--top-p=0.90", "--top-k=20", "--min-p=0.10",
            "--repeat-penalty=1.10",
        ])
        .unwrap();
        assert_eq!(short, long);
        // A different spelling of an alias (`--gpu-layers`) is the same option.
        let alt = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "9931", "--gpu-layers", "99"]).unwrap();
        assert_eq!(alt.options.get("n_gpu_layers"), Some(&SpecValue::Int(99)));
        // `-a` and `--alias` both work.
        assert_eq!(short.options.get("alias"), Some(&SpecValue::Str("my-alias".into())));
        assert_eq!(short.alias().as_deref(), Some("my-alias"));
    }

    #[test]
    fn parse_explicit_defaults_equal_omitted_defaults() {
        let minimal = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080"]).unwrap();
        let explicit_defaults = parse(&[
            "llama-server", "-m", "/m/a.gguf", "--port", "8080", "-c", "0", "-ngl", "auto",
            "-fa", "auto", "--jinja", "--reasoning-format", "auto", "-np", "-1", "-t", "-1",
            "-b", "2048", "-ub", "512", "--metrics=false", "--temp", "0.80", "--top-p", "0.95",
            "--top-k", "40", "--min-p", "0.05", "--repeat-penalty", "1.0",
        ])
        .unwrap();
        assert_eq!(minimal, explicit_defaults, "explicit defaults must normalize to omitted");

        // `--jinja` is the default (true); `--no-jinja` is a real non-default value.
        let no_jinja = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "--no-jinja"]).unwrap();
        assert_ne!(minimal, no_jinja);
        assert_eq!(no_jinja.options.get("jinja"), Some(&SpecValue::Bool(false)));
        let jinja = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "--jinja"]).unwrap();
        assert_eq!(minimal, jinja);
        let jinja_false = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "--jinja=off"]).unwrap();
        assert_eq!(no_jinja, jinja_false);

        // `-lm mlock`, legacy `--mlock` and `mmap+mlock` all set the mlock option.
        let mlock = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "-lm", "mlock"]).unwrap();
        let mlock_legacy = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "--mlock"]).unwrap();
        let mlock_mmap = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "-lm", "mmap+mlock"]).unwrap();
        assert_eq!(mlock, mlock_legacy);
        assert_eq!(mlock, mlock_mmap);
        assert_eq!(mlock.options.get("mlock"), Some(&SpecValue::Bool(true)));
        assert_ne!(minimal, mlock);
        // `-lm mmap` / `-lm auto` are not mlock (default), `-lm dio` is not mlock either.
        for mode in ["mmap", "auto", "none", "dio"] {
            let s = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "-lm", mode]).unwrap();
            assert_eq!(minimal, s, "-lm {mode} is the default mlock=false");
        }
        // Selecting a different mlock false spelling after true resets to default (last wins).
        let reset = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "-lm", "mlock", "-lm", "mmap"]).unwrap();
        assert_eq!(minimal, reset);
    }

    #[test]
    fn parse_flash_attn_forms() {
        let bare = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "-fa"]).unwrap();
        let on = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "-fa", "on"]).unwrap();
        let flag_then_flag = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "-fa", "--verbose"]).unwrap();
        assert_eq!(bare, on, "bare -fa means on");
        assert_eq!(bare.options.get("flash_attn"), Some(&SpecValue::Str("on".into())));
        assert_eq!(flag_then_flag.options.get("flash_attn"), Some(&SpecValue::Str("on".into())));
        assert_eq!(flag_then_flag.extra, vec![vec!["--verbose".to_string()]]);
        let off = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "--flash-attn=off"]).unwrap();
        assert_eq!(off.options.get("flash_attn"), Some(&SpecValue::Str("off".into())));
        let auto = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "-fa", "auto"]).unwrap();
        let minimal = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080"]).unwrap();
        assert_eq!(auto, minimal, "auto is the default");
        assert!(matches!(
            parse(&["llama-server", "-m", "/m/a.gguf", "-fa", "maybe"]),
            Err(ParseError::InvalidValue { .. })
        ));
    }

    #[test]
    fn parse_host_and_port_normalization() {
        let base = |host: &str| parse(&["llama-server", "-m", "/m/a.gguf", "--host", host, "--port", "8080"]).unwrap();
        let host_of = |host: &str| base(host).host;
        assert_eq!(host_of("localhost"), "127.0.0.1");
        assert_eq!(host_of("LOCALHOST"), "127.0.0.1");
        assert_eq!(host_of("127.0.0.1"), "127.0.0.1");
        assert_eq!(host_of("Example.COM"), "example.com");
        assert_eq!(host_of("Example.COM"), host_of("example.com"));
        assert_ne!(host_of("127.0.0.1"), host_of("127.0.0.2"));
        assert_ne!(host_of("127.0.0.1"), host_of("::1"));
        assert_ne!(host_of("0.0.0.0"), host_of("127.0.0.1"));
        // Ports are integers: `08080` ≡ `8080`.
        let p1 = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080"]).unwrap();
        let p2 = parse(&["llama-server", "-m", "/m/a.gguf", "--port=08080"]).unwrap();
        assert_eq!(p1, p2);
        for bad in ["0", "70000", "abc", "-1", ""] {
            assert!(
                matches!(parse(&["llama-server", "-m", "/m/a.gguf", "--port", bad]), Err(ParseError::InvalidValue { .. })),
                "port {bad:?} must be rejected"
            );
        }
        // Last occurrence wins.
        let repeated = parse(&["llama-server", "-m", "/m/a.gguf", "--host", "localhost", "--host", "0.0.0.0", "--port", "1", "--port", "8080"]).unwrap();
        assert_eq!(repeated.host, "0.0.0.0");
        assert_eq!(repeated.port, 8080);
    }

    #[test]
    fn parse_repeated_options_last_wins() {
        let once = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "-c", "4096", "-np", "1"]).unwrap();
        let twice = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "-c", "1024", "-c", "4096", "-np", "4", "--parallel=1"]).unwrap();
        assert_eq!(once, twice);
        assert_eq!(once.options.get("ctx_size"), Some(&SpecValue::Int(4096)));
        assert_eq!(once.options.get("parallel"), Some(&SpecValue::Int(1)));
        // A later model replaces an earlier one.
        let two_models = parse(&["llama-server", "-m", "/m/first.gguf", "-m", "/m/second.gguf"]).unwrap();
        assert_eq!(two_models.model, "/m/second.gguf");
    }

    #[test]
    fn parse_unknown_and_extra_args_are_normalized_and_preserved() {
        let a = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "--verbose", "--cache-type-k", "q8_0"]).unwrap();
        let b = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "--cache-type-k=q8_0", "--verbose"]).unwrap();
        assert_eq!(a, b, "independent extra flags are order-insensitive and = ≡ space");
        assert_eq!(a.extra_args(), vec!["--cache-type-k", "q8_0", "--verbose"]);
        // Values are preserved and different values differ.
        let c = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "--verbose", "--cache-type-k", "q4_0"]).unwrap();
        assert_ne!(a, c);
        // Unknown short flags and negative values.
        let d = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "-ot", "blk.0=CPU", "--prio", "-1"]).unwrap();
        assert_eq!(
            d.extra,
            vec![
                vec!["--prio".to_string(), "-1".to_string()],
                vec!["-ot".to_string(), "blk.0=CPU".to_string()],
            ]
        );
        // Positional tokens after `--` are preserved as extra args.
        let e = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "--", "--port", "9999"]).unwrap();
        assert_eq!(e.port, 8080, "arguments after -- are not interpreted");
        assert_eq!(e.extra_args(), vec!["--port", "9999"]);
    }

    #[test]
    fn parse_model_and_executable_are_canonicalized() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("real.gguf");
        fs::write(&model, b"gguf").unwrap();
        // Existing subdirectory so that `sub/../real.gguf` exists and is canonicalized.
        fs::create_dir(dir.path().join("sub")).unwrap();
        let exe = dir.path().join("llama-server");
        fs::write(&exe, b"bin").unwrap();
        let model_c = fs::canonicalize(&model).unwrap();
        let exe_c = fs::canonicalize(&exe).unwrap();

        // Relative model path resolved against the process cwd; `.`/`..` cleaned.
        let spec = LlamaCppAdapter
            .parse_argv(
                &argv(&["./llama-server", "-m", "sub/../real.gguf", "--port", "8080"]),
                Some(dir.path()),
            )
            .unwrap();
        assert_eq!(spec.model, model_c.to_string_lossy());
        assert_eq!(spec.executable, exe_c);

        #[cfg(unix)]
        {
            let link = dir.path().join("model-link.gguf");
            std::os::unix::fs::symlink(&model, &link).unwrap();
            let exe_link = dir.path().join("llama-server-link");
            std::os::unix::fs::symlink(&exe, &exe_link).unwrap();
            let via_link = LlamaCppAdapter
                .parse_argv(
                    &argv(&[exe_link.to_str().unwrap(), "-m", link.to_str().unwrap(), "--port", "8080"]),
                    None,
                )
                .unwrap();
            let via_real = parse(&[exe.to_str().unwrap(), "-m", model.to_str().unwrap(), "--port", "8080"]).unwrap();
            assert_eq!(via_link, via_real, "symlinks resolve to the same canonical paths");
        }

        // Missing model file: lexical normalization (no panic).
        let missing = parse(&["llama-server", "-m", "/m/dir/../missing.gguf"]).unwrap();
        assert_eq!(missing.model, "/m/missing.gguf");
    }

    #[test]
    fn parse_errors() {
        assert_eq!(LlamaCppAdapter.parse_argv(&[], None).unwrap_err(), ParseError::EmptyArgv);
        assert_eq!(parse(&["llama-server"]).unwrap_err(), ParseError::MissingModel);
        assert_eq!(parse(&["llama-server", "--port", "8080", "--alias", "x"]).unwrap_err(), ParseError::MissingModel);
        assert_eq!(parse(&["llama-server", "-m"]).unwrap_err(), ParseError::MissingValue { flag: "-m".into() });
        assert!(matches!(parse(&["llama-server", "-m", "/m/a.gguf", "-c"]), Err(ParseError::MissingValue { .. })));
        assert!(matches!(parse(&["llama-server", "-m", "/m/a.gguf", "-c", "abc"]), Err(ParseError::InvalidValue { .. })));
        assert!(matches!(parse(&["llama-server", "-m", "/m/a.gguf", "-ngl", "lots"]), Err(ParseError::InvalidValue { .. })));
        assert!(matches!(parse(&["llama-server", "-m", "/m/a.gguf", "--temp", "NaN"]), Err(ParseError::InvalidValue { .. })));
        assert!(matches!(parse(&["llama-server", "-m", "/m/a.gguf", "--reasoning-format", "bogus"]), Err(ParseError::InvalidValue { .. })));
        assert!(matches!(parse(&["llama-server", "-m", "/m/a.gguf", "--jinja=maybe"]), Err(ParseError::InvalidValue { .. })));
        assert!(matches!(parse(&["llama-server", "-m", "/m/a.gguf", "-lm", "weird"]), Err(ParseError::InvalidValue { .. })));
        // `-ngl all` is a valid llama.cpp value and parses (as a string, never equal to an int option).
        let all = parse(&["llama-server", "-m", "/m/a.gguf", "--port", "8080", "-ngl", "all"]).unwrap();
        assert_eq!(all.options.get("n_gpu_layers"), Some(&SpecValue::Str("all".into())));
    }

    #[test]
    fn launched_profile_command_roundtrips_through_the_parser() {
        let dir = temp_dir_with_exe();
        let backend = sample_backend(dir.path());
        let ws = tempfile::tempdir().unwrap();
        let model = ws.path().join("models/model.gguf");
        fs::create_dir_all(model.parent().unwrap()).unwrap();
        fs::write(&model, b"gguf").unwrap();
        let exe_c = fs::canonicalize(dir.path().join(LlamaCppAdapter::executable_file_name())).unwrap();
        let model_c = fs::canonicalize(&model).unwrap();

        let cases: Vec<Profile> = vec![
            // Minimal: no options, no extra args.
            Profile::new("minimal", "Minimal", "llama-cpp", model.to_string_lossy(), "127.0.0.1", 8080),
            // Explicit defaults: processed command parses back to an equal spec.
            {
                let mut p = Profile::new("defaults", "Defaults", "llama-cpp", model.to_string_lossy(), "localhost", 8081);
                p.options = options_from_pairs([
                    ("ctx_size", serde_json::json!(0)),
                    ("flash_attn", serde_json::json!("auto")),
                    ("jinja", serde_json::json!(true)),
                    ("reasoning_format", serde_json::json!("auto")),
                    ("parallel", serde_json::json!(-1)),
                    ("threads", serde_json::json!(-1)),
                    ("batch_size", serde_json::json!(2048)),
                    ("ubatch_size", serde_json::json!(512)),
                    ("metrics", serde_json::json!(false)),
                    ("temperature", serde_json::json!(0.8)),
                    ("top_p", serde_json::json!(0.95)),
                    ("top_k", serde_json::json!(40)),
                    ("min_p", serde_json::json!(0.05)),
                    ("repeat_penalty", serde_json::json!(1.0)),
                ]);
                p
            },
            // Lab model.conf style profile (qwen3.5-4b-3d-coder) with extra cache-type args.
            {
                let mut p = Profile::new("qwen", "Qwen", "llama-cpp", model.to_string_lossy(), "127.0.0.1", 8082);
                p.options = options_from_pairs([
                    ("alias", serde_json::json!("qwen3.5-4b-3d-coder")),
                    ("ctx_size", serde_json::json!(65536)),
                    ("n_gpu_layers", serde_json::json!(99)),
                    ("flash_attn", serde_json::json!("on")),
                    ("jinja", serde_json::json!(true)),
                    ("reasoning_format", serde_json::json!("deepseek")),
                    ("parallel", serde_json::json!(1)),
                    ("threads", serde_json::json!(10)),
                    ("threads_batch", serde_json::json!(10)),
                    ("batch_size", serde_json::json!(2048)),
                    ("ubatch_size", serde_json::json!(512)),
                    ("mlock", serde_json::json!(true)),
                    ("metrics", serde_json::json!(true)),
                    ("temperature", serde_json::json!(0.6)),
                    ("top_p", serde_json::json!(0.95)),
                    ("top_k", serde_json::json!(20)),
                    ("min_p", serde_json::json!(0.0)),
                ]);
                p.extra_args = vec!["-ctk".into(), "q8_0".into(), "-ctv".into(), "q8_0".into()];
                p
            },
            // Booleans off + extra args that override an option later on the command line.
            {
                let mut p = Profile::new("jinja-off", "Jinja off", "llama-cpp", model.to_string_lossy(), "0.0.0.0", 8083);
                p.options = options_from_pairs([
                    ("jinja", serde_json::json!(false)),
                    ("flash_attn", serde_json::json!("off")),
                    ("ctx_size", serde_json::json!(2048)),
                ]);
                p.extra_args = vec!["--verbose".into(), "-c".into(), "4096".into(), "--cache-type-k=q8_0".into()];
                p
            },
        ];

        for profile in &cases {
            let spec = LlamaCppAdapter.launch_spec(profile, &backend, ws.path()).unwrap();
            assert_eq!(spec.adapter_id, ADAPTER_ID);
            assert_eq!(spec.executable, exe_c);
            assert_eq!(spec.model, model_c.to_string_lossy());
            // Extra args in the profile always round-trip to the same canonical spec.
            let command = LlamaCppAdapter.build_command(profile, &backend, ws.path()).unwrap();
            let again = LlamaCppAdapter
                .parse_argv(&command.argv(), Some(exe_c.parent().unwrap()))
                .unwrap();
            assert_eq!(spec, again, "profile {} must round-trip", profile.id);
        }

        // Lab style: the exact `serve.sh` command line parses to the same spec as the profile.
        let profile = cases.iter().find(|p| p.id == "qwen").unwrap();
        let qwen_spec = LlamaCppAdapter.launch_spec(profile, &backend, ws.path()).unwrap();
        let serve_argv: Vec<String> = vec![
            exe_c.to_string_lossy().into_owned(),
            "-m".into(), model_c.to_string_lossy().into_owned(),
            "-a".into(), "qwen3.5-4b-3d-coder".into(),
            "--jinja".into(),
            "--reasoning-format".into(), "deepseek".into(),
            "-ngl".into(), "99".into(),
            "-c".into(), "65536".into(),
            "-fa".into(), "on".into(), "-ctk".into(), "q8_0".into(), "-ctv".into(), "q8_0".into(),
            "-b".into(), "2048".into(), "-ub".into(), "512".into(),
            "-t".into(), "10".into(), "-tb".into(), "10".into(),
            "-np".into(), "1".into(),
            "-lm".into(), "mlock".into(),
            "--host".into(), "localhost".into(),
            "--port".into(), "8082".into(),
            "--metrics".into(),
            "--temp".into(), "0.6".into(), "--top-p".into(), "0.95".into(), "--top-k".into(), "20".into(),
            "--min-p".into(), "0.0".into(),
        ];
        let serve_spec = LlamaCppAdapter.parse_argv(&serve_argv, None).unwrap();
        assert_eq!(serve_spec, qwen_spec);

        // Sanity: explicit defaults profile equals a spec built from its canonical parts.
        let defaults = cases.iter().find(|p| p.id == "defaults").unwrap();
        let defaults_spec = LlamaCppAdapter.launch_spec(defaults, &backend, ws.path()).unwrap();
        assert!(defaults_spec.options.is_empty(), "no non-default options: {:?}", defaults_spec.options);
        let minimal = Profile::new("plain", "Plain", "llama-cpp", model.to_string_lossy(), "127.0.0.1", 8081);
        let minimal_spec = LlamaCppAdapter.launch_spec(&minimal, &backend, ws.path()).unwrap();
        assert_eq!(defaults_spec, minimal_spec, "explicit defaults equal omitted defaults (host localhost ≡ 127.0.0.1)");

        // The jinja-off/extra-args profile: the trailing `-c 4096` overrides the option 2048.
        let extra = cases.iter().find(|p| p.id == "jinja-off").unwrap();
        let extra_spec = LlamaCppAdapter.launch_spec(extra, &backend, ws.path()).unwrap();
        assert_eq!(extra_spec.options.get("ctx_size"), Some(&SpecValue::Int(4096)));
        assert_eq!(extra_spec.options.get("jinja"), Some(&SpecValue::Bool(false)));
        assert_eq!(extra_spec.options.get("flash_attn"), Some(&SpecValue::Str("off".into())));
        assert_eq!(extra_spec.extra_args(), vec!["--cache-type-k", "q8_0", "--verbose"]);
    }

    #[test]
    fn validate_profile_model_rules() {
        let ws = tempfile::tempdir().unwrap();
        let backend = sample_backend(ws.path());
        let mut profile = Profile::new("p", "P", "llama-cpp", "", "127.0.0.1", 8080);

        // Empty model -> error.
        let issues = LlamaCppAdapter.validate_profile(&profile, &backend, ws.path());
        assert!(issues.iter().any(|i| i.field == "model" && i.is_error()));

        // Missing model file -> warning only.
        profile.model = ws.path().join("missing.gguf").to_string_lossy().into_owned();
        let issues = LlamaCppAdapter.validate_profile(&profile, &backend, ws.path());
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].severity, Severity::Warning);
        assert!(issues[0].message.contains("does not exist"));

        // Wrong extension -> error.
        let txt = ws.path().join("model.txt");
        fs::write(&txt, "x").unwrap();
        profile.model = txt.to_string_lossy().into_owned();
        let issues = LlamaCppAdapter.validate_profile(&profile, &backend, ws.path());
        assert!(issues.iter().any(|i| i.field == "model" && i.is_error() && i.message.contains(".gguf")));

        // Directory -> error.
        profile.model = ws.path().join("dir.gguf").to_string_lossy().into_owned();
        fs::create_dir(ws.path().join("dir.gguf")).unwrap();
        let issues = LlamaCppAdapter.validate_profile(&profile, &backend, ws.path());
        assert!(issues.iter().any(|i| i.field == "model" && i.is_error()));

        // Valid file -> no issues.
        let gguf = ws.path().join("model.gguf");
        fs::write(&gguf, "x").unwrap();
        profile.model = gguf.to_string_lossy().into_owned();
        assert!(LlamaCppAdapter.validate_profile(&profile, &backend, ws.path()).is_empty());

        // Backend with a different adapter is flagged.
        let mut other_backend = backend.clone();
        other_backend.adapter = "llama.cpp@v9".into();
        let issues = LlamaCppAdapter.validate_profile(&profile, &other_backend, ws.path());
        assert!(issues.iter().any(|i| i.field == "backend" && i.is_error()));
    }
}
