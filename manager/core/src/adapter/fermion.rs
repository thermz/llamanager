//! Compiled-in adapter for the Fermion runtime (VCG `v0.3.45`) and Neutrino-2 (SPEC-D2 §4).

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::Value;

use super::spec::{self, LaunchSpec, ParseError, SpecValue};
use super::{
    Adapter, CommandError, DefaultValue, ExecutableError, LaunchCommand, Lifecycle,
    ModelSourceKind, OptionKind, OptionSchema, OptionValue,
};
use crate::model::{resolve_path, LocalBackend, Profile};
use crate::validation::ValidationIssue;

/// Stable runtime id.
pub const RUNTIME_ID: &str = "fermion";
/// Engine display name.
pub const ENGINE: &str = "Fermion";
/// Guaranteed Compatibility Version (VCG).
pub const VERSION: &str = "v0.3.45";

/// Default host of `fermion serve`.
pub const DEFAULT_HOST: &str = "127.0.0.1";
/// Default port of `fermion serve`.
pub const DEFAULT_PORT: u16 = 8000;

/// Readiness probe path (`GET /health`, 200 = ready).
pub const HEALTH_PATH: &str = "/health";
pub const PROBE_INTERVAL: Duration = Duration::from_secs(2);
pub const PROBE_TIMEOUT: Duration = Duration::from_millis(1500);
pub const STARTUP_TIMEOUT: Duration = Duration::from_secs(120);
pub const STOP_GRACE: Duration = Duration::from_secs(10);

const GROUP_SERVER: &str = "Server";
const GROUP_SAMPLING: &str = "Sampling defaults";
const GROUP_SPEC: &str = "Speculative decoding";

const KV_VALUES: &[&str] = &["auto", "compact", "balanced", "fp16", "fkv5"];
const EFFORT_VALUES: &[&str] = &["none", "low", "medium", "high", "xhigh"];

const FLAG_CTX: &[&str] = &["--ctx"];
const FLAG_KV: &[&str] = &["--kv"];
const FLAG_EFFORT: &[&str] = &["--effort"];
const FLAG_SERVED_MODEL_NAME: &[&str] = &["--served-model-name"];
const FLAG_TEMPERATURE: &[&str] = &["--temperature"];
const FLAG_TOP_P: &[&str] = &["--top-p"];
const FLAG_MAX_NEW: &[&str] = &["--max-new"];
const FLAG_NO_SPEC: &[&str] = &["--no-spec"];

/// Common Fermion options in form and command-line order.
static OPTION_SCHEMA: &[OptionSchema] = &[
    OptionSchema {
        key: "ctx",
        label: "Context size",
        cli: "--ctx",
        group: GROUP_SERVER,
        kind: OptionKind::Int { min: 512, max: 1_000_000_000 },
        default: None,
        flag: FLAG_CTX,
        negated: None,
        help: "Context window in tokens: presets 32K/65K/131K or a custom token count (minimum 512). The runtime may fit the effective context to available memory.",
    },
    OptionSchema {
        key: "kv",
        label: "KV cache mode",
        cli: "--kv",
        group: GROUP_SERVER,
        kind: OptionKind::Enum { values: KV_VALUES, accept_bool: false },
        default: Some(DefaultValue::Str("auto")),
        flag: FLAG_KV,
        negated: None,
        help: "KV cache mode: auto (default), compact, balanced, fp16, or fkv5.",
    },
    OptionSchema {
        key: "effort",
        label: "Reasoning effort",
        cli: "--effort",
        group: GROUP_SERVER,
        kind: OptionKind::Enum { values: EFFORT_VALUES, accept_bool: false },
        default: None,
        flag: FLAG_EFFORT,
        negated: None,
        help: "Default reasoning effort for Neutrino-2. Left unset by default so the runtime applies its own default.",
    },
    OptionSchema {
        key: "served_model_name",
        label: "Served model name",
        cli: "--served-model-name",
        group: GROUP_SERVER,
        kind: OptionKind::String { max_len: 256 },
        default: None,
        flag: FLAG_SERVED_MODEL_NAME,
        negated: None,
        help: "Model id reported by /v1/models (defaults to the model/container name).",
    },
    OptionSchema {
        key: "temperature",
        label: "Temperature",
        cli: "--temperature",
        group: GROUP_SAMPLING,
        kind: OptionKind::Float { min: 0.0, max: 5.0 },
        default: None,
        flag: FLAG_TEMPERATURE,
        negated: None,
        help: "Server default sampling temperature (leave unset for the Fermion default).",
    },
    OptionSchema {
        key: "top_p",
        label: "Top-p",
        cli: "--top-p",
        group: GROUP_SAMPLING,
        kind: OptionKind::Float { min: 0.0, max: 1.0 },
        default: None,
        flag: FLAG_TOP_P,
        negated: None,
        help: "Server default nucleus sampling probability (leave unset for the Fermion default).",
    },
    OptionSchema {
        key: "max_new",
        label: "Max new tokens",
        cli: "--max-new",
        group: GROUP_SAMPLING,
        kind: OptionKind::Int { min: 1, max: 1_000_000 },
        default: None,
        flag: FLAG_MAX_NEW,
        negated: None,
        help: "Server default maximum number of new tokens per response (leave unset for the Fermion default).",
    },
    OptionSchema {
        key: "no_spec",
        label: "Disable speculative decoding",
        cli: "--no-spec",
        group: GROUP_SPEC,
        kind: OptionKind::Bool,
        default: Some(DefaultValue::Bool(false)),
        flag: FLAG_NO_SPEC,
        negated: None,
        help: "Decode without the draft head (same output, slower on Neutrino-2). Off by default.",
    },
];

/// Catalog entry of a Fermion language model supported by the app.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FermionModelInfo {
    pub alias: &'static str,
    pub display: &'static str,
    pub repo_id: &'static str,
}

/// The Fermion language models offered by the app (Phonon speech models are excluded).
pub const MODEL_CATALOG: &[FermionModelInfo] = &[
    FermionModelInfo {
        alias: "neutrino-2",
        display: "Neutrino-2",
        repo_id: "FermionResearch/Neutrino-2",
    },
    FermionModelInfo {
        alias: "neutrino-8b",
        display: "Neutrino-8B",
        repo_id: "fermionresearch/Neutrino-8B",
    },
    FermionModelInfo {
        alias: "neutrino-0.6b",
        display: "Neutrino-0.6B",
        repo_id: "fermionresearch/Neutrino-0.6B",
    },
];

/// A Fermion language model discovered locally (already downloaded).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadedFermionModel {
    pub alias: String,
    pub display: String,
    pub repo_id: String,
}

impl DownloadedFermionModel {
    pub fn label(&self) -> String {
        format!("{} ({})", self.display, self.alias)
    }
}

/// Normalizes a Fermion model alias / repo id to its canonical alias.
pub fn canonical_model_alias(raw: &str) -> Option<&'static str> {
    let key = raw.trim().to_ascii_lowercase();
    match key.as_str() {
        "neutrino-2" | "neutrino2" | "n2" | "fermionresearch/neutrino-2" => Some("neutrino-2"),
        "neutrino" | "neutrino-8b" | "8b" | "fermionresearch/neutrino-8b" => Some("neutrino-8b"),
        "neutrino-0.6b" | "0.6b" | "draft" | "fermionresearch/neutrino-0.6b" => {
            Some("neutrino-0.6b")
        }
        _ => None,
    }
}

/// Display name of a canonical Fermion model alias.
pub fn model_display_name(alias: &str) -> Option<&'static str> {
    MODEL_CATALOG.iter().find(|m| m.alias == alias).map(|m| m.display)
}

fn home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        env::var_os("USERPROFILE").map(PathBuf::from)
    }
    #[cfg(not(windows))]
    {
        env::var_os("HOME").map(PathBuf::from)
    }
}

/// Fermion model directory: `$FERMION_MODEL_DIR`, else `$FERMION_HOME/models`, else
/// `~/.fermion/models`.
pub fn fermion_models_dir() -> Option<PathBuf> {
    if let Some(dir) = env::var_os("FERMION_MODEL_DIR").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(dir));
    }
    if let Some(home) = env::var_os("FERMION_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(home).join("models"));
    }
    home_dir().map(|h| h.join(".fermion").join("models"))
}

/// Local Fermion model search directories (mirrors Fermion's local search, no network).
pub fn fermion_search_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut push = |d: PathBuf| {
        if !dirs.contains(&d) {
            dirs.push(d);
        }
    };
    if let Some(d) = fermion_models_dir() {
        push(d);
    }
    if let Some(home) = home_dir() {
        push(home.join(".fermion").join("models"));
        push(home.join(".fermion_collider").join("models"));
        push(home.join(".fermion_collider").join("app").join("models"));
    }
    dirs
}

/// Local Hugging Face hub cache directory (`$HF_HUB_CACHE` or `~/.cache/huggingface/hub`).
pub fn hf_cache_dir() -> Option<PathBuf> {
    if let Some(dir) = env::var_os("HF_HUB_CACHE").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(dir));
    }
    home_dir().map(|h| h.join(".cache").join("huggingface").join("hub"))
}

fn hf_repo_snapshots(hf_cache: &Path, repo_id: &str) -> Vec<PathBuf> {
    let target = format!("models--{}", repo_id.replace('/', "--"));
    let Ok(entries) = fs::read_dir(hf_cache) else {
        return Vec::new();
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.eq_ignore_ascii_case(&target) || !path.is_dir() {
            continue;
        }
        let snaps = path.join("snapshots");
        let Ok(revs) = fs::read_dir(&snaps) else {
            continue;
        };
        let mut out: Vec<PathBuf> = revs
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        out.sort();
        return out;
    }
    Vec::new()
}

fn hf_repo_installed(hf_cache: &Path, repo_id: &str) -> bool {
    hf_repo_snapshots(hf_cache, repo_id).iter().any(|snap| {
        fs::read_dir(snap)
            .map(|mut it| it.next().is_some())
            .unwrap_or(false)
    })
}

fn find_neutrino2_weights_in(dir: &Path, depth: usize) -> bool {
    if depth > 2 {
        return false;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let lower = name.to_ascii_lowercase();
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if meta.is_file() {
            if lower.ends_with(".weights")
                && lower.contains("neutrino-2")
                && !lower.contains("draft")
                && meta.len() > 0
            {
                return true;
            }
        } else if meta.is_dir() && find_neutrino2_weights_in(&path, depth + 1) {
            return true;
        }
    }
    false
}

fn model_dir_mentions(dirs: &[PathBuf], needles: &[&str]) -> bool {
    fn scan(dir: &Path, depth: usize, needles: &[&str]) -> bool {
        if depth > 2 {
            return false;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            return false;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with('.') {
                continue;
            }
            let lower = name.to_ascii_lowercase();
            let Ok(meta) = fs::metadata(&path) else {
                continue;
            };
            if meta.is_file() {
                if needles.iter().any(|n| lower.contains(n)) && meta.len() > 0 {
                    return true;
                }
            } else if meta.is_dir() {
                if needles.iter().any(|n| lower.contains(n)) && fs::read_dir(&path).is_ok() {
                    return true;
                }
                if scan(&path, depth + 1, needles) {
                    return true;
                }
            }
        }
        false
    }
    dirs.iter().any(|d| scan(d, 0, needles))
}

/// Discovers downloaded Fermion language models from explicit local directories (pure local
/// filesystem test, never touches the network). Used by tests and by
/// [`discover_downloaded_models`].
pub fn discover_downloaded_models_in(
    model_dirs: &[PathBuf],
    hf_cache: &Path,
) -> Vec<DownloadedFermionModel> {
    let mut out: Vec<DownloadedFermionModel> = Vec::new();
    let push_for = |out: &mut Vec<DownloadedFermionModel>, alias: &str| {
        if out.iter().any(|m| m.alias == alias) {
            return;
        }
        if let Some(info) = MODEL_CATALOG.iter().find(|m| m.alias == alias) {
            out.push(DownloadedFermionModel {
                alias: info.alias.to_string(),
                display: info.display.to_string(),
                repo_id: info.repo_id.to_string(),
            });
        }
    };

    let mut n2_dirs: Vec<PathBuf> = model_dirs.to_vec();
    n2_dirs.extend(hf_repo_snapshots(hf_cache, "FermionResearch/Neutrino-2"));
    if n2_dirs.iter().any(|d| find_neutrino2_weights_in(d, 0)) {
        push_for(&mut out, "neutrino-2");
    }

    let n8_downloaded = hf_repo_installed(hf_cache, "fermionresearch/Neutrino-8B")
        || model_dir_mentions(model_dirs, &["neutrino-8b", "neutrino_8b"]);
    if n8_downloaded {
        push_for(&mut out, "neutrino-8b");
    }

    let n06_downloaded = hf_repo_installed(hf_cache, "fermionresearch/Neutrino-0.6B")
        || model_dir_mentions(model_dirs, &["neutrino-0.6b", "neutrino_0.6b"]);
    if n06_downloaded {
        push_for(&mut out, "neutrino-0.6b");
    }

    out.sort_by(|a, b| {
        MODEL_CATALOG
            .iter()
            .position(|m| m.alias == a.alias)
            .cmp(&MODEL_CATALOG.iter().position(|m| m.alias == b.alias))
    });
    out
}

/// Discovers downloaded Fermion language models in the current environment.
/// Pure local filesystem scan (no network); Phonon speech models are excluded.
pub fn discover_downloaded_models() -> Vec<DownloadedFermionModel> {
    let dirs = fermion_search_dirs();
    let hf = hf_cache_dir();
    match hf {
        Some(hf) => discover_downloaded_models_in(&dirs, &hf),
        None => discover_downloaded_models_in(&dirs, Path::new("")),
    }
}

/// True when the canonical alias has downloaded weights available locally.
pub fn is_model_downloaded(alias: &str) -> bool {
    discover_downloaded_models().iter().any(|m| m.alias == alias)
}

/// Parses `--ctx` values: `32k`, `65k`, `131k`, `1m` or a numeric token count (>= 512).
pub fn parse_ctx_value(raw: &str) -> Result<i64, String> {
    let s = raw.trim().to_ascii_lowercase();
    let named = |v: i64| Some(v);
    let direct = match s.as_str() {
        "8k" => named(8192),
        "16k" => named(16384),
        "32k" => named(32768),
        "64k" | "65k" => named(65536),
        "128k" | "131k" => named(131072),
        "256k" | "262k" => named(262144),
        "512k" | "524k" => named(524288),
        "1m" => named(1048576),
        _ => None,
    };
    if let Some(v) = direct {
        return Ok(v);
    }
    if let Some(num) = s.strip_suffix('k').filter(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit())) {
        let v: i64 = num.parse().map_err(|_| format!("invalid --ctx value \"{raw}\""))?;
        return v
            .checked_mul(1024)
            .filter(|v| *v >= 512)
            .ok_or_else(|| format!("invalid --ctx value \"{raw}\" (minimum 512 tokens)"));
    }
    if let Some(num) = s.strip_suffix('m').filter(|n| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit())) {
        let v: i64 = num.parse().map_err(|_| format!("invalid --ctx value \"{raw}\""))?;
        return v
            .checked_mul(1024 * 1024)
            .filter(|v| *v >= 512)
            .ok_or_else(|| format!("invalid --ctx value \"{raw}\" (minimum 512 tokens)"));
    }
    if s.chars().all(|c| c.is_ascii_digit()) && !s.is_empty() {
        let v: i64 = s.parse().map_err(|_| format!("invalid --ctx value \"{raw}\""))?;
        if v >= 512 {
            return Ok(v);
        }
    }
    Err(format!(
        "invalid --ctx value \"{raw}\" (expected 32k, 65k, 131k, or a token count >= 512)"
    ))
}

fn parse_int(flag: &str, value: &str) -> Result<i64, ParseError> {
    value.trim().parse::<i64>().map_err(|_| ParseError::InvalidValue {
        flag: flag.to_string(),
        value: value.to_string(),
        expected: "an integer".to_string(),
    })
}

fn parse_float(flag: &str, value: &str) -> Result<f64, ParseError> {
    match value.trim().parse::<f64>() {
        Ok(v) if v.is_finite() => Ok(v),
        _ => Err(ParseError::InvalidValue {
            flag: flag.to_string(),
            value: value.to_string(),
            expected: "a number".to_string(),
        }),
    }
}

fn invalid_value(flag: &str, value: &str, expected: &str) -> ParseError {
    ParseError::InvalidValue {
        flag: flag.to_string(),
        value: value.to_string(),
        expected: expected.to_string(),
    }
}

/// The compiled-in Fermion runtime adapter (`fermion`, VCG `v0.3.45`).
#[derive(Debug, Clone, Copy, Default)]
pub struct FermionAdapter;

impl FermionAdapter {
    pub fn executable_file_name() -> &'static str {
        if cfg!(windows) { "fermion.exe" } else { "fermion" }
    }

    fn check_model_source(
        &self,
        profile: &Profile,
        workspace_root: &Path,
    ) -> Result<(), String> {
        let model = profile.model.as_str();
        if model.trim().is_empty() {
            return Err("Model is required.".to_string());
        }
        if model != model.trim() {
            return Err("Model path must not start or end with whitespace.".to_string());
        }
        if let Some(alias) = canonical_model_alias(model) {
            if !is_model_downloaded(alias) {
                let display = model_display_name(alias).unwrap_or(alias);
                return Err(format!(
                    "Fermion model \"{display}\" ({alias}) is not downloaded locally. Download it with Fermion outside the app or choose a local model path; the app does not download models."
                ));
            }
            return Ok(());
        }
        let resolved = resolve_path(workspace_root, model);
        let meta = match fs::metadata(&resolved) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(format!(
                    "Model path does not exist (required to start; the app does not download models): {}",
                    resolved.display()
                ));
            }
            Err(e) => {
                return Err(format!(
                    "Cannot access model path {}: {e}",
                    resolved.display()
                ));
            }
        };
        if meta.is_dir() {
            // Local model directory accepted by fermion serve.
            return Ok(());
        }
        let ext = resolved
            .extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "bin" | "weights" => Ok(()),
            "gguf" => {
                let allow_legacy = profile
                    .extra_args
                    .iter()
                    .any(|a| a == "--allow-legacy-gguf" || a.starts_with("--allow-legacy-gguf="));
                if allow_legacy {
                    Ok(())
                } else {
                    Err(format!(
                        "Legacy .gguf is not a general Fermion model source; add --allow-legacy-gguf to extra_args to opt in: {}",
                        resolved.display()
                    ))
                }
            }
            _ => Err(format!(
                "Unsupported Fermion model file (expected a local model directory, TRTC .bin container or .weights file): {}",
                resolved.display()
            )),
        }
    }

    /// Parses a `fermion serve` command line into the canonical LaunchSpec.
    pub fn parse_argv(&self, argv: &[String], cwd: Option<&Path>) -> Result<LaunchSpec, ParseError> {
        let Some(first) = argv.first() else {
            return Err(ParseError::EmptyArgv);
        };
        let mut program = first.clone();
        let mut start = 1usize;
        // Interpreter-launched effective argv: <python> <.../fermion> serve ...
        if argv.get(1).map(String::as_str) != Some("serve")
            && argv.get(2).map(String::as_str) == Some("serve")
        {
            program = argv[1].clone();
            start = 3;
        } else if argv.get(1).map(String::as_str) == Some("serve") {
            start = 2;
        }

        let mut model: Option<String> = None;
        let mut host: Option<String> = None;
        let mut port: Option<u16> = None;
        let mut explicit: BTreeMap<&'static str, SpecValue> = BTreeMap::new();
        let mut extra_tokens: Vec<String> = Vec::new();

        let mut i = start;
        while i < argv.len() {
            let token = argv[i].as_str();
            if token == "--" {
                extra_tokens.extend(argv[i + 1..].iter().cloned());
                break;
            }
            if !(token.starts_with('-') && token.len() > 1) {
                if model.is_none() {
                    model = Some(token.to_string());
                } else {
                    extra_tokens.push(token.to_string());
                }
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
                "--model" | "-m" => {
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
                "--ctx" => {
                    let value = take_value(&mut i)?;
                    let parsed = parse_ctx_value(&value).map_err(|_| {
                        invalid_value(name, &value, "32k, 65k, 131k or a token count >= 512")
                    })?;
                    explicit.insert("ctx", SpecValue::Int(parsed));
                }
                "--kv" => {
                    let value = take_value(&mut i)?;
                    let lower = value.to_ascii_lowercase();
                    if !KV_VALUES.contains(&lower.as_str()) {
                        return Err(invalid_value(name, &value, &KV_VALUES.join(", ")));
                    }
                    explicit.insert("kv", SpecValue::Str(lower));
                }
                "--effort" => {
                    let value = take_value(&mut i)?;
                    let lower = value.to_ascii_lowercase();
                    if !EFFORT_VALUES.contains(&lower.as_str()) {
                        return Err(invalid_value(name, &value, &EFFORT_VALUES.join(", ")));
                    }
                    explicit.insert("effort", SpecValue::Str(lower));
                }
                "--served-model-name" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("served_model_name", SpecValue::Str(value));
                }
                "--temperature" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("temperature", SpecValue::Float(parse_float(name, &value)?));
                }
                "--top-p" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("top_p", SpecValue::Float(parse_float(name, &value)?));
                }
                "--max-new" => {
                    let value = take_value(&mut i)?;
                    explicit.insert("max_new", SpecValue::Int(parse_int(name, &value)?));
                }
                "--no-spec" => {
                    let enabled = match inline {
                        Some(v) => match v.trim().to_ascii_lowercase().as_str() {
                            "true" | "on" | "1" | "yes" => true,
                            "false" | "off" | "0" | "no" => false,
                            _ => return Err(invalid_value(name, v, "true or false")),
                        },
                        None => true,
                    };
                    explicit.insert("no_spec", SpecValue::Bool(enabled));
                    i += 1;
                }
                _ => {
                    // Unknown flag: keep it and its value (if any) as extra arguments.
                    extra_tokens.push(name.to_string());
                    if let Some(v) = inline {
                        extra_tokens.push(v.to_string());
                        i += 1;
                    } else if i + 1 < argv.len() && !argv[i + 1].starts_with('-') {
                        // Keep a positional model after a leading boolean unknown flag parseable.
                        if model.is_none() && canonical_model_alias(&argv[i + 1]).is_some() {
                            i += 1;
                        } else {
                            extra_tokens.push(argv[i + 1].clone());
                            i += 2;
                        }
                    } else {
                        i += 1;
                    }
                }
            }
        }

        let raw_model = model.ok_or(ParseError::MissingModel)?;
        let canonical_model = match canonical_model_alias(&raw_model) {
            Some(alias) => alias.to_string(),
            None => spec::canonicalize_path(&raw_model, cwd),
        };
        let executable = PathBuf::from(spec::canonicalize_path(&program, cwd));

        let mut options: BTreeMap<String, SpecValue> = BTreeMap::new();
        for opt in OPTION_SCHEMA {
            let Some(value) = explicit.get(opt.key) else { continue };
            match (opt.key, value) {
                ("kv", SpecValue::Str(s)) if s == "auto" => continue,
                ("no_spec", SpecValue::Bool(false)) => continue,
                ("ctx", SpecValue::Int(32768)) if canonical_model == "neutrino-2" => continue,
                _ => {}
            }
            options.insert(opt.key.to_string(), value.clone());
        }

        Ok(LaunchSpec {
            adapter_id: RUNTIME_ID.to_string(),
            executable,
            model: canonical_model,
            host: host.unwrap_or_else(|| DEFAULT_HOST.to_string()),
            port: port.unwrap_or(DEFAULT_PORT),
            options,
            extra: spec::normalize_extra_tokens(&extra_tokens),
        })
    }
}

impl Adapter for FermionAdapter {
    fn id(&self) -> &'static str {
        RUNTIME_ID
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
        super::resolve_executable_in(self.executable_name(), backend_dir)
    }

    fn detected_version(&self, executable: &Path) -> Option<String> {
        let output = super::probe_version_output(executable, "--version")?;
        super::extract_version(&output)
    }

    fn version_warning_for_status(&self, status: &super::VersionStatus) -> Option<String> {
        match status {
            super::VersionStatus::Mismatch { detected, expected } => Some(format!(
                "Runtime version {detected} differs from the guaranteed compatibility version {expected} — possible minor integration instability."
            )),
            super::VersionStatus::Unknown { expected } => Some(format!(
                "Installed Fermion version could not be determined (expected {expected}) — possible minor integration instability."
            )),
            super::VersionStatus::Compatible { .. } => None,
        }
    }

    fn option_presets(&self, key: &str) -> &'static [(&'static str, &'static str)] {
        match key {
            "ctx" => &[
                ("32K", "32768"),
                ("65K", "65536"),
                ("131K", "131072"),
            ],
            _ => &[],
        }
    }

    fn preset_options(&self, model: &str) -> BTreeMap<String, Value> {
        let mut out = BTreeMap::new();
        if canonical_model_alias(model) == Some("neutrino-2") {
            out.insert("ctx".to_string(), Value::from(131072));
        }
        out
    }

    fn model_source_kind(&self) -> ModelSourceKind {
        ModelSourceKind::FermionModel
    }

    fn has_runtime_metrics(&self) -> bool {
        true
    }

    fn supported_chat_params(&self) -> &'static [&'static str] {
        super::FERMION_CHAT_PARAMS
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

        let mut args: Vec<String> = vec![
            "serve".to_string(),
            profile.model.trim().to_string(),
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
        Lifecycle::fermion()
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
        let matches_resolved = |raw: &str| -> bool {
            let canonical = spec::canonicalize_path(raw, cwd);
            Path::new(&canonical) == resolved_executable
        };
        if argv.len() >= 2 && argv[1] == "serve" {
            let prog = argv.first().map(String::as_str).unwrap_or("");
            let direct = if matches_resolved(prog) {
                true
            } else {
                // argv[0] may be a relative launcher name resolved through PATH; fall back to
                // the OS-reported executable identity.
                executable == resolved_executable
            };
            if direct {
                return Some(argv.to_vec());
            }
        }
        // Interpreter-launched launcher script: <python> <.../fermion> serve ...
        if argv.len() >= 3 && argv[2] == "serve" && matches_resolved(&argv[1]) {
            let mut effective = Vec::with_capacity(argv.len() - 1);
            effective.push(argv[1].clone());
            effective.extend(argv[2..].iter().cloned());
            return Some(effective);
        }
        None
    }

    fn parse_launch_spec(&self, argv: &[String], cwd: Option<&Path>) -> Result<LaunchSpec, ParseError> {
        self.parse_argv(argv, cwd)
    }
}

/// Option groups in declaration order (used by UI/tests).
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

    fn argv(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn identity_and_schema() {
        let a = FermionAdapter;
        assert_eq!(a.id(), "fermion");
        assert_eq!(a.engine(), "Fermion");
        assert_eq!(a.version(), "v0.3.45");
        assert_eq!(a.label(), "Fermion (v0.3.45)");
        let keys: Vec<&str> = OPTION_SCHEMA.iter().map(|o| o.key).collect();
        assert_eq!(
            keys,
            vec![
                "ctx",
                "kv",
                "effort",
                "served_model_name",
                "temperature",
                "top_p",
                "max_new",
                "no_spec"
            ]
        );
        assert_eq!(option_groups(), vec!["Server", "Sampling defaults", "Speculative decoding"]);
        // effort has no default override.
        let effort = OPTION_SCHEMA.iter().find(|o| o.key == "effort").unwrap();
        assert_eq!(effort.default, None);
        assert_eq!(a.supported_chat_params(), &["temperature", "top_p", "max_tokens"]);
        assert_eq!(a.model_source_kind(), ModelSourceKind::FermionModel);
    }

    #[test]
    fn parse_and_build_roundtrip() {
        let spec = FermionAdapter
            .parse_argv(
                &argv(&[
                    "/opt/fermion/bin/fermion",
                    "serve",
                    "neutrino-2",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8080",
                    "--ctx",
                    "131k",
                    "--kv",
                    "auto",
                    "--effort",
                    "low",
                    "--temperature",
                    "0.7",
                    "--max-new",
                    "4096",
                    "--no-spec",
                    "--served-model-name",
                    "n2",
                    "--draft",
                    "auto",
                ]),
                None,
            )
            .unwrap();
        assert_eq!(spec.adapter_id, "fermion");
        assert_eq!(spec.model, "neutrino-2");
        assert_eq!(spec.port, 8080);
        assert_eq!(spec.options.get("ctx"), Some(&SpecValue::Int(131072)));
        assert_eq!(spec.options.get("kv"), None, "kv=auto is default");
        assert_eq!(spec.options.get("effort"), Some(&SpecValue::Str("low".into())));
        assert_eq!(spec.options.get("temperature"), Some(&SpecValue::Float(0.7)));
        assert_eq!(spec.options.get("max_new"), Some(&SpecValue::Int(4096)));
        assert_eq!(spec.options.get("no_spec"), Some(&SpecValue::Bool(true)));
        assert_eq!(spec.options.get("served_model_name"), Some(&SpecValue::Str("n2".into())));
        assert_eq!(spec.extra, vec![vec!["--draft".to_string(), "auto".to_string()]]);

        let interp = FermionAdapter
            .parse_argv(
                &argv(&[
                    "/usr/bin/python3",
                    "/opt/fermion/bin/fermion",
                    "serve",
                    "neutrino-2",
                    "--port",
                    "8000",
                ]),
                None,
            )
            .unwrap();
        assert_eq!(interp.port, 8000);
        assert_eq!(interp.model, "neutrino-2");
        assert!(interp.options.is_empty());
    }

    #[test]
    fn model_aliases_and_ctx_values() {
        assert_eq!(canonical_model_alias("neutrino2"), Some("neutrino-2"));
        assert_eq!(canonical_model_alias("8b"), Some("neutrino-8b"));
        assert_eq!(canonical_model_alias("draft"), Some("neutrino-0.6b"));
        assert_eq!(canonical_model_alias("phonon-2.5"), None);
        assert_eq!(parse_ctx_value("32k"), Ok(32768));
        assert_eq!(parse_ctx_value("65k"), Ok(65536));
        assert_eq!(parse_ctx_value("131k"), Ok(131072));
        assert_eq!(parse_ctx_value("16384"), Ok(16384));
        assert!(parse_ctx_value("100").is_err());
        assert!(parse_ctx_value("nope").is_err());
    }

    #[test]
    fn preset_options_apply_only_to_neutrino2() {
        let a = FermionAdapter;
        let preset = a.preset_options("neutrino-2");
        assert_eq!(preset.get("ctx"), Some(&serde_json::json!(131072)));
        assert_eq!(preset.len(), 1);
        assert!(a.preset_options("neutrino-8b").is_empty());
        assert_eq!(a.option_presets("ctx").len(), 3);
        assert!(a.option_presets("kv").is_empty());
    }

    #[test]
    fn discovers_downloaded_language_models_locally_and_excludes_phonon() {
        let dir = tempfile::tempdir().unwrap();
        let model_dir = dir.path().join("models");
        let hf = dir.path().join("hub");
        fs::create_dir_all(&model_dir).unwrap();
        fs::create_dir_all(hf.join("models--fermionresearch--Neutrino-8B/snapshots/rev1")).unwrap();
        fs::write(
            hf.join("models--fermionresearch--Neutrino-8B/snapshots/rev1/config.json"),
            "{}",
        )
        .unwrap();
        fs::write(model_dir.join("neutrino-2-mac.weights"), b"weights").unwrap();
        fs::write(model_dir.join("neutrino-2-draft-mac-v4.weights"), b"draft").unwrap();
        // Phonon speech model files must be ignored.
        fs::create_dir_all(model_dir.join("phonon-2.5")).unwrap();
        fs::write(model_dir.join("phonon-2.5/model.fermion"), b"speech").unwrap();

        let found = discover_downloaded_models_in(std::slice::from_ref(&model_dir), &hf);
        let aliases: Vec<&str> = found.iter().map(|m| m.alias.as_str()).collect();
        assert_eq!(aliases, vec!["neutrino-2", "neutrino-8b"]);
        assert_eq!(found[0].display, "Neutrino-2");

        fs::create_dir_all(hf.join("models--fermionresearch--Neutrino-0.6B/snapshots/rev2")).unwrap();
        fs::write(
            hf.join("models--fermionresearch--Neutrino-0.6B/snapshots/rev2/tokenizer.json"),
            "{}",
        )
        .unwrap();
        let found = discover_downloaded_models_in(&[model_dir], &hf);
        assert_eq!(found.len(), 3);
        assert!(found.iter().any(|m| m.alias == "neutrino-0.6b"));

        // Empty env finds nothing.
        let empty = tempfile::tempdir().unwrap();
        assert!(discover_downloaded_models_in(&[empty.path().join("models")], &empty.path().join("hub")).is_empty());
    }

    #[test]
    fn build_command_and_roundtrip_through_parser() {
        let dir = tempfile::tempdir().unwrap();
        let backend_dir = dir.path().join("bin");
        fs::create_dir_all(&backend_dir).unwrap();
        let exe = backend_dir.join(FermionAdapter::executable_file_name());
        fs::write(&exe, "#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let backend = LocalBackend::new("fermion-1", "Fermion", RUNTIME_ID, &backend_dir);
        let ws = tempfile::tempdir().unwrap();
        let local_model = ws.path().join("my-model.weights");
        fs::write(&local_model, b"weights").unwrap();

        let mut profile = Profile::new(
            "n2",
            "Neutrino-2",
            "fermion-1",
            "neutrino-2",
            "127.0.0.1",
            8088,
        );
        profile.options.insert("ctx".into(), serde_json::json!(131072));
        profile.options.insert("kv".into(), serde_json::json!("auto"));
        profile.options.insert("effort".into(), serde_json::json!("low"));
        profile.options.insert("served_model_name".into(), serde_json::json!("n2-local"));
        profile.options.insert("temperature".into(), serde_json::json!(0.7));
        profile.options.insert("top_p".into(), serde_json::json!(0.9));
        profile.options.insert("max_new".into(), serde_json::json!(4096));
        profile.options.insert("no_spec".into(), serde_json::json!(true));
        profile.extra_args = vec!["--draft".into(), "auto".into()];

        let cmd = FermionAdapter.build_command(&profile, &backend, ws.path()).unwrap();
        assert_eq!(cmd.program, exe);
        assert_eq!(
            cmd.args,
            vec![
                "serve",
                "neutrino-2",
                "--host",
                "127.0.0.1",
                "--port",
                "8088",
                "--ctx",
                "131072",
                "--kv",
                "auto",
                "--effort",
                "low",
                "--served-model-name",
                "n2-local",
                "--temperature",
                "0.7",
                "--top-p",
                "0.9",
                "--max-new",
                "4096",
                "--no-spec",
                "--draft",
                "auto",
            ]
        );
        let spec = FermionAdapter.launch_spec(&profile, &backend, ws.path()).unwrap();
        let again = FermionAdapter
            .parse_argv(&cmd.argv(), Some(backend_dir.as_path()))
            .unwrap();
        assert_eq!(spec, again);
        assert_eq!(spec.model, "neutrino-2");
        assert_eq!(spec.options.get("ctx"), Some(&SpecValue::Int(131072)));
        assert_eq!(spec.options.get("kv"), None, "kv=auto normalized away");
        assert_eq!(spec.options.get("no_spec"), Some(&SpecValue::Bool(true)));
        assert_eq!(spec.extra_args(), vec!["--draft", "auto"]);

        // Local model path is preserved/canonicalized and validated as a .weights file.
        profile.model = local_model.to_string_lossy().into_owned();
        profile.options.remove("no_spec");
        let issues = FermionAdapter.validate_profile(&profile, &backend, ws.path());
        assert!(issues.is_empty(), "{issues:?}");

        // Missing path and arbitrary .gguf are blocking errors; explicit flag allows legacy GGUF.
        profile.model = ws.path().join("missing.weights").to_string_lossy().into_owned();
        assert!(FermionAdapter
            .validate_profile(&profile, &backend, ws.path())
            .iter()
            .any(|i| i.field == "model" && i.is_error()));
        let gguf = ws.path().join("legacy.gguf");
        fs::write(&gguf, b"gguf").unwrap();
        profile.model = gguf.to_string_lossy().into_owned();
        assert!(FermionAdapter
            .validate_profile(&profile, &backend, ws.path())
            .iter()
            .any(|i| i.field == "model" && i.is_error()));
        profile.extra_args.push("--allow-legacy-gguf".into());
        assert!(FermionAdapter.validate_profile(&profile, &backend, ws.path()).is_empty());
    }

    #[test]
    fn process_identity_recognizes_interpreter_launched_serve_only() {
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("fermion");
        fs::write(&script, "#!/usr/bin/env python3\n").unwrap();
        let resolved = fs::canonicalize(&script).unwrap();
        let a = FermionAdapter;
        let interp = argv(&[
            "/usr/bin/python3",
            script.to_str().unwrap(),
            "serve",
            "neutrino-2",
            "--port",
            "8000",
        ]);
        let effective = a
            .match_process_argv(Path::new("/usr/bin/python3"), &interp, &resolved, None)
            .expect("interpreter-launched fermion serve matches");
        assert_eq!(effective[0], script.to_str().unwrap());
        assert_eq!(effective[1], "serve");
        assert_eq!(a.parse_argv(&effective, None).unwrap().model, "neutrino-2");

        // A non-serve subcommand is not a server process.
        let chat = argv(&["/usr/bin/python3", script.to_str().unwrap(), "chat", "neutrino-2"]);
        assert!(a
            .match_process_argv(Path::new("/usr/bin/python3"), &chat, &resolved, None)
            .is_none());
        // Unrelated Python processes do not match.
        let other = argv(&["/usr/bin/python3", "/tmp/other.py", "serve"]);
        assert!(a
            .match_process_argv(Path::new("/usr/bin/python3"), &other, &resolved, None)
            .is_none());
    }

    #[cfg(unix)]
    #[test]
    fn version_detection_and_mismatch_warning() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let exe = dir.path().join("fermion");
        fs::write(&exe, "#!/bin/sh\necho 'fermion 0.3.99'\n").unwrap();
        fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        let a = FermionAdapter;
        assert_eq!(a.detected_version(&exe).as_deref(), Some("v0.3.99"));
        let warning = a.version_warning(&exe).expect("mismatch warning");
        assert!(warning.contains("v0.3.99") && warning.contains("v0.3.45"), "{warning}");

        fs::write(&exe, "#!/bin/sh\necho 'fermion 0.3.45'\n").unwrap();
        assert!(a.version_warning(&exe).is_none());

        fs::write(&exe, "#!/bin/sh\necho 'no version'\n").unwrap();
        let warning = a.version_warning(&exe).expect("unknown version warning");
        assert!(warning.contains("could not be determined"), "{warning}");
    }

    #[test]
    fn resolve_executable_directory_or_path_behavior() {
        use std::ffi::OsStr;
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("nope");
        assert!(matches!(
            FermionAdapter.resolve_executable(Some(&missing)),
            Err(ExecutableError::DirectoryMissing(_))
        ));
        // Empty directory is treated like None (PATH lookup), deterministic with an empty PATH.
        let saved = env::var_os("PATH");
        let had = saved.is_some();
        // Do not mutate PATH in parallel tests: use the helper directly.
        assert!(matches!(
            super::super::find_executable_on_path("definitely-missing-fermion", Some(OsStr::new(""))),
            Err(ExecutableError::NotFoundOnPath { .. })
        ));
        let _ = (had, saved);
    }
}
