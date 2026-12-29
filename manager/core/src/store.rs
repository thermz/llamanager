//! Workspace layout, loading and CRUD with atomic JSON persistence (SPEC §5).
//!
//! Layout:
//! ```text
//! <workspace>/
//! ├── backends/<backend-id>.json
//! ├── profiles/<profile-id>.json
//! ├── system-prompts/<prompt-id>.json
//! └── settings.json
//! ```
//!
//! Loading is resilient: an invalid file produces a non-fatal [`ConfigIssue`] and is
//! excluded, while all other files are still loaded. Files are never modified by loading.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde_json::Value;

use crate::adapter::{Adapter, AdapterRegistry};
use crate::atomic::write_json_atomic;
use crate::model::{
    LocalBackend, Profile, SystemPrompt, WorkspaceSettings, SCHEMA_VERSION,
};
use crate::slug::{is_valid_id, MAX_ID_LEN};
use crate::validation::{has_errors, validate_host, Severity, ValidationIssue};

pub const BACKENDS_DIR: &str = "backends";
pub const PROFILES_DIR: &str = "profiles";
pub const SYSTEM_PROMPTS_DIR: &str = "system-prompts";
pub const SETTINGS_FILE: &str = "settings.json";

/// Fatal errors preventing a folder from being used as a workspace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkspaceError {
    NotFound(PathBuf),
    NotADirectory(PathBuf),
    NotAccessible { path: PathBuf, message: String },
}

impl fmt::Display for WorkspaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WorkspaceError::NotFound(p) => {
                write!(f, "Workspace folder does not exist: {}", p.display())
            }
            WorkspaceError::NotADirectory(p) => {
                write!(f, "Workspace path is not a folder: {}", p.display())
            }
            WorkspaceError::NotAccessible { path, message } => {
                write!(f, "Workspace folder is not accessible ({}): {message}", path.display())
            }
        }
    }
}

impl std::error::Error for WorkspaceError {}

/// Non-fatal problem found while loading a workspace (invalid file, unhealthy backend,
/// invalid settings). Shown to the user; never stops the app.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigIssue {
    /// File (relative to the workspace) or area the issue refers to, e.g. `profiles/foo.json`.
    pub file: String,
    pub message: String,
    pub severity: Severity,
}

impl ConfigIssue {
    pub fn error(file: impl Into<String>, message: impl Into<String>) -> Self {
        Self { file: file.into(), message: message.into(), severity: Severity::Error }
    }

    pub fn warning(file: impl Into<String>, message: impl Into<String>) -> Self {
        Self { file: file.into(), message: message.into(), severity: Severity::Warning }
    }

    /// Single-line text for banners: `file: message`.
    pub fn text(&self) -> String {
        format!("{}: {}", self.file, self.message)
    }
}

impl fmt::Display for ConfigIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.file, self.message)
    }
}

/// Health of a Local Backend: whether its runtime executable currently resolves, plus
/// non-blocking warnings (PATH fallback not found, version/VCG).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BackendHealth {
    pub executable: Option<PathBuf>,
    /// Blocking executable error (a configured directory is missing the executable, or the
    /// directory itself is invalid).
    pub error: Option<String>,
    /// Non-blocking warning when no direct directory is configured and the executable is not
    /// found on PATH. The backend can be saved; it cannot start until resolved.
    pub path_warning: Option<String>,
    /// Detected runtime version (normalized with leading `v`), when determinable.
    pub version: Option<String>,
    /// Non-blocking VCG compatibility warning, when applicable.
    pub version_warning: Option<String>,
}

impl BackendHealth {
    pub fn is_ok(&self) -> bool {
        self.error.is_none() && self.path_warning.is_none()
    }

    /// Resolves the executable using the adapter registered for the backend (directory when
    /// provided, otherwise PATH) and probes the runtime version against the VCG.
    pub fn check(adapter: &dyn Adapter, workspace_root: &Path, backend: &LocalBackend) -> Self {
        let has_direct_directory = !backend.directory.as_os_str().is_empty();
        match crate::adapter::resolve_backend_executable(adapter, workspace_root, backend) {
            Ok(exe) => {
                let status = adapter.version_status(&exe);
                let version = match &status {
                    crate::adapter::VersionStatus::Compatible { detected, .. } => detected.clone(),
                    crate::adapter::VersionStatus::Mismatch { detected, .. } => Some(detected.clone()),
                    crate::adapter::VersionStatus::Unknown { .. } => None,
                };
                let version_warning = adapter.version_warning_for_status(&status);
                Self {
                    executable: Some(exe),
                    error: None,
                    path_warning: None,
                    version,
                    version_warning,
                }
            }
            Err(e) => {
                // When no direct path is configured in the app, a missing PATH executable is
                // a non-blocking warning: the backend may still be saved and edited. A broken
                // explicitly configured directory remains a blocking error.
                let (error, path_warning) = if has_direct_directory {
                    (Some(e.to_string()), None)
                } else {
                    (None, Some(e.to_string()))
                };
                Self {
                    executable: None,
                    error,
                    path_warning,
                    version: None,
                    version_warning: None,
                }
            }
        }
    }
}

/// Snapshot of a workspace loaded from disk.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedWorkspace {
    pub root: PathBuf,
    pub settings: WorkspaceSettings,
    /// Whether `settings.json` exists on disk.
    pub settings_exists: bool,
    pub backends: Vec<LocalBackend>,
    pub backend_health: BTreeMap<String, BackendHealth>,
    pub profiles: Vec<Profile>,
    /// System prompt library loaded from `system-prompts/<id>.json`.
    pub system_prompts: Vec<SystemPrompt>,
    pub issues: Vec<ConfigIssue>,
}

impl LoadedWorkspace {
    pub fn backend(&self, id: &str) -> Option<&LocalBackend> {
        self.backends.iter().find(|b| b.id == id)
    }

    pub fn profile(&self, id: &str) -> Option<&Profile> {
        self.profiles.iter().find(|p| p.id == id)
    }

    pub fn system_prompt(&self, id: &str) -> Option<&SystemPrompt> {
        self.system_prompts.iter().find(|p| p.id == id)
    }

    pub fn health(&self, backend_id: &str) -> Option<&BackendHealth> {
        self.backend_health.get(backend_id)
    }

    /// Health of a backend, or a default unhealthy entry when it is unknown.
    pub fn health_or_missing(&self, backend_id: &str) -> BackendHealth {
        self.backend_health.get(backend_id).cloned().unwrap_or(BackendHealth {
            executable: None,
            error: Some("Local Backend not found.".to_string()),
            path_warning: None,
            version: None,
            version_warning: None,
        })
    }
}

/// Errors from saving or deleting configuration files.
#[derive(Debug, Clone, PartialEq)]
pub enum SaveError {
    Validation(Vec<ValidationIssue>),
    Io { path: PathBuf, message: String },
}

impl SaveError {
    pub fn io(path: impl Into<PathBuf>, err: impl fmt::Display) -> Self {
        SaveError::Io { path: path.into(), message: err.to_string() }
    }
}

impl fmt::Display for SaveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SaveError::Validation(issues) => {
                let text: Vec<String> = issues.iter().map(|i| i.to_string()).collect();
                write!(f, "{}", text.join("; "))
            }
            SaveError::Io { path, message } => write!(f, "Cannot write {}: {message}", path.display()),
        }
    }
}

impl std::error::Error for SaveError {}

// ---------------------------------------------------------------------------------------
// Workspace root and layout
// ---------------------------------------------------------------------------------------

/// Checks that `root` exists, is a directory, and can be listed.
pub fn check_root(root: &Path) -> Result<(), WorkspaceError> {
    let meta = match fs::metadata(root) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(WorkspaceError::NotFound(root.to_path_buf()));
        }
        Err(e) => {
            return Err(WorkspaceError::NotAccessible {
                path: root.to_path_buf(),
                message: e.to_string(),
            });
        }
    };
    if !meta.is_dir() {
        return Err(WorkspaceError::NotADirectory(root.to_path_buf()));
    }
    fs::read_dir(root).map_err(|e| WorkspaceError::NotAccessible {
        path: root.to_path_buf(),
        message: e.to_string(),
    })?;
    Ok(())
}

/// Creates the workspace layout (`backends/`, `profiles/`, `system-prompts/`) and a
/// default `settings.json` when missing. Existing files are never overwritten.
pub fn ensure_layout(root: &Path) -> Result<(), WorkspaceError> {
    check_root(root)?;
    for dir in [BACKENDS_DIR, PROFILES_DIR, SYSTEM_PROMPTS_DIR] {
        let path = root.join(dir);
        fs::create_dir_all(&path).map_err(|e| WorkspaceError::NotAccessible {
            path: root.to_path_buf(),
            message: format!("cannot create {}: {e}", path.display()),
        })?;
    }
    let settings_path = root.join(SETTINGS_FILE);
    if !settings_path.exists() {
        let settings = WorkspaceSettings::default_for(root);
        write_json_atomic(&settings_path, &settings).map_err(|e| WorkspaceError::NotAccessible {
            path: root.to_path_buf(),
            message: format!("cannot write {}: {e}", settings_path.display()),
        })?;
    }
    Ok(())
}

/// Default settings for a workspace whose `settings.json` is missing.
pub fn default_settings_for(root: &Path) -> WorkspaceSettings {
    WorkspaceSettings::default_for(root)
}

/// Validates workspace settings before saving.
pub fn validate_settings(settings: &WorkspaceSettings) -> Vec<ValidationIssue> {
    let mut issues = Vec::new();
    if settings.schema_version != SCHEMA_VERSION {
        issues.push(ValidationIssue::error(
            "schema_version",
            format!(
                "unsupported schema_version {} (expected {SCHEMA_VERSION})",
                settings.schema_version
            ),
        ));
    }
    let mut seen: BTreeSet<&Path> = BTreeSet::new();
    for (i, dir) in settings.model_directories.iter().enumerate() {
        if dir.as_os_str().is_empty() || dir.to_string_lossy().trim().is_empty() {
            issues.push(ValidationIssue::error(
                format!("model_directories[{i}]"),
                "Directory path must not be empty.",
            ));
        } else if !seen.insert(dir.as_path()) {
            issues.push(ValidationIssue::warning(
                format!("model_directories[{i}]"),
                "Directory is listed more than once.",
            ));
        }
    }
    issues
}

// ---------------------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------------------

/// A JSON file name that belongs to the configuration store (ignores dot files and
/// non-JSON files, including atomic-write temp files).
fn is_config_json_file(name: &str) -> bool {
    !name.starts_with('.') && name.ends_with(".json") && name.len() > ".json".len()
}

/// Lists `*.json` files in `dir`, sorted by file name. Returns an error message on failure.
fn list_json_files(dir: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    let entries = fs::read_dir(dir).map_err(|e| e.to_string())?;
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()).map(str::to_string) else {
            continue;
        };
        if !is_config_json_file(&name) {
            continue;
        }
        if path.is_file() {
            files.push((name, path));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(files)
}

/// Validates the `schema_version` + `id` envelope shared by backends and profiles.
fn validate_envelope(value: &Value, file_name: &str) -> Result<(), String> {
    match value.get("schema_version") {
        None => return Err("missing field `schema_version` (expected 1)".to_string()),
        Some(v) => match v.as_u64() {
            Some(n) if n == u64::from(SCHEMA_VERSION) => {}
            Some(n) => {
                return Err(format!("unsupported schema_version {n} (expected {SCHEMA_VERSION})"));
            }
            None => return Err("`schema_version` must be the integer 1".to_string()),
        },
    }
    let stem = file_name.strip_suffix(".json").unwrap_or(file_name);
    match value.get("id").and_then(Value::as_str) {
        None => Err("missing string field `id`".to_string()),
        Some(id) if id != stem => Err(format!(
            "id \"{id}\" does not match the file name \"{file_name}\" (expected id \"{stem}\")"
        )),
        Some(id) if !is_valid_id(id) => Err(format!(
            "id \"{id}\" is not a valid slug (must match [a-z0-9][a-z0-9._-]*, max {MAX_ID_LEN} characters)"
        )),
        Some(_) => Ok(()),
    }
}

fn read_json_value(path: &Path) -> Result<Value, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("cannot read file: {e}"))?;
    serde_json::from_str::<Value>(&text).map_err(|e| format!("invalid JSON: {e}"))
}

struct RawBackend {
    backend: LocalBackend,
    health: BackendHealth,
}

/// Parses and checks one backend file. `Err` means the file is invalid and excluded;
/// `Ok` with an unhealthy `BackendHealth` means the file is valid but the executable
/// does not currently resolve (reported as an issue while keeping the backend usable).
fn load_backend_file(
    path: &Path,
    file_name: &str,
    root: &Path,
    registry: &AdapterRegistry,
) -> Result<RawBackend, String> {
    let value = read_json_value(path)?;
    validate_envelope(&value, file_name)?;
    let backend: LocalBackend =
        serde_json::from_value(value).map_err(|e| format!("invalid Local Backend: {e}"))?;

    if backend.name.trim().is_empty() {
        return Err("name: Name is required.".to_string());
    }
    let Some(adapter) = registry.get(&backend.adapter) else {
        let known: Vec<&str> = registry.adapters().map(|a| a.id()).collect();
        return Err(format!(
            "adapter: \"{}\" is not available (compiled-in adapters: {})",
            backend.adapter,
            known.join(", ")
        ));
    };
    let health = BackendHealth::check(adapter, root, &backend);
    Ok(RawBackend { backend, health })
}

fn load_backends(
    root: &Path,
    registry: &AdapterRegistry,
    issues: &mut Vec<ConfigIssue>,
) -> (Vec<LocalBackend>, BTreeMap<String, BackendHealth>) {
    let dir = root.join(BACKENDS_DIR);
    let mut backends = Vec::new();
    let mut health_map = BTreeMap::new();

    let files = match list_json_files(&dir) {
        Ok(f) => f,
        Err(e) => {
            issues.push(ConfigIssue::error(BACKENDS_DIR, format!("cannot read directory: {e}")));
            return (backends, health_map);
        }
    };

    for (file_name, path) in files {
        let rel = format!("{BACKENDS_DIR}/{file_name}");
        match load_backend_file(&path, &file_name, root, registry) {
            Ok(raw) => {
                if let Some(err) = &raw.health.error {
                    issues.push(ConfigIssue::error(rel, format!("directory: {err}")));
                }
                health_map.insert(raw.backend.id.clone(), raw.health);
                backends.push(raw.backend);
            }
            Err(message) => issues.push(ConfigIssue::error(rel, message)),
        }
    }

    backends.sort_by(|a, b| {
        a.name
            .to_lowercase()
            .cmp(&b.name.to_lowercase())
            .then_with(|| a.id.cmp(&b.id))
    });
    (backends, health_map)
}

fn load_profiles(
    root: &Path,
    registry: &AdapterRegistry,
    backends: &[LocalBackend],
    issues: &mut Vec<ConfigIssue>,
) -> Vec<Profile> {
    let dir = root.join(PROFILES_DIR);
    let mut profiles = Vec::new();

    let files = match list_json_files(&dir) {
        Ok(f) => f,
        Err(e) => {
            issues.push(ConfigIssue::error(PROFILES_DIR, format!("cannot read directory: {e}")));
            return profiles;
        }
    };

    for (file_name, path) in files {
        let rel = format!("{PROFILES_DIR}/{file_name}");
        let result = (|| -> Result<Profile, String> {
            let value = read_json_value(&path)?;
            validate_envelope(&value, &file_name)?;
            let profile: Profile =
                serde_json::from_value(value).map_err(|e| format!("invalid Profile: {e}"))?;
            let found = validate_profile(&profile, root, backends, registry);
            let errors: Vec<String> = found
                .iter()
                .filter(|i| i.is_error())
                .map(|i| i.to_string())
                .collect();
            if errors.is_empty() {
                Ok(profile)
            } else {
                Err(errors.join("; "))
            }
        })();
        match result {
            Ok(profile) => profiles.push(profile),
            Err(message) => issues.push(ConfigIssue::error(rel, message)),
        }
    }

    profiles.sort_by(|a, b| {
        a.name
            .to_lowercase()
            .cmp(&b.name.to_lowercase())
            .then_with(|| a.id.cmp(&b.id))
    });
    profiles
}

fn load_system_prompts(root: &Path, issues: &mut Vec<ConfigIssue>) -> Vec<SystemPrompt> {
    let dir = root.join(SYSTEM_PROMPTS_DIR);
    let mut prompts = Vec::new();
    let files = match list_json_files(&dir) {
        Ok(f) => f,
        Err(e) => {
            issues.push(ConfigIssue::error(SYSTEM_PROMPTS_DIR, format!("cannot read directory: {e}")));
            return prompts;
        }
    };
    for (file_name, path) in files {
        let rel = format!("{SYSTEM_PROMPTS_DIR}/{file_name}");
        let result = (|| -> Result<SystemPrompt, String> {
            let value = read_json_value(&path)?;
            validate_envelope(&value, &file_name)?;
            let prompt: SystemPrompt = serde_json::from_value(value)
                .map_err(|e| format!("invalid System Prompt: {e}"))?;
            let found = validate_system_prompt(&prompt);
            let errors: Vec<String> = found
                .iter()
                .filter(|i| i.is_error())
                .map(|i| i.to_string())
                .collect();
            if errors.is_empty() {
                Ok(prompt)
            } else {
                Err(errors.join("; "))
            }
        })();
        match result {
            Ok(prompt) => prompts.push(prompt),
            Err(message) => issues.push(ConfigIssue::error(rel, message)),
        }
    }
    prompts.sort_by(|a, b| {
        a.name
            .to_lowercase()
            .cmp(&b.name.to_lowercase())
            .then_with(|| a.id.cmp(&b.id))
    });
    prompts
}

fn load_settings(root: &Path, issues: &mut Vec<ConfigIssue>) -> (WorkspaceSettings, bool) {
    let path = root.join(SETTINGS_FILE);
    if !path.exists() {
        return (default_settings_for(root), false);
    }
    let parsed = (|| -> Result<WorkspaceSettings, String> {
        let text = fs::read_to_string(&path).map_err(|e| format!("cannot read file: {e}"))?;
        let value: Value =
            serde_json::from_str(&text).map_err(|e| format!("invalid JSON: {e}"))?;
        if let Some(v) = value.get("schema_version") {
            match v.as_u64() {
                Some(n) if n == u64::from(SCHEMA_VERSION) => {}
                Some(n) => {
                    return Err(format!("unsupported schema_version {n} (expected {SCHEMA_VERSION})"));
                }
                None => return Err("`schema_version` must be the integer 1".to_string()),
            }
        }
        serde_json::from_value::<WorkspaceSettings>(value)
            .map_err(|e| format!("invalid settings: {e}"))
    })();

    match parsed {
        Ok(settings) => {
            let found = validate_settings(&settings);
            let errors: Vec<String> =
                found.iter().filter(|i| i.is_error()).map(|i| i.to_string()).collect();
            if errors.is_empty() {
                (settings, true)
            } else {
                issues.push(ConfigIssue::error(SETTINGS_FILE, errors.join("; ")));
                (default_settings_for(root), true)
            }
        }
        Err(message) => {
            issues.push(ConfigIssue::error(SETTINGS_FILE, message));
            (default_settings_for(root), true)
        }
    }
}

/// Loads a workspace from disk without modifying anything.
///
/// Returns an error only when the workspace folder itself is unusable. Every other problem
/// (invalid settings file, invalid backend/profile files, missing executables) is reported
/// in [`LoadedWorkspace::issues`] while valid files are still returned.
pub fn load_workspace(root: &Path, registry: &AdapterRegistry) -> Result<LoadedWorkspace, WorkspaceError> {
    check_root(root)?;
    let mut issues = Vec::new();
    let (settings, settings_exists) = load_settings(root, &mut issues);
    let (backends, backend_health) = load_backends(root, registry, &mut issues);
    let profiles = load_profiles(root, registry, &backends, &mut issues);
    let system_prompts = load_system_prompts(root, &mut issues);

    Ok(LoadedWorkspace {
        root: root.to_path_buf(),
        settings,
        settings_exists,
        backends,
        backend_health,
        profiles,
        system_prompts,
        issues,
    })
}

/// Validates the workspace folder, creates the layout if needed (never overwriting
/// existing files) and loads all configuration.
pub fn open_workspace(root: &Path, registry: &AdapterRegistry) -> Result<LoadedWorkspace, WorkspaceError> {
    ensure_layout(root)?;
    load_workspace(root, registry)
}

// ---------------------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------------------

/// Validates a Local Backend (blocking errors: name, adapter, directory + executable).
pub fn validate_backend(
    backend: &LocalBackend,
    registry: &AdapterRegistry,
    workspace_root: &Path,
) -> Vec<ValidationIssue> {
    let mut issues = Vec::new();
    if backend.schema_version != SCHEMA_VERSION {
        issues.push(ValidationIssue::error(
            "schema_version",
            format!("unsupported schema_version {} (expected {SCHEMA_VERSION})", backend.schema_version),
        ));
    }
    if !is_valid_id(&backend.id) {
        issues.push(ValidationIssue::error(
            "id",
            format!("ID must be a slug matching [a-z0-9][a-z0-9._-]* (max {MAX_ID_LEN} characters)."),
        ));
    }
    if backend.name.trim().is_empty() {
        issues.push(ValidationIssue::error("name", "Name is required."));
    }
    match registry.get(&backend.adapter) {
        None => {
            let message = if backend.adapter.trim().is_empty() {
                "Adapter is required.".to_string()
            } else {
                format!("Unknown adapter \"{}\".", backend.adapter)
            };
            issues.push(ValidationIssue::error("adapter", message));
        }
        Some(adapter) => {
            if let Err(e) =
                crate::adapter::resolve_backend_executable(adapter, workspace_root, backend)
            {
                if backend.directory.as_os_str().is_empty()
                    && matches!(e, crate::adapter::ExecutableError::NotFoundOnPath { .. })
                {
                    // No direct path configured in the app: falling back to PATH and not
                    // finding the executable is a non-blocking yellow warning, not an error.
                    issues.push(ValidationIssue::warning(
                        "directory",
                        format!(
                            "{e}. You can still save the Local Backend, but it cannot start until the executable is available on PATH or a directory is configured."
                        ),
                    ));
                } else {
                    issues.push(ValidationIssue::error("directory", e.to_string()));
                }
            }
        }
    }
    issues
}

/// Validates a Profile: core base fields + backend existence/compatibility + adapter
/// validation (options and model). Missing model files are warnings; everything else is
/// an error unless noted.
pub fn validate_profile(
    profile: &Profile,
    workspace_root: &Path,
    backends: &[LocalBackend],
    registry: &AdapterRegistry,
) -> Vec<ValidationIssue> {
    let mut issues = Vec::new();
    if profile.schema_version != SCHEMA_VERSION {
        issues.push(ValidationIssue::error(
            "schema_version",
            format!("unsupported schema_version {} (expected {SCHEMA_VERSION})", profile.schema_version),
        ));
    }
    if !is_valid_id(&profile.id) {
        issues.push(ValidationIssue::error(
            "id",
            format!("ID must be a slug matching [a-z0-9][a-z0-9._-]* (max {MAX_ID_LEN} characters)."),
        ));
    }
    if profile.name.trim().is_empty() {
        issues.push(ValidationIssue::error("name", "Name is required."));
    }
    if let Err(message) = validate_host(&profile.host) {
        issues.push(ValidationIssue::error("host", message));
    }
    if profile.port == 0 {
        issues.push(ValidationIssue::error("port", "Port must be between 1 and 65535."));
    }
    for (i, arg) in profile.extra_args.iter().enumerate() {
        if arg.trim().is_empty() {
            issues.push(ValidationIssue::error(
                format!("extra_args[{i}]"),
                "Argument must not be empty.",
            ));
        } else if arg.contains('\0') {
            issues.push(ValidationIssue::error(
                format!("extra_args[{i}]"),
                "Argument must not contain NUL characters.",
            ));
        }
    }

    match backends.iter().find(|b| b.id == profile.backend) {
        None => {
            let message = if profile.backend.trim().is_empty() {
                "Local Backend is required.".to_string()
            } else {
                format!("Local Backend \"{}\" was not found.", profile.backend)
            };
            issues.push(ValidationIssue::error("backend", message));
        }
        Some(backend) => match registry.get(&backend.adapter) {
            None => issues.push(ValidationIssue::error(
                "backend",
                format!(
                    "Local Backend \"{}\" uses adapter \"{}\", which is not available.",
                    backend.id, backend.adapter
                ),
            )),
            Some(adapter) => {
                issues.extend(adapter.validate_profile(profile, backend, workspace_root));
            }
        },
    }
    issues
}

/// Maximum length of a single system prompt tag (characters).
pub const MAX_TAG_LEN: usize = 48;

/// Validates a System Prompt: id, name, tags and text (SPEC §5.3).
pub fn validate_system_prompt(prompt: &SystemPrompt) -> Vec<ValidationIssue> {
    let mut issues = Vec::new();
    if prompt.schema_version != SCHEMA_VERSION {
        issues.push(ValidationIssue::error(
            "schema_version",
            format!(
                "unsupported schema_version {} (expected {SCHEMA_VERSION})",
                prompt.schema_version
            ),
        ));
    }
    if !is_valid_id(&prompt.id) {
        issues.push(ValidationIssue::error(
            "id",
            format!("ID must be a slug matching [a-z0-9][a-z0-9._-]* (max {MAX_ID_LEN} characters)."),
        ));
    }
    if prompt.name.trim().is_empty() {
        issues.push(ValidationIssue::error("name", "Name is required."));
    }
    if prompt.text.trim().is_empty() {
        issues.push(ValidationIssue::error("text", "Text is required."));
    }
    for (i, tag) in prompt.tags.iter().enumerate() {
        let trimmed = tag.trim();
        if trimmed.is_empty() {
            issues.push(ValidationIssue::error(
                format!("tags[{i}]"),
                "Tag must not be empty.",
            ));
        } else if trimmed.chars().any(|c| c.is_control()) {
            issues.push(ValidationIssue::error(
                format!("tags[{i}]"),
                "Tag must not contain control characters.",
            ));
        } else if trimmed.chars().count() > MAX_TAG_LEN {
            issues.push(ValidationIssue::error(
                format!("tags[{i}]"),
                format!("Tag must be at most {MAX_TAG_LEN} characters."),
            ));
        }
    }
    issues
}

/// Trims tags, drops empty ones and removes case-insensitive duplicates (first spelling wins).
pub fn normalize_prompt_tags(tags: &[String]) -> Vec<String> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut out = Vec::new();
    for tag in tags {
        let trimmed = tag.trim();
        if trimmed.is_empty() {
            continue;
        }
        let key = trimmed.to_lowercase();
        if seen.insert(key) {
            out.push(trimmed.to_string());
        }
    }
    out
}

/// Distinct tags of the library, ordered case-insensitively (used for tag filter chips).
pub fn collect_prompt_tags(prompts: &[SystemPrompt]) -> Vec<String> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut tags: Vec<String> = Vec::new();
    for prompt in prompts {
        for tag in &prompt.tags {
            let trimmed = tag.trim();
            if trimmed.is_empty() {
                continue;
            }
            if seen.insert(trimmed.to_lowercase()) {
                tags.push(trimmed.to_string());
            }
        }
    }
    tags.sort_by(|a, b| a.to_lowercase().cmp(&b.to_lowercase()).then_with(|| a.cmp(b)));
    tags
}

/// Filters the system prompt library for the search/import UI.
///
/// * `tag`: when `Some(t)`, only prompts having a tag equal to `t` (case-insensitive);
/// * `query`: case-insensitive text search over name, tags and text; whitespace-separated
///   terms must all match.
pub fn filter_system_prompts<'a>(
    prompts: &'a [SystemPrompt],
    query: &str,
    tag: Option<&str>,
) -> Vec<&'a SystemPrompt> {
    let tag = tag.map(str::trim).filter(|t| !t.is_empty());
    let terms: Vec<String> = query
        .to_lowercase()
        .split_whitespace()
        .map(str::to_string)
        .collect();
    prompts
        .iter()
        .filter(|prompt| match tag {
            Some(tag) => prompt.tags.iter().any(|t| t.trim().eq_ignore_ascii_case(tag)),
            None => true,
        })
        .filter(|prompt| {
            if terms.is_empty() {
                return true;
            }
            let haystack = format!(
                "{}\n{}\n{}",
                prompt.name.to_lowercase(),
                prompt.tags.join(" ").to_lowercase(),
                prompt.text.to_lowercase()
            );
            terms.iter().all(|term| haystack.contains(term))
        })
        .collect()
}

// ---------------------------------------------------------------------------------------
// CRUD (atomic writes)
// ---------------------------------------------------------------------------------------

fn entity_path(root: &Path, dir: &str, id: &str) -> Result<PathBuf, SaveError> {
    if !is_valid_id(id) {
        return Err(SaveError::Validation(vec![ValidationIssue::error(
            "id",
            format!("ID \"{id}\" is not a valid slug."),
        )]));
    }
    Ok(root.join(dir).join(format!("{id}.json")))
}

/// Validates and atomically writes `profiles/<id>.json`.
///
/// `loaded` supplies the current Local Backends for validation. Validation warnings are
/// returned on success through the second element of the tuple.
pub fn save_profile(
    loaded: &LoadedWorkspace,
    registry: &AdapterRegistry,
    profile: &Profile,
) -> Result<Vec<ValidationIssue>, SaveError> {
    let issues = validate_profile(profile, &loaded.root, &loaded.backends, registry);
    if has_errors(&issues) {
        return Err(SaveError::Validation(issues));
    }
    let path = entity_path(&loaded.root, PROFILES_DIR, &profile.id)?;
    write_json_atomic(&path, profile).map_err(|e| SaveError::io(&path, e))?;
    Ok(issues.into_iter().filter(|i| !i.is_error()).collect())
}

/// Deletes `profiles/<id>.json`. Deleting an already missing file succeeds.
pub fn delete_profile(root: &Path, id: &str) -> Result<(), SaveError> {
    let path = entity_path(root, PROFILES_DIR, id)?;
    match fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(SaveError::io(&path, e)),
    }
}

/// Validates (name, adapter, directory + executable) and atomically writes
/// `backends/<id>.json`.
pub fn save_backend(
    loaded: &LoadedWorkspace,
    registry: &AdapterRegistry,
    backend: &LocalBackend,
) -> Result<(), SaveError> {
    let issues = validate_backend(backend, registry, &loaded.root);
    if has_errors(&issues) {
        return Err(SaveError::Validation(issues));
    }
    let path = entity_path(&loaded.root, BACKENDS_DIR, &backend.id)?;
    write_json_atomic(&path, backend).map_err(|e| SaveError::io(&path, e))
}

/// Deletes `backends/<id>.json`. Deleting an already missing file succeeds.
pub fn delete_backend(root: &Path, id: &str) -> Result<(), SaveError> {
    let path = entity_path(root, BACKENDS_DIR, id)?;
    match fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(SaveError::io(&path, e)),
    }
}

/// Validates and atomically writes `system-prompts/<id>.json` (the id matches the file
/// name; tags are trimmed and deduplicated case-insensitively).
pub fn save_system_prompt(root: &Path, prompt: &SystemPrompt) -> Result<(), SaveError> {
    let mut prompt = prompt.clone();
    prompt.name = prompt.name.trim().to_string();
    prompt.tags = normalize_prompt_tags(&prompt.tags);
    let issues = validate_system_prompt(&prompt);
    if has_errors(&issues) {
        return Err(SaveError::Validation(issues));
    }
    let path = entity_path(root, SYSTEM_PROMPTS_DIR, &prompt.id)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| SaveError::io(&path, e))?;
    }
    write_json_atomic(&path, &prompt).map_err(|e| SaveError::io(&path, e))
}

/// Deletes `system-prompts/<id>.json`. Deleting an already missing file succeeds.
pub fn delete_system_prompt(root: &Path, id: &str) -> Result<(), SaveError> {
    let path = entity_path(root, SYSTEM_PROMPTS_DIR, id)?;
    match fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(SaveError::io(&path, e)),
    }
}

/// Validates and atomically writes `<workspace>/settings.json`.
///
/// Duplicate model directories are removed (first occurrence wins) before writing.
pub fn save_settings(root: &Path, settings: &WorkspaceSettings) -> Result<(), SaveError> {
    let issues = validate_settings(settings);
    if has_errors(&issues) {
        return Err(SaveError::Validation(issues));
    }
    let mut deduped = settings.clone();
    let mut seen: BTreeSet<PathBuf> = BTreeSet::new();
    deduped.model_directories.retain(|d| seen.insert(d.clone()));
    let path = root.join(SETTINGS_FILE);
    write_json_atomic(&path, &deduped).map_err(|e| SaveError::io(&path, e))
}

/// Serializable summary of an issue for tests and diagnostics.
#[derive(Debug, Clone, Serialize)]
pub struct IssueSummary {
    pub file: String,
    pub message: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::llama_cpp::{ADAPTER_ID, LlamaCppAdapter};
    use crate::validation::Severity;

    fn fake_llama_bin(dir: &Path) -> PathBuf {
        let bin = dir.join("llama.cpp/bin");
        fs::create_dir_all(&bin).unwrap();
        let exe = bin.join(LlamaCppAdapter::executable_file_name());
        fs::write(&exe, "#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&exe, fs::Permissions::from_mode(0o755)).unwrap();
        }
        bin
    }

    fn write(path: &Path, text: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, text).unwrap();
    }

    const VALID_BACKEND: &str = r#"{
      "schema_version": 1,
      "id": "llama-cpp-1-1-1-dev",
      "name": "llama.cpp (v1.1.1-dev)",
      "adapter": "llama.cpp@v1.1.1-dev",
      "directory": "llama.cpp/bin"
    }"#;

    fn setup_workspace() -> (tempfile::TempDir, PathBuf, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let ws = dir.path().to_path_buf();
        let bin = fake_llama_bin(&ws);
        let models = ws.join("models");
        fs::create_dir_all(&models).unwrap();
        fs::write(models.join("model.gguf"), b"gguf").unwrap();
        write(&ws.join("backends/llama-cpp-1-1-1-dev.json"), VALID_BACKEND);
        (dir, ws, bin)
    }

    #[test]
    fn ensure_layout_creates_dirs_and_default_settings() {
        let dir = tempfile::tempdir().unwrap();
        let ws = dir.path().join("fresh");
        fs::create_dir_all(ws.join("models")).unwrap();
        ensure_layout(&ws).unwrap();
        assert!(ws.join("backends").is_dir());
        assert!(ws.join("profiles").is_dir());
        assert!(ws.join("system-prompts").is_dir());
        let settings: WorkspaceSettings =
            serde_json::from_str(&fs::read_to_string(ws.join("settings.json")).unwrap()).unwrap();
        assert!(settings.watcher_enabled);
        assert_eq!(settings.model_directories, vec![ws.join("models")]);
        assert_eq!(settings.schema_version, 1);

        // Existing settings are never overwritten.
        write(&ws.join("settings.json"), r#"{"schema_version": 1, "watcher_enabled": false}"#);
        ensure_layout(&ws).unwrap();
        let text = fs::read_to_string(ws.join("settings.json")).unwrap();
        assert!(text.contains("false"));
    }

    #[test]
    fn ensure_layout_without_models_dir_uses_empty_dirs() {
        let dir = tempfile::tempdir().unwrap();
        let ws = dir.path().join("empty");
        fs::create_dir_all(&ws).unwrap();
        ensure_layout(&ws).unwrap();
        let settings: WorkspaceSettings =
            serde_json::from_str(&fs::read_to_string(ws.join("settings.json")).unwrap()).unwrap();
        assert!(settings.model_directories.is_empty());
    }

    #[test]
    fn missing_or_invalid_root_errors() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing");
        assert_eq!(check_root(&missing), Err(WorkspaceError::NotFound(missing.clone())));
        let file = dir.path().join("file.txt");
        fs::write(&file, "x").unwrap();
        assert_eq!(check_root(&file), Err(WorkspaceError::NotADirectory(file.clone())));
        let registry = AdapterRegistry::with_builtin();
        let err = open_workspace(&missing, &registry).unwrap_err();
        assert!(err.to_string().contains("does not exist"));
    }

    #[test]
    fn load_workspace_parses_valid_files_and_ignores_other_files() {
        let (_dir, ws, _bin) = setup_workspace();
        write(
            &ws.join("profiles/minicpm5-15b-uncensored.json"),
            r#"{
              "schema_version": 1,
              "id": "minicpm5-15b-uncensored",
              "name": "MiniCPM5 15B Uncensored",
              "backend": "llama-cpp-1-1-1-dev",
              "model": "models/model.gguf",
              "host": "127.0.0.1",
              "port": 8084,
              "options": {
                "alias": "minicpm5-15b-uncensored",
                "ctx_size": 131072,
                "n_gpu_layers": 99,
                "flash_attn": true,
                "jinja": true,
                "reasoning_format": "deepseek",
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20
              },
              "extra_args": []
            }"#,
        );
        // Files that must be ignored silently.
        write(&ws.join("profiles/.hidden.json"), "{ broken");
        write(&ws.join("profiles/.tmp.json.tmp-1-2"), "{ broken");
        write(&ws.join("profiles/notes.txt"), "hello");
        write(&ws.join("profiles/README.md"), "hello");

        let registry = AdapterRegistry::with_builtin();
        let loaded = open_workspace(&ws, &registry).unwrap();
        assert!(loaded.issues.is_empty(), "{:?}", loaded.issues);
        assert_eq!(loaded.backends.len(), 1);
        assert_eq!(loaded.backends[0].id, "llama-cpp-1-1-1-dev");
        assert!(loaded.health("llama-cpp-1-1-1-dev").unwrap().is_ok());
        assert_eq!(loaded.profiles.len(), 1);
        let p = &loaded.profiles[0];
        assert_eq!(p.options["ctx_size"], serde_json::json!(131072));
        assert_eq!(p.options["flash_attn"], serde_json::json!(true));
        assert!(loaded.settings.watcher_enabled);
        assert!(loaded.settings_exists);
    }

    #[test]
    fn invalid_files_are_reported_without_hiding_valid_ones() {
        let (_dir, ws, _bin) = setup_workspace();
        let registry = AdapterRegistry::with_builtin();
        open_workspace(&ws, &registry).unwrap();

        // Valid profile.
        write(
            &ws.join("profiles/good.json"),
            r#"{"schema_version":1,"id":"good","name":"Good","backend":"llama-cpp-1-1-1-dev","model":"models/model.gguf","port":8080}"#,
        );
        // Invalid JSON.
        write(&ws.join("profiles/broken-json.json"), "{ nope");
        // id mismatch.
        write(
            &ws.join("profiles/mismatch.json"),
            r#"{"schema_version":1,"id":"other","name":"X","backend":"llama-cpp-1-1-1-dev","model":"models/model.gguf","port":8080}"#,
        );
        // Unknown schema version.
        write(
            &ws.join("profiles/future.json"),
            r#"{"schema_version":2,"id":"future","name":"X","backend":"llama-cpp-1-1-1-dev","model":"models/model.gguf","port":8080}"#,
        );
        // Missing backend.
        write(
            &ws.join("profiles/no-backend.json"),
            r#"{"schema_version":1,"id":"no-backend","name":"X","backend":"ghost","model":"models/model.gguf","port":8080}"#,
        );
        // Invalid option value + unknown option.
        write(
            &ws.join("profiles/bad-options.json"),
            r#"{"schema_version":1,"id":"bad-options","name":"X","backend":"llama-cpp-1-1-1-dev","model":"models/model.gguf","port":8080,"options":{"ctx_size":"big","wat":1}}"#,
        );
        // Port 0 and invalid host.
        write(
            &ws.join("profiles/bad-base.json"),
            r#"{"schema_version":1,"id":"bad-base","name":"X","backend":"llama-cpp-1-1-1-dev","model":"models/model.gguf","port":0,"host":"bad host"}"#,
        );
        // Missing model file: loaded as valid (warning only).
        write(
            &ws.join("profiles/model-missing.json"),
            r#"{"schema_version":1,"id":"model-missing","name":"Model Missing","backend":"llama-cpp-1-1-1-dev","model":"models/nope.gguf","port":8081}"#,
        );
        // Invalid backend files.
        write(&ws.join("backends/unknown-adapter.json"), r#"{"schema_version":1,"id":"unknown-adapter","name":"X","adapter":"nope@1","directory":"."}"#);
        write(&ws.join("backends/bad-json.json"), "[");

        let loaded = load_workspace(&ws, &registry).unwrap();
        let ids: Vec<&str> = loaded.profiles.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(ids, vec!["good", "model-missing"]);
        let backend_ids: Vec<&str> = loaded.backends.iter().map(|b| b.id.as_str()).collect();
        assert_eq!(backend_ids, vec!["llama-cpp-1-1-1-dev"]);

        let issue_texts: Vec<String> = loaded.issues.iter().map(ConfigIssue::text).collect();
        let expect = |needle: &str| {
            assert!(
                issue_texts.iter().any(|t| t.contains(needle)),
                "missing issue containing {needle:?} in {issue_texts:#?}"
            );
        };
        expect("profiles/broken-json.json: invalid JSON");
        expect("profiles/mismatch.json: id \"other\" does not match the file name \"mismatch.json\"");
        expect("profiles/future.json: unsupported schema_version 2 (expected 1)");
        expect("profiles/no-backend.json: backend: Local Backend \"ghost\" was not found.");
        expect("profiles/bad-options.json: options.ctx_size: must be an integer");
        expect("options.wat: unknown option for this adapter");
        expect("port: Port must be between 1 and 65535.");
        expect("host: Host must not contain spaces");
        expect("backends/unknown-adapter.json: adapter: \"nope@1\" is not available");
        expect("backends/bad-json.json: invalid JSON");
        // The valid + warning-only profiles produce no global issues.
        assert!(!issue_texts.iter().any(|t| t.contains("profiles/good.json")));
        assert!(!issue_texts.iter().any(|t| t.contains("profiles/model-missing.json")));
        // All issues are errors here.
        assert!(loaded.issues.iter().all(|i| i.severity == Severity::Error));
    }

    #[test]
    fn unhealthy_backend_is_kept_but_reported() {
        let dir = tempfile::tempdir().unwrap();
        let ws = dir.path().to_path_buf();
        ensure_layout(&ws).unwrap();
        // Backend points to a folder without the executable.
        write(
            &ws.join("backends/llama-cpp-1-1-1-dev.json"),
            r#"{"schema_version":1,"id":"llama-cpp-1-1-1-dev","name":"llama.cpp (v1.1.1-dev)","adapter":"llama.cpp@v1.1.1-dev","directory":"llama.cpp/bin"}"#,
        );
        write(
            &ws.join("profiles/p.json"),
            r#"{"schema_version":1,"id":"p","name":"P","backend":"llama-cpp-1-1-1-dev","model":"m.gguf","port":8080}"#,
        );
        let registry = AdapterRegistry::with_builtin();
        let loaded = load_workspace(&ws, &registry).unwrap();
        assert_eq!(loaded.backends.len(), 1);
        let health = loaded.health("llama-cpp-1-1-1-dev").unwrap();
        assert!(!health.is_ok());
        assert!(health.error.as_ref().unwrap().contains("does not exist"));
        assert_eq!(loaded.profiles.len(), 1, "profile stays valid while backend is unhealthy");
        assert!(loaded.issues.iter().any(|i| i.file == "backends/llama-cpp-1-1-1-dev.json" && i.message.contains("does not exist")));
    }

    #[test]
    fn invalid_settings_fall_back_to_defaults_with_issue() {
        let (_dir, ws, _bin) = setup_workspace();
        write(&ws.join("settings.json"), r#"{"schema_version": 3, "watcher_enabled": false}"#);
        let registry = AdapterRegistry::with_builtin();
        let loaded = load_workspace(&ws, &registry).unwrap();
        assert!(loaded.settings.watcher_enabled);
        assert!(loaded.issues.iter().any(|i| i.file == "settings.json" && i.message.contains("schema_version 3")));

        write(&ws.join("settings.json"), "{ nope");
        let loaded = load_workspace(&ws, &registry).unwrap();
        assert!(loaded.settings.watcher_enabled);
        assert!(loaded.issues.iter().any(|i| i.file == "settings.json" && i.message.contains("invalid JSON")));

        write(&ws.join("settings.json"), r#"{"model_directories": [""]}"#);
        let loaded = load_workspace(&ws, &registry).unwrap();
        assert_eq!(loaded.settings, WorkspaceSettings::default_for(&ws));
        assert!(loaded.issues.iter().any(|i| i.file == "settings.json" && i.message.contains("must not be empty")));
    }

    #[test]
    fn save_profile_roundtrip_and_reload() {
        let (_dir, ws, _bin) = setup_workspace();
        let registry = AdapterRegistry::with_builtin();
        let loaded = open_workspace(&ws, &registry).unwrap();

        let mut profile = Profile::new(
            "qwen3-5-4b",
            "Qwen3.5 4B",
            "llama-cpp-1-1-1-dev",
            ws.join("models/model.gguf").to_string_lossy(),
            "127.0.0.1",
            8082,
        );
        profile.options.insert("ctx_size".into(), serde_json::json!(65536));
        profile.options.insert("flash_attn".into(), serde_json::json!(true));
        profile.extra_args = vec!["--jinja".into(), "--verbose".into()];

        let warnings = save_profile(&loaded, &registry, &profile).unwrap();
        assert!(warnings.is_empty());

        let path = ws.join("profiles/qwen3-5-4b.json");
        let text = fs::read_to_string(&path).unwrap();
        let value: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["schema_version"], 1);
        assert_eq!(value["id"], "qwen3-5-4b");
        assert_eq!(value["backend"], "llama-cpp-1-1-1-dev");
        assert_eq!(value["port"], 8082);
        assert_eq!(value["options"]["ctx_size"], 65536);
        assert_eq!(value["extra_args"], serde_json::json!(["--jinja", "--verbose"]));

        // Reload from disk -> identical profile, no issues.
        let reloaded = load_workspace(&ws, &registry).unwrap();
        assert!(reloaded.issues.is_empty(), "{:?}", reloaded.issues);
        assert_eq!(reloaded.profile("qwen3-5-4b"), Some(&profile));
    }

    #[test]
    fn save_profile_blocks_invalid_data_and_writes_nothing() {
        let (_dir, ws, _bin) = setup_workspace();
        let registry = AdapterRegistry::with_builtin();
        let loaded = open_workspace(&ws, &registry).unwrap();

        let mut profile = Profile::new(
            "p",
            "  ",
            "llama-cpp-1-1-1-dev",
            "models/model.gguf",
            "bad host",
            0,
        );
        profile.options.insert("ctx_size".into(), serde_json::json!("lots"));
        profile.options.insert("bogus".into(), serde_json::json!(1));
        profile.extra_args = vec!["".into()];
        let err = save_profile(&loaded, &registry, &profile).unwrap_err();
        let SaveError::Validation(issues) = err else { panic!("expected validation error") };
        let fields: Vec<&str> = issues.iter().map(|i| i.field.as_str()).collect();
        for expected in
            ["name", "host", "port", "extra_args[0]", "options.ctx_size", "options.bogus"]
        {
            assert!(fields.contains(&expected), "missing {expected} in {fields:?}");
        }
        assert!(!ws.join("profiles/p.json").exists());

        // A profile referencing a missing Local Backend is rejected as well.
        let orphan = Profile::new("p2", "P2", "ghost", "models/model.gguf", "127.0.0.1", 8080);
        let SaveError::Validation(issues) = save_profile(&loaded, &registry, &orphan).unwrap_err() else {
            panic!("expected validation error");
        };
        assert!(issues.iter().any(|i| i.field == "backend" && i.message.contains("not found")));
        assert!(!ws.join("profiles/p2.json").exists());

        // Invalid id cannot escape the profiles directory.
        let bad = Profile::new("../evil", "Evil", "llama-cpp-1-1-1-dev", "models/model.gguf", "127.0.0.1", 8080);
        assert!(matches!(save_profile(&loaded, &registry, &bad), Err(SaveError::Validation(_))));
        assert!(!ws.join("evil.json").exists());
    }

    #[test]
    fn save_profile_allows_missing_model_with_warning() {
        let (_dir, ws, _bin) = setup_workspace();
        let registry = AdapterRegistry::with_builtin();
        let loaded = open_workspace(&ws, &registry).unwrap();
        let mut profile = Profile::new("p", "P", "llama-cpp-1-1-1-dev", "models/missing.gguf", "127.0.0.1", 8080);
        let warnings = save_profile(&loaded, &registry, &profile).unwrap();
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].severity, Severity::Warning);
        // Fix to a valid model -> no warnings.
        profile.model = "models/model.gguf".into();
        assert!(save_profile(&loaded, &registry, &profile).unwrap().is_empty());
    }

    #[test]
    fn delete_profile_removes_file_and_is_idempotent() {
        let (_dir, ws, _bin) = setup_workspace();
        let registry = AdapterRegistry::with_builtin();
        let loaded = open_workspace(&ws, &registry).unwrap();
        let profile = Profile::new("p", "P", "llama-cpp-1-1-1-dev", "models/model.gguf", "127.0.0.1", 8080);
        save_profile(&loaded, &registry, &profile).unwrap();
        assert!(ws.join("profiles/p.json").exists());
        delete_profile(&ws, "p").unwrap();
        assert!(!ws.join("profiles/p.json").exists());
        delete_profile(&ws, "p").unwrap();
        assert!(matches!(delete_profile(&ws, "../x"), Err(SaveError::Validation(_))));
    }

    #[test]
    fn save_backend_validates_executable() {
        let (_dir, ws, _bin) = setup_workspace();
        let registry = AdapterRegistry::with_builtin();
        let loaded = open_workspace(&ws, &registry).unwrap();

        // Folder lacking the executable -> validation error, nothing written.
        let bad = LocalBackend::new("bad-dir", "Bad", ADAPTER_ID, ws.join("models"));
        let SaveError::Validation(issues) = save_backend(&loaded, &registry, &bad).unwrap_err() else {
            panic!("expected validation error");
        };
        assert!(issues.iter().any(|i| i.field == "directory" && i.message.contains("not found")));
        assert!(!ws.join("backends/bad-dir.json").exists());

        // Unknown adapter / empty name / bad id.
        let mut bad2 = LocalBackend::new("Bad ID", " ", "nope@1", "/tmp");
        bad2.directory = PathBuf::new();
        let SaveError::Validation(issues) = save_backend(&loaded, &registry, &bad2).unwrap_err() else {
            panic!("expected validation error");
        };
        let fields: Vec<&str> = issues.iter().map(|i| i.field.as_str()).collect();
        assert!(fields.contains(&"id") && fields.contains(&"name") && fields.contains(&"adapter"));

        // Valid backend.
        let good = LocalBackend::new("lab-llama", "Lab llama.cpp", ADAPTER_ID, ws.join("llama.cpp/bin"));
        save_backend(&loaded, &registry, &good).unwrap();
        let reloaded = load_workspace(&ws, &registry).unwrap();
        assert!(reloaded.issues.is_empty(), "{:?}", reloaded.issues);
        assert_eq!(reloaded.backend("lab-llama"), Some(&good));
        assert_eq!(reloaded.backends.len(), 2);

        delete_backend(&ws, "lab-llama").unwrap();
        assert_eq!(load_workspace(&ws, &registry).unwrap().backends.len(), 1);
    }

    #[test]
    fn save_settings_validates_and_dedupes() {
        let (_dir, ws, _bin) = setup_workspace();
        let mut settings = WorkspaceSettings::default_for(&ws);
        settings.model_directories = vec![ws.join("models"), ws.join("models"), ws.join("extra")];
        settings.watcher_enabled = false;
        save_settings(&ws, &settings).unwrap();
        let text = fs::read_to_string(ws.join("settings.json")).unwrap();
        let saved: WorkspaceSettings = serde_json::from_str(&text).unwrap();
        assert_eq!(saved.model_directories, vec![ws.join("models"), ws.join("extra")]);
        assert!(!saved.watcher_enabled);
        assert_eq!(saved.schema_version, 1);

        let mut bad = settings.clone();
        bad.model_directories = vec![PathBuf::new()];
        assert!(matches!(save_settings(&ws, &bad), Err(SaveError::Validation(_))));
    }

    #[test]
    fn load_system_prompts_reports_invalid_files_and_keeps_valid_ones() {
        let (_dir, ws, _bin) = setup_workspace();
        let registry = AdapterRegistry::with_builtin();
        open_workspace(&ws, &registry).unwrap();
        write(
            &ws.join("system-prompts/strict-code-reviewer.json"),
            r#"{
              "schema_version": 1,
              "id": "strict-code-reviewer",
              "name": "Strict Code Reviewer",
              "tags": ["coding", "review", "english"],
              "text": "You are a strict senior code reviewer."
            }"#,
        );
        write(
            &ws.join("system-prompts/brief.json"),
            r#"{"schema_version":1,"id":"brief","name":"Brief","tags":[],"text":"Answer briefly."}"#,
        );
        // Invalid files: broken JSON, id mismatch, bad schema, empty name, empty text, unknown field.
        write(&ws.join("system-prompts/broken.json"), "{ nope");
        write(
            &ws.join("system-prompts/mismatch.json"),
            r#"{"schema_version":1,"id":"other","name":"X","tags":[],"text":"T"}"#,
        );
        write(
            &ws.join("system-prompts/future.json"),
            r#"{"schema_version":2,"id":"future","name":"X","tags":[],"text":"T"}"#,
        );
        write(
            &ws.join("system-prompts/nameless.json"),
            r#"{"schema_version":1,"id":"nameless","name":"  ","tags":[],"text":"T"}"#,
        );
        write(
            &ws.join("system-prompts/empty-text.json"),
            r#"{"schema_version":1,"id":"empty-text","name":"E","tags":[],"text":" "}"#,
        );
        write(
            &ws.join("system-prompts/unknown.json"),
            r#"{"schema_version":1,"id":"unknown","name":"U","tags":[],"text":"T","extra":1}"#,
        );
        // Ignored non-config files.
        write(&ws.join("system-prompts/.hidden.json"), "{ nope");
        write(&ws.join("system-prompts/notes.txt"), "hello");

        let loaded = load_workspace(&ws, &registry).unwrap();
        let names: Vec<&str> = loaded.system_prompts.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, vec!["Brief", "Strict Code Reviewer"], "sorted by name, invalid excluded");
        assert_eq!(loaded.system_prompts[1].tags, vec!["coding", "review", "english"]);
        assert_eq!(loaded.system_prompt("brief").unwrap().text, "Answer briefly.");
        assert!(loaded.profile("nothing").is_none());
        // Invalid prompt files don't hide valid profiles/backends.
        assert!(loaded.issues.iter().all(|i| i.file.starts_with("system-prompts/")));
        let texts: Vec<String> = loaded.issues.iter().map(ConfigIssue::text).collect();
        let expect = |needle: &str| {
            assert!(
                texts.iter().any(|t| t.contains(needle)),
                "missing issue containing {needle:?} in {texts:#?}"
            );
        };
        expect("system-prompts/broken.json: invalid JSON");
        expect("system-prompts/mismatch.json: id \"other\" does not match the file name");
        expect("system-prompts/future.json: unsupported schema_version 2");
        expect("system-prompts/nameless.json: name: Name is required.");
        expect("system-prompts/empty-text.json: text: Text is required.");
        expect("system-prompts/unknown.json: invalid System Prompt");
        assert!(!texts.iter().any(|t| t.contains("strict-code-reviewer.json")));
    }

    #[test]
    fn save_system_prompt_roundtrip_normalizes_tags_and_validates() {
        let (_dir, ws, _bin) = setup_workspace();
        let registry = AdapterRegistry::with_builtin();
        open_workspace(&ws, &registry).unwrap();

        let prompt = SystemPrompt::new(
            "strict-code-reviewer",
            "  Strict Code Reviewer  ",
            vec![
                " coding ".into(),
                "review".into(),
                "Coding".into(),
                "  ".into(),
                "english".into(),
            ],
            "You are a strict senior code reviewer.",
        );
        save_system_prompt(&ws, &prompt).unwrap();
        let path = ws.join("system-prompts/strict-code-reviewer.json");
        assert!(path.is_file(), "file name matches the id");
        let raw: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(raw["schema_version"], 1);
        assert_eq!(raw["id"], "strict-code-reviewer");
        assert_eq!(raw["name"], "Strict Code Reviewer", "name is trimmed");
        assert_eq!(raw["tags"], serde_json::json!(["coding", "review", "english"]));
        assert_eq!(raw["text"], "You are a strict senior code reviewer.");
        // No leftover temp files from the atomic write.
        let files: Vec<String> = fs::read_dir(ws.join("system-prompts"))
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(files, vec!["strict-code-reviewer.json"]);

        let reloaded = load_workspace(&ws, &registry).unwrap();
        assert!(reloaded.issues.is_empty(), "{:?}", reloaded.issues);
        let saved = reloaded.system_prompt("strict-code-reviewer").unwrap();
        assert_eq!(saved.name, "Strict Code Reviewer");
        assert_eq!(saved.tags, vec!["coding", "review", "english"]);
        assert_eq!(saved.text, "You are a strict senior code reviewer.");

        // Editing keeps the id / file name and overwrites atomically.
        let mut edited = saved.clone();
        edited.text = "Updated text.".into();
        edited.tags = vec!["review".into()];
        save_system_prompt(&ws, &edited).unwrap();
        assert_eq!(load_workspace(&ws, &registry).unwrap().system_prompt("strict-code-reviewer").unwrap().text, "Updated text.");

        // Invalid prompts are rejected and write nothing.
        for (bad, field) in [
            (SystemPrompt::new("p1", "  ", vec![], "text"), "name"),
            (SystemPrompt::new("p2", "Name", vec![], "   "), "text"),
            (SystemPrompt::new("p3", "Name", vec!["x".repeat(MAX_TAG_LEN + 1)], "text"), "tags[0]"),
            (SystemPrompt::new("Bad ID", "Name", vec![], "text"), "id"),
            (SystemPrompt::new("../evil", "Name", vec![], "text"), "id"),
        ] {
            let err = save_system_prompt(&ws, &bad).unwrap_err();
            let SaveError::Validation(issues) = err else { panic!("expected validation error") };
            assert!(issues.iter().any(|i| i.field == field), "{field} missing in {issues:?}");
        }
        assert!(!ws.join("system-prompts/p1.json").exists());
        assert!(!ws.join("system-prompts/p2.json").exists());
        assert!(!ws.join("system-prompts/p3.json").exists());
        assert!(!ws.join("evil.json").exists());

        // Control characters in tags are rejected.
        let bad = SystemPrompt::new("p4", "Name", vec!["bad\ntag".into()], "text");
        let SaveError::Validation(issues) = save_system_prompt(&ws, &bad).unwrap_err() else { panic!() };
        assert!(issues.iter().any(|i| i.field == "tags[0]" && i.message.contains("control")));

        // Delete removes the file and is idempotent; invalid ids are refused.
        delete_system_prompt(&ws, "strict-code-reviewer").unwrap();
        assert!(!path.exists());
        delete_system_prompt(&ws, "strict-code-reviewer").unwrap();
        assert!(matches!(delete_system_prompt(&ws, "../x"), Err(SaveError::Validation(_))));
        let reloaded = load_workspace(&ws, &registry).unwrap();
        assert!(reloaded.system_prompts.is_empty());
        // Saving again recreates the directory if it went missing.
        fs::remove_dir(ws.join("system-prompts")).unwrap();
        save_system_prompt(&ws, &edited).unwrap();
        assert!(path.is_file());
    }

    #[test]
    fn system_prompt_filter_by_tag_and_text_search() {
        let prompts = vec![
            SystemPrompt::new("reviewer", "Strict Code Reviewer", vec!["coding".into(), "review".into(), "english".into()], "You are a strict senior code reviewer."),
            SystemPrompt::new("translator", "Translator", vec!["writing".into(), "english".into()], "Translate the user's text into Italian."),
            SystemPrompt::new("sql", "SQL Helper", vec!["coding".into(), "sql".into()], "Write PostgreSQL queries only."),
        ];
        let ids = |list: Vec<&SystemPrompt>| list.into_iter().map(|p| p.id.clone()).collect::<Vec<_>>();

        // No filter: everything, in library order.
        assert_eq!(ids(filter_system_prompts(&prompts, "", None)), vec!["reviewer", "translator", "sql"]);
        assert_eq!(ids(filter_system_prompts(&prompts, "   ", Some("  "))), vec!["reviewer", "translator", "sql"]);

        // Tag filter is case-insensitive and exact per tag.
        assert_eq!(ids(filter_system_prompts(&prompts, "", Some("coding"))), vec!["reviewer", "sql"]);
        assert_eq!(ids(filter_system_prompts(&prompts, "", Some("ENGLISH"))), vec!["reviewer", "translator"]);
        assert!(filter_system_prompts(&prompts, "", Some("cod")).is_empty(), "partial tags do not match");
        assert!(filter_system_prompts(&prompts, "", Some("missing")).is_empty());

        // Text search covers name, tags and text; all terms must match.
        assert_eq!(ids(filter_system_prompts(&prompts, "reviewer", None)), vec!["reviewer"]);
        assert_eq!(ids(filter_system_prompts(&prompts, "REVIEW", None)), vec!["reviewer"], "searches the text too");
        assert_eq!(ids(filter_system_prompts(&prompts, "italian translate", None)), vec!["translator"]);
        assert_eq!(ids(filter_system_prompts(&prompts, "coding postgres", None)), vec!["sql"]);
        assert_eq!(ids(filter_system_prompts(&prompts, "writing italian", None)), vec!["translator"]);
        assert!(filter_system_prompts(&prompts, "coding italian", None).is_empty());

        // Search and tag filter combine.
        assert_eq!(ids(filter_system_prompts(&prompts, "english", Some("coding"))), vec!["reviewer"]);
        assert_eq!(ids(filter_system_prompts(&prompts, "sql", Some("writing"))), Vec::<String>::new());

        // Distinct tag chips: deduplicated case-insensitively, sorted.
        let mut with_dupes = prompts.clone();
        with_dupes[0].tags.push("Coding".into());
        with_dupes[1].tags.push("  ".into());
        assert_eq!(collect_prompt_tags(&with_dupes), vec!["coding", "english", "review", "sql", "writing"]);
        assert_eq!(normalize_prompt_tags(&[" A ".into(), "a".into(), "b".into(), "".into()]), vec!["A", "b"]);
    }

    #[test]
    fn load_does_not_modify_files() {
        let (_dir, ws, _bin) = setup_workspace();
        let registry = AdapterRegistry::with_builtin();
        write(&ws.join("profiles/broken.json"), "{ not json");
        let before: Vec<(String, String)> = ["backends/llama-cpp-1-1-1-dev.json", "profiles/broken.json", "settings.json"]
            .iter()
            .map(|f| (f.to_string(), fs::read_to_string(ws.join(f)).unwrap_or_default()))
            .collect();
        let _ = load_workspace(&ws, &registry).unwrap();
        let after: Vec<(String, String)> = before.iter().map(|(f, _)| (f.clone(), fs::read_to_string(ws.join(f)).unwrap_or_default())).collect();
        assert_eq!(before, after);
    }
}
