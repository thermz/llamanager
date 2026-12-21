//! Bootstrap configuration: remembers the chosen workspace in the OS config directory
//! (macOS `~/Library/Application Support/llamanager/`, Linux `~/.config/llamanager/`,
//! Windows `%APPDATA%\llamanager\`). See SPEC §5.1.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::atomic::write_json_atomic;
use crate::model::SCHEMA_VERSION;

/// Name of the app folder inside the OS config directory.
pub const APP_DIR_NAME: &str = "llamanager";
/// File name of the bootstrap file.
pub const BOOTSTRAP_FILE_NAME: &str = "bootstrap.json";

/// Environment variable overriding the config directory (useful for tests and portable runs).
pub const CONFIG_DIR_ENV: &str = "LLAMANAGER_CONFIG_DIR";
/// Environment variable overriding the first-launch workspace proposal.
pub const WORKSPACE_ENV: &str = "LLAMANAGER_WORKSPACE";

/// Contents of `<config>/llamanager/bootstrap.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bootstrap {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub workspace: PathBuf,
}

fn default_schema_version() -> u32 {
    SCHEMA_VERSION
}

/// Returns the OS config directory for llamanager.
///
/// `LLAMANAGER_CONFIG_DIR` overrides the platform default when set.
pub fn app_config_dir() -> Result<PathBuf, String> {
    if let Some(dir) = std::env::var_os(CONFIG_DIR_ENV).filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(dir));
    }
    dirs::config_dir()
        .map(|d| d.join(APP_DIR_NAME))
        .ok_or_else(|| "Cannot determine the OS configuration directory".to_string())
}

/// Path of the bootstrap file inside `config_dir`.
pub fn bootstrap_path(config_dir: &Path) -> PathBuf {
    config_dir.join(BOOTSTRAP_FILE_NAME)
}

/// Loads the bootstrap file. Returns `Ok(None)` when it does not exist yet (first launch),
/// and an error message when it exists but cannot be read or parsed.
pub fn load_bootstrap(config_dir: &Path) -> Result<Option<Bootstrap>, String> {
    let path = bootstrap_path(config_dir);
    let text = match fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("Cannot read {}: {e}", path.display())),
    };
    let bootstrap: Bootstrap = serde_json::from_str(&text)
        .map_err(|e| format!("Invalid bootstrap file {}: {e}", path.display()))?;
    if bootstrap.schema_version != SCHEMA_VERSION {
        return Err(format!(
            "Unsupported bootstrap schema_version {} in {} (expected {SCHEMA_VERSION})",
            bootstrap.schema_version,
            path.display()
        ));
    }
    if bootstrap.workspace.as_os_str().is_empty() {
        return Err(format!("Bootstrap file {} has an empty workspace path", path.display()));
    }
    Ok(Some(bootstrap))
}

/// Saves the workspace choice into the bootstrap file (atomically).
pub fn save_bootstrap(config_dir: &Path, workspace: &Path) -> Result<(), String> {
    let path = bootstrap_path(config_dir);
    fs::create_dir_all(config_dir)
        .map_err(|e| format!("Cannot create config directory {}: {e}", config_dir.display()))?;
    let bootstrap = Bootstrap {
        schema_version: SCHEMA_VERSION,
        workspace: workspace.to_path_buf(),
    };
    write_json_atomic(&path, &bootstrap)
        .map_err(|e| format!("Cannot write {}: {e}", path.display()))
}

/// Returns `true` when `path` contains markers of a llamanager lab/workspace folder.
fn looks_like_llamanager_root(path: &Path) -> bool {
    const MARKERS: &[&str] = &[
        "models",
        "llama.cpp",
        "scripts",
        "backends",
        "profiles",
        "system-prompts",
        "settings.json",
    ];
    if MARKERS.iter().any(|m| path.join(m).exists()) {
        return true;
    }
    path.file_name().and_then(|n| n.to_str()) == Some("llamanager")
}

fn tree_candidate(start: &Path) -> Option<PathBuf> {
    if looks_like_llamanager_root(start) {
        return Some(start.to_path_buf());
    }
    let mut cur = start;
    for _ in 0..6 {
        let name = cur.file_name().and_then(|n| n.to_str())?;
        // Only walk out of directories that belong to the app's own source/build tree,
        // so an unrelated `models` folder in a parent directory is never picked up.
        if matches!(name, "manager" | "target" | "debug" | "release" | "core" | "ui" | "src") {
            let parent = cur.parent()?;
            if looks_like_llamanager_root(parent) {
                return Some(parent.to_path_buf());
            }
            cur = parent;
        } else {
            return None;
        }
    }
    None
}

/// Proposes the default workspace folder for the first launch (SPEC §5.1):
/// "the directory in which the app is executed".
///
/// * `LLAMANAGER_WORKSPACE` overrides the proposal when set.
/// * When the process runs from the lab folder (or from `manager/`, `manager/target/release`
///   etc. inside it), the lab folder (`.../llamanager`) is proposed.
/// * Otherwise the current working directory is proposed.
pub fn default_workspace_proposal(cwd: &Path, exe: Option<&Path>) -> PathBuf {
    if let Some(ws) = std::env::var_os(WORKSPACE_ENV).filter(|v| !v.is_empty()) {
        return PathBuf::from(ws);
    }
    if let Some(found) = tree_candidate(cwd) {
        return found;
    }
    if let Some(exe_dir) = exe.and_then(|e| e.parent()) {
        if let Some(found) = tree_candidate(exe_dir) {
            return found;
        }
    }
    cwd.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bootstrap_roundtrip_and_missing() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("config").join("llamanager");
        assert_eq!(load_bootstrap(&config).unwrap(), None);

        let ws = dir.path().join("ws");
        save_bootstrap(&config, &ws).unwrap();
        let loaded = load_bootstrap(&config).unwrap().unwrap();
        assert_eq!(loaded.workspace, ws);
        assert_eq!(loaded.schema_version, 1);
        assert!(bootstrap_path(&config).ends_with("bootstrap.json"));
        // Atomic write leaves no temporary files.
        let names: Vec<_> = fs::read_dir(&config)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["bootstrap.json".to_string()]);
    }

    #[test]
    fn bootstrap_invalid_contents() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(bootstrap_path(dir.path()), "{ not json").unwrap();
        assert!(load_bootstrap(dir.path()).unwrap_err().contains("Invalid bootstrap"));

        fs::write(bootstrap_path(dir.path()), r#"{"schema_version": 2, "workspace": "/x"}"#).unwrap();
        assert!(load_bootstrap(dir.path()).unwrap_err().contains("schema_version"));

        fs::write(bootstrap_path(dir.path()), r#"{"schema_version": 1, "workspace": ""}"#).unwrap();
        assert!(load_bootstrap(dir.path()).unwrap_err().contains("empty workspace"));
    }

    #[test]
    fn proposal_from_lab_and_build_dirs() {
        let tmp = tempfile::tempdir().unwrap();
        let lab = tmp.path().join("llamanager");
        fs::create_dir_all(lab.join("models")).unwrap();
        fs::create_dir_all(lab.join("manager/target/release")).unwrap();
        fs::create_dir_all(lab.join("manager/src")).unwrap();
        fs::create_dir_all(tmp.path().join("elsewhere")).unwrap();
        // Serialize env-dependent behavior by temporarily clearing overrides.
        // SAFETY: test-only; no other test reads these variables concurrently in a way that matters.
        unsafe {
            std::env::remove_var(WORKSPACE_ENV);
        }
        assert_eq!(default_workspace_proposal(&lab, None), lab);
        assert_eq!(default_workspace_proposal(&lab.join("manager"), None), lab);
        assert_eq!(default_workspace_proposal(&lab.join("manager/target/release"), None), lab);
        assert_eq!(default_workspace_proposal(&lab.join("manager/src"), None), lab);
        // exe path inside the build tree is detected even when cwd is elsewhere.
        let exe = lab.join("manager/target/release/llamanager");
        assert_eq!(default_workspace_proposal(&tmp.path().join("elsewhere"), Some(&exe)), lab);
        // Unrelated folder: propose cwd itself.
        let elsewhere = tmp.path().join("elsewhere");
        assert_eq!(default_workspace_proposal(&elsewhere, None), elsewhere);
    }
}
