//! Scans configured model directories for `.gguf` files and MLX snapshot directories
//! (quick list in the profile editor).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::model::resolve_path;

/// Maximum directory depth explored below each configured model directory.
const MAX_DEPTH: usize = 6;
/// Maximum number of model files returned (protects the UI from pathological folders).
const MAX_FILES: usize = 2000;

/// A `.gguf` file discovered while scanning `model_directories`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFile {
    /// Absolute (or workspace-resolved) path of the file.
    pub path: PathBuf,
    /// File name including the `.gguf` extension.
    pub file_name: String,
    /// Parent directory name, useful to disambiguate files with equal names (may be empty).
    pub folder: String,
    pub size_bytes: u64,
}

impl ModelFile {
    /// Human readable size, e.g. `2.5 GiB`.
    pub fn size_display(&self) -> String {
        format_size(self.size_bytes)
    }
}

/// An MLX model snapshot directory discovered while scanning `model_directories`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MlxModel {
    /// Absolute (or workspace-resolved) path of the snapshot directory.
    pub path: PathBuf,
    /// Directory name, used as the display name.
    pub name: String,
    /// Parent directory name, useful to disambiguate equal names (may be empty).
    pub folder: String,
    pub size_bytes: u64,
}

impl MlxModel {
    /// Human readable size, e.g. `8.6 GiB`.
    pub fn size_display(&self) -> String {
        format_size(self.size_bytes)
    }
}

/// Formats a byte count with binary units.
pub fn format_size(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

/// Scans `dirs` (resolved against `workspace_root`) recursively for `.gguf` files.
///
/// Missing or unreadable directories are skipped silently; hidden directories are not
/// descended into and symlinked directories are not followed (loop protection).
/// Results are sorted by file name (case-insensitive), then path, and deduplicated by path.
pub fn scan_model_directories(workspace_root: &Path, dirs: &[PathBuf]) -> Vec<ModelFile> {
    let mut found: Vec<ModelFile> = Vec::new();
    let mut seen: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();

    for dir in dirs {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let root = resolve_path(workspace_root, dir);
        walk(&root, 0, &mut found, &mut seen);
        if found.len() >= MAX_FILES {
            break;
        }
    }

    found.sort_by(|a, b| {
        a.file_name
            .to_lowercase()
            .cmp(&b.file_name.to_lowercase())
            .then_with(|| a.path.cmp(&b.path))
    });
    found
}

fn walk(dir: &Path, depth: usize, out: &mut Vec<ModelFile>, seen: &mut std::collections::HashSet<PathBuf>) {
    if depth > MAX_DEPTH || out.len() >= MAX_FILES {
        return;
    }
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for path in paths {
        if out.len() >= MAX_FILES {
            return;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        // Skip hidden files and directories (e.g. temp files, .download-ok).
        if name.starts_with('.') {
            continue;
        }
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.is_dir() {
            walk(&path, depth + 1, out, seen);
        } else if meta.is_file() {
            let is_gguf = path
                .extension()
                .map(|e| e.to_string_lossy().eq_ignore_ascii_case("gguf"))
                .unwrap_or(false);
            if is_gguf && seen.insert(path.clone()) {
                let folder = path
                    .parent()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_string();
                out.push(ModelFile {
                    path: path.clone(),
                    file_name: name.to_string(),
                    folder,
                    size_bytes: meta.len(),
                });
            }
        }
    }
}

/// Validates that `dir` is a usable local MLX model snapshot.
///
/// A snapshot must contain a valid `config.json`, tokenizer files, and either at least one
/// non-empty `.safetensors` file or a `model.safetensors.index.json` whose shards all exist
/// and are non-empty. Hidden files/directories (e.g. a Hugging Face `.cache`) are ignored.
pub fn validate_mlx_snapshot(dir: &Path) -> Result<(), String> {
    let meta = match fs::metadata(dir) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(format!("Model path does not exist: {}", dir.display()));
        }
        Err(e) => {
            return Err(format!("Cannot access model path {}: {e}", dir.display()));
        }
    };
    if !meta.is_dir() {
        return Err(format!(
            "MLX model path must be a snapshot directory, not a file: {}",
            dir.display()
        ));
    }

    let config_path = dir.join("config.json");
    let config_text = fs::read_to_string(&config_path).map_err(|e| {
        format!("Missing or unreadable config.json in MLX model directory {}: {e}", dir.display())
    })?;
    let config: Value = serde_json::from_str(&config_text).map_err(|e| {
        format!("Invalid config.json in MLX model directory {}: {e}", dir.display())
    })?;
    if !config.is_object() {
        return Err(format!(
            "Invalid config.json in MLX model directory {}: expected a JSON object",
            dir.display()
        ));
    }

    let has_tokenizer = ["tokenizer.json", "tokenizer_config.json", "tokenizer.model"]
        .iter()
        .any(|name| dir.join(name).is_file());
    if !has_tokenizer {
        return Err(format!(
            "MLX model directory is missing tokenizer files (tokenizer.json or tokenizer_config.json): {}",
            dir.display()
        ));
    }

    let entries = fs::read_dir(dir)
        .map_err(|e| format!("Cannot read MLX model directory {}: {e}", dir.display()))?;
    let mut index_path: Option<PathBuf> = None;
    let mut has_weights = false;
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if !meta.is_file() {
            continue;
        }
        if path
            .extension()
            .map(|e| e.to_string_lossy().eq_ignore_ascii_case("safetensors"))
            .unwrap_or(false)
        {
            if meta.len() == 0 {
                return Err(format!(
                    "MLX weight file is empty: {}",
                    path.display()
                ));
            }
            has_weights = true;
        } else if name == "model.safetensors.index.json" {
            index_path = Some(path);
        }
    }
    if let Some(index_path) = index_path {
        let index_text = fs::read_to_string(&index_path).map_err(|e| {
            format!("Cannot read {}: {e}", index_path.display())
        })?;
        let index: Value = serde_json::from_str(&index_text)
            .map_err(|e| format!("Invalid safetensors index {}: {e}", index_path.display()))?;
        let weight_map = index
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("Invalid safetensors index {}: missing weight_map", index_path.display()))?;
        let mut shards: BTreeSet<String> = BTreeSet::new();
        for value in weight_map.values() {
            if let Some(shard) = value.as_str() {
                shards.insert(shard.to_string());
            }
        }
        if shards.is_empty() {
            return Err(format!(
                "Invalid safetensors index {}: weight_map is empty",
                index_path.display()
            ));
        }
        for shard in &shards {
            let shard_path = dir.join(shard);
            let meta = fs::symlink_metadata(&shard_path).map_err(|e| {
                format!(
                    "Missing MLX weight shard {} referenced by {}: {e}",
                    shard_path.display(),
                    index_path.display()
                )
            })?;
            if !meta.is_file() || meta.len() == 0 {
                return Err(format!(
                    "Missing or empty MLX weight shard: {}",
                    shard_path.display()
                ));
            }
        }
        return Ok(());
    }
    if has_weights {
        return Ok(());
    }

    Err(format!(
        "MLX model directory has no .safetensors weights (download incomplete?): {}",
        dir.display()
    ))
}

/// Sums the sizes of visible regular files directly inside `dir`.
fn mlx_snapshot_size(dir: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with('.') {
                continue;
            }
            if let Ok(meta) = fs::symlink_metadata(&path)
                && meta.is_file()
            {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

/// Scans `dirs` (resolved against `workspace_root`) for valid MLX model snapshot directories.
///
/// Missing/unreadable directories and hidden directories are skipped. Once a directory is
/// recognized as a complete snapshot it is returned and not descended into. Results are
/// sorted by name (case-insensitive), then path, and deduplicated by path.
pub fn scan_mlx_model_directories(workspace_root: &Path, dirs: &[PathBuf]) -> Vec<MlxModel> {
    let mut found: Vec<MlxModel> = Vec::new();
    let mut seen: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();

    for dir in dirs {
        if dir.as_os_str().is_empty() {
            continue;
        }
        let root = resolve_path(workspace_root, dir);
        walk_mlx(&root, 0, &mut found, &mut seen);
        if found.len() >= MAX_FILES {
            break;
        }
    }

    found.sort_by(|a, b| {
        a.name
            .to_lowercase()
            .cmp(&b.name.to_lowercase())
            .then_with(|| a.path.cmp(&b.path))
    });
    found
}

fn walk_mlx(
    dir: &Path,
    depth: usize,
    out: &mut Vec<MlxModel>,
    seen: &mut std::collections::HashSet<PathBuf>,
) {
    if depth > MAX_DEPTH || out.len() >= MAX_FILES {
        return;
    }
    let Ok(meta) = fs::symlink_metadata(dir) else {
        return;
    };
    if !meta.is_dir() {
        return;
    }
    if validate_mlx_snapshot(dir).is_ok() {
        if seen.insert(dir.to_path_buf()) {
            let name = dir
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_string();
            let folder = dir
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_string();
            out.push(MlxModel {
                path: dir.to_path_buf(),
                name,
                folder,
                size_bytes: mlx_snapshot_size(dir),
            });
        }
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for path in paths {
        if out.len() >= MAX_FILES {
            return;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.is_dir() {
            walk_mlx(&path, depth + 1, out, seen);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_finds_gguf_recursively_sorted() {
        let ws = tempfile::tempdir().unwrap();
        let models = ws.path().join("models");
        fs::create_dir_all(models.join("b-model")).unwrap();
        fs::create_dir_all(models.join("a-model/nested")).unwrap();
        fs::create_dir_all(models.join(".hidden")).unwrap();
        fs::write(models.join("b-model/b.gguf"), b"12345").unwrap();
        fs::write(models.join("a-model/nested/a.GGUF"), b"123").unwrap();
        fs::write(models.join("a-model/notes.txt"), b"x").unwrap();
        fs::write(models.join("a-model/model.conf"), b"x").unwrap();
        fs::write(models.join(".hidden/secret.gguf"), b"x").unwrap();
        fs::write(models.join("b-model/.partial.gguf"), b"x").unwrap();

        // Relative model directory resolves against the workspace root.
        let list = scan_model_directories(ws.path(), &[PathBuf::from("models")]);
        let names: Vec<&str> = list.iter().map(|m| m.file_name.as_str()).collect();
        assert_eq!(names, vec!["a.GGUF", "b.gguf"]);
        assert_eq!(list[0].folder, "nested");
        assert_eq!(list[0].size_bytes, 3);
        assert_eq!(list[1].folder, "b-model");
        assert_eq!(list[1].path, models.join("b-model/b.gguf"));
        assert_eq!(list[1].size_display(), "5 B");
    }

    #[test]
    fn scan_handles_missing_and_duplicate_dirs() {
        let ws = tempfile::tempdir().unwrap();
        let models = ws.path().join("models");
        fs::create_dir_all(&models).unwrap();
        fs::write(models.join("x.gguf"), b"1").unwrap();
        let list = scan_model_directories(
            ws.path(),
            &[
                PathBuf::from("/definitely/not/here"),
                models.clone(),
                models.clone(),
                PathBuf::new(),
            ],
        );
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].file_name, "x.gguf");
        assert!(scan_model_directories(ws.path(), &[]).is_empty());
    }

    #[test]
    fn size_formatting() {
        assert_eq!(format_size(0), "0 B");
        assert_eq!(format_size(1023), "1023 B");
        assert_eq!(format_size(1024), "1.0 KiB");
        assert_eq!(format_size(2_509_715_456), "2.3 GiB");
    }

    fn make_mlx_snapshot(dir: &Path, shard: &str, weight_bytes: &[u8]) {
        fs::create_dir_all(dir).unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"minicpm5_moe","quantization":{"bits":4}}"#,
        )
        .unwrap();
        fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
        fs::write(dir.join("tokenizer_config.json"), b"{}").unwrap();
        fs::write(dir.join(shard), weight_bytes).unwrap();
    }

    #[test]
    fn validate_mlx_snapshot_requires_config_tokenizer_and_weights() {
        let ws = tempfile::tempdir().unwrap();
        let ok = ws.path().join("models/ok");
        make_mlx_snapshot(&ok, "model.safetensors", b"weights");
        assert!(validate_mlx_snapshot(&ok).is_ok());

        let missing = ws.path().join("models/missing");
        assert!(validate_mlx_snapshot(&missing).is_err());

        let bad_config = ws.path().join("models/bad-config");
        make_mlx_snapshot(&bad_config, "model.safetensors", b"weights");
        fs::write(bad_config.join("config.json"), b"{not json").unwrap();
        assert!(validate_mlx_snapshot(&bad_config).unwrap_err().contains("Invalid config.json"));

        let no_tok = ws.path().join("models/no-tok");
        make_mlx_snapshot(&no_tok, "model.safetensors", b"weights");
        fs::remove_file(no_tok.join("tokenizer.json")).unwrap();
        fs::remove_file(no_tok.join("tokenizer_config.json")).unwrap();
        assert!(validate_mlx_snapshot(&no_tok).unwrap_err().contains("tokenizer"));

        let no_weights = ws.path().join("models/no-weights");
        make_mlx_snapshot(&no_weights, "model.safetensors", b"");
        assert!(validate_mlx_snapshot(&no_weights).unwrap_err().contains("empty"));
        fs::remove_file(no_weights.join("model.safetensors")).unwrap();
        assert!(validate_mlx_snapshot(&no_weights).unwrap_err().contains("no .safetensors"));
    }

    #[test]
    fn validate_mlx_snapshot_accepts_valid_sharded_index() {
        let ws = tempfile::tempdir().unwrap();
        let dir = ws.path().join("models/sharded");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), b"{}").unwrap();
        fs::write(dir.join("tokenizer.model"), b"tok").unwrap();
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();
        fs::write(dir.join("model-00001-of-00002.safetensors"), b"one").unwrap();
        assert!(validate_mlx_snapshot(&dir).unwrap_err().contains("Missing MLX weight shard"));
        fs::write(dir.join("model-00002-of-00002.safetensors"), b"two").unwrap();
        assert!(validate_mlx_snapshot(&dir).is_ok());
    }

    #[test]
    fn scan_finds_complete_mlx_snapshots_and_skips_incomplete_and_gguf() {
        let ws = tempfile::tempdir().unwrap();
        let models = ws.path().join("models");
        make_mlx_snapshot(&models.join("minicpm5-mlx"), "model.safetensors", b"1234567890");
        fs::write(models.join("minicpm5-mlx/README.md"), b"doc").unwrap();
        // Incomplete download: config present but no weights.
        fs::create_dir_all(models.join("incomplete")).unwrap();
        fs::write(models.join("incomplete/config.json"), b"{}").unwrap();
        fs::write(models.join("incomplete/tokenizer.json"), b"{}").unwrap();
        // Plain GGUF model.
        fs::write(models.join("old.gguf"), b"gguf").unwrap();
        // Hidden snapshot must be skipped.
        make_mlx_snapshot(&models.join(".hidden/snap"), "model.safetensors", b"x");

        // A configured root can itself be a snapshot.
        let direct = ws.path().join("direct-snap");
        make_mlx_snapshot(&direct, "model.safetensors", b"abc");

        let list = scan_mlx_model_directories(ws.path(), &[PathBuf::from("models"), direct.clone()]);
        let names: Vec<&str> = list.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, vec!["direct-snap", "minicpm5-mlx"]);
        let m = list.iter().find(|m| m.name == "minicpm5-mlx").unwrap();
        assert_eq!(m.folder, "models");
        assert!(m.size_bytes > 13); // weights + config + tokenizer files + README, hidden ignored
        assert_eq!(m.size_display(), format_size(m.size_bytes));
    }
}
