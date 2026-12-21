//! Scans configured model directories for `.gguf` files (quick list in the profile editor).

use std::fs;
use std::path::{Path, PathBuf};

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
}
