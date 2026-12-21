//! Canonical LaunchSpec (SPEC §4.5): normalized representation of a launch command produced
//! by an adapter, used as the full fingerprint when comparing a running process with saved
//! profiles.
//!
//! Equality rules:
//! * `adapter_id` and the canonical executable path (symlinks resolved);
//! * canonical model source: absolute path, symlinks resolved when the file exists, lexical
//!   `.`/`..` cleanup otherwise; relative paths are resolved against the process cwd when
//!   known;
//! * normalized host (`localhost` ≡ `127.0.0.1`, other hosts case-insensitive and distinct),
//!   integer port;
//! * common options with short/long aliases, `--flag=value` and `--flag value`, booleans and
//!   negations normalized; an explicit engine default equals an omitted option (defaults are
//!   removed from the map, so only effective non-default values remain); repeated flags use
//!   the last occurrence (llama.cpp semantics);
//! * all remaining/unknown arguments, normalized into sorted items (`--flag=value` becomes
//!   `[--flag, value]`; a flag and its value are kept together) so independent flags compare
//!   regardless of order while values are preserved.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Component, Path, PathBuf};

use super::CommandError;

/// Typed canonical value of one option in a [`LaunchSpec`].
#[derive(Debug, Clone, PartialEq)]
pub enum SpecValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
}

impl SpecValue {
    /// JSON representation used in `profile.options` (same shapes the adapter accepts).
    pub fn to_json(&self) -> serde_json::Value {
        match self {
            SpecValue::Bool(b) => serde_json::Value::Bool(*b),
            SpecValue::Int(i) => serde_json::Value::from(*i),
            SpecValue::Float(f) => serde_json::Number::from_f64(*f)
                .map(serde_json::Value::Number)
                .unwrap_or(serde_json::Value::Null),
            SpecValue::Str(s) => serde_json::Value::String(s.clone()),
        }
    }

    /// Text as it would be passed on a command line (used for display in the UI).
    pub fn display(&self) -> String {
        match self {
            SpecValue::Bool(b) => b.to_string(),
            SpecValue::Int(i) => i.to_string(),
            SpecValue::Float(f) => super::format_float(*f),
            SpecValue::Str(s) => s.clone(),
        }
    }
}

/// Canonical LaunchSpec = full execution fingerprint (SPEC §4.5).
#[derive(Debug, Clone, PartialEq)]
pub struct LaunchSpec {
    pub adapter_id: String,
    /// Canonical executable path (symlinks resolved when possible).
    pub executable: PathBuf,
    /// Canonical model source (absolute, symlinks resolved when the file exists).
    pub model: String,
    /// Normalized host (`localhost` → `127.0.0.1`).
    pub host: String,
    pub port: u16,
    /// Effective non-default common options keyed by schema key. An option that is omitted or
    /// explicitly set to its engine default is absent.
    pub options: BTreeMap<String, SpecValue>,
    /// Remaining/unknown arguments as sorted, normalized items (flag + value kept together).
    pub extra: Vec<Vec<String>>,
}

impl LaunchSpec {
    /// Flattens the normalized extra items back into an ordered argument list (usable as
    /// `profile.extra_args`; parsing it again yields the same normalized items).
    pub fn extra_args(&self) -> Vec<String> {
        self.extra.iter().flatten().cloned().collect()
    }

    /// First alias advertised by the process (`--alias a,b` → `a`), if any.
    pub fn alias(&self) -> Option<String> {
        match self.options.get("alias") {
            Some(SpecValue::Str(s)) => s
                .split(',')
                .map(str::trim)
                .find(|part| !part.is_empty())
                .map(str::to_string),
            _ => None,
        }
    }
}

/// Errors from parsing a command line into a canonical LaunchSpec.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseError {
    /// The argv was empty (no executable).
    EmptyArgv,
    /// The required model argument (`-m` / `--model`) is missing.
    MissingModel,
    /// A flag that requires a value is the last token of the command line.
    MissingValue { flag: String },
    /// A known flag received a value that cannot be interpreted.
    InvalidValue { flag: String, value: String, expected: String },
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParseError::EmptyArgv => write!(f, "empty command line"),
            ParseError::MissingModel => write!(f, "no model specified (-m / --model)"),
            ParseError::MissingValue { flag } => write!(f, "missing value for {flag}"),
            ParseError::InvalidValue { flag, value, expected } => {
                write!(f, "invalid value \"{value}\" for {flag} (expected {expected})")
            }
        }
    }
}

impl std::error::Error for ParseError {}

/// Errors from computing the LaunchSpec of a saved profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpecError {
    Command(CommandError),
    Parse(ParseError),
}

impl fmt::Display for SpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SpecError::Command(e) => write!(f, "{e}"),
            SpecError::Parse(e) => write!(f, "cannot parse the generated command: {e}"),
        }
    }
}

impl std::error::Error for SpecError {}

/// Lexical path cleanup (no filesystem access): drops `.` segments and resolves `..` against
/// preceding normal segments where possible.
pub fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                let can_pop = matches!(out.components().next_back(), Some(Component::Normal(_)));
                if can_pop {
                    out.pop();
                } else if !path.is_absolute() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        if path.is_absolute() { out.push("/"); } else { out.push("."); }
    }
    out
}

/// Canonicalizes a path for LaunchSpec comparison: makes it absolute against `cwd` when
/// relative, resolves symlinks via the filesystem when the path exists, and falls back to a
/// lexical cleanup otherwise (e.g. model file missing or process cwd unknown).
pub fn canonicalize_path(raw: &str, cwd: Option<&Path>) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let path = Path::new(raw);
    let absolute: PathBuf = if path.is_absolute() {
        path.to_path_buf()
    } else if let Some(cwd) = cwd {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };
    if let Ok(canonical) = std::fs::canonicalize(&absolute) {
        return canonical.to_string_lossy().into_owned();
    }
    lexical_normalize(&absolute).to_string_lossy().into_owned()
}

/// Normalizes a `--host` value for the canonical spec: comma-separated host lists are
/// normalized entry by entry (`localhost` ≡ `127.0.0.1`, lower-case, IPv6 brackets removed);
/// an empty value falls back to loopback.
pub fn normalize_host_value(raw: &str) -> String {
    let entries: Vec<String> = raw
        .split(',')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .map(crate::port::normalize_host)
        .collect();
    if entries.is_empty() {
        "127.0.0.1".to_string()
    } else {
        entries.join(",")
    }
}

fn is_flag_token(token: &str) -> bool {
    token.starts_with('-') && token.len() > 1
}

fn is_negative_number(token: &str) -> bool {
    match token.strip_prefix('-') {
        Some(rest) => rest.chars().next().is_some_and(|c| c.is_ascii_digit() || c == '.'),
        None => false,
    }
}

/// Normalizes remaining/unknown arguments into canonical items:
/// * `--flag=value` → `[--flag, value]` (equivalent to `--flag value`);
/// * a flag token keeps the following token as its value when that token is not itself a
///   flag (negative numbers count as values); other tokens are standalone items;
/// * items are stably sorted by their first token: order of independent flags is irrelevant,
///   values are preserved, and repeated flags keep their relative order.
pub fn normalize_extra_tokens(tokens: &[String]) -> Vec<Vec<String>> {
    let mut items: Vec<Vec<String>> = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        let token = &tokens[i];
        if token.starts_with("--")
            && let Some(eq) = token.find('=')
        {
            items.push(vec![token[..eq].to_string(), token[eq + 1..].to_string()]);
            i += 1;
            continue;
        }
        if is_flag_token(token) {
            let mut item = vec![token.clone()];
            if i + 1 < tokens.len()
                && (!is_flag_token(&tokens[i + 1]) || is_negative_number(&tokens[i + 1]))
            {
                item.push(tokens[i + 1].clone());
                i += 2;
            } else {
                i += 1;
            }
            items.push(item);
        } else {
            items.push(vec![token.clone()]);
            i += 1;
        }
    }
    items.sort_by(|a, b| a[0].cmp(&b[0]));
    items
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexical_normalization_handles_dots_and_parents() {
        assert_eq!(lexical_normalize(Path::new("/a/./b/../c")), PathBuf::from("/a/c"));
        assert_eq!(lexical_normalize(Path::new("/a/../../c")), PathBuf::from("/c"));
        assert_eq!(lexical_normalize(Path::new("a/./b/../c")), PathBuf::from("a/c"));
        assert_eq!(lexical_normalize(Path::new("../a")), PathBuf::from("../a"));
        assert_eq!(lexical_normalize(Path::new(".")), PathBuf::from("."));
    }

    #[test]
    fn canonicalize_resolves_symlinks_and_relative_paths() {
        let dir = tempfile::tempdir().unwrap();
        let real = dir.path().join("real.gguf");
        std::fs::write(&real, b"x").unwrap();
        let link = dir.path().join("link.gguf");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&real, &link).unwrap();

        let real_c = std::fs::canonicalize(&real).unwrap().to_string_lossy().into_owned();
        #[cfg(unix)]
        {
            let via_link = canonicalize_path(link.to_str().unwrap(), None);
            assert_eq!(via_link, real_c, "symlinks must be resolved");
            let relative = canonicalize_path("link.gguf", Some(dir.path()));
            assert_eq!(relative, real_c, "relative paths resolve against cwd");
        }
        // Missing file: lexical normalization against cwd.
        let missing = canonicalize_path("sub/../missing.gguf", Some(Path::new("/ws")));
        assert_eq!(missing, "/ws/missing.gguf");
        assert_eq!(canonicalize_path("", None), "");
    }

    #[test]
    fn host_value_normalization() {
        assert_eq!(normalize_host_value("localhost"), "127.0.0.1");
        assert_eq!(normalize_host_value("LOCALHOST"), "127.0.0.1");
        assert_eq!(normalize_host_value("0.0.0.0"), "0.0.0.0");
        assert_eq!(normalize_host_value("localhost, 0.0.0.0"), "127.0.0.1,0.0.0.0");
        assert_eq!(normalize_host_value("[::1]"), "::1");
        assert_eq!(normalize_host_value(""), "127.0.0.1");
    }

    #[test]
    fn extra_tokens_normalization() {
        let t = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        // `--flag=value` equals `--flag value`.
        assert_eq!(normalize_extra_tokens(&t(&["--foo=bar"])), normalize_extra_tokens(&t(&["--foo", "bar"])));
        // Order of independent flags is irrelevant.
        assert_eq!(
            normalize_extra_tokens(&t(&["--verbose", "--cache-type-k", "q8_0"])),
            normalize_extra_tokens(&t(&["--cache-type-k", "q8_0", "--verbose"]))
        );
        // Values are preserved, including negative numbers and values that contain '='.
        assert_eq!(normalize_extra_tokens(&t(&["--x", "-1"])), vec![vec!["--x".to_string(), "-1".to_string()]]);
        assert_eq!(normalize_extra_tokens(&t(&["--x=a=b"])), vec![vec!["--x".to_string(), "a=b".to_string()]]);
        // Standalone flags keep their value pairing; bare positionals stand alone.
        assert_eq!(
            normalize_extra_tokens(&t(&["--a", "1", "--b", "--c", "3", "pos"])),
            vec![
                vec!["--a".to_string(), "1".to_string()],
                vec!["--b".to_string()],
                vec!["--c".to_string(), "3".to_string()],
                vec!["pos".to_string()],
            ]
        );
        // Repeated flags keep their relative order (last-wins precedence is not inverted).
        assert_eq!(
            normalize_extra_tokens(&t(&["--log-file", "b.log", "--log-file", "a.log"])),
            vec![
                vec!["--log-file".to_string(), "b.log".to_string()],
                vec!["--log-file".to_string(), "a.log".to_string()],
            ]
        );
    }
}
