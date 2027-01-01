//! Workspace tools and policy for the Rig harness (D5–D7).
//!
//! Every path is resolved through [`resolve_in_workspace`] / [`resolve_for_write`], which
//! canonicalise the workspace root and refuse anything outside it. Side-effecting tools ask
//! for approval through the shared [`ToolRuntime`]; `ask_user` suspends the turn on a UI
//! question; `task` delegates to an isolated sub-agent through a `DynamicTool` wrapper.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rig::agent::{AgentBuilder, MultiTurnStreamItem};
use rig::completion::message::{AssistantContent, ToolResultContent};
use rig::message::ToolName;
use rig::streaming::{Item, PartKind, StreamEvent};
use rig::tool::{DynamicTool, ToolExecutionError, ToolOutput};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use similar::TextDiff;
use tokio::sync::oneshot;

use crate::{AgentEvent, RuntimeDialect};

const LIST_LIMIT: usize = 300;
const SEARCH_LIMIT: usize = 120;
const SEARCH_MAX_FILE: u64 = 1_000_000;
const READ_MAX_LINES: usize = 2000;
const TOOL_OUTPUT_MAX_CHARS: usize = 8000;
const TERMINAL_DEFAULT_TIMEOUT: u64 = 30;
const TERMINAL_MAX_TIMEOUT: u64 = 120;

/// User decision for a pending approval request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalDecision {
    AllowOnce,
    AllowSession,
    Deny,
}

/// Per-session tool policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalMode {
    /// Default: ask for writes and terminal, allow read-only tools and ask_user.
    Conservative,
    /// Ask before every tool (except ask_user itself).
    AskAlways,
    /// Never ask (explicit opt-in; dangerous).
    Allow,
}

impl ApprovalMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Conservative => "conservative",
            Self::AskAlways => "ask always",
            Self::Allow => "allow",
        }
    }
    pub fn next(self) -> Self {
        match self {
            Self::Conservative => Self::AskAlways,
            Self::AskAlways => Self::Allow,
            Self::Allow => Self::Conservative,
        }
    }
    pub fn from_str(s: &str) -> Self {
        match s {
            "ask always" => Self::AskAlways,
            "allow" => Self::Allow,
            _ => Self::Conservative,
        }
    }
}

/// Mutable policy shared by all tool calls of one session (including sub-agents).
#[derive(Debug, Clone)]
pub struct PolicyState {
    pub terminal_enabled: bool,
    pub approval_mode: ApprovalMode,
    pub session_allowed: HashSet<String>,
}

impl Default for PolicyState {
    fn default() -> Self {
        Self {
            terminal_enabled: false,
            approval_mode: ApprovalMode::Conservative,
            session_allowed: HashSet::new(),
        }
    }
}

/// Shared runtime for tool closures: workspace, policy, pending UI interactions and the
/// event channel.
#[derive(Clone)]
pub struct ToolRuntime {
    pub workspace: PathBuf,
    pub policy: Arc<Mutex<PolicyState>>,
    pub pending_approvals: Arc<Mutex<HashMap<String, oneshot::Sender<ApprovalDecision>>>>,
    pub pending_questions: Arc<Mutex<HashMap<String, oneshot::Sender<String>>>>,
    pub events: Sender<AgentEvent>,
    pub counter: Arc<AtomicU64>,
    pub scope: String,
    pub host: String,
    pub port: u16,
    pub dialect: RuntimeDialect,
    pub model: String,
    pub parent_prompt: String,
    pub max_depth: usize,
    pub depth: usize,
}

impl ToolRuntime {
    fn next_id(&self, prefix: &str) -> String {
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}-{n}")
    }

    fn emit(&self, event: AgentEvent) {
        let _ = self.events.send(event);
    }

    fn child(&self, suffix: &str, prompt: String) -> Self {
        let scope = if self.scope.is_empty() {
            suffix.to_string()
        } else {
            format!("{}:{}", self.scope, suffix)
        };
        Self {
            scope,
            parent_prompt: prompt,
            depth: self.depth + 1,
            ..self.clone()
        }
    }
}

fn tool_error(message: impl Into<String>) -> ToolExecutionError {
    ToolExecutionError::other(message.into())
}

fn parse_args<T: for<'de> Deserialize<'de>>(args: Value) -> Result<T, ToolExecutionError> {
    serde_json::from_value(args).map_err(|e| ToolExecutionError::invalid_args(e.to_string()))
}

fn truncate_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        text.to_string()
    } else {
        let mut out: String = text.chars().take(max).collect();
        out.push_str("\n[output truncated]");
        out
    }
}

/// Resolves `path` for reading and guarantees it lies inside the canonical workspace root.
pub fn resolve_in_workspace(root: &Path, path: &str) -> Result<PathBuf, String> {
    let root = root
        .canonicalize()
        .map_err(|e| format!("workspace root is not accessible: {e}"))?;
    if !root.is_dir() {
        return Err("workspace root is not a directory".to_string());
    }
    let raw = Path::new(path);
    let candidate = if raw.is_absolute() { raw.to_path_buf() } else { root.join(raw) };
    let canonical = candidate
        .canonicalize()
        .map_err(|e| format!("cannot access '{path}': {e}"))?;
    if !canonical.starts_with(&root) {
        return Err(format!("path '{path}' is outside the workspace"));
    }
    Ok(canonical)
}

/// Resolves `path` for writing: the file may not exist yet, but its parent must resolve
/// inside the workspace (symlinks followed) and an existing target must stay inside.
pub fn resolve_for_write(root: &Path, path: &str) -> Result<PathBuf, String> {
    let root = root
        .canonicalize()
        .map_err(|e| format!("workspace root is not accessible: {e}"))?;
    let raw = Path::new(path);
    let candidate = if raw.is_absolute() { raw.to_path_buf() } else { root.join(raw) };
    if candidate.exists() || candidate.symlink_metadata().is_ok() {
        let canonical = candidate
            .canonicalize()
            .map_err(|e| format!("cannot access '{path}': {e}"))?;
        if !canonical.starts_with(&root) {
            return Err(format!("path '{path}' is outside the workspace"));
        }
        return Ok(canonical);
    }
    let Some(name) = candidate.file_name() else {
        return Err(format!("invalid file path '{path}'"));
    };
    let Some(parent) = candidate.parent() else {
        return Err(format!("invalid file path '{path}'"));
    };
    let parent_canon = parent
        .canonicalize()
        .map_err(|e| format!("cannot access the parent of '{path}': {e}"))?;
    if !parent_canon.starts_with(&root) {
        return Err(format!("path '{path}' is outside the workspace"));
    }
    let target = parent_canon.join(name);
    if !target.starts_with(&root) {
        return Err(format!("path '{path}' is outside the workspace"));
    }
    Ok(target)
}

fn relative_label(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| path.to_string_lossy().into_owned())
}

fn make_diff(old: &str, new: &str, label: &str) -> String {
    if old == new {
        return "(no changes)".to_string();
    }
    let diff = TextDiff::from_lines(old, new);
    let unified = diff
        .unified_diff()
        .header(&format!("a/{label}"), &format!("b/{label}"))
        .to_string();
    truncate_chars(&unified, TOOL_OUTPUT_MAX_CHARS)
}

// ---------------------------------------------------------------------------------------
// Approval / question helpers
// ---------------------------------------------------------------------------------------

/// Conservative mode asks only for side-effecting tools.
fn conservative_asks(tool: &str) -> bool {
    matches!(tool, "write_file" | "edit_file" | "terminal" | "delete_file")
}

async fn request_approval(
    runtime: &ToolRuntime,
    tool: &str,
    summary: String,
    detail: String,
) -> Result<bool, ToolExecutionError> {
    let ask = {
        let policy = runtime.policy.lock().unwrap();
        if policy.session_allowed.contains(tool) {
            false
        } else {
            match policy.approval_mode {
                ApprovalMode::Allow => false,
                ApprovalMode::AskAlways => true,
                ApprovalMode::Conservative => conservative_asks(tool),
            }
        }
    };
    if !ask {
        return Ok(true);
    }
    let id = runtime.next_id("approval");
    let (tx, rx) = oneshot::channel();
    runtime.pending_approvals.lock().unwrap().insert(id.clone(), tx);
    runtime.emit(AgentEvent::ApprovalRequest {
        id: id.clone(),
        tool: tool.to_string(),
        summary,
        detail,
        scope: runtime.scope.clone(),
    });
    match rx.await {
        Ok(ApprovalDecision::AllowOnce) => Ok(true),
        Ok(ApprovalDecision::AllowSession) => {
            runtime.policy.lock().unwrap().session_allowed.insert(tool.to_string());
            Ok(true)
        }
        Ok(ApprovalDecision::Deny) | Err(_) => Ok(false),
    }
}

async fn request_question(
    runtime: &ToolRuntime,
    prompt: String,
    options: Vec<String>,
) -> Result<String, ToolExecutionError> {
    let id = runtime.next_id("question");
    let (tx, rx) = oneshot::channel();
    runtime.pending_questions.lock().unwrap().insert(id.clone(), tx);
    runtime.emit(AgentEvent::Question {
        id,
        prompt,
        options,
        scope: runtime.scope.clone(),
    });
    match rx.await {
        Ok(answer) => Ok(answer),
        Err(_) => Err(tool_error("the question was cancelled")),
    }
}

// ---------------------------------------------------------------------------------------
// Read-only tools
// ---------------------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadArgs {
    path: String,
    offset: Option<usize>,
    limit: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ListArgs {
    #[serde(default)]
    path: Option<String>,
    depth: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SearchArgs {
    pattern: String,
    #[serde(default)]
    path: Option<String>,
    glob: Option<String>,
    #[serde(default)]
    case_sensitive: bool,
}

fn read_file_tool(runtime: ToolRuntime) -> Result<DynamicTool, rig::message::EmptyToolName> {
    Ok(DynamicTool::new(
        ToolName::new("read_file")?,
        "Read a UTF-8 text file inside the workspace. The path can be relative to the \
         workspace root or absolute inside it. Returns the text with line numbers; use \
         offset (1-based first line) and limit (max lines) for large files.",
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "File path, relative to the workspace root or absolute inside it." },
                "offset": { "type": "integer", "minimum": 1, "description": "First line to read (1-based)." },
                "limit": { "type": "integer", "minimum": 1, "description": "Maximum number of lines to read." }
            },
            "required": ["path"]
        }),
        move |args| {
            let runtime = runtime.clone();
            Box::pin(async move {
                if !request_approval(&runtime, "read_file", "Read a file in the workspace".into(), String::new()).await? {
                    return Ok(ToolOutput::text("Permission denied by the user: read_file was not approved."));
                }
                let args: ReadArgs = parse_args(args)?;
                let path = resolve_in_workspace(&runtime.workspace, &args.path).map_err(tool_error)?;
                if !path.is_file() {
                    return Err(tool_error(format!("'{}' is not a file", args.path)));
                }
                let bytes = fs::read(&path).map_err(|e| tool_error(format!("cannot read '{}': {e}", args.path)))?;
                if bytes.contains(&0) {
                    return Err(tool_error(format!("'{}' looks binary", args.path)));
                }
                let text = String::from_utf8_lossy(&bytes);
                let offset = args.offset.unwrap_or(1).max(1);
                let limit = args.limit.unwrap_or(400).clamp(1, READ_MAX_LINES);
                let lines: Vec<&str> = text.lines().collect();
                let total = lines.len();
                let start = (offset - 1).min(total);
                let end = (start + limit).min(total);
                let root_canon = runtime.workspace.canonicalize().unwrap_or(runtime.workspace.clone());
                let mut out = format!("{} ({total} lines)\n", relative_label(&root_canon, &path));
                if start >= total && total > 0 {
                    out.push_str(&format!("[no lines from {offset}; file has {total} lines]\n"));
                    return Ok(ToolOutput::text(out));
                }
                for (i, line) in lines[start..end].iter().enumerate() {
                    out.push_str(&format!("{:>5} | {line}\n", start + i + 1));
                }
                if end < total {
                    out.push_str(&format!("[{} more lines; continue with offset {}]\n", total - end, end + 1));
                }
                Ok(ToolOutput::text(out))
            })
        },
    ))
}

fn list_dir_tool(runtime: ToolRuntime) -> Result<DynamicTool, rig::message::EmptyToolName> {
    Ok(DynamicTool::new(
        ToolName::new("list_dir")?,
        "List files and directories inside the workspace. Defaults to the workspace root; \
         depth controls how many levels are shown (default 2, max 5).",
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Directory relative to the workspace root (default: root)." },
                "depth": { "type": "integer", "minimum": 1, "maximum": 5, "description": "Recursive depth (default 2)." }
            }
        }),
        move |args| {
            let runtime = runtime.clone();
            Box::pin(async move {
                if !request_approval(&runtime, "list_dir", "List workspace entries".into(), String::new()).await? {
                    return Ok(ToolOutput::text("Permission denied by the user: list_dir was not approved."));
                }
                let args: ListArgs = parse_args(args)?;
                let root_canon = runtime.workspace.canonicalize().map_err(|e| tool_error(format!("workspace root is not accessible: {e}")))?;
                let target = match args.path.as_deref().filter(|p| !p.trim().is_empty()) {
                    Some(p) => resolve_in_workspace(&root_canon, p).map_err(tool_error)?,
                    None => root_canon.clone(),
                };
                if !target.is_dir() {
                    return Err(tool_error("the requested path is not a directory"));
                }
                let depth = args.depth.unwrap_or(2).clamp(1, 5);
                let mut entries = Vec::new();
                walk(&root_canon, &target, depth, &mut entries);
                entries.sort();
                let truncated = entries.len() > LIST_LIMIT;
                let shown: Vec<String> = entries.into_iter().take(LIST_LIMIT).collect();
                let mut out = if shown.is_empty() { "(empty directory)\n".to_string() } else { shown.join("\n") + "\n" };
                if truncated {
                    out.push_str(&format!("[list truncated at {LIST_LIMIT} entries]\n"));
                }
                Ok(ToolOutput::text(out))
            })
        },
    ))
}

fn walk(root: &Path, dir: &Path, depth: usize, out: &mut Vec<String>) {
    if out.len() > LIST_LIMIT {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else { return };
    let mut children: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    children.sort();
    for child in children {
        let name = child.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if name == ".git" || name == "target" || name == "node_modules" {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&child) else { continue };
        if meta.file_type().is_symlink() {
            out.push(format!("{} (symlink)", relative_label(root, &child)));
            continue;
        }
        let label = relative_label(root, &child);
        if meta.is_dir() {
            out.push(format!("{label}/"));
            if depth > 1 {
                walk(root, &child, depth - 1, out);
            }
        } else {
            out.push(label);
        }
    }
}

fn search_files_tool(runtime: ToolRuntime) -> Result<DynamicTool, rig::message::EmptyToolName> {
    Ok(DynamicTool::new(
        ToolName::new("search_files")?,
        "Search file contents inside the workspace for a literal text pattern. Returns \
         matching file paths with line numbers (up to 120 hits). Skips binary files and \
         common build/vendor directories.",
        json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string", "description": "Literal text to search for." },
                "path": { "type": "string", "description": "Directory (or file) to search, relative to the workspace root." },
                "glob": { "type": "string", "description": "Optional simple file-name suffix filter, e.g. .rs or *.md." },
                "case_sensitive": { "type": "boolean", "description": "Case-sensitive match (default false)." }
            },
            "required": ["pattern"]
        }),
        move |args| {
            let runtime = runtime.clone();
            Box::pin(async move {
                if !request_approval(&runtime, "search_files", "Search workspace files".into(), String::new()).await? {
                    return Ok(ToolOutput::text("Permission denied by the user: search_files was not approved."));
                }
                let args: SearchArgs = parse_args(args)?;
                if args.pattern.is_empty() {
                    return Err(tool_error("pattern must not be empty"));
                }
                let root_canon = runtime.workspace.canonicalize().map_err(|e| tool_error(format!("workspace root is not accessible: {e}")))?;
                let target = match args.path.as_deref().filter(|p| !p.trim().is_empty()) {
                    Some(p) => resolve_in_workspace(&root_canon, p).map_err(tool_error)?,
                    None => root_canon.clone(),
                };
                if !target.is_dir() && !target.is_file() {
                    return Err(tool_error("search path is neither a file nor a directory"));
                }
                let needle = if args.case_sensitive { args.pattern.clone() } else { args.pattern.to_lowercase() };
                let mut hits = Vec::new();
                let mut files = Vec::new();
                if target.is_file() {
                    files.push(target);
                } else {
                    collect_files(&target, &args.glob, &mut files);
                }
                files.sort();
                for file in files {
                    if hits.len() >= SEARCH_LIMIT {
                        break;
                    }
                    let Ok(meta) = fs::metadata(&file) else { continue };
                    if meta.len() > SEARCH_MAX_FILE {
                        continue;
                    }
                    let Ok(bytes) = fs::read(&file) else { continue };
                    if bytes.contains(&0) {
                        continue;
                    }
                    let text = String::from_utf8_lossy(&bytes);
                    for (i, line) in text.lines().enumerate() {
                        let hay = if args.case_sensitive { line.to_string() } else { line.to_lowercase() };
                        if hay.contains(&needle) {
                            hits.push(format!("{}:{}: {}", relative_label(&root_canon, &file), i + 1, line.trim_end()));
                            if hits.len() >= SEARCH_LIMIT {
                                break;
                            }
                        }
                    }
                }
                let mut out = if hits.is_empty() { "No matches.\n".to_string() } else { hits.join("\n") + "\n" };
                if hits.len() >= SEARCH_LIMIT {
                    out.push_str(&format!("[search truncated at {SEARCH_LIMIT} hits]\n"));
                }
                Ok(ToolOutput::text(out))
            })
        },
    ))
}

fn collect_files(dir: &Path, glob: &Option<String>, out: &mut Vec<PathBuf>) {
    if out.len() > 5000 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name == ".git" || name == "target" || name == "node_modules" {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else { continue };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            collect_files(&path, glob, out);
        } else if meta.is_file() && matches_glob(&name, glob) {
            out.push(path);
        }
    }
}

fn matches_glob(name: &str, glob: &Option<String>) -> bool {
    let Some(glob) = glob.as_deref().map(str::trim).filter(|g| !g.is_empty()) else {
        return true;
    };
    let suffix = glob.strip_prefix('*').unwrap_or(glob);
    name.ends_with(suffix)
}

// ---------------------------------------------------------------------------------------
// Write / edit tools (with diff preview + approval)
// ---------------------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WriteArgs {
    path: String,
    content: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EditArgs {
    path: String,
    old_text: String,
    new_text: String,
    #[serde(default)]
    replace_all: bool,
}

fn write_file_tool(runtime: ToolRuntime) -> Result<DynamicTool, rig::message::EmptyToolName> {
    Ok(DynamicTool::new(
        ToolName::new("write_file")?,
        "Create or overwrite a UTF-8 text file inside the workspace. Requires user approval \
         and shows a unified diff preview first.",
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "File path relative to the workspace root (or absolute inside it)." },
                "content": { "type": "string", "description": "Complete new file content." }
            },
            "required": ["path", "content"]
        }),
        move |args| {
            let runtime = runtime.clone();
            Box::pin(async move {
                let args: WriteArgs = parse_args(args)?;
                let root_canon = runtime.workspace.canonicalize().map_err(|e| tool_error(format!("workspace root is not accessible: {e}")))?;
                let path = resolve_for_write(&root_canon, &args.path).map_err(tool_error)?;
                let label = relative_label(&root_canon, &path);
                let old = fs::read_to_string(&path).unwrap_or_default();
                let diff = make_diff(&old, &args.content, &label);
                let summary = format!("Write {label} ({} → {} bytes)", old.len(), args.content.len());
                if !request_approval(&runtime, "write_file", summary, diff.clone()).await? {
                    return Ok(ToolOutput::text(format!("Permission denied by the user: write to {label} was not approved.")));
                }
                fs::write(&path, args.content.as_bytes()).map_err(|e| tool_error(format!("cannot write {label}: {e}")))?;
                Ok(ToolOutput::text(format!("Wrote {} bytes to {label}.\n{diff}", args.content.len())))
            })
        },
    ))
}

fn edit_file_tool(runtime: ToolRuntime) -> Result<DynamicTool, rig::message::EmptyToolName> {
    Ok(DynamicTool::new(
        ToolName::new("edit_file")?,
        "Replace exact text in an existing UTF-8 file inside the workspace. By default \
         old_text must occur exactly once; set replace_all true to replace every occurrence. \
         Requires approval and shows a unified diff preview.",
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "File path relative to the workspace root (or absolute inside it)." },
                "old_text": { "type": "string", "description": "Exact text to replace." },
                "new_text": { "type": "string", "description": "Replacement text." },
                "replace_all": { "type": "boolean", "description": "Replace every occurrence (default false)." }
            },
            "required": ["path", "old_text", "new_text"]
        }),
        move |args| {
            let runtime = runtime.clone();
            Box::pin(async move {
                let args: EditArgs = parse_args(args)?;
                if args.old_text.is_empty() {
                    return Err(tool_error("old_text must not be empty"));
                }
                let root_canon = runtime.workspace.canonicalize().map_err(|e| tool_error(format!("workspace root is not accessible: {e}")))?;
                let path = resolve_in_workspace(&root_canon, &args.path).map_err(tool_error)?;
                if !path.is_file() {
                    return Err(tool_error(format!("'{}' is not a file", args.path)));
                }
                let label = relative_label(&root_canon, &path);
                let old = fs::read_to_string(&path).map_err(|e| tool_error(format!("cannot read {label}: {e}")))?;
                let count = old.matches(&args.old_text).count();
                if count == 0 {
                    return Err(tool_error(format!("old_text was not found in {label}")));
                }
                if count > 1 && !args.replace_all {
                    return Err(tool_error(format!("old_text occurs {count} times in {label}; pass replace_all or a longer unique snippet")));
                }
                let new_content = if args.replace_all {
                    old.replace(&args.old_text, &args.new_text)
                } else {
                    old.replacen(&args.old_text, &args.new_text, 1)
                };
                let diff = make_diff(&old, &new_content, &label);
                let summary = format!("Edit {label} ({count} replacement{})", if count == 1 { "" } else { "s" });
                if !request_approval(&runtime, "edit_file", summary, diff.clone()).await? {
                    return Ok(ToolOutput::text(format!("Permission denied by the user: edit of {label} was not approved.")));
                }
                fs::write(&path, new_content.as_bytes()).map_err(|e| tool_error(format!("cannot write {label}: {e}")))?;
                Ok(ToolOutput::text(format!("Edited {label}.\n{diff}")))
            })
        },
    ))
}

// ---------------------------------------------------------------------------------------
// ask_user and terminal
// ---------------------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QuestionArgs {
    question: String,
    #[serde(default)]
    options: Vec<String>,
}

fn ask_user_tool(runtime: ToolRuntime) -> Result<DynamicTool, rig::message::EmptyToolName> {
    Ok(DynamicTool::new(
        ToolName::new("ask_user")?,
        "Ask the user a structured question and wait for the answer. Use options when the \
         answer is likely one of a few choices; the user can always type free text. The turn \
         is suspended until the user answers or cancels.",
        json!({
            "type": "object",
            "properties": {
                "question": { "type": "string", "description": "The question to ask the user." },
                "options": { "type": "array", "items": { "type": "string" }, "description": "Optional suggested answers." }
            },
            "required": ["question"]
        }),
        move |args| {
            let runtime = runtime.clone();
            Box::pin(async move {
                let args: QuestionArgs = parse_args(args)?;
                if args.question.trim().is_empty() {
                    return Err(tool_error("question must not be empty"));
                }
                let answer = request_question(&runtime, args.question, args.options).await?;
                Ok(ToolOutput::text(format!("User answered: {answer}")))
            })
        },
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TerminalArgs {
    command: String,
    timeout_secs: Option<u64>,
}

fn terminal_tool(runtime: ToolRuntime) -> Result<DynamicTool, rig::message::EmptyToolName> {
    Ok(DynamicTool::new(
        ToolName::new("terminal")?,
        "Run a shell command in the workspace root and return exit code, stdout and stderr. \
         Disabled unless explicitly enabled for the session; requires user approval. Output is \
         truncated. Commands run with the default shell (sh -c on Unix, cmd /C on Windows).",
        json!({
            "type": "object",
            "properties": {
                "command": { "type": "string", "description": "Shell command to execute." },
                "timeout_secs": { "type": "integer", "minimum": 1, "maximum": TERMINAL_MAX_TIMEOUT, "description": "Timeout in seconds (default 30, max 120)." }
            },
            "required": ["command"]
        }),
        move |args| {
            let runtime = runtime.clone();
            Box::pin(async move {
                let args: TerminalArgs = parse_args(args)?;
                if args.command.trim().is_empty() {
                    return Err(tool_error("command must not be empty"));
                }
                if !runtime.policy.lock().unwrap().terminal_enabled {
                    return Err(tool_error("terminal is disabled for this session"));
                }
                let timeout = args.timeout_secs.unwrap_or(TERMINAL_DEFAULT_TIMEOUT).clamp(1, TERMINAL_MAX_TIMEOUT);
                let summary = format!("Run shell command (timeout {timeout}s)");
                if !request_approval(&runtime, "terminal", summary, args.command.clone()).await? {
                    return Ok(ToolOutput::text("Permission denied by the user: terminal command was not approved."));
                }
                let root = runtime.workspace.clone();
                let command = args.command.clone();
                let result = tokio::task::spawn_blocking(move || run_shell(&root, &command, timeout))
                    .await
                    .map_err(|e| tool_error(format!("terminal task failed: {e}")))??;
                Ok(ToolOutput::text(result))
            })
        },
    ))
}

fn run_shell(root: &Path, command: &str, timeout_secs: u64) -> Result<String, ToolExecutionError> {
    #[cfg(windows)]
    let mut child = Command::new("cmd")
        .arg("/C")
        .arg(command)
        .current_dir(root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| tool_error(format!("cannot start command: {e}")))?;
    #[cfg(not(windows))]
    let mut child = Command::new("sh")
        .arg("-c")
        .arg(command)
        .current_dir(root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| tool_error(format!("cannot start command: {e}")))?;

    let started = Instant::now();
    let mut timed_out = false;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if started.elapsed() >= Duration::from_secs(timeout_secs) {
                    timed_out = true;
                    let _ = child.kill();
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => return Err(tool_error(format!("cannot wait for command: {e}"))),
        }
    }
    let output = child
        .wait_with_output()
        .map_err(|e| tool_error(format!("cannot collect command output: {e}")))?;
    let code = output.status.code().map(|c| c.to_string()).unwrap_or_else(|| "signal".to_string());
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let mut text = format!(
        "exit code: {code}{}\n--- stdout ---\n{}\n--- stderr ---\n{}",
        if timed_out { " (timed out, killed)" } else { "" },
        stdout.trim_end(),
        stderr.trim_end()
    );
    text = truncate_chars(&text, TOOL_OUTPUT_MAX_CHARS);
    Ok(text)
}

// ---------------------------------------------------------------------------------------
// Sub-agent task tool (D7)
// ---------------------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SubagentPreset {
    #[serde(default)]
    pub schema_version: u32,
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub enabled_tools: Option<Vec<String>>,
    #[serde(default)]
    pub max_turns: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TaskArgs {
    #[serde(default)]
    preset: Option<String>,
    prompt: String,
}

fn load_preset(workspace: &Path, name: &str) -> Result<Option<SubagentPreset>, String> {
    let dir = workspace.join("agents");
    let path = dir.join(format!("{name}.json"));
    if !path.is_file() {
        return Ok(None);
    }
    let text = fs::read_to_string(&path).map_err(|e| format!("cannot read preset '{name}': {e}"))?;
    let preset: SubagentPreset =
        serde_json::from_str(&text).map_err(|e| format!("invalid preset '{name}': {e}"))?;
    Ok(Some(preset))
}

fn preset_names(workspace: &Path) -> Vec<String> {
    let dir = workspace.join("agents");
    let Ok(rd) = fs::read_dir(dir) else { return Vec::new() };
    let mut names: Vec<String> = rd
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            if p.extension().and_then(|e| e.to_str()) == Some("json") {
                p.file_stem().map(|s| s.to_string_lossy().into_owned())
            } else {
                None
            }
        })
        .collect();
    names.sort();
    names
}

fn task_tool(runtime: ToolRuntime) -> Result<DynamicTool, rig::message::EmptyToolName> {
    let presets = preset_names(&runtime.workspace);
    let preset_hint = if presets.is_empty() {
        "No presets are defined in agents/; omit preset to run a generic worker.".to_string()
    } else {
        format!("Available presets: {}.", presets.join(", "))
    };
    Ok(DynamicTool::new(
        ToolName::new("task")?,
        format!(
            "Delegate a self-contained task to a sub-agent with its own clean context. The \
             sub-agent returns its final answer as the tool result and its tool calls are \
             shown nested in the timeline. Give it a complete prompt. {preset_hint}"
        ),
        json!({
            "type": "object",
            "properties": {
                "prompt": { "type": "string", "description": "Complete instructions for the sub-agent." },
                "preset": { "type": "string", "description": "Optional preset name from the workspace agents/ folder." }
            },
            "required": ["prompt"]
        }),
        move |args| {
            let runtime = runtime.clone();
            Box::pin(async move {
                let args: TaskArgs = parse_args(args)?;
                if args.prompt.trim().is_empty() {
                    return Err(tool_error("prompt must not be empty"));
                }
                if runtime.depth >= runtime.max_depth {
                    return Err(tool_error("sub-agent depth limit reached"));
                }
                let preset_name = args.preset.as_deref().map(str::trim).filter(|s| !s.is_empty());
                let preset = match preset_name {
                    Some(name) => match load_preset(&runtime.workspace, name).map_err(tool_error)? {
                        Some(p) => Some(p),
                        None => {
                            let names = preset_names(&runtime.workspace);
                            let hint = if names.is_empty() {
                                "no presets are defined in agents/".to_string()
                            } else {
                                format!("available presets: {}", names.join(", "))
                            };
                            return Err(tool_error(format!("unknown sub-agent preset '{name}' ({hint})")));
                        }
                    },
                    None => None,
                };
                let suffix = format!("task[{}]", preset_name.unwrap_or("worker"));
                let system_prompt = preset
                    .as_ref()
                    .and_then(|p| p.system_prompt.clone())
                    .unwrap_or_else(|| runtime.parent_prompt.clone());
                let max_turns = preset.as_ref().and_then(|p| p.max_turns).unwrap_or(8).clamp(1, 50);
                let allowed = preset.as_ref().and_then(|p| p.enabled_tools.clone());
                let child_runtime = runtime.child(&suffix, system_prompt.clone());
                let child_tools = build_tools(child_runtime.clone(), allowed.as_deref()).map_err(|e| tool_error(e.to_string()))?;
                let model = crate::build_model_for(
                    &runtime.host,
                    runtime.port,
                    runtime.dialect,
                    &runtime.model,
                );
                let agent = AgentBuilder::new(model)
                    .preamble(system_prompt)
                    .max_tokens(crate::AGENT_MAX_TOKENS)
                    .dynamic_tools(child_tools)
                    .default_max_turns(max_turns)
                    .build();
                let scope = child_runtime.scope.clone();
                let result = run_child_stream(agent, &args.prompt, &child_runtime, &scope).await?;
                Ok(ToolOutput::text(result))
            })
        },
    ))
}

fn scoped_id(scope: &str, id: &str) -> String {
    if scope.is_empty() { id.to_string() } else { format!("{scope}:{id}") }
}

async fn run_child_stream(
    agent: rig::agent::Agent,
    prompt: &str,
    runtime: &ToolRuntime,
    scope: &str,
) -> Result<String, ToolExecutionError> {
    let mut stream = agent.prompt(prompt.to_string()).stream();
    let mut tick = tokio::time::interval(Duration::from_millis(50));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut final_text = String::new();
    loop {
        tokio::select! {
            _ = tick.tick() => {
                // Parent cancellation is checked by the outer stream drop; nothing else to do.
            }
            item = futures::StreamExt::next(&mut stream) => {
                let Some(item) = item else { break };
                match item {
                    Ok(MultiTurnStreamItem::StreamAssistantItem(Item::Event(event))) => {
                        match event {
                            StreamEvent::Text { text, .. } => {
                                runtime.emit(AgentEvent::TextDelta { text, scope: scope.to_string() });
                            }
                            StreamEvent::Reasoning { text, .. } => {
                                runtime.emit(AgentEvent::ThinkingDelta { text, scope: scope.to_string() });
                            }
                            StreamEvent::Start { part, kind, name } if kind == PartKind::ToolCall => {
                                runtime.emit(AgentEvent::ToolCallStarted {
                                    id: scoped_id(scope, &format!("part-{}", part.index())),
                                    name: name.map(|n| n.to_string()).unwrap_or_default(),
                                    scope: scope.to_string(),
                                });
                            }
                            StreamEvent::Arguments { part, json } => {
                                runtime.emit(AgentEvent::ToolCallArgsDelta {
                                    id: scoped_id(scope, &format!("part-{}", part.index())),
                                    delta: json,
                                    scope: scope.to_string(),
                                });
                            }
                            StreamEvent::End { part, content, .. } => {
                                if let AssistantContent::ToolCall(call) = content {
                                    let args = if let Some(invalid) = &call.function.invalid_arguments {
                                        invalid.clone()
                                    } else {
                                        serde_json::Value::Object(call.function.arguments.clone()).to_string()
                                    };
                                    runtime.emit(AgentEvent::ToolCallReady {
                                        id: scoped_id(scope, &format!("part-{}", part.index())),
                                        call_id: scoped_id(scope, &call.id.wire()),
                                        name: call.function.name.to_string(),
                                        arguments: args,
                                        scope: scope.to_string(),
                                    });
                                }
                            }
                            _ => {}
                        }
                    }
                    Ok(MultiTurnStreamItem::ToolResult { tool_result }) => {
                        let output = tool_result
                            .content
                            .iter()
                            .map(|c| match c {
                                ToolResultContent::Text(t) => t.text.clone(),
                                ToolResultContent::Json { value } => value.to_string(),
                                ToolResultContent::Image(_) => "[image]".to_string(),
                            })
                            .collect::<Vec<_>>()
                            .join("\n");
                        runtime.emit(AgentEvent::ToolResult {
                            call_id: scoped_id(scope, &tool_result.call.wire()),
                            name: tool_result.name.to_string(),
                            output,
                            is_error: tool_result.is_error,
                            scope: scope.to_string(),
                        });
                    }
                    Ok(MultiTurnStreamItem::FinalResponse(response)) => {
                        final_text = response.output().to_string();
                    }
                    Ok(_) => {}
                    Err(e) => return Err(tool_error(format!("sub-agent failed: {e}"))),
                }
            }
        }
    }
    Ok(final_text)
}

// ---------------------------------------------------------------------------------------
// Tool set builder
// ---------------------------------------------------------------------------------------

pub fn build_tools(
    runtime: ToolRuntime,
    allowed: Option<&[String]>,
) -> Result<Vec<DynamicTool>, rig::message::EmptyToolName> {
    let allow = |name: &str| match allowed {
        Some(list) => list.iter().any(|n| n == name || n == "*"),
        None => true,
    };
    let terminal_enabled = runtime.policy.lock().unwrap().terminal_enabled;
    let mut tools = Vec::new();
    if allow("read_file") {
        tools.push(read_file_tool(runtime.clone())?);
    }
    if allow("list_dir") {
        tools.push(list_dir_tool(runtime.clone())?);
    }
    if allow("search_files") {
        tools.push(search_files_tool(runtime.clone())?);
    }
    if allow("write_file") {
        tools.push(write_file_tool(runtime.clone())?);
    }
    if allow("edit_file") {
        tools.push(edit_file_tool(runtime.clone())?);
    }
    if allow("ask_user") {
        tools.push(ask_user_tool(runtime.clone())?);
    }
    if allow("terminal") && terminal_enabled {
        tools.push(terminal_tool(runtime.clone())?);
    }
    if allow("task") && runtime.depth < runtime.max_depth {
        tools.push(task_tool(runtime)?);
    }
    Ok(tools)
}

/// The read-only tool set offered to the model in D5 (kept for tests/backwards use).
pub fn read_only_tools(workspace: &Path) -> Result<Vec<DynamicTool>, rig::message::EmptyToolName> {
    let runtime = ToolRuntime {
        workspace: workspace.to_path_buf(),
        policy: Arc::new(Mutex::new(PolicyState::default())),
        pending_approvals: Arc::new(Mutex::new(HashMap::new())),
        pending_questions: Arc::new(Mutex::new(HashMap::new())),
        events: {
            let (tx, _rx) = std::sync::mpsc::channel();
            tx
        },
        counter: Arc::new(AtomicU64::new(0)),
        scope: String::new(),
        host: String::new(),
        port: 0,
        dialect: RuntimeDialect::OpenAiCompatible,
        model: String::new(),
        parent_prompt: String::new(),
        max_depth: 0,
        depth: 0,
    };
    build_tools(runtime, Some(&["read_file".into(), "list_dir".into(), "search_files".into()]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_parent_traversal_and_absolute_outside() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("ws");
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("a.txt"), "ok").unwrap();
        fs::write(dir.path().join("secret.txt"), "no").unwrap();
        assert!(resolve_in_workspace(&root, "a.txt").is_ok());
        assert!(resolve_in_workspace(&root, "../secret.txt").is_err());
        assert!(resolve_in_workspace(&root, dir.path().join("secret.txt").to_str().unwrap()).is_err());
        assert!(resolve_for_write(&root, "../new.txt").is_err());
        assert!(resolve_for_write(&root, "new.txt").is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlink_escape() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("ws");
        fs::create_dir_all(&root).unwrap();
        fs::write(dir.path().join("secret.txt"), "no").unwrap();
        std::os::unix::fs::symlink(dir.path().join("secret.txt"), root.join("link.txt")).unwrap();
        assert!(resolve_in_workspace(&root, "link.txt").is_err());
        assert!(resolve_for_write(&root, "link.txt").is_err());
    }
}
