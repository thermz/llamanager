//! `rigon` (Rig On) — run bounded agentic tasks on a llamanager runtime profile.
//!
//! The CLI does not own profiles: it reads the same workspace JSON used by the desktop app
//! and asks the bridge to translate the selected profile into an agent configuration.

use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use llamanager_agent::{
    session, AgentEvent, AgentSession, AgentSessionFile, AgentTranscriptEntry, ApprovalDecision,
    ApprovalMode,
};
use llamanager_bridge::{
    agent_config_for_profile, presets_dir, sessions_dir, target_kind, AgentOptions,
};
use llamanager_core::adapter::{
    Adapter, AdapterRegistry, Lifecycle, ReadinessProbe,
};
use llamanager_core::bootstrap;
use llamanager_core::http;
use llamanager_core::model::{resolve_path, Profile};
use llamanager_core::port;
use llamanager_core::process::{ProcessState, StartRequest, Supervisor};
use llamanager_core::store::{self, LoadedWorkspace};

const EXIT_OK: u8 = 0;
const EXIT_AGENT: u8 = 1;
const EXIT_CONFIG: u8 = 2;
const EXIT_RUNTIME: u8 = 3;
const EXIT_TIMEOUT: u8 = 4;

const ALL_TOOLS: &[&str] = &[
    "read_file",
    "list_dir",
    "search_files",
    "write_file",
    "edit_file",
    "ask_user",
    "terminal",
    "task",
];
const DEFAULT_TOOLS: &[&str] = &["read_file", "list_dir", "search_files"];

struct CliError {
    code: u8,
    message: String,
}

impl CliError {
    fn new(code: u8, message: impl Into<String>) -> Self {
        Self { code, message: message.into() }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
    Text,
    Json,
    Jsonl,
}

struct Args {
    profile: String,
    workspace: Option<PathBuf>,
    workdir: Option<PathBuf>,
    prompt_parts: Vec<String>,
    prompt_stdin: bool,
    prompt_file: Option<PathBuf>,
    system: Option<String>,
    system_file: Option<PathBuf>,
    tools: Vec<String>,
    allow: bool,
    force_on: bool,
    stop_after: bool,
    max_turns: Option<usize>,
    timeout: Option<u64>,
    format: OutputFormat,
    verbose: bool,
    save: bool,
    session: Option<String>,
}

const HELP: &str = r#"rigon — run bounded agentic tasks on a llamanager runtime profile

USAGE:
    rigon -p <PROFILE> [OPTIONS] [PROMPT]
    (--llmg-workspace = llamanager configuration workspace; --workdir = agent working dir)
    rigon -p <PROFILE> [OPTIONS] -              # read prompt from stdin
    rigon -p <PROFILE> [OPTIONS] --prompt-file FILE

PROFILE / RUNTIME
    -p, --profile <ID>        Runtime profile id from the llamanager workspace (required)
        --llmg-workspace <DIR>  llamanager configuration workspace (profiles/backends/agents);
                                default: $LLAMANAGER_WORKSPACE or app bootstrap
        --workdir <DIR>       Task working directory and tool jail (default: current directory)
        --force-on            If the local profile is off, start it and wait until healthy
        --stop-after          Stop the local profile when rigon exits

PROMPT / AGENT
        --system <TEXT>       System prompt override
        --system-file <FILE>  Read system prompt from a file
        --prompt-file <FILE>  Read the user prompt from a file
        --tools <CSV>         Tool allowlist (default: read_file,list_dir,search_files; "all" allowed)
        --allow               Allow all tool calls without asking (default is ask always)
        --max-turns <N>       Maximum model turns (default: 16)
        --timeout <SECS>      Overall task timeout
        --save                Persist this task as a new agent session
        --session <ID>        Resume an existing agent session (updates its history)

OUTPUT
        --format <FMT>        text (default), json, or jsonl (one JSON event per line)
        --verbose             Print tool progress and diagnostics on stderr (text format)

OTHER
    -h, --help                Show this help
    -V, --version             Show version

PERMISSIONS (default = ask always)
    Without --allow every tool call needs approval. On a terminal rigon asks
    interactively (once / session / deny). In non-interactive use (piped stdin/OpenCode)
    approval requests are denied back to the model; pass --allow to allow all tools.

EXIT CODES
    0 success · 1 agent/runtime error · 2 usage/config/profile · 3 runtime lifecycle/start
    4 timeout/cancelled
"#;

fn parse_tools(value: &str) -> Result<Vec<String>, CliError> {
    let mut out = Vec::new();
    for raw in value.split(',') {
        let name = raw.trim();
        if name.is_empty() {
            continue;
        }
        if name == "all" {
            for t in ALL_TOOLS {
                if !out.iter().any(|x| x == t) {
                    out.push((*t).to_string());
                }
            }
            continue;
        }
        if !ALL_TOOLS.contains(&name) {
            return Err(CliError::new(
                EXIT_CONFIG,
                format!(
                    "unknown tool '{name}' (valid: {} or all)",
                    ALL_TOOLS.join(", ")
                ),
            ));
        }
        if !out.iter().any(|x| x == name) {
            out.push(name.to_string());
        }
    }
    if out.is_empty() {
        return Err(CliError::new(EXIT_CONFIG, "--tools needs at least one tool name"));
    }
    Ok(out)
}

fn take_value(args: &[String], i: &mut usize, flag: &str, inline: Option<&str>) -> Result<String, CliError> {
    if let Some(v) = inline {
        return Ok(v.to_string());
    }
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| CliError::new(EXIT_CONFIG, format!("{flag} requires a value")))
}

fn parse_args() -> Result<Args, CliError> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut profile: Option<String> = None;
    let mut workspace = None;
    let mut workdir = None;
    let mut prompt_parts = Vec::new();
    let mut prompt_stdin = false;
    let mut prompt_file = None;
    let mut system = None;
    let mut system_file = None;
    let mut tools: Option<Vec<String>> = None;
    let mut allow = false;
    let mut force_on = false;
    let mut stop_after = false;
    let mut max_turns = None;
    let mut timeout = None;
    let mut format = OutputFormat::Text;
    let mut verbose = false;
    let mut save = false;
    let mut session_id = None;

    let mut i = 0;
    while i < raw.len() {
        let arg = &raw[i];
        let (name, inline) = match arg.split_once('=') {
            Some((n, v)) if n.starts_with("--") => (n, Some(v)),
            _ => (arg.as_str(), None),
        };
        match name {
            "-h" | "--help" => {
                print!("{HELP}");
                std::process::exit(0);
            }
            "-V" | "--version" => {
                println!("rigon {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "-p" | "--profile" => profile = Some(take_value(&raw, &mut i, name, inline)?),
            "--llmg-workspace" => workspace = Some(PathBuf::from(take_value(&raw, &mut i, name, inline)?)),
            "--workdir" => workdir = Some(PathBuf::from(take_value(&raw, &mut i, name, inline)?)),
            "--prompt-file" => prompt_file = Some(PathBuf::from(take_value(&raw, &mut i, name, inline)?)),
            "--system" => system = Some(take_value(&raw, &mut i, name, inline)?),
            "--system-file" => system_file = Some(PathBuf::from(take_value(&raw, &mut i, name, inline)?)),
            "--tools" => tools = Some(parse_tools(&take_value(&raw, &mut i, name, inline)?)?),
            "--allow" => allow = true,
            "--force-on" => force_on = true,
            "--stop-after" => stop_after = true,
            "--max-turns" => {
                let v = take_value(&raw, &mut i, name, inline)?;
                let n: usize = v.parse().map_err(|_| CliError::new(EXIT_CONFIG, "--max-turns must be a positive integer"))?;
                if n == 0 {
                    return Err(CliError::new(EXIT_CONFIG, "--max-turns must be >= 1"));
                }
                max_turns = Some(n);
            }
            "--timeout" => {
                let v = take_value(&raw, &mut i, name, inline)?;
                let n: u64 = v.parse().map_err(|_| CliError::new(EXIT_CONFIG, "--timeout must be a positive integer (seconds)"))?;
                if n == 0 {
                    return Err(CliError::new(EXIT_CONFIG, "--timeout must be >= 1"));
                }
                timeout = Some(n);
            }
            "--format" => {
                format = match take_value(&raw, &mut i, name, inline)?.as_str() {
                    "text" => OutputFormat::Text,
                    "json" => OutputFormat::Json,
                    "jsonl" => OutputFormat::Jsonl,
                    other => return Err(CliError::new(EXIT_CONFIG, format!("unknown --format '{other}' (use text, json, jsonl)"))),
                };
            }
            "--verbose" => verbose = true,
            "--save" => save = true,
            "--session" => session_id = Some(take_value(&raw, &mut i, name, inline)?),
            "--" => {
                for rest in &raw[i + 1..] {
                    if rest == "-" {
                        prompt_stdin = true;
                    } else {
                        prompt_parts.push(rest.clone());
                    }
                }
                break;
            }
            "-" if inline.is_none() => prompt_stdin = true,
            other if other.starts_with('-') && other != "-" => {
                return Err(CliError::new(EXIT_CONFIG, format!("unknown option '{other}' (try --help)")));
            }
            other => prompt_parts.push(other.to_string()),
        }
        i += 1;
    }

    let profile = profile.ok_or_else(|| CliError::new(EXIT_CONFIG, "missing required option -p/--profile"))?;
    if prompt_file.is_some() && (!prompt_parts.is_empty() || prompt_stdin) {
        return Err(CliError::new(EXIT_CONFIG, "--prompt-file cannot be combined with a positional prompt or stdin"));
    }
    if system.is_some() && system_file.is_some() {
        return Err(CliError::new(EXIT_CONFIG, "--system and --system-file cannot be combined"));
    }
    if save && session_id.is_some() {
        return Err(CliError::new(EXIT_CONFIG, "--save and --session cannot be combined"));
    }
    Ok(Args {
        profile,
        workspace,
        workdir,
        prompt_parts,
        prompt_stdin,
        prompt_file,
        system,
        system_file,
        tools: tools.unwrap_or_else(|| DEFAULT_TOOLS.iter().map(|s| s.to_string()).collect()),
        allow,
        force_on,
        stop_after,
        max_turns,
        timeout,
        format,
        verbose,
        save,
        session: session_id,
    })
}

fn default_workspace() -> Result<PathBuf, CliError> {
    if let Some(v) = std::env::var_os(bootstrap::WORKSPACE_ENV).filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(v));
    }
    let config_dir = bootstrap::app_config_dir()
        .map_err(|e| CliError::new(EXIT_CONFIG, format!("cannot determine config directory: {e}")))?;
    match bootstrap::load_bootstrap(&config_dir).map_err(|e| CliError::new(EXIT_CONFIG, e))? {
        Some(b) => Ok(b.workspace),
        None => Err(CliError::new(
            EXIT_CONFIG,
            "no llmg workspace configured: pass --llmg-workspace, set LLAMANAGER_WORKSPACE, or choose one in llamanager",
        )),
    }
}

fn read_prompt(args: &Args) -> Result<(String, bool), CliError> {
    if let Some(path) = &args.prompt_file {
        let text = std::fs::read_to_string(path)
            .map_err(|e| CliError::new(EXIT_CONFIG, format!("cannot read prompt file {}: {e}", path.display())))?;
        return Ok((text.trim().to_string(), false));
    }
    if args.prompt_stdin || (args.prompt_parts.is_empty() && !std::io::stdin().is_terminal()) {
        let mut text = String::new();
        std::io::stdin()
            .read_to_string(&mut text)
            .map_err(|e| CliError::new(EXIT_CONFIG, format!("cannot read prompt from stdin: {e}")))?;
        return Ok((text.trim().to_string(), true));
    }
    if args.prompt_parts.is_empty() {
        return Err(CliError::new(EXIT_CONFIG, "missing prompt (pass text, --prompt-file, or pipe stdin)"));
    }
    Ok((args.prompt_parts.join(" ").trim().to_string(), false))
}

fn endpoint_ready(profile: &Profile, lifecycle: &Lifecycle) -> bool {
    let target = port::probe_host(&profile.host);
    match &lifecycle.readiness {
        ReadinessProbe::HttpOk => matches!(
            http::get_status(target, profile.port, &lifecycle.health_path, lifecycle.probe_timeout),
            Ok(200)
        ),
        ReadinessProbe::JsonFieldTrue(field) => {
            let Ok((200, body)) = http::get_text(target, profile.port, &lifecycle.health_path, lifecycle.probe_timeout) else {
                return false;
            };
            serde_json::from_str::<serde_json::Value>(&body)
                .ok()
                .and_then(|v| v.get(*field).and_then(|f| f.as_bool()))
                .unwrap_or(false)
        }
    }
}

fn build_start_request(ws: &LoadedWorkspace, registry: &AdapterRegistry, profile: &Profile) -> Result<StartRequest, String> {
    let issues = store::validate_profile(profile, &ws.root, &ws.backends, registry);
    let errors: Vec<String> = issues.iter().filter(|i| i.is_error()).map(|i| i.to_string()).collect();
    if !errors.is_empty() {
        return Err(format!("Cannot start \"{}\": {}", profile.name, errors.join("; ")));
    }
    let backend = ws
        .backend(&profile.backend)
        .ok_or_else(|| format!("Cannot start \"{}\": Local Backend \"{}\" not found.", profile.name, profile.backend))?;
    let adapter = registry
        .get(&backend.adapter)
        .ok_or_else(|| format!("Cannot start \"{}\": adapter \"{}\" is not available.", profile.name, backend.adapter))?;
    adapter
        .check_model_available(profile, &ws.root)
        .map_err(|message| format!("Cannot start \"{}\": {message}", profile.name))?;
    let command = adapter
        .build_command(profile, backend, &ws.root)
        .map_err(|e| format!("Cannot start \"{}\": {e}", profile.name))?;
    let working_dir = resolve_path(&ws.root, &backend.directory);
    Ok(StartRequest {
        id: profile.id.clone(),
        program: command.program,
        args: command.args,
        working_dir: Some(working_dir),
        env: Vec::new(),
        host: profile.host.clone(),
        port: profile.port,
        lifecycle: adapter.lifecycle(),
    })
}

fn emit_jsonl(value: serde_json::Value) {
    println!("{}", value);
    let _ = std::io::stdout().flush();
}

fn read_tty_line() -> Option<String> {
    let mut line = String::new();
    match std::io::stdin().read_line(&mut line) {
        Ok(0) | Err(_) => None,
        Ok(_) => Some(line.trim().to_string()),
    }
}

fn event_to_json(ev: &AgentEvent) -> serde_json::Value {
    match ev {
        AgentEvent::TextDelta { text, scope } => serde_json::json!({"type": "text_delta", "text": text, "scope": scope}),
        AgentEvent::ThinkingDelta { text, scope } => serde_json::json!({"type": "thinking_delta", "text": text, "scope": scope}),
        AgentEvent::ToolCallStarted { id, name, scope } => serde_json::json!({"type": "tool_call_started", "id": id, "name": name, "scope": scope}),
        AgentEvent::ToolCallArgsDelta { id, delta, scope } => serde_json::json!({"type": "tool_call_args_delta", "id": id, "delta": delta, "scope": scope}),
        AgentEvent::ToolCallReady { id, call_id, name, arguments, scope } => serde_json::json!({"type": "tool_call_ready", "id": id, "call_id": call_id, "name": name, "arguments": arguments, "scope": scope}),
        AgentEvent::ToolResult { call_id, name, output, is_error, scope } => serde_json::json!({"type": "tool_result", "call_id": call_id, "name": name, "output": output, "is_error": is_error, "scope": scope}),
        AgentEvent::ApprovalRequest { id, tool, summary, detail, scope } => serde_json::json!({"type": "approval_request", "id": id, "tool": tool, "summary": summary, "detail": detail, "scope": scope}),
        AgentEvent::Question { id, prompt, options, scope } => serde_json::json!({"type": "question", "id": id, "prompt": prompt, "options": options, "scope": scope}),
        AgentEvent::TurnDone { text, cancelled } => serde_json::json!({"type": "done", "text": text, "cancelled": cancelled}),
        AgentEvent::Error { message } => serde_json::json!({"type": "error", "message": message}),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code),
        Err(e) => {
            eprintln!("rigon: {}", e.message);
            ExitCode::from(e.code)
        }
    }
}

fn run() -> Result<u8, CliError> {
    let args = parse_args()?;
    let workspace_root = match &args.workspace {
        Some(p) => p.clone(),
        None => default_workspace()?,
    };
    let workspace_root = workspace_root
        .canonicalize()
        .map_err(|e| CliError::new(EXIT_CONFIG, format!("workspace {}: {e}", workspace_root.display())))?;
    let workdir = match &args.workdir {
        Some(p) => p.clone(),
        None => std::env::current_dir().map_err(|e| CliError::new(EXIT_CONFIG, format!("current directory: {e}")))?,
    };
    let workdir = workdir
        .canonicalize()
        .map_err(|e| CliError::new(EXIT_CONFIG, format!("workdir {}: {e}", workdir.display())))?;
    if !workdir.is_dir() {
        return Err(CliError::new(EXIT_CONFIG, format!("workdir {} is not a directory", workdir.display())));
    }
    let (prompt, prompt_from_stdin) = read_prompt(&args)?;
    if prompt.is_empty() {
        return Err(CliError::new(EXIT_CONFIG, "prompt must not be empty"));
    }
    let system_prompt = if let Some(s) = args.system.clone() {
        s
    } else if let Some(path) = &args.system_file {
        std::fs::read_to_string(path)
            .map_err(|e| CliError::new(EXIT_CONFIG, format!("cannot read system file {}: {e}", path.display())))?
    } else {
        llamanager_agent::DEFAULT_SYSTEM_PROMPT.to_string()
    };

    let registry = AdapterRegistry::with_builtin();
    let ws = store::load_workspace(&workspace_root, &registry)
        .map_err(|e| CliError::new(EXIT_CONFIG, format!("cannot load workspace: {e}")))?;
    let profile = ws
        .profile(&args.profile)
        .cloned()
        .ok_or_else(|| {
            let available: Vec<String> = ws.profiles.iter().map(|p| p.id.clone()).collect();
            CliError::new(
                EXIT_CONFIG,
                format!(
                    "profile '{}' not found in {} (available: {})",
                    args.profile,
                    workspace_root.display(),
                    if available.is_empty() { "none".to_string() } else { available.join(", ") }
                ),
            )
        })?;
    let backend = ws
        .backend(&profile.backend)
        .cloned()
        .ok_or_else(|| CliError::new(EXIT_CONFIG, format!("profile's backend '{}' not found", profile.backend)))?;
    let adapter = registry
        .get(&backend.adapter)
        .ok_or_else(|| CliError::new(EXIT_CONFIG, format!("adapter '{}' is not available", backend.adapter)))?;
    if !adapter.supports_tools() {
        return Err(CliError::new(EXIT_CONFIG, "this backend adapter does not declare tool-calling support"));
    }
    let kind = target_kind(&profile);
    if args.force_on && !kind.is_local() {
        return Err(CliError::new(EXIT_RUNTIME, "profile is remote: --force-on only applies to local profiles"));
    }
    let lifecycle = adapter.lifecycle();

    // Runtime availability: already healthy at the profile address, or start it on demand.
    let mut supervisor = Supervisor::new();
    let mut started_by_us = false;
    let occupied = !port::is_port_free(&profile.host, profile.port);
    if occupied {
        if endpoint_ready(&profile, &lifecycle) {
            // A runtime is already serving this profile (started by the app or externally).
        } else {
            return Err(CliError::new(
                EXIT_RUNTIME,
                format!(
                    "address {}:{} is occupied but the profile is not healthy (health path {})",
                    profile.host, profile.port, lifecycle.health_path
                ),
            ));
        }
    } else {
        if !args.force_on {
            return Err(CliError::new(
                EXIT_CONFIG,
                format!(
                    "profile '{}' is not running. Start it from llamanager or pass --force-on.",
                    profile.id
                ),
            ));
        }
        let request = build_start_request(&ws, &registry, &profile)
            .map_err(|e| CliError::new(EXIT_RUNTIME, e))?;
        supervisor
            .start(request)
            .map_err(|e| CliError::new(EXIT_RUNTIME, format!("cannot start profile '{}': {e}", profile.id)))?;
        started_by_us = true;
        let deadline = Instant::now() + lifecycle.startup_timeout + Duration::from_secs(10);
        let mut ready = false;
        let mut last_error: Option<String> = None;
        while Instant::now() < deadline {
            supervisor.reap();
            match supervisor.status(&profile.id) {
                Some(status) => match status.state {
                    ProcessState::Running => {
                        ready = true;
                        break;
                    }
                    ProcessState::Error => {
                        last_error = status.error.clone().or_else(|| Some("runtime failed to start".to_string()));
                        break;
                    }
                    ProcessState::Stopped => {
                        last_error = Some("runtime exited before becoming ready".to_string());
                        break;
                    }
                    _ => {}
                },
                None => {}
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        if !ready {
            if args.stop_after || started_by_us {
                let _ = supervisor.stop(&profile.id);
            }
            return Err(CliError::new(
                EXIT_RUNTIME,
                format!(
                    "profile '{}' did not become ready: {}",
                    profile.id,
                    last_error.unwrap_or_else(|| "startup timeout".to_string())
                ),
            ));
        }
    }

    let result = run_agent(
        &args,
        &ws,
        &profile,
        adapter,
        &workdir,
        system_prompt,
        prompt,
        prompt_from_stdin,
        &registry,
        &mut supervisor,
    );

    // Lifecycle cleanup after the task (best effort).
    if args.stop_after && kind.is_local() {
        if supervisor.status(&profile.id).is_some() {
            let _ = supervisor.stop(&profile.id);
        } else if !started_by_us {
            eprintln!(
                "rigon: warning: --stop-after cannot stop the externally managed process at {}:{}",
                profile.host, profile.port
            );
        }
    }
    // Dropping `supervisor` detaches without killing an intentionally warm local runtime.
    result
}

#[allow(clippy::too_many_arguments)]
fn run_agent(
    args: &Args,
    ws: &LoadedWorkspace,
    profile: &Profile,
    adapter: &dyn Adapter,
    workdir: &Path,
    system_prompt: String,
    prompt: String,
    prompt_from_stdin: bool,
    registry: &AdapterRegistry,
    supervisor: &mut Supervisor,
) -> Result<u8, CliError> {
    let _ = registry;
    let _ = supervisor;
    let sessions_dir = sessions_dir(&ws.root);
    let existing_session: Option<AgentSessionFile> = match &args.session {
        Some(id) => Some(
            session::load_session(&sessions_dir, id)
                .map_err(|e| CliError::new(EXIT_CONFIG, format!("cannot resume session '{id}': {e}")))?,
        ),
        None => None,
    };
    if let Some(existing) = &existing_session {
        if !existing.profile_id.is_empty() && existing.profile_id != profile.id {
            eprintln!(
                "rigon: warning: session '{}' was created on profile '{}' (now using '{}')",
                existing.id, existing.profile_id, profile.id
            );
        }
    }
    let history = existing_session.as_ref().and_then(|s| s.history.clone());

    let options = AgentOptions {
        system_prompt,
        max_turns: args.max_turns.unwrap_or(16),
        max_tokens: None,
        max_depth: 1,
        terminal_enabled: args.tools.iter().any(|t| t == "terminal"),
        approval_mode: if args.allow { ApprovalMode::Allow } else { ApprovalMode::AskAlways },
        enabled_tools: Some(args.tools.clone()),
        presets_dir: presets_dir(&ws.root),
    };
    let config = agent_config_for_profile(profile, adapter, &profile.host, profile.port, workdir, options);
    let session = AgentSession::spawn_with_history(config, history.clone())
        .map_err(|e| CliError::new(EXIT_AGENT, format!("cannot start agent: {e}")))?;
    session
        .send(prompt.clone())
        .map_err(|e| CliError::new(EXIT_AGENT, format!("cannot send prompt: {e}")))?;

    let interactive = std::io::stdin().is_terminal() && !prompt_from_stdin;
    let started = Instant::now();
    let mut final_text = String::new();
    let mut errors: Vec<String> = Vec::new();
    let mut cancelled = false;
    let mut timed_out = false;
    let mut done = false;

    loop {
        if let Some(secs) = args.timeout {
            if started.elapsed() >= Duration::from_secs(secs) {
                timed_out = true;
                session.cancel();
                break;
            }
        }
        let wait = Duration::from_millis(100);
        match session.recv_timeout(wait) {
            Ok(event) => {
                if args.format == OutputFormat::Jsonl {
                    emit_jsonl(event_to_json(&event));
                }
                match event {
                    AgentEvent::TextDelta { .. } | AgentEvent::ThinkingDelta { .. } | AgentEvent::ToolCallArgsDelta { .. } => {
                        if args.format == OutputFormat::Text && args.verbose {
                            if let AgentEvent::ThinkingDelta { text, .. } = &event {
                                let _ = text;
                            }
                        }
                    }
                    AgentEvent::ToolCallStarted { name, scope, .. } => {
                        if args.format == OutputFormat::Text && args.verbose {
                            eprintln!("[tool] {name} {}{}", if scope.is_empty() { "" } else { "·" }, scope);
                        }
                    }
                    AgentEvent::ToolCallReady { .. } => {}
                    AgentEvent::ToolResult { name, output, is_error, .. } => {
                        if args.format == OutputFormat::Text && args.verbose {
                            eprintln!(
                                "[tool result] {name}: {}",
                                if is_error {
                                    format!("error: {}", snippet(&output, 160))
                                } else {
                                    format!("ok ({})", snippet(&output, 120))
                                }
                            );
                        }
                    }
                    AgentEvent::ApprovalRequest { id, tool, summary, detail, scope } => {
                        if args.format == OutputFormat::Text {
                            eprintln!("[approval] {tool}{}: {summary}", if scope.is_empty() { String::new() } else { format!(" · {scope}") });
                        }
                        if interactive {
                            eprintln!("{detail}");
                            eprint!("Allow once [y], allow for session [s], deny [n]? ");
                            let _ = std::io::stderr().flush();
                            let answer = read_tty_line().unwrap_or_default().to_ascii_lowercase();
                            let decision = match answer.as_str() {
                                "y" | "yes" => ApprovalDecision::AllowOnce,
                                "s" | "session" => ApprovalDecision::AllowSession,
                                _ => ApprovalDecision::Deny,
                            };
                            session.respond_approval(&id, decision);
                        } else {
                            eprintln!(
                                "[approval denied: non-interactive; pass --allow to allow all tool calls]"
                            );
                            session.respond_approval(&id, ApprovalDecision::Deny);
                        }
                    }
                    AgentEvent::Question { id, prompt, options, .. } => {
                        if args.format == OutputFormat::Text {
                            eprintln!("[question] {prompt}");
                            if !options.is_empty() {
                                eprintln!("suggested: {}", options.join(", "));
                            }
                        }
                        if interactive {
                            eprint!("Answer: ");
                            let _ = std::io::stderr().flush();
                            let answer = read_tty_line().unwrap_or_default();
                            session.respond_question(&id, answer);
                        } else {
                            session.respond_question(&id, "No user is available (non-interactive rigon).");
                        }
                    }
                    AgentEvent::TurnDone { text, cancelled: c } => {
                        final_text = text;
                        cancelled = c;
                        done = true;
                        break;
                    }
                    AgentEvent::Error { message } => {
                        errors.push(message.clone());
                        if args.format == OutputFormat::Text {
                            eprintln!("rigon: {message}");
                        }
                    }
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                if !done {
                    errors.push("agent worker closed unexpectedly".to_string());
                }
                break;
            }
        }
    }

    if timed_out && args.format == OutputFormat::Jsonl {
        emit_jsonl(serde_json::json!({"type": "error", "message": "timeout"}));
        emit_jsonl(serde_json::json!({"type": "done", "text": final_text, "cancelled": true}));
    }

    let ok = done && errors.is_empty() && !cancelled && !timed_out;
    let error_text = if errors.is_empty() { None } else { Some(errors.join("; ")) };

    // Persist session if requested (or resume was requested).
    let session_id = if let Some(existing) = existing_session {
        if done {
            if let Some(history) = session.history_json() {
                let mut file = existing;
                file.updated_at = session::now_secs();
                file.history = Some(history);
                file.terminal_enabled = args.tools.iter().any(|t| t == "terminal");
                file.approval_mode = if args.allow { "allow".into() } else { "ask always".into() };
                file.bubbles.push(cli_entry("user", &prompt));
                if !final_text.is_empty() {
                    file.bubbles.push(cli_entry("assistant", &final_text));
                }
                if file.title.trim().is_empty() {
                    file.title = session::title_from_prompt(&prompt);
                }
                let id = file.id.clone();
                if let Err(e) = session::save_session(&sessions_dir, &file) {
                    eprintln!("rigon: warning: cannot save session '{id}': {e}");
                }
                Some(id)
            } else {
                Some(file_id_from_existing(&args, &sessions_dir))
            }
        } else {
            args.session.clone()
        }
    } else if args.save && done {
        let now = session::now_secs();
        let id = session::new_session_id(&sessions_dir);
        let mut bubbles = vec![cli_entry("user", &prompt)];
        if !final_text.is_empty() {
            bubbles.push(cli_entry("assistant", &final_text));
        }
        let file = AgentSessionFile {
            schema_version: llamanager_agent::AGENT_SESSION_SCHEMA_VERSION,
            id: id.clone(),
            title: session::title_from_prompt(&prompt),
            created_at: now,
            updated_at: now,
            profile_id: profile.id.clone(),
            profile_name: profile.name.clone(),
            adapter_id: adapter.id().to_string(),
            model: llamanager_bridge::model_alias_for_profile(profile, adapter).unwrap_or_default(),
            system_prompt: llamanager_agent::DEFAULT_SYSTEM_PROMPT.to_string(),
            terminal_enabled: args.tools.iter().any(|t| t == "terminal"),
            approval_mode: if args.allow { "allow".into() } else { "ask always".into() },
            history: session.history_json(),
            bubbles,
        };
        if let Err(e) = session::save_session(&sessions_dir, &file) {
            eprintln!("rigon: warning: cannot save session: {e}");
        }
        Some(id)
    } else {
        None
    };

    match args.format {
        OutputFormat::Text => {
            if !final_text.is_empty() {
                println!("{final_text}");
            }
            if timed_out {
                eprintln!("rigon: task timed out after {}s", args.timeout.unwrap_or(0));
            } else if cancelled {
                eprintln!("rigon: task cancelled");
            }
        }
        OutputFormat::Json => {
            let value = serde_json::json!({
                "ok": ok,
                "text": final_text,
                "error": if timed_out { Some("timeout".to_string()) } else if cancelled { Some("cancelled".to_string()) } else { error_text.clone() },
                "session_id": session_id,
            });
            println!("{}", value);
        }
        OutputFormat::Jsonl => {}
    }

    if timed_out {
        Ok(EXIT_TIMEOUT)
    } else if !errors.is_empty() || (done && cancelled) {
        Ok(EXIT_AGENT)
    } else if !ok {
        Ok(EXIT_AGENT)
    } else {
        Ok(EXIT_OK)
    }
}

fn file_id_from_existing(args: &Args, _sessions_dir: &Path) -> String {
    args.session.clone().unwrap_or_default()
}

fn cli_entry(kind: &str, text: &str) -> AgentTranscriptEntry {
    AgentTranscriptEntry {
        id: String::new(),
        kind: kind.to_string(),
        title: String::new(),
        text: text.to_string(),
        detail: String::new(),
        summary: String::new(),
        state: "done".to_string(),
        thinking: String::new(),
        thinking_label: String::new(),
        scope: String::new(),
    }
}

fn snippet(text: &str, max: usize) -> String {
    let single: String = text.chars().map(|c| if c == '\n' { ' ' } else { c }).collect();
    if single.chars().count() <= max {
        single
    } else {
        let mut out: String = single.chars().take(max).collect();
        out.push('…');
        out
    }
}
