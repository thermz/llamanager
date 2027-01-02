//! Rig-powered agentic engine and agent session domain (D5–D8 / PLAN-RIGON P1).
//!
//! This crate owns the agentic loop, tools, approval policy, sub-agents, events, model
//! resolution and the session domain (schema + file store). It is UI-free and does not
//! depend on llamanager-core: callers hand it an explicit [`AgentConfig`] and a session
//! directory. [`AgentSession::spawn`] starts a worker thread with a tokio current-thread
//! runtime; consumers drain [`AgentEvent`] from a standard channel (sync or async).

mod tools;
pub mod session;

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use tools::{PolicyState, ToolRuntime};

use futures::StreamExt;
use rig::agent::{AgentBuilder, MultiTurnStreamItem};
use rig::conversation::{Conversation, TurnEnd};
use rig::completion::message::{AssistantContent, ToolResultContent};
use rig::operation::Completion;
use rig::providers::openai::{OpenAIConfig, wire::LLAMACPP};
use rig::streaming::{Item, PartKind, StreamEvent};
use rig::DynModel;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc as tokio_mpsc;
use tokio::sync::oneshot;

pub use rig::conversation::Conversation as AgentConversation;
pub use session::{
    AgentSessionFile, AgentSessionSummary, AgentTranscriptEntry, AGENT_SESSION_SCHEMA_VERSION,
};
pub use tools::{ApprovalDecision, ApprovalMode, SubagentPreset};

/// Requested output-token budget for an agent completion (single model turn). Chat profiles
/// often cap `max_tokens` at 4096 for short replies; that is too small for a single large
/// `write_file` tool call (for example generating a full HTML page), so the agent requests
/// its own larger budget per request (the server still clamps to the model context).
pub(crate) const AGENT_MAX_TOKENS: u64 = 32_768;

/// Default system prompt used by the desktop app and the CLI when none is supplied.
pub const DEFAULT_SYSTEM_PROMPT: &str = "You are a helpful agentic assistant working inside the user's local workspace. Use the provided tools to inspect files when needed, and answer concisely. All tool paths are confined to the workspace.";

/// Which OpenAI-compatible dialect to use for the running profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RuntimeDialect {
    /// llama.cpp `llama-server` (Rig's dedicated dialect).
    LlamaCpp,
    /// Generic OpenAI-compatible server (Fermion, MLX-VLM, others).
    OpenAiCompatible,
}

impl RuntimeDialect {
    /// Picks the dialect from a backend adapter id.
    pub fn for_adapter_id(id: &str) -> Self {
        if id == "llama.cpp" { Self::LlamaCpp } else { Self::OpenAiCompatible }
    }
}

/// Everything a session needs to talk to a running profile.
#[derive(Debug, Clone)]
pub struct AgentConfig {
    pub host: String,
    pub port: u16,
    /// Profile alias / `served_model_name`; `None` resolves the first `/v1/models` id.
    pub model: Option<String>,
    pub dialect: RuntimeDialect,
    /// Workspace root the tools are confined to.
    pub workspace: PathBuf,
    pub system_prompt: String,
    pub max_turns: usize,
    /// Output-token budget per model call; `None` uses the agent default (32 768).
    pub max_tokens: Option<u64>,
    /// Maximum sub-agent nesting depth; `0` disables the `task` tool.
    pub max_depth: usize,
    /// Whether the opt-in `terminal` tool is offered.
    pub terminal_enabled: bool,
    /// Initial approval policy for the session.
    pub approval_mode: ApprovalMode,
    /// Optional tool allowlist; `None` offers every enabled tool (app default).
    pub enabled_tools: Option<Vec<String>>,
    /// Directory holding optional sub-agent preset JSON files.
    pub presets_dir: PathBuf,
}

/// Events emitted by a running agent session.
#[derive(Debug, Clone, PartialEq)]
pub enum AgentEvent {
    TextDelta { text: String, scope: String },
    ThinkingDelta { text: String, scope: String },
    ToolCallStarted { id: String, name: String, scope: String },
    ToolCallArgsDelta { id: String, delta: String, scope: String },
    ToolCallReady { id: String, call_id: String, name: String, arguments: String, scope: String },
    ToolResult { call_id: String, name: String, output: String, is_error: bool, scope: String },
    /// The agent asks the user to approve a side-effecting tool call.
    ApprovalRequest { id: String, tool: String, summary: String, detail: String, scope: String },
    /// The agent asks the user a structured question.
    Question { id: String, prompt: String, options: Vec<String>, scope: String },
    /// End of one top-level user turn.
    TurnDone { text: String, cancelled: bool },
    /// Terminal error for the session / current turn.
    Error { message: String },
}

/// Errors returned synchronously by [`AgentSession::spawn`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentError {
    Workspace(String),
    Worker(String),
    Closed,
}

impl std::fmt::Display for AgentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Workspace(m) => write!(f, "workspace error: {m}"),
            Self::Worker(m) => write!(f, "worker error: {m}"),
            Self::Closed => write!(f, "agent session is closed"),
        }
    }
}

impl std::error::Error for AgentError {}

enum Command {
    Prompt(String),
    Shutdown,
}

/// Shared handles used by tool closures and the session API.
struct SessionShared {
    policy: Arc<Mutex<PolicyState>>,
    pending_approvals: Arc<Mutex<HashMap<String, oneshot::Sender<ApprovalDecision>>>>,
    pending_questions: Arc<Mutex<HashMap<String, oneshot::Sender<String>>>>,
    conversation: Arc<Mutex<Conversation>>,
}

/// Handle to a running agent session. Dropping it cancels the current turn and closes the
/// worker.
pub struct AgentSession {
    commands: tokio_mpsc::UnboundedSender<Command>,
    events: Receiver<AgentEvent>,
    cancel: Arc<AtomicBool>,
    shared: Arc<SessionShared>,
}

impl AgentSession {
    /// Starts the worker thread. The model name is resolved lazily on the first prompt.
    pub fn spawn(config: AgentConfig) -> Result<Self, AgentError> {
        Self::spawn_with_conversation(config, None)
    }

    /// Starts the worker thread from a persisted Rig [`Conversation`] (D8).
    pub fn spawn_with_conversation(
        config: AgentConfig,
        conversation: Option<Conversation>,
    ) -> Result<Self, AgentError> {
        let workspace = config
            .workspace
            .canonicalize()
            .map_err(|e| AgentError::Workspace(format!("{}: {e}", config.workspace.display())))?;
        if !workspace.is_dir() {
            return Err(AgentError::Workspace(format!("{} is not a directory", workspace.display())));
        }
        let mut config = config;
        config.workspace = workspace;

        let conversation = Arc::new(Mutex::new(conversation.unwrap_or_default()));
        let policy = Arc::new(Mutex::new(PolicyState {
            terminal_enabled: config.terminal_enabled,
            approval_mode: config.approval_mode,
            session_allowed: std::collections::HashSet::new(),
        }));
        let pending_approvals = Arc::new(Mutex::new(HashMap::new()));
        let pending_questions = Arc::new(Mutex::new(HashMap::new()));
        let shared = Arc::new(SessionShared {
            policy: policy.clone(),
            pending_approvals: pending_approvals.clone(),
            pending_questions: pending_questions.clone(),
            conversation: conversation.clone(),
        });

        let (cmd_tx, mut cmd_rx) = tokio_mpsc::unbounded_channel::<Command>();
        let (evt_tx, evt_rx) = mpsc::channel::<AgentEvent>();
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = cancel.clone();
        let counter = Arc::new(AtomicU64::new(0));

        let shared_worker = shared.clone();
        thread::Builder::new()
            .name("llamanager-agent".into())
            .spawn(move || {
                let shared = shared_worker;
                let runtime = match tokio::runtime::Builder::new_current_thread().enable_all().build() {
                    Ok(rt) => rt,
                    Err(e) => {
                        let _ = evt_tx.send(AgentEvent::Error { message: format!("cannot start async runtime: {e}") });
                        return;
                    }
                };
                runtime.block_on(async move {
                    let mut resolved_model: Option<String> = None;
                    while let Some(cmd) = cmd_rx.recv().await {
                        match cmd {
                            Command::Shutdown => break,
                            Command::Prompt(prompt) => {
                                cancel_worker.store(false, Ordering::SeqCst);
                                let model = match resolved_model.clone() {
                                    Some(m) => m,
                                    None => {
                                        let host = config.host.clone();
                                        let port = config.port;
                                        let alias = config.model.clone();
                                        match tokio::task::spawn_blocking(move || {
                                            resolve_model(&host, port, alias.as_deref())
                                        })
                                        .await
                                        {
                                            Ok(Ok(m)) => {
                                                resolved_model = Some(m.clone());
                                                m
                                            }
                                            Ok(Err(e)) => {
                                                let _ = evt_tx.send(AgentEvent::Error { message: format!("cannot resolve model: {e}") });
                                                let _ = evt_tx.send(AgentEvent::TurnDone { text: String::new(), cancelled: false });
                                                continue;
                                            }
                                            Err(e) => {
                                                let _ = evt_tx.send(AgentEvent::Error { message: format!("model resolution task failed: {e}") });
                                                let _ = evt_tx.send(AgentEvent::TurnDone { text: String::new(), cancelled: false });
                                                continue;
                                            }
                                        }
                                    }
                                };
                                run_turn(
                                    &config,
                                    &model,
                                    &prompt,
                                    &shared,
                                    &counter,
                                    &evt_tx,
                                    &cancel_worker,
                                )
                                .await;
                            }
                        }
                    }
                    // Wake any tool waiting for a UI response so the worker can exit.
                    shared.pending_approvals.lock().unwrap().clear();
                    shared.pending_questions.lock().unwrap().clear();
                    drop(evt_tx);
                });
            })
            .map_err(|e| AgentError::Worker(e.to_string()))?;

        Ok(Self { commands: cmd_tx, events: evt_rx, cancel, shared })
    }

    /// Queues a user prompt.
    pub fn send(&self, prompt: impl Into<String>) -> Result<(), AgentError> {
        self.cancel.store(false, Ordering::SeqCst);
        self.commands.send(Command::Prompt(prompt.into())).map_err(|_| AgentError::Closed)
    }

    /// Requests cancellation of the current turn.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    /// Non-blocking drain used by the UI timer.
    pub fn try_recv(&self) -> Result<AgentEvent, TryRecvError> {
        self.events.try_recv()
    }

    /// Blocking receive with timeout (tests and headless usage).
    pub fn recv_timeout(&self, timeout: Duration) -> Result<AgentEvent, mpsc::RecvTimeoutError> {
        self.events.recv_timeout(timeout)
    }

    /// Answers a pending [`AgentEvent::ApprovalRequest`]. Returns false if no such request is
    /// pending (already answered, cancelled or unknown).
    pub fn respond_approval(&self, id: &str, decision: ApprovalDecision) -> bool {
        if let Some(tx) = self.shared.pending_approvals.lock().unwrap().remove(id) {
            tx.send(decision).is_ok()
        } else {
            false
        }
    }

    /// Answers a pending [`AgentEvent::Question`]. Returns false if no such question is
    /// pending.
    pub fn respond_question(&self, id: &str, answer: impl Into<String>) -> bool {
        if let Some(tx) = self.shared.pending_questions.lock().unwrap().remove(id) {
            tx.send(answer.into()).is_ok()
        } else {
            false
        }
    }

    pub fn set_terminal_enabled(&self, enabled: bool) {
        self.shared.policy.lock().unwrap().terminal_enabled = enabled;
    }

    pub fn terminal_enabled(&self) -> bool {
        self.shared.policy.lock().unwrap().terminal_enabled
    }

    pub fn set_approval_mode(&self, mode: ApprovalMode) {
        self.shared.policy.lock().unwrap().approval_mode = mode;
        self.shared.policy.lock().unwrap().session_allowed.clear();
    }

    pub fn approval_mode(&self) -> ApprovalMode {
        self.shared.policy.lock().unwrap().approval_mode
    }

    /// Canonical Rig conversation for persistence/resume (D8).
    pub fn conversation(&self) -> Conversation {
        self.shared.conversation.lock().unwrap().clone()
    }
}

impl Drop for AgentSession {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::SeqCst);
        let _ = self.commands.send(Command::Shutdown);
    }
}


/// Resolves the `model` field of an agent request: the profile alias when present,
/// otherwise the first model id from `GET /v1/models` (same contract as the desktop Chat).
pub(crate) fn resolve_model(host: &str, port: u16, alias: Option<&str>) -> Result<String, String> {
    if let Some(alias) = alias.map(str::trim).filter(|a| !a.is_empty()) {
        return Ok(alias.to_string());
    }
    let target = if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    };
    let addr = target
        .to_socket_addrs()
        .map_err(|e| format!("cannot resolve {target}: {e}"))?
        .next()
        .ok_or_else(|| format!("cannot resolve {target}"))?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(5))
        .map_err(|e| format!("cannot connect to {target}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let request = format!(
        "GET /v1/models HTTP/1.1\r\nHost: {target}\r\nUser-Agent: llamanager-agent\r\nAccept: application/json\r\nConnection: close\r\n\r\n"
    );
    stream
        .write_all(request.as_bytes())
        .map_err(|e| format!("cannot send /v1/models request: {e}"))?;
    let mut bytes = Vec::new();
    stream
        .read_to_end(&mut bytes)
        .map_err(|e| format!("cannot read /v1/models response: {e}"))?;
    let text = String::from_utf8_lossy(&bytes);
    let body = text.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or(&text);
    // Handle chunked transfer encoding if present: strip chunk size lines.
    let decoded = if text.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        decode_chunked(body)
    } else {
        body.to_string()
    };
    first_model_id(&decoded).ok_or_else(|| "GET /v1/models returned no model id".to_string())
}

fn decode_chunked(body: &str) -> String {
    let mut out = String::new();
    let mut rest = body;
    while let Some((size_line, after)) = rest.split_once("\r\n") {
        let Ok(size) = usize::from_str_radix(size_line.trim(), 16) else { break };
        if size == 0 {
            break;
        }
        if after.len() < size {
            out.push_str(after);
            break;
        }
        out.push_str(&after[..size]);
        rest = after[size..].strip_prefix("\r\n").unwrap_or(&after[size..]);
    }
    out
}

fn first_model_id(json_text: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(json_text.trim()).ok()?;
    if let Some(items) = value.get("data").and_then(|v| v.as_array()) {
        for item in items {
            if let Some(id) = item.get("id").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) {
                return Some(id.to_string());
            }
        }
    }
    if let Some(items) = value.get("models").and_then(|v| v.as_array()) {
        for item in items {
            for key in ["name", "model", "id"] {
                if let Some(id) = item.get(key).and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) {
                    return Some(id.to_string());
                }
            }
        }
    }
    None
}

pub(crate) fn build_model_for(
    host: &str,
    port: u16,
    dialect: RuntimeDialect,
    model: &str,
) -> DynModel<Completion> {
    let base_url = if host.contains(':') && !host.starts_with('[') {
        format!("http://[{}]:{}/v1", host, port)
    } else {
        format!("http://{}:{}/v1", host, port)
    };
    let client = match dialect {
        RuntimeDialect::LlamaCpp => OpenAIConfig::with_key(&LLAMACPP, "local")
            .with_base_url(base_url)
            .client(),
        RuntimeDialect::OpenAiCompatible => OpenAIConfig::new("local")
            .with_base_url(base_url)
            .client(),
    };
    client.chat(model).erase()
}

fn build_model(config: &AgentConfig, model: &str) -> DynModel<Completion> {
    build_model_for(&config.host, config.port, config.dialect, model)
}

async fn run_turn(
    config: &AgentConfig,
    model: &str,
    prompt: &str,
    shared: &Arc<SessionShared>,
    counter: &Arc<AtomicU64>,
    events: &Sender<AgentEvent>,
    cancel: &Arc<AtomicBool>,
) {
    let mut conversation = shared.conversation.lock().unwrap().clone();
    // Recorded on the clone: a failed or cancelled turn commits nothing.
    conversation.open_turn();
    shared.pending_approvals.lock().unwrap().clear();
    shared.pending_questions.lock().unwrap().clear();

    let runtime = ToolRuntime {
        workspace: config.workspace.clone(),
        policy: shared.policy.clone(),
        pending_approvals: shared.pending_approvals.clone(),
        pending_questions: shared.pending_questions.clone(),
        events: events.clone(),
        counter: counter.clone(),
        scope: String::new(),
        host: config.host.clone(),
        port: config.port,
        dialect: config.dialect,
        model: model.to_string(),
        parent_prompt: config.system_prompt.clone(),
        max_depth: config.max_depth,
        depth: 0,
        max_tokens: config.max_tokens.unwrap_or(AGENT_MAX_TOKENS).max(1),
        presets_dir: config.presets_dir.clone(),
    };
    let tools = match tools::build_tools(runtime, config.enabled_tools.as_deref()) {
        Ok(t) => t,
        Err(e) => {
            let _ = events.send(AgentEvent::Error { message: format!("cannot build tools: {e}") });
            let _ = events.send(AgentEvent::TurnDone { text: String::new(), cancelled: false });
            return;
        }
    };
    let model = build_model(config, model);
    let mut builder = AgentBuilder::new(model)
        .preamble(config.system_prompt.clone())
        .max_tokens(config.max_tokens.unwrap_or(AGENT_MAX_TOKENS).max(1))
        .dynamic_tools(tools);
    if config.max_turns > 0 {
        builder = builder.default_max_turns(config.max_turns);
    }
    let agent = builder.build();

    let runner = agent.prompt(prompt.to_string());
    let history: Vec<rig::completion::Message> = conversation
        .messages()
        .iter()
        .map(|message| (**message).clone())
        .collect();
    let runner = if history.is_empty() { runner } else { runner.history(history) };
    let mut stream = runner.stream();
    let mut tick = tokio::time::interval(Duration::from_millis(50));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let mut final_text = String::new();
    let mut cancelled = false;
    let mut truncated = false;
    let mut new_messages: Option<Vec<rig::completion::Message>> = None;

    loop {
        tokio::select! {
            _ = tick.tick() => {
                if cancel.load(Ordering::SeqCst) {
                    cancelled = true;
                    break;
                }
            }
            item = stream.next() => {
                let Some(item) = item else { break };
                match item {
                    Ok(MultiTurnStreamItem::StreamAssistantItem(Item::Event(event))) => {
                        match event {
                            StreamEvent::Text { text, .. } => {
                                final_text.push_str(&text);
                                let _ = events.send(AgentEvent::TextDelta { text, scope: String::new() });
                            }
                            StreamEvent::Reasoning { text, .. } => {
                                let _ = events.send(AgentEvent::ThinkingDelta { text, scope: String::new() });
                            }
                            StreamEvent::Start { part, kind, name } if kind == PartKind::ToolCall => {
                                let _ = events.send(AgentEvent::ToolCallStarted {
                                    id: format!("part-{}", part.index()),
                                    name: name.map(|n| n.to_string()).unwrap_or_default(),
                                    scope: String::new(),
                                });
                            }
                            StreamEvent::Arguments { part, json } => {
                                let _ = events.send(AgentEvent::ToolCallArgsDelta {
                                    id: format!("part-{}", part.index()),
                                    delta: json,
                                    scope: String::new(),
                                });
                            }
                            StreamEvent::End { part, content, .. } => {
                                if let AssistantContent::ToolCall(call) = content {
                                    let args = if let Some(invalid) = &call.function.invalid_arguments {
                                        invalid.clone()
                                    } else {
                                        serde_json::Value::Object(call.function.arguments.clone()).to_string()
                                    };
                                    let _ = events.send(AgentEvent::ToolCallReady {
                                        id: format!("part-{}", part.index()),
                                        call_id: call.id.wire().to_string(),
                                        name: call.function.name.to_string(),
                                        arguments: args,
                                        scope: String::new(),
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
                        let _ = events.send(AgentEvent::ToolResult {
                            call_id: tool_result.call.wire().to_string(),
                            name: tool_result.name.to_string(),
                            output,
                            is_error: tool_result.is_error,
                            scope: String::new(),
                        });
                    }
                    Ok(MultiTurnStreamItem::CompletionCall(call)) => {
                        if matches!(call.finish_reason, Some(rig::completion::FinishReason::Length)) {
                            truncated = true;
                        }
                    }
                    Ok(MultiTurnStreamItem::FinalResponse(response)) => {
                        final_text = response.output().to_string();
                        new_messages = Some(response.messages.clone());
                    }
                    Ok(_) => {}
                    Err(e) => {
                        let _ = events.send(AgentEvent::Error { message: e.to_string() });
                        break;
                    }
                }
            }
        }
    }

    if let Some(messages) = new_messages {
        conversation.extend(messages);
        let answer = conversation.entries().next_back().map(|entry| entry.id);
        conversation.end_turn(TurnEnd::Answered { answer });
        *shared.conversation.lock().unwrap() = conversation;
    }
    shared.pending_approvals.lock().unwrap().clear();
    shared.pending_questions.lock().unwrap().clear();
    if truncated && !cancelled {
        let _ = events.send(AgentEvent::Error {
            message: "The model response hit its output/context limit and was truncated. Ask it to continue or split the work into smaller steps.".to_string(),
        });
    }
    let _ = events.send(AgentEvent::TurnDone { text: final_text, cancelled });
}

#[cfg(test)]
mod tests;
