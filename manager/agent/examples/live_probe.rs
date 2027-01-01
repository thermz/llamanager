//! Manual live probe for the Rig agent harness (D9 checklist).
//!
//! Usage:
//!   cargo run -p llamanager-agent --example live_probe -- <host> <port> <workspace> [model] [prompt]
//!
//! Runs one read-only turn (no approvals needed) and prints the event stream. This is a dev
//! tool for the manual runtime matrix in docs/RIG-TOOL-CALLING-MATRIX.md.

use std::path::PathBuf;
use std::time::Duration;

use llamanager_agent::{AgentConfig, AgentEvent, AgentSession, ApprovalDecision, RuntimeDialect};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let host = args.first().cloned().unwrap_or_else(|| "127.0.0.1".into());
    let port: u16 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(8080);
    let workspace = PathBuf::from(args.get(2).cloned().unwrap_or_else(|| ".".into()));
    // Optional model alias: pass "-" to resolve the first /v1/models id.
    let model = match args.get(3).map(String::as_str) {
        None | Some("-") => None,
        Some(m) => Some(m.to_string()),
    };
    let prompt = args.get(4).cloned().unwrap_or_else(|| {
        "List the files in the workspace root with list_dir, then read the first markdown or text file you find with read_file and summarize it in one sentence.".into()
    });
    let adapter = std::env::var("RIG_PROBE_ADAPTER").unwrap_or_default();
    let config = AgentConfig {
        host,
        port,
        model,
        dialect: if adapter == "llama.cpp" { RuntimeDialect::LlamaCpp } else { RuntimeDialect::OpenAiCompatible },
        presets_dir: workspace.join("agents"),
        workspace: workspace.clone(),
        system_prompt: llamanager_agent::DEFAULT_SYSTEM_PROMPT.into(),
        max_turns: 10,
        max_tokens: None,
        max_depth: 1,
        terminal_enabled: false,
        approval_mode: llamanager_agent::ApprovalMode::AskAlways,
        enabled_tools: None,
    };
    let session = match AgentSession::spawn(config) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("spawn failed: {e}");
            std::process::exit(1);
        }
    };
    session.send(prompt).unwrap();
    loop {
        match session.recv_timeout(Duration::from_secs(180)) {
            Ok(AgentEvent::TextDelta { text, scope: _ }) => print!("{text}"),
            Ok(AgentEvent::ThinkingDelta { text, scope }) => eprintln!("[thinking {scope}] {text}"),
            Ok(AgentEvent::ToolCallStarted { name, scope, .. }) => println!("\n[tool start {scope}] {name}"),
            Ok(AgentEvent::ToolCallReady { name, arguments, scope, .. }) => println!("\n[tool args {scope}] {name}: {arguments}"),
            Ok(AgentEvent::ToolResult { name, output, is_error, scope, .. }) => println!("\n[tool result {scope}] {name} error={is_error}: {}", output.chars().take(400).collect::<String>()),
            Ok(AgentEvent::ApprovalRequest { id, tool, summary, .. }) => {
                eprintln!("\n[approval requested for {tool}: {summary}] approving once for probe");
                session.respond_approval(&id, ApprovalDecision::AllowOnce);
            }
            Ok(AgentEvent::Question { id, prompt, .. }) => {
                eprintln!("\n[question] {prompt}");
                session.respond_question(&id, "proceed");
            }
            Ok(AgentEvent::TurnDone { text, cancelled }) => {
                println!("\n[done cancelled={cancelled}] final={text}");
                break;
            }
            Ok(AgentEvent::Error { message }) => eprintln!("\n[error] {message}"),
            Ok(_) => {}
            Err(e) => {
                eprintln!("\n[no event] {e}");
                break;
            }
        }
    }
}
