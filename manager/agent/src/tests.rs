use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use crate::ApprovalDecision;
use super::*;

fn read_request(stream: &mut TcpStream) -> String {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let mut header_end = None;
    let mut expected = 0usize;
    loop {
        let n = stream.read(&mut tmp).unwrap_or(0);
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if header_end.is_none() {
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = Some(pos + 4);
                let head = String::from_utf8_lossy(&buf[..pos]);
                for line in head.lines() {
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        expected = v.trim().parse().unwrap_or(0);
                    }
                }
            }
        }
        if let Some(h) = header_end {
            if buf.len() >= h + expected {
                break;
            }
        }
    }
    String::from_utf8_lossy(&buf).into_owned()
}

fn sse_chunk(value: serde_json::Value) -> String {
    format!("data: {value}\n\n")
}

fn text_chunks(text: &str) -> Vec<String> {
    vec![
        sse_chunk(serde_json::json!({
            "id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": "test-model",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": null}]
        })),
        sse_chunk(serde_json::json!({
            "id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": "test-model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
        })),
        "data: [DONE]\n\n".to_string(),
    ]
}

fn tool_call_chunks_for(id: &str, name: &str, args: &str) -> Vec<String> {
    let split = args.len() / 2;
    let (a, b) = args.split_at(split);
    vec![
        sse_chunk(serde_json::json!({
            "id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": "test-model",
            "choices": [{"index": 0, "delta": {
                "role": "assistant", "content": null,
                "tool_calls": [{"index": 0, "id": id, "type": "function", "function": {"name": name, "arguments": a}}]
            }, "finish_reason": null}]
        })),
        sse_chunk(serde_json::json!({
            "id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": "test-model",
            "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": b}}]}, "finish_reason": null}]
        })),
        sse_chunk(serde_json::json!({
            "id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": "test-model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]
        })),
        "data: [DONE]\n\n".to_string(),
    ]
}

fn tool_call_chunks() -> Vec<String> {
    tool_call_chunks_for("call_1", "read_file", "{\"path\":\"notes.txt\"}")
}

fn spawn_fake_server(responses: Vec<Vec<String>>) -> (u16, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let requests_thread = requests.clone();
    thread::spawn(move || {
        for response in responses {
            let Ok((mut stream, _)) = listener.accept() else { return };
            let req = read_request(&mut stream);
            requests_thread.lock().unwrap().push(req);
            let body = response.concat();
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(body.as_bytes());
            let _ = stream.flush();
        }
    });
    (port, requests)
}

fn collect_until_done(session: &AgentSession) -> Vec<AgentEvent> {
    let mut out = Vec::new();
    for _ in 0..300 {
        match session.recv_timeout(Duration::from_secs(10)) {
            Ok(ev @ AgentEvent::TurnDone { .. }) => {
                out.push(ev);
                break;
            }
            Ok(ev) => out.push(ev),
            Err(e) => panic!("no event: {e}; got {out:?}"),
        }
    }
    out
}

fn test_config(port: u16, workspace: PathBuf) -> AgentConfig {
    AgentConfig {
        host: "127.0.0.1".into(),
        port,
        model: Some("test-model".into()),
        dialect: RuntimeDialect::OpenAiCompatible,
        presets_dir: workspace.join("agents"),
        workspace: workspace.clone(),
        system_prompt: "You are a test agent.".into(),
        max_turns: 6,
        max_tokens: None,
        max_depth: 1,
        terminal_enabled: false,
        approval_mode: ApprovalMode::Conservative,
        enabled_tools: None,
    }
}

#[test]
fn streams_text_and_finishes() {
    let dir = tempfile::tempdir().unwrap();
    let (port, _reqs) = spawn_fake_server(vec![text_chunks("Hello world")]);
    let session = AgentSession::spawn(test_config(port, dir.path().to_path_buf())).unwrap();
    session.send("hi").unwrap();
    let events = collect_until_done(&session);
    assert!(events.iter().any(|e| matches!(e, AgentEvent::TextDelta { text, .. } if text.contains("Hello"))), "{events:?}");
    assert!(events.iter().any(|e| matches!(e, AgentEvent::TurnDone { .. })), "{events:?}");
}

#[test]
fn tool_call_reads_workspace_file() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("notes.txt"), "the secret note is 42\n").unwrap();
    let (port, reqs) = spawn_fake_server(vec![tool_call_chunks(), text_chunks("The note says 42.")]);
    let session = AgentSession::spawn(test_config(port, dir.path().to_path_buf())).unwrap();
    session.send("read notes").unwrap();
    let events = collect_until_done(&session);
    assert!(events.iter().any(|e| matches!(e, AgentEvent::ToolCallStarted { name, .. } if name == "read_file")), "{events:?}");
    assert!(events.iter().any(|e| matches!(e, AgentEvent::ToolResult { output, is_error, .. } if !*is_error && output.contains("secret note is 42"))), "{events:?}");
    assert!(events.iter().any(|e| matches!(e, AgentEvent::TextDelta { text, .. } if text.contains("The note says 42"))), "{events:?}");
    let requests = reqs.lock().unwrap();
    assert_eq!(requests.len(), 2);
    assert!(requests[0].contains("/chat/completions"), "{}", requests[0]);
    assert!(requests[0].contains("\"tools\""), "{}", requests[0]);
    assert!(requests[0].contains("\"max_tokens\":32768"), "agent must request a large output budget: {}", requests[0]);
    assert!(requests[0].contains("read_file"), "{}", requests[0]);
    assert!(!requests[0].contains("\"name\":\"terminal\""), "terminal must be off by default");
    assert!(requests[1].contains("\"role\":\"tool\""), "{}", requests[1]);
}

#[test]
fn cancel_stops_a_slow_turn() {
    let dir = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else { return };
        let _ = read_request(&mut stream);
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
        let _ = stream.write_all(head.as_bytes());
        let first = sse_chunk(serde_json::json!({
            "id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": "test-model",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "partial"}, "finish_reason": null}]
        }));
        let _ = stream.write_all(format!("{:x}\r\n{}\r\n", first.len(), first).as_bytes());
        let _ = stream.flush();
        thread::sleep(Duration::from_secs(5));
    });
    let session = AgentSession::spawn(test_config(port, dir.path().to_path_buf())).unwrap();
    session.send("hi").unwrap();
    let mut saw_delta = false;
    for _ in 0..100 {
        match session.recv_timeout(Duration::from_millis(200)) {
            Ok(AgentEvent::TextDelta { .. }) => {
                saw_delta = true;
                break;
            }
            Ok(_) => {}
            Err(_) => {}
        }
    }
    assert!(saw_delta);
    session.cancel();
    let events = collect_until_done(&session);
    assert!(events.iter().any(|e| matches!(e, AgentEvent::TurnDone { cancelled: true, .. })), "{events:?}");
}

#[test]
fn missing_workspace_is_an_error() {
    let cfg = AgentConfig {
        host: "127.0.0.1".into(),
        port: 1,
        model: Some("m".into()),
        dialect: RuntimeDialect::OpenAiCompatible,
        workspace: PathBuf::from("/definitely/not/here/llamanager-test"),
        system_prompt: String::new(),
        max_turns: 2,
        max_tokens: None,
        max_depth: 1,
        terminal_enabled: false,
        approval_mode: ApprovalMode::Conservative,
        enabled_tools: None,
        presets_dir: PathBuf::from("/definitely/not/here/agents"),
    };
    assert!(matches!(AgentSession::spawn(cfg), Err(AgentError::Workspace(_))));
}

fn run_with_interaction(session: &AgentSession, mut on_event: impl FnMut(&AgentSession, &AgentEvent)) -> Vec<AgentEvent> {
    let mut out = Vec::new();
    for _ in 0..300 {
        let ev = session.recv_timeout(Duration::from_secs(10)).expect("event");
        match &ev {
            AgentEvent::ApprovalRequest { .. } | AgentEvent::Question { .. } => on_event(session, &ev),
            _ => {}
        }
        let done = matches!(ev, AgentEvent::TurnDone { .. });
        out.push(ev);
        if done {
            break;
        }
    }
    out
}

#[test]
fn write_file_requires_approval_and_shows_diff() {
    let dir = tempfile::tempdir().unwrap();
    let (port, _reqs) = spawn_fake_server(vec![
        tool_call_chunks_for("call_w", "write_file", "{\"path\":\"out.txt\",\"content\":\"hello\\nworld\\n\"}"),
        text_chunks("written"),
    ]);
    let session = AgentSession::spawn(test_config(port, dir.path().to_path_buf())).unwrap();
    session.send("write").unwrap();
    let mut saw_diff = false;
    let events = run_with_interaction(&session, |session, ev| {
        if let AgentEvent::ApprovalRequest { id, tool, detail, .. } = ev {
            assert_eq!(tool, "write_file");
            saw_diff = detail.contains("+hello") && detail.contains("+world");
            assert!(session.respond_approval(id, ApprovalDecision::AllowOnce));
        }
    });
    assert!(saw_diff, "{events:?}");
    assert_eq!(fs::read_to_string(dir.path().join("out.txt")).unwrap(), "hello\nworld\n");
    assert!(events.iter().any(|e| matches!(e, AgentEvent::ToolResult { output, is_error, .. } if !*is_error && output.contains("Wrote"))), "{events:?}");
}

#[test]
fn deny_write_keeps_file_untouched_and_model_sees_reason() {
    let dir = tempfile::tempdir().unwrap();
    let (port, _reqs) = spawn_fake_server(vec![
        tool_call_chunks_for("call_w", "write_file", "{\"path\":\"out.txt\",\"content\":\"nope\"}"),
        text_chunks("ok, not written"),
    ]);
    let session = AgentSession::spawn(test_config(port, dir.path().to_path_buf())).unwrap();
    session.send("write").unwrap();
    let events = run_with_interaction(&session, |session, ev| {
        if let AgentEvent::ApprovalRequest { id, .. } = ev {
            assert!(session.respond_approval(id, ApprovalDecision::Deny));
        }
    });
    assert!(!dir.path().join("out.txt").exists());
    assert!(events.iter().any(|e| matches!(e, AgentEvent::ToolResult { output, .. } if output.contains("Permission denied"))), "{events:?}");
}

#[test]
fn edit_file_applies_unique_replacement_and_rejects_ambiguous() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("a.txt"), "one two one\n").unwrap();
    let (port, _reqs) = spawn_fake_server(vec![
        tool_call_chunks_for("call_e", "edit_file", "{\"path\":\"a.txt\",\"old_text\":\"one\",\"new_text\":\"ONE\"}"),
        text_chunks("ambiguous error handled"),
    ]);
    let session = AgentSession::spawn(test_config(port, dir.path().to_path_buf())).unwrap();
    session.send("edit").unwrap();
    let events = collect_until_done(&session);
    assert_eq!(fs::read_to_string(dir.path().join("a.txt")).unwrap(), "one two one\n");
    assert!(events.iter().any(|e| matches!(e, AgentEvent::ToolResult { output, is_error, .. } if *is_error && output.contains("occurs 2 times"))), "{events:?}");
}

#[test]
fn ask_user_suspends_turn_until_answer() {
    let dir = tempfile::tempdir().unwrap();
    let (port, _reqs) = spawn_fake_server(vec![
        tool_call_chunks_for("call_q", "ask_user", "{\"question\":\"Proceed?\",\"options\":[\"yes\",\"no\"]}"),
        text_chunks("done"),
    ]);
    let session = AgentSession::spawn(test_config(port, dir.path().to_path_buf())).unwrap();
    session.send("ask").unwrap();
    let mut asked = false;
    let events = run_with_interaction(&session, |session, ev| {
        if let AgentEvent::Question { id, prompt, options, .. } = ev {
            assert_eq!(prompt, "Proceed?");
            assert_eq!(options, &vec!["yes".to_string(), "no".to_string()]);
            asked = true;
            assert!(session.respond_question(id, "yes, go ahead"));
        }
    });
    assert!(asked);
    assert!(events.iter().any(|e| matches!(e, AgentEvent::ToolResult { output, .. } if output.contains("User answered: yes, go ahead"))), "{events:?}");
}

#[test]
fn terminal_is_opt_in_and_requires_approval() {
    let dir = tempfile::tempdir().unwrap();
    let (port, reqs) = spawn_fake_server(vec![
        tool_call_chunks_for("call_t", "terminal", "{\"command\":\"echo hello-terminal\"}"),
        text_chunks("ran"),
    ]);
    let session = AgentSession::spawn(test_config(port, dir.path().to_path_buf())).unwrap();
    session.set_terminal_enabled(true);
    session.send("run").unwrap();
    let mut approved = false;
    let events = run_with_interaction(&session, |session, ev| {
        if let AgentEvent::ApprovalRequest { id, tool, detail, .. } = ev {
            assert_eq!(tool, "terminal");
            assert!(detail.contains("echo hello-terminal"));
            approved = true;
            assert!(session.respond_approval(id, ApprovalDecision::AllowSession));
        }
    });
    assert!(approved);
    assert!(events.iter().any(|e| matches!(e, AgentEvent::ToolResult { output, .. } if output.contains("hello-terminal"))), "{events:?}");
    let requests = reqs.lock().unwrap();
    assert!(requests[0].contains("\"name\":\"terminal\""), "terminal must be offered when enabled");
}

#[test]
fn subagent_task_runs_with_isolated_context_and_nested_events() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("notes.txt"), "the answer is 42\n").unwrap();
    let (port, reqs) = spawn_fake_server(vec![
        tool_call_chunks_for("call_task", "task", "{\"prompt\":\"find the answer in notes.txt\"}"),
        tool_call_chunks_for("call_read", "read_file", "{\"path\":\"notes.txt\"}"),
        text_chunks("The sub-agent found 42."),
        text_chunks("Parent confirms 42."),
    ]);
    let session = AgentSession::spawn(test_config(port, dir.path().to_path_buf())).unwrap();
    session.send("delegate").unwrap();
    let events = collect_until_done(&session);
    assert!(events.iter().any(|e| matches!(e, AgentEvent::ToolResult { name, output, is_error, .. } if name == "read_file" && !*is_error && output.contains("answer is 42"))), "{events:?}");
    assert!(events.iter().any(|e| matches!(e, AgentEvent::ToolResult { name, output, is_error, .. } if name == "task" && !*is_error && output.contains("sub-agent found 42"))), "{events:?}");
    assert!(events.iter().any(|e| matches!(e, AgentEvent::TextDelta { text, scope, .. } if !scope.is_empty() && text.contains("sub-agent found"))), "{events:?}");
    let requests = reqs.lock().unwrap();
    assert_eq!(requests.len(), 4);
    assert!(requests[0].contains("\"name\":\"task\""), "parent must see task tool");
    assert!(!requests[1].contains("\"name\":\"task\""), "child at depth 1 must not see task tool");
}

#[test]
fn conversation_roundtrips_for_resume() {
    let dir = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let requests_thread = requests.clone();
    thread::spawn(move || {
        for response in [text_chunks("first answer"), text_chunks("second answer")] {
            let Ok((mut stream, _)) = listener.accept() else { return };
            let req = read_request(&mut stream);
            requests_thread.lock().unwrap().push(req);
            let body = response.concat();
            let head = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(body.as_bytes());
        }
    });
    let session = AgentSession::spawn(test_config(port, dir.path().to_path_buf())).unwrap();
    session.send("first").unwrap();
    let _ = collect_until_done(&session);
    let conversation = session.conversation();
    assert_eq!(conversation.messages().len(), 2, "one user/assistant turn");
    assert_eq!(conversation.turns().count(), 1, "turn record saved");
    drop(session);

    let session2 = AgentSession::spawn_with_conversation(
        test_config(port, dir.path().to_path_buf()),
        Some(conversation),
    )
    .unwrap();
    session2.send("second").unwrap();
    let events = collect_until_done(&session2);
    assert!(events.iter().any(|e| matches!(e, AgentEvent::TextDelta { text, .. } if text.contains("second answer"))), "{events:?}");
    let reqs = requests.lock().unwrap();
    assert!(reqs[1].contains("first answer"), "resumed turn must include prior history: {}", reqs[1]);
}
