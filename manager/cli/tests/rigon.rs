use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::Command;
use std::thread;
use std::time::Duration;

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

fn tool_call_chunks(name: &str, args: &str) -> Vec<String> {
    vec![
        sse_chunk(serde_json::json!({
            "id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": "test-model",
            "choices": [{"index": 0, "delta": {
                "role": "assistant", "content": null,
                "tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": name, "arguments": args}}]
            }, "finish_reason": null}]
        })),
        sse_chunk(serde_json::json!({
            "id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1, "model": "test-model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]
        })),
        "data: [DONE]\n\n".to_string(),
    ]
}

/// Fake OpenAI-compatible server: answers `/health` and then each scripted chat response.
fn spawn_server(responses: Vec<Vec<String>>) -> (u16, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = thread::spawn(move || {
        let mut remaining = responses;
        let mut posts = 0usize;
        for _ in 0..64 {
            let Ok((mut stream, _)) = listener.accept() else { break };
            let req = read_request(&mut stream);
            if req.starts_with("GET /health") {
                let body = "{\"model_ready\":true}";
                let head = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(body.as_bytes());
                let _ = stream.flush();
                continue;
            }
            if req.starts_with("POST /v1/chat/completions") {
                posts += 1;
                let response = if remaining.is_empty() { text_chunks("done") } else { remaining.remove(0) };
                let body = response.concat();
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(body.as_bytes());
                let _ = stream.flush();
                if remaining.is_empty() && posts > 0 {
                    // Wait briefly so the client can finish reading before the thread exits.
                    thread::sleep(Duration::from_millis(350));
                }
            }
        }
    });
    (port, handle)
}

fn workspace(port: u16) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::create_dir_all(root.join("backends")).unwrap();
    fs::create_dir_all(root.join("profiles")).unwrap();
    fs::create_dir_all(root.join("system-prompts")).unwrap();
    fs::write(root.join("model.gguf"), b"fake").unwrap();
    fs::write(
        root.join("backends/b.json"),
        serde_json::json!({
            "schema_version": 1, "id": "b", "name": "B", "adapter": "llama.cpp", "directory": ""
        })
        .to_string(),
    )
    .unwrap();
    fs::write(
        root.join("profiles/p.json"),
        serde_json::json!({
            "schema_version": 1, "id": "p", "name": "P", "backend": "b",
            "model": root.join("model.gguf").to_string_lossy(),
            "host": "127.0.0.1", "port": port,
            "options": {"alias": "test-model"}, "extra_args": []
        })
        .to_string(),
    )
    .unwrap();
    dir
}

fn rigon(root: &Path, args: &[&str], stdin: Option<&str>) -> std::process::Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rigon"));
    cmd.args(["--llmg-workspace", root.to_str().unwrap(), "-p", "p", "--workdir", root.to_str().unwrap()]);
    cmd.args(args);
    if stdin.is_some() {
        cmd.stdin(std::process::Stdio::piped());
    } else {
        cmd.stdin(std::process::Stdio::null());
    }
    cmd.stdout(std::process::Stdio::piped());
    cmd.stderr(std::process::Stdio::piped());
    let mut child = cmd.spawn().unwrap();
    if let Some(input) = stdin {
        child.stdin.as_mut().unwrap().write_all(input.as_bytes()).unwrap();
    }
    child.wait_with_output().unwrap()
}

#[test]
fn stopped_profile_without_force_on_exits_2() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let ws = workspace(port);
    let out = rigon(ws.path(), &["--allow", "--format", "json", "hi"], None);
    assert_eq!(out.status.code(), Some(2));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("not running") && err.contains("--force-on"), "{err}");
}

#[test]
fn text_and_json_readonly_with_allow() {
    for format in ["text", "json"] {
        let (port, handle) = spawn_server(vec![text_chunks("hello from rigon")]);
        let ws2 = workspace(port);
        let out = rigon(
            ws2.path(),
            &["--allow", "--format", format, "say hello"],
            None,
        );
        assert_eq!(out.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&out.stderr));
        let stdout = String::from_utf8_lossy(&out.stdout);
        if format == "text" {
            assert_eq!(stdout.trim(), "hello from rigon");
        } else {
            let value: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap();
            assert_eq!(value["ok"], true);
            assert_eq!(value["text"], "hello from rigon");
        }
        drop(handle);
    }
}

#[test]
fn jsonl_streams_events_and_prompt_from_stdin() {
    let (port, handle) = spawn_server(vec![text_chunks("stdin answer")]);
    let ws = workspace(port);
    let out = rigon(ws.path(), &["--allow", "--format", "jsonl"], Some("answer via stdin"));
    assert_eq!(out.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&out.stderr));
    let lines: Vec<serde_json::Value> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(lines.iter().any(|v| v["type"] == "text_delta" && v["text"] == "stdin answer"));
    assert!(lines.iter().any(|v| v["type"] == "done" && v["text"] == "stdin answer"));
    drop(handle);
}

#[test]
fn ask_always_noninteractive_denies_write_without_allow() {
    let (port, handle) = spawn_server(vec![
        tool_call_chunks("write_file", "{\"path\":\"x.txt\",\"content\":\"nope\"}"),
        text_chunks("write was denied"),
    ]);
    let ws = workspace(port);
    let out = rigon(
        ws.path(),
        &["--tools", "write_file", "--format", "json", "write x.txt"],
        None,
    );
    assert_eq!(out.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&out.stderr));
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(value["text"], "write was denied");
    assert!(!ws.path().join("x.txt").exists());
    assert!(String::from_utf8_lossy(&out.stderr).contains("approval denied"));
    drop(handle);
}

#[test]
fn allow_write_tool_creates_file_and_save_creates_session() {
    let (port, handle) = spawn_server(vec![
        tool_call_chunks("write_file", "{\"path\":\"out.txt\",\"content\":\"written by rigon\\n\"}"),
        text_chunks("file created"),
    ]);
    let ws = workspace(port);
    let out = rigon(
        ws.path(),
        &[
            "--allow", "--tools", "write_file", "--save", "--format", "json",
            "create out.txt",
        ],
        None,
    );
    assert_eq!(out.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(fs::read_to_string(ws.path().join("out.txt")).unwrap(), "written by rigon\n");
    let value: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let sid = value["session_id"].as_str().expect("session id").to_string();
    let file = ws.path().join("agent-sessions").join(format!("{sid}.json"));
    let session: serde_json::Value = serde_json::from_str(&fs::read_to_string(file).unwrap()).unwrap();
    assert_eq!(session["schema_version"], 2);
    assert!(session["conversation"]["messages"].is_array());
    let kinds: Vec<&str> = session["bubbles"].as_array().unwrap().iter().map(|b| b["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds, vec!["user", "assistant"]);
    drop(handle);
}

#[test]
fn session_resume_updates_history_and_bubbles() {
    let (port, handle) = spawn_server(vec![text_chunks("first answer"), text_chunks("second answer")]);
    let ws = workspace(port);
    let out1 = rigon(ws.path(), &["--allow", "--save", "--format", "json", "first question"], None);
    assert_eq!(out1.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&out1.stderr));
    let v1: serde_json::Value = serde_json::from_slice(&out1.stdout).unwrap();
    let sid = v1["session_id"].as_str().unwrap().to_string();
    let path = ws.path().join("agent-sessions").join(format!("{sid}.json"));
    let before: serde_json::Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    let hist_before = before["conversation"]["messages"].as_array().unwrap().len();

    let out2 = rigon(ws.path(), &["--allow", "--session", &sid, "--format", "json", "second question"], None);
    assert_eq!(out2.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&out2.stderr));
    let v2: serde_json::Value = serde_json::from_slice(&out2.stdout).unwrap();
    assert_eq!(v2["text"], "second answer");
    assert_eq!(v2["session_id"], sid);
    let after: serde_json::Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    assert!(after["conversation"]["messages"].as_array().unwrap().len() > hist_before, "history must grow on resume");
    let kinds: Vec<&str> = after["bubbles"].as_array().unwrap().iter().map(|b| b["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds, vec!["user", "assistant", "user", "assistant"]);
    drop(handle);
}
