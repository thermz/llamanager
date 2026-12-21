//! Smoke test for the test fixture binary: it really starts, binds its port and answers
//! `GET /health` with 200. Referencing `CARGO_BIN_EXE_fake-llama-server` also guarantees
//! that `cargo test --workspace` builds the normal (non-test) binary used by the UI tests.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[test]
fn binary_answers_health() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);

    let mut child = Command::new(env!("CARGO_BIN_EXE_fake-llama-server"))
        .args(["--host", "127.0.0.1", "--port", &port.to_string(), "-m", "ignored.gguf"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn fake-llama-server");

    let start = Instant::now();
    let mut ok = false;
    while start.elapsed() < Duration::from_secs(5) {
        if let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) {
            let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
            let _ = stream.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
            let mut reply = String::new();
            let _ = stream.read_to_string(&mut reply);
            if reply.starts_with("HTTP/1.1 200") && reply.contains("\"ok\"") {
                ok = true;
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(30));
    }
    let _ = child.kill();
    let _ = child.wait();
    assert!(ok, "fake-llama-server did not answer /health with 200");
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    port
}

fn spawn_fixture(port: u16, alias: &str, env: &[(&str, &str)]) -> std::process::Child {
    let mut command = Command::new(env!("CARGO_BIN_EXE_fake-llama-server"));
    command
        .args(["--host", "127.0.0.1", "--port", &port.to_string(), "--alias", alias, "-m", "ignored.gguf"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    for (key, value) in env {
        command.env(key, value);
    }
    let mut child = command.spawn().expect("spawn fake-llama-server");
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(5) {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return child;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let _ = child.kill();
    let _ = child.wait();
    panic!("fake-llama-server did not start listening on {port}");
}

fn exchange(port: u16, request: &str) -> String {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    stream.flush().unwrap();
    let mut reply = String::new();
    stream.read_to_string(&mut reply).unwrap();
    reply
}

fn chat_request(port: u16, body: &str) -> String {
    exchange(
        port,
        &format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        ),
    )
}

#[test]
fn binary_answers_models_and_streaming_chat_with_timings() {
    let port = free_port();
    let mut child = spawn_fixture(port, "fake-alias", &[]);
    let models = exchange(
        port,
        &format!("GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"),
    );
    assert!(models.starts_with("HTTP/1.1 200"), "{models}");
    assert!(models.contains("\"id\":\"fake-alias\""), "{models}");

    let body = r#"{"model":"fake-alias","stream":true,"temperature":0.5,"top_k":20,"max_tokens":16,"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hello"}]}"#;
    let reply = chat_request(port, body);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    assert!(reply.to_ascii_lowercase().contains("transfer-encoding: chunked"), "{reply}");
    assert!(reply.contains("text/event-stream"), "{reply}");
    assert!(reply.contains("\"content\":\"Fake\""), "{reply}");
    assert!(reply.contains("temperature=0.5 top_k=20 max_tokens=16"), "{reply}");
    assert!(reply.contains("[system=Be brief.]"), "{reply}");
    assert!(reply.contains("\"predicted_per_second\""), "{reply}");
    assert!(reply.contains("data: [DONE]"), "{reply}");

    let _ = child.kill();
    let _ = child.wait();
}

#[test]
fn binary_omits_timings_when_disabled_and_reports_errors() {
    let port = free_port();
    let mut child = spawn_fixture(port, "no-timings", &[("FAKE_LLAMA_TIMINGS", "0")]);
    let body = r#"{"model":"no-timings","stream":true,"messages":[{"role":"user","content":"Hi"}]}"#;
    let reply = chat_request(port, body);
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    // Each token is its own SSE event (and HTTP chunk), so check the token payloads.
    for token in ["Fake", " reply", " to:", " Hi"] {
        let needle = format!("\"content\":\"{token}\"");
        assert!(reply.contains(&needle), "missing token {token:?}: {reply}");
    }
    assert!(reply.contains("data: [DONE]"), "{reply}");
    assert!(!reply.contains("predicted_per_second"), "timings must be omitted: {reply}");
    let _ = child.kill();
    let _ = child.wait();

    let port = free_port();
    let mut child = spawn_fixture(port, "failing", &[("FAKE_LLAMA_ERROR", "model exploded")]);
    let reply = chat_request(port, body);
    assert!(reply.starts_with("HTTP/1.1 500"), "{reply}");
    assert!(reply.contains("model exploded"), "{reply}");
    let _ = child.kill();
    let _ = child.wait();
}
