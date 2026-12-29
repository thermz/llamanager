//! Minimal blocking HTTP/1.1 client used for local lifecycle probes (SPEC §4.3, §7).
//!
//! It only needs to talk to loopback servers managed by the app, so it is implemented directly
//! on [`std::net::TcpStream`] instead of pulling in a full HTTP stack (keeps the binary small
//! and RAM usage low). Only the status line of a `GET` response is returned.

use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

/// Sends `GET <path> HTTP/1.1` to `host:port` and returns the numeric status code.
///
/// Connects to every resolved address in turn (e.g. `localhost` may resolve to `::1` and
/// `127.0.0.1`). The whole request is bounded by `timeout` for connecting and for reading the
/// status line.
pub fn get_status(host: &str, port: u16, path: &str, timeout: Duration) -> io::Result<u16> {
    let addrs: Vec<_> = (host, port).to_socket_addrs()?.collect();
    if addrs.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("cannot resolve {host}"),
        ));
    }

    let mut last_err = None;
    let mut stream = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(s) => {
                stream = Some(s);
                break;
            }
            Err(e) => last_err = Some(e),
        }
    }
    let mut stream = stream.ok_or_else(|| {
        last_err.unwrap_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no address to connect to"))
    })?;

    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;

    let path = if path.starts_with('/') { path.to_string() } else { format!("/{path}") };
    let host_header = if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    };
    let request = format!(
        "GET {path} HTTP/1.1\r\nHost: {host_header}\r\nUser-Agent: llamanager\r\nAccept: */*\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(request.as_bytes())?;
    stream.flush()?;

    // Read until the end of the status line (CRLF) or the buffer cap.
    let mut collected = Vec::with_capacity(64);
    let mut buf = [0u8; 256];
    loop {
        let n = stream.read(&mut buf)?;
        if n == 0 {
            break;
        }
        collected.extend_from_slice(&buf[..n]);
        if collected.windows(2).any(|w| w == b"\r\n") || collected.len() >= 512 {
            break;
        }
    }
    parse_status_line(&collected)
}

/// Sends `GET <path> HTTP/1.1` to `host:port` and returns `(status_code, body)`.
///
/// Supports `Content-Length`, chunked transfer encoding and connection-close bodies. The
/// response body is capped to 1 MiB (local status/metrics payloads are small).
pub fn get_text(
    host: &str,
    port: u16,
    path: &str,
    timeout: Duration,
) -> io::Result<(u16, String)> {
    use std::time::Instant;

    let addrs: Vec<_> = (host, port).to_socket_addrs()?.collect();
    if addrs.is_empty() {
        return Err(io::Error::new(io::ErrorKind::NotFound, format!("cannot resolve {host}")));
    }
    let mut last_err = None;
    let mut stream = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(s) => {
                stream = Some(s);
                break;
            }
            Err(e) => last_err = Some(e),
        }
    }
    let mut stream = stream.ok_or_else(|| {
        last_err.unwrap_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no address to connect to"))
    })?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;

    let path = if path.starts_with('/') { path.to_string() } else { format!("/{path}") };
    let host_header = if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    };
    let request = format!(
        "GET {path} HTTP/1.1\r\nHost: {host_header}\r\nUser-Agent: llamanager\r\nAccept: application/json, */*\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(request.as_bytes())?;
    stream.flush()?;

    const MAX_BODY: usize = 1024 * 1024;
    let started = Instant::now();
    let mut raw: Vec<u8> = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        if raw.len() >= MAX_BODY + 64 * 1024 {
            break;
        }
        if started.elapsed() > timeout {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "response timed out"));
        }
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&buf[..n]),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                if !raw.is_empty() {
                    break;
                }
                return Err(e);
            }
        }
    }
    let status = parse_status_line(&raw)?;
    let header_end = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|p| p + 4)
        .or_else(|| raw.windows(2).position(|w| w == b"\n\n").map(|p| p + 2))
        .unwrap_or(raw.len());
    let head = String::from_utf8_lossy(&raw[..header_end]);
    let body_bytes = &raw[header_end.min(raw.len())..];
    let mut chunked = false;
    let mut content_length: Option<usize> = None;
    for line in head.lines().skip(1) {
        if let Some((name, value)) = line.split_once(':') {
            let name = name.trim().to_ascii_lowercase();
            let value = value.trim();
            if name == "transfer-encoding" && value.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            } else if name == "content-length" {
                content_length = value.parse::<usize>().ok();
            }
        }
    }
    let body_slice = if chunked {
        decode_chunked(body_bytes)?
    } else if let Some(len) = content_length {
        body_bytes[..len.min(body_bytes.len())].to_vec()
    } else {
        body_bytes.to_vec()
    };
    let body_slice = if body_slice.len() > MAX_BODY {
        body_slice[..MAX_BODY].to_vec()
    } else {
        body_slice
    };
    Ok((status, String::from_utf8_lossy(&body_slice).into_owned()))
}

fn decode_chunked(data: &[u8]) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut i = 0usize;
    loop {
        while i + 1 < data.len() && data[i] == b'\r' && data[i + 1] == b'\n' {
            i += 2;
        }
        let line_end = data[i..]
            .windows(2)
            .position(|w| w == b"\r\n")
            .map(|p| i + p)
            .or_else(|| data[i..].iter().position(|b| *b == b'\n').map(|p| i + p));
        let Some(line_end) = line_end else { break };
        let line = String::from_utf8_lossy(&data[i..line_end]);
        let size_text = line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_text, 16).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, format!("invalid chunk size: {size_text:?}"))
        })?;
        i = line_end + if data.get(line_end) == Some(&b'\r') { 2 } else { 1 };
        if size == 0 {
            break;
        }
        if i + size > data.len() {
            out.extend_from_slice(&data[i..]);
            break;
        }
        out.extend_from_slice(&data[i..i + size]);
        i += size;
    }
    Ok(out)
}

fn parse_status_line(bytes: &[u8]) -> io::Result<u16> {
    let text = String::from_utf8_lossy(bytes);
    let line = text.lines().next().unwrap_or("").trim_end_matches('\r');
    let mut parts = line.split_whitespace();
    let version = parts.next().unwrap_or("");
    if !version.starts_with("HTTP/") {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid HTTP response: {line:?}"),
        ));
    }
    parts
        .next()
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, format!("invalid HTTP status line: {line:?}"))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    /// Serves `responses` in order on an ephemeral loopback port, then exits.
    fn serve_once(responses: Vec<&'static str>) -> (u16, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = thread::spawn(move || {
            for response in responses {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 512];
                let _ = stream.read(&mut buf);
                stream.write_all(response.as_bytes()).unwrap();
                stream.flush().unwrap();
            }
        });
        (port, handle)
    }

    #[test]
    fn parses_ok_and_service_unavailable() {
        let _net = crate::port::test_net_lock();
        let (port, handle) = serve_once(vec![
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\n\r\n{\"status\":\"ok\"}",
            "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n",
        ]);
        assert_eq!(get_status("127.0.0.1", port, "/health", Duration::from_secs(1)).unwrap(), 200);
        assert_eq!(get_status("localhost", port, "/health", Duration::from_secs(1)).unwrap(), 503);
        handle.join().unwrap();
    }

    #[test]
    fn sends_well_formed_request() {
        let _net = crate::port::test_net_lock();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 1024];
            let n = stream.read(&mut buf).unwrap();
            let request = String::from_utf8_lossy(&buf[..n]).into_owned();
            stream.write_all(b"HTTP/1.0 200 OK\r\n\r\n").unwrap();
            request
        });
        assert_eq!(get_status("127.0.0.1", port, "/health", Duration::from_secs(1)).unwrap(), 200);
        let request = handle.join().unwrap();
        assert!(request.starts_with("GET /health HTTP/1.1\r\n"), "{request}");
        assert!(request.contains(&format!("Host: 127.0.0.1:{port}\r\n")), "{request}");
        assert!(request.ends_with("\r\n\r\n"), "{request}");
    }

    #[test]
    fn connection_refused_is_an_error() {
        let _net = crate::port::test_net_lock();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let err = get_status("127.0.0.1", port, "/health", Duration::from_millis(300)).unwrap_err();
        assert!(
            matches!(
                err.kind(),
                io::ErrorKind::ConnectionRefused | io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
            ),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn invalid_response_is_reported() {
        let _net = crate::port::test_net_lock();
        let (port, handle) = serve_once(vec!["not http at all\r\n\r\n"]);
        let err = get_status("127.0.0.1", port, "/health", Duration::from_secs(1)).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        handle.join().unwrap();
    }

    #[test]
    fn parses_status_line_variants() {
        assert_eq!(parse_status_line(b"HTTP/1.1 204 No Content\r\n").unwrap(), 204);
        assert_eq!(parse_status_line(b"HTTP/1.0 200 OK\n").unwrap(), 200);
        assert!(parse_status_line(b"").is_err());
        assert!(parse_status_line(b"HTTP/1.1 abc\r\n").is_err());
    }
}
