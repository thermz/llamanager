//! Host/port normalization, occupancy checks and free-port proposals (SPEC §4.6, §6.2).
//!
//! Used before starting a profile to block starts on an occupied address and to propose a
//! free port. Only the local machine is probed (loopback by default).

use std::io;
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::time::Duration;

/// First port considered when a proposal has to wrap around past 65535.
const LOWEST_PORT: u16 = 1024;
/// Timeout for a single TCP connect probe.
const CONNECT_TIMEOUT: Duration = Duration::from_millis(350);

/// Normalizes a host for comparison (SPEC §4.6): `localhost` ≡ `127.0.0.1`, case-insensitive,
/// IPv6 brackets removed. Other hosts (including other loopback addresses such as `::1`)
/// remain distinct.
pub fn normalize_host(host: &str) -> String {
    let trimmed = host.trim();
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(trimmed);
    let lower = unbracketed.to_ascii_lowercase();
    if lower == "localhost" { "127.0.0.1".to_string() } else { lower }
}

/// Whether two hosts are the same after normalization.
pub fn same_host(a: &str, b: &str) -> bool {
    normalize_host(a) == normalize_host(b)
}

/// Whether two `host:port` addresses are the same after host normalization.
pub fn same_host_port(a_host: &str, a_port: u16, b_host: &str, b_port: u16) -> bool {
    a_port == b_port && same_host(a_host, b_host)
}

/// Host to connect to when probing or calling a server bound to `host`: wildcard bind
/// addresses (`0.0.0.0`, `::`) are not connectable on every platform, so they map to loopback.
pub fn probe_host(host: &str) -> &str {
    match host.trim() {
        "0.0.0.0" => "127.0.0.1",
        "::" | "[::]" => "::1",
        other => other,
    }
}

fn strip_brackets(host: &str) -> &str {
    let trimmed = host.trim();
    trimmed
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(trimmed)
}

fn connects(host: &str, port: u16) -> bool {
    let target = probe_host(host);
    let Ok(addrs) = (strip_brackets(target), port).to_socket_addrs() else {
        return false;
    };
    for addr in addrs {
        if TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT).is_ok() {
            return true;
        }
    }
    false
}

fn bind_addrs(host: &str, port: u16) -> io::Result<Vec<SocketAddr>> {
    let addrs: Vec<SocketAddr> = (strip_brackets(host), port).to_socket_addrs()?.collect();
    Ok(addrs)
}

/// Returns `true` when `host:port` can be bound locally: nothing accepts connections there
/// and a listener can be bound on every address the host resolves to.
///
/// The bind probe uses the standard library's `TcpListener::bind` (which sets `SO_REUSEADDR`
/// on Unix), so lingering `TIME_WAIT` sockets from a recently stopped server do not count as
/// occupied while a live listener on the same address does.
pub fn is_port_free(host: &str, port: u16) -> bool {
    if port == 0 {
        return false;
    }
    if connects(host, port) {
        return false;
    }
    let Ok(addrs) = bind_addrs(host, port) else {
        // Unresolvable host: nothing can be listening on it locally either.
        return true;
    };
    if addrs.is_empty() {
        return true;
    }
    let mut listeners = Vec::with_capacity(addrs.len());
    for addr in addrs {
        match TcpListener::bind(addr) {
            Ok(listener) => listeners.push(listener),
            Err(e) if e.kind() == io::ErrorKind::AddrInUse => return false,
            Err(_) => {
                // Cannot bind this address (e.g. not a local interface, or a privileged port):
                // fall back to the connect result.
                return !connects(host, port);
            }
        }
    }
    drop(listeners);
    true
}

/// Proposes a free TCP port for `host`, starting right after `current` and wrapping around
/// through `1024..current`. Ports listed in `reserved` (e.g. ports of other saved profiles)
/// are skipped without probing. Returns `None` when no candidate is available.
pub fn find_free_port(host: &str, current: u16, reserved: &[u16]) -> Option<u16> {
    let above = (u32::from(current) + 1..=u32::from(u16::MAX)).map(|p| p as u16);
    let below = LOWEST_PORT..current;
    for candidate in above.chain(below) {
        if candidate == current || reserved.contains(&candidate) {
            continue;
        }
        if is_port_free(host, candidate) {
            return Some(candidate);
        }
    }
    None
}

/// Serializes the unit tests that bind real TCP ports, so a port released by one test cannot
/// be grabbed by another test running in parallel in the same binary.
#[cfg(test)]
pub(crate) fn test_net_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn occupied_port() -> (TcpListener, u16) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        (listener, port)
    }

    #[test]
    fn host_normalization() {
        assert_eq!(normalize_host("localhost"), "127.0.0.1");
        assert_eq!(normalize_host("LOCALHOST"), "127.0.0.1");
        assert_eq!(normalize_host("127.0.0.1"), "127.0.0.1");
        assert_eq!(normalize_host(" 127.0.0.1 "), "127.0.0.1");
        assert_eq!(normalize_host("192.168.1.20"), "192.168.1.20");
        assert_eq!(normalize_host("[::1]"), "::1");
        assert_eq!(normalize_host("::1"), "::1");
        assert_ne!(normalize_host("::1"), normalize_host("localhost"));

        assert!(same_host("localhost", "127.0.0.1"));
        assert!(same_host_port("localhost", 8082, "127.0.0.1", 8082));
        assert!(!same_host_port("localhost", 8082, "127.0.0.1", 8083));
        assert!(!same_host_port("127.0.0.1", 8082, "::1", 8082));
        assert!(!same_host_port("127.0.0.1", 8082, "127.0.0.2", 8082));
    }

    #[test]
    fn probe_host_maps_wildcards_to_loopback() {
        assert_eq!(probe_host("0.0.0.0"), "127.0.0.1");
        assert_eq!(probe_host("::"), "::1");
        assert_eq!(probe_host("[::]"), "::1");
        assert_eq!(probe_host("127.0.0.1"), "127.0.0.1");
        assert_eq!(probe_host("localhost"), "localhost");
    }

    #[test]
    fn detects_occupied_and_free_loopback_ports() {
        let _net = test_net_lock();
        let (listener, port) = occupied_port();
        assert!(!is_port_free("127.0.0.1", port));
        // localhost resolves to 127.0.0.1 (and ::1): the connect probe finds the listener.
        assert!(!is_port_free("localhost", port));
        assert!(!is_port_free("127.0.0.1", 0));

        drop(listener);
        assert!(is_port_free("127.0.0.1", port));

        // An OS-assigned free port is free.
        let (l2, p2) = occupied_port();
        drop(l2);
        assert!(is_port_free("127.0.0.1", p2));
    }

    #[test]
    fn find_free_port_skips_occupied_and_reserved() {
        let _net = test_net_lock();
        let (listener, port) = occupied_port();
        let proposed = find_free_port("127.0.0.1", port, &[]).expect("a free port above an ephemeral port exists");
        assert_ne!(proposed, port);
        assert!(is_port_free("127.0.0.1", proposed));

        // The proposal follows `current` (or wraps around to 1024..).
        let expected_start = if port < u16::MAX { port + 1 } else { 1024 };
        assert!(
            proposed >= expected_start || port == u16::MAX,
            "proposed {proposed} should start at {expected_start}"
        );

        // Reserved ports are skipped.
        let reserved = [proposed];
        let next = find_free_port("127.0.0.1", port, &reserved).unwrap();
        assert_ne!(next, port);
        assert_ne!(next, proposed);
        assert!(is_port_free("127.0.0.1", next));

        // The occupied port itself is never proposed (tested via wrap-around below it).
        let below = port.saturating_sub(1).max(LOWEST_PORT);
        let wrap = find_free_port("127.0.0.1", below, &[]);
        if let Some(wrap) = wrap {
            assert_ne!(wrap, below);
            assert!(is_port_free("127.0.0.1", wrap));
        }
        drop(listener);
    }

    #[test]
    fn find_free_port_returns_none_when_everything_reserved() {
        let _net = test_net_lock();
        // Reserve every candidate except the current port: nothing can be proposed.
        let all: Vec<u16> = (LOWEST_PORT..=u16::MAX).collect();
        assert_eq!(find_free_port("127.0.0.1", 20000, &all), None);
    }
}
