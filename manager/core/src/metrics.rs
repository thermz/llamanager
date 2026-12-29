//! Runtime metrics for the selected Fermion profile (SPEC-D2 §4.9 / §6.4).
//!
//! Reads `GET /api/status` from a running Fermion server and formats the compact metrics row
//! shown in its runtime bar. Failures are non-fatal and leave the row empty.

use std::time::Duration;

use serde_json::Value;

use crate::http;

/// Timeout of one `/api/status` request (local loopback).
pub const STATUS_TIMEOUT: Duration = Duration::from_millis(1500);

/// Parsed subset of Fermion's `/api/status` payload.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FermionStatus {
    pub model: String,
    pub model_display: String,
    pub cached_tokens: Option<i64>,
    pub max_seq: Option<i64>,
    pub kv_label: Option<String>,
    pub kv_mb: Option<f64>,
    pub kv_bytes: Option<i64>,
    pub resident_gb: Option<f64>,
    pub phys_footprint_gb: Option<f64>,
    pub last_decode_tok_s: Option<f64>,
    pub spec_enabled: Option<bool>,
    pub spec_auto_disabled: Option<bool>,
    pub spec_label: Option<String>,
    pub effort: Option<String>,
}

fn json_f64(v: Option<&Value>) -> Option<f64> {
    v.and_then(Value::as_f64).filter(|f| f.is_finite())
}

fn json_i64(v: Option<&Value>) -> Option<i64> {
    match v {
        Some(Value::Number(n)) => n.as_i64().or_else(|| {
            let f = n.as_f64()?;
            (f.is_finite() && f.fract() == 0.0).then_some(f as i64)
        }),
        _ => None,
    }
}

fn json_string(v: Option<&Value>) -> Option<String> {
    v.and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn json_bool(v: Option<&Value>) -> Option<bool> {
    v.and_then(Value::as_bool)
}

impl FermionStatus {
    /// Parses a `/api/status` JSON body (unknown fields are ignored, missing fields are None).
    pub fn parse(text: &str) -> Result<Self, String> {
        let value: Value = serde_json::from_str(text).map_err(|e| format!("invalid JSON: {e}"))?;
        if !value.is_object() {
            return Err("expected a JSON object".to_string());
        }
        Ok(Self {
            model: json_string(value.get("model")).unwrap_or_default(),
            model_display: json_string(value.get("model_display")).unwrap_or_default(),
            cached_tokens: json_i64(value.get("cached_tokens")),
            max_seq: json_i64(value.get("max_seq")),
            kv_label: json_string(value.get("kv_label")),
            kv_mb: json_f64(value.get("kv_mb")),
            kv_bytes: json_i64(value.get("kv_bytes")),
            resident_gb: json_f64(value.get("resident_gb")),
            phys_footprint_gb: json_f64(value.get("phys_footprint_gb")),
            last_decode_tok_s: json_f64(value.get("last_decode_tok_s")),
            spec_enabled: json_bool(value.get("spec_enabled")),
            spec_auto_disabled: json_bool(value.get("spec_auto_disabled")),
            spec_label: json_string(value.get("spec_label")),
            effort: json_string(value.get("effort")),
        })
    }

    /// Compact single-line metrics row: model, ctx used/max, KV label+size, memory,
    /// decode tok/s, spec/draft state, effort.
    pub fn format_line(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        let model = if !self.model.is_empty() {
            self.model.clone()
        } else if !self.model_display.is_empty() {
            self.model_display.clone()
        } else {
            String::new()
        };
        if !model.is_empty() {
            parts.push(format!("model {model}"));
        }
        if let (Some(used), Some(max)) = (self.cached_tokens, self.max_seq) {
            parts.push(format!("ctx {used} / {max}"));
        } else if let Some(max) = self.max_seq {
            parts.push(format!("ctx — / {max}"));
        } else if let Some(used) = self.cached_tokens {
            parts.push(format!("ctx {used} / —"));
        }

        let mut kv = String::new();
        if let Some(label) = &self.kv_label {
            kv.push_str(label);
        }
        if let Some(mb) = self.kv_mb {
            if !kv.is_empty() {
                kv.push(' ');
            }
            if mb >= 1024.0 {
                kv.push_str(&format!("{:.2} GB", mb / 1024.0));
            } else {
                kv.push_str(&format!("{:.1} MB", mb));
            }
        } else if let Some(bytes) = self.kv_bytes {
            if !kv.is_empty() {
                kv.push(' ');
            }
            kv.push_str(&format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0)));
        }
        if !kv.is_empty() {
            parts.push(format!("KV {kv}"));
        }

        let mem = match (self.phys_footprint_gb, self.resident_gb) {
            (Some(phys), Some(res)) => Some(format!("RAM {phys:.2} GB (resident {res:.2} GB)")),
            (Some(phys), None) => Some(format!("RAM {phys:.2} GB")),
            (None, Some(res)) => Some(format!("resident {res:.2} GB")),
            (None, None) => None,
        };
        if let Some(mem) = mem {
            parts.push(mem);
        }

        if let Some(tps) = self.last_decode_tok_s {
            parts.push(format!("{tps:.1} tok/s"));
        }

        let spec = match (self.spec_enabled, self.spec_auto_disabled) {
            (Some(true), Some(true)) => Some("spec auto-disabled".to_string()),
            (Some(true), _) => Some(format!(
                "spec {}",
                self.spec_label.as_deref().unwrap_or("on")
            )),
            (Some(false), _) => Some("spec off".to_string()),
            _ => self.spec_label.as_ref().map(|l| format!("spec {l}")),
        };
        if let Some(spec) = spec {
            parts.push(spec);
        }
        if let Some(effort) = &self.effort {
            parts.push(format!("effort {effort}"));
        }
        parts.join(" · ")
    }
}

/// Fetches and parses `GET /api/status` from a running Fermion server.
pub fn fetch_fermion_status(host: &str, port: u16) -> Result<FermionStatus, String> {
    let (status, body) = http::get_text(host, port, "/api/status", STATUS_TIMEOUT)
        .map_err(|e| format!("cannot fetch /api/status: {e}"))?;
    if status != 200 {
        return Err(format!("/api/status returned HTTP {status}"));
    }
    FermionStatus::parse(&body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_live_status_payload_and_formats_line() {
        let json = r#"{
          "status": "ok",
          "version": "0.3.45",
          "pid": 61306,
          "model": "neutrino-2",
          "model_display": "Neutrino-2",
          "resident_gb": 5.47,
          "phys_footprint_gb": 6.058,
          "spec_enabled": true,
          "spec_auto_disabled": false,
          "spec_label": "draft-tree",
          "kv_label": "Fermion-KV (Balanced)",
          "kv_mb": 303.3,
          "kv_bytes": 318013440,
          "cached_tokens": 18492,
          "max_seq": 32768,
          "effort": "low",
          "last_decode_tok_s": 42.15
        }"#;
        let st = FermionStatus::parse(json).unwrap();
        assert_eq!(st.model, "neutrino-2");
        assert_eq!(st.cached_tokens, Some(18492));
        assert_eq!(st.max_seq, Some(32768));
        assert_eq!(st.kv_label.as_deref(), Some("Fermion-KV (Balanced)"));
        assert_eq!(st.kv_mb, Some(303.3));
        assert_eq!(st.phys_footprint_gb, Some(6.058));
        assert_eq!(st.resident_gb, Some(5.47));
        assert_eq!(st.last_decode_tok_s, Some(42.15));
        assert_eq!(st.spec_label.as_deref(), Some("draft-tree"));
        assert_eq!(st.effort.as_deref(), Some("low"));
        let line = st.format_line();
        assert!(line.contains("model neutrino-2"), "{line}");
        assert!(line.contains("ctx 18492 / 32768"), "{line}");
        assert!(line.contains("Fermion-KV (Balanced) 303.3 MB"), "{line}");
        assert!(line.contains("RAM 6.06 GB (resident 5.47 GB)"), "{line}");
        assert!(line.contains("42.1 tok/s"), "{line}");
        assert!(line.contains("spec draft-tree"), "{line}");
        assert!(line.contains("effort low"), "{line}");
    }

    #[test]
    fn fetches_status_from_fake_http_server() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::thread;
        let _net = crate::port::test_net_lock();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 1024];
            let n = stream.read(&mut buf).unwrap();
            let request = String::from_utf8_lossy(&buf[..n]).into_owned();
            assert!(request.starts_with("GET /api/status HTTP/1.1\r\n"), "{request}");
            let body = r#"{"model":"neutrino-2","cached_tokens":12,"max_seq":131072,"kv_label":"Fermion-KV (Balanced)","kv_mb":303.3,"resident_gb":5.47,"phys_footprint_gb":6.058,"last_decode_tok_s":42.0,"spec_enabled":true,"spec_label":"draft-tree","effort":"low"}"#;
            stream
                .write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                    .as_bytes(),
                )
                .unwrap();
            stream.flush().unwrap();
        });
        let status = fetch_fermion_status("127.0.0.1", port).unwrap();
        assert_eq!(status.model, "neutrino-2");
        assert_eq!(status.max_seq, Some(131072));
        assert_eq!(status.cached_tokens, Some(12));
        assert_eq!(status.effort.as_deref(), Some("low"));
        handle.join().unwrap();

        // Connection failure is an error (non-fatal for callers).
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let closed_port = listener.local_addr().unwrap().port();
        drop(listener);
        assert!(fetch_fermion_status("127.0.0.1", closed_port).is_err());
    }

    #[test]
    fn tolerates_missing_and_null_fields() {
        let st = FermionStatus::parse(r#"{"model":"neutrino-2","max_seq":131072,"last_decode_tok_s":null}"#).unwrap();
        assert_eq!(st.cached_tokens, None);
        assert_eq!(st.last_decode_tok_s, None);
        assert_eq!(st.effort, None);
        let line = st.format_line();
        assert!(line.contains("ctx — / 131072"), "{line}");
        assert!(!line.contains("tok/s"), "{line}");
        assert!(FermionStatus::parse("not json").is_err());
        assert!(FermionStatus::parse("[1,2]").is_err());
    }
}
