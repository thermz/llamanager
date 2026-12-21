//! Windows process enumeration through CIM (`Win32_Process`) queried with PowerShell and
//! `ConvertTo-Json`, so no extra native dependency is needed. Designed and compiled on
//! Windows; not exercised on the macOS validation machine (like the supervisor's Windows
//! path). Only processes whose executable path and command line are visible to the current
//! user are reported.

use std::path::PathBuf;
use std::process::{Command, Stdio};

use super::ProcessInfo;

const QUERY: &str = "Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,CreationDate,ExecutablePath,CommandLine | ConvertTo-Json -Compress";

pub fn list_processes() -> Vec<ProcessInfo> {
    let output = match Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", QUERY])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    {
        Ok(output) if output.status.success() => output,
        _ => return Vec::new(),
    };
    parse_cim_json(&String::from_utf8_lossy(&output.stdout))
}

fn parse_cim_json(text: &str) -> Vec<ProcessInfo> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let value: serde_json::Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    let items: Vec<serde_json::Value> = match value {
        serde_json::Value::Array(items) => items,
        other => vec![other],
    };
    let mut out = Vec::new();
    for item in items {
        let pid = item.get("ProcessId").and_then(|v| v.as_u64()).and_then(|p| u32::try_from(p).ok());
        let Some(pid) = pid.filter(|p| *p > 0) else { continue };
        let ppid = item.get("ParentProcessId").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let exe = item
            .get("ExecutablePath")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let command_line = item.get("CommandLine").and_then(|v| v.as_str()).unwrap_or("");
        let argv = split_windows_command_line(command_line);
        let started_at_unix = item.get("CreationDate").and_then(parse_cim_date);
        let exe = exe.or_else(|| argv.first().map(PathBuf::from));
        if argv.is_empty() && exe.is_none() {
            continue;
        }
        out.push(ProcessInfo {
            pid,
            ppid,
            uid: 0,
            exe,
            argv,
            cwd: None,
            started_at_unix,
        });
    }
    out
}

/// CIM dates serialize as `/Date(1700000000000)/` (milliseconds since the Unix epoch).
fn parse_cim_date(value: &serde_json::Value) -> Option<u64> {
    let text = value.as_str()?;
    let inner = text.strip_prefix("/Date(")?.strip_suffix(")/")?;
    // Strip an optional timezone suffix like `+0000`.
    let digits: String = inner.chars().take_while(|c| c.is_ascii_digit() || *c == '-').collect();
    let millis: i64 = digits.parse().ok()?;
    let secs = millis / 1000;
    u64::try_from(secs).ok()
}

/// Splits a Windows command line into arguments following the MSVC runtime rules
/// (`CommandLineToArgvW`): whitespace separates arguments outside quotes; `2n` backslashes
/// before a quote produce `n` backslashes and toggle quoting; `2n+1` backslashes before a
/// quote produce `n` backslashes and a literal quote.
pub fn split_windows_command_line(command_line: &str) -> Vec<String> {
    let mut args: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut in_arg = false;
    let mut in_quotes = false;
    let mut backslashes = 0usize;
    for ch in command_line.chars() {
        match ch {
            '\\' => {
                backslashes += 1;
            }
            '"' => {
                current.push_str(&"\\".repeat(backslashes / 2));
                if backslashes % 2 == 1 {
                    current.push('"');
                } else {
                    in_quotes = !in_quotes;
                }
                backslashes = 0;
                in_arg = true;
            }
            c if c.is_whitespace() && !in_quotes => {
                current.push_str(&"\\".repeat(backslashes));
                backslashes = 0;
                if in_arg {
                    args.push(std::mem::take(&mut current));
                    in_arg = false;
                }
            }
            c => {
                current.push_str(&"\\".repeat(backslashes));
                backslashes = 0;
                current.push(c);
                in_arg = true;
            }
        }
    }
    current.push_str(&"\\".repeat(backslashes));
    if in_arg {
        args.push(current);
    }
    args
}

pub(crate) fn process_is_zombie(_pid: u32) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_windows_command_lines() {
        assert_eq!(
            split_windows_command_line(r#""C:\Program Files\llama\llama-server.exe" -m "C:\My Models\a b.gguf" --port 8080"#),
            vec![
                r"C:\Program Files\llama\llama-server.exe".to_string(),
                "-m".to_string(),
                r"C:\My Models\a b.gguf".to_string(),
                "--port".to_string(),
                "8080".to_string(),
            ]
        );
        assert_eq!(split_windows_command_line("  a   b  "), vec!["a".to_string(), "b".to_string()]);
        assert_eq!(split_windows_command_line(r#"a "b\"c" d"#), vec!["a".to_string(), "b\"c".to_string(), "d".to_string()]);
        assert_eq!(split_windows_command_line(r#"a\\"b c"d"#), vec![r"a\b cd".to_string()]);
        assert_eq!(split_windows_command_line(""), Vec::<String>::new());
    }

    #[test]
    fn parses_cim_dates() {
        let v = serde_json::json!("/Date(1700000000123)/");
        assert_eq!(parse_cim_date(&v), Some(1_700_000_000));
        assert_eq!(parse_cim_date(&serde_json::json!("garbage")), None);
        assert_eq!(parse_cim_date(&serde_json::json!("/Date(1700000000123+0000)/")), Some(1_700_000_000));
    }

    #[test]
    fn parses_cim_process_list() {
        let json = r#"[
          {"ProcessId": 42, "ParentProcessId": 1, "CreationDate": "/Date(1700000000000)/",
           "ExecutablePath": "C:\\llama\\llama-server.exe", "CommandLine": "\"C:\\llama\\llama-server.exe\" -m model.gguf --port 8080"},
          {"ProcessId": 43, "ParentProcessId": 42, "CreationDate": null, "ExecutablePath": null, "CommandLine": null}
        ]"#;
        let procs = parse_cim_json(json);
        assert_eq!(procs.len(), 1);
        assert_eq!(procs[0].pid, 42);
        assert_eq!(procs[0].ppid, 1);
        assert_eq!(procs[0].started_at_unix, Some(1_700_000_000));
        assert_eq!(procs[0].argv, vec!["C:\\llama\\llama-server.exe", "-m", "model.gguf", "--port", "8080"]);
        // A single object (PowerShell omits the array brackets for one process).
        let single = r#"{"ProcessId": 7, "ParentProcessId": 0, "ExecutablePath": "C:\\x.exe", "CommandLine": "C:\\x.exe"}"#;
        assert_eq!(parse_cim_json(single).len(), 1);
        assert!(parse_cim_json("").is_empty());
        assert!(parse_cim_json("not json").is_empty());
    }
}
