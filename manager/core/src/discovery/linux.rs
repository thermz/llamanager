//! Linux process enumeration through `/proc` (current user only): `cmdline` for argv,
//! `exe`/`cwd` symlinks, `stat` for ppid, state and start time, `status`/directory owner
//! for the uid.

use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use super::ProcessInfo;

pub fn list_processes() -> Vec<ProcessInfo> {
    let my_uid = unsafe { libc::geteuid() };
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else { return out };
    let mut pids: Vec<u32> = entries
        .flatten()
        .filter_map(|entry| entry.file_name().to_string_lossy().parse::<u32>().ok())
        .collect();
    pids.sort_unstable();

    let now_unix = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let uptime_secs = read_uptime_secs();
    let clock_ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    let hz = if clock_ticks > 0 { clock_ticks as f64 } else { 100.0 };

    for pid in pids {
        let dir = PathBuf::from(format!("/proc/{pid}"));
        // Owner of /proc/<pid> is the process's effective uid.
        let Ok(meta) = fs::metadata(&dir) else { continue };
        if meta.uid() != my_uid {
            continue;
        }
        let Some((state, ppid, start_ticks)) = read_stat(&dir) else { continue };
        if state == 'Z' || state == 'X' || state == 'x' {
            continue;
        }
        let argv = read_cmdline(&dir);
        if argv.is_empty() {
            continue;
        }
        let exe = fs::read_link(dir.join("exe")).ok().map(strip_deleted);
        let cwd = fs::read_link(dir.join("cwd")).ok();
        let started_at_unix = if let (Some(up), true) = (uptime_secs, start_ticks > 0) {
            let age = (up - (start_ticks as f64) / hz).max(0.0);
            Some(now_unix.saturating_sub(age as u64))
        } else {
            None
        };
        out.push(ProcessInfo {
            pid,
            ppid,
            uid: my_uid,
            exe,
            argv,
            cwd,
            started_at_unix,
        });
    }
    out
}

fn strip_deleted(path: PathBuf) -> PathBuf {
    let text = path.to_string_lossy();
    match text.strip_suffix(" (deleted)") {
        Some(stripped) => PathBuf::from(stripped),
        None => path,
    }
}

fn read_uptime_secs() -> Option<f64> {
    let text = fs::read_to_string("/proc/uptime").ok()?;
    text.split_whitespace().next()?.parse::<f64>().ok()
}

/// Returns `(state char, ppid, starttime in clock ticks)` from `/proc/<pid>/stat`.
fn read_stat(dir: &std::path::Path) -> Option<(char, u32, u64)> {
    let stat = fs::read_to_string(dir.join("stat")).ok()?;
    // Field 2 (comm) is wrapped in parentheses and may contain spaces and parentheses: the
    // last ')' ends it. Fields after it start at field 3 (state), 4 (ppid) ... 22 (starttime).
    let rparen = stat.rfind(')')?;
    let rest = stat.get(rparen + 1..)?.trim_start();
    let fields: Vec<&str> = rest.split_whitespace().collect();
    let state = fields.first()?.chars().next()?;
    let ppid = fields.get(1)?.parse::<u32>().ok()?;
    let starttime = fields.get(19)?.parse::<u64>().ok()?;
    Some((state, ppid, starttime))
}

fn read_cmdline(dir: &std::path::Path) -> Vec<String> {
    let Ok(raw) = fs::read(dir.join("cmdline")) else { return Vec::new() };
    let mut args: Vec<String> = raw
        .split(|b| *b == 0)
        .map(|part| String::from_utf8_lossy(part).into_owned())
        .collect();
    // The file ends with a NUL, which produces one trailing empty element.
    if args.last().is_some_and(|last| last.is_empty()) {
        args.pop();
    }
    args
}

pub(crate) fn process_is_zombie(pid: u32) -> bool {
    let dir = PathBuf::from(format!("/proc/{pid}"));
    read_stat(&dir).is_some_and(|(state, _, _)| state == 'Z' || state == 'X' || state == 'x')
}
