//! Fallback for unsupported platforms: no process discovery.

use super::ProcessInfo;

pub fn list_processes() -> Vec<ProcessInfo> {
    Vec::new()
}

pub(crate) fn process_is_zombie(_pid: u32) -> bool {
    false
}
