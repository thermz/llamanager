//! Verification helper: measures the resident memory (RSS) of the current process before and
//! after starting the workspace filesystem watcher, and checks that a file change is reported
//! after the debounce interval.
//!
//! Usage:
//!   cargo run --release -p llamanager-core --example watcher_rss -- /path/to/scratch/workspace

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use llamanager_core::watcher::{DEFAULT_DEBOUNCE, WorkspaceWatcher};

fn rss_kib() -> Option<u64> {
    let pid = std::process::id().to_string();
    let out = Command::new("ps").args(["-o", "rss=", "-p", &pid]).output().ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

fn main() {
    let root: PathBuf = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("llamanager-watcher-rss-probe"));
    for dir in ["backends", "profiles", "system-prompts"] {
        fs::create_dir_all(root.join(dir)).expect("create scratch workspace");
    }

    let before = rss_kib();
    let events = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&events);
    let watcher = WorkspaceWatcher::start(&root, DEFAULT_DEBOUNCE, move || {
        counter.fetch_add(1, Ordering::SeqCst);
    })
    .expect("start watcher");
    std::thread::sleep(Duration::from_millis(1500));
    let after_start = rss_kib();

    let probe = root.join("profiles/watcher-rss-probe.json");
    fs::write(&probe, b"{}").expect("write probe file");
    let started = Instant::now();
    while events.load(Ordering::SeqCst) == 0 && started.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(20));
    }
    let latency = started.elapsed();
    std::thread::sleep(Duration::from_millis(300));
    let after_event = rss_kib();

    println!("workspace: {}", root.display());
    println!("debounce: {} ms", DEFAULT_DEBOUNCE.as_millis());
    println!("RSS before watcher:            {before:?} KiB");
    println!("RSS after watcher start +1.5s: {after_start:?} KiB");
    println!("RSS after debounced event:     {after_event:?} KiB");
    println!("callbacks fired: {}", events.load(Ordering::SeqCst));
    println!("time from write to callback:   {} ms", latency.as_millis());

    drop(watcher);
    let _ = fs::remove_file(&probe);
}
