//! Filesystem watcher for a workspace (SPEC §4.7).
//!
//! Uses the native `notify` backend (FSEvents on macOS, inotify on Linux,
//! ReadDirectoryChangesW on Windows) and a trailing-edge debounce so that bursts of
//! events (editors, atomic renames, agents writing files) trigger a single reload.

use std::fmt;
use std::path::Path;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};

use crate::store::{BACKENDS_DIR, PROFILES_DIR, SETTINGS_FILE, SYSTEM_PROMPTS_DIR};

/// Default debounce delay (SPEC: 300–500 ms).
pub const DEFAULT_DEBOUNCE: Duration = Duration::from_millis(400);

/// Errors that can occur while starting the watcher.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WatcherError(pub String);

impl fmt::Display for WatcherError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Filesystem watcher error: {}", self.0)
    }
}

impl std::error::Error for WatcherError {}

/// Keeps the filesystem watcher and its debounce thread alive. Dropping it stops watching.
pub struct WorkspaceWatcher {
    /// Kept alive for as long as the watcher exists; dropping it stops the backend.
    _watcher: RecommendedWatcher,
    thread: Option<JoinHandle<()>>,
}

impl WorkspaceWatcher {
    /// Starts watching the workspace at `root`.
    ///
    /// `on_change` is invoked from a background thread after files under `backends/`,
    /// `profiles/`, `system-prompts/` or `settings.json` changed and no further relevant
    /// event arrived for `debounce`. The callback is expected to marshal the work back to
    /// the UI thread itself.
    pub fn start(
        root: &Path,
        debounce: Duration,
        on_change: impl Fn() + Send + 'static,
    ) -> Result<Self, WatcherError> {
        let (tx, rx) = mpsc::channel::<()>();
        let root_for_filter = root.to_path_buf();

        let mut watcher = notify::recommended_watcher(move |result: notify::Result<Event>| {
            let Ok(event) = result else {
                // Transient backend errors are non-fatal: manual Refresh still works.
                return;
            };
            if is_relevant_event(&root_for_filter, &event) {
                let _ = tx.send(());
            }
        })
        .map_err(|e| WatcherError(e.to_string()))?;

        // Watch the profile/backend folders and the workspace root (for settings.json).
        let dirs = [
            root.to_path_buf(),
            root.join(BACKENDS_DIR),
            root.join(PROFILES_DIR),
            root.join(SYSTEM_PROMPTS_DIR),
        ];
        let mut watched_any_subdir = false;
        for (index, dir) in dirs.iter().enumerate() {
            if !dir.is_dir() {
                if index == 0 {
                    return Err(WatcherError(format!(
                        "workspace directory does not exist: {}",
                        dir.display()
                    )));
                }
                continue;
            }
            watcher
                .watch(dir, RecursiveMode::NonRecursive)
                .map_err(|e| WatcherError(format!("cannot watch {}: {e}", dir.display())))?;
            if index > 0 {
                watched_any_subdir = true;
            }
        }
        if !watched_any_subdir {
            // The root itself is still watched; nothing else to do.
        }

        let thread = thread::Builder::new()
            .name("llamanager-watcher-debounce".into())
            .spawn(move || debounce_loop(rx, debounce, on_change))
            .map_err(|e| WatcherError(format!("cannot start debounce thread: {e}")))?;

        Ok(Self {
            _watcher: watcher,
            thread: Some(thread),
        })
    }
}

impl Drop for WorkspaceWatcher {
    fn drop(&mut self) {
        // Fields are dropped in declaration order right after this function returns, so
        // `watcher` (which owns the event Sender) is released first; the debounce thread's
        // `recv` then returns Disconnected and the thread exits by itself. The handle is
        // detached on purpose so dropping the watcher never blocks the UI thread.
        if let Some(thread) = self.thread.take() {
            drop(thread);
        }
    }
}

fn debounce_loop(rx: mpsc::Receiver<()>, debounce: Duration, on_change: impl Fn()) {
    loop {
        // Block until the first event arrives.
        if rx.recv().is_err() {
            return;
        }
        // Coalesce: wait for a quiet period of `debounce`.
        loop {
            match rx.recv_timeout(debounce) {
                Ok(()) => continue,
                Err(RecvTimeoutError::Timeout) => break,
                Err(RecvTimeoutError::Disconnected) => return,
            }
        }
        on_change();
    }
}

/// Returns `true` if the event can affect the workspace configuration files.
fn is_relevant_event(root: &Path, event: &Event) -> bool {
    if matches!(event.kind, EventKind::Access(_)) {
        return false;
    }
    event.paths.iter().any(|path| is_relevant_path(root, path))
}

fn is_relevant_path(root: &Path, path: &Path) -> bool {
    let Ok(rel) = path.strip_prefix(root) else {
        return false;
    };
    let components: Vec<_> = rel.components().collect();
    match components.as_slice() {
        // settings.json directly inside the workspace root.
        [std::path::Component::Normal(name)] => *name == SETTINGS_FILE,
        // <dir>/<file>: only JSON files inside the watched subdirectories, ignoring
        // hidden temporary files (atomic write temp files start with '.').
        [std::path::Component::Normal(dir), std::path::Component::Normal(file)] => {
            let dir_ok = [BACKENDS_DIR, PROFILES_DIR, SYSTEM_PROMPTS_DIR]
                .iter()
                .any(|d| *dir == *d);
            if !dir_ok {
                return false;
            }
            let Some(name) = file.to_str() else {
                return false;
            };
            !name.starts_with('.') && name.ends_with(".json")
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    #[test]
    fn relevance_filter() {
        let root = Path::new("/ws");
        assert!(is_relevant_path(root, Path::new("/ws/settings.json")));
        assert!(!is_relevant_path(root, Path::new("/ws/other.json")));
        assert!(is_relevant_path(root, Path::new("/ws/profiles/a.json")));
        assert!(is_relevant_path(root, Path::new("/ws/backends/b.json")));
        assert!(is_relevant_path(root, Path::new("/ws/system-prompts/c.json")));
        assert!(!is_relevant_path(root, Path::new("/ws/profiles/.a.json.tmp-1-1")));
        assert!(!is_relevant_path(root, Path::new("/ws/profiles/notes.txt")));
        assert!(!is_relevant_path(root, Path::new("/ws/profiles/sub/a.json")));
        assert!(!is_relevant_path(root, Path::new("/elsewhere/profiles/a.json")));
        assert!(!is_relevant_path(root, root));
    }

    #[test]
    fn debounce_loop_coalesces_bursts_and_waits_for_quiet_period() {
        let (tx, rx) = mpsc::channel::<()>();
        let calls = Arc::new(Mutex::new(Vec::<Instant>::new()));
        let calls_clone = Arc::clone(&calls);
        let handle = thread::spawn(move || {
            debounce_loop(rx, Duration::from_millis(200), move || {
                calls_clone.lock().unwrap().push(Instant::now());
            });
        });

        // Burst of events within the debounce window -> a single callback.
        let start = Instant::now();
        for _ in 0..5 {
            tx.send(()).unwrap();
            thread::sleep(Duration::from_millis(20));
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while calls.lock().unwrap().is_empty() {
            assert!(Instant::now() < deadline, "debounce callback not fired");
            thread::sleep(Duration::from_millis(5));
        }
        let first = calls.lock().unwrap()[0];
        // The callback fires only after a quiet period following the LAST event of the burst.
        assert!(first.duration_since(start) >= Duration::from_millis(200 + 4 * 20));
        thread::sleep(Duration::from_millis(100));
        assert_eq!(calls.lock().unwrap().len(), 1, "burst must produce exactly one callback");

        // A later, isolated event triggers a second callback.
        tx.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while calls.lock().unwrap().len() < 2 {
            assert!(Instant::now() < deadline, "second debounce callback not fired");
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(calls.lock().unwrap().len(), 2);

        // Dropping the sender ends the loop thread.
        drop(tx);
        handle.join().unwrap();
    }

    #[test]
    fn watcher_reports_relevant_changes_and_ignores_others() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        fs::create_dir_all(root.join("profiles")).unwrap();
        fs::create_dir_all(root.join("backends")).unwrap();
        fs::create_dir_all(root.join("system-prompts")).unwrap();

        let calls = Arc::new(Mutex::new(Vec::<Instant>::new()));
        let calls_clone = Arc::clone(&calls);
        let watcher = WorkspaceWatcher::start(&root, Duration::from_millis(400), move || {
            calls_clone.lock().unwrap().push(Instant::now());
        })
        .expect("watcher should start");

        let wait_for_calls = |n: usize, what: &str| {
            let deadline = Instant::now() + Duration::from_secs(15);
            loop {
                if calls.lock().unwrap().len() >= n {
                    break;
                }
                assert!(Instant::now() < deadline, "watcher did not report {what}");
                thread::sleep(Duration::from_millis(25));
            }
        };

        fs::write(root.join("profiles/a.json"), b"{}").unwrap();
        wait_for_calls(1, "a new profile file");

        // Let any late native events from the first write settle, then verify that
        // irrelevant files do not trigger the callback.
        thread::sleep(Duration::from_millis(1500));
        let settled = calls.lock().unwrap().len();
        fs::write(root.join("profiles/readme.txt"), b"x").unwrap();
        fs::write(root.join("profiles/.hidden.json.tmp-1-1"), b"{}").unwrap();
        thread::sleep(Duration::from_millis(1200));
        assert_eq!(calls.lock().unwrap().len(), settled, "irrelevant files must be ignored");

        // settings.json (workspace root) is watched as well.
        fs::write(root.join("settings.json"), b"{}").unwrap();
        wait_for_calls(settled + 1, "settings.json");

        drop(watcher);
    }
}
