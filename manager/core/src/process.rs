//! Process supervisor (SPEC §4.2, §4.3, §6.2).
//!
//! UI-independent management of **detached** child processes, one per profile:
//!
//! * [`Supervisor::start`] spawns the child with the adapter's argv and null stdio, in a new
//!   session/process group on Unix (or detached process group on Windows), so it survives the
//!   app exiting. A background monitor thread per child polls the adapter's readiness probe
//!   (`GET /health`), enforces the startup timeout and drives the stop strategy (graceful
//!   terminate, grace period, forced kill).
//! * The state machine is `stopped → starting → running → stopping → stopped`, plus `error`
//!   when the process exits unexpectedly, fails to spawn or misses the startup timeout
//!   (the error carries the exit code or terminating signal).
//! * Dropping the supervisor (or calling [`Supervisor::detach_all`]) only stops monitoring:
//!   running children are **never** terminated.

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::adapter::{Lifecycle, ReadinessProbe};
use crate::http;
use crate::port;

/// Name of the profile-independent environment variable carrying nothing by default; children
/// simply inherit the app's environment (see [`StartRequest::env`] for extra variables).
const MONITOR_POLL: Duration = Duration::from_millis(100);

/// Lifecycle state of a supervised profile process (SPEC §6.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProcessState {
    Stopped,
    Starting,
    Running,
    Stopping,
    Error,
}

impl ProcessState {
    /// Lower-case name used in the UI and persisted nowhere (runtime only).
    pub fn as_str(self) -> &'static str {
        match self {
            ProcessState::Stopped => "stopped",
            ProcessState::Starting => "starting",
            ProcessState::Running => "running",
            ProcessState::Stopping => "stopping",
            ProcessState::Error => "error",
        }
    }

    /// Whether a process exists for this state (i.e. the profile owns a live or stopping child).
    pub fn is_active(self) -> bool {
        matches!(self, ProcessState::Starting | ProcessState::Running | ProcessState::Stopping)
    }

    /// Whether the state machine allows `self → next` (SPEC §6.2).
    ///
    /// ```text
    /// stopped → starting → running → stopping → stopped
    ///              │          │         │
    ///              ├──────────┴─────────┴──→ error   (abnormal exit, timeout, spawn failure)
    ///              │                          │
    ///              └──── stopping → starting ─┘ (restart: stop then start again)
    /// error → starting (start / restart again) and error → stopped (clear the error)
    /// ```
    pub fn can_transition_to(self, next: ProcessState) -> bool {
        use ProcessState::*;
        matches!(
            (self, next),
            (Stopped, Starting)
                | (Starting, Running)
                | (Starting, Stopping)
                | (Starting, Error)
                | (Running, Stopping)
                | (Running, Error)
                | (Stopping, Stopped)
                | (Stopping, Starting)
                | (Stopping, Error)
                | (Error, Starting)
                | (Error, Stopped)
        )
    }
}

impl fmt::Display for ProcessState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned by [`ProcessStatus::transition`] for a transition the state machine forbids.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InvalidTransition {
    pub from: ProcessState,
    pub to: ProcessState,
}

impl fmt::Display for InvalidTransition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "illegal process state transition {} → {}", self.from, self.to)
    }
}

impl std::error::Error for InvalidTransition {}

/// Snapshot of the runtime state of one supervised profile.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcessStatus {
    pub state: ProcessState,
    /// PID of the current child (only while a process exists).
    pub pid: Option<u32>,
    /// Address the child was started on (kept for diagnostics).
    pub host: String,
    pub port: u16,
    /// Monotonic instant at which the current attempt was spawned (basis of the uptime).
    pub started_at: Option<Instant>,
    /// When the readiness probe first reported ready.
    pub ready_at: Option<Instant>,
    /// Human-readable error message when `state == Error`.
    pub error: Option<String>,
    /// Exit code of an abnormal exit (if the process exited normally).
    pub exit_code: Option<i32>,
    /// Signal number that terminated the process, on Unix (if any).
    pub signal: Option<i32>,
}

impl ProcessStatus {
    /// A `stopped` snapshot for a profile that has never been started in this session.
    pub fn stopped(host: impl Into<String>, port: u16) -> Self {
        Self {
            state: ProcessState::Stopped,
            pid: None,
            host: host.into(),
            port,
            started_at: None,
            ready_at: None,
            error: None,
            exit_code: None,
            signal: None,
        }
    }

    /// Applies `next` through the state machine; returns an error for illegal transitions.
    pub fn transition(&mut self, next: ProcessState) -> Result<(), InvalidTransition> {
        if self.state.can_transition_to(next) {
            self.state = next;
            Ok(())
        } else {
            Err(InvalidTransition { from: self.state, to: next })
        }
    }

    /// Uptime since the process was spawned, while it exists (starting/running/stopping).
    pub fn uptime(&self) -> Option<Duration> {
        if !self.state.is_active() {
            return None;
        }
        self.started_at.map(|t| Instant::now().saturating_duration_since(t))
    }
}

/// Everything the supervisor needs to launch and supervise one profile process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartRequest {
    /// Profile id (key of the supervised process).
    pub id: String,
    /// Absolute path of the engine executable.
    pub program: PathBuf,
    /// Arguments after the executable (no shell involved).
    pub args: Vec<String>,
    /// Working directory of the child (the Local Backend directory in the app).
    pub working_dir: Option<PathBuf>,
    /// Extra environment variables on top of the inherited environment.
    pub env: Vec<(String, String)>,
    /// Host the child is expected to serve on (probed as `http://host:port/health`).
    pub host: String,
    pub port: u16,
    /// Readiness probe, timeouts and stop strategy provided by the adapter.
    pub lifecycle: Lifecycle,
}

impl StartRequest {
    /// Convenience constructor without working directory or extra environment.
    pub fn new(
        id: impl Into<String>,
        program: impl Into<PathBuf>,
        args: Vec<String>,
        host: impl Into<String>,
        port: u16,
        lifecycle: Lifecycle,
    ) -> Self {
        Self {
            id: id.into(),
            program: program.into(),
            args,
            working_dir: None,
            env: Vec::new(),
            host: host.into(),
            port,
            lifecycle,
        }
    }
}

/// Errors from [`Supervisor::start`] / [`Supervisor::restart`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StartError {
    /// A process for this profile is already starting, running or stopping.
    AlreadyActive(ProcessState),
    /// The executable could not be spawned.
    Spawn { program: PathBuf, message: String },
}

impl fmt::Display for StartError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StartError::AlreadyActive(state) => write!(f, "The process is already {state}."),
            StartError::Spawn { program, message } => {
                write!(f, "Failed to start {}: {message}", program.display())
            }
        }
    }
}

impl std::error::Error for StartError {}

/// Result of [`Supervisor::stop`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopOutcome {
    /// Graceful termination was requested (`stopping`; the monitor escalates to a forced kill).
    Stopping,
    /// The profile was in `error` (no live process); the error was cleared and it is `stopped`.
    ResetError,
    /// Nothing to stop (already stopped / unknown).
    NotRunning,
}

/// Everything the supervisor needs to adopt an already-running external process (SPEC §4.5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdoptRequest {
    /// Profile id (saved profile) or synthetic temporary id.
    pub id: String,
    pub pid: u32,
    pub host: String,
    pub port: u16,
    /// Process start time as Unix epoch seconds; the uptime is computed from it when known.
    pub started_at_unix: Option<u64>,
    /// Stop strategy (grace period before the forced kill).
    pub lifecycle: Lifecycle,
}

/// Errors from [`Supervisor::adopt`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdoptError {
    /// A process is already starting/running/stopping under this id.
    AlreadyActive(ProcessState),
    /// The process does not exist (anymore).
    NotRunning(u32),
    /// The monitor thread could not be started.
    Monitor(String),
}

impl fmt::Display for AdoptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AdoptError::AlreadyActive(state) => write!(f, "a process is already {state} for this id"),
            AdoptError::NotRunning(pid) => write!(f, "process {pid} is no longer running"),
            AdoptError::Monitor(message) => write!(f, "cannot start monitor thread: {message}"),
        }
    }
}

impl std::error::Error for AdoptError {}

// ---------------------------------------------------------------------------------------
// Platform abstraction: detached spawn, graceful terminate, forced kill, liveness
// ---------------------------------------------------------------------------------------

/// Whether `pid` currently exists and is not a zombie. Used to monitor adopted processes
/// (which are not children of this app, so `waitpid` is not available).
#[cfg(unix)]
pub fn pid_alive(pid: u32) -> bool {
    if pid <= 1 {
        return false;
    }
    let Ok(pid_i) = i32::try_from(pid) else { return false };
    // SAFETY: signal 0 only checks for the existence of the process.
    let rc = unsafe { libc::kill(pid_i, 0) };
    if rc != 0 {
        let err = std::io::Error::last_os_error().raw_os_error();
        if err != Some(libc::EPERM) {
            return false;
        }
    }
    !crate::discovery::process_is_zombie(pid)
}

#[cfg(windows)]
pub fn pid_alive(pid: u32) -> bool {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(desired_access: u32, inherit_handle: i32, process_id: u32) -> *mut std::ffi::c_void;
        fn GetExitCodeProcess(process: *mut std::ffi::c_void, exit_code: *mut u32) -> i32;
        fn CloseHandle(object: *mut std::ffi::c_void) -> i32;
    }
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const STILL_ACTIVE: u32 = 259;
    // SAFETY: plain Win32 calls on a handle that is closed immediately.
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return false;
        }
        let mut code = 0u32;
        let ok = GetExitCodeProcess(handle, &mut code);
        CloseHandle(handle);
        ok != 0 && code == STILL_ACTIVE
    }
}

#[cfg(not(any(unix, windows)))]
pub fn pid_alive(_pid: u32) -> bool {
    false
}

/// Graceful stop of an adopted (non-child) process: signal the PID only (never the process
/// group: the group may belong to an unrelated shell or app).
#[cfg(unix)]
fn terminate_adopted(pid: u32) {
    if let Ok(pid_i) = i32::try_from(pid)
        && pid_i > 1
    {
        // SAFETY: plain libc::kill on a positive pid.
        unsafe {
            let _ = libc::kill(pid_i, libc::SIGTERM);
        }
    }
}

#[cfg(unix)]
fn force_stop_adopted(pid: u32) {
    if let Ok(pid_i) = i32::try_from(pid)
        && pid_i > 1
    {
        // SAFETY: plain libc::kill on a positive pid.
        unsafe {
            let _ = libc::kill(pid_i, libc::SIGKILL);
        }
    }
}

#[cfg(windows)]
fn terminate_adopted(pid: u32) {
    let _ = Command::new("taskkill")
        .args(["/PID", &pid.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

#[cfg(windows)]
fn force_stop_adopted(pid: u32) {
    let _ = Command::new("taskkill")
        .args(["/F", "/PID", &pid.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

#[cfg(not(any(unix, windows)))]
fn terminate_adopted(_pid: u32) {}

#[cfg(not(any(unix, windows)))]
fn force_stop_adopted(_pid: u32) {}

/// Spawns the child detached with null stdio (SPEC §4.2).
#[cfg(unix)]
fn spawn_child(request: &StartRequest) -> std::io::Result<Child> {
    use std::os::unix::process::CommandExt;

    let mut cmd = base_command(request);
    // SAFETY: `setsid()` is async-signal-safe and runs in the child between fork and exec.
    // It puts the child in a new session and process group with no controlling terminal, so
    // it survives the app exiting and can be terminated as a whole group.
    unsafe {
        cmd.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    cmd.spawn()
}

#[cfg(windows)]
fn spawn_child(request: &StartRequest) -> std::io::Result<Child> {
    use std::os::windows::process::CommandExt;

    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    const DETACHED_PROCESS: u32 = 0x0000_0008;
    let mut cmd = base_command(request);
    // Detached process without a console and in its own process group: it is not part of a
    // kill-on-close job of the app and keeps running when the app exits.
    cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS);
    cmd.spawn()
}

#[cfg(not(any(unix, windows)))]
fn spawn_child(request: &StartRequest) -> std::io::Result<Child> {
    base_command(request).spawn()
}

fn base_command(request: &StartRequest) -> Command {
    let mut cmd = Command::new(&request.program);
    cmd.args(&request.args);
    if let Some(dir) = &request.working_dir {
        cmd.current_dir(dir);
    }
    for (key, value) in &request.env {
        cmd.env(key, value);
    }
    // No log capture in v1: null stdio so the app holds no pipes open (SPEC §4.2).
    cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    cmd
}

/// Graceful termination: SIGTERM to the child's process group (Unix) / `taskkill` (Windows).
#[cfg(unix)]
fn terminate_process(pid: u32) {
    send_signal(pid, libc::SIGTERM);
}

/// Forced termination: SIGKILL to the child's process group (Unix) / `taskkill /F` (Windows).
#[cfg(unix)]
fn kill_process(pid: u32) {
    send_signal(pid, libc::SIGKILL);
}

#[cfg(unix)]
fn send_signal(pid: u32, signal: libc::c_int) {
    let Ok(pid_i) = i32::try_from(pid) else { return };
    if pid_i <= 1 {
        return;
    }
    // The child called setsid(), so its process group id equals its pid. Signal the group to
    // take down any helper it spawned, and the process itself (harmless duplicate).
    // SAFETY: plain libc::kill with a positive pid/process group; no memory is touched.
    unsafe {
        let _ = libc::kill(-pid_i, signal);
        let _ = libc::kill(pid_i, signal);
    }
}

#[cfg(windows)]
fn terminate_process(pid: u32) {
    let _ = Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/T"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

#[cfg(windows)]
fn kill_process(pid: u32) {
    let _ = Command::new("taskkill")
        .args(["/F", "/PID", &pid.to_string(), "/T"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

#[cfg(not(any(unix, windows)))]
fn terminate_process(_pid: u32) {}

#[cfg(not(any(unix, windows)))]
fn kill_process(_pid: u32) {}

fn exit_details(status: &ExitStatus) -> (Option<i32>, Option<i32>) {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        (status.code(), status.signal())
    }
    #[cfg(not(unix))]
    {
        (status.code(), None)
    }
}

/// Name of a Unix signal number for error messages (best effort, platform independent table).
pub fn signal_name(signal: i32) -> &'static str {
    match signal {
        1 => "SIGHUP",
        2 => "SIGINT",
        3 => "SIGQUIT",
        4 => "SIGILL",
        5 => "SIGTRAP",
        6 => "SIGABRT",
        7 => "SIGBUS",
        8 => "SIGFPE",
        9 => "SIGKILL",
        10 => "SIGUSR1",
        11 => "SIGSEGV",
        12 => "SIGUSR2",
        13 => "SIGPIPE",
        14 => "SIGALRM",
        15 => "SIGTERM",
        _ => "unknown signal",
    }
}

fn unexpected_exit_message(code: Option<i32>, signal: Option<i32>, pid: u32) -> String {
    match (code, signal) {
        (Some(code), _) => {
            format!("Process exited unexpectedly with exit code {code} (PID {pid}).")
        }
        (None, Some(signal)) => {
            format!("Process was killed by signal {signal} ({}) (PID {pid}).", signal_name(signal))
        }
        _ => format!("Process exited unexpectedly (PID {pid})."),
    }
}

/// Formats an uptime as `HH:MM:SS`, or `Nd HH:MM:SS` from one day on.
pub fn format_uptime(uptime: Duration) -> String {
    let total = uptime.as_secs();
    let days = total / 86_400;
    let hours = (total % 86_400) / 3_600;
    let minutes = (total % 3_600) / 60;
    let seconds = total % 60;
    if days > 0 {
        format!("{days}d {hours:02}:{minutes:02}:{seconds:02}")
    } else {
        format!("{hours:02}:{minutes:02}:{seconds:02}")
    }
}

// ---------------------------------------------------------------------------------------
// Supervisor
// ---------------------------------------------------------------------------------------

enum MonitorCommand {
    /// Graceful stop.
    Stop,
    /// Graceful stop followed by a new start with the given request (or replace the pending
    /// restart when already stopping).
    Restart(Box<StartRequest>),
    /// Stop monitoring without touching the child (app exit / workspace switch).
    Detach,
}

struct Entry {
    status: Arc<Mutex<ProcessStatus>>,
    commands: Option<Sender<MonitorCommand>>,
    thread: Option<JoinHandle<()>>,
    /// True while this entry monitors a process the app did not spawn (adopted). Cleared by
    /// the adopted monitor if a Restart replaces it with a real child.
    adopted: Arc<AtomicBool>,
}

/// Supervises the processes started by the app (one per profile id).
///
/// Cloning the status snapshots is cheap; all blocking work (spawning, health probes, stop
/// escalation, reaping) happens on the per-process monitor thread. Never terminates children
/// on drop.
#[derive(Default)]
pub struct Supervisor {
    entries: HashMap<String, Entry>,
}

impl Supervisor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Current status snapshot of `id`, or `None` when nothing was ever started (or the
    /// entry was reaped after a clean stop).
    pub fn status(&self, id: &str) -> Option<ProcessStatus> {
        self.entries.get(id).map(|entry| lock_status(&entry.status).clone())
    }

    /// State of `id`, `stopped` when unknown.
    pub fn state(&self, id: &str) -> ProcessState {
        self.status(id).map(|s| s.state).unwrap_or(ProcessState::Stopped)
    }

    /// Starts a profile process. Fails with [`StartError::AlreadyActive`] when a process for
    /// the same id is starting, running or stopping, and with [`StartError::Spawn`] when the
    /// executable cannot be spawned (the error is also recorded as `error` state).
    pub fn start(&mut self, request: StartRequest) -> Result<(), StartError> {
        self.reap();
        if let Some(entry) = self.entries.get(&request.id) {
            let state = lock_status(&entry.status).state;
            if state.is_active() {
                return Err(StartError::AlreadyActive(state));
            }
        }

        let id = request.id.clone();
        let program = request.program.clone();
        let host = request.host.clone();
        let port = request.port;
        let shared = Arc::new(Mutex::new(ProcessStatus {
            state: ProcessState::Starting,
            pid: None,
            host: host.clone(),
            port,
            started_at: None,
            ready_at: None,
            error: None,
            exit_code: None,
            signal: None,
        }));
        let (command_tx, command_rx) = mpsc::channel();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<u32, String>>();
        let monitor_shared = Arc::clone(&shared);
        let thread_name = format!("llamanager-monitor-{id}");
        let spawned = thread::Builder::new()
            .name(thread_name)
            .spawn(move || monitor_thread(monitor_shared, command_rx, ready_tx, request));
        let thread = match spawned {
            Ok(thread) => thread,
            Err(e) => {
                return Err(StartError::Spawn {
                    program,
                    message: format!("cannot start monitor thread: {e}"),
                });
            }
        };

        // The monitor thread spawns the child and reports back its PID (or the spawn error).
        match ready_rx.recv_timeout(Duration::from_secs(30)) {
            Ok(Ok(_pid)) => {
                self.entries.insert(
                    id,
                    Entry {
                        status: Arc::clone(&shared),
                        commands: Some(command_tx),
                        thread: Some(thread),
                        adopted: Arc::new(AtomicBool::new(false)),
                    },
                );
                Ok(())
            }
            Ok(Err(message)) => {
                // The monitor thread reported a spawn failure and has already returned.
                let _ = thread.join();
                {
                    let mut st = lock_status(&shared);
                    st.state = ProcessState::Error;
                    st.pid = None;
                    st.started_at = None;
                    st.error = Some(format!("Failed to start {}: {message}", program.display()));
                }
                self.entries.insert(
                    id,
                    Entry {
                        status: Arc::clone(&shared),
                        commands: None,
                        thread: None,
                        adopted: Arc::new(AtomicBool::new(false)),
                    },
                );
                Err(StartError::Spawn { program, message })
            }
            Err(_) => {
                // The monitor did not report within 30 s: stop monitoring (without killing).
                let _ = command_tx.send(MonitorCommand::Detach);
                Err(StartError::Spawn {
                    program,
                    message: "timed out while spawning the process".to_string(),
                })
            }
        }
    }

    /// Requests a graceful stop. `error` states are cleared to `stopped` (no process exists).
    pub fn stop(&mut self, id: &str) -> StopOutcome {
        self.reap();
        let Some(entry) = self.entries.get(id) else {
            return StopOutcome::NotRunning;
        };
        let state = lock_status(&entry.status).state;
        match state {
            ProcessState::Starting | ProcessState::Running | ProcessState::Stopping => {
                let Some(tx) = &entry.commands else {
                    return StopOutcome::NotRunning;
                };
                if tx.send(MonitorCommand::Stop).is_ok() {
                    StopOutcome::Stopping
                } else {
                    StopOutcome::NotRunning
                }
            }
            ProcessState::Error => {
                let mut st = lock_status(&entry.status);
                if st.transition(ProcessState::Stopped).is_ok() {
                    st.error = None;
                    st.exit_code = None;
                    st.signal = None;
                    StopOutcome::ResetError
                } else {
                    StopOutcome::NotRunning
                }
            }
            ProcessState::Stopped => StopOutcome::NotRunning,
        }
    }

    /// Restarts a profile: graceful stop followed by a fresh start with `request`.
    ///
    /// While the old process is still running the monitor stops it and spawns the replacement
    /// as soon as it has exited (`stopping → starting → running`). In `stopped` / `error`
    /// this is equivalent to [`Supervisor::start`].
    pub fn restart(&mut self, request: StartRequest) -> Result<(), StartError> {
        self.reap();
        let state = self.state(&request.id);
        if !state.is_active() {
            return self.start(request);
        }
        let sent = match self.entries.get(&request.id).and_then(|e| e.commands.as_ref()) {
            Some(tx) => tx.send(MonitorCommand::Restart(Box::new(request.clone()))).is_ok(),
            None => false,
        };
        if sent {
            return Ok(());
        }
        // Monitor is gone: drop the stale entry and start fresh.
        self.entries.remove(&request.id);
        self.start(request)
    }

    /// Adopts an already-running external process (SPEC §4.5): the entry is tracked like a
    /// supervised one (`Running`, PID, uptime from the process start time) but the process is
    /// not a child of this app. Stop asks it to terminate (SIGTERM / `taskkill`) with the
    /// adapter's grace period before a forced kill; Restart stops it and spawns a fresh
    /// supervised child from the request; an unexpected external exit becomes `error`.
    ///
    /// Fails with [`AdoptError::AlreadyActive`] when an active process is already tracked
    /// under `id` (a stale `stopped`/`error` entry is replaced) and with
    /// [`AdoptError::NotRunning`] when the PID is already gone.
    pub fn adopt(&mut self, request: AdoptRequest) -> Result<(), AdoptError> {
        self.reap();
        if let Some(entry) = self.entries.get(&request.id) {
            let state = lock_status(&entry.status).state;
            if state.is_active() {
                return Err(AdoptError::AlreadyActive(state));
            }
            self.entries.remove(&request.id);
        }
        if !pid_alive(request.pid) {
            return Err(AdoptError::NotRunning(request.pid));
        }
        let now = Instant::now();
        let now_unix = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let uptime = match request.started_at_unix {
            Some(start) => Duration::from_secs(now_unix.saturating_sub(start)),
            None => Duration::ZERO,
        };
        let started_at = now.checked_sub(uptime).unwrap_or(now);
        let shared = Arc::new(Mutex::new(ProcessStatus {
            state: ProcessState::Running,
            pid: Some(request.pid),
            host: request.host.clone(),
            port: request.port,
            started_at: Some(started_at),
            ready_at: Some(now),
            error: None,
            exit_code: None,
            signal: None,
        }));
        let (command_tx, command_rx) = mpsc::channel();
        let monitor_shared = Arc::clone(&shared);
        let adopted = Arc::new(AtomicBool::new(true));
        let monitor_adopted = Arc::clone(&adopted);
        let pid = request.pid;
        let lifecycle = request.lifecycle;
        let id = request.id.clone();
        let spawned = thread::Builder::new()
            .name(format!("llamanager-adopted-{id}"))
            .spawn(move || {
                adopted_monitor_thread(monitor_shared, command_rx, pid, lifecycle, monitor_adopted);
            });
        let thread = match spawned {
            Ok(thread) => thread,
            Err(e) => return Err(AdoptError::Monitor(e.to_string())),
        };
        self.entries.insert(
            id,
            Entry { status: shared, commands: Some(command_tx), thread: Some(thread), adopted },
        );
        Ok(())
    }

    /// Forgets an **adopted** entry without signalling its process (used when a temporary
    /// profile disappears or is re-keyed to a saved profile). Entries that supervise a child
    /// spawned by the app are never forgotten: returns `false` for them.
    pub fn forget(&mut self, id: &str) -> bool {
        let is_adopted = self
            .entries
            .get(id)
            .is_some_and(|entry| entry.adopted.load(Ordering::SeqCst));
        if !is_adopted {
            return false;
        }
        if let Some(entry) = self.entries.remove(id) {
            if let Some(tx) = &entry.commands {
                let _ = tx.send(MonitorCommand::Detach);
            }
            if let Some(handle) = entry.thread {
                let _ = handle.join();
            }
        }
        true
    }

    /// Whether `id` is currently tracked as an adopted (externally started) process.
    pub fn is_adopted(&self, id: &str) -> bool {
        self.entries.get(id).is_some_and(|entry| entry.adopted.load(Ordering::SeqCst))
    }

    /// Joins monitor threads that have finished and forgets cleanly stopped processes.
    /// `error` entries are kept so the UI can keep showing the error until the user acts.
    pub fn reap(&mut self) {
        let ids: Vec<String> = self.entries.keys().cloned().collect();
        for id in ids {
            let mut remove = false;
            if let Some(entry) = self.entries.get_mut(&id) {
                let finished = entry.thread.as_ref().is_none_or(|h| h.is_finished());
                if finished {
                    if let Some(handle) = entry.thread.take() {
                        let _ = handle.join();
                    }
                    let state = lock_status(&entry.status).state;
                    remove = state == ProcessState::Stopped;
                }
            }
            if remove {
                self.entries.remove(&id);
            }
        }
    }

    /// Stops monitoring every process **without terminating any child** (app exit, workspace
    /// switch). Children stay alive: they were spawned detached and are intentionally
    /// orphaned from the app's lifecycle (SPEC §4.2).
    pub fn detach_all(&mut self) {
        for (_, entry) in self.entries.drain() {
            if let Some(tx) = &entry.commands {
                let _ = tx.send(MonitorCommand::Detach);
            }
            // Dropping the JoinHandle detaches the thread; it observes `Detach` on its
            // command channel and returns without touching the child.
            drop(entry.thread);
        }
    }
}

impl Drop for Supervisor {
    fn drop(&mut self) {
        self.detach_all();
    }
}

fn lock_status(shared: &Arc<Mutex<ProcessStatus>>) -> MutexGuard<'_, ProcessStatus> {
    shared.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn probe_ready(host: &str, port: u16, lifecycle: &Lifecycle) -> bool {
    let target = port::probe_host(host);
    match &lifecycle.readiness {
        ReadinessProbe::HttpOk => {
            matches!(http::get_status(target, port, &lifecycle.health_path, lifecycle.probe_timeout), Ok(200))
        }
        ReadinessProbe::JsonFieldTrue(field) => {
            let Ok((200, body)) = http::get_text(target, port, &lifecycle.health_path, lifecycle.probe_timeout) else {
                return false;
            };
            serde_json::from_str::<serde_json::Value>(&body)
                .ok()
                .and_then(|value| value.get(*field).and_then(serde_json::Value::as_bool))
                .unwrap_or(false)
        }
    }
}

/// Handles a monitor command. Returns `true` when monitoring must stop (detach).
fn apply_command(
    command: MonitorCommand,
    shared: &Arc<Mutex<ProcessStatus>>,
    pid: u32,
    lifecycle: &Lifecycle,
    stop_deadline: &mut Option<Instant>,
    kill_sent: &mut bool,
    restart_request: &mut Option<StartRequest>,
) -> bool {
    match command {
        MonitorCommand::Detach => true,
        MonitorCommand::Stop => {
            // An explicit stop cancels any pending restart (stop wins over restart).
            *restart_request = None;
            begin_stop(shared, pid, lifecycle, stop_deadline, kill_sent);
            false
        }
        MonitorCommand::Restart(request) => {
            // Store the new request first so the monitor respawns as soon as the old child
            // exits (also when a stop/restart was already in progress).
            *restart_request = Some(*request);
            begin_stop(shared, pid, lifecycle, stop_deadline, kill_sent);
            false
        }
    }
}

fn begin_stop(
    shared: &Arc<Mutex<ProcessStatus>>,
    pid: u32,
    lifecycle: &Lifecycle,
    stop_deadline: &mut Option<Instant>,
    kill_sent: &mut bool,
) {
    let mut st = lock_status(shared);
    match st.state {
        ProcessState::Starting | ProcessState::Running => {
            let _ = st.transition(ProcessState::Stopping);
            drop(st);
            terminate_process(pid);
            *stop_deadline = Some(Instant::now() + lifecycle.stop_grace);
            *kill_sent = false;
        }
        ProcessState::Stopping => {
            // Already stopping: keep the original deadline.
        }
        _ => {}
    }
}

fn monitor_thread(
    shared: Arc<Mutex<ProcessStatus>>,
    rx: Receiver<MonitorCommand>,
    ready_tx: Sender<Result<u32, String>>,
    first_request: StartRequest,
) {
    let child = match spawn_child(&first_request) {
        Ok(child) => {
            let pid = child.id();
            {
                let mut st = lock_status(&shared);
                st.pid = Some(pid);
                st.started_at = Some(Instant::now());
            }
            let _ = ready_tx.send(Ok(pid));
            child
        }
        Err(e) => {
            let _ = ready_tx.send(Err(e.to_string()));
            return;
        }
    };
    run_supervisor_loop(child, first_request, shared, rx, None);
}

/// Monitoring loop for a child spawned by this app. `restart_request` is a pending restart
/// carried over from an adopted process whose replacement child has just been spawned.
fn run_supervisor_loop(
    mut child: Child,
    mut request: StartRequest,
    shared: Arc<Mutex<ProcessStatus>>,
    rx: Receiver<MonitorCommand>,
    mut restart_request: Option<StartRequest>,
) {
    'attempt: loop {
        let lifecycle = request.lifecycle.clone();
        let pid = child.id();
        let spawn_time = Instant::now();
        let mut next_probe = spawn_time;
        let mut stop_deadline: Option<Instant> = None;
        let mut kill_sent = false;

        loop {
            // ---- Commands already queued ----
            loop {
                match rx.try_recv() {
                    Ok(command) => {
                        let detach = apply_command(
                            command,
                            &shared,
                            pid,
                            &lifecycle,
                            &mut stop_deadline,
                            &mut kill_sent,
                            &mut restart_request,
                        );
                        if detach {
                            return;
                        }
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return,
                }
            }

            // ---- Did the child exit? ----
            match child.try_wait() {
                Ok(Some(exit)) => {
                    let (code, signal) = exit_details(&exit);
                    let state = lock_status(&shared).state;
                    if state == ProcessState::Stopping {
                        if let Some(next) = restart_request.take() {
                            match spawn_child(&next) {
                                Ok(new_child) => {
                                    let new_pid = new_child.id();
                                    {
                                        let mut st = lock_status(&shared);
                                        let _ = st.transition(ProcessState::Starting);
                                        st.pid = Some(new_pid);
                                        st.host = next.host.clone();
                                        st.port = next.port;
                                        st.started_at = Some(Instant::now());
                                        st.ready_at = None;
                                        st.error = None;
                                        st.exit_code = None;
                                        st.signal = None;
                                    }
                                    child = new_child;
                                    request = next;
                                    continue 'attempt;
                                }
                                Err(e) => {
                                    let message = format!(
                                        "Failed to start {}: {e}",
                                        next.program.display()
                                    );
                                    let mut st = lock_status(&shared);
                                    let _ = st.transition(ProcessState::Error);
                                    st.pid = None;
                                    st.started_at = None;
                                    st.ready_at = None;
                                    st.error = Some(message);
                                    st.exit_code = None;
                                    st.signal = None;
                                    return;
                                }
                            }
                        } else {
                            let mut st = lock_status(&shared);
                            let _ = st.transition(ProcessState::Stopped);
                            st.pid = None;
                            st.started_at = None;
                            st.ready_at = None;
                            st.error = None;
                            st.exit_code = code;
                            st.signal = signal;
                            return;
                        }
                    } else {
                        // Unexpected exit while starting or running.
                        let message = unexpected_exit_message(code, signal, pid);
                        let mut st = lock_status(&shared);
                        let _ = st.transition(ProcessState::Error);
                        st.pid = None;
                        st.started_at = None;
                        st.ready_at = None;
                        st.error = Some(message);
                        st.exit_code = code;
                        st.signal = signal;
                        return;
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    let message = format!("Could not read the status of process {pid}: {e}");
                    let mut st = lock_status(&shared);
                    let _ = st.transition(ProcessState::Error);
                    st.pid = None;
                    st.started_at = None;
                    st.error = Some(message);
                    return;
                }
            }

            // ---- Timers: startup timeout, health probe, stop escalation ----
            let now = Instant::now();
            let timer_state = lock_status(&shared).state;
            match timer_state {
                ProcessState::Starting => {
                    if now.saturating_duration_since(spawn_time) >= lifecycle.startup_timeout {
                        kill_process(pid);
                        let _ = child.wait();
                        let message = format!(
                            "Startup timed out after {} s: {} did not report ready. The process was terminated.",
                            format_seconds(lifecycle.startup_timeout),
                            lifecycle.health_path
                        );
                        let mut st = lock_status(&shared);
                        let _ = st.transition(ProcessState::Error);
                        st.pid = None;
                        st.started_at = None;
                        st.ready_at = None;
                        st.error = Some(message);
                        st.exit_code = None;
                        st.signal = None;
                        return;
                    }
                    if now >= next_probe {
                        next_probe = now + lifecycle.probe_interval;
                        // Probe without holding the status lock (may block up to probe_timeout).
                        let ready = probe_ready(&request.host, request.port, &lifecycle);
                        let before_deadline =
                            Instant::now().saturating_duration_since(spawn_time) < lifecycle.startup_timeout;
                        if ready && before_deadline {
                            let mut st = lock_status(&shared);
                            if st.state == ProcessState::Starting {
                                let _ = st.transition(ProcessState::Running);
                                st.ready_at = Some(Instant::now());
                            }
                        }
                    }
                }
                ProcessState::Stopping
                    if !kill_sent && stop_deadline.is_some_and(|deadline| now >= deadline) =>
                {
                    // Grace period elapsed without a graceful exit: forced kill.
                    kill_process(pid);
                    kill_sent = true;
                }
                _ => {}
            }

            // ---- Wait until the next check or command ----
            let state = lock_status(&shared).state;
            let mut wait = MONITOR_POLL;
            match state {
                ProcessState::Starting => {
                    wait = wait.min(next_probe.saturating_duration_since(Instant::now()));
                    let deadline = spawn_time + lifecycle.startup_timeout;
                    wait = wait.min(deadline.saturating_duration_since(Instant::now()));
                }
                ProcessState::Stopping if !kill_sent => {
                    if let Some(deadline) = stop_deadline {
                        wait = wait.min(deadline.saturating_duration_since(Instant::now()));
                    }
                }
                _ => {}
            }
            let wait = wait.max(Duration::from_millis(2));
            match rx.recv_timeout(wait) {
                Ok(command) => {
                    let detach = apply_command(
                        command,
                        &shared,
                        pid,
                        &lifecycle,
                        &mut stop_deadline,
                        &mut kill_sent,
                        &mut restart_request,
                    );
                    if detach {
                        return;
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return,
            }
        }
    }
}

/// Monitoring loop for an adopted (externally started) process. It is not our child, so
/// liveness is polled with [`pid_alive`]; Stop escalates from the graceful signal to the
/// forced kill after the adapter grace period; Restart stops the adopted PID and then hands
/// over to [`run_supervisor_loop`] with the freshly spawned child.
fn adopted_monitor_thread(
    shared: Arc<Mutex<ProcessStatus>>,
    rx: Receiver<MonitorCommand>,
    pid: u32,
    lifecycle: Lifecycle,
    adopted_flag: Arc<AtomicBool>,
) {
    let mut stop_deadline: Option<Instant> = None;
    let mut kill_sent = false;
    let mut restart_request: Option<StartRequest> = None;

    loop {
        // ---- Commands already queued ----
        loop {
            match rx.try_recv() {
                Ok(MonitorCommand::Detach) => return,
                Ok(MonitorCommand::Stop) => {
                    restart_request = None;
                    begin_stop_adopted(&shared, pid, &lifecycle, &mut stop_deadline, &mut kill_sent);
                }
                Ok(MonitorCommand::Restart(request)) => {
                    restart_request = Some(*request);
                    begin_stop_adopted(&shared, pid, &lifecycle, &mut stop_deadline, &mut kill_sent);
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return,
            }
        }

        // ---- Did the process exit? ----
        if !pid_alive(pid) {
            if let Some(next) = restart_request.take() {
                match spawn_child(&next) {
                    Ok(new_child) => {
                        let new_pid = new_child.id();
                        {
                            let mut st = lock_status(&shared);
                            if st.state == ProcessState::Stopping {
                                let _ = st.transition(ProcessState::Starting);
                            } else {
                                st.state = ProcessState::Starting;
                            }
                            st.pid = Some(new_pid);
                            st.host = next.host.clone();
                            st.port = next.port;
                            st.started_at = Some(Instant::now());
                            st.ready_at = None;
                            st.error = None;
                            st.exit_code = None;
                            st.signal = None;
                        }
                        // From now on the entry supervises a child spawned by the app.
                        adopted_flag.store(false, Ordering::SeqCst);
                        run_supervisor_loop(new_child, next, shared, rx, None);
                        return;
                    }
                    Err(e) => {
                        let message = format!("Failed to start {}: {e}", next.program.display());
                        let mut st = lock_status(&shared);
                        if st.state == ProcessState::Stopping {
                            let _ = st.transition(ProcessState::Error);
                        } else {
                            st.state = ProcessState::Error;
                        }
                        st.pid = None;
                        st.started_at = None;
                        st.ready_at = None;
                        st.error = Some(message);
                        st.exit_code = None;
                        st.signal = None;
                        return;
                    }
                }
            }
            let state = lock_status(&shared).state;
            match state {
                ProcessState::Stopping => {
                    let mut st = lock_status(&shared);
                    let _ = st.transition(ProcessState::Stopped);
                    st.pid = None;
                    st.started_at = None;
                    st.ready_at = None;
                    st.error = None;
                    st.exit_code = None;
                    st.signal = None;
                }
                ProcessState::Running | ProcessState::Starting => {
                    let message = unexpected_exit_message(None, None, pid);
                    let mut st = lock_status(&shared);
                    let _ = st.transition(ProcessState::Error);
                    st.pid = None;
                    st.started_at = None;
                    st.ready_at = None;
                    st.error = Some(message);
                    st.exit_code = None;
                    st.signal = None;
                }
                _ => {}
            }
            return;
        }

        // ---- Stop escalation (grace → forced kill) ----
        let state = lock_status(&shared).state;
        if state == ProcessState::Stopping
            && !kill_sent
            && stop_deadline.is_some_and(|deadline| Instant::now() >= deadline)
        {
            force_stop_adopted(pid);
            kill_sent = true;
        }

        let wait = Duration::from_millis(100);
        match rx.recv_timeout(wait) {
            Ok(MonitorCommand::Detach) => return,
            Ok(MonitorCommand::Stop) => {
                restart_request = None;
                begin_stop_adopted(&shared, pid, &lifecycle, &mut stop_deadline, &mut kill_sent);
            }
            Ok(MonitorCommand::Restart(request)) => {
                restart_request = Some(*request);
                begin_stop_adopted(&shared, pid, &lifecycle, &mut stop_deadline, &mut kill_sent);
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return,
        }
    }
}

fn begin_stop_adopted(
    shared: &Arc<Mutex<ProcessStatus>>,
    pid: u32,
    lifecycle: &Lifecycle,
    stop_deadline: &mut Option<Instant>,
    kill_sent: &mut bool,
) {
    let mut st = lock_status(shared);
    match st.state {
        ProcessState::Starting | ProcessState::Running => {
            let _ = st.transition(ProcessState::Stopping);
            drop(st);
            terminate_adopted(pid);
            *stop_deadline = Some(Instant::now() + lifecycle.stop_grace);
            *kill_sent = false;
        }
        ProcessState::Stopping => {}
        _ => {}
    }
}

fn format_seconds(duration: Duration) -> String {
    let secs = duration.as_secs();
    if duration.subsec_millis() == 0 {
        secs.to_string()
    } else {
        format!("{:.1}", duration.as_secs_f64())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::Adapter;
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;

    /// Tiny HTTP server answering `/health` with 503 for the first `fail_first` requests and
    /// 200 afterwards. Used to drive the supervisor's readiness polling in unit tests.
    struct FakeHealth {
        port: u16,
        stop: Arc<AtomicBool>,
        hits: Arc<AtomicUsize>,
        thread: Option<JoinHandle<()>>,
    }

    impl FakeHealth {
        fn start(fail_first: usize) -> Self {
            use std::io::{Read, Write};
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let port = listener.local_addr().unwrap().port();
            let stop = Arc::new(AtomicBool::new(false));
            let hits = Arc::new(AtomicUsize::new(0));
            let stop_thread = Arc::clone(&stop);
            let hits_thread = Arc::clone(&hits);
            let thread = thread::spawn(move || {
                while !stop_thread.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let mut buf = [0u8; 256];
                            let _ = stream.read(&mut buf);
                            let n = hits_thread.fetch_add(1, Ordering::SeqCst);
                            let response: &[u8] = if n < fail_first {
                                b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            } else {
                                b"HTTP/1.1 200 OK\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}"
                            };
                            let _ = stream.write_all(response);
                            let _ = stream.flush();
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            });
            Self { port, stop, hits, thread: Some(thread) }
        }

        fn hits(&self) -> usize {
            self.hits.load(Ordering::SeqCst)
        }
    }

    impl Drop for FakeHealth {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
        }
    }

    #[cfg(unix)]
    fn fast_lifecycle(_port: u16) -> Lifecycle {
        Lifecycle {
            health_path: "/health".to_string(),
            readiness: ReadinessProbe::HttpOk,
            probe_interval: Duration::from_millis(40),
            probe_timeout: Duration::from_millis(120),
            startup_timeout: Duration::from_secs(5),
            stop_grace: Duration::from_millis(1500),
        }
    }

    #[cfg(unix)]
    fn sleep_request(id: &str, port: u16, lifecycle: Lifecycle) -> StartRequest {
        StartRequest {
            working_dir: None,
            env: Vec::new(),
            ..StartRequest::new(
                id,
                "/bin/sleep",
                vec!["30".to_string()],
                "127.0.0.1",
                port,
                lifecycle,
            )
        }
    }

    #[cfg(unix)]
    fn free_port() -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        port
    }

    #[cfg(unix)]
    fn wait_until(
        supervisor: &mut Supervisor,
        _id: &str,
        timeout: Duration,
        mut predicate: impl FnMut(&Supervisor) -> bool,
    ) -> bool {
        let start = Instant::now();
        loop {
            supervisor.reap();
            if predicate(supervisor) {
                return true;
            }
            if start.elapsed() >= timeout {
                return false;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    #[cfg(unix)]
    fn pid_alive(pid: u32) -> bool {
        // SAFETY: signal 0 only checks for existence of the process.
        unsafe { libc::kill(pid as i32, 0) == 0 }
    }

    #[cfg(unix)]
    fn wait_pid_gone(pid: u32, timeout: Duration) -> bool {
        let start = Instant::now();
        while start.elapsed() < timeout {
            if !pid_alive(pid) {
                return true;
            }
            thread::sleep(Duration::from_millis(10));
        }
        !pid_alive(pid)
    }

    #[test]
    fn state_machine_allows_only_specified_transitions() {
        use ProcessState::*;
        let allowed = [
            (Stopped, Starting),
            (Starting, Running),
            (Starting, Stopping),
            (Starting, Error),
            (Running, Stopping),
            (Running, Error),
            (Stopping, Stopped),
            (Stopping, Starting),
            (Stopping, Error),
            (Error, Starting),
            (Error, Stopped),
        ];
        let all = [Stopped, Starting, Running, Stopping, Error];
        for from in all {
            for to in all {
                assert_eq!(
                    from.can_transition_to(to),
                    allowed.contains(&(from, to)),
                    "{from} → {to}"
                );
            }
        }
        assert!(Starting.is_active() && Running.is_active() && Stopping.is_active());
        assert!(!Stopped.is_active() && !Error.is_active());
    }

    #[test]
    fn status_transition_enforces_state_machine_and_uptime() {
        let mut st = ProcessStatus::stopped("127.0.0.1", 8080);
        assert_eq!(st.state, ProcessState::Stopped);
        assert!(st.uptime().is_none());
        assert!(st.transition(ProcessState::Running).is_err());
        assert_eq!(st.state, ProcessState::Stopped, "illegal transition leaves state untouched");

        st.transition(ProcessState::Starting).unwrap();
        st.started_at = Some(Instant::now());
        let up = st.uptime().expect("starting process has an uptime");
        assert!(up < Duration::from_secs(5));

        st.transition(ProcessState::Running).unwrap();
        assert!(st.uptime().is_some());
        st.transition(ProcessState::Stopping).unwrap();
        st.transition(ProcessState::Stopped).unwrap();
        assert!(st.uptime().is_none());
        assert!(st.transition(ProcessState::Running).is_err());

        let err = st.transition(ProcessState::Starting);
        assert!(err.is_ok());
        let err = ProcessStatus::stopped("h", 1).transition(ProcessState::Error);
        assert_eq!(
            err,
            Err(InvalidTransition { from: ProcessState::Stopped, to: ProcessState::Error })
        );
        assert_eq!(ProcessState::Starting.to_string(), "starting");
    }

    #[test]
    fn uptime_formatting() {
        assert_eq!(format_uptime(Duration::from_secs(0)), "00:00:00");
        assert_eq!(format_uptime(Duration::from_secs(59)), "00:00:59");
        assert_eq!(format_uptime(Duration::from_secs(61)), "00:01:01");
        assert_eq!(format_uptime(Duration::from_secs(3723)), "01:02:03");
        assert_eq!(format_uptime(Duration::from_secs(86_400 + 3_661)), "1d 01:01:01");
    }

    #[test]
    fn signal_names_and_exit_messages() {
        assert_eq!(signal_name(9), "SIGKILL");
        assert_eq!(signal_name(15), "SIGTERM");
        assert_eq!(signal_name(999), "unknown signal");
        let msg = unexpected_exit_message(Some(3), None, 42);
        assert!(msg.contains("exit code 3") && msg.contains("PID 42"), "{msg}");
        let msg = unexpected_exit_message(None, Some(9), 42);
        assert!(msg.contains("signal 9") && msg.contains("SIGKILL"), "{msg}");
        let msg = unexpected_exit_message(None, None, 42);
        assert!(msg.contains("unexpectedly"), "{msg}");
    }

    #[test]
    fn spawn_failure_is_recorded_as_error_and_can_be_cleared() {
        let mut supervisor = Supervisor::new();
        let request = StartRequest::new(
            "ghost",
            "/definitely/not/a/real/binary",
            vec![],
            "127.0.0.1",
            8080,
            Lifecycle::default(),
        );
        let err = supervisor.start(request).unwrap_err();
        assert!(matches!(err, StartError::Spawn { .. }), "{err:?}");
        assert!(err.to_string().contains("Failed to start"), "{err}");
        let status = supervisor.status("ghost").expect("error entry is kept");
        assert_eq!(status.state, ProcessState::Error);
        assert!(status.pid.is_none());
        assert!(status.error.as_deref().unwrap_or("").contains("Failed to start"));
        assert!(status.uptime().is_none());

        // Unknown ids are simply stopped.
        assert_eq!(supervisor.state("unknown"), ProcessState::Stopped);
        assert_eq!(supervisor.stop("unknown"), StopOutcome::NotRunning);

        // Stop clears the error.
        assert_eq!(supervisor.stop("ghost"), StopOutcome::ResetError);
        supervisor.reap();
        assert_eq!(supervisor.state("ghost"), ProcessState::Stopped);
        assert!(supervisor.status("ghost").is_none());
    }

    #[test]
    fn default_lifecycle_matches_llama_cpp_spec() {
        let lc = Lifecycle::default();
        assert_eq!(lc.health_path, "/health");
        assert_eq!(lc.probe_interval, Duration::from_secs(2));
        assert_eq!(lc.startup_timeout, Duration::from_secs(120));
        assert_eq!(lc.stop_grace, Duration::from_secs(10));
        assert_eq!(crate::LlamaCppAdapter.lifecycle(), lc);
    }

    /// HTTP health server for JSON readiness tests: answers 200 with `model_ready:false`
    /// for the first `not_ready_first` requests, then `model_ready:true`.
    struct FakeJsonHealth {
        port: u16,
        stop: Arc<AtomicBool>,
        hits: Arc<AtomicUsize>,
        thread: Option<JoinHandle<()>>,
    }

    impl FakeJsonHealth {
        fn start(not_ready_first: usize) -> Self {
            use std::io::{Read, Write};
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let port = listener.local_addr().unwrap().port();
            let stop = Arc::new(AtomicBool::new(false));
            let hits = Arc::new(AtomicUsize::new(0));
            let stop_thread = Arc::clone(&stop);
            let hits_thread = Arc::clone(&hits);
            let thread = thread::spawn(move || {
                while !stop_thread.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let mut buf = [0u8; 256];
                            let _ = stream.read(&mut buf);
                            let n = hits_thread.fetch_add(1, Ordering::SeqCst);
                            let body = if n < not_ready_first {
                                r#"{"status":"healthy","model_ready":false}"#
                            } else {
                                r#"{"status":"healthy","model_ready":true}"#
                            };
                            let response = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            );
                            let _ = stream.write_all(response.as_bytes());
                            let _ = stream.flush();
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            });
            Self { port, stop, hits, thread: Some(thread) }
        }

        fn hits(&self) -> usize {
            self.hits.load(Ordering::SeqCst)
        }
    }

    impl Drop for FakeJsonHealth {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn json_readiness_waits_for_model_ready_true() {
        let _net = crate::port::test_net_lock();
        let health = FakeJsonHealth::start(2);
        let mut supervisor = Supervisor::new();
        let lc = Lifecycle {
            health_path: "/health".to_string(),
            readiness: ReadinessProbe::JsonFieldTrue("model_ready"),
            probe_interval: Duration::from_millis(30),
            probe_timeout: Duration::from_millis(100),
            startup_timeout: Duration::from_secs(5),
            stop_grace: Duration::from_secs(2),
        };
        let request = sleep_request("mlx", health.port, lc);
        supervisor.start(request).unwrap();
        assert!(wait_until(&mut supervisor, "mlx", Duration::from_secs(3), |s| {
            s.state("mlx") == ProcessState::Running
        }));
        assert!(health.hits() >= 3, "harness must wait for model_ready=true (hits: {})", health.hits());
        supervisor.stop("mlx");
    }

    #[cfg(unix)]
    #[test]
    fn health_polling_moves_starting_to_running() {
        let _net = crate::port::test_net_lock();
        let health = FakeHealth::start(2); // first two probes answer 503
        let mut supervisor = Supervisor::new();
        let lc = Lifecycle {
            probe_interval: Duration::from_millis(30),
            probe_timeout: Duration::from_millis(100),
            startup_timeout: Duration::from_secs(5),
            stop_grace: Duration::from_secs(2),
            ..Lifecycle::default()
        };
        let request = sleep_request("sleeper", health.port, lc);
        supervisor.start(request).unwrap();

        let status = supervisor.status("sleeper").unwrap();
        assert_eq!(status.state, ProcessState::Starting);
        let pid = status.pid.expect("pid assigned at spawn");
        assert!(status.started_at.is_some());
        assert!(status.ready_at.is_none());
        assert!(status.uptime().is_some());

        // Server answers 503 twice, then 200: the supervisor polls until ready.
        assert!(wait_until(&mut supervisor, "sleeper", Duration::from_secs(3), |s| {
            s.state("sleeper") == ProcessState::Running
        }));
        let status = supervisor.status("sleeper").unwrap();
        assert_eq!(status.state, ProcessState::Running);
        assert!(status.ready_at.is_some());
        assert_eq!(status.pid, Some(pid));
        assert!(health.hits() >= 3, "probes: {}", health.hits());

        // Start while active is rejected.
        let again = sleep_request("sleeper", health.port, Lifecycle::default());
        assert_eq!(supervisor.start(again), Err(StartError::AlreadyActive(ProcessState::Running)));

        // Graceful stop kills /bin/sleep on SIGTERM quickly.
        let started = Instant::now();
        assert_eq!(supervisor.stop("sleeper"), StopOutcome::Stopping);
        assert!(wait_until(&mut supervisor, "sleeper", Duration::from_secs(3), |s| {
            s.state("sleeper") == ProcessState::Stopped
        }));
        assert!(started.elapsed() < Duration::from_secs(2), "stop took {:?}", started.elapsed());
        assert!(wait_pid_gone(pid, Duration::from_secs(2)));
        supervisor.reap();
        assert!(supervisor.status("sleeper").is_none());
    }

    #[cfg(unix)]
    #[test]
    fn stop_escalates_to_forced_kill_after_grace() {
        let _net = crate::port::test_net_lock();
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("stubborn.sh");
        let ready = dir.path().join("ready");
        // Ignores SIGTERM, then touches the ready file so the test knows the trap is armed.
        std::fs::write(
            &script,
            "#!/bin/sh\ntrap '' TERM\n: > \"$1\"\nwhile true; do sleep 1; done\n",
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

        let mut supervisor = Supervisor::new();
        let port = free_port();
        let lc = Lifecycle {
            probe_interval: Duration::from_millis(50),
            probe_timeout: Duration::from_millis(100),
            startup_timeout: Duration::from_secs(10),
            stop_grace: Duration::from_millis(450),
            ..Lifecycle::default()
        };
        let request = StartRequest::new(
            "stubborn",
            &script,
            vec![ready.to_string_lossy().into_owned()],
            "127.0.0.1",
            port,
            lc,
        );
        supervisor.start(request).unwrap();
        let pid = supervisor.status("stubborn").unwrap().pid.unwrap();
        assert_eq!(supervisor.state("stubborn"), ProcessState::Starting);
        let armed = Instant::now();
        while !ready.exists() {
            assert!(armed.elapsed() < Duration::from_secs(3), "helper script did not arm its trap");
            thread::sleep(Duration::from_millis(5));
        }

        let stop_started = Instant::now();
        assert_eq!(supervisor.stop("stubborn"), StopOutcome::Stopping);
        assert!(wait_until(&mut supervisor, "stubborn", Duration::from_millis(100), |s| {
            s.state("stubborn") == ProcessState::Stopping
        }));
        // Still alive inside the grace period: SIGTERM is ignored.
        thread::sleep(Duration::from_millis(200));
        assert_eq!(supervisor.state("stubborn"), ProcessState::Stopping);
        assert!(pid_alive(pid), "must not be killed before the grace period ends");

        // After the grace period the forced kill takes it down.
        assert!(wait_until(&mut supervisor, "stubborn", Duration::from_secs(5), |s| {
            s.state("stubborn") == ProcessState::Stopped
        }));
        let elapsed = stop_started.elapsed();
        assert!(elapsed >= Duration::from_millis(400), "killed too early: {elapsed:?}");
        assert!(elapsed < Duration::from_secs(4), "took too long: {elapsed:?}");
        assert!(wait_pid_gone(pid, Duration::from_secs(2)));
    }

    #[cfg(unix)]
    #[test]
    fn startup_timeout_terminates_process_and_reports_error() {
        let _net = crate::port::test_net_lock();
        let mut supervisor = Supervisor::new();
        let port = free_port();
        let lc = Lifecycle {
            probe_interval: Duration::from_millis(30),
            probe_timeout: Duration::from_millis(80),
            startup_timeout: Duration::from_millis(350),
            stop_grace: Duration::from_millis(800),
            ..Lifecycle::default()
        };
        let request = sleep_request("slow", port, lc);
        supervisor.start(request).unwrap();
        let pid = supervisor.status("slow").unwrap().pid.unwrap();

        assert!(wait_until(&mut supervisor, "slow", Duration::from_secs(4), |s| {
            s.state("slow") == ProcessState::Error
        }));
        let status = supervisor.status("slow").unwrap();
        assert!(status.error.as_deref().unwrap_or("").contains("timed out"), "{:?}", status.error);
        assert!(status.pid.is_none());
        assert!(status.ready_at.is_none());
        assert!(wait_pid_gone(pid, Duration::from_secs(2)), "timed-out process must be terminated");
    }

    #[cfg(unix)]
    #[test]
    fn abnormal_exit_records_exit_code() {
        let _net = crate::port::test_net_lock();
        let mut supervisor = Supervisor::new();
        let port = free_port();
        let lc = Lifecycle {
            probe_interval: Duration::from_millis(40),
            probe_timeout: Duration::from_millis(80),
            startup_timeout: Duration::from_secs(5),
            stop_grace: Duration::from_millis(500),
            ..Lifecycle::default()
        };
        let request = StartRequest::new(
            "crasher",
            "/bin/sh",
            vec!["-c".to_string(), "sleep 0.35; exit 3".to_string()],
            "127.0.0.1",
            port,
            lc,
        );
        supervisor.start(request).unwrap();
        assert_eq!(supervisor.state("crasher"), ProcessState::Starting);

        assert!(wait_until(&mut supervisor, "crasher", Duration::from_secs(4), |s| {
            s.state("crasher") == ProcessState::Error
        }));
        let status = supervisor.status("crasher").unwrap();
        assert_eq!(status.exit_code, Some(3));
        assert_eq!(status.signal, None);
        assert!(status.error.as_deref().unwrap_or("").contains("exit code 3"), "{:?}", status.error);
        assert!(status.pid.is_none());
        assert!(status.uptime().is_none());

        // The error entry stays until cleared; clearing goes back to stopped.
        assert_eq!(supervisor.stop("crasher"), StopOutcome::ResetError);
        supervisor.reap();
        assert_eq!(supervisor.state("crasher"), ProcessState::Stopped);
    }

    #[cfg(unix)]
    #[test]
    fn restart_stops_then_starts_with_a_new_pid() {
        let _net = crate::port::test_net_lock();
        let health = FakeHealth::start(0);
        let mut supervisor = Supervisor::new();
        let lc = Lifecycle {
            probe_interval: Duration::from_millis(30),
            probe_timeout: Duration::from_millis(100),
            startup_timeout: Duration::from_secs(5),
            stop_grace: Duration::from_secs(2),
            ..Lifecycle::default()
        };
        let request = sleep_request("restartable", health.port, lc.clone());
        supervisor.start(request.clone()).unwrap();
        let first_pid = supervisor.status("restartable").unwrap().pid.unwrap();
        assert!(wait_until(&mut supervisor, "restartable", Duration::from_secs(3), |s| {
            s.state("restartable") == ProcessState::Running
        }));

        supervisor.restart(request).unwrap();
        // The old process exits, then a new one is spawned with a different PID.
        assert!(wait_until(&mut supervisor, "restartable", Duration::from_secs(4), |s| {
            s.status("restartable").is_some_and(|st| st.pid.is_some_and(|p| p != first_pid))
        }));
        let second_pid = supervisor.status("restartable").unwrap().pid.unwrap();
        assert_ne!(first_pid, second_pid);
        assert!(wait_pid_gone(first_pid, Duration::from_secs(2)), "old process must be gone");
        assert!(wait_until(&mut supervisor, "restartable", Duration::from_secs(3), |s| {
            s.state("restartable") == ProcessState::Running
        }));

        assert_eq!(supervisor.stop("restartable"), StopOutcome::Stopping);
        assert!(wait_until(&mut supervisor, "restartable", Duration::from_secs(3), |s| {
            s.state("restartable") == ProcessState::Stopped
        }));
        assert!(wait_pid_gone(second_pid, Duration::from_secs(2)));
    }

    #[cfg(unix)]
    #[test]
    fn detach_all_leaves_children_running() {
        let _net = crate::port::test_net_lock();
        let mut supervisor = Supervisor::new();
        let port = free_port();
        let request = sleep_request("keepalive", port, fast_lifecycle(port));
        supervisor.start(request).unwrap();
        let pid = supervisor.status("keepalive").unwrap().pid.unwrap();

        supervisor.detach_all();
        assert!(supervisor.status("keepalive").is_none());
        thread::sleep(Duration::from_millis(250));
        assert!(pid_alive(pid), "detach_all must never terminate the child");

        // Clean up the intentionally orphaned helper process. Nobody is monitoring it any
        // more, so the test reaps it itself (in the app the child is reaped by the OS when
        // the app exits).
        kill_process(pid);
        let reaped = {
            let mut status = 0;
            // SAFETY: waiting for our own child pid; no memory is written besides `status`.
            unsafe { libc::waitpid(pid as i32, &mut status, 0) }
        };
        assert_eq!(reaped, pid as i32);
        assert!(!pid_alive(pid));
    }

    #[test]
    fn detached_spawn_gets_own_process_group() {
        #[cfg(unix)]
        {
            let _net = crate::port::test_net_lock();
            // `ps -o pgid= -p PID` reports the process group id; with setsid() it equals the PID.
            let mut supervisor = Supervisor::new();
            let port = free_port();
            let request = sleep_request("pgid", port, fast_lifecycle(port));
            supervisor.start(request).unwrap();
            let pid = supervisor.status("pgid").unwrap().pid.unwrap();
            let out = Command::new("ps")
                .args(["-o", "pgid=", "-p", &pid.to_string()])
                .output()
                .unwrap();
            let pgid: u32 = String::from_utf8_lossy(&out.stdout).trim().parse().unwrap();
            assert_eq!(pgid, pid, "detached child must be its own process group leader");
            kill_process(pid);
            assert!(wait_pid_gone(pid, Duration::from_secs(2)));
            let _ = &mut supervisor;
        }
    }

    // -----------------------------------------------------------------------------------
    // D3: adoption of externally started processes
    // -----------------------------------------------------------------------------------

    #[cfg(unix)]
    fn spawn_external_sleep() -> Child {
        Command::new("/bin/sleep")
            .arg("60")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn external sleep")
    }

    #[cfg(unix)]
    fn adopt_request(id: &str, pid: u32, port: u16, started_at_unix: Option<u64>) -> AdoptRequest {
        AdoptRequest {
            id: id.to_string(),
            pid,
            host: "127.0.0.1".to_string(),
            port,
            started_at_unix,
            lifecycle: fast_lifecycle(port),
        }
    }

    #[cfg(unix)]
    #[test]
    fn adopt_external_process_tracks_running_stop_and_forget() {
        let mut child = spawn_external_sleep();
        let pid = child.id();
        let port = free_port();
        let mut supervisor = Supervisor::new();

        // Uptime is derived from the process start time (epoch seconds) when known.
        let now_unix = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
        supervisor.adopt(adopt_request("ext", pid, port, Some(now_unix.saturating_sub(5)))).unwrap();
        let status = supervisor.status("ext").expect("adopted entry");
        assert_eq!(status.state, ProcessState::Running);
        assert_eq!(status.pid, Some(pid));
        assert_eq!(status.host, "127.0.0.1");
        assert_eq!(status.port, port);
        assert!(status.ready_at.is_some());
        assert!(status.uptime().unwrap() >= Duration::from_secs(4), "uptime counts from process start");
        assert!(supervisor.is_adopted("ext"));
        assert!(super::pid_alive(pid));

        // Adopting the same id again while active is rejected; an active process is kept.
        assert_eq!(
            supervisor.adopt(adopt_request("ext", pid, port, None)),
            Err(AdoptError::AlreadyActive(ProcessState::Running))
        );

        // forget() drops an adopted entry WITHOUT signalling the process.
        assert!(supervisor.forget("ext"));
        assert!(supervisor.status("ext").is_none());
        assert!(!supervisor.is_adopted("ext"));
        assert!(super::pid_alive(pid), "forget must not kill the adopted process");
        assert!(!supervisor.forget("ext"), "nothing left to forget");

        // Re-adopt and stop: SIGTERM terminates the external process and the monitor reports
        // Stopping → Stopped.
        supervisor.adopt(adopt_request("ext", pid, port, None)).unwrap();
        assert_eq!(supervisor.stop("ext"), StopOutcome::Stopping);
        assert!(wait_until(&mut supervisor, "ext", Duration::from_secs(5), |s| {
            s.state("ext") == ProcessState::Stopped
        }));
        let reaped = child.wait().expect("reap external sleep");
        assert!(reaped.success() || reaped.code().is_none(), "stopped by signal: {reaped:?}");
        assert!(wait_pid_gone(pid, Duration::from_secs(2)));

        // A PID that no longer exists cannot be adopted.
        assert_eq!(
            supervisor.adopt(adopt_request("gone", pid, port, None)),
            Err(AdoptError::NotRunning(pid))
        );

        // Entries supervising app-spawned children are never forgotten.
        let owned_port = free_port();
        supervisor.start(sleep_request("owned", owned_port, fast_lifecycle(owned_port))).unwrap();
        assert!(!supervisor.is_adopted("owned"));
        assert!(!supervisor.forget("owned"));
        assert_eq!(supervisor.state("owned"), ProcessState::Starting);
        supervisor.stop("owned");
        assert!(wait_until(&mut supervisor, "owned", Duration::from_secs(5), |s| {
            s.state("owned") == ProcessState::Stopped
        }));
    }

    #[cfg(unix)]
    #[test]
    fn adopted_process_external_death_is_error_and_restart_spawns_a_child() {
        let health = FakeHealth::start(0);
        let port = health.port;
        let mut supervisor = Supervisor::new();

        // External death → Error with the PID in the message; Stop clears the error.
        let mut child = spawn_external_sleep();
        let pid = child.id();
        supervisor.adopt(adopt_request("ext", pid, port, None)).unwrap();
        // SAFETY: plain kill(2) of a child started by this test.
        unsafe {
            libc::kill(pid as i32, libc::SIGKILL);
        }
        let _ = child.wait();
        assert!(wait_until(&mut supervisor, "ext", Duration::from_secs(3), |s| {
            s.state("ext") == ProcessState::Error
        }));
        let status = supervisor.status("ext").unwrap();
        assert!(status.error.as_deref().unwrap_or_default().contains(&pid.to_string()), "{:?}", status.error);
        assert_eq!(status.pid, None);
        assert_eq!(supervisor.stop("ext"), StopOutcome::ResetError);
        supervisor.reap();
        assert_eq!(supervisor.state("ext"), ProcessState::Stopped);

        // Restart of an adopted process: the external PID is stopped gracefully and a fresh
        // child spawned from the request is supervised (health probe → Running).
        let mut child2 = spawn_external_sleep();
        let pid2 = child2.id();
        supervisor.adopt(adopt_request("ext", pid2, port, None)).unwrap();
        let request = sleep_request("ext", port, fast_lifecycle(port));
        supervisor.restart(request).expect("restart adopted process");
        assert!(wait_until(&mut supervisor, "ext", Duration::from_secs(5), |s| {
            s.status("ext").is_some_and(|st| st.pid.is_some_and(|p| p != pid2))
        }));
        let new_pid = supervisor.status("ext").unwrap().pid.unwrap();
        let _ = child2.wait();
        assert!(wait_pid_gone(pid2, Duration::from_secs(2)), "old external process should be gone");
        assert!(wait_until(&mut supervisor, "ext", Duration::from_secs(5), |s| {
            s.state("ext") == ProcessState::Running
        }));
        // The entry now supervises a real child: forget() must not detach/touch it.
        assert!(!supervisor.is_adopted("ext"));
        assert!(!supervisor.forget("ext"));
        assert_eq!(supervisor.state("ext"), ProcessState::Running);
        assert!(super::pid_alive(new_pid));
        assert_eq!(supervisor.stop("ext"), StopOutcome::Stopping);
        assert!(wait_until(&mut supervisor, "ext", Duration::from_secs(5), |s| {
            s.state("ext") == ProcessState::Stopped
        }));
        assert!(wait_pid_gone(new_pid, Duration::from_secs(2)));
    }

    #[cfg(unix)]
    #[test]
    fn adopted_zombie_is_treated_as_dead() {
        // `/bin/sh -c 'exit 0'` exits immediately; without reaping it becomes a zombie. The
        // liveness check must treat it as dead so adopted monitors do not hang.
        let mut child = Command::new("/bin/sh")
            .args(["-c", "exit 0"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let pid = child.id();
        let start = Instant::now();
        while super::pid_alive(pid) && start.elapsed() < Duration::from_secs(3) {
            thread::sleep(Duration::from_millis(10));
        }
        // Either reaped-by-nothing (zombie) or gone: pid_alive must be false while the
        // Child handle has not been waited yet.
        assert!(!super::pid_alive(pid), "exited child (zombie until waited) must not count as alive");
        let _ = child.wait();
    }
}
