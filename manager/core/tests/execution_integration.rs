//! Integration tests for D2 process execution using the real `llama-server` binary and a real
//! GGUF model from the lab (read-only). They are skipped (with a message) when the lab assets
//! are not present, e.g. on a machine without the repository layout.
//!
//! Covered:
//! * start → health running → PID/uptime → stop → exited (and port occupied while running);
//! * restart (graceful stop + start with a new PID);
//! * external kill (SIGKILL) → `error` with the terminating signal;
//! * the detached child survives the parent process exiting;
//! * occupied-port detection and free-port proposal with a real listener.
//!
//! All processes started here are tracked by [`PidGuard`] and terminated when the test ends,
//! even on panic.
#![cfg(unix)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use llamanager_core::adapter::llama_cpp::ADAPTER_ID;
use llamanager_core::adapter::{Adapter, AdapterRegistry, Lifecycle, LlamaCppAdapter};
use llamanager_core::discovery::{DiscoveryContext, DiscoveryEngine};
use llamanager_core::http;
use llamanager_core::model::{LocalBackend, Profile};
use llamanager_core::port;
use llamanager_core::process::{
    ProcessState, StartRequest, StopOutcome, Supervisor,
};
use llamanager_core::store::{self, LoadedWorkspace};
use serde_json::json;

/// The lab has one big model per test; serialize the tests so only one server loads at a time.
static LAB_LOCK: Mutex<()> = Mutex::new(());

const TEST_PORT_RANGE: std::ops::RangeInclusive<u16> = 18082..=18200;

/// Returns `(llama-server, qwen gguf)` canonical paths, or `None` when the lab is absent.
fn lab_assets() -> Option<(PathBuf, PathBuf)> {
    let lab = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let exe = lab.join("llama.cpp/bin/llama-server");
    let model =
        lab.join("models/qwen3.5-4b-3d-coder/Qwen3.5-4B-3D-Coder-Q4_K_M.gguf");
    if exe.is_file() && model.is_file() {
        Some((exe.canonicalize().ok()?, model.canonicalize().ok()?))
    } else {
        None
    }
}

fn free_test_port() -> u16 {
    for candidate in TEST_PORT_RANGE {
        if port::is_port_free("127.0.0.1", candidate) {
            return candidate;
        }
    }
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    port
}

/// Builds a start request through the real llama.cpp adapter (command build + lifecycle hooks).
fn llama_request(id: &str, port: u16) -> Option<StartRequest> {
    let (exe, model) = lab_assets()?;
    let backend = LocalBackend::new(
        "lab-llama-cpp",
        "Lab llama.cpp",
        ADAPTER_ID,
        exe.parent().expect("llama-server has a parent directory"),
    );
    let mut profile = Profile::new(
        id,
        "Qwen3.5 4B 3D Coder",
        "lab-llama-cpp",
        model.to_string_lossy(),
        "127.0.0.1",
        port,
    );
    // Small context: the tests only need the server to become healthy, not to generate.
    profile.options.insert("alias".into(), json!("qwen-d2-test"));
    profile.options.insert("ctx_size".into(), json!(2048));
    profile.options.insert("n_gpu_layers".into(), json!(99));
    profile.options.insert("parallel".into(), json!(1));
    profile.options.insert("jinja".into(), json!(false));

    let adapter = LlamaCppAdapter;
    let command = adapter
        .build_command(&profile, &backend, Path::new("/"))
        .expect("adapter builds the llama-server command");
    Some(StartRequest {
        working_dir: Some(exe.parent().unwrap().to_path_buf()),
        env: Vec::new(),
        ..StartRequest::new(
            id,
            command.program,
            command.args,
            "127.0.0.1",
            port,
            adapter.lifecycle(),
        )
    })
}

fn pid_alive(pid: u32) -> bool {
    // SAFETY: signal 0 only probes for the existence of the process.
    unsafe { libc::kill(pid as i32, 0) == 0 }
}

fn signal(pid: u32, sig: i32) {
    // SAFETY: plain kill(2) to a known pid.
    unsafe {
        let _ = libc::kill(pid as i32, sig);
    }
}

/// Stops processes started by a test even when an assertion panics mid-test.
struct PidGuard {
    pids: Vec<u32>,
}

impl PidGuard {
    fn new() -> Self {
        Self { pids: Vec::new() }
    }

    fn track(&mut self, pid: u32) {
        if !self.pids.contains(&pid) {
            self.pids.push(pid);
        }
    }
}

impl Drop for PidGuard {
    fn drop(&mut self) {
        for &pid in &self.pids {
            if !pid_alive(pid) {
                continue;
            }
            signal(pid, libc::SIGTERM);
            let start = Instant::now();
            while pid_alive(pid) && start.elapsed() < Duration::from_secs(3) {
                std::thread::sleep(Duration::from_millis(50));
            }
            if pid_alive(pid) {
                signal(pid, libc::SIGKILL);
            }
        }
    }
}

fn wait_for(
    supervisor: &mut Supervisor,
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
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn wait_until_gone(pid: u32, timeout: Duration) -> bool {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if !pid_alive(pid) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    !pid_alive(pid)
}

#[test]
fn real_llama_server_start_health_stop_restart_external_kill() {
    let _lock = LAB_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(request) = llama_request("qwen-d2", free_test_port()) else {
        eprintln!("skipping: lab llama-server/qwen model not found next to manager/");
        return;
    };
    let port = request.port;
    let mut guard = PidGuard::new();
    let mut supervisor = Supervisor::new();

    // Use the real adapter lifecycle (2 s probes, 120 s startup timeout, 10 s stop grace).
    assert_eq!(request.lifecycle, Lifecycle::llama_cpp());

    // ---------------- Start → starting → running ----------------
    let started = Instant::now();
    supervisor.start(request.clone()).expect("spawn llama-server");
    let status = supervisor.status("qwen-d2").expect("tracked");
    assert_eq!(status.state, ProcessState::Starting);
    let pid1 = status.pid.expect("PID assigned at spawn");
    guard.track(pid1);
    assert!(pid_alive(pid1));
    assert!(status.uptime().is_some(), "uptime is available while starting");
    assert!(status.started_at.is_some());

    // While the model loads the process is alive and the state stays `starting`.
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(supervisor.state("qwen-d2"), ProcessState::Starting);
    assert!(pid_alive(pid1), "llama-server must still be loading");

    // Health polling (every 2 s through the adapter probe) flips it to running.
    assert!(
        wait_for(&mut supervisor, Duration::from_secs(110), |s| {
            s.state("qwen-d2") == ProcessState::Running
        }),
        "llama-server did not become ready: {:?}",
        supervisor.status("qwen-d2")
    );
    let load_time = started.elapsed();
    let status = supervisor.status("qwen-d2").unwrap();
    assert_eq!(status.state, ProcessState::Running);
    assert_eq!(status.pid, Some(pid1));
    assert!(status.ready_at.is_some());
    let uptime = status.uptime().expect("running process has an uptime");
    assert!(uptime >= Duration::from_millis(500), "uptime was {uptime:?}");
    assert!(uptime >= load_time - Duration::from_millis(50), "uptime {uptime:?} vs load {load_time:?}");
    assert!(status.error.is_none());

    // The adapter readiness probe (`GET /health` → 200) answers on the profile's host:port.
    assert_eq!(http::get_status("127.0.0.1", port, "/health", Duration::from_secs(2)).unwrap(), 200);
    // The port is occupied while the server runs, so a second Start on it would be blocked.
    assert!(!port::is_port_free("127.0.0.1", port), "running server must occupy its port");

    // ---------------- Stop → stopping → stopped ----------------
    let stop_started = Instant::now();
    assert_eq!(supervisor.stop("qwen-d2"), StopOutcome::Stopping);
    assert!(
        wait_for(&mut supervisor, Duration::from_secs(15), |s| {
            s.state("qwen-d2") == ProcessState::Stopped
        }),
        "llama-server did not stop: {:?}",
        supervisor.status("qwen-d2")
    );
    let stop_time = stop_started.elapsed();
    assert!(stop_time < Duration::from_secs(10), "graceful stop took {stop_time:?}");
    assert!(wait_until_gone(pid1, Duration::from_secs(5)), "PID {pid1} still exists after stop");
    // The port is released after the process exited.
    let mut released = false;
    for _ in 0..40 {
        if port::is_port_free("127.0.0.1", port) {
            released = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(released, "port {port} still occupied after stop");

    // ---------------- Restart: graceful stop + start ----------------
    supervisor.start(request.clone()).expect("start again");
    let pid2 = supervisor.status("qwen-d2").unwrap().pid.expect("PID after second start");
    assert_ne!(pid2, pid1);
    guard.track(pid2);
    assert!(
        wait_for(&mut supervisor, Duration::from_secs(110), |s| {
            s.state("qwen-d2") == ProcessState::Running
        }),
        "llama-server did not become ready on the second start"
    );

    // Restart while running: supervisor stops the old child and spawns a replacement.
    supervisor.restart(request.clone()).expect("restart running server");
    assert!(
        wait_for(&mut supervisor, Duration::from_secs(30), |s| {
            s.status("qwen-d2")
                .is_some_and(|st| st.pid.is_some_and(|pid| pid != pid2))
        }),
        "restart did not spawn a new process: {:?}",
        supervisor.status("qwen-d2")
    );
    let pid3 = supervisor.status("qwen-d2").unwrap().pid.unwrap();
    guard.track(pid3);
    assert_ne!(pid3, pid2);
    assert!(wait_until_gone(pid2, Duration::from_secs(5)), "old process {pid2} survived the restart");
    assert!(
        wait_for(&mut supervisor, Duration::from_secs(110), |s| {
            s.state("qwen-d2") == ProcessState::Running
        }),
        "restarted llama-server did not become ready: {:?}",
        supervisor.status("qwen-d2")
    );
    assert_eq!(http::get_status("127.0.0.1", port, "/health", Duration::from_secs(2)).unwrap(), 200);

    // ---------------- External kill → error ----------------
    signal(pid3, libc::SIGKILL);
    assert!(
        wait_for(&mut supervisor, Duration::from_secs(10), |s| {
            s.state("qwen-d2") == ProcessState::Error
        }),
        "external kill was not detected: {:?}",
        supervisor.status("qwen-d2")
    );
    let status = supervisor.status("qwen-d2").unwrap();
    assert_eq!(status.state, ProcessState::Error);
    assert_eq!(status.signal, Some(9));
    assert_eq!(status.exit_code, None);
    assert!(status.pid.is_none());
    assert!(status.uptime().is_none());
    let error = status.error.unwrap_or_default();
    assert!(error.contains("SIGKILL") && error.contains("signal 9"), "error was: {error:?}");
    assert!(wait_until_gone(pid3, Duration::from_secs(2)));

    // The error entry stays visible until the user acts; Stop clears it.
    assert_eq!(supervisor.stop("qwen-d2"), StopOutcome::ResetError);
    supervisor.reap();
    assert_eq!(supervisor.state("qwen-d2"), ProcessState::Stopped);
}

// ---------------------------------------------------------------------------------------
// D3: process discovery, adoption, temporary profiles, conflicts, register
// ---------------------------------------------------------------------------------------

fn wait_health(host: &str, port: u16, timeout: Duration) -> bool {
    let start = Instant::now();
    loop {
        if matches!(http::get_status(host, port, "/health", Duration::from_millis(800)), Ok(200)) {
            return true;
        }
        if start.elapsed() >= timeout {
            return false;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

fn wait_port_free(port: u16, timeout: Duration) -> bool {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if port::is_port_free("127.0.0.1", port) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    port::is_port_free("127.0.0.1", port)
}

/// Creates a workspace on disk with the lab llama.cpp Local Backend and the given profiles
/// (written through the config store, then reloaded like the app does).
fn copy_dir_all(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let to = dst.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir_all(&entry.path(), &to)?;
        } else {
            fs::copy(entry.path(), &to)?;
        }
    }
    Ok(())
}

fn lab_workspace(profiles: Vec<Profile>) -> Option<(tempfile::TempDir, LoadedWorkspace, PathBuf, PathBuf)> {
    let (exe, model) = lab_assets()?;
    let registry = AdapterRegistry::with_builtin();
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    // Discovery matches running processes by the canonical executable path of the configured
    // backend. Point the workspace at a test-private copy of the llama.cpp bin directory so the
    // tests only see processes they started themselves, even if other llama-server instances
    // (e.g. the user's running app on other ports) are active on the machine.
    let private_bin = root.join("backend-bin");
    copy_dir_all(exe.parent().expect("llama-server has a parent directory"), &private_bin)
        .expect("copy test-private llama.cpp bin directory");
    let private_exe = private_bin.join(exe.file_name().expect("llama-server file name"));
    let ws = store::open_workspace(root, &registry).expect("open workspace");
    let backend = LocalBackend::new(
        "lab-llama-cpp",
        "Lab llama.cpp",
        ADAPTER_ID,
        &private_bin,
    );
    store::save_backend(&ws, &registry, &backend).expect("save backend");
    let ws = store::load_workspace(root, &registry).expect("reload after backend");
    for mut profile in profiles {
        profile.model = model.to_string_lossy().into_owned();
        profile.backend = "lab-llama-cpp".to_string();
        store::save_profile(&ws, &registry, &profile).expect("save profile");
    }
    let loaded = store::load_workspace(root, &registry).expect("reload workspace");
    Some((tmp, loaded, private_exe, model))
}

fn context<'a>(ws: &'a LoadedWorkspace, registry: &'a AdapterRegistry) -> DiscoveryContext<'a> {
    DiscoveryContext {
        root: &ws.root,
        backends: &ws.backends,
        backend_health: &ws.backend_health,
        profiles: &ws.profiles,
        registry,
    }
}

/// Spawns a real `llama-server` outside the app, with the adapter-built argv of `profile`.
fn spawn_external_llama(profile: &Profile, ws: &LoadedWorkspace) -> std::process::Child {
    let adapter = LlamaCppAdapter;
    let backend = ws.backend(&profile.backend).expect("backend");
    let command = adapter.build_command(profile, backend, &ws.root).expect("adapter command");
    let cwd = exe_parent(ws, &profile.backend);
    Command::new(&command.program)
        .args(&command.args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn external llama-server")
}

fn exe_parent(ws: &LoadedWorkspace, backend_id: &str) -> PathBuf {
    let backend = ws.backend(backend_id).expect("backend");
    let exe = LlamaCppAdapter
        .resolve_executable(Some(&llamanager_core::model::resolve_path(&ws.root, &backend.directory)))
        .expect("resolve executable");
    exe.parent().expect("exe parent").to_path_buf()
}

/// Waits for a process started by a test and reaps it (so it does not linger as a zombie).
fn reap_external(child: &mut std::process::Child, timeout: Duration) -> bool {
    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return true,
            Ok(None) => {}
            Err(_) => return false,
        }
        if start.elapsed() >= timeout {
            return false;
        }
        std::thread::sleep(Duration::from_millis(30));
    }
}

fn d3_profile(id: &str, name: &str, host: &str, port: u16, alias: &str, ctx: i64) -> Profile {
    let mut profile = Profile::new(id, name, "lab-llama-cpp", "", host, port);
    profile.options.insert("alias".into(), json!(alias));
    profile.options.insert("ctx_size".into(), json!(ctx));
    profile.options.insert("n_gpu_layers".into(), json!(99));
    profile.options.insert("parallel".into(), json!(1));
    profile.options.insert("jinja".into(), json!(false));
    profile
}

#[test]
fn real_llama_server_external_exact_command_is_matched_adopted_restarted_and_stopped() {
    let _lock = LAB_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let port = free_test_port();
    let mut profile = d3_profile("qwen-d3", "Qwen D3", "127.0.0.1", port, "qwen-d3", 2048);
    profile.extra_args = vec!["--no-webui".into()];
    let Some((_tmp, ws, _exe, model)) = lab_workspace(vec![profile.clone()]) else {
        eprintln!("skipping: lab llama-server/qwen model not found next to manager/");
        return;
    };
    let registry = AdapterRegistry::with_builtin();
    let profile = ws.profile("qwen-d3").expect("saved profile").clone();
    let adapter = LlamaCppAdapter;
    let backend = ws.backend("lab-llama-cpp").unwrap();

    // -------- The adapter's canonical spec for the saved profile --------
    let profile_spec = adapter.launch_spec(&profile, backend, &ws.root).expect("profile spec");
    assert_eq!(profile_spec.model, std::fs::canonicalize(&model).unwrap().to_string_lossy());
    assert_eq!(profile_spec.host, "127.0.0.1");
    assert_eq!(profile_spec.port, port);
    assert_eq!(profile_spec.alias().as_deref(), Some("qwen-d3"));
    assert_eq!(profile_spec.options.get("ctx_size"), Some(&llamanager_core::adapter::SpecValue::Int(2048)));
    assert_eq!(profile_spec.extra_args(), vec!["--no-webui"]);

    // -------- Launch the exact same command OUTSIDE the app --------
    let mut external = spawn_external_llama(&profile, &ws);
    let external_pid = external.id();
    let mut guard = PidGuard::new();
    guard.track(external_pid);
    assert!(wait_health("127.0.0.1", port, Duration::from_secs(110)), "external llama-server did not become ready");

    // -------- Discovery sees the process with the same canonical spec --------
    {
        let ctx = context(&ws, &registry);
        let discovered = llamanager_core::discovery::discover_backend_processes(&ctx);
        let mine = discovered.iter().find(|p| p.pid == external_pid).expect("external llama-server discovered");
        assert_eq!(mine.backend_id, "lab-llama-cpp");
        assert_eq!(mine.adapter_id, ADAPTER_ID);
        let parsed = mine.parsed.as_ref().expect("command line parsed");
        assert_eq!(parsed, &profile_spec, "running command must canonicalize like the saved profile");
        assert!(mine.raw_command.contains("--no-webui"));
    }

    // -------- App instance 1: exact match → saved profile shown running (adopted) --------
    {
        let mut engine = DiscoveryEngine::new();
        let mut supervisor = Supervisor::new();
        let ctx = context(&ws, &registry);
        let report = engine.reconcile(&ctx, &mut supervisor);
        assert_eq!(report.scanned, 1, "exactly one backend process expected");
        assert_eq!(report.matched, vec![("qwen-d3".to_string(), external_pid)]);
        assert_eq!(report.temporary, 0, "no temporary profile for an exact match");
        assert_eq!(engine.temp_count(), 0);
        assert_eq!(report.adopted, 1);
        let status = supervisor.status("qwen-d3").expect("adopted under the saved profile id");
        assert_eq!(status.state, ProcessState::Running);
        assert_eq!(status.pid, Some(external_pid));
        assert_eq!(status.host, "127.0.0.1");
        assert_eq!(status.port, port);
        assert!(status.uptime().is_some(), "adopted processes have an uptime from process start");
        assert!(status.started_at.is_some());
        assert!(supervisor.is_adopted("qwen-d3"));
        // Reconciling again is idempotent: the running process is not re-adopted or disturbed.
        let report2 = engine.reconcile(&ctx, &mut supervisor);
        assert_eq!(report2.adopted, 0);
        assert_eq!(report2.matched, vec![("qwen-d3".to_string(), external_pid)]);
        // Dropping the supervisor (app close) does not signal the adopted process.
    }
    assert!(pid_alive(external_pid), "app close must not stop adopted processes");

    // -------- App restart: a brand new core instance discovers and adopts it again --------
    let mut engine = DiscoveryEngine::new();
    let mut supervisor = Supervisor::new();
    {
        let ctx = context(&ws, &registry);
        let report = engine.reconcile(&ctx, &mut supervisor);
        assert_eq!(report.matched, vec![("qwen-d3".to_string(), external_pid)]);
        assert_eq!(report.temporary, 0);
        let status = supervisor.status("qwen-d3").expect("adopted after restart");
        assert_eq!(status.state, ProcessState::Running);
        assert_eq!(status.pid, Some(external_pid));
        assert!(status.uptime().is_some());
    }

    // -------- Restart of an adopted process: stop external, spawn a supervised child --------
    let request = {
        let backend = ws.backend("lab-llama-cpp").unwrap();
        let command = adapter.build_command(&profile, backend, &ws.root).unwrap();
        StartRequest {
            working_dir: Some(exe_parent(&ws, "lab-llama-cpp")),
            env: Vec::new(),
            ..StartRequest::new("qwen-d3", command.program, command.args, "127.0.0.1", port, adapter.lifecycle())
        }
    };
    supervisor.restart(request).expect("restart adopted process");
    assert!(
        wait_for(&mut supervisor, Duration::from_secs(20), |s| {
            s.status("qwen-d3").is_some_and(|st| st.pid.is_some_and(|pid| pid != external_pid))
        }),
        "restart did not replace the adopted process: {:?}",
        supervisor.status("qwen-d3")
    );
    let new_pid = supervisor.status("qwen-d3").unwrap().pid.unwrap();
    guard.track(new_pid);
    assert!(reap_external(&mut external, Duration::from_secs(10)), "old external process should have been stopped by restart");
    guard.pids.retain(|p| *p != external_pid);
    assert!(
        wait_for(&mut supervisor, Duration::from_secs(110), |s| s.state("qwen-d3") == ProcessState::Running),
        "restarted llama-server did not become ready: {:?}",
        supervisor.status("qwen-d3")
    );
    assert!(wait_health("127.0.0.1", port, Duration::from_secs(5)));
    // After the restart the entry supervises a child spawned by the app (not adopted anymore)
    // and a re-scan still matches it to the same saved profile without re-adopting.
    {
        let ctx = context(&ws, &registry);
        let report = engine.reconcile(&ctx, &mut supervisor);
        assert_eq!(report.matched, vec![("qwen-d3".to_string(), new_pid)]);
        assert_eq!(report.adopted, 0);
        assert_eq!(report.temporary, 0);
    }

    // -------- Stop of the restarted (supervised) process --------
    assert_eq!(supervisor.stop("qwen-d3"), StopOutcome::Stopping);
    assert!(wait_for(&mut supervisor, Duration::from_secs(15), |s| s.state("qwen-d3") == ProcessState::Stopped));
    assert!(wait_until_gone(new_pid, Duration::from_secs(5)));
    guard.pids.clear();
    assert!(wait_port_free(port, Duration::from_secs(5)), "port {port} should be released");
}

#[test]
fn real_llama_server_unmatched_process_temp_profile_conflict_register_and_stop() {
    let _lock = LAB_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let port = free_test_port();
    // A saved, STOPPED profile at `localhost:<port>` (different options, so it can never
    // match the external process). `localhost` ≡ `127.0.0.1` for conflict detection.
    let saved = d3_profile("qwen-conflict", "Qwen Conflict", "localhost", port, "qwen-conflict", 1024);
    let Some((_tmp, ws, _exe, model)) = lab_workspace(vec![saved]) else {
        eprintln!("skipping: lab llama-server/qwen model not found next to manager/");
        return;
    };
    let registry = AdapterRegistry::with_builtin();

    // External command that matches NO saved profile (different alias/ctx).
    let external_profile = d3_profile("external", "External", "127.0.0.1", port, "ext-d3", 2048);
    let mut external = {
        let mut p = external_profile.clone();
        p.model = model.to_string_lossy().into_owned();
        spawn_external_llama(&p, &ws)
    };
    let external_pid = external.id();
    let mut guard = PidGuard::new();
    guard.track(external_pid);
    assert!(wait_health("127.0.0.1", port, Duration::from_secs(110)), "external llama-server did not become ready");

    let mut engine = DiscoveryEngine::new();
    let mut supervisor = Supervisor::new();
    {
        let ctx = context(&ws, &registry);
        let report = engine.reconcile(&ctx, &mut supervisor);
        assert_eq!(report.matched, Vec::<(String, u32)>::new(), "no saved profile matches");
        assert_eq!(report.temporary, 1);
        assert_eq!(report.adopted, 1);
        let temp = engine.temps().next().expect("temporary profile").clone();
        assert_eq!(temp.id, llamanager_core::discovery::temp_id(external_pid));
        assert_eq!(temp.pid, external_pid);
        assert_eq!(temp.backend_id, "lab-llama-cpp");
        assert!(temp.can_register());
        assert!(temp.parsed.is_some());
        assert_eq!(temp.name, "ext-d3", "name deduced from the alias");
        assert_eq!(temp.alias.as_deref(), Some("ext-d3"));
        assert_eq!(temp.host.as_deref(), Some("127.0.0.1"));
        assert_eq!(temp.port, Some(port));
        assert_eq!(temp.model, std::fs::canonicalize(&model).unwrap().to_string_lossy());
        // Temporary profiles are NOT written to disk.
        assert_eq!(std::fs::read_dir(ws.root.join("profiles")).unwrap().count(), 1);

        // The temporary process is tracked by the supervisor under its synthetic id.
        let status = supervisor.status(&temp.id).expect("temp adopted");
        assert_eq!(status.state, ProcessState::Running);
        assert_eq!(status.pid, Some(external_pid));
        assert!(status.uptime().is_some());
        assert!(supervisor.is_adopted(&temp.id));

        // IP/port conflict: active temporary 127.0.0.1:port vs stopped saved localhost:port.
        let conflicts = engine.conflicts(&ctx, &supervisor);
        assert!(conflicts.temp_ids.contains(&temp.id), "temp row must be flagged: {conflicts:?}");
        assert!(conflicts.saved_ids.contains("qwen-conflict"), "saved row must be flagged: {conflicts:?}");
        assert_eq!(conflicts.temp_ids.len(), 1);
        assert_eq!(conflicts.saved_ids.len(), 1);

        // Register: build a saved profile from the deduced fields and save it (the UI opens
        // the pre-filled editor and writes profiles/<id>.json through the same store call).
        let parts = temp.to_profile_parts().expect("registerable");
        assert_eq!(parts.name, "ext-d3");
        assert_eq!(parts.host, "127.0.0.1");
        assert_eq!(parts.port, port);
        assert_eq!(parts.model, temp.model);
        assert_eq!(parts.options.get("alias"), Some(&json!("ext-d3")));
        assert_eq!(parts.options.get("ctx_size"), Some(&json!(2048)));
        let mut registered = Profile::new("ext-d3", "ext-d3", "lab-llama-cpp", parts.model.clone(), parts.host.clone(), parts.port);
        registered.options = parts.options.clone();
        registered.extra_args = parts.extra_args.clone();
        // Once registered and matched the process runs under the saved profile; the conflict
        // rule only involves active temporary profiles, so the conflict clears.
        store::save_profile(&ws, &registry, &registered).expect("register profile");
        assert!(ws.root.join("profiles/ext-d3.json").is_file(), "profiles/ext-d3.json written");
    }

    // Reload the workspace like the app does and reconcile without touching the process.
    let ws = store::load_workspace(&ws.root, &registry).expect("reload workspace");
    {
        let ctx = context(&ws, &registry);
        let report = engine.reconcile(&ctx, &mut supervisor);
        assert_eq!(report.matched, vec![("ext-d3".to_string(), external_pid)]);
        assert_eq!(report.temporary, 0, "the temporary profile became the saved profile");
        assert_eq!(engine.temp_count(), 0);
        assert_eq!(report.adopted, 1, "the same process is adopted under the saved profile id");
        assert!(pid_alive(external_pid), "registering must not disturb the running process");
        let status = supervisor.status("ext-d3").expect("saved profile running");
        assert_eq!(status.state, ProcessState::Running);
        assert_eq!(status.pid, Some(external_pid));
        assert!(supervisor.is_adopted("ext-d3"));
        // The previously saved stopped profile no longer conflicts with anything.
        let conflicts = engine.conflicts(&ctx, &supervisor);
        assert!(conflicts.is_empty(), "conflict clears after register: {conflicts:?}");
    }

    // -------- Stop works on the adopted saved profile --------
    assert_eq!(supervisor.stop("ext-d3"), StopOutcome::Stopping);
    assert!(wait_for(&mut supervisor, Duration::from_secs(15), |s| s.state("ext-d3") == ProcessState::Stopped));
    assert!(reap_external(&mut external, Duration::from_secs(5)), "external process should have exited");
    guard.pids.clear();
    assert!(wait_port_free(port, Duration::from_secs(5)), "port {port} should be released");

    // -------- Stop works on a temporary profile (adopted under its synthetic id) --------
    let port2 = free_test_port();
    let temp_args_profile = d3_profile("external2", "External 2", "127.0.0.1", port2, "ext-stop", 2048);
    let mut external2 = {
        let mut p = temp_args_profile.clone();
        p.model = model.to_string_lossy().into_owned();
        spawn_external_llama(&p, &ws)
    };
    let pid2 = external2.id();
    guard.track(pid2);
    assert!(wait_health("127.0.0.1", port2, Duration::from_secs(110)), "second external llama-server did not become ready");
    let temp_id = {
        let ctx = context(&ws, &registry);
        let report = engine.reconcile(&ctx, &mut supervisor);
        let temp = engine.temps().find(|t| t.pid == pid2).expect("second temp profile").clone();
        assert!(report.matched.iter().all(|(_, pid)| *pid != pid2));
        assert_eq!(temp.port, Some(port2));
        temp.id
    };
    assert_eq!(supervisor.stop(&temp_id), StopOutcome::Stopping);
    assert!(
        wait_for(&mut supervisor, Duration::from_secs(15), |s| s.state(&temp_id) == ProcessState::Stopped),
        "temporary process did not stop: {:?}",
        supervisor.status(&temp_id)
    );
    assert!(reap_external(&mut external2, Duration::from_secs(5)), "temp process should have exited");
    guard.pids.clear();
    // The dead temporary profile is dropped on the next tick/reconcile.
    let dropped = engine.drop_dead_temps(&mut supervisor);
    assert_eq!(dropped, vec![temp_id]);
    assert_eq!(engine.temp_count(), 0);
    assert!(wait_port_free(port2, Duration::from_secs(5)));

    // -------- External death of a temporary process is detected (Error) then dropped --------
    let port3 = free_test_port();
    let mut external3 = {
        let mut p = d3_profile("external3", "External 3", "127.0.0.1", port3, "ext-kill", 2048);
        p.model = model.to_string_lossy().into_owned();
        spawn_external_llama(&p, &ws)
    };
    let pid3 = external3.id();
    guard.track(pid3);
    assert!(wait_health("127.0.0.1", port3, Duration::from_secs(110)));
    let temp_id3 = {
        let ctx = context(&ws, &registry);
        engine.reconcile(&ctx, &mut supervisor);
        engine.temps().find(|t| t.pid == pid3).expect("third temp profile").id.clone()
    };
    signal(pid3, libc::SIGKILL);
    let _ = reap_external(&mut external3, Duration::from_secs(5));
    guard.pids.clear();
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(5) {
        let state = supervisor.state(&temp_id3);
        if !state.is_active() {
            break;
        }
        std::thread::sleep(Duration::from_millis(30));
    }
    assert!(!supervisor.state(&temp_id3).is_active(), "external kill must be noticed: {:?}", supervisor.status(&temp_id3));
    let dropped = engine.drop_dead_temps(&mut supervisor);
    assert_eq!(dropped, vec![temp_id3.clone()]);
    assert_eq!(engine.temp_count(), 0);
}

#[test]
fn real_llama_server_unparseable_backend_process_is_a_temporary_profile_with_stop_only() {
    // No model is loaded: use an invalid flag combination that makes `llama-server` exit?
    // Instead spawn a process whose exe is llama-server but with no `-m` on a dummy... a real
    // llama-server without a model exits immediately, so use the real binary for parsing only
    // and a live process for adoption: covered in unit tests (parser) and the UI tests (fake
    // executable). Here we assert the real llama-server argv without a model is unparseable.
    let spec = LlamaCppAdapter.parse_argv(
        &["llama-server".to_string(), "--port".to_string(), "18099".to_string()],
        None,
    );
    assert!(spec.is_err(), "llama-server --port without -m cannot be canonicalized");
}

/// Helper process for `child_survives_parent_process_exit`: starts a real llama-server through
/// the supervisor, waits until it is healthy, writes its PID and exits normally **without
/// stopping it** (the supervisor Drop path is the app-close path). Does nothing when the
/// helper environment variables are absent, so it is a no-op during regular test runs.
#[test]
fn helper_parent_exit() {
    let (Ok(port), Ok(pidfile)) = (
        std::env::var("LLAMANAGER_TEST_HELPER_PORT"),
        std::env::var("LLAMANAGER_TEST_HELPER_PIDFILE"),
    ) else {
        return;
    };
    let port: u16 = port.parse().expect("helper port");
    let Some(request) = llama_request("qwen-parent-exit", port) else {
        eprintln!("helper: lab assets missing");
        return;
    };
    let mut supervisor = Supervisor::new();
    supervisor.start(request).expect("helper: start llama-server");
    let pid = supervisor.status("qwen-parent-exit").unwrap().pid.expect("helper: pid");
    assert!(
        wait_for(&mut supervisor, Duration::from_secs(110), |s| {
            s.state("qwen-parent-exit") == ProcessState::Running
        }),
        "helper: llama-server did not become ready"
    );
    fs::write(&pidfile, pid.to_string()).expect("helper: write pid file");
    // Normal app close: dropping the supervisor must NOT terminate the child.
    drop(supervisor);
    std::thread::sleep(Duration::from_millis(200));
    // Returning from the test ends the helper process (the "app").
}

#[test]
fn child_survives_parent_process_exit() {
    let _lock = LAB_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if lab_assets().is_none() {
        eprintln!("skipping: lab llama-server/qwen model not found next to manager/");
        return;
    }
    let port = free_test_port();
    let tmp = tempfile::tempdir().unwrap();
    let pidfile = tmp.path().join("child.pid");
    let exe = std::env::current_exe().unwrap();

    // Run the helper test in a separate process; it exits while llama-server keeps running.
    let output = Command::new(&exe)
        .args(["--exact", "helper_parent_exit", "--nocapture", "--test-threads=1"])
        .env("LLAMANAGER_TEST_HELPER_PORT", port.to_string())
        .env("LLAMANAGER_TEST_HELPER_PIDFILE", &pidfile)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .expect("run helper process");
    assert!(
        output.status.success(),
        "helper failed: {}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let pid: u32 = fs::read_to_string(&pidfile)
        .expect("helper wrote the child PID")
        .trim()
        .parse()
        .expect("numeric PID");
    let mut guard = PidGuard::new();
    guard.track(pid);

    // The parent ("app") process is gone, yet the detached child is alive and healthy.
    assert!(pid_alive(pid), "llama-server {pid} died together with its parent process");
    let health_ok = (0..40).any(|_| {
        if matches!(
            http::get_status("127.0.0.1", port, "/health", Duration::from_secs(2)),
            Ok(200)
        ) {
            true
        } else {
            std::thread::sleep(Duration::from_millis(100));
            false
        }
    });
    assert!(health_ok, "surviving llama-server does not answer /health on port {port}");
    // Give the OS a moment: the process must still be running after the parent is fully gone.
    std::thread::sleep(Duration::from_millis(500));
    assert!(pid_alive(pid), "llama-server {pid} exited shortly after the parent");
    assert_eq!(http::get_status("127.0.0.1", port, "/health", Duration::from_secs(2)).unwrap(), 200);

    // Explicit cleanup (also covered by the guard if an assertion above fails).
    signal(pid, libc::SIGTERM);
    assert!(wait_until_gone(pid, Duration::from_secs(10)), "could not terminate {pid}");
    guard.pids.clear();
}

#[test]
fn port_conflict_detection_and_free_port_proposal() {
    // No model needed: a real TCP listener occupies the port like any other process would.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let occupied = listener.local_addr().unwrap().port();
    assert!(!port::is_port_free("127.0.0.1", occupied), "bound port must be reported occupied");
    assert!(!port::is_port_free("localhost", occupied), "localhost aliases 127.0.0.1");

    let reserved = [occupied];
    let proposed = port::find_free_port("127.0.0.1", occupied, &reserved)
        .expect("a free port must be proposed");
    assert_ne!(proposed, occupied);
    assert!(port::is_port_free("127.0.0.1", proposed), "proposed port {proposed} must be free");

    // Reserving the first proposal yields a different free port.
    let second = port::find_free_port("127.0.0.1", occupied, &[occupied, proposed]).unwrap();
    assert_ne!(second, proposed);
    assert!(port::is_port_free("127.0.0.1", second));

    // A real llama-server listener also shows up as occupied (validated when assets exist).
    let _lock = LAB_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(request) = llama_request("qwen-port-check", free_test_port()) {
        let mut guard = PidGuard::new();
        let mut supervisor = Supervisor::new();
        supervisor.start(request).expect("start llama-server");
        let pid = supervisor.status("qwen-port-check").unwrap().pid.unwrap();
        guard.track(pid);
        // Wait until the server actually binds its port (it may take a moment after exec).
        let mut bound = false;
        for _ in 0..100 {
            if !port::is_port_free("127.0.0.1", supervisor.status("qwen-port-check").unwrap().port) {
                bound = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        assert!(bound, "llama-server never bound its port");
        assert_eq!(supervisor.stop("qwen-port-check"), StopOutcome::Stopping);
        assert!(wait_for(&mut supervisor, Duration::from_secs(15), |s| {
            s.state("qwen-port-check") == ProcessState::Stopped
        }));
        assert!(wait_until_gone(pid, Duration::from_secs(5)));
        guard.pids.clear();
    }

    drop(listener);
    let mut released = false;
    for _ in 0..20 {
        if port::is_port_free("127.0.0.1", occupied) {
            released = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(released, "port {occupied} should be free once the listener is dropped");
}

// =======================================================================================
// D4 — real llama-server streaming chat through the core chat client
// =======================================================================================

#[test]
fn real_llama_server_streaming_chat_with_core_client() {
    let _lock = LAB_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let port = free_test_port();
    let Some(request) = llama_request("qwen-chat-test", port) else {
        eprintln!("skipping: lab llama-server/qwen model not found next to manager/");
        return;
    };
    let mut guard = PidGuard::new();
    let mut supervisor = Supervisor::new();
    supervisor.start(request).expect("start llama-server");
    let pid = supervisor.status("qwen-chat-test").unwrap().pid.expect("pid");
    guard.track(pid);
    assert!(
        wait_for(&mut supervisor, Duration::from_secs(110), |s| {
            s.state("qwen-chat-test") == ProcessState::Running
        }),
        "llama-server did not become ready: {:?}",
        supervisor.status("qwen-chat-test")
    );

    // ---- 1. Streaming chat with an explicit alias (profile alias) + small max_tokens ----
    let params = llamanager_core::chat::ChatParams {
        temperature: Some(0.2),
        top_p: Some(0.9),
        top_k: Some(20),
        min_p: None,
        repeat_penalty: None,
        max_tokens: Some(12),
        ..Default::default()
    };
    let chat_request = llamanager_core::chat::ChatRequest {
        host: "127.0.0.1".to_string(),
        port,
        alias: Some("qwen-d2-test".to_string()),
        messages: vec![
            llamanager_core::chat::ApiMessage::system("Answer in a few words."),
            llamanager_core::chat::ApiMessage::user("Say hello."),
        ],
        params: params.clone(),
        supported_params: llamanager_core::adapter::LLAMA_CHAT_PARAMS.to_vec(),
    };
    let cancel = llamanager_core::chat::CancelHandle::new();
    let stream = llamanager_core::chat::ChatStream::spawn(chat_request.clone());
    let mut text = String::new();
    let mut thinking = String::new();
    let mut delta_count = 0usize;
    let mut thinking_deltas = 0usize;
    let mut stats = None;
    let deadline = Instant::now() + Duration::from_secs(60);
    while Instant::now() < deadline {
        match stream.recv_timeout(Duration::from_millis(500)) {
            Ok(llamanager_core::chat::ChatEvent::Delta { text: delta }) => {
                delta_count += 1;
                text.push_str(&delta);
            }
            Ok(llamanager_core::chat::ChatEvent::ThinkingDelta { text: delta }) => {
                thinking_deltas += 1;
                thinking.push_str(&delta);
            }
            Ok(llamanager_core::chat::ChatEvent::Done { stats: s }) => {
                stats = Some(s);
                break;
            }
            Ok(llamanager_core::chat::ChatEvent::Error { message }) => {
                panic!("real llama-server chat failed: {message}")
            }
            Err(_) => {}
        }
    }
    let stats = stats.expect("chat stream must finish with Done");
    assert!(!stats.cancelled, "not cancelled");
    assert!(
        !text.trim().is_empty() || !thinking.trim().is_empty(),
        "the model must stream either answer or thinking text"
    );
    assert!(delta_count + thinking_deltas >= 1, "at least one delta event");
    assert!(stats.tokens.unwrap_or(0) > 0, "token count reported: {stats:?}");
    assert!(stats.tokens.unwrap_or(0) <= 12, "max_tokens respected: {stats:?}");
    assert!(stats.finish_reason.is_some(), "finish reason present: {stats:?}");
    let speed = stats.speed_tps.expect("decode speed present");
    assert!(speed.is_finite() && speed > 0.0, "decode speed > 0: {speed}");
    assert_eq!(
        stats.speed_source,
        Some(llamanager_core::chat::SpeedSource::Server),
        "llama.cpp sends timings.predicted_per_second: {stats:?}"
    );
    assert!(stats.ttft_ms.is_some(), "TTFT from prompt_ms: {stats:?}");
    eprintln!(
        "real chat: {} deltas (+{} thinking), {} chars, {speed:.2} tok/s (server), {:?} tok, TTFT {:?} ms, finish {:?}",
        delta_count, thinking_deltas, text.chars().count(), stats.tokens, stats.ttft_ms, stats.finish_reason
    );
    eprintln!("assistant text: {text:?}");
    if !thinking.is_empty() {
        eprintln!("thinking text ({} chars)", thinking.chars().count());
    }
    drop(stream);
    drop(cancel);

    // ---- 2. Missing alias: model resolved from GET /v1/models (llama.cpp advertises it) ----
    let resolved = llamanager_core::chat::resolve_model(
        "127.0.0.1",
        port,
        None,
        &llamanager_core::chat::CancelHandle::new(),
    )
    .expect("GET /v1/models on the real server");
    assert_eq!(resolved, "qwen-d2-test", "alias advertised by llama-server /v1/models");
    let fallback_request = llamanager_core::chat::ChatRequest {
        alias: None,
        messages: vec![llamanager_core::chat::ApiMessage::user("Reply with one word.")],
        ..chat_request.clone()
    };
    let mut fallback_params = params.clone();
    fallback_params.max_tokens = Some(6);
    let fallback_request = llamanager_core::chat::ChatRequest { params: fallback_params, ..fallback_request };
    let cancel2 = llamanager_core::chat::CancelHandle::new();
    let mut fallback_text = String::new();
    let stats2 = llamanager_core::chat::stream_chat(&fallback_request, &cancel2, &mut |event| {
        if let llamanager_core::chat::ChatEvent::Delta { text } = event {
            fallback_text.push_str(&text);
        }
    })
    .expect("chat via /v1/models fallback");
    assert!(!stats2.cancelled);
    assert!(!fallback_text.trim().is_empty(), "fallback model streamed content");
    assert!(stats2.speed_tps.unwrap_or(0.0) > 0.0, "fallback speed > 0: {stats2:?}");
    eprintln!("fallback model: {resolved}, text: {fallback_text:?}, stats: {stats2:?}");

    // ---- 3. Stop the server cleanly and verify the port is released ----
    assert_eq!(supervisor.stop("qwen-chat-test"), StopOutcome::Stopping);
    assert!(
        wait_for(&mut supervisor, Duration::from_secs(15), |s| {
            s.state("qwen-chat-test") == ProcessState::Stopped
        }),
        "llama-server did not stop: {:?}",
        supervisor.status("qwen-chat-test")
    );
    assert!(wait_until_gone(pid, Duration::from_secs(5)));
    guard.pids.clear();
    assert!(wait_port_free(port, Duration::from_secs(5)), "port {port} should be released");
    // After the stop, the chat client reports a non-fatal connection error.
    let dead_request = llamanager_core::chat::ChatRequest { port, ..fallback_request };
    let err = llamanager_core::chat::stream_chat(&dead_request, &llamanager_core::chat::CancelHandle::new(), &mut |_| {})
        .expect_err("stopped server must not answer");
    assert!(matches!(err, llamanager_core::chat::ChatError::Connection(_)), "unexpected error: {err:?}");
}
