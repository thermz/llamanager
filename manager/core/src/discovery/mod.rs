//! Process discovery, adoption, temporary profiles and IP/port conflicts (SPEC §4.5, §4.6).
//!
//! * OS-native enumeration of the current user's processes (macOS `libproc` + `sysctl`
//!   `KERN_PROCARGS2`, Linux `/proc`, Windows CIM via PowerShell) → [`ProcessInfo`];
//! * filter by the canonical executable of every configured Local Backend whose executable
//!   currently resolves;
//! * parse each command line with the backend adapter → canonical [`LaunchSpec`]; processes
//!   that cannot be parsed are still reported (raw command, Stop only);
//! * match against the canonical LaunchSpecs of the saved profiles (deterministic: profiles
//!   are considered in id order and each running process claims at most one profile);
//! * [`DiscoveryEngine::reconcile`] adopts matches into the [`Supervisor`] under the saved
//!   profile id and keeps unmatched processes as in-memory [`TemporaryProfile`]s;
//! * [`DiscoveryEngine::conflicts`] detects active temporary profiles whose normalized
//!   `host:port` equals a saved profile that is not running.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::adapter::spec::canonicalize_path;
use crate::adapter::{quote_arg, Adapter, AdapterRegistry, LaunchSpec, Lifecycle};
use crate::model::{LocalBackend, Profile, DEFAULT_HOST};
use crate::port;
use crate::process::{AdoptRequest, Supervisor};
use crate::store::BackendHealth;

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
use macos as platform;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
use linux as platform;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
use windows as platform;

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
mod fallback;
#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
use fallback as platform;

/// Raw information about one OS process of the current user.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessInfo {
    pub pid: u32,
    pub ppid: u32,
    pub uid: u32,
    /// Executable path reported by the OS (may still contain symlinks).
    pub exe: Option<PathBuf>,
    /// Full argv including argv[0].
    pub argv: Vec<String>,
    /// Working directory when the OS exposes it.
    pub cwd: Option<PathBuf>,
    /// Process start time as Unix epoch seconds when known (basis of the uptime).
    pub started_at_unix: Option<u64>,
}

/// Enumerates the current user's processes with the OS-native implementation.
pub fn list_processes() -> Vec<ProcessInfo> {
    platform::list_processes()
}

/// Whether `pid` exists but is a zombie (already exited, waiting to be reaped).
pub(crate) fn process_is_zombie(pid: u32) -> bool {
    platform::process_is_zombie(pid)
}

/// A process whose canonical executable matches a configured Local Backend.
#[derive(Debug, Clone)]
pub struct DiscoveredProcess {
    pub pid: u32,
    pub ppid: u32,
    pub backend_id: String,
    pub adapter_id: String,
    /// Canonical executable path.
    pub executable: PathBuf,
    pub argv: Vec<String>,
    pub cwd: Option<PathBuf>,
    pub started_at_unix: Option<u64>,
    /// Human readable full command line (quoted like the command preview).
    pub raw_command: String,
    /// Canonical LaunchSpec, or `None` when the command line could not be parsed.
    pub parsed: Option<LaunchSpec>,
    pub parse_error: Option<String>,
}

/// In-memory profile generated from a running process that does not match any saved profile
/// (SPEC §4.6). Never written to disk unless registered.
#[derive(Debug, Clone, PartialEq)]
pub struct TemporaryProfile {
    /// Synthetic id (`__temp__<pid>`), not a valid saved-profile slug.
    pub id: String,
    pub pid: u32,
    pub backend_id: String,
    pub adapter_id: String,
    pub raw_command: String,
    /// Canonical LaunchSpec when the command line parsed; `None` = unparseable (Stop only).
    pub parsed: Option<LaunchSpec>,
    pub parse_error: Option<String>,
    pub name: String,
    /// Canonical model path (parsed), or a best-effort sniffed path for unparseable commands.
    pub model: String,
    pub alias: Option<String>,
    /// Effective normalized host when known (parsed, or sniffed from the raw arguments).
    pub host: Option<String>,
    /// Effective port when known.
    pub port: Option<u16>,
    pub started_at_unix: Option<u64>,
}

/// Synthetic id of the temporary profile for `pid`.
pub fn temp_id(pid: u32) -> String {
    format!("__temp__{pid}")
}

/// Fields deduced from a parsed temporary profile, used to pre-fill the Register dialog.
#[derive(Debug, Clone, PartialEq)]
pub struct TempProfileParts {
    pub name: String,
    pub model: String,
    pub host: String,
    pub port: u16,
    /// Non-default options as `profile.options` JSON values.
    pub options: BTreeMap<String, serde_json::Value>,
    /// Remaining arguments normalized and flattened in order.
    pub extra_args: Vec<String>,
}

fn format_command(argv: &[String]) -> String {
    argv.iter().map(|a| quote_arg(a)).collect::<Vec<_>>().join(" ")
}

/// Best-effort `--host` / `--port` sniffing for unparseable command lines.
fn sniff_host_port(argv: &[String]) -> (Option<String>, Option<u16>) {
    let mut host = None;
    let mut port = None;
    let mut i = 0;
    while i < argv.len() {
        let token = argv[i].as_str();
        let (name, inline) = match token.find('=') {
            Some(eq) if token.starts_with('-') => (&token[..eq], Some(&token[eq + 1..])),
            _ => (token, None),
        };
        let value = |i: &mut usize| -> Option<String> {
            if let Some(v) = inline {
                *i += 1;
                Some(v.to_string())
            } else if *i + 1 < argv.len() {
                let v = argv[*i + 1].clone();
                *i += 2;
                Some(v)
            } else {
                None
            }
        };
        let before = i;
        match name {
            "--host" => {
                if let Some(v) = value(&mut i) {
                    host = Some(crate::adapter::spec::normalize_host_value(&v));
                }
            }
            "--port" => {
                if let Some(v) = value(&mut i) {
                    port = v.trim().parse::<u16>().ok().filter(|p| *p >= 1);
                }
            }
            _ => {}
        }
        // Always make progress (a flag without a following value consumes just itself).
        if i == before {
            i += 1;
        }
    }
    (host, port)
}

fn sniff_model(argv: &[String]) -> Option<String> {
    let mut i = 0;
    while i < argv.len() {
        let token = argv[i].as_str();
        if token == "-m" || token == "--model" {
            return argv.get(i + 1).cloned();
        }
        if let Some(v) = token.strip_prefix("--model=") {
            return Some(v.to_string());
        }
        if token == "serve"
            && let Some(next) = argv.get(i + 1)
            && !next.starts_with('-')
        {
            return Some(next.clone());
        }
        i += 1;
    }
    None
}

impl TemporaryProfile {
    /// Builds the temporary profile shown for an unmatched discovered process.
    pub fn from_discovered(process: &DiscoveredProcess) -> Self {
        let id = temp_id(process.pid);
        match &process.parsed {
            Some(spec) => {
                let alias = spec.alias();
                let model_stem = Path::new(&spec.model)
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .filter(|s| !s.is_empty());
                let exe_stem = process
                    .executable
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "server".to_string());
                let name = alias
                    .clone()
                    .or(model_stem)
                    .unwrap_or_else(|| format!("{exe_stem} (PID {})", process.pid));
                Self {
                    id,
                    pid: process.pid,
                    backend_id: process.backend_id.clone(),
                    adapter_id: process.adapter_id.clone(),
                    raw_command: process.raw_command.clone(),
                    parsed: Some(spec.clone()),
                    parse_error: None,
                    name,
                    model: spec.model.clone(),
                    alias,
                    host: Some(spec.host.clone()),
                    port: Some(spec.port),
                    started_at_unix: process.started_at_unix,
                }
            }
            None => {
                let (host, port) = sniff_host_port(&process.argv);
                let model = sniff_model(&process.argv).unwrap_or_default();
                let model_stem = Path::new(&model)
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .filter(|s| !s.is_empty());
                let exe_stem = process
                    .executable
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "server".to_string());
                let name = model_stem.unwrap_or_else(|| format!("{exe_stem} (PID {})", process.pid));
                Self {
                    id,
                    pid: process.pid,
                    backend_id: process.backend_id.clone(),
                    adapter_id: process.adapter_id.clone(),
                    raw_command: process.raw_command.clone(),
                    parsed: None,
                    parse_error: process.parse_error.clone(),
                    name,
                    model,
                    alias: None,
                    host,
                    port,
                    started_at_unix: process.started_at_unix,
                }
            }
        }
    }

    /// Whether the Register action is available (the command line parsed).
    pub fn can_register(&self) -> bool {
        self.parsed.is_some()
    }

    /// Deduced profile fields for the Register (pre-filled editor) flow.
    pub fn to_profile_parts(&self) -> Option<TempProfileParts> {
        let spec = self.parsed.as_ref()?;
        let options = spec
            .options
            .iter()
            .map(|(key, value)| (key.clone(), value.to_json()))
            .collect();
        Some(TempProfileParts {
            name: self.name.clone(),
            model: spec.model.clone(),
            host: spec.host.clone(),
            port: spec.port,
            options,
            extra_args: spec.extra_args(),
        })
    }
}

/// Borrowed view of everything discovery needs from a loaded workspace.
pub struct DiscoveryContext<'a> {
    pub root: &'a Path,
    pub backends: &'a [LocalBackend],
    pub backend_health: &'a BTreeMap<String, BackendHealth>,
    pub profiles: &'a [Profile],
    pub registry: &'a AdapterRegistry,
}

struct BackendMatcher<'a> {
    backend_id: String,
    backend: &'a LocalBackend,
    adapter: &'a dyn Adapter,
    executable: PathBuf,
}

fn backend_matchers<'a>(ctx: &'a DiscoveryContext<'a>) -> Vec<BackendMatcher<'a>> {
    let mut candidates: Vec<(&'a LocalBackend, &'a dyn Adapter, PathBuf)> = Vec::new();
    for backend in ctx.backends {
        let Some(adapter) = ctx.registry.get(&backend.adapter) else { continue };
        let resolved = ctx
            .backend_health
            .get(&backend.id)
            .and_then(|h| h.executable.clone())
            .or_else(|| {
                crate::adapter::resolve_backend_executable(adapter, ctx.root, backend).ok()
            });
        let Some(exe) = resolved else { continue };
        let canonical = std::fs::canonicalize(&exe).unwrap_or(exe);
        candidates.push((backend, adapter, canonical));
    }
    // Deterministic: backends in id order; the first backend owning an executable wins.
    candidates.sort_by(|a, b| a.0.id.cmp(&b.0.id));
    let mut matchers: Vec<BackendMatcher<'a>> = Vec::new();
    for (backend, adapter, canonical) in candidates {
        if matchers.iter().any(|m| m.executable == canonical) {
            continue;
        }
        matchers.push(BackendMatcher {
            backend_id: backend.id.clone(),
            backend,
            adapter,
            executable: canonical,
        });
    }
    matchers
}

/// Scans the current user's processes and returns those whose canonical executable matches a
/// configured Local Backend, sorted by PID. Each process is parsed with the adapter of the
/// first matching backend (by backend id); parse failures are kept as unparseable entries.
pub fn discover_backend_processes(ctx: &DiscoveryContext<'_>) -> Vec<DiscoveredProcess> {
    let matchers = backend_matchers(ctx);
    if matchers.is_empty() {
        return Vec::new();
    }
    let mut processes = list_processes();
    processes.sort_by_key(|p| p.pid);

    let mut out = Vec::new();
    for process in processes {
        // Canonical executable: OS-reported path first, argv[0] (resolved against the process
        // cwd) as a fallback.
        let raw_exe = process.exe.clone().or_else(|| {
            process.argv.first().map(|a| PathBuf::from(canonicalize_path(a, process.cwd.as_deref())))
        });
        let Some(raw_exe) = raw_exe else { continue };
        let canonical_exe = std::fs::canonicalize(&raw_exe).unwrap_or(raw_exe);
        let argv = if process.argv.is_empty() {
            vec![canonical_exe.to_string_lossy().into_owned()]
        } else {
            process.argv.clone()
        };
        let raw_command = format_command(&argv);

        // Runtime backends declare how a running OS process is recognized. This supports
        // interpreter-launched runtimes (Fermion) as well as directly executed ones (llama.cpp).
        let matched = matchers.iter().find_map(|m| {
            m.adapter
                .match_process_argv(
                    &canonical_exe,
                    &argv,
                    &m.executable,
                    process.cwd.as_deref(),
                )
                .map(|effective| (m, effective))
        });
        let Some((matcher, effective_argv)) = matched else { continue };

        let (parsed, parse_error) =
            match matcher.adapter.parse_launch_spec(&effective_argv, process.cwd.as_deref()) {
                Ok(mut spec) => {
                    // The resolved backend executable is the authority for identity (argv[0]
                    // may be a relative name resolved through PATH or a symlink).
                    spec.executable = matcher.executable.clone();
                    spec.adapter_id = matcher.adapter.id().to_string();
                    (Some(spec), None)
                }
                Err(e) => (None, Some(e.to_string())),
            };
        out.push(DiscoveredProcess {
            pid: process.pid,
            ppid: process.ppid,
            backend_id: matcher.backend_id.clone(),
            adapter_id: matcher.adapter.id().to_string(),
            executable: matcher.executable.clone(),
            argv,
            cwd: process.cwd.clone(),
            started_at_unix: process.started_at_unix,
            raw_command,
            parsed,
            parse_error,
        });
        let _ = matcher.backend;
    }
    out
}

/// Canonical LaunchSpec of one saved profile.
#[derive(Debug, Clone)]
pub struct SavedCandidate {
    pub profile_id: String,
    pub spec: Result<LaunchSpec, String>,
}

/// Computes the canonical LaunchSpec of every saved profile, sorted by profile id.
pub fn saved_candidates(ctx: &DiscoveryContext<'_>) -> Vec<SavedCandidate> {
    let mut out: Vec<SavedCandidate> = ctx
        .profiles
        .iter()
        .map(|profile| {
            let spec = match ctx
                .backends
                .iter()
                .find(|b| b.id == profile.backend)
                .and_then(|backend| ctx.registry.get(&backend.adapter).map(|adapter| (adapter, backend)))
            {
                Some((adapter, backend)) => adapter
                    .launch_spec(profile, backend, ctx.root)
                    .map_err(|e| e.to_string()),
                None => Err("Local Backend or adapter not available".to_string()),
            };
            SavedCandidate { profile_id: profile.id.clone(), spec }
        })
        .collect();
    out.sort_by(|a, b| a.profile_id.cmp(&b.profile_id));
    out
}

/// Picks the saved profile matching `spec`: the first (by id) candidate not already claimed by
/// another running process whose LaunchSpec is equal. Deterministic for duplicate profiles.
pub fn pick_matching_profile<'a>(
    saved: &'a [SavedCandidate],
    claimed: &BTreeSet<String>,
    spec: &LaunchSpec,
) -> Option<&'a str> {
    let mut candidates: Vec<&SavedCandidate> = saved
        .iter()
        .filter(|candidate| !claimed.contains(&candidate.profile_id))
        .filter(|candidate| candidate.spec.as_ref().is_ok_and(|s| s == spec))
        .collect();
    candidates.sort_by(|a, b| a.profile_id.cmp(&b.profile_id));
    candidates.first().map(|c| c.profile_id.as_str())
}

/// Result of reconciling the discovered processes with the workspace and the supervisor.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReconcileReport {
    /// Number of backend processes discovered on the machine.
    pub scanned: usize,
    /// Saved profiles matched to a running process: `(profile id, pid)`.
    pub matched: Vec<(String, u32)>,
    /// New processes adopted into the supervisor (under saved ids or temporary ids).
    pub adopted: usize,
    /// Temporary profiles after the reconciliation.
    pub temporary: usize,
}

/// Owns the in-memory temporary profiles and reconciles OS processes with the supervisor.
#[derive(Debug, Default)]
pub struct DiscoveryEngine {
    temps: BTreeMap<String, TemporaryProfile>,
}

impl DiscoveryEngine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Temporary profiles ordered by id (which sorts by PID numerically only as text; rows
    /// are additionally sorted by PID by the UI layer).
    pub fn temps(&self) -> impl Iterator<Item = &TemporaryProfile> {
        self.temps.values()
    }

    pub fn temp(&self, id: &str) -> Option<&TemporaryProfile> {
        self.temps.get(id)
    }

    pub fn temp_count(&self) -> usize {
        self.temps.len()
    }

    /// Reconciles the machine's processes with the workspace and adopts new ones.
    ///
    /// * Processes whose canonical LaunchSpec equals a saved profile (same adapter/backend
    ///   executable) are adopted into the supervisor under the profile id, in deterministic
    ///   order (first unclaimed profile by id). A process already supervised under a saved
    ///   profile is never re-adopted.
    /// * Unmatched or unparseable processes become temporary profiles (adopted under their
    ///   synthetic `__temp__<pid>` id so Stop/PID/uptime work). Temporary profiles that
    ///   disappeared, or that now match a saved profile, are dropped (never killed).
    /// * Running processes are never disturbed.
    pub fn reconcile(&mut self, ctx: &DiscoveryContext<'_>, supervisor: &mut Supervisor) -> ReconcileReport {
        let discovered = discover_backend_processes(ctx);
        let saved = saved_candidates(ctx);
        let mut report = ReconcileReport { scanned: discovered.len(), ..Default::default() };

        // Saved profiles that already supervise an active process keep it (app-started or
        // previously adopted): their id and PID are claimed.
        let mut claimed_ids: BTreeSet<String> = BTreeSet::new();
        let mut claimed_pid_owner: BTreeMap<u32, (String, String, u16)> = BTreeMap::new();
        for profile in ctx.profiles {
            if let Some(status) = supervisor.status(&profile.id)
                && status.state.is_active()
            {
                claimed_ids.insert(profile.id.clone());
                if let Some(pid) = status.pid {
                    claimed_pid_owner.insert(pid, (profile.id.clone(), status.host.clone(), status.port));
                }
            }
        }

        let mut new_temps: BTreeMap<String, TemporaryProfile> = BTreeMap::new();
        for process in &discovered {
            if let Some((profile_id, _, _)) = claimed_pid_owner.get(&process.pid) {
                // Already supervised under a saved profile: count it as matched, do not
                // attribute the same process to a second profile.
                report.matched.push((profile_id.clone(), process.pid));
                continue;
            }
            let matched = process
                .parsed
                .as_ref()
                .and_then(|spec| pick_matching_profile(&saved, &claimed_ids, spec).map(str::to_string));
            match matched {
                Some(profile_id) => {
                    claimed_ids.insert(profile_id.clone());
                    report.matched.push((profile_id.clone(), process.pid));
                    if !supervisor.state(&profile_id).is_active() {
                        let (host, port) = process
                            .parsed
                            .as_ref()
                            .map(|s| (s.host.clone(), s.port))
                            .unwrap_or_default();
                        if supervisor
                            .adopt(AdoptRequest {
                                id: profile_id.clone(),
                                pid: process.pid,
                                host,
                                port,
                                started_at_unix: process.started_at_unix,
                                lifecycle: lifecycle_for(ctx, &process.backend_id),
                            })
                            .is_ok()
                        {
                            report.adopted += 1;
                        }
                    }
                }
                None => {
                    let temp = TemporaryProfile::from_discovered(process);
                    let id = temp.id.clone();
                    if !self.temps.contains_key(&id)
                        && !supervisor.state(&id).is_active()
                        && supervisor
                            .adopt(AdoptRequest {
                                id: id.clone(),
                                pid: temp.pid,
                                host: temp.host.clone().unwrap_or_else(|| DEFAULT_HOST.to_string()),
                                port: temp.port.unwrap_or(0),
                                started_at_unix: temp.started_at_unix,
                                lifecycle: lifecycle_for(ctx, &temp.backend_id),
                            })
                            .is_ok()
                    {
                        report.adopted += 1;
                    }
                    new_temps.insert(id, temp);
                }
            }
        }

        // Forget temporary entries that vanished or were re-keyed to a saved profile. The
        // underlying processes (if any) are never signalled here.
        let stale: Vec<String> = self
            .temps
            .keys()
            .filter(|id| !new_temps.contains_key(*id))
            .cloned()
            .collect();
        for id in stale {
            supervisor.forget(&id);
        }
        self.temps = new_temps;
        report.temporary = self.temps.len();
        report
    }

    /// Removes temporary profiles whose adopted process is no longer active (exited,
    /// stopped or failed) and forgets their supervisor entries. Returns the removed ids.
    pub fn drop_dead_temps(&mut self, supervisor: &mut Supervisor) -> Vec<String> {
        let dead: Vec<String> = self
            .temps
            .keys()
            .filter(|id| !supervisor.state(id).is_active())
            .cloned()
            .collect();
        for id in &dead {
            self.temps.remove(id);
            supervisor.forget(id);
        }
        dead
    }

    /// Drops one temporary profile (e.g. after the user registered it) and forgets its
    /// supervisor entry without touching the process.
    pub fn forget_temp(&mut self, id: &str, supervisor: &mut Supervisor) {
        self.temps.remove(id);
        supervisor.forget(id);
    }

    /// IP/port conflicts (SPEC §4.6): active temporary profiles whose normalized `host:port`
    /// equals a saved profile that is not running.
    pub fn conflicts(&self, ctx: &DiscoveryContext<'_>, supervisor: &Supervisor) -> PortConflicts {
        let active_temps: Vec<(String, String, u16)> = self
            .temps
            .values()
            .filter(|t| supervisor.state(&t.id).is_active())
            .filter_map(|t| {
                t.port.map(|port| {
                    (
                        t.id.clone(),
                        t.host.clone().unwrap_or_else(|| DEFAULT_HOST.to_string()),
                        port,
                    )
                })
            })
            .collect();
        let stopped_saved: Vec<(String, String, u16)> = ctx
            .profiles
            .iter()
            .filter(|p| !supervisor.state(&p.id).is_active())
            .map(|p| (p.id.clone(), p.host.clone(), p.port))
            .collect();
        detect_conflicts(&active_temps, &stopped_saved)
    }
}

fn lifecycle_for(ctx: &DiscoveryContext<'_>, backend_id: &str) -> Lifecycle {
    ctx.backends
        .iter()
        .find(|b| b.id == backend_id)
        .and_then(|b| ctx.registry.get(&b.adapter))
        .map(|a| a.lifecycle())
        .unwrap_or_default()
}

/// Ids of the rows involved in an IP/port conflict.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PortConflicts {
    pub temp_ids: BTreeSet<String>,
    pub saved_ids: BTreeSet<String>,
}

impl PortConflicts {
    pub fn is_empty(&self) -> bool {
        self.temp_ids.is_empty() && self.saved_ids.is_empty()
    }
}

/// Detects IP/port conflicts between active temporary profiles (`(id, host, port)`) and saved
/// profiles that are not running (`(id, host, port)`). Hosts are compared after
/// normalization (`localhost` ≡ `127.0.0.1`, other hosts distinct).
pub fn detect_conflicts(
    active_temps: &[(String, String, u16)],
    stopped_saved: &[(String, String, u16)],
) -> PortConflicts {
    let mut conflicts = PortConflicts::default();
    for (temp_id, temp_host, temp_port) in active_temps {
        for (saved_id, saved_host, saved_port) in stopped_saved {
            if port::same_host_port(temp_host, *temp_port, saved_host, *saved_port) {
                conflicts.temp_ids.insert(temp_id.clone());
                conflicts.saved_ids.insert(saved_id.clone());
            }
        }
    }
    conflicts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::llama_cpp::ADAPTER_ID;

    fn spec(model: &str, host: &str, port: u16, alias: Option<&str>) -> LaunchSpec {
        let mut options = BTreeMap::new();
        if let Some(alias) = alias {
            options.insert("alias".to_string(), crate::adapter::SpecValue::Str(alias.to_string()));
        }
        LaunchSpec {
            adapter_id: ADAPTER_ID.to_string(),
            executable: PathBuf::from("/opt/llama/llama-server"),
            model: model.to_string(),
            host: port::normalize_host(host),
            port,
            options,
            extra: Vec::new(),
        }
    }

    #[test]
    fn matching_picks_first_unclaimed_profile_by_id() {
        let s = spec("/m/a.gguf", "127.0.0.1", 8080, Some("a"));
        let saved = vec![
            SavedCandidate { profile_id: "zeta".into(), spec: Ok(s.clone()) },
            SavedCandidate { profile_id: "alpha".into(), spec: Ok(s.clone()) },
            SavedCandidate { profile_id: "beta".into(), spec: Err("bad".into()) },
            SavedCandidate { profile_id: "other".into(), spec: Ok(spec("/m/b.gguf", "127.0.0.1", 8080, Some("b"))) },
        ];
        let claimed = BTreeSet::new();
        assert_eq!(pick_matching_profile(&saved, &claimed, &s), Some("alpha"));
        // Once alpha is claimed (e.g. by another identical running process), zeta is next.
        let claimed: BTreeSet<String> = ["alpha".to_string()].into_iter().collect();
        assert_eq!(pick_matching_profile(&saved, &claimed, &s), Some("zeta"));
        // Both claimed: no more saved matches (the process becomes temporary).
        let claimed: BTreeSet<String> = ["alpha".to_string(), "zeta".to_string()].into_iter().collect();
        assert_eq!(pick_matching_profile(&saved, &claimed, &s), None);
        // A different spec matches nothing.
        let diff = spec("/m/a.gguf", "127.0.0.1", 8081, Some("a"));
        assert_eq!(pick_matching_profile(&saved, &BTreeSet::new(), &diff), None);
        // Invalid profile specs are skipped without panicking.
        let only_bad = vec![SavedCandidate { profile_id: "beta".into(), spec: Err("x".into()) }];
        assert_eq!(pick_matching_profile(&only_bad, &BTreeSet::new(), &s), None);
    }

    #[test]
    fn conflict_detection_normalizes_localhost_and_keeps_other_ips_distinct() {
        let temp = |id: &str, host: &str, port: u16| (id.to_string(), host.to_string(), port);
        // localhost ≡ 127.0.0.1
        let c = detect_conflicts(&[temp("t1", "127.0.0.1", 8084)], &[temp("p1", "localhost", 8084)]);
        assert!(c.temp_ids.contains("t1") && c.saved_ids.contains("p1"));
        assert!(!c.is_empty());
        // Different port: no conflict.
        let c = detect_conflicts(&[temp("t1", "127.0.0.1", 8084)], &[temp("p1", "localhost", 8085)]);
        assert!(c.is_empty());
        // Other IPs (including other loopback addresses) stay distinct.
        let c = detect_conflicts(&[temp("t1", "127.0.0.1", 8084)], &[temp("p1", "127.0.0.2", 8084)]);
        assert!(c.is_empty());
        let c = detect_conflicts(&[temp("t1", "127.0.0.1", 8084)], &[temp("p1", "::1", 8084)]);
        assert!(c.is_empty());
        let c = detect_conflicts(&[temp("t1", "::1", 8084)], &[temp("p1", "::1", 8084)]);
        assert!(c.temp_ids.contains("t1") && c.saved_ids.contains("p1"));
        // Multiple conflicts mark every involved row.
        let c = detect_conflicts(
            &[temp("t1", "127.0.0.1", 9000), temp("t2", "0.0.0.0", 9000), temp("t3", "127.0.0.1", 9001)],
            &[temp("p1", "localhost", 9000), temp("p2", "127.0.0.1", 9000), temp("p3", "127.0.0.1", 9001)],
        );
        assert_eq!(c.temp_ids, ["t1", "t3"].into_iter().map(String::from).collect());
        assert_eq!(c.saved_ids, ["p1", "p2", "p3"].into_iter().map(String::from).collect());
        // No temps or no stopped saved profiles: nothing to report.
        assert!(detect_conflicts(&[], &[temp("p1", "127.0.0.1", 9000)]).is_empty());
        assert!(detect_conflicts(&[temp("t1", "127.0.0.1", 9000)], &[]).is_empty());
    }

    #[test]
    fn temp_id_is_not_a_valid_slug() {
        assert!(!crate::slug::is_valid_id(&temp_id(1234)));
    }

    #[test]
    fn sniffing_host_port_for_unparseable_commands() {
        let argv: Vec<String> = ["llama-server", "--port=9123", "--host", "localhost", "-x"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(sniff_host_port(&argv), (Some("127.0.0.1".to_string()), Some(9123)));
        let argv: Vec<String> = ["llama-server", "--port", "notaport"].iter().map(|s| s.to_string()).collect();
        assert_eq!(sniff_host_port(&argv), (None, None));
        let argv: Vec<String> = ["llama-server", "--port"].iter().map(|s| s.to_string()).collect();
        assert_eq!(sniff_host_port(&argv), (None, None));
    }

    #[cfg(unix)]
    #[test]
    fn listing_processes_includes_the_current_process() {
        let processes = list_processes();
        let me = std::process::id();
        let found = processes.iter().find(|p| p.pid == me).unwrap_or_else(|| {
            panic!("current process {me} not found among {} processes", processes.len())
        });
        assert_eq!(found.uid, unsafe { libc::geteuid() } as u32);
        assert!(!found.argv.is_empty(), "argv of the current process should be readable");
        let exe = std::env::current_exe().unwrap();
        let canonical = std::fs::canonicalize(&exe).unwrap();
        assert_eq!(
            found.exe.as_ref().and_then(|p| std::fs::canonicalize(p).ok()),
            Some(canonical),
            "current executable should be reported by the OS"
        );
        #[cfg(target_os = "linux")]
        {
            // /proc exposes the process working directory as a symlink.
            assert!(found.cwd.is_some());
        }
        // All reported processes belong to the current user.
        let my_uid = unsafe { libc::geteuid() } as u32;
        assert!(processes.iter().all(|p| p.uid == my_uid));
        assert!(processes.iter().all(|p| p.pid > 0));
    }
}
