//! Application controller: owns all state, handles UI callbacks and keeps the Slint
//! properties/models in sync. The UI is a pure projection of this state.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::rc::{Rc, Weak};
use std::sync::mpsc::TryRecvError;
use std::time::{Duration, Instant};

use slint::{
    CloseRequestResponse, ComponentHandle, Model, ModelRc, SharedString, Timer, TimerMode, VecModel,
};

use llamanager_core::adapter::fermion::{discover_downloaded_models, DownloadedFermionModel};
use llamanager_core::agent_store::{
    self, AgentSessionFile, AgentSessionSummary, SavedAgentBubble, AGENT_SESSION_SCHEMA_VERSION,
};
use llamanager_core::adapter::mlx_vlm;
use llamanager_core::adapter::{Adapter, AdapterRegistry, ModelSourceKind, OptionSchema};
use llamanager_core::bootstrap::{self, default_workspace_proposal};
use llamanager_core::chat::{
    self, ChatEvent, ChatParams, ChatRequest, ChatStream, Conversation, ResponseStats,
};
use llamanager_agent::{
    AgentConfig, AgentEvent, AgentSession, ApprovalDecision, ApprovalMode, RuntimeDialect,
};
use llamanager_core::discovery::{
    DiscoveryContext, DiscoveryEngine, PortConflicts, TemporaryProfile,
};
use llamanager_core::metrics::{self, FermionStatus};
use llamanager_core::model::resolve_path;
use llamanager_core::models_scan::{
    scan_mlx_model_directories, scan_model_directories, MlxModel, ModelFile,
};
use llamanager_core::port;
use llamanager_core::process::{
    format_uptime, ProcessState, ProcessStatus, StartRequest, StopOutcome, Supervisor,
};
use llamanager_core::store::{self, LoadedWorkspace, SaveError};
use llamanager_core::validation::{has_errors, ValidationIssue};
use llamanager_core::watcher::{WorkspaceWatcher, DEFAULT_DEBOUNCE};
use llamanager_core::{Profile, WorkspaceSettings};

use crate::draft::{
    check_executable, model_note, model_source_kind_for_schema, schema_for_backend, BackendDraft,
    DraftMode, OptionDraft, ProfileDraft, PromptDraft,
};
use crate::view::{self, QUICK_MODEL_PLACEHOLDER};
use crate::{
    Actions, AgentBubble, AgentSessionRow, AgentWindow, App, AppWindow, ChatBubble, ChatWindow,
    ExtraArgRow, OptionRow, ProfileRow, TempFieldRow,
};

/// How often the UI refreshes process state, PID, uptime and the profile list.
const RUNTIME_TICK: Duration = Duration::from_millis(500);
/// How often the UI drains chat stream events while a response is being generated (D4).
const CHAT_TICK: Duration = Duration::from_millis(40);
/// How often the UI drains agent session events while a turn is running (D5).
const AGENT_TICK: Duration = Duration::from_millis(40);
/// Default system prompt of the in-app agent harness (D5).
const AGENT_SYSTEM_PROMPT: &str = "You are a helpful agentic assistant working inside the user's local workspace. Use the provided tools to inspect files when needed, and answer concisely. All tool paths are confined to the workspace.";
/// Sidebar width limits of the chat window splitter (logical pixels).
const CHAT_SIDEBAR_MIN: f32 = 260.0;
const CHAT_SIDEBAR_MAX: f32 = 560.0;
/// Default (and initially narrower than the central chat) sidebar width.
const CHAT_SIDEBAR_DEFAULT: f32 = 360.0;

/// The running profile a chat window is attached to (saved or temporary).
#[derive(Debug, Clone)]
struct ChatTarget {
    id: String,
    temporary: bool,
    name: String,
    host: String,
    port: u16,
    /// Profile alias used as `model`; when `None` the first id from `GET /v1/models` is used.
    alias: Option<String>,
    /// Initial parameter values (profile options when present, otherwise adapter defaults).
    defaults: ChatParams,
    /// Chat parameters declared by the runtime backend (sidebar visibility + request body).
    supported_params: Vec<&'static str>,
    /// Stable adapter id of the runtime backend (used by the agent dialect factory).
    adapter_id: String,
}

/// A Start blocked by an occupied port, waiting for the user's decision (SPEC §6.2).
#[derive(Debug, Clone)]
struct PendingConflict {
    profile_id: String,
    proposed_port: u16,
}

/// Follow-up action after the user confirms discarding unsaved draft changes.
#[derive(Debug, Clone)]
enum DraftTransition {
    SelectProfile(String),
    SelectTemp(String),
    NewProfile,
}

fn available_adapters(registry: &AdapterRegistry) -> Vec<&dyn Adapter> {
    registry
        .adapters()
        .filter(|a| a.id() != mlx_vlm::ADAPTER_ID || mlx_vlm::platform_supported())
        .collect()
}

fn model_kind_str(adapter: Option<&dyn Adapter>) -> &'static str {
    match adapter.map(|a| a.model_source_kind()) {
        Some(ModelSourceKind::FermionModel) => "fermion",
        Some(ModelSourceKind::MlxSnapshot) => "mlx",
        _ => "gguf",
    }
}

fn discovery_context<'a>(ws: &'a LoadedWorkspace, registry: &'a AdapterRegistry) -> DiscoveryContext<'a> {
    DiscoveryContext {
        root: &ws.root,
        backend_health: &ws.backend_health,
        backends: &ws.backends,
        profiles: &ws.profiles,
        registry,
    }
}

/// What a confirm dialog will do when accepted.
#[derive(Debug, Clone)]
enum ConfirmAction {
    DeleteProfile { id: String },
    DeleteBackend { id: String },
    DeletePrompt { id: String },
    ChangeWorkspace { path: PathBuf },
    DiscardDraft { then: DraftTransition },
}

pub struct Controller {
    ui: AppWindow,
    config_dir: PathBuf,
    registry: AdapterRegistry,
    workspace: Option<LoadedWorkspace>,
    watcher: Option<WorkspaceWatcher>,
    watcher_error: Option<String>,
    model_scan: Vec<ModelFile>,
    /// Locally downloaded Fermion language models (no network, Phonon excluded).
    fermion_models: Vec<DownloadedFermionModel>,
    /// MLX model snapshot directories found in the configured model directories.
    mlx_models: Vec<MlxModel>,
    draft: Option<ProfileDraft>,
    selected_id: Option<String>,
    issues_dismissed: bool,
    backend_editor: Option<BackendDraft>,
    confirm: Option<ConfirmAction>,
    options_model: Rc<VecModel<OptionRow>>,
    extra_args_model: Rc<VecModel<ExtraArgRow>>,
    toast_timer: Timer,
    chooser_path: PathBuf,
    /// Process supervisor (detached children, monitored off the UI thread).
    supervisor: Supervisor,
    /// Periodic timer that refreshes state, PID, uptime and the profile list.
    runtime_timer: Timer,
    /// Start blocked on an occupied port, awaiting confirm/cancel.
    pending_conflict: Option<PendingConflict>,
    /// Last profile rows pushed to the UI (avoids needless model updates on every tick).
    last_profile_rows: Vec<ProfileRow>,
    /// Persistent profile-row model, updated row by row so uptime ticks do not reset the list.
    profiles_model: Rc<VecModel<ProfileRow>>,
    /// Process discovery / adoption state: in-memory temporary profiles (D3).
    discovery: DiscoveryEngine,
    /// Temporary profile currently shown in the detail pane (D3).
    selected_temp_id: Option<String>,
    /// Compact Fermion metrics cache (selected running Fermion profile only).
    metrics_cache: Option<FermionStatus>,
    metrics_key: Option<(String, String, u16)>,
    metrics_fetched_at: Option<Instant>,

    // ----- D4: system prompt library (Settings) -----
    /// Text search filter of the Settings prompt list.
    prompt_search: String,
    /// Active tag filter of the Settings prompt list (`None` = all tags).
    prompt_tag_filter: Option<String>,
    /// System prompt being created/edited in the editor dialog.
    prompt_editor: Option<PromptDraft>,

    // ----- D4: chat window -----
    /// Weak self reference used by the chat window's close-requested handler.
    self_weak: Weak<RefCell<Controller>>,
    /// The (lazily created) chat window; hidden on close and reused on reopen.
    chat_window: Option<ChatWindow>,
    /// Profile the chat window is attached to (`None` = closed).
    chat_target: Option<ChatTarget>,
    /// In-memory conversation (cleared when the chat window closes).
    chat: Conversation,
    /// Running streaming request, if any.
    chat_stream: Option<ChatStream>,
    /// Periodic timer draining chat stream events while a response streams.
    chat_timer: Timer,
    /// Current composer text (mirrors `App.chat-input`).
    chat_input: String,
    /// Non-fatal chat error shown in the composer area.
    chat_error: String,
    /// Invalid parameter message (disables Send while non-empty).
    chat_params_error: String,
    /// True when the last parameter edit was invalid.
    chat_params_invalid: bool,
    /// Text search filter of the chat import list.
    chat_search: String,
    /// Active tag filter of the chat import list (`None` = all tags).
    chat_tag_filter: Option<String>,
    /// Id / name of the library prompt last imported into the chat (highlight only).
    chat_imported_id: Option<String>,
    chat_imported_name: String,
    /// Persistent bubble model (updated row by row while streaming).
    chat_messages_model: Rc<VecModel<ChatBubble>>,
    /// Whether the attached profile is currently running (input/send enabled).
    chat_ready: bool,
    /// Default parameter values of the current chat (`Reset defaults`).
    chat_defaults: ChatParams,

    // ----- D5: agent window (Rig harness) -----
    /// The (lazily created) agent window; hidden on close and reused on reopen.
    agent_window: Option<AgentWindow>,
    /// Running profile the agent window is attached to (`None` = closed).
    agent_target: Option<ChatTarget>,
    /// Rig session worker, if an agent session is open.
    agent_session: Option<AgentSession>,
    /// Periodic timer draining agent session events.
    agent_timer: Timer,
    /// Current composer text (mirrors `App.agent-input`).
    agent_input: String,
    /// Non-fatal agent error shown in the composer area.
    agent_error: String,
    /// Timeline model (replaced as a whole on each event batch).
    agent_bubbles: Vec<AgentBubble>,
    agent_bubbles_model: Rc<VecModel<AgentBubble>>,
    /// Maps tool call ids / stream part ids to timeline bubble indices.
    agent_tool_ids: Vec<(String, usize)>,
    /// Whether the attached profile is currently running.
    agent_ready: bool,
    /// True from Send until TurnDone/error/cancel of the current agent turn.
    agent_turn_active: bool,
    // D6 policy / pending question
    agent_policy_terminal: bool,
    agent_policy_mode: ApprovalMode,
    agent_pending_question: Option<String>,
    agent_question_text: String,
    agent_question_options: String,
    agent_question_input: String,
    // D8 session history
    agent_session_id: String,
    agent_session_title: String,
    agent_created_at: u64,
    agent_updated_at: u64,
    agent_history_snapshot: Option<serde_json::Value>,
    agent_sessions: Vec<AgentSessionSummary>,
    agent_sessions_model: Rc<VecModel<AgentSessionRow>>,
    agent_scroll_tick: i32,
}

fn backend_position(ws: &LoadedWorkspace, backend_id: Option<&str>) -> i32 {
    let Some(id) = backend_id else { return -1 };
    ws.backends
        .iter()
        .position(|b| b.id == id)
        .map(|i| i as i32)
        .unwrap_or(-1)
}

/// Builds the command preview for the current draft.
/// Returns `(command, error, copy_enabled)`.
fn build_preview(
    draft: &ProfileDraft,
    ws: &LoadedWorkspace,
    registry: &AdapterRegistry,
) -> (String, String, bool) {
    let Some(backend) = draft.backend_id.as_deref().and_then(|id| ws.backend(id)) else {
        return (String::new(), String::new(), false);
    };
    if draft.model.trim().is_empty() {
        return (String::new(), String::new(), false);
    }
    let Some(schema) = schema_for_backend(Some(&backend.id), ws, registry) else {
        return (String::new(), String::new(), false);
    };
    if draft.options.len() != schema.len() {
        return (
            String::new(),
            "Options are out of sync with the adapter schema. Re-select the Local Backend.".into(),
            false,
        );
    }
    if draft
        .options
        .iter()
        .any(|o| o.parse_error.is_some() || o.save_error.is_some())
    {
        return (
            String::new(),
            "Fix the invalid option values above to see the command preview.".into(),
            false,
        );
    }
    if draft.extra_args.iter().any(|a| a.trim().is_empty() || a.contains('\0')) {
        return (
            String::new(),
            "Remove the empty extra argument above to see the command preview.".into(),
            false,
        );
    }
    let Some(port) = draft.port() else {
        return (
            String::new(),
            "Enter a valid port (1–65535) to see the command preview.".into(),
            false,
        );
    };
    let Ok(profile) = draft.to_profile("preview".to_string(), schema) else {
        return (String::new(), String::new(), false);
    };
    let _ = port;
    // Make sure the profile uses the normalized options map built from the schema.
    let Some(adapter) = registry.get(&backend.adapter) else {
        return (
            String::new(),
            format!("Adapter \"{}\" is not available.", backend.adapter),
            false,
        );
    };
    match adapter.build_command(&profile, backend, &ws.root) {
        Ok(cmd) => (cmd.display(), String::new(), true),
        Err(e) => (String::new(), e.to_string(), false),
    }
}

impl Controller {
    /// Creates the controller, registers all UI callbacks and performs the initial load.
    pub fn start(ui: AppWindow) -> Result<Rc<RefCell<Controller>>, String> {
        let config_dir = bootstrap::app_config_dir()?;
        let ctl = Rc::new_cyclic(|weak| {
            RefCell::new(Controller {
                ui,
                config_dir,
                registry: AdapterRegistry::with_builtin(),
                workspace: None,
                watcher: None,
                watcher_error: None,
                model_scan: Vec::new(),
                fermion_models: Vec::new(),
                mlx_models: Vec::new(),
                draft: None,
                selected_id: None,
                issues_dismissed: false,
                backend_editor: None,
                confirm: None,
                options_model: Rc::new(VecModel::default()),
                extra_args_model: Rc::new(VecModel::default()),
                toast_timer: Timer::default(),
                chooser_path: PathBuf::new(),
                supervisor: Supervisor::new(),
                runtime_timer: Timer::default(),
                pending_conflict: None,
                last_profile_rows: Vec::new(),
                profiles_model: Rc::new(VecModel::default()),
                discovery: DiscoveryEngine::new(),
                selected_temp_id: None,
                metrics_cache: None,
                metrics_key: None,
                metrics_fetched_at: None,
                prompt_search: String::new(),
                prompt_tag_filter: None,
                prompt_editor: None,
                self_weak: weak.clone(),
                chat_window: None,
                chat_target: None,
                chat: Conversation::new("", ChatParams::default()),
                chat_stream: None,
                chat_timer: Timer::default(),
                chat_input: String::new(),
                chat_error: String::new(),
                chat_params_error: String::new(),
                chat_params_invalid: false,
                chat_search: String::new(),
                chat_tag_filter: None,
                chat_imported_id: None,
                chat_imported_name: String::new(),
                chat_messages_model: Rc::new(VecModel::default()),
                chat_ready: false,
                chat_defaults: ChatParams::default(),
                agent_window: None,
                agent_target: None,
                agent_session: None,
                agent_timer: Timer::default(),
                agent_input: String::new(),
                agent_error: String::new(),
                agent_bubbles: Vec::new(),
                agent_bubbles_model: Rc::new(VecModel::default()),
                agent_tool_ids: Vec::new(),
                agent_ready: false,
                agent_turn_active: false,
                agent_policy_terminal: false,
                agent_policy_mode: ApprovalMode::Conservative,
                agent_pending_question: None,
                agent_question_text: String::new(),
                agent_question_options: String::new(),
                agent_question_input: String::new(),
                agent_session_id: String::new(),
                agent_session_title: String::new(),
                agent_created_at: 0,
                agent_updated_at: 0,
                agent_history_snapshot: None,
                agent_sessions: Vec::new(),
                agent_sessions_model: Rc::new(VecModel::default()),
                agent_scroll_tick: 0,
            })
        });
        register_callbacks(&ctl);
        {
            // Periodic dashboard refresh: only invokes an action on the UI; never blocks and
            // never touches the supervised processes.
            let controller = ctl.borrow();
            let ui_weak = controller.ui.as_weak();
            controller.runtime_timer.start(TimerMode::Repeated, RUNTIME_TICK, move || {
                if let Some(ui) = ui_weak.upgrade() {
                    ui.global::<Actions>().invoke_runtime_tick();
                }
            });
        }
        ctl.borrow_mut().initialize();
        Ok(ctl)
    }

    /// Shows the main window (called once after startup state has been applied).
    pub fn show(&self) -> Result<(), slint::PlatformError> {
        self.ui.show()
    }

    // -----------------------------------------------------------------------------------
    // Startup, workspace switching and lifecycle
    // -----------------------------------------------------------------------------------

    #[cfg(test)]
    pub(crate) fn ui_weak(&self) -> slint::Weak<AppWindow> {
        self.ui.as_weak()
    }

    #[cfg(test)]
    pub(crate) fn on_external_refresh_for_test(&mut self) {
        self.on_external_refresh();
    }

    #[cfg(test)]
    pub(crate) fn quick_model_selected_for_test(&mut self, index: i32) {
        self.on_model_quick_selected(index);
    }

    #[cfg(test)]
    pub(crate) fn workspace_root_for_test(&self) -> Option<PathBuf> {
        self.workspace.as_ref().map(|w| w.root.clone())
    }

    #[cfg(test)]
    pub(crate) fn chat_window_weak_for_test(&self) -> Option<slint::Weak<ChatWindow>> {
        self.chat_window.as_ref().map(|w| w.as_weak())
    }

    #[cfg(test)]
    pub(crate) fn chat_prompt_text_for_test(&self) -> String {
        self.chat.system_prompt.clone()
    }

    #[cfg(test)]
    pub(crate) fn chat_imported_name_for_test(&self) -> String {
        self.chat_imported_name.clone()
    }

    fn initialize(&mut self) {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let exe = std::env::current_exe().ok();
        let proposal = default_workspace_proposal(&cwd, exe.as_deref());

        match bootstrap::load_bootstrap(&self.config_dir) {
            Ok(Some(saved)) => match store::open_workspace(&saved.workspace, &self.registry) {
                Ok(loaded) => self.apply_workspace(loaded),
                Err(e) => self.enter_chooser(
                    saved.workspace.clone(),
                    format!("The previously selected workspace is not usable: {e}"),
                    false,
                ),
            },
            Ok(None) => self.enter_chooser(proposal, String::new(), true),
            Err(message) => self.enter_chooser(
                proposal,
                format!("{message}. Choose a workspace folder to continue."),
                false,
            ),
        }
    }

    fn enter_chooser(&mut self, path: PathBuf, reason: String, first_launch: bool) {
        // The chat belongs to a profile of the previous workspace: close and clear it.
        self.close_chat();
        // Leaving the workspace only stops monitoring: running children keep running.
        self.supervisor.detach_all();
        self.discovery = DiscoveryEngine::new();
        self.selected_temp_id = None;
        self.pending_conflict = None;
        self.last_profile_rows.clear();
        self.profiles_model.set_vec(Vec::new());
        self.watcher = None;
        self.watcher_error = None;
        self.workspace = None;
        self.draft = None;
        self.selected_id = None;
        self.backend_editor = None;
        self.confirm = None;
        self.model_scan.clear();
        self.fermion_models.clear();
        self.mlx_models.clear();
        self.chooser_path = path.clone();
        self.reset_runtime_ui();
        self.reset_temp_ui();

        let app = self.ui.global::<App>();
        app.set_show_chooser(true);
        app.set_temp_open(false);
        app.set_port_conflict_open(false);
        app.set_chooser_title(if first_launch { "Welcome to llamanager" } else { "Choose a workspace" }.into());
        app.set_chooser_subtitle(
            "Choose a workspace folder. It holds your Local Backends, profiles and settings.".into(),
        );
        app.set_chooser_path(path.to_string_lossy().into_owned().into());
        app.set_chooser_reason(reason.into());
        app.set_chooser_error("".into());
        app.set_settings_open(false);
        app.set_backend_editor_open(false);
        app.set_confirm_open(false);
        app.set_toast_visible(false);
        app.set_issues(ModelRc::new(VecModel::from(Vec::new())));
        app.set_profiles(ModelRc::new(self.profiles_model.clone()));
    }

    /// Installs a freshly loaded workspace as the active one and rebuilds every view.
    fn apply_workspace(&mut self, loaded: LoadedWorkspace) {
        // Switching workspace closes the chat of the previous workspace (nothing is kept).
        self.close_chat();
        // Switching workspace detaches the old processes from monitoring without killing them.
        self.supervisor.detach_all();
        // Temporary profiles belong to the previous workspace; processes are rediscovered.
        self.discovery = DiscoveryEngine::new();
        self.selected_temp_id = None;
        self.reset_temp_ui();
        self.pending_conflict = None;
        self.last_profile_rows.clear();
        self.profiles_model.set_vec(Vec::new());
        self.chooser_path = loaded.root.clone();
        self.workspace = Some(loaded);
        self.draft = None;
        self.selected_id = None;
        self.backend_editor = None;
        self.confirm = None;
        self.issues_dismissed = false;

        {
            let app = self.ui.global::<App>();
            app.set_show_chooser(false);
            app.set_settings_open(false);
            app.set_backend_editor_open(false);
            app.set_confirm_open(false);
            app.set_port_conflict_open(false);
            app.set_settings_error("".into());
            app.set_temp_open(false);
            app.set_editor_open(false);
            app.set_command_preview("".into());
            app.set_command_preview_error("".into());
            app.set_preview_copy_enabled(false);
            app.set_draft_id("".into());
            app.set_draft_name("".into());
            app.set_draft_is_new(false);
            app.set_draft_dirty(false);
            app.set_selected_id("".into());
            app.set_profiles(ModelRc::new(self.profiles_model.clone()));
        }

        self.rescan_models();
        self.restart_watcher();
        // Discover already-running backend processes (adoption / temporary profiles, D3).
        self.reconcile_processes();
        self.refresh_main_ui();
    }

    fn rescan_models(&mut self) {
        match &self.workspace {
            Some(ws) => {
                self.model_scan = scan_model_directories(&ws.root, &ws.settings.model_directories);
                self.fermion_models = discover_downloaded_models();
                self.mlx_models = scan_mlx_model_directories(&ws.root, &ws.settings.model_directories);
            }
            None => {
                self.model_scan.clear();
                self.fermion_models.clear();
                self.mlx_models.clear();
            }
        }
    }

    /// (Re)starts or stops the filesystem watcher according to the workspace settings.
    fn restart_watcher(&mut self) {
        // Drop the previous watcher (and its debounce thread) first.
        self.watcher = None;
        let Some(ws) = &self.workspace else {
            self.watcher_error = None;
            return;
        };
        if !ws.settings.watcher_enabled {
            self.watcher_error = None;
            return;
        }
        let ui_weak = self.ui.as_weak();
        let on_change = move || {
            let ui_weak = ui_weak.clone();
            let _ = slint::invoke_from_event_loop(move || {
                if let Some(ui) = ui_weak.upgrade() {
                    ui.global::<Actions>().invoke_external_refresh();
                }
            });
        };
        match WorkspaceWatcher::start(&ws.root, DEFAULT_DEBOUNCE, on_change) {
            Ok(watcher) => {
                self.watcher = Some(watcher);
                self.watcher_error = None;
            }
            Err(e) => {
                self.watcher = None;
                self.watcher_error = Some(e.to_string());
            }
        }
    }

    /// Reloads the workspace from disk, reconciling the editor with external changes.
    ///
    /// * clean saved draft: re-synced from the file (or closed if the file vanished/became invalid);
    /// * clean new draft: rebuilt from fresh defaults (nothing was typed yet);
    /// * dirty draft: kept untouched so unsaved edits are never lost;
    /// * structural problems (workspace folder gone) send the user back to the chooser.
    fn reload_from_disk(&mut self, announce: bool) {
        let Some(root) = self.workspace.as_ref().map(|w| w.root.clone()) else {
            return;
        };
        match store::load_workspace(&root, &self.registry) {
            Ok(new_ws) => {
                let watcher_should_run = new_ws.settings.watcher_enabled;
                let watcher_mismatch = watcher_should_run != self.watcher.is_some();
                self.workspace = Some(new_ws);
                self.issues_dismissed = false;
                self.rescan_models();
                if watcher_mismatch {
                    self.restart_watcher();
                }
                // Re-scan processes on every reload (manual Refresh, watcher, saves): running
                // processes are never disturbed, new ones are adopted, vanished temps dropped.
                self.reconcile_processes();
                let ok = self.reconcile_editor_after_reload();
                self.refresh_main_ui();
                if announce {
                    if ok {
                        self.toast("Workspace reloaded", false);
                    } else {
                        self.toast("Workspace reloaded — unsaved edits kept", false);
                    }
                }
            }
            Err(e) => {
                self.enter_chooser(
                    root,
                    format!("The workspace is no longer accessible: {e}. Choose another folder."),
                    false,
                );
            }
        }
    }

    /// Reconciles the editor draft with a freshly loaded workspace. Returns `false` when a
    /// dirty draft was kept untouched.
    fn reconcile_editor_after_reload(&mut self) -> bool {
        let Some(ws) = self.workspace.clone() else {
            return true;
        };
        let Some(draft) = self.draft.clone() else {
            return true;
        };
        if draft.dirty {
            // Keep the user's edits. Lists, labels and notes are refreshed by the caller.
            return false;
        }
        match draft.mode {
            DraftMode::Existing => {
                let id = draft.id.clone().unwrap_or_default();
                match ws.profile(&id) {
                    Some(profile) => {
                        self.draft = Some(ProfileDraft::from_profile(profile, &ws, &self.registry));
                        self.selected_id = Some(id);
                        self.push_draft_to_ui();
                    }
                    None => {
                        // The profile was deleted or became invalid on disk.
                        self.draft = None;
                        self.selected_id = None;
                        let app = self.ui.global::<App>();
                        app.set_editor_open(false);
                        app.set_selected_id("".into());
                        app.set_command_preview("".into());
                        app.set_command_preview_error("".into());
                        app.set_preview_copy_enabled(false);
                    }
                }
            }
            DraftMode::New => {
                self.draft = Some(ProfileDraft::new(&ws, &self.registry));
                self.push_draft_to_ui();
            }
        }
        true
    }

    /// Refreshes top bar, profile list, issues, settings lists, dropdown labels and watcher
    /// status from `self.workspace` (without touching draft fields).
    fn refresh_main_ui(&mut self) {
        let Some(ws) = self.workspace.clone() else {
            return;
        };
        let profile_rows = self.rows_now(&ws);
        let issues = if self.issues_dismissed { Vec::new() } else { view::issue_rows(&ws) };
        self.sync_profile_rows(profile_rows);

        {
            let app = self.ui.global::<App>();
            app.set_workspace_path(ws.root.to_string_lossy().into_owned().into());
            app.set_selected_id(self.selected_id.clone().unwrap_or_default().into());
            app.set_issues(ModelRc::new(VecModel::from(issues)));
            app.set_backends(ModelRc::new(VecModel::from(view::backend_rows(&ws, &self.registry))));
            app.set_model_dirs(ModelRc::new(VecModel::from(view::model_dir_rows(&ws))));
            app.set_settings_watcher_enabled(ws.settings.watcher_enabled);
        }

        // Dropdown labels and quick model list. This may reset the backend ComboBox index,
        // so the current draft's backend position is pushed again right after.
        self.refresh_labels_ui(&ws);

        if self.draft.is_none() {
            let app = self.ui.global::<App>();
            app.set_editor_open(false);
            app.set_command_preview("".into());
            app.set_command_preview_error("".into());
            app.set_preview_copy_enabled(false);
        } else if self.draft.as_ref().is_some_and(|d| d.dirty) {
            // Dirty draft kept: refresh live notes/preview (e.g. quick-list hint changed).
            self.update_editor_notes_and_preview();
        }

        self.update_watcher_status();
        self.refresh_prompt_lists();
        self.update_runtime_ui();
        self.update_temp_ui();
    }

    fn refresh_labels_ui(&self, ws: &LoadedWorkspace) {
        let app = self.ui.global::<App>();
        app.set_backend_labels(ModelRc::new(VecModel::from(view::backend_labels(ws, &self.registry))));
        app.set_has_backends(!ws.backends.is_empty());

        let kind = model_source_kind_for_schema(
            self.draft.as_ref().and_then(|d| d.backend_id.as_deref()),
            ws,
            &self.registry,
        );
        match kind {
            ModelSourceKind::FermionModel => {
                let mut labels: Vec<SharedString> =
                    Vec::with_capacity(self.fermion_models.len() + 1);
                labels.push(SharedString::from("Select a downloaded Fermion model…"));
                for model in &self.fermion_models {
                    labels.push(SharedString::from(model.label()));
                }
                let hint = if self.fermion_models.is_empty() {
                    "No downloaded Fermion language models found locally (Neutrino-2, Neutrino-8B, Neutrino-0.6B). Download one with Fermion outside the app, or enter a local model path. The app never downloads models.".to_string()
                } else {
                    format!(
                        "{} downloaded Fermion language model(s) found locally. Only downloaded models are listed; the app never downloads models. You can also enter a local model path.",
                        self.fermion_models.len()
                    )
                };
                app.set_model_quick_hint(hint.into());
                app.set_model_quick_labels(ModelRc::new(VecModel::from(labels)));
                app.set_model_quick_enabled(!self.fermion_models.is_empty());
                app.set_model_quick_index(0);
            }
            ModelSourceKind::MlxSnapshot => {
                let mut labels: Vec<SharedString> = Vec::with_capacity(self.mlx_models.len() + 1);
                labels.push(SharedString::from("Select an MLX model snapshot…"));
                for model in &self.mlx_models {
                    labels.push(SharedString::from(format!(
                        "{}  ·  {}",
                        model.name,
                        model.size_display()
                    )));
                }
                let dir_count = ws.settings.model_directories.len();
                let hint = if dir_count == 0 {
                    "No model folders configured. Add folders in Settings to populate this list, or use Browse… to pick an MLX model folder.".to_string()
                } else if self.mlx_models.is_empty() {
                    format!(
                        "No complete MLX model snapshots found in the {dir_count} configured model folder(s). Install one with the MLX helper script or choose its folder with Browse…."
                    )
                } else {
                    format!(
                        "{} MLX model snapshot(s) found in the {dir_count} configured model folder(s). Picking one fills the model path above.",
                        self.mlx_models.len()
                    )
                };
                app.set_model_quick_hint(hint.into());
                app.set_model_quick_labels(ModelRc::new(VecModel::from(labels)));
                app.set_model_quick_enabled(!self.mlx_models.is_empty());
                app.set_model_quick_index(0);
            }
            ModelSourceKind::GgufFile => {
                let mut labels: Vec<SharedString> = Vec::with_capacity(self.model_scan.len() + 1);
                labels.push(SharedString::from(QUICK_MODEL_PLACEHOLDER));
                for model in &self.model_scan {
                    labels.push(SharedString::from(format!(
                        "{}  ·  {}",
                        model.file_name,
                        model.size_display()
                    )));
                }
                let dir_count = ws.settings.model_directories.len();
                let hint = if dir_count == 0 {
                    "No model folders configured. Add folders in Settings to populate this list, or use Browse… to pick a .gguf file.".to_string()
                } else if self.model_scan.is_empty() {
                    format!(
                        "No .gguf files found in the {dir_count} configured model folder(s). Check Settings → Model directories."
                    )
                } else {
                    format!(
                        "{} .gguf model(s) found in the {dir_count} configured model folder(s). Picking one fills the model path above.",
                        self.model_scan.len()
                    )
                };
                app.set_model_quick_hint(hint.into());
                app.set_model_quick_labels(ModelRc::new(VecModel::from(labels)));
                app.set_model_quick_enabled(!self.model_scan.is_empty());
                app.set_model_quick_index(0);
            }
        }

        if let Some(draft) = &self.draft {
            app.set_backend_index(backend_position(ws, draft.backend_id.as_deref()));
        } else {
            app.set_backend_index(-1);
        }
    }

    fn update_watcher_status(&self) {
        let app = self.ui.global::<App>();
        let enabled = self
            .workspace
            .as_ref()
            .map(|w| w.settings.watcher_enabled)
            .unwrap_or(false);
        let active = enabled && self.watcher.is_some();
        let (state, note, settings_note) = if self.workspace.is_none() {
            ("off", "Watcher off".to_string(), String::new())
        } else if !enabled {
            (
                "off",
                "Watcher off".to_string(),
                "Disabled — files are only reloaded with the Refresh button.".to_string(),
            )
        } else if active {
            (
                "on",
                "Watcher on".to_string(),
                "Active — watching backends/, profiles/, system-prompts/ and settings.json (debounced 400 ms).".to_string(),
            )
        } else {
            let err = self.watcher_error.clone().unwrap_or_else(|| "unknown error".to_string());
            (
                "error",
                "Watcher error".to_string(),
                format!("Could not start the filesystem watcher ({err}). Use the Refresh button to reload files."),
            )
        };
        app.set_watcher_enabled(enabled);
        app.set_watcher_active(active);
        app.set_watcher_state(state.into());
        app.set_watcher_note(note.into());
        app.set_settings_watcher_enabled(enabled);
        app.set_settings_watcher_active(active);
        app.set_settings_watcher_note(settings_note.into());
    }

    fn toast(&mut self, text: impl Into<String>, error: bool) {
        let app = self.ui.global::<App>();
        app.set_toast_text(text.into().into());
        app.set_toast_error(error);
        app.set_toast_visible(true);
        let ui_weak = self.ui.as_weak();
        self.toast_timer.start(TimerMode::SingleShot, Duration::from_millis(2800), move || {
            if let Some(ui) = ui_weak.upgrade() {
                ui.global::<App>().set_toast_visible(false);
            }
        });
    }

    // -----------------------------------------------------------------------------------
    // Runtime dashboard: state, PID, uptime (D2)
    // -----------------------------------------------------------------------------------

    fn reset_runtime_ui(&self) {
        let app = self.ui.global::<App>();
        app.set_runtime_state("stopped".into());
        app.set_runtime_pid("".into());
        app.set_runtime_uptime("".into());
        app.set_runtime_address("".into());
        app.set_runtime_error("".into());
        app.set_runtime_note("".into());
        app.set_runtime_compat_warning("".into());
        app.set_runtime_metrics_visible(false);
        app.set_runtime_metrics_line("".into());
        app.set_can_start(false);
        app.set_can_stop(false);
        app.set_can_restart(false);
        app.set_can_chat(false);
        app.set_can_agent(false);
    }

    /// Fetches Fermion `/api/status` for the selected running Fermion profile (throttled to
    /// ~1.5 s). Failures are non-fatal; the metrics row shows a placeholder.
    fn refresh_fermion_metrics(&mut self) {
        let Some(ws) = self.workspace.clone() else {
            self.metrics_cache = None;
            self.metrics_key = None;
            self.metrics_fetched_at = None;
            return;
        };
        let profile = self
            .draft
            .as_ref()
            .filter(|d| d.mode == DraftMode::Existing)
            .and_then(|d| d.id.as_deref())
            .and_then(|id| ws.profile(id));
        let Some(profile) = profile else {
            self.metrics_cache = None;
            self.metrics_key = None;
            self.metrics_fetched_at = None;
            return;
        };
        let has_metrics = ws
            .backend(&profile.backend)
            .and_then(|b| self.registry.get(&b.adapter))
            .is_some_and(|a| a.has_runtime_metrics());
        let running = self.supervisor.state(&profile.id) == ProcessState::Running;
        if !has_metrics || !running {
            self.metrics_cache = None;
            self.metrics_key = None;
            self.metrics_fetched_at = None;
            return;
        }
        let (host, port) = match self.supervisor.status(&profile.id) {
            Some(status) if status.state.is_active() => (status.host.clone(), status.port),
            _ => (profile.host.clone(), profile.port),
        };
        let key = (profile.id.clone(), host.clone(), port);
        let due = self.metrics_key.as_ref() != Some(&key)
            || self
                .metrics_fetched_at
                .map(|t| t.elapsed() >= Duration::from_millis(1500))
                .unwrap_or(true);
        if due {
            self.metrics_key = Some(key);
            self.metrics_fetched_at = Some(Instant::now());
            self.metrics_cache = metrics::fetch_fermion_status(&host, port).ok();
        }
    }

    /// Periodic tick from the `runtime-timer` (about twice per second): reaps finished
    /// monitor threads and refreshes rows, state, PID and uptime. Cheap when idle (no
    /// model/property writes happen unless something changed).
    fn on_runtime_tick(&mut self) {
        if self.workspace.is_none() || self.ui.global::<App>().get_show_chooser() {
            return;
        }
        self.supervisor.reap();
        // Temporary profiles exist only while their adopted process is alive: a stopped or
        // externally killed process removes the temporary row on the next tick (the process
        // itself is never touched here).
        let dropped = self.discovery.drop_dead_temps(&mut self.supervisor);
        if dropped
            .iter()
            .any(|id| self.selected_temp_id.as_deref() == Some(id.as_str()))
        {
            self.selected_temp_id = None;
            self.reset_temp_ui();
            let app = self.ui.global::<App>();
            app.set_temp_open(false);
            app.set_selected_id("".into());
        }
        self.refresh_fermion_metrics();
        self.refresh_runtime_ui();
        // If the profile of an open chat stopped (or restarted), enable/disable the chat.
        self.sync_chat_availability();
        self.sync_agent_availability();
    }

    /// Refreshes the profile list and the runtime bar of the selected profile.
    fn refresh_runtime_ui(&mut self) {
        let Some(ws) = self.workspace.clone() else {
            return;
        };
        let rows = self.rows_now(&ws);
        self.sync_profile_rows(rows);
        self.update_runtime_ui();
        self.update_temp_ui();
    }

    // -----------------------------------------------------------------------------------
    // Discovery, temporary profiles and conflicts (D3)
    // -----------------------------------------------------------------------------------

    /// Temporary profiles ordered by PID.
    fn temp_list(&self) -> Vec<TemporaryProfile> {
        let mut temps: Vec<TemporaryProfile> = self.discovery.temps().cloned().collect();
        temps.sort_by_key(|t| t.pid);
        temps
    }

    fn conflicts_now(&self, ws: &LoadedWorkspace) -> PortConflicts {
        let ctx = discovery_context(ws, &self.registry);
        self.discovery.conflicts(&ctx, &self.supervisor)
    }

    /// Profile list rows: saved profiles + temporary profiles, with IP/port conflict flags.
    fn rows_now(&self, ws: &LoadedWorkspace) -> Vec<ProfileRow> {
        let conflicts = self.conflicts_now(ws);
        let temps = self.temp_list();
        view::profile_rows(ws, &self.supervisor, &temps, &conflicts, &self.registry)
    }

    /// Re-scans the OS process table and reconciles it with the workspace and the supervisor:
    /// exact matches are adopted as the saved profile running, unmatched/unparseable processes
    /// become temporary profiles (SPEC §4.5). Never signals any process.
    fn reconcile_processes(&mut self) {
        let Some(ws) = self.workspace.clone() else { return };
        let ctx = discovery_context(&ws, &self.registry);
        self.discovery.reconcile(&ctx, &mut self.supervisor);
        if let Some(id) = self.selected_temp_id.clone()
            && self.discovery.temp(&id).is_none()
        {
            self.selected_temp_id = None;
            self.selected_id = None;
            self.reset_temp_ui();
            let app = self.ui.global::<App>();
            app.set_temp_open(false);
            app.set_selected_id("".into());
        }
    }

    fn reset_temp_ui(&self) {
        let app = self.ui.global::<App>();
        app.set_temp_id("".into());
        app.set_temp_name("".into());
        app.set_temp_subtitle("".into());
        app.set_temp_state("running".into());
        app.set_temp_pid("".into());
        app.set_temp_uptime("".into());
        app.set_temp_address("".into());
        app.set_temp_command("".into());
        app.set_temp_parse_error("".into());
        app.set_temp_note("".into());
        app.set_temp_conflict("".into());
        app.set_temp_fields(ModelRc::new(VecModel::from(Vec::new())));
        app.set_can_temp_stop(false);
        app.set_can_temp_register(false);
        app.set_can_temp_chat(false);
    }

    /// Updates the temporary profile detail pane from the selected temporary id, the
    /// discovery state and the supervisor (state, PID, uptime, deduced fields, conflict).
    fn update_temp_ui(&self) {
        let app = self.ui.global::<App>();
        let Some(id) = self.selected_temp_id.as_deref() else {
            app.set_temp_open(false);
            return;
        };
        let Some(ws) = &self.workspace else {
            app.set_temp_open(false);
            return;
        };
        let Some(temp) = self.discovery.temp(id) else {
            app.set_temp_open(false);
            return;
        };
        let status = self.supervisor.status(id);
        let state = status.as_ref().map(|s| s.state).unwrap_or(ProcessState::Running);
        let pid = status.as_ref().and_then(|s| s.pid).map(|p| p.to_string()).unwrap_or_default();
        let uptime = status.as_ref().and_then(|s| s.uptime()).map(format_uptime).unwrap_or_default();
        let (host, port) = match &status {
            Some(st) if st.state.is_active() => (Some(st.host.clone()), Some(st.port)),
            _ => (temp.host.clone(), temp.port),
        };
        let address = match (host.as_deref(), port) {
            (Some(h), Some(p)) if !h.is_empty() && p != 0 => format!("{h}:{p}"),
            _ => "address unknown".to_string(),
        };
        let conflicts = self.conflicts_now(ws);
        let conflict_text = view::temp_conflict_text(temp, ws, &self.supervisor, &conflicts);

        // Deduced fields: base fields always when known; options/extra when parsed.
        let mut fields: Vec<TempFieldRow> = Vec::new();
        let backend_label = match ws.backend(&temp.backend_id) {
            Some(backend) => match self.registry.get(&backend.adapter) {
                Some(adapter) => format!("{} — {}", backend.name, adapter.label()),
                None => format!("{} — {}", backend.name, backend.adapter),
            },
            None => temp.backend_id.clone(),
        };
        let field = |label: &str, value: String| TempFieldRow {
            label: SharedString::from(label.to_string()),
            value: SharedString::from(value),
        };
        fields.push(field("Backend", backend_label));
        if !temp.model.is_empty() {
            fields.push(field("Model", temp.model.clone()));
        }
        if let Some(alias) = &temp.alias {
            fields.push(field("Alias", alias.clone()));
        }
        if let Some(h) = &host {
            fields.push(field("Host", h.clone()));
        }
        if let Some(p) = port {
            fields.push(field("Port", p.to_string()));
        }
        if let Some(spec) = &temp.parsed {
            for (key, value) in &spec.options {
                fields.push(field(key, value.display()));
            }
            if !spec.extra.is_empty() {
                fields.push(field("Extra args", spec.extra_args().join(" ")));
            }
        }

        let active = state.is_active();
        let note = if temp.can_register() {
            "Matched no saved profile — not saved on disk. Stop it or Register it as a saved profile."
        } else {
            "Unparseable command line — only Stop is available."
        };
        app.set_temp_id(temp.id.clone().into());
        app.set_temp_name(temp.name.clone().into());
        app.set_temp_subtitle(address.clone().into());
        app.set_temp_state(state.as_str().into());
        app.set_temp_pid(pid.into());
        app.set_temp_uptime(uptime.into());
        app.set_temp_address(address.into());
        app.set_temp_command(temp.raw_command.clone().into());
        app.set_temp_parse_error(temp.parse_error.clone().unwrap_or_default().into());
        app.set_temp_note(note.into());
        app.set_temp_conflict(conflict_text.into());
        app.set_temp_fields(ModelRc::new(VecModel::from(fields)));
        app.set_can_temp_stop(active);
        app.set_can_temp_register(temp.can_register());
        // Chat is available for a running temporary process whose adapter supports chat
        // and whose address is known (including adopted external llama-server processes).
        let supports_chat = ws
            .backend(&temp.backend_id)
            .and_then(|b| self.registry.get(&b.adapter))
            .is_some_and(|a| a.supports_chat());
        let address_known = matches!((host.as_deref(), port), (Some(h), Some(p)) if !h.is_empty() && p != 0);
        app.set_can_temp_chat(state == ProcessState::Running && supports_chat && address_known);
        app.set_temp_open(true);
    }

    /// Updates the persistent profile-row model with `rows`: only changed rows are written
    /// (no model reset), so the list keeps its scroll position while uptime ticks.
    fn sync_profile_rows(&mut self, rows: Vec<ProfileRow>) {
        if rows == self.last_profile_rows {
            return;
        }
        if self.profiles_model.row_count() != rows.len() {
            self.profiles_model.set_vec(rows.clone());
        } else {
            for (index, row) in rows.iter().enumerate() {
                if self.last_profile_rows.get(index) != Some(row) {
                    self.profiles_model.set_row_data(index, row.clone());
                }
            }
        }
        self.last_profile_rows = rows;
        self.ui
            .global::<App>()
            .set_profiles(ModelRc::new(self.profiles_model.clone()));
    }

    /// Computes the runtime bar (state, PID, uptime, address, error, note, button enabling)
    /// from the selected draft and the supervisor. `stopped` for new/unsaved profiles.
    fn update_runtime_ui(&self) {
        let Some(ws) = &self.workspace else {
            self.reset_runtime_ui();
            return;
        };
        let Some(draft) = &self.draft else {
            self.reset_runtime_ui();
            return;
        };
        let draft_address = {
            let host = draft.host.trim();
            let port = draft.port_text.trim();
            match (host.is_empty(), port.is_empty()) {
                (false, false) => format!("{host}:{port}"),
                (false, true) => host.to_string(),
                _ => String::new(),
            }
        };
        let profile = if draft.mode == DraftMode::Existing {
            draft.id.as_deref().and_then(|id| ws.profile(id))
        } else {
            None
        };
        let app = self.ui.global::<App>();
        let compat_warning = draft
            .backend_id
            .as_deref()
            .and_then(|id| ws.health(id))
            .and_then(|h| h.version_warning.clone())
            .unwrap_or_default();
        app.set_runtime_compat_warning(compat_warning.into());
        let Some(profile) = profile else {
            // New / unsaved profile: nothing can be started until it is saved.
            app.set_runtime_state("stopped".into());
            app.set_runtime_pid("".into());
            app.set_runtime_uptime("".into());
            app.set_runtime_address(draft_address.into());
            app.set_runtime_error("".into());
            app.set_runtime_note("Save the profile to start it.".into());
            app.set_runtime_metrics_visible(false);
            app.set_runtime_metrics_line("".into());
            app.set_can_start(false);
            app.set_can_stop(false);
            app.set_can_restart(false);
            app.set_can_chat(false);
            app.set_can_agent(false);
            return;
        };

        let status = self
            .supervisor
            .status(&profile.id)
            .unwrap_or_else(|| ProcessStatus::stopped(&profile.host, profile.port));
        let state = status.state;
        let active = state.is_active();
        let (pid, uptime) = match (state, status.pid) {
            (ProcessState::Starting | ProcessState::Running | ProcessState::Stopping, Some(pid)) => (
                pid.to_string(),
                status.uptime().map(format_uptime).unwrap_or_default(),
            ),
            _ => (String::new(), String::new()),
        };
        let address = if active {
            format!("{}:{}", status.host, status.port)
        } else {
            format!("{}:{}", profile.host, profile.port)
        };
        let error = if state == ProcessState::Error {
            status.error.clone().unwrap_or_else(|| "Process error".to_string())
        } else {
            String::new()
        };
        let note = if draft.dirty {
            if active {
                "Unsaved changes — stop still works; save before restarting.".to_string()
            } else {
                "Unsaved changes — save the profile before starting it.".to_string()
            }
        } else if active && (status.host != profile.host || status.port != profile.port) {
            format!(
                "Running on {}:{} — Restart to apply {}:{}.",
                status.host, status.port, profile.host, profile.port
            )
        } else {
            String::new()
        };
        let can_start =
            !draft.dirty && matches!(state, ProcessState::Stopped | ProcessState::Error);
        let can_stop = matches!(
            state,
            ProcessState::Starting | ProcessState::Running | ProcessState::Error
        );
        // Restart makes sense for a running process or to retry after an error; in `stopped`
        // Start covers launching and in `starting`/`stopping` the transition is already in
        // progress (Stop is available). Disabled with unsaved edits.
        let can_restart = !draft.dirty && matches!(state, ProcessState::Running | ProcessState::Error);

        app.set_runtime_state(state.as_str().into());
        app.set_runtime_pid(pid.into());
        app.set_runtime_uptime(uptime.into());
        app.set_runtime_address(address.into());
        app.set_runtime_error(error.into());
        app.set_runtime_note(note.into());
        app.set_can_start(can_start);
        app.set_can_stop(can_stop);
        app.set_can_restart(can_restart);
        // Chat (D4): enabled only when the profile is running and its adapter supports chat.
        let backend_adapter = ws
            .backend(&profile.backend)
            .and_then(|b| self.registry.get(&b.adapter));
        let supports_chat = backend_adapter.is_some_and(|a| a.supports_chat());
        let supports_tools = backend_adapter.is_some_and(|a| a.supports_tools());
        app.set_can_chat(state == ProcessState::Running && supports_chat);
        app.set_can_agent(state == ProcessState::Running && supports_tools);
        // Compact Fermion metrics row: selected running Fermion profile only.
        let has_metrics = backend_adapter.is_some_and(|a| a.has_runtime_metrics());
        if has_metrics && state == ProcessState::Running {
            let key = (profile.id.clone(), status.host.clone(), status.port);
            let line = if self.metrics_key.as_ref() == Some(&key) {
                self.metrics_cache
                    .as_ref()
                    .map(FermionStatus::format_line)
                    .filter(|l| !l.is_empty())
                    .unwrap_or_else(|| "metrics unavailable".to_string())
            } else {
                "loading metrics…".to_string()
            };
            app.set_runtime_metrics_visible(true);
            app.set_runtime_metrics_line(line.into());
        } else {
            app.set_runtime_metrics_visible(false);
            app.set_runtime_metrics_line("".into());
        }
    }

    // -----------------------------------------------------------------------------------
    // Start / Stop / Restart and occupied ports (SPEC §6.2)
    // -----------------------------------------------------------------------------------

    /// Id of the selected profile, only when it is a saved (existing) profile.
    fn selected_existing_id(&self) -> Option<String> {
        let draft = self.draft.as_ref()?;
        if draft.mode == DraftMode::Existing { draft.id.clone() } else { None }
    }

    /// Validates the profile/backend/model, builds the adapter command and the start request.
    fn build_start_request(
        &self,
        ws: &LoadedWorkspace,
        profile: &Profile,
    ) -> Result<StartRequest, String> {
        let issues = store::validate_profile(profile, &ws.root, &ws.backends, &self.registry);
        let errors: Vec<String> = issues
            .iter()
            .filter(|i| i.is_error())
            .map(|i| i.to_string())
            .collect();
        if !errors.is_empty() {
            return Err(format!("Cannot start \"{}\": {}", profile.name, errors.join("; ")));
        }
        let backend = ws.backend(&profile.backend).ok_or_else(|| {
            format!("Cannot start \"{}\": Local Backend \"{}\" not found.", profile.name, profile.backend)
        })?;
        let Some(adapter) = self.registry.get(&backend.adapter) else {
            return Err(format!(
                "Cannot start \"{}\": adapter \"{}\" is not available.",
                profile.name, backend.adapter
            ));
        };
        // Missing model files are only a warning in the config store for llama.cpp, but they
        // block Start; Fermion also requires locally downloaded weights (no implicit download).
        adapter
            .check_model_available(profile, &ws.root)
            .map_err(|message| format!("Cannot start \"{}\": {message}", profile.name))?;
        let command = adapter
            .build_command(profile, backend, &ws.root)
            .map_err(|e| format!("Cannot start \"{}\": {e}", profile.name))?;
        let working_dir = resolve_path(&ws.root, &backend.directory);
        Ok(StartRequest {
            id: profile.id.clone(),
            program: command.program,
            args: command.args,
            working_dir: Some(working_dir),
            env: Vec::new(),
            host: profile.host.clone(),
            port: profile.port,
            lifecycle: adapter.lifecycle(),
        })
    }

    fn on_start_profile(&mut self) {
        let Some(draft) = self.draft.clone() else { return };
        let Some(id) = self.selected_existing_id() else {
            self.toast("Save the profile before starting it", true);
            return;
        };
        if draft.dirty {
            self.toast("Save the profile before starting it", true);
            return;
        }
        self.start_profile_by_id(&id);
    }

    /// Start flow (SPEC §6.2): validate → port check (blocking dialog on conflict) → spawn.
    fn start_profile_by_id(&mut self, id: &str) {
        let Some(ws) = self.workspace.clone() else { return };
        let Some(profile) = ws.profile(id).cloned() else {
            self.toast(format!("Profile \"{id}\" no longer exists"), true);
            self.refresh_runtime_ui();
            return;
        };
        let state = self.supervisor.state(&profile.id);
        if state.is_active() {
            self.toast(format!("\"{}\" is already {}.", profile.name, state.as_str()), false);
            self.refresh_runtime_ui();
            return;
        }
        let request = match self.build_start_request(&ws, &profile) {
            Ok(request) => request,
            Err(message) => {
                self.toast(message, true);
                self.refresh_runtime_ui();
                return;
            }
        };
        // Blocked if the address is occupied on the machine OR if a known active process this
        // app is tracking (including adopted/temporary ones) already uses the same address.
        if self.known_occupier_active(&ws, &profile) || !port::is_port_free(&profile.host, profile.port) {
            self.open_port_conflict(&ws, &profile);
            return;
        }
        self.launch(request, &profile.name, false);
    }

    /// Whether another tracked active process (saved running profile or temporary profile)
    /// already uses the same normalized `host:port` as `profile`.
    fn known_occupier_active(&self, ws: &LoadedWorkspace, profile: &Profile) -> bool {
        let saved = ws.profiles.iter().any(|other| {
            other.id != profile.id
                && self.supervisor.status(&other.id).is_some_and(|status| {
                    status.state.is_active()
                        && port::same_host_port(&status.host, status.port, &profile.host, profile.port)
                })
        });
        if saved {
            return true;
        }
        self.discovery.temps().any(|temp| {
            self.supervisor.status(&temp.id).is_some_and(|status| {
                status.state.is_active()
                    && port::same_host_port(&status.host, status.port, &profile.host, profile.port)
            })
        })
    }

    /// Describes who occupies the profile's address, as far as it is known: a saved profile
    /// that is running (started by the app or adopted), a temporary profile (unmatched
    /// external process), or an unknown process.
    fn describe_occupier(&self, ws: &LoadedWorkspace, profile: &Profile) -> String {
        let mut known: Vec<String> = Vec::new();
        for other in &ws.profiles {
            if other.id == profile.id {
                continue;
            }
            if let Some(status) = self.supervisor.status(&other.id) {
                if status.state.is_active()
                    && port::same_host_port(
                        &status.host,
                        status.port,
                        &profile.host,
                        profile.port,
                    )
                {
                    let pid = status.pid.map(|p| format!(", PID {p}")).unwrap_or_default();
                    known.push(format!(
                        "profile \"{}\" ({}) — {} on {}:{}{}",
                        other.name,
                        other.id,
                        status.state.as_str(),
                        status.host,
                        status.port,
                        pid
                    ));
                }
            }
        }
        for temp in self.discovery.temps() {
            if let Some(status) = self.supervisor.status(&temp.id) {
                if status.state.is_active()
                    && port::same_host_port(&status.host, status.port, &profile.host, profile.port)
                {
                    let pid = status.pid.map(|p| format!(", PID {p}")).unwrap_or_default();
                    known.push(format!(
                        "temporary profile \"{}\" ({}, external process) — {} on {}:{}{}",
                        temp.name,
                        temp.id,
                        status.state.as_str(),
                        status.host,
                        status.port,
                        pid
                    ));
                }
            }
        }
        if known.is_empty() {
            format!(
                "an unknown process is listening on {}:{}",
                profile.host, profile.port
            )
        } else {
            known.join("; ")
        }
    }

    fn open_port_conflict(&mut self, ws: &LoadedWorkspace, profile: &Profile) {
        // Never propose a port used by another saved profile or by an active process.
        let mut reserved: Vec<u16> = ws
            .profiles
            .iter()
            .filter(|p| p.id != profile.id)
            .map(|p| p.port)
            .collect();
        for p in &ws.profiles {
            if let Some(status) = self.supervisor.status(&p.id) {
                if status.state.is_active() {
                    reserved.push(status.port);
                }
            }
        }
        for temp in self.discovery.temps() {
            if let Some(status) = self.supervisor.status(&temp.id) {
                if status.state.is_active() {
                    reserved.push(status.port);
                }
            }
        }
        let Some(proposed) = port::find_free_port(&profile.host, profile.port, &reserved) else {
            self.toast(
                format!(
                    "{}:{} is in use and no free port was found nearby.",
                    profile.host, profile.port
                ),
                true,
            );
            self.refresh_runtime_ui();
            return;
        };
        let occupier = self.describe_occupier(ws, profile);
        self.pending_conflict = Some(PendingConflict {
            profile_id: profile.id.clone(),
            proposed_port: proposed,
        });
        let app = self.ui.global::<App>();
        app.set_port_conflict_address(format!("{}:{}", profile.host, profile.port).into());
        app.set_port_conflict_occupier(occupier.into());
        app.set_port_conflict_message(
            format!(
                "Starting \"{}\" is blocked. Confirm to change its port from {} to {} (saved to profiles/{}.json) and start it — cancel leaves the profile unchanged.",
                profile.name, profile.port, proposed, profile.id
            )
            .into(),
        );
        app.set_port_conflict_label(format!("Use Port {proposed} & Start").into());
        app.set_port_conflict_open(true);
    }

    fn on_port_conflict_cancelled(&mut self) {
        let had_pending = self.pending_conflict.take().is_some();
        self.ui.global::<App>().set_port_conflict_open(false);
        if had_pending {
            self.toast("Start cancelled — profile unchanged", false);
        }
        self.refresh_runtime_ui();
    }

    fn on_port_conflict_confirmed(&mut self) {
        let Some(pending) = self.pending_conflict.take() else {
            self.ui.global::<App>().set_port_conflict_open(false);
            return;
        };
        self.ui.global::<App>().set_port_conflict_open(false);
        let Some(ws) = self.workspace.clone() else { return };
        let Some(mut profile) = ws.profile(&pending.profile_id).cloned() else {
            self.toast("The profile no longer exists — start cancelled", true);
            self.refresh_runtime_ui();
            return;
        };
        profile.port = pending.proposed_port;
        match store::save_profile(&ws, &self.registry, &profile) {
            Ok(_) => match store::load_workspace(&ws.root, &self.registry) {
                Ok(new_ws) => {
                    self.workspace = Some(new_ws);
                    self.issues_dismissed = false;
                    self.rescan_models();
                    self.reconcile_processes();
                    let _ = self.reconcile_editor_after_reload();
                    self.refresh_main_ui();
                    self.toast(
                        format!(
                            "\"{}\" updated to port {} — starting",
                            profile.name, pending.proposed_port
                        ),
                        false,
                    );
                    self.start_profile_by_id(&pending.profile_id);
                }
                Err(e) => {
                    self.enter_chooser(
                        ws.root.clone(),
                        format!("The workspace is no longer accessible: {e}. Choose another folder."),
                        false,
                    );
                }
            },
            Err(e) => {
                self.toast(format!("Could not update the port: {e} — nothing was started"), true);
                self.refresh_runtime_ui();
            }
        }
    }

    fn on_stop_profile(&mut self) {
        let Some(id) = self.selected_existing_id() else { return };
        let name = self
            .workspace
            .as_ref()
            .and_then(|ws| ws.profile(&id))
            .map(|p| p.name.clone())
            .unwrap_or_else(|| id.clone());
        match self.supervisor.stop(&id) {
            StopOutcome::Stopping => self.toast(format!("Stopping \"{name}\"…"), false),
            StopOutcome::ResetError => self.toast(format!("Error cleared — \"{name}\" is stopped"), false),
            StopOutcome::NotRunning => {}
        }
        self.refresh_runtime_ui();
    }

    /// Stops the selected temporary profile (adopted external process): graceful signal,
    /// grace period, forced kill; the row disappears once the process has exited.
    fn on_stop_temp_profile(&mut self) {
        let Some(id) = self.selected_temp_id.clone() else { return };
        let name = self
            .discovery
            .temp(&id)
            .map(|t| t.name.clone())
            .unwrap_or_else(|| id.clone());
        match self.supervisor.stop(&id) {
            StopOutcome::Stopping => self.toast(format!("Stopping \"{name}\"…"), false),
            StopOutcome::NotRunning => self.toast(format!("\"{name}\" is not running anymore"), false),
            StopOutcome::ResetError => {}
        }
        self.refresh_runtime_ui();
    }

    /// Register: opens the existing profile editor as a NEW unsaved draft pre-filled with
    /// the fields deduced from the running process. Saving writes `profiles/<id>.json`; the
    /// running process is then matched to the new saved profile (kept running, same PID).
    fn on_register_temp_profile(&mut self) {
        let Some(ws) = self.workspace.clone() else { return };
        let Some(id) = self.selected_temp_id.clone() else { return };
        let Some(temp) = self.discovery.temp(&id).cloned() else { return };
        let Some(mut draft) = ProfileDraft::from_temporary_profile(&temp, &ws, &self.registry) else {
            self.toast("This command line cannot be registered (unparseable) — only Stop is available", true);
            return;
        };
        // Pre-filled values are unsaved changes: Save Profile stays enabled even if untouched.
        draft.dirty = true;
        self.draft = Some(draft);
        self.selected_id = None;
        self.selected_temp_id = None;
        self.reset_temp_ui();
        {
            let app = self.ui.global::<App>();
            app.set_temp_open(false);
            app.set_selected_id("".into());
        }
        self.push_draft_to_ui();
        self.toast("Temporary profile loaded into the editor — Save Profile to register it", false);
    }

    fn on_restart_profile(&mut self) {
        let Some(draft) = self.draft.clone() else { return };
        let Some(id) = self.selected_existing_id() else {
            self.toast("Save the profile before restarting it", true);
            return;
        };
        if draft.dirty {
            self.toast("Save the profile before restarting it", true);
            return;
        }
        let Some(ws) = self.workspace.clone() else { return };
        let Some(profile) = ws.profile(&id).cloned() else {
            self.toast(format!("Profile \"{id}\" no longer exists"), true);
            self.refresh_runtime_ui();
            return;
        };
        match self.supervisor.state(&id) {
            ProcessState::Stopping => {
                self.toast(format!("\"{}\" is already stopping.", profile.name), false);
            }
            ProcessState::Starting | ProcessState::Running => {
                // Graceful stop followed by a fresh start in the supervisor.
                match self.build_start_request(&ws, &profile) {
                    Ok(request) => self.launch(request, &profile.name, true),
                    Err(message) => self.toast(message, true),
                }
            }
            ProcessState::Stopped | ProcessState::Error => {
                // Nothing alive to stop: Restart behaves like Start (including the port check).
                self.start_profile_by_id(&id);
            }
        }
    }

    fn launch(&mut self, request: StartRequest, name: &str, restart: bool) {
        let result = if restart {
            self.supervisor.restart(request)
        } else {
            self.supervisor.start(request)
        };
        match result {
            Ok(()) => self.toast(
                format!("{} \"{name}\"…", if restart { "Restarting" } else { "Starting" }),
                false,
            ),
            Err(e) => self.toast(format!("Could not start \"{name}\": {e}"), true),
        }
        self.refresh_runtime_ui();
    }

    // -----------------------------------------------------------------------------------
    // Workspace chooser
    // -----------------------------------------------------------------------------------

    /// Start directory for the workspace picker (read-only: the controller borrow must be
    /// released before opening a native dialog).
    fn browse_workspace_start(&self) -> PathBuf {
        if self.chooser_path.is_dir() {
            self.chooser_path.clone()
        } else {
            std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
        }
    }

    fn apply_browse_workspace(&mut self, picked: Option<PathBuf>) {
        if let Some(path) = picked {
            self.chooser_path = path.clone();
            let app = self.ui.global::<App>();
            app.set_chooser_path(path.to_string_lossy().into_owned().into());
            app.set_chooser_error("".into());
        }
    }

    fn on_chooser_path_edited(&mut self, text: String) {
        self.chooser_path = PathBuf::from(text);
        let app = self.ui.global::<App>();
        if !app.get_chooser_error().is_empty() {
            app.set_chooser_error("".into());
        }
    }

    fn on_confirm_workspace(&mut self) {
        let raw = self.ui.global::<App>().get_chooser_path().trim().to_string();
        if raw.is_empty() {
            self.ui.global::<App>().set_chooser_error("Enter or choose a workspace folder.".into());
            return;
        }
        let path = PathBuf::from(&raw);
        let loaded = match store::open_workspace(&path, &self.registry) {
            Ok(loaded) => loaded,
            Err(e) => {
                self.ui.global::<App>().set_chooser_error(e.to_string().into());
                return;
            }
        };
        let saved = bootstrap::save_bootstrap(&self.config_dir, &loaded.root);
        let display = loaded.root.to_string_lossy().into_owned();
        self.apply_workspace(loaded);
        match saved {
            Ok(()) => self.toast(format!("Workspace ready: {display}"), false),
            Err(e) => self.toast(
                format!("Workspace ready, but saving the choice failed: {e}"),
                true,
            ),
        }
    }

    // -----------------------------------------------------------------------------------
    // Top bar / refresh / issues
    // -----------------------------------------------------------------------------------

    fn on_refresh_requested(&mut self) {
        self.reload_from_disk(true);
    }

    fn on_external_refresh(&mut self) {
        // Triggered by the debounced filesystem watcher.
        if self.workspace.is_none() || self.ui.global::<App>().get_show_chooser() {
            return;
        }
        self.reload_from_disk(false);
    }

    fn on_dismiss_issues(&mut self) {
        self.issues_dismissed = true;
        self.ui.global::<App>().set_issues(ModelRc::new(VecModel::from(Vec::new())));
    }

    // -----------------------------------------------------------------------------------
    // Profile list & draft lifecycle
    // -----------------------------------------------------------------------------------

    fn on_profile_selected(&mut self, id: String) {
        let is_temp = self.discovery.temp(&id).is_some();
        let current = self.draft.as_ref();
        if let Some(draft) = current {
            if draft.dirty {
                let is_same = draft.mode == DraftMode::Existing && draft.id.as_deref() == Some(id.as_str());
                if is_same {
                    return;
                }
                let then = if is_temp { DraftTransition::SelectTemp(id) } else { DraftTransition::SelectProfile(id) };
                self.show_confirm(
                    ConfirmAction::DiscardDraft { then },
                    "Discard unsaved changes?",
                    "The selected profile has unsaved changes. Opening another profile will discard them.",
                    "Discard Changes",
                    true,
                );
                return;
            }
        }
        if is_temp {
            self.open_temp_by_id(&id);
        } else {
            self.open_profile_by_id(&id);
        }
    }

    /// Selects a temporary profile: shows the read-only temporary detail (Stop / Register).
    fn open_temp_by_id(&mut self, id: &str) {
        if self.discovery.temp(id).is_none() {
            self.open_profile_by_id(id);
            return;
        }
        if self.selected_temp_id.as_deref() == Some(id) {
            self.update_temp_ui();
            return;
        }
        // Any saved/new draft is closed; the temporary profile is read-only until Register.
        self.draft = None;
        self.selected_temp_id = Some(id.to_string());
        self.selected_id = Some(id.to_string());
        {
            let app = self.ui.global::<App>();
            app.set_editor_open(false);
            app.set_command_preview("".into());
            app.set_command_preview_error("".into());
            app.set_preview_copy_enabled(false);
            app.set_draft_dirty(false);
            app.set_draft_is_new(false);
            app.set_draft_id("".into());
            app.set_draft_name("".into());
            app.set_error_save("".into());
        }
        self.update_temp_ui();
        self.ui.global::<App>().set_selected_id(id.into());
        self.update_runtime_ui();
    }

    fn on_new_profile_requested(&mut self) {
        if self.draft.as_ref().is_some_and(|d| d.dirty) {
            self.show_confirm(
                ConfirmAction::DiscardDraft { then: DraftTransition::NewProfile },
                "Discard unsaved changes?",
                "The current profile has unsaved changes. Creating a new profile will discard them.",
                "Discard Changes",
                true,
            );
            return;
        }
        self.start_new_draft();
    }

    fn open_profile_by_id(&mut self, id: &str) {
        let Some(ws) = self.workspace.clone() else { return };
        let Some(profile) = ws.profile(id).cloned() else { return };
        self.selected_temp_id = None;
        self.ui.global::<App>().set_temp_open(false);
        self.draft = Some(ProfileDraft::from_profile(&profile, &ws, &self.registry));
        self.selected_id = Some(id.to_string());
        self.push_draft_to_ui();
    }

    fn start_new_draft(&mut self) {
        let Some(ws) = self.workspace.clone() else { return };
        self.selected_temp_id = None;
        self.ui.global::<App>().set_temp_open(false);
        self.draft = Some(ProfileDraft::new(&ws, &self.registry));
        self.selected_id = None;
        self.push_draft_to_ui();
    }

    fn close_editor(&mut self) {
        self.draft = None;
        self.selected_id = None;
        let app = self.ui.global::<App>();
        app.set_editor_open(false);
        app.set_selected_id("".into());
        app.set_command_preview("".into());
        app.set_command_preview_error("".into());
        app.set_preview_copy_enabled(false);
        drop(app);
        self.reset_runtime_ui();
    }

    /// Pushes the whole draft to the UI (scalars, option rows, extra args, errors, preview).
    fn push_draft_to_ui(&mut self) {
        let Some(ws) = self.workspace.clone() else { return };
        let Some(draft) = self.draft.clone() else {
            self.close_editor();
            return;
        };
        let schema = schema_for_backend(draft.backend_id.as_deref(), &ws, &self.registry).unwrap_or(&[]);
        let adapter = draft
            .backend_id
            .as_deref()
            .and_then(|id| ws.backend(id))
            .and_then(|b| self.registry.get(&b.adapter));
        let model_kind = model_kind_str(adapter);
        let schema_label = adapter
            .map(|a| format!("{} schema", a.engine()))
            .unwrap_or_else(|| "schema".to_string());
        let options_model = Rc::new(VecModel::from(view::option_rows(
            schema,
            &draft.options,
            adapter,
        )));
        let extra_model = Rc::new(VecModel::from(view::extra_arg_rows(
            &draft.extra_args,
            &draft.extra_arg_errors,
        )));
        self.options_model = options_model.clone();
        self.extra_args_model = extra_model.clone();

        {
            let app = self.ui.global::<App>();
            app.set_draft_is_new(draft.mode == DraftMode::New);
            app.set_draft_dirty(draft.dirty);
            app.set_draft_id(draft.id.clone().unwrap_or_default().into());
            app.set_draft_name(draft.name.clone().into());
            app.set_backend_labels(ModelRc::new(VecModel::from(view::backend_labels(&ws, &self.registry))));
            app.set_has_backends(!ws.backends.is_empty());
            app.set_backend_index(backend_position(&ws, draft.backend_id.as_deref()));
            app.set_draft_model(draft.model.clone().into());
            app.set_draft_model_kind(model_kind.into());
            app.set_draft_schema_label(schema_label.into());
            app.set_draft_host(draft.host.clone().into());
            app.set_draft_port(draft.port_text.clone().into());
            app.set_options_error(
                draft
                    .field_errors
                    .get("options")
                    .cloned()
                    .unwrap_or_default()
                    .into(),
            );
            app.set_options(ModelRc::new(options_model));
            app.set_extra_args(ModelRc::new(extra_model));
            app.set_error_name(draft.field_errors.get("name").cloned().unwrap_or_default().into());
            app.set_error_backend(draft.field_errors.get("backend").cloned().unwrap_or_default().into());
            app.set_error_model(draft.field_errors.get("model").cloned().unwrap_or_default().into());
            app.set_error_host(draft.field_errors.get("host").cloned().unwrap_or_default().into());
            app.set_error_port(draft.field_errors.get("port").cloned().unwrap_or_default().into());
            app.set_error_extra_args(
                draft
                    .field_errors
                    .get("extra_args")
                    .cloned()
                    .unwrap_or_default()
                    .into(),
            );
            app.set_error_save(draft.save_error.clone().into());
            app.set_selected_id(self.selected_id.clone().unwrap_or_default().into());
            app.set_editor_open(true);
        }
        self.refresh_labels_ui(&ws);
        self.update_editor_notes_and_preview();
        self.update_runtime_ui();
    }

    /// Updates the live notes (backend health, model file check) and the command preview.
    fn update_editor_notes_and_preview(&self) {
        let (Some(ws), Some(draft)) = (&self.workspace, &self.draft) else {
            return;
        };
        let (note, level) = model_note(draft, ws, &self.registry);
        let backend_note = match draft.backend_id.as_deref().and_then(|id| ws.health(id)) {
            Some(health) => {
                if let Some(err) = &health.error {
                    format!("{err} — fix it in Settings → Local Backends.")
                } else if let Some(warn) = &health.path_warning {
                    format!("{warn} — configure a directory in Settings → Local Backends.")
                } else {
                    health.version_warning.clone().unwrap_or_default()
                }
            }
            None => String::new(),
        };
        let (command, error, can_copy) = build_preview(draft, ws, &self.registry);
        let app = self.ui.global::<App>();
        app.set_model_note(note.into());
        app.set_model_note_level(level.into());
        app.set_backend_note(backend_note.into());
        app.set_command_preview(command.into());
        app.set_command_preview_error(error.into());
        app.set_preview_copy_enabled(can_copy);
    }

    fn rebuild_options_ui(&mut self) {
        let (Some(ws), Some(draft)) = (self.workspace.clone(), self.draft.clone()) else { return };
        let schema = schema_for_backend(draft.backend_id.as_deref(), &ws, &self.registry).unwrap_or(&[]);
        let model = {
            let adapter = draft
                .backend_id
                .as_deref()
                .and_then(|id| ws.backend(id))
                .and_then(|b| self.registry.get(&b.adapter));
            Rc::new(VecModel::from(view::option_rows(schema, &draft.options, adapter)))
        };
        self.options_model = model.clone();
        self.ui.global::<App>().set_options(ModelRc::new(model));
    }

    fn update_option_row_ui(&self, index: usize) {
        let (Some(ws), Some(draft)) = (&self.workspace, &self.draft) else { return };
        let schema = schema_for_backend(draft.backend_id.as_deref(), ws, &self.registry).unwrap_or(&[]);
        if index < schema.len() && index < draft.options.len() {
            let row = {
                let adapter = draft
                    .backend_id
                    .as_deref()
                    .and_then(|id| ws.backend(id))
                    .and_then(|b| self.registry.get(&b.adapter));
                view::option_row(schema, &draft.options, index, adapter)
            };
            self.options_model.set_row_data(index, row);
        }
    }

    fn rebuild_extra_args_ui(&mut self) {
        let Some(draft) = self.draft.clone() else { return };
        let model = Rc::new(VecModel::from(view::extra_arg_rows(
            &draft.extra_args,
            &draft.extra_arg_errors,
        )));
        self.extra_args_model = model.clone();
        self.ui.global::<App>().set_extra_args(ModelRc::new(model));
    }

    fn update_extra_arg_row_ui(&self, index: usize) {
        let Some(draft) = &self.draft else { return };
        if index < draft.extra_args.len() {
            let row = ExtraArgRow {
                index: index as i32,
                value: SharedString::from(draft.extra_args[index].clone()),
                error: SharedString::from(
                    draft.extra_arg_errors.get(&index).cloned().unwrap_or_default(),
                ),
            };
            self.extra_args_model.set_row_data(index, row);
        }
    }

    /// Marks the draft as dirty and refreshes UI pieces that depend on it.
    fn finish_draft_edit(&mut self) {
        let dirty = self.draft.as_ref().is_some_and(|d| d.dirty);
        self.ui.global::<App>().set_draft_dirty(dirty);
        self.update_editor_notes_and_preview();
        // Start/Restart/Stop enabling and notes depend on whether the draft has unsaved edits.
        self.update_runtime_ui();
    }

    // -----------------------------------------------------------------------------------
    // Profile editor callbacks
    // -----------------------------------------------------------------------------------

    fn on_name_edited(&mut self, text: String) {
        let Some(mut draft) = self.draft.clone() else { return };
        draft.name = text;
        draft.touch();
        draft.field_errors.remove("name");
        self.draft = Some(draft);
        {
            let app = self.ui.global::<App>();
            app.set_error_name("".into());
            app.set_error_save("".into());
        }
        self.finish_draft_edit();
    }

    /// Applies the runtime backend's model preset (e.g. Neutrino-2 `ctx=131072`) to a new
    /// draft, only for options still unset. Returns true when any option changed.
    fn apply_model_preset(&mut self) -> bool {
        let presets = self
            .draft
            .as_ref()
            .filter(|d| d.mode == DraftMode::New)
            .and_then(|draft| {
                let ws = self.workspace.as_ref()?;
                let adapter = draft
                    .backend_id
                    .as_deref()
                    .and_then(|id| ws.backend(id))
                    .and_then(|b| self.registry.get(&b.adapter))?;
                Some(adapter.preset_options(&draft.model))
            })
            .unwrap_or_default();
        if presets.is_empty() {
            return false;
        }
        let Some(ws) = self.workspace.clone() else { return false };
        let Some(mut draft) = self.draft.clone() else { return false };
        let schema = schema_for_backend(draft.backend_id.as_deref(), &ws, &self.registry).unwrap_or(&[]);
        let mut changed = false;
        for (key, value) in presets {
            if let Some(idx) = schema.iter().position(|s| s.key == key)
                && idx < draft.options.len()
                && !draft.options[idx].set
                && let Ok(opt) = OptionDraft::from_value(&schema[idx], &value)
            {
                draft.options[idx] = opt;
                changed = true;
            }
        }
        if changed {
            draft.touch();
            self.draft = Some(draft);
        }
        changed
    }

    fn push_draft_schema_props(&self, ws: &LoadedWorkspace, draft: &ProfileDraft) {
        let adapter = draft
            .backend_id
            .as_deref()
            .and_then(|id| ws.backend(id))
            .and_then(|b| self.registry.get(&b.adapter));
        let kind = model_kind_str(adapter);
        let label = adapter
            .map(|a| format!("{} schema", a.engine()))
            .unwrap_or_else(|| "schema".to_string());
        let app = self.ui.global::<App>();
        app.set_draft_model_kind(kind.into());
        app.set_draft_schema_label(label.into());
    }

    fn on_backend_selected(&mut self, index: i32) {
        let (Some(ws), Some(mut draft)) = (self.workspace.clone(), self.draft.clone()) else { return };
        let new_id = usize::try_from(index)
            .ok()
            .and_then(|i| ws.backends.get(i))
            .map(|b| b.id.clone());
        if new_id == draft.backend_id {
            return;
        }
        let old_schema: &[OptionSchema] =
            schema_for_backend(draft.backend_id.as_deref(), &ws, &self.registry).unwrap_or(&[]);
        let new_schema: &[OptionSchema] =
            schema_for_backend(new_id.as_deref(), &ws, &self.registry).unwrap_or(&[]);
        let same_schema = old_schema.len() == new_schema.len()
            && old_schema.iter().zip(new_schema.iter()).all(|(a, b)| a.key == b.key);
        if !same_schema || draft.options.len() != new_schema.len() {
            draft.set_schema(old_schema, new_schema);
        }
        for opt in &mut draft.options {
            opt.save_error = None;
        }
        draft.backend_id = new_id;
        draft.touch();
        draft.field_errors.remove("backend");
        draft.field_errors.remove("options");
        self.draft = Some(draft);
        self.apply_model_preset();
        let draft = self.draft.clone().unwrap_or_else(|| ProfileDraft::new(&ws, &self.registry));
        {
            let app = self.ui.global::<App>();
            app.set_error_backend("".into());
            app.set_options_error("".into());
            app.set_error_save("".into());
            app.set_backend_index(backend_position(&ws, draft.backend_id.as_deref()));
        }
        self.push_draft_schema_props(&ws, &draft);
        // The schema may have changed: rebuild the form, quick list and command preview.
        self.rebuild_options_ui();
        self.refresh_labels_ui(&ws);
        self.finish_draft_edit();
    }

    fn on_model_edited(&mut self, text: String) {
        let Some(mut draft) = self.draft.clone() else { return };
        draft.model = text;
        draft.touch();
        draft.field_errors.remove("model");
        self.draft = Some(draft);
        {
            let app = self.ui.global::<App>();
            app.set_error_model("".into());
            app.set_error_save("".into());
        }
        if self.apply_model_preset() {
            self.rebuild_options_ui();
        }
        self.finish_draft_edit();
    }

    fn set_model_from_path(&mut self, path: &std::path::Path) {
        let Some(mut draft) = self.draft.clone() else { return };
        draft.model = path.to_string_lossy().into_owned();
        draft.touch();
        draft.field_errors.remove("model");
        self.draft = Some(draft);
        {
            let app = self.ui.global::<App>();
            app.set_draft_model(path.to_string_lossy().into_owned().into());
            app.set_error_model("".into());
            app.set_error_save("".into());
            app.set_model_quick_index(0);
        }
        if self.apply_model_preset() {
            self.rebuild_options_ui();
        }
        self.finish_draft_edit();
    }

    /// Start directory for the model picker (read-only: no controller borrow is held while
    /// the native file dialog is open).
    fn browse_model_start(&self) -> Option<PathBuf> {
        let ws = self.workspace.as_ref()?;
        let current = self.draft.as_ref().map(|d| d.model.clone()).unwrap_or_default();
        Some(
            std::path::Path::new(current.trim())
                .parent()
                .filter(|p| p.is_dir())
                .map(|p| p.to_path_buf())
                .or_else(|| {
                    ws.settings
                        .model_directories
                        .iter()
                        .map(|d| llamanager_core::model::resolve_path(&ws.root, d))
                        .find(|p| p.is_dir())
                })
                .unwrap_or_else(|| ws.root.clone()),
        )
    }

    fn apply_browse_model(&mut self, picked: Option<PathBuf>) {
        if let Some(path) = picked {
            self.set_model_from_path(&path);
        }
    }

    fn on_model_quick_selected(&mut self, index: i32) {
        let kind = match &self.workspace {
            Some(ws) => model_source_kind_for_schema(
                self.draft.as_ref().and_then(|d| d.backend_id.as_deref()),
                ws,
                &self.registry,
            ),
            None => ModelSourceKind::GgufFile,
        };
        match kind {
            ModelSourceKind::FermionModel => {
                let picked = index
                    .checked_sub(1)
                    .and_then(|i| usize::try_from(i).ok())
                    .and_then(|i| self.fermion_models.get(i).cloned());
                if let Some(model) = picked {
                    self.set_model_from_path(std::path::Path::new(&model.alias));
                } else {
                    self.ui.global::<App>().set_model_quick_index(0);
                }
            }
            ModelSourceKind::MlxSnapshot => {
                let picked = index
                    .checked_sub(1)
                    .and_then(|i| usize::try_from(i).ok())
                    .and_then(|i| self.mlx_models.get(i).cloned());
                if let Some(model) = picked {
                    self.set_model_from_path(&model.path);
                } else {
                    self.ui.global::<App>().set_model_quick_index(0);
                }
            }
            ModelSourceKind::GgufFile => {
                let picked = index
                    .checked_sub(1)
                    .and_then(|i| usize::try_from(i).ok())
                    .and_then(|i| self.model_scan.get(i).cloned());
                if let Some(model) = picked {
                    self.set_model_from_path(&model.path);
                } else {
                    self.ui.global::<App>().set_model_quick_index(0);
                }
            }
        }
    }

    fn on_host_edited(&mut self, text: String) {
        let Some(mut draft) = self.draft.clone() else { return };
        draft.host = text;
        draft.touch();
        draft.field_errors.remove("host");
        self.draft = Some(draft);
        {
            let app = self.ui.global::<App>();
            app.set_error_host("".into());
            app.set_error_save("".into());
        }
        self.finish_draft_edit();
    }

    fn on_port_edited(&mut self, text: String) {
        let Some(mut draft) = self.draft.clone() else { return };
        draft.port_text = text;
        draft.touch();
        draft.field_errors.remove("port");
        self.draft = Some(draft);
        {
            let app = self.ui.global::<App>();
            app.set_error_port("".into());
            app.set_error_save("".into());
        }
        self.finish_draft_edit();
    }

    fn on_option_text_edited(&mut self, row: i32, text: String) {
        let (Some(ws), Some(mut draft)) = (self.workspace.clone(), self.draft.clone()) else { return };
        let Some(index) = usize::try_from(row).ok() else { return };
        let schema = schema_for_backend(draft.backend_id.as_deref(), &ws, &self.registry).unwrap_or(&[]);
        if index >= schema.len() || index >= draft.options.len() {
            return;
        }
        draft.options[index].set_raw(&schema[index], &text);
        draft.touch();
        self.draft = Some(draft);
        self.ui.global::<App>().set_error_save("".into());
        self.update_option_row_ui(index);
        self.finish_draft_edit();
    }

    fn on_option_bool_toggled(&mut self, row: i32, value: bool) {
        let (Some(ws), Some(mut draft)) = (self.workspace.clone(), self.draft.clone()) else { return };
        let Some(index) = usize::try_from(row).ok() else { return };
        let schema = schema_for_backend(draft.backend_id.as_deref(), &ws, &self.registry).unwrap_or(&[]);
        if index >= schema.len() || index >= draft.options.len() {
            return;
        }
        draft.options[index].toggle_bool(&schema[index], value);
        draft.touch();
        self.draft = Some(draft);
        self.ui.global::<App>().set_error_save("".into());
        self.update_option_row_ui(index);
        self.finish_draft_edit();
    }

    fn on_option_enum_selected(&mut self, row: i32, value_index: i32) {
        let (Some(ws), Some(mut draft)) = (self.workspace.clone(), self.draft.clone()) else { return };
        let (Some(index), Ok(v)) = (usize::try_from(row).ok(), usize::try_from(value_index)) else {
            return;
        };
        let schema = schema_for_backend(draft.backend_id.as_deref(), &ws, &self.registry).unwrap_or(&[]);
        if index >= schema.len() || index >= draft.options.len() {
            return;
        }
        draft.options[index].select_enum(&schema[index], v);
        draft.touch();
        self.draft = Some(draft);
        self.ui.global::<App>().set_error_save("".into());
        self.update_option_row_ui(index);
        self.finish_draft_edit();
    }

    fn on_option_preset_selected(&mut self, row: i32, value: String) {
        let (Some(ws), Some(mut draft)) = (self.workspace.clone(), self.draft.clone()) else { return };
        let Some(index) = usize::try_from(row).ok() else { return };
        let schema = schema_for_backend(draft.backend_id.as_deref(), &ws, &self.registry).unwrap_or(&[]);
        if index >= schema.len() || index >= draft.options.len() {
            return;
        }
        draft.options[index].set_raw(&schema[index], &value);
        draft.touch();
        self.draft = Some(draft);
        self.ui.global::<App>().set_error_save("".into());
        self.update_option_row_ui(index);
        self.finish_draft_edit();
    }

    fn on_option_reset(&mut self, row: i32) {
        let (Some(ws), Some(mut draft)) = (self.workspace.clone(), self.draft.clone()) else { return };
        let Some(index) = usize::try_from(row).ok() else { return };
        let schema = schema_for_backend(draft.backend_id.as_deref(), &ws, &self.registry).unwrap_or(&[]);
        if index >= schema.len() || index >= draft.options.len() {
            return;
        }
        draft.options[index].reset(&schema[index]);
        draft.touch();
        self.draft = Some(draft);
        self.ui.global::<App>().set_error_save("".into());
        // Rebuild the whole form so the text field / toggle reflects the default state.
        self.rebuild_options_ui();
        self.finish_draft_edit();
    }

    fn on_extra_arg_edited(&mut self, index: i32, text: String) {
        let Some(mut draft) = self.draft.clone() else { return };
        let Some(i) = usize::try_from(index).ok() else { return };
        if i >= draft.extra_args.len() {
            return;
        }
        draft.extra_args[i] = text;
        draft.touch();
        draft.extra_arg_errors.remove(&i);
        draft.field_errors.remove("extra_args");
        self.draft = Some(draft);
        {
            let app = self.ui.global::<App>();
            app.set_error_extra_args("".into());
            app.set_error_save("".into());
        }
        self.update_extra_arg_row_ui(i);
        self.finish_draft_edit();
    }

    fn on_extra_arg_added(&mut self) {
        let Some(mut draft) = self.draft.clone() else { return };
        draft.extra_args.push(String::new());
        draft.touch();
        self.draft = Some(draft);
        self.ui.global::<App>().set_error_save("".into());
        self.rebuild_extra_args_ui();
        self.finish_draft_edit();
    }

    fn on_extra_arg_removed(&mut self, index: i32) {
        let Some(mut draft) = self.draft.clone() else { return };
        let Some(i) = usize::try_from(index).ok() else { return };
        if i >= draft.extra_args.len() {
            return;
        }
        draft.extra_args.remove(i);
        draft.extra_arg_errors.clear();
        draft.touch();
        self.draft = Some(draft);
        self.ui.global::<App>().set_error_save("".into());
        self.rebuild_extra_args_ui();
        self.finish_draft_edit();
    }

    fn on_extra_arg_moved(&mut self, index: i32, delta: i32) {
        let Some(mut draft) = self.draft.clone() else { return };
        let (Some(i), Ok(d)) = (usize::try_from(index).ok(), usize::try_from(delta.unsigned_abs())) else {
            return;
        };
        if i >= draft.extra_args.len() {
            return;
        }
        let target = if delta < 0 {
            i.checked_sub(d)
        } else {
            i.checked_add(d).filter(|t| *t < draft.extra_args.len())
        };
        let Some(j) = target else { return };
        draft.extra_args.swap(i, j);
        draft.extra_arg_errors.clear();
        draft.touch();
        self.draft = Some(draft);
        self.ui.global::<App>().set_error_save("".into());
        self.rebuild_extra_args_ui();
        self.finish_draft_edit();
    }

    fn on_copy_command(&mut self) {
        let command = self.ui.global::<App>().get_command_preview().to_string();
        if command.is_empty() {
            return;
        }
        match arboard::Clipboard::new().and_then(|mut clipboard| clipboard.set_text(command)) {
            Ok(()) => self.toast("Command copied to clipboard", false),
            Err(e) => self.toast(format!("Could not copy the command: {e}"), true),
        }
    }

    fn on_revert_profile(&mut self) {
        let Some(draft) = self.draft.clone() else { return };
        match draft.mode {
            DraftMode::Existing => {
                if let Some(id) = draft.id {
                    self.open_profile_by_id(&id);
                }
            }
            DraftMode::New => self.start_new_draft(),
        }
    }

    fn on_duplicate_profile(&mut self) {
        let Some(draft) = self.draft.clone() else { return };
        if draft.mode != DraftMode::Existing {
            return;
        }
        let Some(ws) = self.workspace.clone() else { return };
        let Some(id) = draft.id.as_deref() else { return };
        let Some(profile) = ws.profile(id) else { return };
        // Duplicate as a new unsaved draft: id is generated from the name on save.
        let mut copy = ProfileDraft::from_profile(profile, &ws, &self.registry);
        copy.mode = DraftMode::New;
        copy.id = None;
        copy.name = format!("{} copy", profile.name);
        copy.dirty = true;
        self.draft = Some(copy);
        self.selected_id = None;
        self.push_draft_to_ui();
    }

    fn on_delete_profile(&mut self) {
        let Some(draft) = self.draft.clone() else { return };
        let (DraftMode::Existing, Some(id)) = (draft.mode, draft.id.clone()) else { return };
        let mut message = format!(
            "Delete \"{}\"? The file profiles/{id}.json will be removed from the workspace. This cannot be undone.",
            draft.name,
        );
        if let Some(status) = self.supervisor.status(&id) {
            if status.state.is_active() {
                let pid = status.pid.map(|p| format!(" (PID {p})")).unwrap_or_default();
                message.push_str(&format!(
                    "\n\nThe {} process{pid} will be stopped first.",
                    status.state.as_str()
                ));
            }
        }
        self.show_confirm(
            ConfirmAction::DeleteProfile { id: id.clone() },
            "Delete profile?",
            &message,
            "Delete Profile",
            true,
        );
    }

    fn on_save_profile(&mut self) {
        let (Some(ws), Some(mut draft)) = (self.workspace.clone(), self.draft.clone()) else {
            return;
        };
        // Normalize trimmed scalar fields and reflect that in the UI.
        draft.name = draft.name.trim().to_string();
        draft.model = draft.model.trim().to_string();
        draft.host = draft.host.trim().to_string();
        draft.port_text = draft.port_text.trim().to_string();
        draft.clear_errors();
        {
            let app = self.ui.global::<App>();
            app.set_draft_name(draft.name.clone().into());
            app.set_draft_model(draft.model.clone().into());
            app.set_draft_host(draft.host.clone().into());
            app.set_draft_port(draft.port_text.clone().into());
        }

        let issues = crate::draft::validate_draft(&draft, &ws, &self.registry);
        if has_errors(&issues) {
            self.draft = Some(draft);
            self.apply_editor_errors(&issues);
            self.toast("Fix the highlighted fields before saving", true);
            return;
        }

        let schema = schema_for_backend(draft.backend_id.as_deref(), &ws, &self.registry).unwrap_or(&[]);
        let id = draft.resolved_id(&ws);
        let profile = match draft.to_profile(id.clone(), schema) {
            Ok(p) => p,
            Err(message) => {
                self.draft = Some(draft);
                self.ui.global::<App>().set_error_port(message.into());
                self.toast("Fix the highlighted fields before saving", true);
                return;
            }
        };

        match store::save_profile(&ws, &self.registry, &profile) {
            Ok(_warnings) => {
                self.draft = Some(draft);
                self.selected_id = Some(id.clone());
                let root = ws.root.clone();
                match store::load_workspace(&root, &self.registry) {
                    Ok(new_ws) => {
                        let saved = new_ws.profile(&id).cloned().unwrap_or(profile.clone());
                        let new_draft = ProfileDraft::from_profile(&saved, &new_ws, &self.registry);
                        self.workspace = Some(new_ws);
                        // A registered temporary profile now matches its running process: adopt
                        // it under the saved id (same PID, still running) before refreshing.
                        self.reconcile_processes();
                        self.draft = Some(new_draft);
                        self.selected_id = Some(id);
                        self.push_draft_to_ui();
                        self.refresh_main_ui();
                        self.toast("Profile saved", false);
                    }
                    Err(e) => {
                        let app = self.ui.global::<App>();
                        app.set_error_save(format!("Profile saved, but reloading failed: {e}").into());
                        self.toast("Profile saved, but reloading failed", true);
                    }
                }
            }
            Err(SaveError::Validation(issues)) => {
                self.draft = Some(draft);
                self.apply_editor_errors(&issues);
                self.toast("Fix the highlighted fields before saving", true);
            }
            Err(SaveError::Io { path, message }) => {
                let text = format!("Cannot write {}: {message}", path.display());
                let app = self.ui.global::<App>();
                app.set_error_save(text.clone().into());
                drop(app);
                self.toast(format!("Saving failed: {text}"), true);
            }
        }
    }

    /// Distributes validation errors to the editor fields, option rows and extra args.
    fn apply_editor_errors(&mut self, issues: &[ValidationIssue]) {
        let Some(mut draft) = self.draft.clone() else { return };
        draft.clear_errors();

        let mut field_errors: BTreeMap<String, String> = BTreeMap::new();
        let mut extra_errors: BTreeMap<usize, String> = BTreeMap::new();
        let mut option_errors: Vec<(String, String)> = Vec::new();
        let mut general: Vec<String> = Vec::new();

        for issue in issues.iter().filter(|i| i.is_error()) {
            let message = issue.message.clone();
            if let Some(key) = issue.field.strip_prefix("options.") {
                option_errors.push((key.to_string(), message));
            } else if let Some(rest) = issue.field.strip_prefix("extra_args[") {
                match rest.trim_end_matches(']').parse::<usize>() {
                    Ok(idx) => {
                        extra_errors.insert(idx, message);
                    }
                    Err(_) => general.push(format!("{}: {message}", issue.field)),
                }
            } else {
                match issue.field.as_str() {
                    "name" | "backend" | "model" | "host" | "port" | "extra_args" | "options"
                    | "id" | "schema_version" | "extra_args[]" => {
                        field_errors.entry(issue.field.clone()).or_insert(message);
                    }
                    _ if issue.field.starts_with("extra_args") => {
                        field_errors.entry("extra_args".to_string()).or_insert(message);
                    }
                    _ => general.push(format!("{}: {message}", issue.field)),
                }
            }
        }

        let Some(ws) = self.workspace.clone() else { return };
        let schema = schema_for_backend(draft.backend_id.as_deref(), &ws, &self.registry).unwrap_or(&[]);
        for (key, message) in &option_errors {
            match schema.iter().position(|s| s.key == key) {
                Some(i) if i < draft.options.len() => {
                    draft.options[i].save_error = Some(message.clone());
                }
                _ => {
                    field_errors.entry("options".to_string()).or_insert(message.clone());
                }
            }
        }
        draft.extra_arg_errors = extra_errors;
        draft.field_errors = field_errors;
        draft.save_error = general.join(" ");
        self.draft = Some(draft.clone());

        let options_model = {
            let adapter = draft
                .backend_id
                .as_deref()
                .and_then(|id| ws.backend(id))
                .and_then(|b| self.registry.get(&b.adapter));
            Rc::new(VecModel::from(view::option_rows(schema, &draft.options, adapter)))
        };
        let extra_model = Rc::new(VecModel::from(view::extra_arg_rows(
            &draft.extra_args,
            &draft.extra_arg_errors,
        )));
        self.options_model = options_model.clone();
        self.extra_args_model = extra_model.clone();

        let app = self.ui.global::<App>();
        app.set_options(ModelRc::new(options_model));
        app.set_extra_args(ModelRc::new(extra_model));
        app.set_error_name(draft.field_errors.get("name").cloned().unwrap_or_default().into());
        app.set_error_backend(draft.field_errors.get("backend").cloned().unwrap_or_default().into());
        app.set_error_model(draft.field_errors.get("model").cloned().unwrap_or_default().into());
        app.set_error_host(draft.field_errors.get("host").cloned().unwrap_or_default().into());
        app.set_error_port(draft.field_errors.get("port").cloned().unwrap_or_default().into());
        app.set_options_error(draft.field_errors.get("options").cloned().unwrap_or_default().into());
        app.set_error_extra_args(
            draft
                .field_errors
                .get("extra_args")
                .cloned()
                .unwrap_or_else(|| {
                    // Indexed errors already show next to the argument rows; keep the
                    // summary box for non-indexed errors only.
                    String::new()
                })
                .into(),
        );
        app.set_error_save(draft.save_error.clone().into());
        drop(app);
        self.update_editor_notes_and_preview();
    }

    // -----------------------------------------------------------------------------------
    // Settings: workspace, Local Backends, model directories, watcher
    // -----------------------------------------------------------------------------------

    fn on_open_settings(&mut self) {
        let Some(ws) = self.workspace.clone() else { return };
        let app = self.ui.global::<App>();
        app.set_settings_error("".into());
        app.set_backends(ModelRc::new(VecModel::from(view::backend_rows(&ws, &self.registry))));
        app.set_model_dirs(ModelRc::new(VecModel::from(view::model_dir_rows(&ws))));
        app.set_settings_open(true);
        drop(app);
        self.update_watcher_status();
        self.refresh_prompt_lists();
    }

    fn on_close_settings(&mut self) {
        self.prompt_editor = None;
        let app = self.ui.global::<App>();
        app.set_settings_open(false);
        app.set_settings_error("".into());
        app.set_backend_editor_open(false);
        app.set_backend_editor_error("".into());
        app.set_prompt_editor_open(false);
        app.set_prompt_editor_error("".into());
        self.backend_editor = None;
    }

    fn change_workspace_start(&self) -> Option<PathBuf> {
        self.workspace.as_ref().map(|ws| ws.root.clone())
    }

    fn apply_change_workspace(&mut self, picked: Option<PathBuf>) {
        let Some(path) = picked else { return };
        let Some(ws) = self.workspace.clone() else { return };
        if path == ws.root {
            self.toast("That folder is already the current workspace", false);
            return;
        }
        let message = format!(
            "Switch the workspace to:\n{}\n\nAll Local Backends, profiles, settings and the model list will be reloaded. Unsaved changes will be lost.",
            path.display()
        );
        self.show_confirm(
            ConfirmAction::ChangeWorkspace { path },
            "Change workspace?",
            &message,
            "Switch Workspace",
            false,
        );
    }

    pub(crate) fn switch_workspace(&mut self, path: &std::path::Path) {
        let loaded = match store::open_workspace(path, &self.registry) {
            Ok(loaded) => loaded,
            Err(e) => {
                let app = self.ui.global::<App>();
                app.set_settings_error(e.to_string().into());
                drop(app);
                self.toast("Workspace change failed", true);
                return;
            }
        };
        let saved = bootstrap::save_bootstrap(&self.config_dir, &loaded.root);
        let display = loaded.root.to_string_lossy().into_owned();
        self.apply_workspace(loaded);
        match saved {
            Ok(()) => self.toast(format!("Workspace changed: {display}"), false),
            Err(e) => self.toast(
                format!("Workspace loaded, but saving the choice failed: {e}"),
                true,
            ),
        }
    }

    fn persist_settings(&mut self, new_settings: WorkspaceSettings, success_message: &str) {
        let Some(ws) = self.workspace.clone() else { return };
        match store::save_settings(&ws.root, &new_settings) {
            Ok(()) => {
                let root = ws.root.clone();
                match store::load_workspace(&root, &self.registry) {
                    Ok(loaded) => {
                        self.workspace = Some(loaded);
                        self.rescan_models();
                        self.restart_watcher();
                        self.reconcile_editor_after_reload();
                        self.refresh_main_ui();
                        self.ui.global::<App>().set_settings_error("".into());
                        self.toast(success_message, false);
                    }
                    Err(e) => {
                        let app = self.ui.global::<App>();
                        app.set_settings_error(format!("Settings saved, but reloading failed: {e}").into());
                    }
                }
            }
            Err(e) => {
                let app = self.ui.global::<App>();
                app.set_settings_error(e.to_string().into());
                drop(app);
                self.toast("Saving settings failed", true);
            }
        }
    }

    fn add_model_dir_start(&self) -> Option<PathBuf> {
        let ws = self.workspace.as_ref()?;
        Some(
            ws.settings
                .model_directories
                .first()
                .map(|d| llamanager_core::model::resolve_path(&ws.root, d))
                .filter(|p| p.is_dir())
                .unwrap_or_else(|| ws.root.clone()),
        )
    }

    fn apply_add_model_dir(&mut self, picked: Option<PathBuf>) {
        let Some(path) = picked else { return };
        let Some(ws) = self.workspace.clone() else { return };
        let mut settings = ws.settings.clone();
        if settings.model_directories.contains(&path) {
            self.toast("That folder is already listed", false);
            return;
        }
        settings.model_directories.push(path);
        self.persist_settings(settings, "Model directory added");
    }

    fn on_remove_model_dir(&mut self, index: i32) {
        let Some(ws) = self.workspace.clone() else { return };
        let Ok(i) = usize::try_from(index) else { return };
        if i >= ws.settings.model_directories.len() {
            return;
        }
        let mut settings = ws.settings.clone();
        settings.model_directories.remove(i);
        self.persist_settings(settings, "Model directory removed");
    }

    fn on_toggle_watcher(&mut self, enabled: bool) {
        let Some(ws) = self.workspace.clone() else { return };
        let mut settings = ws.settings.clone();
        if settings.watcher_enabled == enabled {
            // Keep the toggle in sync even if nothing changed.
            self.update_watcher_status();
            return;
        }
        settings.watcher_enabled = enabled;
        let message = if enabled { "Filesystem watcher enabled" } else { "Filesystem watcher disabled" };
        self.persist_settings(settings, message);
    }

    fn on_open_add_backend(&mut self) {
        self.backend_editor = Some(BackendDraft::new(&self.registry));
        self.show_backend_editor_ui();
    }

    fn on_edit_backend(&mut self, id: String) {
        let Some(ws) = &self.workspace else { return };
        let Some(backend) = ws.backend(&id) else { return };
        self.backend_editor = Some(BackendDraft::from_backend(backend));
        self.show_backend_editor_ui();
    }

    fn on_delete_backend(&mut self, id: String) {
        let Some(ws) = &self.workspace else { return };
        let Some(backend) = ws.backend(&id) else { return };
        let referencing = ws
            .profiles
            .iter()
            .filter(|p| p.backend == id)
            .map(|p| p.name.clone())
            .collect::<Vec<_>>();
        let mut message = format!(
            "Delete Local Backend \"{}\"? The file backends/{}.json will be removed from the workspace.",
            backend.name, backend.id
        );
        if !referencing.is_empty() {
            message.push_str(&format!(
                "\n\n{} profile(s) reference it ({}) and will be reported as invalid until they are fixed or deleted.",
                referencing.len(),
                referencing.join(", ")
            ));
        }
        let running: Vec<String> = ws
            .profiles
            .iter()
            .filter(|p| p.backend == id)
            .filter(|p| self.supervisor.state(&p.id).is_active())
            .map(|p| p.name.clone())
            .collect();
        if !running.is_empty() {
            message.push_str(&format!(
                "\n\nThe running process(es) of {} will be stopped first.",
                running.join(", ")
            ));
        }
        self.show_confirm(
            ConfirmAction::DeleteBackend { id },
            "Delete Local Backend?",
            &message,
            "Delete Backend",
            true,
        );
    }

    fn show_backend_editor_ui(&mut self) {
        let (Some(ws), Some(editor)) = (self.workspace.clone(), self.backend_editor.clone()) else {
            return;
        };
        let adapters = available_adapters(&self.registry);
        let adapter_labels: Vec<SharedString> =
            adapters.iter().map(|a| SharedString::from(a.label())).collect();
        let adapter_index = adapters
            .iter()
            .position(|a| a.accepts_id(&editor.adapter_id))
            .map(|i| i as i32)
            .unwrap_or(0);
        let is_new = editor.original_id.is_none();
        let id_hint = self.backend_id_hint(&ws, &editor);
        {
            let app = self.ui.global::<App>();
            app.set_backend_editor_is_new(is_new);
            app.set_backend_name(editor.name.clone().into());
            app.set_backend_id_hint(id_hint.into());
            app.set_adapter_labels(ModelRc::new(VecModel::from(adapter_labels)));
            app.set_adapter_index(adapter_index);
            app.set_backend_dir(editor.directory.clone().into());
            app.set_backend_editor_error("".into());
            app.set_backend_editor_open(true);
        }
        self.update_backend_editor_check();
    }

    fn backend_id_hint(&self, ws: &LoadedWorkspace, editor: &BackendDraft) -> String {
        if let Some(id) = &editor.original_id {
            format!("ID: {id} (stable, matches the file name backends/{id}.json)")
        } else if editor.name.trim().is_empty() {
            "ID will be generated from the name on save.".to_string()
        } else {
            format!(
                "ID will be generated from the name on save: {}",
                editor.resolved_id(ws)
            )
        }
    }

    fn update_backend_editor_check(&self) {
        let (Some(ws), Some(editor)) = (&self.workspace, &self.backend_editor) else { return };
        let directory_empty = editor.directory.trim().is_empty();
        let (text, ok, warning) = match check_executable(editor, ws, &self.registry) {
            Ok(Some(exe)) => {
                let mut text = format!("Executable found: {exe}");
                let mut warning = false;
                if let Some(adapter) = self.registry.get(&editor.adapter_id) {
                    if let Some(warn) = adapter.version_warning(Path::new(&exe)) {
                        text.push_str(&format!("\n⚠ {warn}"));
                        warning = true;
                    }
                }
                (text, true, warning)
            }
            Ok(None) => (String::new(), false, false),
            Err(message) => {
                // No direct path configured in the app + missing from PATH: non-blocking
                // yellow warning (saving is allowed). A direct path that fails stays red.
                if directory_empty {
                    (message, false, true)
                } else {
                    (message, false, false)
                }
            }
        };
        let app = self.ui.global::<App>();
        app.set_backend_check(text.into());
        app.set_backend_check_ok(ok);
        app.set_backend_check_warning(warning);
    }

    fn on_backend_name_edited(&mut self, text: String) {
        let Some(mut editor) = self.backend_editor.clone() else { return };
        editor.name = text;
        self.backend_editor = Some(editor.clone());
        let ws = self.workspace.clone();
        let app = self.ui.global::<App>();
        if let Some(ws) = &ws {
            app.set_backend_id_hint(self.backend_id_hint(ws, &editor).into());
        }
        app.set_backend_editor_error("".into());
    }

    fn on_adapter_selected(&mut self, index: i32) {
        let Some(mut editor) = self.backend_editor.clone() else { return };
        let adapters = available_adapters(&self.registry);
        let Some(adapter) = usize::try_from(index).ok().and_then(|i| adapters.get(i).copied()) else {
            return;
        };
        editor.adapter_id = adapter.id().to_string();
        self.backend_editor = Some(editor);
        self.ui.global::<App>().set_backend_editor_error("".into());
        self.update_backend_editor_check();
    }

    fn on_backend_dir_edited(&mut self, text: String) {
        let Some(mut editor) = self.backend_editor.clone() else { return };
        editor.directory = text;
        self.backend_editor = Some(editor);
        self.ui.global::<App>().set_backend_editor_error("".into());
        self.update_backend_editor_check();
    }

    fn browse_backend_dir_start(&self) -> Option<PathBuf> {
        let ws = self.workspace.as_ref()?;
        let editor = self.backend_editor.as_ref()?;
        let current = editor.directory.trim();
        Some(if !current.is_empty() {
            let p = llamanager_core::model::resolve_path(&ws.root, current);
            if p.is_dir() { p } else { ws.root.clone() }
        } else {
            ws.root.clone()
        })
    }

    fn apply_browse_backend_dir(&mut self, picked: Option<PathBuf>) {
        let Some(path) = picked else { return };
        let Some(mut editor) = self.backend_editor.clone() else { return };
        editor.directory = path.to_string_lossy().into_owned();
        self.backend_editor = Some(editor);
        {
            let app = self.ui.global::<App>();
            app.set_backend_dir(path.to_string_lossy().into_owned().into());
            app.set_backend_editor_error("".into());
        }
        self.update_backend_editor_check();
    }

    fn on_cancel_backend_editor(&mut self) {
        self.backend_editor = None;
        let app = self.ui.global::<App>();
        app.set_backend_editor_open(false);
        app.set_backend_editor_error("".into());
        app.set_backend_check("".into());
    }

    fn on_save_backend(&mut self) {
        let (Some(ws), Some(mut editor)) = (self.workspace.clone(), self.backend_editor.clone()) else {
            return;
        };
        editor.name = editor.name.trim().to_string();
        editor.directory = editor.directory.trim().to_string();
        let issues = editor.validate(&ws, &self.registry);
        let errors: Vec<String> = issues
            .iter()
            .filter(|i| i.is_error())
            .map(|i| i.to_string())
            .collect();
        self.backend_editor = Some(editor.clone());
        {
            let app = self.ui.global::<App>();
            app.set_backend_name(editor.name.clone().into());
            app.set_backend_dir(editor.directory.clone().into());
        }
        if !errors.is_empty() {
            self.ui
                .global::<App>()
                .set_backend_editor_error(errors.join("\n").into());
            self.update_backend_editor_check();
            self.toast("Fix the Local Backend fields before saving", true);
            return;
        }
        let id = editor.resolved_id(&ws);
        let backend = editor.to_backend(id);
        match store::save_backend(&ws, &self.registry, &backend) {
            Ok(()) => {
                self.backend_editor = None;
                {
                    let app = self.ui.global::<App>();
                    app.set_backend_editor_open(false);
                    app.set_backend_editor_error("".into());
                    app.set_backend_check("".into());
                }
                self.reload_from_disk(false);
                self.toast("Local Backend saved", false);
            }
            Err(e) => {
                let app = self.ui.global::<App>();
                app.set_backend_editor_error(e.to_string().into());
                drop(app);
                self.toast("Saving the Local Backend failed", true);
            }
        }
    }

    // -----------------------------------------------------------------------------------
    // D4: system prompt library (Settings)
    // -----------------------------------------------------------------------------------

    /// Rebuilds the Settings prompt list and the Chat import list from the workspace and the
    /// current search/tag filters. Active tag filters that no longer exist are reset.
    fn refresh_prompt_lists(&mut self) {
        let Some(ws) = self.workspace.clone() else {
            return;
        };
        let tags = store::collect_prompt_tags(&ws.system_prompts);
        let tag_exists = |filter: &Option<String>| {
            filter
                .as_ref()
                .is_some_and(|t| tags.iter().any(|tag| tag.eq_ignore_ascii_case(t)))
        };
        if self.prompt_tag_filter.is_some() && !tag_exists(&self.prompt_tag_filter) {
            self.prompt_tag_filter = None;
        }
        if self.chat_tag_filter.is_some() && !tag_exists(&self.chat_tag_filter) {
            self.chat_tag_filter = None;
        }
        let settings_filtered = store::filter_system_prompts(
            &ws.system_prompts,
            &self.prompt_search,
            self.prompt_tag_filter.as_deref(),
        );
        let settings_rows = view::prompt_rows(&settings_filtered, None);
        let chat_filtered = store::filter_system_prompts(
            &ws.system_prompts,
            &self.chat_search,
            self.chat_tag_filter.as_deref(),
        );
        let chat_rows = view::prompt_rows(&chat_filtered, self.chat_imported_id.as_deref());
        let tag_labels: Vec<SharedString> =
            tags.iter().map(|t| SharedString::from(t.clone())).collect();
        {
            let app = self.ui.global::<App>();
            app.set_prompt_rows(ModelRc::new(VecModel::from(settings_rows)));
            app.set_prompt_tags(ModelRc::new(VecModel::from(tag_labels.clone())));
            app.set_prompt_tag_filter(self.prompt_tag_filter.clone().unwrap_or_default().into());
        }
        for app in self.chat_apps() {
            app.set_chat_tags(ModelRc::new(VecModel::from(tag_labels.clone())));
            app.set_chat_prompt_rows(ModelRc::new(VecModel::from(chat_rows.clone())));
            app.set_chat_tag_filter(self.chat_tag_filter.clone().unwrap_or_default().into());
        }
    }

    /// App globals of the main window and (when created) the chat window. Slint globals are
    /// per top-level window, so chat properties are mirrored to both so the main-window side
    /// (controller tests, refresh) and the chat window always agree.
    fn chat_apps(&self) -> Vec<App<'_>> {
        let mut apps = vec![self.ui.global::<App>()];
        if let Some(win) = &self.chat_window {
            apps.push(win.global::<App>());
        }
        apps
    }

    fn on_prompt_search_edited(&mut self, text: String) {
        self.prompt_search = text;
        self.refresh_prompt_lists();
    }

    fn on_prompt_tag_filter_selected(&mut self, tag: String) {
        self.prompt_tag_filter = if tag.trim().is_empty() {
            None
        } else {
            Some(tag.trim().to_string())
        };
        self.refresh_prompt_lists();
    }

    fn show_prompt_editor_ui(&mut self) {
        let (Some(ws), Some(editor)) = (self.workspace.clone(), self.prompt_editor.clone()) else {
            return;
        };
        let is_new = editor.original_id.is_none();
        let hint = editor.id_hint(&ws);
        let app = self.ui.global::<App>();
        app.set_prompt_editor_is_new(is_new);
        app.set_prompt_editor_id_hint(hint.into());
        app.set_prompt_name(editor.name.clone().into());
        app.set_prompt_tags_text(editor.tags_text.clone().into());
        app.set_prompt_text(editor.text.clone().into());
        app.set_prompt_editor_error("".into());
        app.set_prompt_editor_open(true);
    }

    fn on_open_add_prompt(&mut self) {
        self.prompt_editor = Some(PromptDraft::new());
        self.show_prompt_editor_ui();
    }

    fn on_edit_prompt(&mut self, id: String) {
        let Some(ws) = &self.workspace else { return };
        let Some(prompt) = ws.system_prompt(&id) else {
            self.toast(format!("System prompt \"{id}\" no longer exists"), true);
            return;
        };
        self.prompt_editor = Some(PromptDraft::from_prompt(prompt));
        self.show_prompt_editor_ui();
    }

    fn update_prompt_id_hint(&self) {
        let (Some(ws), Some(editor)) = (&self.workspace, &self.prompt_editor) else {
            return;
        };
        self.ui
            .global::<App>()
            .set_prompt_editor_id_hint(editor.id_hint(ws).into());
    }

    fn on_prompt_name_edited(&mut self, text: String) {
        let Some(mut editor) = self.prompt_editor.clone() else { return };
        editor.name = text;
        self.prompt_editor = Some(editor);
        self.update_prompt_id_hint();
        self.ui.global::<App>().set_prompt_editor_error("".into());
    }

    fn on_prompt_tags_edited(&mut self, text: String) {
        let Some(mut editor) = self.prompt_editor.clone() else { return };
        editor.tags_text = text;
        self.prompt_editor = Some(editor);
        self.ui.global::<App>().set_prompt_editor_error("".into());
    }

    fn on_prompt_text_edited(&mut self, text: String) {
        let Some(mut editor) = self.prompt_editor.clone() else { return };
        editor.text = text;
        self.prompt_editor = Some(editor);
        self.ui.global::<App>().set_prompt_editor_error("".into());
    }

    fn on_cancel_prompt_editor(&mut self) {
        self.prompt_editor = None;
        let app = self.ui.global::<App>();
        app.set_prompt_editor_open(false);
        app.set_prompt_editor_error("".into());
    }

    fn on_save_prompt(&mut self) {
        let Some(ws) = self.workspace.clone() else { return };
        let Some(editor) = self.prompt_editor.clone() else { return };
        let id = editor.resolved_id(&ws);
        let prompt = editor.to_prompt(id);
        match store::save_system_prompt(&ws.root, &prompt) {
            Ok(()) => {
                self.prompt_editor = None;
                {
                    let app = self.ui.global::<App>();
                    app.set_prompt_editor_open(false);
                    app.set_prompt_editor_error("".into());
                }
                self.reload_from_disk(false);
                self.toast("System prompt saved", false);
            }
            Err(e) => {
                let message = e.to_string();
                self.ui.global::<App>().set_prompt_editor_error(message.into());
                self.toast("Fix the system prompt fields before saving", true);
            }
        }
    }

    fn on_delete_prompt(&mut self, id: String) {
        let Some(ws) = &self.workspace else { return };
        let Some(prompt) = ws.system_prompt(&id) else { return };
        let message = format!(
            "Delete system prompt \"{}\"? The file system-prompts/{}.json will be removed from the workspace. Prompts already imported into a chat are kept in memory only.",
            prompt.name, prompt.id
        );
        self.show_confirm(
            ConfirmAction::DeletePrompt { id },
            "Delete system prompt?",
            &message,
            "Delete Prompt",
            true,
        );
    }

    fn delete_prompt_confirmed(&mut self, id: &str) {
        let Some(ws) = self.workspace.clone() else { return };
        match store::delete_system_prompt(&ws.root, id) {
            Ok(()) => {
                self.reload_from_disk(false);
                self.toast("System prompt deleted", false);
            }
            Err(e) => {
                let app = self.ui.global::<App>();
                app.set_settings_error(format!("Could not delete system prompt: {e}").into());
                drop(app);
                self.toast("Deleting the system prompt failed", true);
            }
        }
    }

    // -----------------------------------------------------------------------------------
    // D4: chat window (streaming, ephemeral)
    // -----------------------------------------------------------------------------------

    /// First alias of a llama.cpp `alias` option (`"a,b"` → `a`), trimmed.
    fn first_alias(value: Option<&serde_json::Value>) -> Option<String> {
        let raw = value?.as_str()?;
        raw.split(',').map(str::trim).find(|part| !part.is_empty()).map(str::to_string)
    }

    /// Chat button of the profile runtime bar: opens the chat for a running saved profile.
    fn on_open_chat(&mut self) {
        let Some(ws) = self.workspace.clone() else { return };
        let Some(id) = self.selected_existing_id() else {
            self.toast("Save the profile before opening Chat", true);
            return;
        };
        let Some(profile) = ws.profile(&id).cloned() else { return };
        let Some(status) = self.supervisor.status(&id) else {
            self.toast("Start the profile before opening Chat", true);
            return;
        };
        if status.state != ProcessState::Running {
            self.toast("Start the profile before opening Chat", true);
            return;
        }
        let Some(adapter) = ws
            .backend(&profile.backend)
            .and_then(|b| self.registry.get(&b.adapter))
        else {
            self.toast("The profile's Local Backend/adapter is not available", true);
            return;
        };
        if !adapter.supports_chat() {
            self.toast("This backend does not support chat", true);
            return;
        }
        let alias = if adapter.model_source_kind() == ModelSourceKind::FermionModel {
            profile
                .options
                .get("served_model_name")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        } else {
            Self::first_alias(profile.options.get("alias"))
        };
        let defaults = ChatParams::from_profile(&profile, Some(adapter));
        let supported_params = adapter.supported_chat_params().to_vec();
        let target = ChatTarget {
            id: profile.id,
            temporary: false,
            name: profile.name,
            host: status.host,
            port: status.port,
            alias,
            defaults,
            supported_params,
            adapter_id: adapter.id().to_string(),
        };
        self.open_chat_window(target);
    }

    /// Chat button of the temporary profile detail: opens the chat for an adopted external
    /// process when its adapter supports chat.
    fn on_open_temp_chat(&mut self) {
        let Some(ws) = self.workspace.clone() else { return };
        let Some(id) = self.selected_temp_id.clone() else { return };
        let Some(temp) = self.discovery.temp(&id).cloned() else { return };
        let Some(status) = self.supervisor.status(&id) else {
            self.toast("The temporary process is not running anymore", true);
            return;
        };
        if status.state != ProcessState::Running {
            self.toast("The temporary process is not running anymore", true);
            return;
        }
        let Some(adapter) = ws
            .backend(&temp.backend_id)
            .and_then(|b| self.registry.get(&b.adapter))
        else {
            self.toast("The temporary profile's Local Backend/adapter is not available", true);
            return;
        };
        if !adapter.supports_chat() {
            self.toast("This backend does not support chat", true);
            return;
        }
        // Sampling defaults: the options deduced from the running command line when parsed,
        // otherwise the adapter defaults.
        let values: BTreeMap<String, serde_json::Value> = temp
            .parsed
            .as_ref()
            .map(|spec| {
                spec.options
                    .iter()
                    .map(|(key, value)| (key.clone(), value.to_json()))
                    .collect()
            })
            .unwrap_or_default();
        let defaults = ChatParams::from_values(&values, Some(adapter));
        let alias = if adapter.model_source_kind() == ModelSourceKind::FermionModel {
            values
                .get("served_model_name")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        } else {
            temp.alias.clone()
        };
        let supported_params = adapter.supported_chat_params().to_vec();
        let target = ChatTarget {
            id: temp.id,
            temporary: true,
            name: temp.name,
            host: status.host,
            port: status.port,
            alias,
            defaults,
            supported_params,
            adapter_id: adapter.id().to_string(),
        };
        self.open_chat_window(target);
    }

    /// Opens (or re-targets) the separate chat window with a fresh ephemeral conversation.
    fn open_chat_window(&mut self, target: ChatTarget) {
        // Create the window lazily; the Rust close handler clears the conversation before the
        // window is hidden (closing the window never stops the profile's process).
        if self.chat_window.is_none() {
            match ChatWindow::new() {
                Ok(win) => {
                    // The chat window is a separate Slint component tree with its own App and
                    // Actions globals: register the callbacks on it as well.
                    if let Some(ctl) = self.self_weak.upgrade() {
                        register_callbacks_on(&ctl, &win.global::<Actions>());
                    }
                    let weak = self.self_weak.clone();
                    win.window().on_close_requested(move || {
                        if let Some(ctl) = weak.upgrade() {
                            if let Ok(mut c) = ctl.try_borrow_mut() {
                                c.close_chat();
                            }
                        }
                        CloseRequestResponse::HideWindow
                    });
                    self.chat_window = Some(win);
                }
                Err(e) => {
                    self.toast(format!("Cannot open the chat window: {e}"), true);
                    return;
                }
            }
        }
        // New chat session: everything is in memory only, parameters start from defaults.
        if let Some(stream) = self.chat_stream.take() {
            stream.cancel();
        }
        self.chat_timer.stop();
        self.chat = Conversation::new("", target.defaults.clone());
        self.chat_defaults = target.defaults.clone();
        self.chat_target = Some(target.clone());
        self.chat_ready = self.chat_target_running();
        self.chat_input.clear();
        self.chat_error.clear();
        self.chat_params_error.clear();
        self.chat_params_invalid = false;
        self.chat_search.clear();
        self.chat_tag_filter = None;
        self.chat_imported_id = None;
        self.chat_imported_name.clear();
        self.chat_messages_model.set_vec(Vec::new());

        let model_label = match &target.alias {
            Some(alias) => alias.clone(),
            None => "(first model from /v1/models)".to_string(),
        };
        let show_top_k = target.supported_params.contains(&"top_k");
        let show_min_p = target.supported_params.contains(&"min_p");
        let show_repeat_penalty = target.supported_params.contains(&"repeat_penalty");
        let show_repetition_penalty = target.supported_params.contains(&"repetition_penalty");
        let show_thinking_controls = target.supported_params.contains(&"enable_thinking")
            && target.supported_params.contains(&"thinking_budget");
        for app in self.chat_apps() {
            app.set_chat_title(format!("llamanager — Chat — {}", target.name).into());
            app.set_chat_profile_name(target.name.clone().into());
            app.set_chat_profile_subtitle(format!("{}:{}", target.host, target.port).into());
            app.set_chat_model_label(model_label.clone().into());
            app.set_chat_ready(self.chat_ready);
            app.set_chat_unavailable_note(String::new().into());
            app.set_chat_prompt_search("".into());
            app.set_chat_system_prompt("".into());
            app.set_chat_imported_name("".into());
            app.set_chat_error("".into());
            app.set_chat_params_error("".into());
            app.set_chat_show_top_k(show_top_k);
            app.set_chat_show_min_p(show_min_p);
            app.set_chat_show_repeat_penalty(show_repeat_penalty);
            app.set_chat_show_repetition_penalty(show_repetition_penalty);
            app.set_chat_show_thinking_controls(show_thinking_controls);
            app.set_chat_input("".into());
            app.set_chat_streaming(false);
            app.set_chat_status("Ready".into());
            app.set_chat_messages(ModelRc::new(self.chat_messages_model.clone()));
            app.set_chat_sidebar_width(CHAT_SIDEBAR_DEFAULT);
        }
        self.push_chat_params_ui();
        self.refresh_prompt_lists();
        self.update_chat_controls();
        if let Some(win) = &self.chat_window {
            let _ = win.show();
        }
    }

    /// Pushes the current parameter values and the runtime-specific defaults note.
    fn push_chat_params_ui(&self) {
        let params = &self.chat.params;
        let defaults = &self.chat_defaults;
        let supported: Vec<&'static str> = self
            .chat_target
            .as_ref()
            .map(|t| t.supported_params.clone())
            .unwrap_or_else(|| llamanager_core::adapter::LLAMA_CHAT_PARAMS.to_vec());
        let mut default_parts: Vec<String> = Vec::new();
        for key in &supported {
            let value = match *key {
                "temperature" => defaults
                    .temperature
                    .map(llamanager_core::adapter::format_float)
                    .unwrap_or_else(|| "unset".into()),
                "top_p" => defaults
                    .top_p
                    .map(llamanager_core::adapter::format_float)
                    .unwrap_or_else(|| "unset".into()),
                "top_k" => defaults.top_k.map(|v| v.to_string()).unwrap_or_else(|| "unset".into()),
                "min_p" => defaults
                    .min_p
                    .map(llamanager_core::adapter::format_float)
                    .unwrap_or_else(|| "unset".into()),
                "repeat_penalty" => defaults
                    .repeat_penalty
                    .map(llamanager_core::adapter::format_float)
                    .unwrap_or_else(|| "unset".into()),
                "repetition_penalty" => defaults
                    .repetition_penalty
                    .map(llamanager_core::adapter::format_float)
                    .unwrap_or_else(|| "unset".into()),
                "enable_thinking" => defaults
                    .enable_thinking
                    .map(|v| if v { "on" } else { "off" }.to_string())
                    .unwrap_or_else(|| "unset".into()),
                "thinking_budget" => defaults
                    .thinking_budget
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "unset".into()),
                "max_tokens" => defaults
                    .max_tokens
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "unset (engine default)".into()),
                _ => "unset".into(),
            };
            default_parts.push(format!("{key} {value}"));
        }
        let note = format!(
            "Defaults (from the profile options, else runtime defaults): {}. Overrides apply to this chat session only and are never written to the profile JSON.",
            default_parts.join(", ")
        );
        for app in self.chat_apps() {
            app.set_chat_param_temperature(params.format_param("temperature").into());
            app.set_chat_param_top_p(params.format_param("top_p").into());
            app.set_chat_param_top_k(params.format_param("top_k").into());
            app.set_chat_param_min_p(params.format_param("min_p").into());
            app.set_chat_param_repeat_penalty(params.format_param("repeat_penalty").into());
            app.set_chat_param_repetition_penalty(params.format_param("repetition_penalty").into());
            app.set_chat_param_thinking_budget(params.format_param("thinking_budget").into());
            app.set_chat_param_enable_thinking(params.enable_thinking.unwrap_or(false));
            app.set_chat_param_max_tokens(params.format_param("max_tokens").into());
            app.set_chat_params_defaults_note(note.clone().into());
        }
    }

    /// True while the attached profile (saved or temporary) still exists and is running.
    fn chat_target_running(&self) -> bool {
        let Some(target) = &self.chat_target else { return false };
        let Some(ws) = &self.workspace else { return false };
        if target.temporary {
            if self.discovery.temp(&target.id).is_none() {
                return false;
            }
        } else if ws.profile(&target.id).is_none() {
            return false;
        }
        self.supervisor
            .status(&target.id)
            .is_some_and(|status| status.state == ProcessState::Running)
    }

    /// Effective host:port of the attached process (the running address is the truth).
    fn current_chat_address(&self) -> Option<(String, u16)> {
        let target = self.chat_target.as_ref()?;
        match self.supervisor.status(&target.id) {
            Some(status) if status.state.is_active() => Some((status.host.clone(), status.port)),
            _ => Some((target.host.clone(), target.port)),
        }
    }

    /// Updates the enabled/disabled state of the chat composer and Send button.
    fn update_chat_controls(&self) {
        let ready = self.chat_ready;
        let streaming = self.chat.is_streaming();
        let can_send = ready
            && !streaming
            && !self.chat_params_invalid
            && !self.chat_input.trim().is_empty()
            && self.chat_target.is_some();
        for app in self.chat_apps() {
            app.set_chat_ready(ready);
            app.set_chat_streaming(streaming);
            app.set_chat_can_send(can_send);
        }
    }

    /// Replaces the bubble model with the whole conversation. Both windows share the same
    /// `VecModel`, so updating it updates every view.
    fn push_chat_messages(&self) {
        let bubbles = view::chat_bubbles(&self.chat.messages);
        self.chat_messages_model.set_vec(bubbles);
        for app in self.chat_apps() {
            app.set_chat_messages(ModelRc::new(self.chat_messages_model.clone()));
        }
    }

    /// Updates only the last bubble (the streaming assistant message) while deltas arrive.
    fn update_last_chat_bubble(&self) {
        let Some(last) = self.chat.messages.last() else { return };
        let index = self.chat.messages.len() - 1;
        if index < self.chat_messages_model.row_count() {
            if let Some(bubble) = view::chat_bubbles(std::slice::from_ref(last)).pop() {
                self.chat_messages_model.set_row_data(index, bubble);
            }
        }
    }

    fn start_chat_timer(&self) {
        let ui_weak = self.ui.as_weak();
        self.chat_timer.start(TimerMode::Repeated, CHAT_TICK, move || {
            if let Some(ui) = ui_weak.upgrade() {
                ui.global::<Actions>().invoke_chat_tick();
            }
        });
    }

    /// Cancels any running generation and clears the whole chat state (window hidden).
    /// Never touches the profile's process (closing the chat does not stop processes).
    fn close_chat(&mut self) {
        if let Some(stream) = self.chat_stream.take() {
            stream.cancel();
        }
        self.chat_timer.stop();
        self.chat = Conversation::new("", ChatParams::default());
        self.chat_defaults = ChatParams::default();
        self.chat_target = None;
        self.chat_ready = false;
        self.chat_input.clear();
        self.chat_error.clear();
        self.chat_params_error.clear();
        self.chat_params_invalid = false;
        self.chat_search.clear();
        self.chat_tag_filter = None;
        self.chat_imported_id = None;
        self.chat_imported_name.clear();
        self.chat_messages_model.set_vec(Vec::new());
        if let Some(win) = &self.chat_window {
            let _ = win.hide();
        }
        for app in self.chat_apps() {
            app.set_chat_messages(ModelRc::new(self.chat_messages_model.clone()));
            app.set_chat_title("llamanager — Chat".into());
            app.set_chat_profile_name("".into());
            app.set_chat_profile_subtitle("".into());
            app.set_chat_model_label("".into());
            app.set_chat_ready(false);
            app.set_chat_unavailable_note("".into());
            app.set_chat_system_prompt("".into());
            app.set_chat_imported_name("".into());
            app.set_chat_input("".into());
            app.set_chat_error("".into());
            app.set_chat_params_error("".into());
            app.set_chat_params_defaults_note("".into());
            app.set_chat_streaming(false);
            app.set_chat_can_send(false);
            app.set_chat_status("".into());
            app.set_chat_prompt_rows(ModelRc::new(VecModel::from(Vec::new())));
            app.set_chat_prompt_search("".into());
            app.set_chat_tag_filter("".into());
            app.set_chat_param_temperature("".into());
            app.set_chat_param_top_p("".into());
            app.set_chat_param_top_k("".into());
            app.set_chat_param_min_p("".into());
            app.set_chat_param_repeat_penalty("".into());
            app.set_chat_param_repetition_penalty("".into());
            app.set_chat_param_thinking_budget("".into());
            app.set_chat_param_enable_thinking(false);
            app.set_chat_param_max_tokens("".into());
            app.set_chat_show_top_k(true);
            app.set_chat_show_min_p(true);
            app.set_chat_show_repeat_penalty(true);
            app.set_chat_show_repetition_penalty(false);
            app.set_chat_show_thinking_controls(false);
        }
    }


    // -----------------------------------------------------------------------------------
    // D5–D8: agent window (Rig harness, approvals, sub-agents, session history)
    // -----------------------------------------------------------------------------------

    fn agent_apps(&self) -> Vec<App<'_>> {
        let mut apps = vec![self.ui.global::<App>()];
        if let Some(win) = &self.agent_window {
            apps.push(win.global::<App>());
        }
        apps
    }

    fn agent_bubble(kind: &str, title: &str, text: &str) -> AgentBubble {
        AgentBubble {
            id: "".into(),
            kind: kind.into(),
            title: title.into(),
            text: text.into(),
            detail: "".into(),
            summary: "".into(),
            state: if kind == "assistant" { "streaming".into() } else { "done".into() },
            thinking: "".into(),
            thinking_label: "".into(),
            thinking_streaming: false,
            scope: "".into(),
        }
    }

    fn saved_bubble_to_ui(b: &SavedAgentBubble) -> AgentBubble {
        let mut state = b.state.clone();
        if state == "streaming" || state == "pending" || state == "running" {
            state = "cancelled".to_string();
        }
        let mut summary = b.summary.clone();
        if summary.is_empty() && b.kind == "tool" {
            if let Some(args) = b.detail.strip_prefix("arguments: ") {
                let args = args.split("\n→ ").next().unwrap_or(args);
                summary = tool_summary(args);
            }
        }
        AgentBubble {
            id: b.id.clone().into(),
            kind: b.kind.clone().into(),
            title: b.title.clone().into(),
            text: b.text.clone().into(),
            detail: b.detail.clone().into(),
            summary: summary.into(),
            state: state.into(),
            thinking: b.thinking.clone().into(),
            thinking_label: b.thinking_label.clone().into(),
            thinking_streaming: false,
            scope: b.scope.clone().into(),
        }
    }

    fn saved_bubbles_to_ui(bubbles: &[SavedAgentBubble]) -> Vec<AgentBubble> {
        let mut out = Vec::new();
        for b in bubbles {
            // Older session files kept thinking attached to the assistant bubble; split it
            // into a chronological thinking step before the answer.
            if b.kind == "assistant" && !b.thinking.is_empty() {
                let mut t = Self::saved_bubble_to_ui(&SavedAgentBubble {
                    kind: "thinking".into(),
                    title: String::new(),
                    text: b.thinking.clone(),
                    detail: String::new(),
                    summary: String::new(),
                    state: "done".into(),
                    thinking: String::new(),
                    thinking_label: format!("{} chars", b.thinking.chars().count()),
                    thinking_streaming: false,
                    scope: b.scope.clone(),
                    id: String::new(),
                });
                t.kind = "thinking".into();
                out.push(t);
            }
            let mut ui = Self::saved_bubble_to_ui(b);
            if ui.kind == "assistant" {
                ui.thinking = "".into();
                ui.thinking_label = "".into();
                ui.thinking_streaming = false;
            }
            out.push(ui);
        }
        out
    }

    fn ui_bubble_to_saved(b: &AgentBubble) -> SavedAgentBubble {
        SavedAgentBubble {
            id: b.id.to_string(),
            kind: b.kind.to_string(),
            title: b.title.to_string(),
            text: b.text.to_string(),
            detail: b.detail.to_string(),
            summary: b.summary.to_string(),
            state: b.state.to_string(),
            thinking: b.thinking.to_string(),
            thinking_label: b.thinking_label.to_string(),
            thinking_streaming: b.thinking_streaming,
            scope: b.scope.to_string(),
        }
    }

    fn agent_target_running(&self) -> bool {
        let Some(target) = &self.agent_target else { return false };
        let Some(ws) = &self.workspace else { return false };
        if target.temporary {
            if self.discovery.temp(&target.id).is_none() {
                return false;
            }
        } else if ws.profile(&target.id).is_none() {
            return false;
        }
        self.supervisor
            .status(&target.id)
            .is_some_and(|status| status.state == ProcessState::Running)
    }

    fn agent_streaming_flag(&self) -> bool {
        self.agent_turn_active
    }

    fn update_agent_controls(&self) {
        let ready = self.agent_ready;
        let streaming = self.agent_streaming_flag();
        let can_send = ready
            && !streaming
            && !self.agent_input.trim().is_empty()
            && self.agent_target.is_some()
            && self.agent_session.is_some()
            && self.agent_pending_question.is_none();
        for app in self.agent_apps() {
            app.set_agent_ready(ready);
            app.set_agent_streaming(streaming);
            app.set_agent_can_send(can_send);
        }
    }

    fn push_agent_meta_ui(&self) {
        for app in self.agent_apps() {
            app.set_agent_terminal_enabled(self.agent_policy_terminal);
            app.set_agent_approval_mode(self.agent_policy_mode.as_str().into());
            app.set_agent_session_id(self.agent_session_id.clone().into());
            app.set_agent_session_title(self.agent_session_title.clone().into());
            app.set_agent_question_id(
                self.agent_pending_question.clone().unwrap_or_default().into(),
            );
            app.set_agent_question_text(self.agent_question_text.clone().into());
            app.set_agent_question_options(self.agent_question_options.clone().into());
            app.set_agent_question_input(self.agent_question_input.clone().into());
        }
    }

    fn push_agent_bubbles(&mut self) {
        // Update the existing model rows incrementally instead of replacing the whole
        // vector: replacing it can recreate item components (losing expanded tool cards)
        // and interferes with the ScrollView position while streaming.
        let model = self.agent_bubbles_model.clone();
        let old_len = model.row_count();
        let new_len = self.agent_bubbles.len();
        if new_len < old_len {
            model.set_vec(self.agent_bubbles.clone());
        } else {
            for i in 0..new_len {
                if i < old_len {
                    if model.row_data(i).as_ref() != Some(&self.agent_bubbles[i]) {
                        model.set_row_data(i, self.agent_bubbles[i].clone());
                    }
                } else {
                    model.push(self.agent_bubbles[i].clone());
                }
            }
        }
        self.agent_scroll_tick = self.agent_scroll_tick.wrapping_add(1);
        let tick = self.agent_scroll_tick;
        for app in self.agent_apps() {
            app.set_agent_scroll_tick(tick);
        }
    }

    fn refresh_agent_sessions_list(&mut self) {
        let Some(ws) = self.workspace.clone() else { return };
        self.agent_sessions = agent_store::list_summaries(&ws.root);
        let rows: Vec<AgentSessionRow> = self
            .agent_sessions
            .iter()
            .map(|s| AgentSessionRow {
                id: s.id.clone().into(),
                title: s.title.clone().into(),
                subtitle: format!(
                    "{} · {} · {}",
                    if s.profile_name.is_empty() { "—" } else { &s.profile_name },
                    if s.model.is_empty() { "model ?" } else { &s.model },
                    format_date(s.updated_at)
                )
                .into(),
                active: s.id == self.agent_session_id,
            })
            .collect();
        self.agent_sessions_model.set_vec(rows);
        for app in self.agent_apps() {
            app.set_agent_sessions(ModelRc::new(self.agent_sessions_model.clone()));
        }
    }

    fn start_agent_timer(&self) {
        let ui_weak = self.ui.as_weak();
        self.agent_timer.start(TimerMode::Repeated, AGENT_TICK, move || {
            if let Some(ui) = ui_weak.upgrade() {
                ui.global::<Actions>().invoke_agent_tick();
            }
        });
    }

    fn spawn_agent_session(&mut self) -> Result<(), String> {
        let Some(target) = self.agent_target.clone() else {
            return Err("No agent target".to_string());
        };
        let Some(ws) = self.workspace.clone() else {
            return Err("No workspace".to_string());
        };
        let config = AgentConfig {
            host: target.host.clone(),
            port: target.port,
            model: target.alias.clone(),
            dialect: RuntimeDialect::for_adapter_id(&target.adapter_id),
            workspace: ws.root.clone(),
            system_prompt: AGENT_SYSTEM_PROMPT.to_string(),
            max_turns: 16,
        };
        let session = AgentSession::spawn_with_history(config, self.agent_history_snapshot.clone())
            .map_err(|e| e.to_string())?;
        session.set_terminal_enabled(self.agent_policy_terminal);
        session.set_approval_mode(self.agent_policy_mode);
        self.agent_session = Some(session);
        Ok(())
    }

    fn refresh_agent_header(&self) {
        let (name, subtitle, model_label) = match &self.agent_target {
            Some(t) => (
                t.name.clone(),
                format!("{}:{}", t.host, t.port),
                match &t.alias {
                    Some(alias) => alias.clone(),
                    None => "(first model from /v1/models)".to_string(),
                },
            ),
            None => (String::new(), String::new(), String::new()),
        };
        for app in self.agent_apps() {
            app.set_agent_title(format!("llamanager — Agent — {name}").into());
            app.set_agent_profile_name(name.clone().into());
            app.set_agent_profile_subtitle(subtitle.clone().into());
            app.set_agent_model_label(model_label.clone().into());
            app.set_agent_ready(self.agent_ready);
            app.set_agent_error(self.agent_error.clone().into());
            app.set_agent_messages(ModelRc::new(self.agent_bubbles_model.clone()));
        }
    }

    /// Writes the current session transcript + Rig history to agent-sessions/<id>.json.
    fn persist_agent_session(&mut self) {
        let Some(ws) = self.workspace.clone() else { return };
        let Some(target) = self.agent_target.clone() else { return };
        if self.agent_session_id.is_empty() || self.agent_bubbles.is_empty() {
            return;
        }
        if self.agent_session_title.trim().is_empty() {
            if let Some(first) = self.agent_bubbles.iter().find(|b| b.kind == "user") {
                self.agent_session_title = agent_store::title_from_prompt(&first.text);
            }
        }
        let history = self
            .agent_session
            .as_ref()
            .and_then(|s| s.history_json())
            .or_else(|| self.agent_history_snapshot.clone());
        let now = agent_store::now_secs();
        if self.agent_created_at == 0 {
            self.agent_created_at = now;
        }
        self.agent_updated_at = now;
        let file = AgentSessionFile {
            schema_version: AGENT_SESSION_SCHEMA_VERSION,
            id: self.agent_session_id.clone(),
            title: self.agent_session_title.clone(),
            created_at: self.agent_created_at,
            updated_at: now,
            profile_id: target.id.clone(),
            profile_name: target.name.clone(),
            adapter_id: target.adapter_id.clone(),
            model: target.alias.clone().unwrap_or_default(),
            system_prompt: AGENT_SYSTEM_PROMPT.to_string(),
            terminal_enabled: self.agent_policy_terminal,
            approval_mode: self.agent_policy_mode.as_str().to_string(),
            history,
            bubbles: self.agent_bubbles.iter().map(Self::ui_bubble_to_saved).collect(),
        };
        if let Err(e) = agent_store::save_session(&ws.root, &file) {
            self.toast(format!("Could not save agent session: {e}"), true);
        } else {
            self.refresh_agent_sessions_list();
            self.push_agent_meta_ui();
        }
    }

    fn reset_agent_session_fields(&mut self) {
        self.agent_session_id.clear();
        self.agent_session_title.clear();
        self.agent_created_at = 0;
        self.agent_updated_at = 0;
        self.agent_history_snapshot = None;
        self.agent_bubbles.clear();
        self.agent_tool_ids.clear();
        self.agent_input.clear();
        self.agent_error.clear();
        self.agent_pending_question = None;
        self.agent_question_text.clear();
        self.agent_question_options.clear();
        self.agent_question_input.clear();
        self.agent_turn_active = false;
        self.agent_bubbles_model.set_vec(Vec::new());
    }

    fn start_fresh_agent_session(&mut self) {
        let Some(ws) = self.workspace.clone() else { return };
        self.agent_session = None;
        self.agent_timer.stop();
        self.reset_agent_session_fields();
        self.agent_session_id = agent_store::new_session_id(&ws.root);
        let now = agent_store::now_secs();
        self.agent_created_at = now;
        self.agent_updated_at = now;
        self.agent_ready = self.agent_target_running();
        let mut spawn_error: Option<String> = None;
        if self.agent_ready {
            if let Err(e) = self.spawn_agent_session() {
                spawn_error = Some(format!("Cannot start the agent session: {e}"));
                self.agent_ready = false;
            }
        }
        let note = if !self.agent_ready && spawn_error.is_none() {
            "The profile is not running — start it and reopen Agent.".to_string()
        } else {
            String::new()
        };
        self.agent_error = spawn_error.unwrap_or_default();
        let status = if self.agent_ready { "Ready" } else if self.agent_error.is_empty() { "Profile not running" } else { "Error" };
        for app in self.agent_apps() {
            app.set_agent_unavailable_note(note.clone().into());
            app.set_agent_input("".into());
            app.set_agent_error(self.agent_error.clone().into());
            app.set_agent_streaming(false);
            app.set_agent_status(status.into());
        }
        self.refresh_agent_sessions_list();
        self.refresh_agent_header();
        self.push_agent_meta_ui();
        self.push_agent_bubbles();
        self.update_agent_controls();
    }

    /// Agent button of the profile runtime bar: opens the harness for a running saved profile.
    fn on_open_agent(&mut self) {
        let Some(ws) = self.workspace.clone() else { return };
        let Some(id) = self.selected_existing_id() else {
            self.toast("Save the profile before opening Agent", true);
            return;
        };
        let Some(profile) = ws.profile(&id).cloned() else { return };
        let Some(status) = self.supervisor.status(&id) else {
            self.toast("Start the profile before opening Agent", true);
            return;
        };
        if status.state != ProcessState::Running {
            self.toast("Start the profile before opening Agent", true);
            return;
        }
        let Some(adapter) = ws
            .backend(&profile.backend)
            .and_then(|b| self.registry.get(&b.adapter))
        else {
            self.toast("The profile's Local Backend/adapter is not available", true);
            return;
        };
        if !adapter.supports_tools() {
            self.toast("This backend does not support tool calling", true);
            return;
        }
        let alias = if adapter.model_source_kind() == ModelSourceKind::FermionModel {
            profile
                .options
                .get("served_model_name")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        } else {
            Self::first_alias(profile.options.get("alias"))
        };
        let defaults = ChatParams::from_profile(&profile, Some(adapter));
        let supported_params = adapter.supported_chat_params().to_vec();
        let target = ChatTarget {
            id: profile.id,
            temporary: false,
            name: profile.name,
            host: status.host,
            port: status.port,
            alias,
            defaults,
            supported_params,
            adapter_id: adapter.id().to_string(),
        };
        self.open_agent_window(target);
    }

    fn open_agent_window(&mut self, target: ChatTarget) {
        if self.agent_window.is_none() {
            match AgentWindow::new() {
                Ok(win) => {
                    if let Some(ctl) = self.self_weak.upgrade() {
                        register_callbacks_on(&ctl, &win.global::<Actions>());
                    }
                    let weak = self.self_weak.clone();
                    win.window().on_close_requested(move || {
                        if let Some(ctl) = weak.upgrade() {
                            if let Ok(mut c) = ctl.try_borrow_mut() {
                                c.close_agent();
                            }
                        }
                        CloseRequestResponse::HideWindow
                    });
                    self.agent_window = Some(win);
                }
                Err(e) => {
                    self.toast(format!("Cannot open the agent window: {e}"), true);
                    return;
                }
            }
        }
        self.agent_target = Some(target);
        self.agent_policy_terminal = false;
        self.agent_policy_mode = ApprovalMode::Conservative;
        self.start_fresh_agent_session();
        if let Some(win) = &self.agent_window {
            let _ = win.show();
        }
    }

    fn close_agent(&mut self) {
        self.persist_agent_session();
        self.agent_session = None;
        self.agent_timer.stop();
        self.agent_target = None;
        self.agent_ready = false;
        self.reset_agent_session_fields();
        if let Some(win) = &self.agent_window {
            let _ = win.hide();
        }
        for app in self.agent_apps() {
            app.set_agent_messages(ModelRc::new(self.agent_bubbles_model.clone()));
            app.set_agent_title("llamanager — Agent".into());
            app.set_agent_profile_name("".into());
            app.set_agent_profile_subtitle("".into());
            app.set_agent_model_label("".into());
            app.set_agent_ready(false);
            app.set_agent_unavailable_note("".into());
            app.set_agent_input("".into());
            app.set_agent_streaming(false);
            app.set_agent_can_send(false);
            app.set_agent_error("".into());
            app.set_agent_status("".into());
            app.set_agent_question_id("".into());
            app.set_agent_sessions(ModelRc::new(VecModel::from(Vec::<AgentSessionRow>::new())));
        }
    }

    fn on_agent_close(&mut self) {
        self.close_agent();
    }

    fn on_agent_new(&mut self) {
        if self.agent_target.is_none() {
            return;
        }
        self.persist_agent_session();
        self.start_fresh_agent_session();
    }

    fn on_agent_input_edited(&mut self, text: String) {
        self.agent_input = text;
        for app in self.agent_apps() {
            app.set_agent_input(self.agent_input.clone().into());
        }
        self.update_agent_controls();
    }

    fn on_agent_send(&mut self) {
        if self.agent_session.is_none() || self.agent_streaming_flag() || self.agent_pending_question.is_some() {
            return;
        }
        if !self.agent_target_running() {
            self.agent_ready = false;
            self.agent_error = "The profile is no longer running — restart it and reopen Agent.".to_string();
            self.refresh_agent_header();
            self.update_agent_controls();
            return;
        }
        let text = self.agent_input.trim().to_string();
        if text.is_empty() {
            return;
        }
        if self.agent_session_title.trim().is_empty() {
            self.agent_session_title = agent_store::title_from_prompt(&text);
        }
        self.agent_bubbles.push(Self::agent_bubble("user", "", &text));
        self.agent_turn_active = true;
        self.agent_input.clear();
        self.agent_error.clear();
        for app in self.agent_apps() {
            app.set_agent_input("".into());
            app.set_agent_error("".into());
            app.set_agent_status("Generating…".into());
        }
        self.push_agent_meta_ui();
        let send_result = self.agent_session.as_ref().map(|s| s.send(text));
        if let Err(e) = send_result.unwrap_or(Err(llamanager_agent::AgentError::Closed)) {
            self.agent_error = e.to_string();
            self.agent_turn_active = false;
            for app in self.agent_apps() {
                app.set_agent_error(self.agent_error.clone().into());
                app.set_agent_status("Error".into());
            }
        } else {
            self.start_agent_timer();
        }
        self.push_agent_bubbles();
        self.update_agent_controls();
    }

    fn on_agent_stop(&mut self) {
        if let Some(session) = &self.agent_session {
            session.cancel();
        }
        for app in self.agent_apps() {
            app.set_agent_status("Stopping…".into());
        }
    }

    fn on_agent_approval(&mut self, id: String, decision: String) {
        let d = match decision.as_str() {
            "once" => ApprovalDecision::AllowOnce,
            "session" => ApprovalDecision::AllowSession,
            _ => ApprovalDecision::Deny,
        };
        if let Some(session) = &self.agent_session {
            session.respond_approval(&id, d);
        }
        let new_state = match d {
            ApprovalDecision::Deny => "denied",
            _ => "approved",
        };
        if let Some(b) = self.agent_bubbles.iter_mut().find(|b| b.kind == "approval" && b.id == id) {
            b.state = new_state.into();
        }
        self.push_agent_bubbles();
    }

    fn on_agent_question_input_edited(&mut self, text: String) {
        self.agent_question_input = text;
        for app in self.agent_apps() {
            app.set_agent_question_input(self.agent_question_input.clone().into());
        }
    }

    fn on_agent_answer_question(&mut self) {
        let Some(id) = self.agent_pending_question.clone() else { return };
        let answer = self.agent_question_input.trim().to_string();
        if answer.is_empty() {
            return;
        }
        if let Some(session) = &self.agent_session {
            session.respond_question(&id, answer.clone());
        }
        if let Some(b) = self.agent_bubbles.iter_mut().find(|b| b.kind == "question" && b.id == id) {
            b.state = "answered".into();
            let mut d = b.detail.to_string();
            if !d.is_empty() {
                d.push_str("\n→ ");
            } else {
                d.push_str("→ ");
            }
            d.push_str(&answer);
            b.detail = d.into();
        }
        self.agent_pending_question = None;
        self.agent_question_text.clear();
        self.agent_question_options.clear();
        self.agent_question_input.clear();
        self.push_agent_meta_ui();
        self.push_agent_bubbles();
        self.update_agent_controls();
    }

    fn on_agent_terminal_toggled(&mut self, enabled: bool) {
        self.agent_policy_terminal = enabled;
        if let Some(session) = &self.agent_session {
            session.set_terminal_enabled(enabled);
        }
        self.push_agent_meta_ui();
        self.persist_agent_session();
    }

    fn on_agent_approval_cycle(&mut self) {
        self.agent_policy_mode = self.agent_policy_mode.next();
        if let Some(session) = &self.agent_session {
            session.set_approval_mode(self.agent_policy_mode);
        }
        self.push_agent_meta_ui();
        self.persist_agent_session();
    }

    fn on_agent_session_title_edited(&mut self, text: String) {
        self.agent_session_title = text;
    }

    fn on_agent_session_rename(&mut self) {
        let Some(ws) = self.workspace.clone() else { return };
        if self.agent_session_id.is_empty() {
            return;
        }
        let title = self.agent_session_title.trim().to_string();
        if title.is_empty() {
            return;
        }
        let path = ws.root.join(agent_store::AGENT_SESSIONS_DIR).join(format!("{}.json", self.agent_session_id));
        if path.exists() {
            match agent_store::rename_session(&ws.root, &self.agent_session_id, &title) {
                Ok(file) => {
                    self.agent_session_title = file.title;
                    self.agent_updated_at = file.updated_at;
                }
                Err(e) => self.toast(format!("Could not rename session: {e}"), true),
            }
        } else {
            self.persist_agent_session();
        }
        self.push_agent_meta_ui();
        self.refresh_agent_sessions_list();
        self.toast("Session renamed", false);
    }

    fn on_agent_session_delete(&mut self) {
        let Some(ws) = self.workspace.clone() else { return };
        let id = self.agent_session_id.clone();
        if id.is_empty() {
            return;
        }
        if let Err(e) = agent_store::delete_session(&ws.root, &id) {
            self.toast(format!("Could not delete session: {e}"), true);
            return;
        }
        self.start_fresh_agent_session();
        self.toast("Session deleted", false);
    }

    fn on_agent_session_selected(&mut self, id: String) {
        let Some(ws) = self.workspace.clone() else { return };
        if id == self.agent_session_id && self.agent_target.is_some() {
            return;
        }
        self.persist_agent_session();
        self.agent_session = None;
        self.agent_timer.stop();
        let file = match agent_store::load_session(&ws.root, &id) {
            Ok(f) => f,
            Err(e) => {
                self.toast(format!("Cannot open session: {e}"), true);
                self.refresh_agent_sessions_list();
                return;
            }
        };
        self.reset_agent_session_fields();
        self.agent_session_id = file.id.clone();
        self.agent_session_title = file.title.clone();
        self.agent_created_at = file.created_at;
        self.agent_updated_at = file.updated_at;
        self.agent_history_snapshot = file.history.clone();
        self.agent_policy_terminal = file.terminal_enabled;
        self.agent_policy_mode = ApprovalMode::from_str(&file.approval_mode);
        self.agent_bubbles = Self::saved_bubbles_to_ui(&file.bubbles);

        let profile = ws.profile(&file.profile_id).cloned();
        let (host, port, name, adapter_id) = match &profile {
            Some(profile) => {
                let (host, port) = match self.supervisor.status(&profile.id) {
                    Some(st) if st.state.is_active() => (st.host.clone(), st.port),
                    _ => (profile.host.clone(), profile.port),
                };
                let adapter_id = ws
                    .backend(&profile.backend)
                    .map(|b| b.adapter.clone())
                    .unwrap_or_else(|| file.adapter_id.clone());
                (host, port, profile.name.clone(), adapter_id)
            }
            None => (
                "127.0.0.1".to_string(),
                0,
                if file.profile_name.is_empty() { "Unknown profile".to_string() } else { file.profile_name.clone() },
                file.adapter_id.clone(),
            ),
        };
        let target = ChatTarget {
            id: file.profile_id.clone(),
            temporary: false,
            name,
            host,
            port,
            alias: if file.model.is_empty() { None } else { Some(file.model.clone()) },
            defaults: ChatParams::default(),
            supported_params: Vec::new(),
            adapter_id,
        };
        self.agent_target = Some(target);
        self.agent_ready = profile.is_some() && self.agent_target_running();
        let note = if self.agent_ready {
            String::new()
        } else if profile.is_some() {
            "Session loaded read-only — start the profile to continue the conversation.".to_string()
        } else {
            "Session loaded read-only — its profile no longer exists.".to_string()
        };
        self.agent_error.clear();
        let mut spawn_error: Option<String> = None;
        if self.agent_ready {
            if let Err(e) = self.spawn_agent_session() {
                spawn_error = Some(format!("Cannot start the agent session: {e}"));
                self.agent_ready = false;
            }
        }
        self.agent_error = spawn_error.unwrap_or_default();
        for app in self.agent_apps() {
            app.set_agent_unavailable_note(note.clone().into());
            app.set_agent_input("".into());
            app.set_agent_error(self.agent_error.clone().into());
            app.set_agent_streaming(false);
            app.set_agent_status(
                if self.agent_ready { "Ready" } else if self.agent_error.is_empty() { "Read only" } else { "Error" }.into(),
            );
        }
        self.refresh_agent_header();
        self.push_agent_meta_ui();
        self.push_agent_bubbles();
        self.refresh_agent_sessions_list();
        self.update_agent_controls();
    }

    fn close_agent_thinking(&mut self, scope: &str, state: &str) {
        for b in self.agent_bubbles.iter_mut() {
            if b.kind == "thinking" && b.state == "streaming" && b.scope == scope {
                b.state = state.into();
            }
        }
    }

    fn close_agent_assistant(&mut self, scope: &str, state: &str) {
        for b in self.agent_bubbles.iter_mut() {
            if b.kind == "assistant" && b.state == "streaming" && b.scope == scope {
                b.state = state.into();
            }
        }
    }

    fn agent_thinking_idx(&self, scope: &str) -> Option<usize> {
        self.agent_bubbles
            .iter()
            .rposition(|b| b.kind == "thinking" && b.state == "streaming" && b.scope == scope)
    }

    fn find_agent_tool(&self, key: &str) -> Option<usize> {
        self.agent_tool_ids
            .iter()
            .rev()
            .find(|(id, _)| id == key)
            .map(|(_, idx)| *idx)
    }

    fn agent_assistant_idx(&self, scope: &str) -> Option<usize> {
        self.agent_bubbles
            .iter()
            .rposition(|b| b.kind == "assistant" && b.state == "streaming" && b.scope == scope)
    }

    fn on_agent_tick(&mut self) {
        let Some(session) = self.agent_session.as_ref() else {
            self.agent_timer.stop();
            return;
        };
        let mut events = Vec::new();
        let mut disconnected = false;
        loop {
            match session.try_recv() {
                Ok(ev) => events.push(ev),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        for event in events {
            if self.agent_session.is_none() {
                break;
            }
            match event {
                AgentEvent::TextDelta { text, scope } => {
                    // Text ends the current thinking step; later reasoning opens a new block.
                    self.close_agent_thinking(&scope, "done");
                    let idx = match self.agent_assistant_idx(&scope) {
                        Some(idx) => idx,
                        None => {
                            let mut b = Self::agent_bubble("assistant", "", "");
                            b.scope = scope.clone().into();
                            self.agent_bubbles.push(b);
                            self.agent_bubbles.len() - 1
                        }
                    };
                    let mut t = self.agent_bubbles[idx].text.to_string();
                    t.push_str(&text);
                    self.agent_bubbles[idx].text = t.into();
                }
                AgentEvent::ThinkingDelta { text, scope } => {
                    // Each reasoning phase is its own chronological block, closed by text,
                    // a tool call, or the end of the turn.
                    let idx = match self.agent_thinking_idx(&scope) {
                        Some(idx) => idx,
                        None => {
                            let mut b = Self::agent_bubble("thinking", "", "");
                            b.state = "streaming".into();
                            b.scope = scope.clone().into();
                            b.thinking_label = "0 chars".into();
                            self.agent_bubbles.push(b);
                            self.agent_bubbles.len() - 1
                        }
                    };
                    let mut t = self.agent_bubbles[idx].text.to_string();
                    t.push_str(&text);
                    let label = format!("{} chars", t.chars().count());
                    self.agent_bubbles[idx].text = t.into();
                    self.agent_bubbles[idx].thinking_label = label.into();
                }
                AgentEvent::ToolCallStarted { id, name, scope } => {
                    self.close_agent_thinking(&scope, "done");
                    self.close_agent_assistant(&scope, "done");
                    let mut bubble = Self::agent_bubble("tool", &name.to_ascii_uppercase(), "");
                    bubble.state = "running".into();
                    bubble.detail = "arguments: ".into();
                    bubble.summary = "…".into();
                    bubble.scope = scope.into();
                    self.agent_bubbles.push(bubble);
                    let idx = self.agent_bubbles.len() - 1;
                    self.agent_tool_ids.push((id, idx));
                }
                AgentEvent::ToolCallArgsDelta { id, delta, .. } => {
                    if let Some(idx) = self.find_agent_tool(&id) {
                        let mut d = self.agent_bubbles[idx].detail.to_string();
                        d.push_str(&delta);
                        if self.agent_bubbles[idx].summary == "…" || self.agent_bubbles[idx].state == "running" {
                            let raw = d.strip_prefix("arguments: ").unwrap_or(&d);
                            let raw = truncate_chars(raw.trim(), 70);
                            self.agent_bubbles[idx].summary = raw.into();
                        }
                        self.agent_bubbles[idx].detail = d.into();
                    }
                }
                AgentEvent::ToolCallReady { id, call_id, name, arguments, scope } => {
                    let idx = self.find_agent_tool(&id).or_else(|| {
                        let mut bubble = Self::agent_bubble("tool", &name.to_ascii_uppercase(), "");
                        bubble.state = "running".into();
                        bubble.scope = scope.into();
                        self.agent_bubbles.push(bubble);
                        Some(self.agent_bubbles.len() - 1)
                    });
                    if let Some(idx) = idx {
                        self.agent_bubbles[idx].title = name.to_ascii_uppercase().into();
                        self.agent_bubbles[idx].summary = tool_summary(&arguments).into();
                        self.agent_bubbles[idx].detail = format!("arguments: {arguments}").into();
                        self.agent_tool_ids.push((call_id, idx));
                    }
                }
                AgentEvent::ToolResult { call_id, name, output, is_error, .. } => {
                    let idx = self.find_agent_tool(&call_id).or_else(|| {
                        self.agent_bubbles
                            .iter()
                            .rposition(|b| b.kind == "tool" && b.state == "running" && (b.title.eq_ignore_ascii_case(&name) || b.title.is_empty()))
                    });
                    if let Some(idx) = idx {
                        let out = truncate_chars(&output, 6000);
                        let mut d = self.agent_bubbles[idx].detail.to_string();
                        if !d.is_empty() {
                            d.push_str("\n→ ");
                        } else {
                            d.push_str("→ ");
                        }
                        d.push_str(&out);
                        self.agent_bubbles[idx].detail = d.into();
                        self.agent_bubbles[idx].state = if is_error { "error".into() } else { "ok".into() };
                    }
                    if name == "task" {
                        for b in self.agent_bubbles.iter_mut() {
                            if b.scope != "" && (b.kind == "thinking" || b.kind == "assistant") && b.state == "streaming" {
                                b.state = "done".into();
                            }
                        }
                    }
                }
                AgentEvent::ApprovalRequest { id, tool, summary, detail, scope } => {
                    self.close_agent_thinking(&scope, "done");
                    let mut b = Self::agent_bubble("approval", &tool, &summary);
                    b.id = id.into();
                    b.detail = detail.into();
                    b.state = "pending".into();
                    b.scope = scope.into();
                    self.agent_bubbles.push(b);
                }
                AgentEvent::Question { id, prompt, options, scope } => {
                    self.close_agent_thinking(&scope, "done");
                    let mut b = Self::agent_bubble("question", "ask_user", &prompt);
                    b.id = id.clone().into();
                    b.detail = options.join(", ").into();
                    b.state = "pending".into();
                    b.scope = scope.into();
                    self.agent_bubbles.push(b);
                    self.agent_pending_question = Some(id);
                    self.agent_question_text = prompt;
                    self.agent_question_options = options.join(", ");
                    self.agent_question_input.clear();
                }
                AgentEvent::TurnDone { text, cancelled } => {
                    let end_state = if cancelled { "cancelled" } else { "done" };
                    let final_idx = self.agent_assistant_idx("");
                    if let Some(idx) = final_idx {
                        if !text.is_empty() {
                            self.agent_bubbles[idx].text = text.into();
                        }
                    }
                    for b in self.agent_bubbles.iter_mut() {
                        if (b.kind == "assistant" || b.kind == "thinking") && b.state == "streaming" {
                            b.state = end_state.into();
                        }
                        if (b.kind == "approval" || b.kind == "question") && b.state == "pending" {
                            b.state = "cancelled".into();
                        }
                    }
                    self.agent_turn_active = false;
                    self.agent_pending_question = None;
                    self.agent_question_text.clear();
                    self.agent_question_options.clear();
                    self.agent_question_input.clear();
                    if let Some(session) = &self.agent_session {
                        if let Some(h) = session.history_json() {
                            self.agent_history_snapshot = Some(h);
                        }
                    }
                    self.agent_timer.stop();
                    for app in self.agent_apps() {
                        app.set_agent_streaming(false);
                        app.set_agent_status(if cancelled { "Stopped" } else { "Ready" }.into());
                    }
                    self.persist_agent_session();
                }
                AgentEvent::Error { message } => {
                    self.agent_error = message.clone();
                    let mut bubble = Self::agent_bubble("error", "", &message);
                    bubble.state = "error".into();
                    self.agent_bubbles.push(bubble);
                }
            }
        }
        if disconnected && self.agent_session.is_some() {
            self.agent_session = None;
            self.agent_timer.stop();
            self.agent_turn_active = false;
            for b in self.agent_bubbles.iter_mut() {
                if (b.kind == "assistant" || b.kind == "thinking") && b.state == "streaming" {
                    b.state = "cancelled".into();
                }
            }
            let message = "The agent worker closed unexpectedly.".to_string();
            self.agent_error = message.clone();
            let mut bubble = Self::agent_bubble("error", "", &message);
            bubble.state = "error".into();
            self.agent_bubbles.push(bubble);
            for app in self.agent_apps() {
                app.set_agent_error(message.clone().into());
                app.set_agent_status("Error".into());
            }
        }
        for app in self.agent_apps() {
            app.set_agent_error(self.agent_error.clone().into());
        }
        self.push_agent_meta_ui();
        self.push_agent_bubbles();
        self.update_agent_controls();
    }

    fn sync_agent_availability(&mut self) {
        if self.agent_target.is_none() {
            return;
        }
        if self.agent_target_running() {
            if self.agent_ready {
                return;
            }
            self.agent_ready = true;
            self.agent_error.clear();
            if self.agent_session.is_none() {
                let _ = self.spawn_agent_session();
            }
            for app in self.agent_apps() {
                app.set_agent_ready(true);
                app.set_agent_unavailable_note("".into());
                app.set_agent_error("".into());
                app.set_agent_status("Ready".into());
            }
            self.update_agent_controls();
            return;
        }
        if !self.agent_ready {
            return;
        }
        self.agent_ready = false;
        self.agent_turn_active = false;
        let had_session = self.agent_session.take().is_some();
        if had_session {
            self.agent_timer.stop();
            for b in self.agent_bubbles.iter_mut() {
                if (b.kind == "assistant" || b.kind == "thinking") && b.state == "streaming" {
                    b.state = "cancelled".into();
                    b.thinking_streaming = false;
                }
                if (b.kind == "approval" || b.kind == "question") && b.state == "pending" {
                    b.state = "cancelled".into();
                }
            }
            self.agent_pending_question = None;
            self.agent_question_text.clear();
            self.agent_question_options.clear();
            self.agent_question_input.clear();
            self.push_agent_meta_ui();
            self.push_agent_bubbles();
            self.persist_agent_session();
        }
        let name = self.agent_target.as_ref().map(|t| t.name.clone()).unwrap_or_default();
        let note = format!(
            "The profile \"{name}\" stopped — agent is disabled. Restart the profile and reopen Agent."
        );
        for app in self.agent_apps() {
            app.set_agent_ready(false);
            app.set_agent_streaming(false);
            app.set_agent_can_send(false);
            app.set_agent_unavailable_note(note.clone().into());
            app.set_agent_status("Profile not running".into());
        }
    }

    fn on_chat_close(&mut self) {
        self.close_chat();
    }

    fn on_chat_sidebar_resized(&mut self, width: f32) {
        let clamped = if width.is_finite() {
            width.clamp(CHAT_SIDEBAR_MIN, CHAT_SIDEBAR_MAX)
        } else {
            CHAT_SIDEBAR_DEFAULT
        };
        for app in self.chat_apps() {
            app.set_chat_sidebar_width(clamped);
        }
    }

    fn on_chat_new(&mut self) {
        if self.chat_target.is_none() {
            return;
        }
        if let Some(stream) = self.chat_stream.take() {
            stream.cancel();
        }
        self.chat_timer.stop();
        self.chat.new_chat();
        self.chat_error.clear();
        self.chat_input.clear();
        self.push_chat_messages();
        for app in self.chat_apps() {
            app.set_chat_input("".into());
            app.set_chat_error("".into());
            app.set_chat_status("Ready".into());
        }
        self.update_chat_controls();
    }

    fn on_chat_input_edited(&mut self, text: String) {
        self.chat_input = text;
        // Mirror to both App globals (the chat window's field already shows it; the main-window
        // mirror stays in sync for tests/refresh).
        for app in self.chat_apps() {
            app.set_chat_input(self.chat_input.clone().into());
        }
        self.update_chat_controls();
    }

    fn on_chat_system_prompt_edited(&mut self, text: String) {
        self.chat.set_system_prompt(text.clone());
        // Mirror the edited text to both App globals (the chat window's field already shows
        // it; the main-window mirror stays in sync for tests/refresh).
        for app in self.chat_apps() {
            app.set_chat_system_prompt(text.clone().into());
        }
    }

    fn on_chat_prompt_search_edited(&mut self, text: String) {
        self.chat_search = text;
        self.refresh_prompt_lists();
    }

    fn on_chat_tag_filter_selected(&mut self, tag: String) {
        self.chat_tag_filter = if tag.trim().is_empty() {
            None
        } else {
            Some(tag.trim().to_string())
        };
        self.refresh_prompt_lists();
    }

    /// Imports a library prompt into the chat: copies its text into the editable system
    /// prompt. The library is never modified and the prompt is not tied to the profile.
    fn on_chat_import_prompt(&mut self, id: String) {
        let Some(prompt) = self
            .workspace
            .as_ref()
            .and_then(|ws| ws.system_prompt(&id))
            .cloned()
        else {
            self.toast("That system prompt no longer exists", true);
            return;
        };
        self.chat.set_system_prompt(prompt.text.clone());
        self.chat_imported_id = Some(prompt.id.clone());
        self.chat_imported_name = prompt.name.clone();
        for app in self.chat_apps() {
            app.set_chat_system_prompt(prompt.text.clone().into());
            app.set_chat_imported_name(prompt.name.clone().into());
        }
        self.refresh_prompt_lists();
    }

    /// Sets the App property backing one sidebar parameter field.
    fn set_chat_param_prop(app: &App<'_>, key: &str, text: String) {
        match key {
            "temperature" => app.set_chat_param_temperature(text.into()),
            "top_p" => app.set_chat_param_top_p(text.into()),
            "top_k" => app.set_chat_param_top_k(text.into()),
            "min_p" => app.set_chat_param_min_p(text.into()),
            "repeat_penalty" => app.set_chat_param_repeat_penalty(text.into()),
            "repetition_penalty" => app.set_chat_param_repetition_penalty(text.into()),
            "thinking_budget" => app.set_chat_param_thinking_budget(text.into()),
            "max_tokens" => app.set_chat_param_max_tokens(text.into()),
            _ => {}
        }
    }

    /// Recomputes cross-field validation specific to runtime thinking controls. A parse error
    /// already stored by `on_chat_param_edited` is not overwritten here.
    fn validate_chat_thinking_params(&mut self) {
        let thinking_supported = self
            .chat_target
            .as_ref()
            .is_some_and(|t| t.supported_params.contains(&"enable_thinking"));
        let mut message: Option<String> = None;
        if thinking_supported && self.chat.params.enable_thinking != Some(false) {
            if let (Some(budget), Some(max_tokens)) = (
                self.chat.params.thinking_budget,
                self.chat.params.max_tokens,
            ) && budget >= max_tokens
            {
                message = Some(format!(
                    "Thinking budget ({budget}) must be smaller than Max tokens ({max_tokens}) so the final answer has room to generate."
                ));
            }
        }
        if let Some(message) = message {
            self.chat_params_invalid = true;
            self.chat_params_error = message;
        } else {
            self.chat_params_invalid = false;
            self.chat_params_error.clear();
        }
        let error = if self.chat_params_invalid {
            self.chat_params_error.clone()
        } else {
            String::new()
        };
        for app in self.chat_apps() {
            app.set_chat_params_error(error.clone().into());
        }
    }

    fn on_chat_thinking_toggled(&mut self, enabled: bool) {
        let supported = self
            .chat_target
            .as_ref()
            .is_some_and(|t| t.supported_params.contains(&"enable_thinking"));
        if !supported {
            return;
        }
        self.chat.params.set_enable_thinking(enabled);
        for app in self.chat_apps() {
            app.set_chat_param_enable_thinking(enabled);
        }
        self.validate_chat_thinking_params();
        self.update_chat_controls();
    }

    fn on_chat_param_edited(&mut self, key: String, text: String) {
        let supported = self
            .chat_target
            .as_ref()
            .is_some_and(|t| t.supported_params.contains(&key.as_str()));
        if !supported {
            let message = format!(
                "{}: not supported by this runtime.",
                chat::param_label(&key)
            );
            self.chat_params_invalid = true;
            self.chat_params_error = message.clone();
            for app in self.chat_apps() {
                app.set_chat_params_error(message.clone().into());
            }
            self.update_chat_controls();
            return;
        }
        match self.chat.params.set_from_text(&key, &text) {
            Ok(()) => {
                for app in self.chat_apps() {
                    // Keep the raw text as typed; the main-window mirror needs the update.
                    Self::set_chat_param_prop(&app, &key, text.clone());
                }
                self.validate_chat_thinking_params();
            }
            Err(message) => {
                self.chat_params_invalid = true;
                let text = format!("{}: {message}.", chat::param_label(&key));
                self.chat_params_error = text.clone();
                for app in self.chat_apps() {
                    app.set_chat_params_error(text.clone().into());
                }
            }
        }
        self.update_chat_controls();
    }

    fn on_chat_reset_defaults(&mut self) {
        if self.chat_target.is_none() {
            return;
        }
        self.chat.params = self.chat_defaults.clone();
        self.chat_params_invalid = false;
        self.chat_params_error.clear();
        self.push_chat_params_ui();
        self.validate_chat_thinking_params();
        self.update_chat_controls();
    }

    fn on_chat_send(&mut self) {
        let Some(target) = self.chat_target.clone() else { return };
        if self.chat.is_streaming() || self.chat_stream.is_some() {
            return;
        }
        let running = self.chat_target_running();
        if !running {
            self.chat_ready = false;
            let message = "The profile is no longer running — chat is disabled. Restart the profile and reopen Chat to continue.".to_string();
            self.chat_error = message.clone();
            for app in self.chat_apps() {
                app.set_chat_error(message.clone().into());
                app.set_chat_unavailable_note(
                    "Profile not running — input and Send are disabled.".into(),
                );
            }
            self.update_chat_controls();
            return;
        }
        if self.chat_params_invalid {
            self.chat_error = "Fix the invalid parameter values before sending.".to_string();
            let message = self.chat_error.clone();
            for app in self.chat_apps() {
                app.set_chat_error(message.clone().into());
            }
            return;
        }
        let text = self.chat_input.clone();
        // Builds system prompt + history + new user message and pushes the user bubble and
        // the streaming assistant placeholder.
        let messages = match self.chat.begin_turn(&text) {
            Ok(messages) => messages,
            Err(message) => {
                self.toast(message, true);
                return;
            }
        };
        let Some((host, port)) = self.current_chat_address() else {
            let message = "The profile address is unknown.".to_string();
            self.chat.fail_turn(&message);
            self.chat_error = message.clone();
            self.push_chat_messages();
            for app in self.chat_apps() {
                app.set_chat_error(message.clone().into());
            }
            self.update_chat_controls();
            return;
        };
        let request = ChatRequest {
            host,
            port,
            alias: target.alias.clone(),
            messages,
            params: self.chat.params.clone(),
            supported_params: target.supported_params.clone(),
        };
        self.chat_stream = Some(ChatStream::spawn(request));
        self.chat_input.clear();
        self.chat_error.clear();
        self.chat_ready = true;
        for app in self.chat_apps() {
            app.set_chat_input("".into());
            app.set_chat_error("".into());
            app.set_chat_unavailable_note("".into());
            app.set_chat_status("Generating…".into());
        }
        self.push_chat_messages();
        self.start_chat_timer();
        self.update_chat_controls();
    }

    fn on_chat_stop(&mut self) {
        if let Some(stream) = &self.chat_stream {
            stream.cancel();
        }
        if self.chat.is_streaming() {
            for app in self.chat_apps() {
                app.set_chat_status("Stopping…".into());
            }
        }
    }

    /// Drains stream events (invoked by the 40 ms chat timer while a response streams).
    fn on_chat_tick(&mut self) {
        let Some(stream) = self.chat_stream.as_ref() else {
            self.chat_timer.stop();
            return;
        };
        let mut events = Vec::new();
        let mut disconnected = false;
        loop {
            match stream.try_recv() {
                Ok(event) => events.push(event),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }
        for event in events {
            if self.chat_stream.is_none() {
                break;
            }
            match event {
                ChatEvent::Delta { text } => {
                    if self.chat.is_streaming() {
                        self.chat.push_delta(&text);
                        self.update_last_chat_bubble();
                    }
                }
                ChatEvent::ThinkingDelta { text } => {
                    if self.chat.is_streaming() {
                        self.chat.push_thinking(&text);
                        self.update_last_chat_bubble();
                    }
                }
                ChatEvent::Done { stats } => {
                    let cancelled = stats.cancelled;
                    if self.chat.is_streaming() {
                        self.chat.finish_turn(stats);
                    }
                    self.chat_stream = None;
                    self.chat_timer.stop();
                    self.update_last_chat_bubble();
                    for app in self.chat_apps() {
                        app.set_chat_status(if cancelled { "Stopped" } else { "Ready" }.into());
                    }
                    self.update_chat_controls();
                }
                ChatEvent::Error { message } => {
                    if self.chat.is_streaming() {
                        self.chat.fail_turn(&message);
                    }
                    self.chat_stream = None;
                    self.chat_timer.stop();
                    self.chat_error = message.clone();
                    self.push_chat_messages();
                    for app in self.chat_apps() {
                        app.set_chat_error(message.clone().into());
                        app.set_chat_status("Ready".into());
                    }
                    self.update_chat_controls();
                }
            }
        }
        if disconnected && self.chat_stream.is_some() {
            self.chat_stream = None;
            self.chat_timer.stop();
            let message = "The connection to the server closed unexpectedly.".to_string();
            if self.chat.is_streaming() {
                self.chat.fail_turn(&message);
            }
            self.chat_error = message.clone();
            self.push_chat_messages();
            for app in self.chat_apps() {
                app.set_chat_error(message.clone().into());
                app.set_chat_status("Ready".into());
            }
            self.update_chat_controls();
        }
    }

    /// Keeps the chat window in sync with the attached profile: when the profile stops, any
    /// streaming response is cancelled, the input is disabled and a non-fatal notice is shown.
    fn sync_chat_availability(&mut self) {
        if self.chat_target.is_none() {
            return;
        }
        if self.chat_target_running() {
            if self.chat_ready {
                return;
            }
            // The profile runs again (e.g. restarted with the same id): re-enable the chat.
            self.chat_ready = true;
            let clear_stopped = self.chat_error.starts_with("The profile \"")
                && self.chat_error.contains("stopped");
            if clear_stopped {
                self.chat_error.clear();
            }
            for app in self.chat_apps() {
                app.set_chat_ready(true);
                app.set_chat_unavailable_note("".into());
                if clear_stopped {
                    app.set_chat_error("".into());
                }
                app.set_chat_status("Ready".into());
            }
            self.update_chat_controls();
            return;
        }
        if !self.chat_ready && self.chat_error.contains("stopped") {
            return; // already marked unavailable
        }
        self.chat_ready = false;
        let had_stream = self.chat_stream.is_some();
        if let Some(stream) = self.chat_stream.take() {
            stream.cancel();
        }
        if had_stream {
            self.chat_timer.stop();
            if self.chat.is_streaming() {
                let mut stats = ResponseStats::cancelled();
                stats.finish_reason = Some("interrupted".into());
                self.chat.finish_turn(stats);
            }
        }
        let name = self
            .chat_target
            .as_ref()
            .map(|t| t.name.clone())
            .unwrap_or_default();
        let message = if had_stream {
            format!(
                "The profile \"{name}\" stopped while generating — the response was interrupted and chat is now disabled. Restart the profile and reopen Chat."
            )
        } else {
            format!(
                "The profile \"{name}\" stopped — chat is disabled. Restart the profile and reopen Chat."
            )
        };
        self.chat_error = message.clone();
        self.push_chat_messages();
        for app in self.chat_apps() {
            app.set_chat_error(message.clone().into());
            app.set_chat_unavailable_note("Profile not running — input and Send are disabled.".into());
            app.set_chat_status("Profile stopped".into());
        }
        self.update_chat_controls();
    }

    // -----------------------------------------------------------------------------------
    // Confirm dialog
    // -----------------------------------------------------------------------------------

    fn show_confirm(&mut self, action: ConfirmAction, title: &str, message: &str, label: &str, danger: bool) {
        self.confirm = Some(action);
        let app = self.ui.global::<App>();
        app.set_confirm_title(title.into());
        app.set_confirm_message(message.into());
        app.set_confirm_label(label.into());
        app.set_confirm_danger(danger);
        app.set_confirm_open(true);
    }

    fn close_confirm(&mut self) {
        self.confirm = None;
        self.ui.global::<App>().set_confirm_open(false);
    }

    fn on_confirm_cancelled(&mut self) {
        self.close_confirm();
    }

    fn on_confirm_accepted(&mut self) {
        let Some(action) = self.confirm.take() else {
            self.ui.global::<App>().set_confirm_open(false);
            return;
        };
        self.ui.global::<App>().set_confirm_open(false);
        match action {
            ConfirmAction::DiscardDraft { then } => {
                // The draft is discarded without saving; execute the pending transition.
                match then {
                    DraftTransition::SelectProfile(id) => self.open_profile_by_id(&id),
                    DraftTransition::SelectTemp(id) => self.open_temp_by_id(&id),
                    DraftTransition::NewProfile => self.start_new_draft(),
                }
            }
            ConfirmAction::DeleteProfile { id, .. } => self.delete_profile_confirmed(&id),
            ConfirmAction::DeleteBackend { id, .. } => self.delete_backend_confirmed(&id),
            ConfirmAction::DeletePrompt { id } => self.delete_prompt_confirmed(&id),
            ConfirmAction::ChangeWorkspace { path } => self.switch_workspace(&path),
        }
    }

    fn delete_profile_confirmed(&mut self, id: &str) {
        let Some(ws) = self.workspace.clone() else { return };
        // A deleted profile must not leave an untracked process behind: stop it gracefully.
        // The supervisor keeps supervising it until it has exited. An `error` entry (no live
        // process) is simply cleared so nothing lingers under the deleted id.
        let state = self.supervisor.state(id);
        if state.is_active() || state == ProcessState::Error {
            self.supervisor.stop(id);
        }
        if self.pending_conflict.as_ref().is_some_and(|p| p.profile_id == id) {
            self.pending_conflict = None;
            self.ui.global::<App>().set_port_conflict_open(false);
        }
        match store::delete_profile(&ws.root, id) {
            Ok(()) => {
                if self.draft.as_ref().and_then(|d| d.id.as_deref()) == Some(id) {
                    self.close_editor();
                }
                self.reload_from_disk(false);
                self.toast("Profile deleted", false);
            }
            Err(e) => {
                let app = self.ui.global::<App>();
                app.set_error_save(format!("Could not delete profile: {e}").into());
                drop(app);
                self.toast("Deleting the profile failed", true);
            }
        }
    }

    fn delete_backend_confirmed(&mut self, id: &str) {
        let Some(ws) = self.workspace.clone() else { return };
        // Profiles referencing the backend disappear from the workspace: stop their processes.
        for profile in ws.profiles.iter().filter(|p| p.backend == id) {
            let state = self.supervisor.state(&profile.id);
            if state.is_active() || state == ProcessState::Error {
                self.supervisor.stop(&profile.id);
            }
        }
        match store::delete_backend(&ws.root, id) {
            Ok(()) => {
                self.reload_from_disk(false);
                self.toast("Local Backend deleted", false);
            }
            Err(e) => {
                let app = self.ui.global::<App>();
                app.set_settings_error(format!("Could not delete Local Backend: {e}").into());
                drop(app);
                self.toast("Deleting the Local Backend failed", true);
            }
        }
    }
}

/// Runs a blocking native file/folder dialog **without holding the controller borrow**.
///
/// Native dialogs on macOS spin a nested event loop: Slint callbacks (the 500 ms runtime
/// timer, watcher refreshes, etc.) can fire while the dialog is open. Holding the
/// `RefCell` borrow across `pick_file`/`pick_folder` made those callbacks panic with
/// "RefCell already borrowed" and abort the app. Prepare with a short shared borrow, drop
/// it for the dialog, then re-borrow to apply the result.
fn run_native_dialog<C, T>(
    cell: &Rc<RefCell<C>>,
    prepare: impl FnOnce(&C) -> Option<T>,
    pick: impl FnOnce(T) -> Option<PathBuf>,
    apply: impl FnOnce(&mut C, Option<PathBuf>),
) {
    let request = {
        let guard = cell.borrow();
        prepare(&guard)
    };
    let Some(request) = request else { return };
    let picked = pick(request);
    let mut guard = cell.borrow_mut();
    apply(&mut guard, picked);
}

/// Registers every Slint callback on the main window's `Actions` global with the controller.
fn register_callbacks(ctl: &Rc<RefCell<Controller>>) {
    let controller = ctl.borrow();
    let actions = controller.ui.global::<Actions>();
    register_callbacks_on(ctl, &actions);
}

/// Registers the callbacks on one `Actions` global (the main window's, or the chat window's
/// own global — Slint globals are per top-level window).
fn register_callbacks_on(ctl: &Rc<RefCell<Controller>>, actions: &Actions) {
    macro_rules! simple {
        ($on:ident, $method:ident) => {{
            let c = Rc::clone(ctl);
            actions.$on(move || {
                c.borrow_mut().$method();
            });
        }};
    }
    macro_rules! with_str {
        ($on:ident, $method:ident) => {{
            let c = Rc::clone(ctl);
            actions.$on(move |text: SharedString| {
                c.borrow_mut().$method(text.to_string());
            });
        }};
    }
    macro_rules! with_index {
        ($on:ident, $method:ident) => {{
            let c = Rc::clone(ctl);
            actions.$on(move |index: i32| {
                c.borrow_mut().$method(index);
            });
        }};
    }

    // External (watcher) and periodic runtime timer
    simple!(on_external_refresh, on_external_refresh);
    simple!(on_runtime_tick, on_runtime_tick);

    // Chooser
    simple!(on_quit_app, on_quit_app);
    {
        let c = Rc::clone(ctl);
        actions.on_browse_workspace(move || {
            run_native_dialog(
                &c,
                |ctl| Some(ctl.browse_workspace_start()),
                |start| {
                    rfd::FileDialog::new()
                        .set_title("Choose workspace folder")
                        .set_directory(&start)
                        .pick_folder()
                },
                |ctl, picked| ctl.apply_browse_workspace(picked),
            );
        });
    }
    with_str!(on_chooser_path_edited, on_chooser_path_edited);
    simple!(on_chooser_path_accepted, on_confirm_workspace);
    simple!(on_confirm_workspace, on_confirm_workspace);

    // Top bar
    simple!(on_refresh_requested, on_refresh_requested);
    simple!(on_open_settings, on_open_settings);
    simple!(on_close_settings, on_close_settings);
    simple!(on_dismiss_issues, on_dismiss_issues);

    // Sidebar
    with_str!(on_profile_selected, on_profile_selected);
    simple!(on_new_profile_requested, on_new_profile_requested);

    // Editor fields
    with_str!(on_name_edited, on_name_edited);
    with_index!(on_backend_selected, on_backend_selected);
    with_str!(on_model_edited, on_model_edited);
    {
        let c = Rc::clone(ctl);
        actions.on_browse_model(move || {
            run_native_dialog(
                &c,
                |ctl| {
                    let kind = match &ctl.workspace {
                        Some(ws) => model_source_kind_for_schema(
                            ctl.draft.as_ref().and_then(|d| d.backend_id.as_deref()),
                            ws,
                            &ctl.registry,
                        ),
                        None => ModelSourceKind::GgufFile,
                    };
                    ctl.browse_model_start().map(|start| (start, kind))
                },
                |(start, kind)| match kind {
                    ModelSourceKind::FermionModel => rfd::FileDialog::new()
                        .set_title("Choose a local Fermion model file")
                        .set_directory(&start)
                        .pick_file(),
                    ModelSourceKind::MlxSnapshot => rfd::FileDialog::new()
                        .set_title("Choose an MLX model snapshot folder")
                        .set_directory(&start)
                        .pick_folder(),
                    ModelSourceKind::GgufFile => rfd::FileDialog::new()
                        .set_title("Choose a GGUF model")
                        .add_filter("GGUF model", &["gguf", "GGUF"])
                        .set_directory(&start)
                        .pick_file(),
                },
                |ctl, picked| ctl.apply_browse_model(picked),
            );
        });
    }
    with_index!(on_model_quick_selected, on_model_quick_selected);
    with_str!(on_host_edited, on_host_edited);
    with_str!(on_port_edited, on_port_edited);
    {
        let c = Rc::clone(ctl);
        actions.on_option_text_edited(move |row: i32, text: SharedString| {
            c.borrow_mut().on_option_text_edited(row, text.to_string());
        });
    }
    {
        let c = Rc::clone(ctl);
        actions.on_option_bool_toggled(move |row: i32, value: bool| {
            c.borrow_mut().on_option_bool_toggled(row, value);
        });
    }
    {
        let c = Rc::clone(ctl);
        actions.on_option_enum_selected(move |row: i32, value: i32| {
            c.borrow_mut().on_option_enum_selected(row, value);
        });
    }
    {
        let c = Rc::clone(ctl);
        actions.on_option_preset_selected(move |row: i32, value: SharedString| {
            c.borrow_mut().on_option_preset_selected(row, value.to_string());
        });
    }
    with_index!(on_option_reset, on_option_reset);
    {
        let c = Rc::clone(ctl);
        actions.on_extra_arg_edited(move |index: i32, text: SharedString| {
            c.borrow_mut().on_extra_arg_edited(index, text.to_string());
        });
    }
    simple!(on_extra_arg_added, on_extra_arg_added);
    with_index!(on_extra_arg_removed, on_extra_arg_removed);
    {
        let c = Rc::clone(ctl);
        actions.on_extra_arg_moved(move |index: i32, delta: i32| {
            c.borrow_mut().on_extra_arg_moved(index, delta);
        });
    }
    simple!(on_save_profile, on_save_profile);
    simple!(on_duplicate_profile, on_duplicate_profile);
    simple!(on_delete_profile, on_delete_profile);
    simple!(on_revert_profile, on_revert_profile);
    simple!(on_copy_command, on_copy_command);

    // Process execution (D2)
    simple!(on_start_profile, on_start_profile);
    simple!(on_stop_profile, on_stop_profile);
    simple!(on_restart_profile, on_restart_profile);
    simple!(on_port_conflict_confirmed, on_port_conflict_confirmed);
    simple!(on_port_conflict_cancelled, on_port_conflict_cancelled);

    // Temporary profiles (D3)
    simple!(on_stop_temp_profile, on_stop_temp_profile);
    simple!(on_register_temp_profile, on_register_temp_profile);

    // Settings
    {
        let c = Rc::clone(ctl);
        actions.on_change_workspace(move || {
            run_native_dialog(
                &c,
                |ctl| ctl.change_workspace_start(),
                |start| {
                    rfd::FileDialog::new()
                        .set_title("Choose workspace folder")
                        .set_directory(&start)
                        .pick_folder()
                },
                |ctl, picked| ctl.apply_change_workspace(picked),
            );
        });
    }
    simple!(on_open_add_backend, on_open_add_backend);
    with_str!(on_edit_backend, on_edit_backend);
    with_str!(on_delete_backend, on_delete_backend);
    {
        let c = Rc::clone(ctl);
        actions.on_add_model_dir(move || {
            run_native_dialog(
                &c,
                |ctl| ctl.add_model_dir_start(),
                |start| {
                    rfd::FileDialog::new()
                        .set_title("Add model directory")
                        .set_directory(&start)
                        .pick_folder()
                },
                |ctl, picked| ctl.apply_add_model_dir(picked),
            );
        });
    }
    with_index!(on_remove_model_dir, on_remove_model_dir);
    {
        let c = Rc::clone(ctl);
        actions.on_toggle_watcher(move |enabled: bool| {
            c.borrow_mut().on_toggle_watcher(enabled);
        });
    }

    // Backend editor
    with_str!(on_backend_name_edited, on_backend_name_edited);
    with_index!(on_adapter_selected, on_adapter_selected);
    with_str!(on_backend_dir_edited, on_backend_dir_edited);
    {
        let c = Rc::clone(ctl);
        actions.on_browse_backend_dir(move || {
            run_native_dialog(
                &c,
                |ctl| ctl.browse_backend_dir_start(),
                |start| {
                    rfd::FileDialog::new()
                        .set_title("Choose Local Backend directory")
                        .set_directory(&start)
                        .pick_folder()
                },
                |ctl, picked| ctl.apply_browse_backend_dir(picked),
            );
        });
    }
    simple!(on_save_backend, on_save_backend);
    simple!(on_cancel_backend_editor, on_cancel_backend_editor);

    // System prompt library (D4)
    with_str!(on_prompt_search_edited, on_prompt_search_edited);
    with_str!(on_prompt_tag_filter_selected, on_prompt_tag_filter_selected);
    simple!(on_open_add_prompt, on_open_add_prompt);
    with_str!(on_edit_prompt, on_edit_prompt);
    with_str!(on_delete_prompt, on_delete_prompt);
    with_str!(on_prompt_name_edited, on_prompt_name_edited);
    with_str!(on_prompt_tags_edited, on_prompt_tags_edited);
    with_str!(on_prompt_text_edited, on_prompt_text_edited);
    simple!(on_save_prompt, on_save_prompt);
    simple!(on_cancel_prompt_editor, on_cancel_prompt_editor);

    // Chat (D4)
    simple!(on_open_chat, on_open_chat);
    simple!(on_open_temp_chat, on_open_temp_chat);
    simple!(on_chat_close, on_chat_close);
    simple!(on_chat_new, on_chat_new);
    simple!(on_chat_send, on_chat_send);
    simple!(on_chat_stop, on_chat_stop);
    with_str!(on_chat_input_edited, on_chat_input_edited);
    with_str!(on_chat_system_prompt_edited, on_chat_system_prompt_edited);
    with_str!(on_chat_prompt_search_edited, on_chat_prompt_search_edited);
    with_str!(on_chat_tag_filter_selected, on_chat_tag_filter_selected);
    with_str!(on_chat_import_prompt, on_chat_import_prompt);
    {
        let c = Rc::clone(ctl);
        actions.on_chat_param_edited(move |key: SharedString, text: SharedString| {
            c.borrow_mut().on_chat_param_edited(key.to_string(), text.to_string());
        });
    }
    {
        let c = Rc::clone(ctl);
        actions.on_chat_thinking_toggled(move |enabled: bool| {
            c.borrow_mut().on_chat_thinking_toggled(enabled);
        });
    }
    simple!(on_chat_reset_defaults, on_chat_reset_defaults);
    {
        let c = Rc::clone(ctl);
        actions.on_chat_sidebar_resized(move |width: f32| {
            c.borrow_mut().on_chat_sidebar_resized(width);
        });
    }
    simple!(on_chat_tick, on_chat_tick);

    // Agent (D5)
    simple!(on_open_agent, on_open_agent);
    simple!(on_agent_close, on_agent_close);
    simple!(on_agent_new, on_agent_new);
    simple!(on_agent_send, on_agent_send);
    simple!(on_agent_stop, on_agent_stop);
    with_str!(on_agent_input_edited, on_agent_input_edited);
    simple!(on_agent_tick, on_agent_tick);
    {
        let c = Rc::clone(ctl);
        actions.on_agent_approval(move |id: SharedString, decision: SharedString| {
            c.borrow_mut().on_agent_approval(id.to_string(), decision.to_string());
        });
    }
    simple!(on_agent_answer_question, on_agent_answer_question);
    with_str!(on_agent_question_input_edited, on_agent_question_input_edited);
    {
        let c = Rc::clone(ctl);
        actions.on_agent_terminal_toggled(move |enabled: bool| {
            c.borrow_mut().on_agent_terminal_toggled(enabled);
        });
    }
    simple!(on_agent_approval_cycle, on_agent_approval_cycle);
    with_str!(on_agent_session_selected, on_agent_session_selected);
    with_str!(on_agent_session_title_edited, on_agent_session_title_edited);
    simple!(on_agent_session_rename, on_agent_session_rename);
    simple!(on_agent_session_delete, on_agent_session_delete);

    // Confirm dialog
    simple!(on_confirm_accepted, on_confirm_accepted);
    simple!(on_confirm_cancelled, on_confirm_cancelled);
}

impl Controller {
    fn on_quit_app(&mut self) {
        let _ = slint::quit_event_loop();
    }
}

fn tool_summary(arguments: &str) -> String {
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(arguments) {
        for key in ["path", "command", "question", "pattern", "url"] {
            if let Some(s) = v.get(key).and_then(|x| x.as_str()).filter(|s| !s.trim().is_empty()) {
                return truncate_chars(s.trim(), 90);
            }
        }
        if v.get("prompt").is_some() {
            let preset = v.get("preset").and_then(|x| x.as_str()).unwrap_or("worker");
            let prompt = v.get("prompt").and_then(|x| x.as_str()).unwrap_or("");
            return truncate_chars(&format!("[{preset}] {prompt}"), 90);
        }
    }
    truncate_chars(arguments.trim(), 90)
}

fn format_date(secs: u64) -> String {
    if secs == 0 {
        return "—".to_string();
    }
    let days = (secs / 86_400) as i64;
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}")
}

fn truncate_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        text.to_string()
    } else {
        let mut out: String = text.chars().take(max).collect();
        out.push_str("\n[output truncated]");
        out
    }
}

#[cfg(test)]
mod dialog_tests {
    use super::run_native_dialog;
    use std::cell::RefCell;
    use std::path::PathBuf;
    use std::rc::Rc;

    /// The native dialog spins a nested event loop; a callback (e.g. the runtime timer) can
    /// borrow the controller while the dialog is open. That borrow must succeed — before
    /// this fix the controller was still mutably borrowed and the second borrow panicked
    /// with "RefCell already borrowed".
    #[test]
    fn controller_is_not_borrowed_while_native_dialog_is_open() {
        #[derive(Default)]
        struct State {
            start: String,
            picked: Option<String>,
        }
        let cell = Rc::new(RefCell::new(State {
            start: "/tmp".into(),
            picked: None,
        }));

        // Simulate the timer callback firing during the nested event loop.
        let timer_cell = Rc::clone(&cell);
        let mut timer_fired = false;
        run_native_dialog(
            &cell,
            |state| Some(state.start.clone()),
            |start| {
                assert_eq!(start, "/tmp");
                // This is what `on_runtime_tick` / `on_external_refresh` do while the
                // dialog is open: a full mutable borrow of the controller.
                timer_cell.borrow_mut().start.push_str("-tick");
                timer_fired = true;
                Some(PathBuf::from("/tmp/model.gguf"))
            },
            |state, picked| {
                state.picked = picked.map(|p| p.to_string_lossy().into_owned());
            },
        );
        assert!(timer_fired);
        let state = cell.borrow();
        assert_eq!(state.start, "/tmp-tick");
        assert_eq!(state.picked.as_deref(), Some("/tmp/model.gguf"));
    }
}
