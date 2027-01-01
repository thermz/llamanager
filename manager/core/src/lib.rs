//! # llamanager-core
//!
//! UI-independent core library of **llamanager** (SPEC §4.1). It has no dependency on
//! Slint and is reusable from a future CLI or daemon.
//!
//! Modules:
//! * [`adapter`] – compiled-in adapters (llama.cpp v1.1.1-dev), option schema, executable
//!   resolution, profile validation, deterministic command building and lifecycle hooks;
//! * [`bootstrap`] – OS config directory + workspace choice persistence;
//! * [`store`] – workspace layout, JSON loading/validation, atomic CRUD;
//! * [`watcher`] – debounced native filesystem watcher;
//! * [`models_scan`] – `.gguf` quick list scanning;
//! * [`process`] – detached process supervisor (state machine, health polling, stop/restart,
//!   adoption of externally started processes);
//! * [`discovery`] – OS process enumeration, canonical LaunchSpec matching, adoption,
//!   temporary profiles and IP/port conflicts;
//! * [`port`] – host/port normalization, occupied-port checks and free-port proposals;
//! * [`http`] – minimal blocking HTTP status probe for local health endpoints;
//! * [`chat`] – OpenAI-compatible streaming chat client (request builder, SSE parser, decode
//!   speed, cancellation, in-memory conversation state);
//! * [`model`], [`slug`](slug), [`validation`], [`atomic`] – data model and helpers.

pub mod adapter;
pub mod agent_store;
pub mod atomic;
pub mod bootstrap;
pub mod chat;
pub mod discovery;
pub mod http;
pub mod metrics;
pub mod model;
pub mod models_scan;
pub mod port;
pub mod process;
pub mod slug;
pub mod store;
pub mod validation;
pub mod watcher;

pub use adapter::{
    Adapter, AdapterRegistry, FermionAdapter, LaunchSpec, Lifecycle, LlamaCppAdapter,
    MlxVlmAdapter, ReadinessProbe,
};
pub use bootstrap::{default_workspace_proposal, load_bootstrap, save_bootstrap};
pub use discovery::{
    discover_backend_processes, DiscoveryContext, DiscoveryEngine, DiscoveredProcess, PortConflicts,
    ProcessInfo, TemporaryProfile,
};
pub use chat::{
    ApiMessage, CancelHandle, ChatError, ChatEvent, ChatMessage, ChatParams, ChatRequest,
    ChatStream, Conversation, ResponseStats, SpeedSource, SpeedTracker,
};
pub use model::{LocalBackend, Profile, SystemPrompt, WorkspaceSettings, SCHEMA_VERSION};
pub use process::{
    AdoptError, AdoptRequest, format_uptime, ProcessState, ProcessStatus, StartError, StartRequest,
    StopOutcome, Supervisor,
};
pub use store::{
    ConfigIssue, LoadedWorkspace, SaveError, WorkspaceError, filter_system_prompts,
};
pub use validation::{Severity, ValidationIssue};
pub use watcher::WorkspaceWatcher;
