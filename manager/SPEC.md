# SPEC — llamanager

> Functional and technical specification for the **llamanager** desktop application.
> Date: 2026-12-21. Status: approved.

## 1. Purpose

**llamanager** is a local desktop application that makes it easy to view, compose, and
govern the launch of language models running on the user's machine.

In v1 the reference backend is **llama.cpp**, but the architecture is designed to be
backend-agnostic: support for vLLM (or other runtimes) is added through compiled adapters,
without rewriting the core or the data model.

Guiding principles, in order of priority:

1. **Local only**: no remote instances, no telemetry, no network dependencies other than
   calls to the configured local backends.
2. **Low RAM usage** before visual richness.
3. **Declarative, agent-friendly configuration**: every entity is a readable JSON file
   that an agent can write; the app loads these files dynamically.
4. **Resilience**: model processes are independent from the UI lifecycle; at startup the
   app finds those already running.
5. **Backend decoupling**: the core only knows profiles, processes, probes and abstract
   capabilities; knowledge of llama.cpp (or vLLM) lives in the adapters.
6. **Cross-platform**: macOS, Windows and Linux; initial development and validation on
   macOS.

## 2. Non-goals (v1)

- Model file download and management (still possible with external scripts).
- Instances on other machines / multi-user / authentication.
- Multi-model router or gateway (llama.cpp router mode is not used).
- Process log viewer and log capture (deferred to a later iteration; possible evolution:
  daily-rotated logs, toggleable per profile at runtime).
- Advanced metrics charts or tok/s indicators in the main window.
- Tray icon, autostart, auto-update.
- Automatic import of the existing bash `model.conf` files from the lab (at most a one-off
  migration script, outside the app).
- Dynamic plugins or user-defined command templates.
- Export of system prompts or persistence of chat conversations.

## 3. Glossary

| Term | Meaning |
|---|---|
| **Workspace** | Configurable root folder containing `backends/`, `profiles/`, `system-prompts/` and `settings.json`. |
| **Local Backend** | A configured local instance of an execution engine (e.g. llama.cpp in a specific directory). Identified by an `id`; it has an adapter and a directory. |
| **Adapter** | Compiled, self-contained implementation coupled to an engine and one of its versions (e.g. `llama.cpp (v1.234)`). It knows how to build/parse arguments, resolve the executable, run probes, and stop the process. |
| **LLM Runtime Profile (LLM RP / Profile)** | Execution configuration linked to a Local Backend: model source, host, port, typed options, extra args. Saved as a JSON file under `profiles/`. |
| **Temporary profile** | Unsaved profile generated from a running process that cannot be matched to an existing profile. |
| **Canonical LaunchSpec** | Normalized representation of the launch command produced by the adapter (used to compare a profile with a process). |
| **Fingerprint** | Canonical identity of an execution = full canonical LaunchSpec. |
| **System Prompt** | Reusable system text, saved under `system-prompts/` with a name and tags, independent from profiles. |

## 4. Architecture

### 4.1 Technology stack

- **Language/core**: Rust (current stable edition).
- **UI**: [Slint](https://slint.dev/) (Rust bindings), native binary, no webview.
- **Targets**: macOS, Windows, Linux. Cross-platform design and dependencies from day
  one; validation and daily use first on macOS, then Windows and Linux.
- **Project structure**: two main crates (or modules) inside `llamanager/manager/`:
  - `core`: UI-independent library (workspace, config store, adapter registry, process
    supervisor, process discovery, probes, chat client). Reusable from a future CLI or
    daemon.
  - `ui`: Slint application built on `core`.
- **No Electron, no Tauri**: RAM too high (Tauri on Linux ~336–340 MiB PSS at an empty
  window and 600+ MiB under load).
- **Theme**: clean modern dark theme, no heavy effects; UI in English; app name
  `llamanager`.

### 4.2 Execution model

- **One child process per started profile**. The manager builds the command through the
  adapter of the linked Local Backend and launches the child directly.
- **No llama.cpp router**: no dependency on router mode; every process is directly
  supervised by the manager (PID, port, health, stop).
- **One running instance per profile in v1**: for a second instance, duplicate the profile
  with another port.
- **Detached processes**: children are created so that they survive when the app exits
  (Unix: dedicated session/process group; Windows: detached process, no kill-on-close job).
  When the app closes, **no process is terminated**.
- **Explicit stop only**: `Stop` / `Restart` / closing the chat do not stop processes; only
  the user's stop action (or a process failure) terminates them.
- **No log capture in v1**: child stdout/stderr are neither displayed nor captured by the
  app (they can be managed by llama.cpp through its own arguments, e.g. `--log-file`, in
  `extra_args`/options). The core uses null stdio so it does not hold handles open.

### 4.3 Adapter interface (backend)

Adapters are **compiled into the binary**, self-contained and coupled to an engine + a
version. They are registered in an internal registry; the UI shows them in a dropdown
(e.g. `llama.cpp (v1.234)`). In the future the adapter may be inferred automatically from
the executable, but in v1 manual selection is sufficient.

Each adapter exposes to the core:

| Responsibility | Detail |
|---|---|
| **Identity** | stable `adapter_id` (e.g. `llama.cpp@v1.234`), human-readable label `engine (version)`. |
| **Executable resolution** | Given the Local Backend (directory), locate and validate the engine executable. For llama.cpp: `llama-server` / `llama-server.exe`. |
| **Option schema** | Declarative list of common options (key, CLI flag, type, default, description, group, constraints). The UI generates the form; profile JSON uses the same keys. |
| **Profile validation** | Checks option types/constraints, consistency with the Local Backend, and presence of the model. |
| **Command build** | From Local Backend + Profile, produces the complete, deterministic `argv`. |
| **Command parse** | From a process `argv` (and executable identity), reconstructs the canonical LaunchSpec. |
| **Fingerprint / matching** | Compares normalized canonical LaunchSpecs (see §4.5). |
| **Lifecycle probe** | Readiness/health strategy (endpoint, ports, expected state), startup timeout, stop strategy (graceful + timeout + forced). |
| **Metrics** | Optional reading of metrics from the backend (for chat/indicators; in v1 only what is needed for chat speed). |
| **Capabilities** | Abstract flags: supports OpenAI-compatible chat, supported model sources, etc. |

A new version of llama.cpp incompatible with the current adapter requires a new adapter
(e.g. `llama.cpp (v1.235)`) and a new Local Backend row.

### 4.4 vLLM note (future)

The interface is already modelled to accommodate vLLM without changing the core:

- vLLM serves **one base model per process** (`vllm serve ...`); multi-model is achieved
  with multiple instances (and optionally an external router, not managed by the manager).
- The vLLM adapter will describe: Python/venv environment (directory), common arguments
  (host, port, served-model-name, max-model-len, gpu-memory-utilization, tensor/pipeline
  parallel, dtype, etc.), two-stage readiness (`/health` and `/health_generate`), absence
  of HTTP during warmup (closed socket = still starting), drain stop
  (`--shutdown-timeout`), Prometheus metrics.
- The Profile data model uses a generic source field (`model`), which for llama.cpp is a
  `.gguf` path and for vLLM may be a repo id or local directory.

### 4.5 Process discovery and canonical comparison

At app startup (and on manual refresh):

1. The core enumerates the machine's processes (current user only) via native/OS APIs
   (`sysctl`/ps on macOS, `/proc` on Linux, Win32 APIs on Windows).
2. It selects processes whose canonical executable matches the resolved executable of at
   least one configured Local Backend.
3. For each one, the adapter parses the command line and produces a **canonical
   LaunchSpec**.
4. The LaunchSpec is compared with the one computed for every saved profile using the same
   adapter/backend.

**Canonical LaunchSpec** (full comparison required):

- `adapter_id` (engine + adapter version);
- canonical executable (resolved path) / Local Backend identity;
- canonical model source (resolved absolute path, symlinks resolved);
- normalized `host` (`localhost` ≡ `127.0.0.1`; other hosts remain distinct, case
  insensitive);
- `port` (integer);
- all common options normalized by the adapter parser: short and long aliases equivalent
  (e.g. `-c` ≡ `--ctx-size`), `--flag=value` and `--flag value` forms, boolean flags,
  default values applied consistently between profile and process (so an explicit default
  equals an omitted default);
- all other arguments (`extra_args`/unknown flags) normalized and included (order
  irrelevant for independent flags, values preserved).

Outcome:

- **Exact match** with a saved profile → that profile is shown **running** (state, PID,
  uptime, port).
- **No match** → the process becomes a **temporary profile**.

Processes that match a backend executable but whose command line cannot be parsed are
still shown as temporary profiles with the available data (raw command), without editing
until they are stopped/registered.

### 4.6 Temporary profiles and conflicts

- A temporary profile shows the data deduced from the LaunchSpec (model, alias, host,
  port, options) and its row is **dashed** (not saved in the app).
- Actions available on a temporary profile: **Stop** and **Register** (opens the
  pre-filled profile creation dialog; saving writes `profiles/<id>.json`).
- **IP/port conflict**: if an active temporary profile has normalized `host:port` equal to
  that of a saved profile that is **not running**, both rows are highlighted in **light
  yellow** with a **⚠️ emoji**. Normalization treats `localhost` and `127.0.0.1` as the
  same; other IPs (including virtual ones) remain distinct.
- The conflict disappears when the temporary profile is stopped/registered or the saved
  profile changes port.

### 4.7 Configuration refresh

- **Manual Refresh button** always present in the main window.
- **Filesystem watcher** on `profiles/`, `backends/`, `system-prompts/` with debounce
  (about 300–500 ms), based on native APIs (`notify` in Rust: FSEvents, inotify,
  ReadDirectoryChangesW).
- The watcher is enabled by default but can be **disabled** in settings; constraint: its
  RAM usage must be negligible (typically a fraction of a MB). If verification shows it is
  heavy, only manual refresh is used.
- Reload is atomic: valid files are applied, invalid files produce a non-fatal error
  message (the app keeps working). Running processes are not touched.

## 5. Workspace and persistence

### 5.1 Workspace selection

- On **first launch** a window asks for the workspace. Default proposal: a nearby lab
  folder when the app is launched from one, otherwise the directory in which the app is
  executed or the current working directory; the user can change it immediately.
- The workspace choice is saved in a bootstrap file in the OS config directory (macOS
  `~/Library/Application Support/llamanager/`, Linux `~/.config/llamanager/`, Windows
  `%APPDATA%\llamanager\`).
- The workspace can be changed in Settings; changing it requires a **full app refresh**
  (reload all data and rediscover processes) with confirmation.
- If the workspace does not exist or is not accessible, the app reports it and asks to
  choose another one.

### 5.2 Workspace layout

```
<workspace>/
├── backends/
│   └── <backend-id>.json
├── profiles/
│   └── <profile-id>.json
├── system-prompts/
│   └── <prompt-id>.json
└── settings.json              # optional: portable workspace settings
```

The workspace `settings.json` contains for example `model_directories` (folders to scan
for `.gguf` files) and `watcher_enabled`. If missing, defaults are used.

### 5.3 JSON schemas (v1)

All files have `schema_version: 1`. The `id` is a stable slug
(`[a-z0-9][a-z0-9._-]*`) and matches the filename without `.json`.

**Local Backend** — `backends/<id>.json`

```json
{
  "schema_version": 1,
  "id": "llama-cpp-1-1-1-dev",
  "name": "llama.cpp (v1.1.1-dev)",
  "adapter": "llama.cpp@v1.1.1-dev",
  "directory": "/path/to/llama.cpp/bin"
}
```

- `adapter`: selected from the dropdown `engine (version)`; `directory`: folder containing
  the engine binaries (for llama.cpp, the one containing `llama-server`).
- Validation: directory exists and the expected executable is present.

**LLM Runtime Profile** — `profiles/<id>.json`

```json
{
  "schema_version": 1,
  "id": "my-local-model",
  "name": "My Local Model",
  "backend": "llama-cpp-1-1-1-dev",
  "model": "/path/to/workspace/models/my-model.gguf",
  "host": "127.0.0.1",
  "port": 8080,
  "options": {
    "alias": "my-local-model",
    "ctx_size": 32768,
    "n_gpu_layers": 99,
    "flash_attn": "on",
    "jinja": true,
    "mlock": true
  },
  "extra_args": []
}
```

- Base fields: `id`, `name`, `backend` (id of a Local Backend), `model` (for llama.cpp: the
  `.gguf` path), `host` (default `127.0.0.1`), `port`, `options` (keys from the adapter
  schema), `extra_args` (array of strings, appended to the generated command in the given
  order).
- Validation: backend exists, adapter compatible, options conform to the schema, port
  1–65535, model exists at start time (blocking error if missing).

**System Prompt** — `system-prompts/<id>.json`

```json
{
  "schema_version": 1,
  "id": "strict-code-reviewer",
  "name": "Strict Code Reviewer",
  "tags": ["coding", "review", "english"],
  "text": "You are a strict senior code reviewer. ..."
}
```

- `tags`: list of free-form strings, used to filter in the search/import UI.
- The library is independent from profiles: the same prompt can be imported into the chat
  of any profile.

### 5.4 Configuration errors

Invalid JSON file, `id` not matching the filename, referenced backend missing, unknown
schema: the app reports the error (banner/notification and row in error state or excluded
with reason), **does not** crash and does not corrupt files. A valid file is still loaded
even if another file is invalid.

## 6. UI / UX

### 6.1 Main window

**Master-detail** layout in a single window, dark sober theme, English text.

- **Profile list** (left):
  - rows with name, Local Backend, `host:port`, status indicator;
  - states: `stopped`, `starting`, `running`, `stopping`, `error`;
  - for active profiles: PID and uptime;
  - temporary profiles: **dashed** row, `Temporary` badge;
  - IP/port conflict: **light yellow** background + **⚠️** on both rows involved;
  - toolbar: **Refresh**, **New Profile**, **Settings/Backends**.
- **Profile detail** (right, for the selected profile):
  - base fields: name, Local Backend (dropdown), model (`.gguf` file picker with quick
    list from the configured `model_directories` + browse), host, port;
  - **common options form** generated from the adapter schema (groups, types, defaults,
    help);
  - `extra_args` editor (ordered list of strings);
  - live **command preview** (executable + arguments) with **Copy** button;
  - **Start / Stop / Restart** buttons; for temporary profiles: **Stop**, **Register**;
  - **Chat** button (enabled only when the profile is running and the backend supports
    chat).
- **Settings** (dialog or view):
  - Workspace (with confirmation and full refresh);
  - CRUD **Local Backends**: name, adapter from the `engine (version)` dropdown, directory;
    executable validation on confirm;
  - `model_directories` (folders scanned for `.gguf`);
  - filesystem watcher toggle;
  - CRUD **System Prompt** (name, tags, text) with search/tag filter.

### 6.2 Start, stop, occupied port

- **Start**:
  1. validate profile, backend and model existence;
  2. port check: if `host:port` is already in use (by a known profile, a temporary
     profile or an unknown process), **startup is blocked**; a dialog shows who occupies
     the address and proposes a free port; only after user confirmation is the profile
     updated (port saved) and started; cancelling changes nothing;
  3. spawn the **detached** process;
  4. state `starting`; health polling (about every 2 s) until the adapter declares
     `ready`; adapter startup timeout (llama.cpp: 120 s) → `error`; abnormal process exit
     → `error` with exit code.
- **Stop**: adapter graceful strategy (llama.cpp: SIGTERM / terminate), wait up to 10 s,
  then forced kill. State `stopping` → `stopped`.
- **Restart**: graceful stop + start.
- **App close**: no termination of children; processes stay alive.
- **Uptime** computed from process start; updated periodically.

### 6.3 Chat (in scope, last deliverable)

- Opened from the **Chat** button of a running profile (including temporary ones, if the
  adapter supports chat) in a **separate window**.
- Calls the backend's OpenAI-compatible endpoint:
  `http://host:port/v1/chat/completions` with `model` = profile alias (or first model from
  `/v1/models` if missing).
- **Resizable left sidebar** (splitter; narrower than the central chat):
  - **Import system prompt** selector from the library: text search + tag filter; import
    copies the text into the field below (does not modify the library);
  - large **textarea** with the imported system prompt, editable on the fly;
  - parameters: `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `max_tokens`,
    initialized from the profile values when present (otherwise adapter defaults);
    **Reset defaults** button;
  - modified values apply only to the chat session and are not written to the profile;
    the system prompt is not tied to the profile.
- **Central chat area** with bubbles: user messages on the right, model on the left;
  input + Send; **New chat** button; ability to stop generation.
- **Streaming** SSE: text appears while it is generated.
- **Speed**: for each model response show the **decode** speed:
  - if the backend provides timings (llama.cpp: `timings.predicted_per_second`, including
    in streaming if present in the final chunk), use them;
  - otherwise compute it client-side: tokens received / decode time (from first token to
    last, excluding TTFT).
- **Ephemeral chat**: messages in memory only; closing the window clears the conversation.
  No disk persistence, no export.

## 7. llama.cpp adapter v1

- **Identity**: `llama.cpp@<version>` (e.g. `llama.cpp (v1.234)`), selected from the
  dropdown when creating a Local Backend.
- **Executable**: `llama-server` (Unix) / `llama-server.exe` (Windows) in the Local Backend
  directory; clear errors if missing or not executable.
- **Common options** (form schema; JSON key → CLI flag):
  - Server: `alias` (`--alias`), `ctx_size` (`-c/--ctx-size`), `n_gpu_layers`
    (`-ngl/--n-gpu-layers`), `flash_attn` (`-fa/--flash-attn`), `jinja` (`--jinja`),
    `reasoning_format` (`--reasoning-format`), `parallel` (`-np`), `threads` (`-t`),
    `threads_batch` (`-tb`), `batch_size` (`-b`), `ubatch_size` (`-ub`), `mlock`
    (`--mlock`), `metrics` (`--metrics`);
  - Sampling defaults: `temperature` (`--temp`), `top_p` (`--top-p`), `top_k`
    (`--top-k`), `min_p` (`--min-p`), `repeat_penalty` (`--repeat-penalty`).
  - Host and port are base profile fields (not options).
- **Generated command** (indicative form):
  `llama-server -m <model> --host <host> --port <port> [common options...] [extra_args...]`.
- **Extra args**: appended at the end, in order, without reinterpretation.
- **Command-line parse**: recognizes short/long forms, `--flag=value` and `--flag value`,
  boolean flags, negations; normalizes defaults; produces the canonical LaunchSpec.
- **Readiness/health**: `GET /health` on the profile's `host:port`; 200 = ready; connection
  refused with live process = still starting; startup timeout 120 s.
- **Stop**: graceful termination, wait 10 s, then forced kill.
- **Chat**: OpenAI-compatible `/v1/chat/completions` endpoint; `model` = alias.
- **Metrics**: timings from the chat response; nothing else required in v1.

## 8. Non-functional requirements

- **RAM**: indicative target ~90–150 MiB with full UI; no webview; negligible watcher;
  explicit verification during acceptance.
- **Startup**: fast (no heavy runtime), immediate config loading.
- **Security**: models bound to loopback by default; no network exposure of the app; no
  secrets stored; no telemetry.
- **Robustness**: config/process errors must not crash the app nor affect healthy
  processes; JSON files written atomically (temp write + rename) when the app saves.
- **Cross-platform**: abstraction of signals/stop, paths, detached processes and discovery;
  guided manual testing on Windows/Linux after macOS validation.

## 9. Out of scope for v1 and future iterations

- **Logs**: in a second iteration (daily rotation, per-profile runtime toggle); for now no
  log viewer/capture.
- **vLLM adapter**: second iteration; the adapter interface and generic `model` field are
  already prepared.
- **Other**: model downloads, router/gateway, advanced metrics, tray/autostart, auto-update,
  dynamic plugins, system prompt export, chat persistence.

## 10. Summary acceptance criteria

1. First launch: workspace choice; creating a Local Backend with the llama.cpp adapter and
   executable validation; creating a profile with a `.gguf` file, options, extra args and
   command preview.
2. Working start/stop/restart; status, PID, uptime, health updated; occupied port blocked
   with a free port proposal.
3. App close: active processes stay alive; app restart: profiles recognized as running; an
   unmatched external process shown as a dashed temporary profile and registerable.
4. IP/port conflict: yellow rows + ⚠️ on active temporary profile and stopped profile with
   `localhost` ≡ `127.0.0.1`.
5. Manual refresh and watcher load new JSON files without restarting or disturbing running
   processes.
6. Chat: streaming, resizable sidebar with tag-filterable system prompt import and
   parameters, decode speed shown, ephemeral conversation.
7. RAM usage in line with targets; dark English UI, no webview.
