# llamanager

Desktop app (Rust + [Slint](https://slint.dev/), native, no webview) to view, compose and govern
local language models. Specifications: [SPEC.md](SPEC.md), runtime-backend delta
[SPEC-D2.md](SPEC-D2.md), plan: [PLAN.md](PLAN.md).

**Status: D4 + runtime-backend delta (SPEC-D2) + MLX-VLM backend complete** — the runtime
layer now supports three compiled-in runtime backends:

* **Generic RuntimeBackend contract** — stable runtime ids `llama.cpp`, `fermion` and
  `mlx-vlm`, a Guaranteed Compatibility Version (VCG: `v1.1.1-dev` / `v0.3.45` / `v0.8.6`)
  reported with a small non-blocking ⚠️ warning in **Local Backends** and the profile runtime
  bar on mismatch, optional Local Backend directory with `PATH` fallback, legacy
  `llama.cpp@v1.1.1-dev` backend files accepted without forced migration, runtime-declared
  chat parameters and process-identity hook.
* **MLX-VLM v0.8.6 (macOS Apple Silicon only)** — Local Backend directory pointing to a Python
  venv's `bin` folder (`python -m mlx_vlm.server`), LM Studio-style OpenAI chat with
  `temperature`/`top_p`/`top_k`/`min_p`/`repetition_penalty`/`max_tokens`, snapshot-directory
  model source (`config.json` + tokenizer + `.safetensors`), JSON `/health` readiness
  (`model_ready: true`), discovery of interpreter-launched `mlx_vlm.server` processes, and
  local quick list of MLX snapshots. The chat sidebar exposes MLX-only session overrides for
  `repetition_penalty`, `enable_thinking` (ToggleSwitch) and `thinking_budget`; it warns and
  blocks Send when thinking budget is >= max_tokens while thinking is enabled. llama.cpp's
  `repeat_penalty` remains a separate field and is hidden for MLX. `scripts/install_mlx_minicpm5.sh`
  prepares a pinned venv, downloads and verifies the official MiniCPM5-15B-A2.5B-MLX snapshot,
  and writes local backend/profile files; the app itself never downloads models.
* **Fermion v0.3.45 + Neutrino-2** — `fermion serve` command build/parse, LaunchSpec,
  health/stop lifecycle, adoption of interpreter-launched external `fermion serve`
  processes, local-only discovery of downloaded language models (Neutrino-2, Neutrino-8B,
  Neutrino-0.6B; Phonon excluded, no downloads), Neutrino-2 preset `ctx=131072`, options
  `ctx` (32K/65K/131K/custom), `kv`, `effort`, `served_model_name`, `temperature`, `top_p`,
  `max_new`, `no_spec` plus `extra_args`, chat with only `temperature`/`top_p`/`max_tokens`
  and a compact runtime-bar metrics row from `GET /api/status` (model, context used/max, KV
  label/size, resident/footprint memory, decode tok/s, spec/draft state, effort). Collider
  and Phonon are explicitly excluded; the app consumes the existing Fermion installation and
  weights without installing/downloading anything.
* **Tests** — unit tests + fake HTTP/server tests cover the delta (including a headless UI
  test for Fermion model selector/preset/VCG warning); the reduced-context live
  Fermion/Neutrino-2 integration test is manual and intentionally not in the automatic suite.

**Earlier deliverables (D1–D4)** — all four are implemented:
D1 foundations (workspace, Local Backends, Profiles, command preview, watcher), D2 **process
execution** (detached start, health polling, PID/uptime dashboard, Start / Stop / Restart,
graceful stop with forced-kill fallback, blocking occupied-port dialog), D3 **process discovery,
adoption, temporary profiles and IP/port conflicts** (canonical command-line parsing +
LaunchSpec, OS-native process scanning, matching of already-running `llama-server` processes
against saved profiles, in-memory temporary profiles with Stop / Register, conflict
highlighting, re-adoption after an app restart) and D4 **system prompt library + chat**:

* **System prompt library** — CRUD in Settings (name, comma-separated tags, text), saved as
  `system-prompts/<id>.json` with validation, atomic writes, slug ids matching file names,
  non-fatal config errors, search + tag filter, and watcher/refresh integration;
* **Chat window** — separate Slint window opened from the **Chat** button of a running
  profile (saved, adopted or temporary, when the adapter supports chat): resizable left
  sidebar (import prompt from the library with text search + tag filter, editable system
  prompt, session-only `temperature` / `top_p` / `top_k` / `min_p` / `repeat_penalty` /
  `max_tokens` initialized from profile options or adapter defaults with **Reset defaults**),
  central chat area with right-aligned user / left-aligned model bubbles, **New chat**,
  **Stop** generation, SSE streaming over `POST /v1/chat/completions`, decode speed from
  llama.cpp `timings.predicted_per_second` or a client-side "estimated" fallback, TTFT, and
  an **ephemeral** in-memory conversation cleared when the window closes.

![Main window: running profile with runtime bar](docs/screenshots/runtime_running.png)

| Running: PID, uptime, Start/Stop/Restart | Starting (PID + uptime ticking) | Error after external kill |
|---|---|---|
| ![](docs/screenshots/runtime_running.png) | ![](docs/screenshots/runtime_starting.png) | ![](docs/screenshots/runtime_error.png) |

| Occupied port: unknown process | Occupied port: known running profile |
|---|---|
| ![](docs/screenshots/port_conflict.png) | ![](docs/screenshots/port_conflict_known_profile.png) |

D3 screens (temporary profile + conflict, Register pre-filled editor, unparseable raw process):

| Temporary profile: dashed row, conflict highlight + ⚠️, Stop / Register | Register: editor pre-filled by the running process |
|---|---|
| ![](docs/screenshots/temp_profile_conflict.png) | ![](docs/screenshots/register_prefilled.png) |

| Unparseable command line: raw command, Stop only | After an app restart: process found and adopted again |
|---|---|
| ![](docs/screenshots/unparseable_temp.png) | ![](docs/screenshots/restart_app_temp.png) |

D4 screens (system prompt library in Settings, chat window with prompt search + tag filter,
server timings speed, estimated fallback speed, stopped generation, profile stopped while
chat is open, chat on a temporary profile):

| System prompt library in Settings | Chat: import filter (tag + text), editable prompt, parameters |
|---|---|
| ![](docs/screenshots/d4_settings_prompts.png) | ![](docs/screenshots/d4_chat_prompt_filter.png) |

| Chat: streamed response with llama.cpp `timings` speed | Chat: client-side estimated speed (timings missing) |
|---|---|
| ![](docs/screenshots/d4_chat_server_timings.png) | ![](docs/screenshots/d4_chat_estimated_speed.png) |

| Generation stopped: partial bubble marked stopped | Profile stopped while chat is open: input disabled + error |
|---|---|
| ![](docs/screenshots/d4_chat_stopped.png) | ![](docs/screenshots/d4_chat_profile_stopped.png) |

| Chat on an adopted temporary profile |  |
|---|---|
| ![](docs/screenshots/d4_chat_temp_profile.png) | |

D1 screens:

| Workspace chooser | Settings | General form & validation | Config issues & agent profile |
|---|---|---|---|
| ![](docs/screenshots/chooser.png) | ![](docs/screenshots/settings.png) | ![](docs/screenshots/editor_general.png) | ![](docs/screenshots/issues.png) |

## Build and run

Requirements: current stable Rust (developed with 1.100, edition 2024) and, on macOS, the Xcode
Command Line Tools. No other native prerequisites are needed (Slint renders with the built-in
femtovg/OpenGL backend; `cmake`/`pkg-config` are not required).

```bash
# install Rust once (if needed)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"

cd manager
cargo build --release
./target/release/llamanager            # binary: manager/target/release/llamanager
```

The release binary lives at `manager/target/release/llamanager` (≈20.9 MB). It can be launched
from anywhere; the first launch proposes the folder it is run from when that folder looks like
the lab (`models/`, `llama.cpp/`, `scripts/`, ...), otherwise the lab root when started through
`manager/`/`target/release`, otherwise the current directory.

### Tests

```bash
cd manager
cargo test --workspace        # core unit tests (incl. Fermion adapter/metrics/chat params),
                              # real llama-server integration tests, fake-server fixture tests and
                              # headless UI tests (incl. Fermion model selector/preset/VCG warning).
                              # The live Fermion/Neutrino-2 reduced-context test is manual only.
cargo clippy --workspace --all-targets
cargo build --release
```

* `core` unit tests cover slugs/ids, atomic writes, JSON model round-trips, config store and
  validation, the llama.cpp adapter (executable resolution, option schema, command build,
  lifecycle hooks, **D3 command-line parser**: short/long aliases, `--flag=value` ≡
  `--flag value`, booleans/negations, `-fa` bare/`on`/`off`/`auto`, `-lm mlock`/`--mlock`,
  explicit defaults ≡ omitted defaults, repeated flags last-wins, unknown/extra arguments
  normalized and preserved, host/port/model/executable canonicalization with symlinks and
  relative paths, parse errors, and launch-command → LaunchSpec **round-trip** incl. the
  `serve.sh`/`model.conf` qwen command line), model scanning, bootstrap/proposal logic, the
  real `notify` watcher with debounce, the minimal HTTP probe, host/port normalization +
  occupancy checks + free-port proposals, the process supervisor (state machine incl. illegal
  transitions, spawn failure, health polling `starting → running`, graceful stop, stop grace →
  forced kill, startup timeout → error, abnormal exit with exit code, restart with a new PID,
  `detach_all` leaving children alive, detached process group, **D3 adoption**: adopt external
  process → running/PID/uptime from process start, duplicate adopt rejected, `forget` detaches
  without killing, Stop of adopted process, external death → `error`, Restart of adopted
  process stops the external PID and spawns a supervised child, zombie handling), and
  **discovery** (canonical LaunchSpec normalization helpers, matching picks the first
  unclaimed profile by id, deterministic duplicates, conflict detection with `localhost` ≡
  `127.0.0.1` and other IPs distinct, OS process enumeration includes the current process and
  only the current user's processes). **D4** adds system prompt store tests (schema
  round-trip, loading valid + invalid files with non-fatal issues, id/file-name validation,
  atomic save, tag trimming/dedup, delete, tag/search filter, tag collection) and 19 chat
  tests in `core/src/chat.rs`: request body building (only set parameters sent), parameter
  defaults from profile options then adapter defaults, sidebar text parsing/ranges/format,
  `/v1/models` id extraction (OpenAI + llama.cpp shapes), llama.cpp/OpenAI SSE chunk parsing
  (`delta.content`, `reasoning_content`, finish, usage, `timings.predicted_per_second`, error
  objects, `[DONE]`, malformed JSON), incremental SSE line/event splitting across reads,
  server timings speed derivation, client-side `SpeedTracker` fallback (tokens / first→last
  token window, TTFT, <2 tokens → none), chunked transfer decoding at every split boundary,
  conversation history/system prompt/New chat/failed and aborted turns, a full streaming
  client against in-process HTTP servers (chunked + content-length, server timings, estimated
  fallback, HTTP 503 error extraction, connection refused, `/v1/models` model fallback), and
  stop/abort handling (`ChatStream::cancel` mid-generation keeps partial text and reports
  `cancelled`, cancelling a pending request maps to `Done(cancelled)` not an error).
* `core/tests/execution_integration.rs` drives the **real** `llama-server` (v1.1.1-dev) with the
  lab's `qwen3.5-4b-3d-coder` GGUF on a free high port (18082–18200), built through the real
  adapter (command build + lifecycle hooks): D2 — start → `starting` → health `200` →
  `running` → PID/uptime → occupied port → stop → exited + port released → start again →
  restart while running (new PID) → external `SIGKILL` → `error` with signal 9; a helper
  process proves the detached child survives its parent process exiting and stays healthy;
  occupied-port / free-port proposal with a real TCP listener and a real `llama-server`; D3 —
  the exact adapter command launched **externally** (real process, real model) is discovered
  with a canonical spec equal to the saved profile, adopted as that profile running (PID,
  uptime, host:port), survives an app restart (new `Supervisor` + `DiscoveryEngine` re-adopts
  it), can be **restarted** (external PID stopped, supervised child started with a new PID)
  and stopped; an unmatched external command becomes a **temporary profile** (not written to
  disk) with the inferred fields, conflicts with a stopped saved profile on
  `localhost:<same port>` (both flagged), **register** (save from the inferred fields +
  reload + reconcile) makes it the saved profile running with the same PID and clears the
  conflict, Stop works on the adopted saved profile and on a temporary profile, an external
  `SIGKILL` on a temporary process is detected and the temporary profile dropped. **D4** adds
  `real_llama_server_streaming_chat_with_core_client`: starts the real `llama-server` with
  the Qwen GGUF on a free high port (18082–18200), sends a streaming chat request through the
  core chat client with `max_tokens: 12`, asserts streamed deltas + non-empty content, token
  count > 0 and ≤ 12, finish reason, decode speed > 0 and `SpeedSource::Server` (real
  `timings.predicted_per_second`), TTFT from `prompt_ms`; then resolves the model from the
  real `GET /v1/models` (missing alias fallback) and streams a second completion through it;
  finally stops the server cleanly, verifies the port is released and that the client reports
  a non-fatal connection error afterwards. Tests are skipped with a message if the lab assets
  are missing, are serialized so only one model loads at a time, and track/kill/reap every
  process they start (even on panic).
* `tools/fake-llama-server` is a test fixture (real native executable, ignores unknown
  arguments) so the headless UI tests can start OS-discoverable "llama-server" processes
  instantly. It answers `GET /health`, `GET /v1/models` (OpenAI-style list with the `--alias`
  model id) and `POST /v1/chat/completions` (streaming SSE over HTTP chunked encoding with
  llama.cpp-style `timings`/`usage` final chunk, or non-streaming JSON). Its deterministic
  reply echoes the last user message, the sampled parameters and the system prompt; env vars
  tune it (`FAKE_LLAMA_DELAY_MS`, `FAKE_LLAMA_TOKENS`, `FAKE_LLAMA_TIMINGS=0`,
  `FAKE_LLAMA_ECHO_PARAMS=0`, `FAKE_LLAMA_ERROR`, `FAKE_LLAMA_REQUEST_LOG`). `cargo test
  --workspace` builds it at `target/debug/fake-llama-server`; its unit + smoke tests cover
  host/port/alias parsing, reply construction, `/health`, `/v1/models`, chunked SSE chat with
  timings, timings omission and HTTP 500 errors.
* `ui` tests cover the draft logic and drive the real Slint UI end-to-end in a headless testing
  backend: D1 flow (choose workspace, CRUD Local Backends, create/edit/duplicate/delete
  profiles, live preview, agent-written and invalid files, workspace change), the D2 process
  flow (Start a silent process → `starting` with PID and increasing uptime → Stop; Start on an
  occupied port → dialog naming the occupier and proposing a free port → Cancel changes
  nothing → Confirm persists the new port to `profiles/<id>.json` and starts → `running` with
  PID/uptime → unsaved edits disable Start/Restart but not Stop → watcher/refresh reload keeps
  the process tracked → conflict against a known running profile names it → external `SIGKILL`
  → `error` → Start again → Restart with a new PID → Stop → deleting a running profile stops
  it first) and the D3 flow with the fixture binary: external exact command + Refresh → saved
  profile running with the external PID → Restart (new supervised PID) → Stop; unmatched
  external process → dashed `Temporary` row not written to disk → conflict ⚠️ on both it and
  the stopped saved profile on `localhost:<port>` → watcher reload keeps it → temporary detail
  shows deduced fields/raw command → Register opens the pre-filled editor (nothing written
  yet) → Save writes `profiles/ext-temp.json` and the same PID is now the saved profile running
  with the conflict cleared → adopted Stop kills the external process; Stop on a temporary
  profile; unparseable command → temporary with raw command, Register disabled, Stop works;
  Start of a saved profile on the temporary process's port → blocking dialog naming the
  temporary profile + Cancel/Confirm (port saved, starts on a free port, conflict clears);
  a new app instance (new window/controller) discovers a process started before the restart.
  The **D4** headless flow (`ui_chat_and_system_prompt_library_flow`) drives both the main
  window and the real `ChatWindow` component with the fixture binary: Settings prompt library
  (initial list + tag chips, text search over name/text, tag filter, add with validation
  errors → save slug-named `system-prompts/pirate.json` with deduplicated tags, edit keeping
  the id, delete with confirm/cancel, disappearing tag filter reset, external valid/invalid
  files via Refresh), Chat button gating (disabled stopped → enabled running), opening the
  chat window (profile name/address/alias, default sidebar width 360 px < central chat,
  splitter clamp 260–560 px, parameters from profile options `temperature 0.3` / `top_k 12`
  else adapter defaults, `max_tokens` unset), import with tag + search filter (text copied,
  library file byte-identical, active highlight), editing the imported prompt on the fly,
  parameter edits + invalid value disabling Send, streaming **Send** (user + streaming
  assistant bubbles, Stop generation button, auto-cleared composer), completed bubble with
  fake-server `timings` → displayed speed `66.7 tok/s · server timings · 7 tokens · TTFT …`,
  request-log verification of model/stream/system prompt/params, second turn with full
  history and on-the-fly system-prompt edit, Reset defaults restoring profile/adapter
  defaults and profile JSON byte-identical, Close chat clearing everything without stopping
  the process; second session with `FAKE_LLAMA_TIMINGS=0`/forced 40 tokens/25 ms delay:
  reopening shows an empty chat + re-initialized params, estimated speed
  (`… tok/s · estimated (client-side) · 40 tokens`, numeric > 0), New chat clears history
  while keeping prompt/params (next request contains no old history), Stop generation keeps
  a partial bubble marked `stopped` with the estimated speed, stopping the profile from the
  main window while the chat is open disables input/Send and shows the stopped error, OS
  close request clears the chat; finally a running external temporary process gets a Chat
  button (adapter defaults, alias `ext-chat`, request log has model alias + only the user
  message) and closing its chat leaves the process alive. A second D4 test
  (`ui_chat_thinking_shortcut_and_selectable_text`) covers the chat UX fixes: top-bar button
  and icon vertical centering, separate collapsible thinking with the fixture's
  `FAKE_LLAMA_REASONING` reasoning deltas (expanded while streaming, collapsed when finished,
  toggle, answer free of thinking, thinking never replayed in history), Cmd/Ctrl+Enter sends
  (plain Enter newline, blank/streaming ignored, Meta as well) and read-only selectable bubble
  texts with real select-all + copy verified through the headless clipboard. The UI tests also
  write screenshots to `/tmp/llamanager-shots/` for visual review.

### Environment variables

| Variable | Purpose |
|---|---|
| `LLAMANAGER_CONFIG_DIR` | Overrides the OS config directory (default macOS `~/Library/Application Support/llamanager`, Linux `~/.config/llamanager`, Windows `%APPDATA%\llamanager`). Useful for tests/portable runs. |
| `LLAMANAGER_WORKSPACE` | Overrides the first-launch workspace proposal. |

## What the app provides

### D1 — configuration

* **Workspace bootstrap** — on first launch a chooser asks for the workspace folder; the choice
  is stored in `<config dir>/bootstrap.json`. A missing/unusable workspace (or corrupt bootstrap
  file) sends the user back to the chooser with a clear message. The workspace can be changed
  from Settings (confirmation + full reload of backends, profiles, settings, model list).
* **Workspace layout** — `backends/`, `profiles/`, `system-prompts/`, `settings.json`. Missing
  folders and a default `settings.json` (`model_directories`, `watcher_enabled: true`) are created
  when a workspace is opened; existing files are never overwritten by loading.
* **JSON config store** — `schema_version: 1`, stable slug ids (`[a-z0-9][a-z0-9._-]*`, matching
  the file name), validation, non-fatal config issues (banner in the UI; invalid files are
  ignored while valid files are still loaded) and atomic writes (temp file + fsync + rename).
* **Refresh** — manual **Refresh** button and a native filesystem watcher (`notify`: FSEvents on
  macOS, inotify on Linux, ReadDirectoryChangesW on Windows) on `backends/`, `profiles/`,
  `system-prompts/` and `settings.json`, debounced by 400 ms. The watcher can be toggled in
  Settings; if it cannot start the UI reports it and manual Refresh keeps working. Dirty editor
  drafts are never overwritten by an external refresh; clean drafts re-sync.
* **Adapter registry** — compiled-in `llama.cpp@v1.1.1-dev` adapter shown as
  `llama.cpp (v1.1.1-dev)`: executable resolution (`llama-server` / `llama-server.exe`,
  existence + execute permission), typed option schema, profile validation, deterministic
  command building and the lifecycle hooks used by the supervisor.
* **Local Backends CRUD** (Settings) — name, adapter dropdown, directory with live executable
  check, validation on save, clear errors.
* **Profiles CRUD** — create, edit, duplicate (as a new unsaved copy), delete, revert. Base
  fields (name, Local Backend dropdown, `.gguf` model with Browse dialog and quick list scanned
  from `model_directories`, host, port), schema-driven common-options form (grouped, typed,
  defaults, help, per-option reset), ordered `extra_args` editor and a live **command preview**
  with **Copy** button.
* **Settings** — workspace path + change, Local Backends CRUD, model directories, watcher toggle
  and (D4) the system prompt library CRUD with search + tag filter.

### D2 — process execution

* **Process supervisor** (`core/src/process.rs`, no Slint dependency) — one child process per
  started profile, spawned directly (no shell) with the adapter's argv, **null stdio**
  (`stdin`/`stdout`/`stderr`), the Local Backend directory as working directory and the
  inherited environment (plus optional extra variables). On Unix the child calls `setsid()` in
  `pre_exec`, so it runs in its own session/process group with no controlling terminal, is
  signalled as a group and **survives the app exiting**; on Windows the equivalent abstraction
  uses `DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP` and `taskkill`. Dropping the supervisor
  (app close, workspace switch) only stops monitoring — children are never terminated.
* **State machine** — `stopped → starting → running → stopping → stopped`, plus `error`
  (abnormal exit with exit code or terminating signal in the message, spawn failure, startup
  timeout). Illegal transitions are rejected by `ProcessStatus::transition` and unit-tested.
  Restart while running is `stopping → starting → running` with a new PID.
* **Per-process monitor thread** (off the UI thread) — spawns the child, polls the adapter's
  readiness probe, enforces the startup timeout, drives the stop strategy and reaps the child
  (`try_wait`), so external deaths are detected within ~100 ms. Health probes run without
  holding the status lock, so the UI can read status at any time.
* **llama.cpp adapter lifecycle hooks** (`Adapter::lifecycle` / `Lifecycle`) — readiness probe
  `GET http://host:port/health` with `200` = ready (any other status / connection refused while
  the process is alive = still starting), polled about every 2 s (1.5 s request timeout),
  startup timeout **120 s** (the process is killed and reported as `error`), graceful stop
  **SIGTERM** (sent to the process group) and a **10 s** grace period before **SIGKILL**.
  Wildcard bind hosts (`0.0.0.0`, `::`) are probed through loopback.
* **Minimal HTTP probe** (`core/src/http.rs`) — blocking `GET` over `std::net::TcpStream`
  returning the status line; no HTTP stack dependency was added.
* **Occupied port handling on Start** (`core/src/port.rs` + controller) — before spawning,
  `host:port` is checked by a connect probe plus a bind probe (`localhost` ≡ `127.0.0.1`, other
  hosts stay distinct). If occupied, Start is **blocked** and a modal dialog shows the address,
  the occupier as far as known (a profile this app is running, with state and PID, or an
  unknown process not started in this session) and a free port proposal (the next free port
  after the current one, wrapping around, skipping ports of other saved profiles and active
  processes). **Confirm** updates the profile's port, saves `profiles/<id>.json` atomically,
  reloads the workspace, updates the editor and starts; **Cancel** closes the dialog and
  changes nothing. No silent port changes.
* **Dashboard UI** — profile rows show a colour-coded status pill, backend · `host:port` and,
  for active profiles, `PID · up HH:MM:SS` (or the error summary in `error` state). The profile
  detail has a sticky runtime bar with the status pill, PID, uptime, address, a note (unsaved
  changes / restart to apply address changes) and **Start / Stop / Restart** buttons enabled by
  state: Start in `stopped`/`error` (saved, clean drafts only), Stop in
  `starting`/`running`/`error` (also with unsaved edits), Restart in `running`/`error`
  (saved, clean drafts only); `starting`/`stopping` are transient states. Errors (spawn
  failure, startup timeout, unexpected exit) are shown non-fatally in the runtime bar and the
  row; Stop clears an `error` state. A 500 ms UI timer refreshes state, PID and uptime and
  updates only changed rows (the persistent profile model is patched in place, so the list is
  not reset).
* **Consistency** — watcher/manual reloads, settings changes, unsaved-edit transitions and
  workspace switches keep runtime state attached to profiles by id; editing a saved profile's
  address while it runs shows "Running on A — Restart to apply B"; deleting a running profile
  (or its Local Backend) stops the process first after confirmation. A profile whose process is
  in `error` can be started again directly.
* **Chat** — added in D4 (see below). No log capture (null stdio); use `extra_args` (e.g.
  `--log-file`) if logs are needed.

### D3 — process discovery, adoption, temporary profiles, conflicts

* **Canonical command-line parser + LaunchSpec** (`core/src/adapter/spec.rs`,
  `llama_cpp::parse_argv`; core stays Slint-free). A process `argv` (or a profile command) is
  parsed into a `LaunchSpec` used as the full fingerprint (SPEC §4.5):
  * `adapter_id`, canonical executable path (symlinks resolved) and canonical model path
    (relative paths resolved against the process working directory when known, symlinks
    resolved when the file exists, lexical cleanup otherwise);
  * normalized host (`localhost` ≡ `127.0.0.1`, case-insensitive; other hosts, including
    `127.0.0.2` and `::1`, stay distinct; comma-separated host lists normalized entry by
    entry) and integer port (defaults `127.0.0.1:9931`, the v1.1.1-dev binary defaults);
  * all schema options with their aliases: `-m/--model`, `-a/--alias`, `-c/--ctx-size`,
    `-ngl/--n-gpu-layers/--gpu-layers`, `-fa/--flash-attn [on|off|auto]` (and bare `-fa` =
    `on`), `--jinja`/`--no-jinja`, `--reasoning-format`, `-np/--parallel`, `-t/--threads`,
    `-tb/--threads-batch`, `-b/--batch-size`, `-ub/--ubatch-size`, `-lm mlock` (also
    `mmap+mlock`; other load modes are not mlock), legacy `--mlock`, `--metrics`/`--no-metrics`,
    `--temp/--temperature`, `--top-p`, `--top-k`, `--min-p`, `--repeat-penalty`;
  * `--flag=value` ≡ `--flag value`, boolean words (`true/false/on/off/1/0`), negations,
    repeated flags **last wins** (llama.cpp semantics). An explicit value equal to the engine
    default is removed from the options map, so explicit-default ≡ omitted-default
    (`jinja` default on, `flash_attn` auto, `ctx_size` 0, `-ngl auto`, `metrics` false,
    sampling defaults, …). `-ngl all` parses as a string value (never matches an integer
    profile option);
  * everything else (unknown flags, `--flag=value` split into flag+value, values incl.
    negative numbers, tokens after `--`, positionals) becomes `spec.extra`: normalized into
    items sorted by flag name so independent flags compare regardless of order while values
    and the relative order of repeated flags are preserved. `spec.extra_args()` flattens them
    back for `profile.extra_args`;
  * a profile's LaunchSpec is computed by **building its deterministic command and parsing it
    with the same parser**, so the launch command always round-trips to an equal spec; extra
    args that reuse a schema flag (e.g. `-c 4096`) override the profile option because they
    are last on the command line. Unparseable command lines (e.g. no `-m/--model`, missing or
    invalid value) yield a typed `ParseError`.
* **Process discovery** (`core/src/discovery/`, current user only):
  * macOS (validated): `proc_listallpids` + `proc_pidinfo(PROC_PIDTBSDINFO)` (pid, ppid, uid,
    start time, zombie status), `proc_pidpath` (executable), `sysctl KERN_PROCARGS2` (exact
    `argv`), `proc_pidinfo(PROC_PIDVNODEPATHINFO)` (working directory); filters
    `pbi_uid == geteuid()` and skips zombies.
  * Linux: `/proc/<pid>/{stat,cmdline,exe,cwd}` with uid = owner of `/proc/<pid>` and
    start time from `/proc/uptime` + `starttime` ticks.
  * Windows: `Win32_Process` via PowerShell `Get-CimInstance … | ConvertTo-Json` (no extra
    native dependency), command line split with MSVC rules (unit tested; not exercised on the
    macOS validation machine, like the supervisor's Windows path). Other platforms: empty
    list.
  * Filter: processes whose canonical executable equals the resolved canonical executable of
    a configured Local Backend whose executable currently resolves (first backend by id wins
    when two backends share an executable). Each one is parsed with that backend's adapter;
    parse failures are kept as unparseable processes with their raw command.
* **Matching and adoption** (`DiscoveryEngine::reconcile` + `Supervisor::adopt`):
  * saved profiles are considered in **id order**; each discovered process claims the first
    unclaimed profile whose LaunchSpec is exactly equal (a profile already supervising an
    active process keeps it; a PID already supervised under a saved profile is never
    attributed twice). Duplicate identical profiles therefore behave deterministically (first
    by id, second identical process → next identical profile, extra identical processes →
    temporary profiles) and never crash;
  * a match is adopted into the supervisor under the saved profile id: state `Running`, the
    real PID, uptime computed **from the process start time**, host/port. `Supervisor::adopt`
    spawns a liveness monitor thread (100 ms poll of `kill(pid, 0)` + zombie detection); it is
    not the child's parent, so Stop signals the **PID only** (SIGTERM → adapter grace 10 s →
    SIGKILL; Windows `taskkill`), Restart stops the external PID and then spawns a fresh
    supervised child through the normal monitor loop (so it becomes a normal app-owned
    process), an unexpected external exit becomes `error` ("Process exited unexpectedly (PID
    …)"), and `forget` detaches an adopted entry without signalling its process. Dropping the
    supervisor (app close / workspace switch) never kills adopted processes;
  * unmatched or unparseable processes become **temporary profiles** keyed `__temp__<pid>`
    (not valid slug ids, never written to disk) and are adopted under that synthetic id so
    PID, uptime, Stop and liveness work exactly like saved profiles. Temporary profiles that
    disappear, are stopped, die externally (removed on the next 500 ms UI tick) or become
    matched to a saved profile are forgotten; the process itself is untouched when it is
    re-keyed to a saved profile (Register keeps the same PID running).
  * Scans run at workspace open/startup, manual Refresh, watcher reload, after saving a
    profile, after confirming the port-conflict dialog and after backend/workspace changes;
    the periodic tick only drops dead temporary profiles (no process scanning while idle).
* **Temporary profiles UI** — dashed outline + `Temporary` badge on the row (name from the
  alias, else model stem, else `llama-server (PID n)`), and a read-only detail pane with state,
  PID, live uptime, address, the deduced fields (backend, canonical model, alias, host, port,
  every non-default option, extra args), the raw command read from the OS, a conflict notice
  and the actions **Stop** and **Register**. **Register** opens the existing profile editor as
  a new, dirty, pre-filled draft (name, backend, canonical model, normalized host, port,
  options, extra args); saving writes `profiles/<id>.json` through the normal store and the
  running process immediately appears as that saved profile running (same PID). Unparseable
  processes show a parse error, the raw command and a disabled Register: **Stop only**.
* **IP/port conflict** — `detect_conflicts` compares every active temporary profile with every
  saved profile that is **not** running after normalization (`localhost` ≡ `127.0.0.1`; other
  IPs distinct). Both involved rows get a light-yellow background/border and a `⚠️ Port
  conflict …` line (plus an explicit warning text for screen readers). The highlight is
  recomputed from live state, so it clears when the temporary process is stopped/registered,
  when the saved profile moves to another port, or when the saved profile starts running.
  `--host 0.0.0.0` (or `::`) remains a distinct host from `127.0.0.1`, as required by the
  spec's "other IPs remain distinct".
* **D2 integration** — adopted saved profiles get the full runtime bar (PID, uptime, Stop,
  Restart). Start of a saved profile is blocked with the existing port-conflict dialog if the
  address is occupied on the machine **or** any tracked active process (saved or temporary)
  already uses the same normalized `host:port`; the dialog names the occupier including
  `temporary profile "name" (__temp__<pid>, external process) — running on host:port, PID n`
  and its free-port proposal skips active temporary ports too. Deleting a running (adopted)
  profile still stops it first; editing a running profile's address keeps showing "Running on
  A — Restart to apply B".

### D4 — system prompt library and chat

* **System prompt library** (`core/src/store.rs` + Settings in `ui/ui/settings.slint`) — JSON
  files `system-prompts/<id>.json` per SPEC §5.3 (`schema_version: 1`, `id` slug matching the
  file name, `name`, free-form `tags`, `text`). Loaded with the workspace; invalid files
  (broken JSON, id mismatch, unsupported schema, missing name/text, empty/too long/control-
  char tags, unknown fields) become non-fatal `ConfigIssue`s while valid files still load.
  CRUD in Settings → **System prompts**: search field (case-insensitive; whitespace-separated
  terms must all match name, tags or text), clickable tag chips (distinct tags of the whole
  library, exact case-insensitive tag match, “All tags”), **Add System Prompt** dialog (name,
  comma-separated tags, large text area, live id hint, validation errors keep the dialog open
  and write nothing), **Edit** (keeps the id / file name stable, tags are trimmed and
  case-insensitively deduplicated), **Delete** (confirmation dialog; file removed). Saves are
  atomic (temp + fsync + rename) and slug ids use the same `slugify`/`unique_id` helpers as
  profiles/backends, so a new prompt never overwrites an existing file. External edits are
  picked up by Refresh or the debounced watcher (`system-prompts/` was already watched);
  active tag filters that disappear are reset to “All tags”.
* **Chat button** — on the profile runtime bar (saved and adopted profiles) and on the
  temporary profile detail pane; **enabled only when the process is `running` and the
  backend's adapter declares `supports_chat()`** (`llama.cpp` does). It opens a separate
  Slint window (`ui/ui/chat.slint`, `ChatWindow`). Closing the chat window never stops the
  profile's process.
* **Chat window** —
  * **Resizable left sidebar** with a draggable splitter (`TouchArea` → `chat-sidebar-resized`
    action; width clamped to 260–560 px and to at most 45 % of the window, default 360 px so
    it is narrower than the central chat):
    * **Import system prompt**: text search + tag chips over the library; each matching row
      shows name, tags and a preview with an **Import** button. Importing copies the prompt
      text into the editable system prompt field (highlights the source row, never modifies
      the library, not tied to the profile); the prompt can be edited on the fly and changes
      apply to the next message only.
    * **Parameters** (`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`,
      `max_tokens`): initialized from the profile's `options` when present, otherwise the
      adapter's schema defaults (`llama.cpp`: 0.80, 0.95, 40, 0.05, 1.0; `max_tokens` has no
      adapter default and starts unset/omitted from the request). `max_tokens` accepts
      1–1 000 000; leaving a field empty omits that parameter. Invalid values show an inline
      error and disable Send. **Reset defaults** restores the initial values. Overrides apply
      only to the current chat session and are **never written back to the profile JSON**.
  * **Central chat area**: bubbles (user on the right in the accent color, model on the left
    in a panel), multiline composer with a **Send** button, **New
    chat** (clears the conversation, keeps the current system prompt and parameters), **Stop**
    generation while streaming, status line and non-fatal error/warning notices. The message
    list auto-updates in place while deltas stream; closing the window clears the
    conversation and reopening starts empty with re-initialized parameters. **Cmd+Enter**
    (macOS) / **Ctrl+Enter** in the composer sends when the input is non-blank, parameters
    are valid and no response is streaming; plain Enter inserts a newline. All bubble texts
    (user, answer, thinking) are read-only selectable text inputs: drag to select,
    Cmd/Ctrl+A selects all and Cmd/Ctrl+C copies natively.
  * **Separate collapsible thinking**: model reasoning (`reasoning_content` / `reasoning`
    deltas) is collected apart from `content` deltas and shown above the answer inside the
    assistant message as a distinct panel with a clickable header (chevron + `Thinking · N
    chars` + Show/Hide, accessible as an expandable button). It starts expanded while the
    response streams and collapses when finished; clicking toggles it. Models without
    thinking output show no section, and thinking text is never merged into the answer
    bubble nor sent back as assistant `content` in the API history.
  * **Streaming** (`core/src/chat.rs`, Slint-free): minimal blocking HTTP/1.1 client over
    `TcpStream` (loopback, no TLS/proxy/auth) sends `POST http://host:port/v1/chat/completions`
    with `stream: true`, `model` = profile alias (`options.alias`, first entry of a
    comma-separated list) or, when absent, the first model id from `GET /v1/models`, and
    `messages` = optional system prompt (omitted when blank) + conversation history + the new
    user message. Only set sidebar parameters are included (`temperature`, `top_p`, `top_k`,
    `min_p`, `repeat_penalty`, `max_tokens`). Responses support HTTP chunked transfer encoding
    and content-length/close framing; an incremental SSE parser handles lines/events split
    across reads, `\r\n`, comments/`event:` fields, multi-line `data:`, OpenAI-style
    `choices[0].delta.content` (and non-stream `message.content`), llama.cpp
    `reasoning_content` / `reasoning` (emitted as separate `ThinkingDelta` events, counted
    for speed/TTFT), `finish_reason`, `usage.completion_tokens`,
    `timings`, error objects and `data: [DONE]`. Non-200 responses extract
    `error.message`; connection/HTTP/protocol errors are shown non-fatally in the chat window.
  * **Decode speed** per assistant response: when the backend sends llama.cpp `timings`
    (final SSE chunk: `timings.predicted_per_second`, or derived from `predicted_n` /
    `predicted_ms`), the bubble shows `NN.N tok/s · server timings`; otherwise the client
    computes an **estimated** speed = non-empty text deltas received ÷ time between the first
    and last token (TTFT excluded; needs at least two tokens), labelled
    `NN.N tok/s · estimated (client-side)`. Token count and TTFT (`prompt_ms` from the server
    when present, else request start → first token) are shown alongside. Stopped responses
    are marked `stopped` and keep their partial text and statistics.
  * **Stop / abort**: `ChatStream::cancel()` sets a shared flag and shuts the socket down so
    a blocked read returns immediately; the reader thread finishes with `Done { cancelled:
    true }` and the partial statistics. A dedicated 40 ms UI timer (running only while a
    response streams) drains the event channel into the conversation and bubbles.
  * **Profile stopped while chat is open**: the 500 ms runtime tick checks the attached
    profile/temporary process; if it is no longer running (stopped, killed, deleted, or a
    temporary profile re-keyed/registered), any active stream is cancelled and finalized as
    interrupted, the composer and Send are disabled, the status shows `Profile stopped` and a
    non-fatal error + warning explain that the profile stopped. If the same profile id runs
    again, the chat is re-enabled.
  * **Ephemeral**: messages, system prompt edits and parameter overrides exist only in memory
    (`core::chat::Conversation` in the controller); closing the window, switching workspace
    or leaving the workspace clears them. There is no persistence, export or disk write of
    chat data (the only disk activity is optional `system-prompts/` CRUD).
* **System prompt JSON** (`system-prompts/<id>.json`):

```json
{
  "schema_version": 1,
  "id": "strict-code-reviewer",
  "name": "Strict Code Reviewer",
  "tags": ["coding", "review", "english"],
  "text": "You are a strict senior code reviewer. ..."
}
```

### Saved JSON

`backends/<id>.json` (stable ids `llama.cpp` / `fermion`; legacy `llama.cpp@v1.1.1-dev`
is still accepted; `directory` is optional and empty means `PATH`)

```json
{
  "schema_version": 1,
  "id": "lab-llama-cpp",
  "name": "Lab llama.cpp",
  "adapter": "llama.cpp",
  "directory": "/path/to/llama.cpp/bin"
}
```

```json
{
  "schema_version": 1,
  "id": "fermion-0-3-45",
  "name": "Fermion (v0.3.45)",
  "adapter": "fermion",
  "directory": ""
}
```

`profiles/<id>.json` (keys in `options` follow the adapter schema; a key is written only when set)

```json
{
  "schema_version": 1,
  "id": "qwen3-5-4b-3d-coder",
  "name": "Qwen3.5 4B 3D Coder",
  "backend": "lab-llama-cpp",
  "model": "/path/to/workspace/models/qwen3.5-4b-3d-coder/Qwen3.5-4B-3D-Coder-Q4_K_M.gguf",
  "host": "127.0.0.1",
  "port": 8082,
  "options": {
    "alias": "qwen3.5-4b-3d-coder",
    "ctx_size": 65536,
    "n_gpu_layers": 99,
    "flash_attn": "on",
    "jinja": true,
    "mlock": true
  },
  "extra_args": []
}
```

`settings.json`

```json
{
  "schema_version": 1,
  "model_directories": ["/path/to/workspace/models"],
  "watcher_enabled": true
}
```

Relative paths in `directory`, `model` and `model_directories` are resolved against the workspace
root. Unknown fields in backends/profiles are rejected with a clear error; `extra_args` also
accepts a single string as a convenience. Files starting with `.` or not ending in `.json` are
ignored (which also hides atomic-write temp files). Runtime state (PID, uptime, errors) is never
persisted.

### llama.cpp adapter `llama.cpp@v1.1.1-dev`

Generated command (deterministic):

```
<llama-server> -m <model> --host <host> --port <port> [common options in schema order] [extra_args...]
```

Options (JSON key → CLI flag), in form and command-line order:

| Group | Key | CLI | Type / default |
|---|---|---|---|
| Server | `alias` | `-a, --alias` | string, unset |
| Server | `ctx_size` | `-c, --ctx-size` | int ≥ 0, default `0` |
| Server | `n_gpu_layers` | `-ngl, --n-gpu-layers` | int ≥ 0, unset (engine `auto`) |
| Server | `flash_attn` | `-fa, --flash-attn` | enum `auto`/`on`/`off`, default `auto`; JSON booleans accepted (`true` → `on`, `false` → `off`) |
| Server | `jinja` | `--jinja` / `--no-jinja` | bool, default `true` |
| Server | `reasoning_format` | `--reasoning-format` | enum `auto`/`none`/`deepseek`/`deepseek-legacy`, default `auto` |
| Server | `parallel` | `-np, --parallel` | int ≥ -1, default `-1` |
| Server | `threads` | `-t, --threads` | int ≥ -1, default `-1` |
| Server | `threads_batch` | `-tb, --threads-batch` | int ≥ -1, unset (same as threads) |
| Server | `batch_size` | `-b, --batch-size` | int ≥ 1, default `2048` |
| Server | `ubatch_size` | `-ub, --ubatch-size` | int ≥ 1, default `512` |
| Server | `mlock` | `-lm mlock` | bool, default `false` |
| Server | `metrics` | `--metrics` | bool, default `false` |
| Sampling defaults | `temperature` | `--temp, --temperature` | float 0–5, default `0.80` |
| Sampling defaults | `top_p` | `--top-p` | float 0–1, default `0.95` |
| Sampling defaults | `top_k` | `--top-k` | int ≥ 0, default `40` |
| Sampling defaults | `min_p` | `--min-p` | float 0–1, default `0.05` |
| Sampling defaults | `repeat_penalty` | `--repeat-penalty` | float 0–10, default `1.0` |

Semantics: a key present in `options` is emitted; an absent key leaves the engine default. The
UI shows effective defaults and only writes a key when it is set (returning a control to its
default removes the key again).

Lifecycle hooks (`Adapter::lifecycle`): health path `/health`, probe interval 2 s, probe timeout
1.5 s, startup timeout 120 s, stop grace 10 s (SIGTERM → wait → SIGKILL).

**Deviations from the letter of SPEC §7, forced by the installed binary (llama.cpp 1.1.1-dev):**

* `flash_attn` is a three-state enum (`-fa [on|off|auto]`) in this build; `-fa` without a value
  is rejected, so a boolean cannot be emitted. JSON booleans are still accepted for compatibility
  and normalized to `"on"`/`"off"` when the profile is saved from the UI.
* `mlock` emits `-lm mlock` instead of `--mlock`: the v1.1.1-dev `llama-server` binary answers
  `error: invalid argument: --mlock` (the lab's `scripts/serve.sh` uses `-lm mlock` as well).
* `temperature` default is `0.80` and `min_p` default is `0.05` in this build (llama.cpp defaults,
  matching `llama-server --help`).

### Memory footprint (measured on this Mac, release build)

* Watcher only: `cargo run --release -p llamanager-core --example watcher_rss -- <dir>` — RSS
  before watcher 5.9 MB, after start 7.5 MB (+1.6 MB, first-time FSEvents loading), after a
  debounced event +16 KiB; callback 434 ms after the write (400 ms debounce).
* Full app (D1) with a demo workspace and the editor open: RSS 103.1 MB with the watcher enabled
  vs 103.6 MB with it disabled — watcher cost within measurement noise (<0.5 MB).
* Full app (D2, release binary `target/release/llamanager`) started with a workspace containing
  a Local Backend and the Qwen profile (`LLAMANAGER_CONFIG_DIR=/tmp/llamanager-d2-config`,
  nothing started): RSS 99,104 KB ≈ **96.8 MiB**, 9 OS threads, idle CPU ~0 %. This is inside
  the 90–150 MiB target of SPEC §8. The supervisor adds one monitor thread per started process
  and no polling when idle; the 500 ms UI timer does a few map lookups and only writes UI
  properties when values change (uptime once per second). A loaded 4B model dominated by its
  own `llama-server` RSS (≈2.8 GB in the integration run with a 2K context), which is outside
  the app process.
* Full app (D3, release binary `target/release/llamanager`, 18.7 MB) started with a workspace
  containing a Local Backend + one saved profile while **two external processes** were already
  running (the exact profile command → adopted as the saved profile running, plus an unmatched
  command → adopted temporary profile, each with its liveness monitor thread): RSS 100,192 KB
  ≈ **97.8 MiB**, 10 OS threads (main + UI loop + 2 adopted monitors + framework threads),
  stable across a second reading 5 s later. Discovery allocations are transient (one scan at
  startup/refresh), the background tick only checks the temporary map, and no scanning or
  polling happens while idle. Inside the 90–150 MiB target.
* Full app (D4, release binary `target/release/llamanager`, 20.9 MB, macOS Apple Silicon) with a
  workspace containing the lab Local Backend, the Qwen3.5 4B profile (2K context) and two
  system prompts (`LLAMANAGER_CONFIG_DIR=<temp>`, bootstrap workspace in `<temp>`), measured
  with `ps -o rss= -p <app pid>`:
  * **main window only** (nothing started, idle): RSS 104,288–104,336 KB ≈ **101.8 MiB**,
    6 threads;
  * **chat window open with a real streamed response**: the app started the real
    `llama-server` (Qwen3.5 4B 3D Coder Q4_K_M, 2K context), opened the separate Chat window,
    edited `max_tokens` to 24 and sent a message; once the streamed assistant bubble was
    complete (2 bubbles, status `Ready`, no error): RSS **120,256–120,416 KB ≈ 117.4–117.5
    MiB**, 10 threads (main + UI loop + process monitor + chat reader thread + framework
    threads), stable across four readings over ~5 s. That is inside the 90–150 MiB target
    (+≈15.6 MiB over the main-window baseline for the second Slint window, its render
    surfaces, prompt library rows and conversation). The loaded 4B model's `llama-server`
    process used ≈2.88 GiB RSS (3,024,608 KB) — outside the app process, as expected.
  * Measurement method: because the chat window needs real user interaction, RSS was measured
    with a temporary release build whose `main.rs` contained a small timer-driven hook that
    invoked the same `Actions` callbacks a user triggers (select profile → Start → open Chat
    → set `max_tokens` → send); the hook was removed afterwards, the final release binary was
    rebuilt from the unmodified sources (same SHA-256 as the pre-measurement build) and its
    main-window RSS was re-checked (97.9 MiB without the hook). The reader thread and the
    40 ms chat timer only exist while a response streams; while idle the chat window adds no
    polling.

## Project layout

```
manager/
├── Cargo.toml            workspace (core + ui)
├── core/                 llamanager-core: UI-independent library (no Slint dependency)
│   ├── src/slug.rs       id validation, slugify, unique_id
│   ├── src/atomic.rs     atomic write (temp + fsync + rename)
│   ├── src/model.rs      LocalBackend, Profile, SystemPrompt, WorkspaceSettings (+ JSON serde)
│   ├── src/validation.rs ValidationIssue, host validation
│   ├── src/adapter/      Adapter trait (+ Lifecycle, VCG/version status, supports_chat, chat params, model source kind,
│   │   │                 process identity hook, option presets, parse_launch_spec / launch_spec), registry, option schema;
│   │   ├── spec.rs       canonical LaunchSpec, SpecValue, parse/command errors, path/host/extra-arg normalization
│   │   ├── llama_cpp.rs  llama.cpp (VCG v1.1.1-dev): schema, executable/PATH, command build, argv parser, lifecycle, legacy id
│   │   └── fermion.rs    Fermion (VCG v0.3.45): local downloaded language models, Neutrino-2 preset, schema/validation,
│   │                     command build/parse, interpreter process identity, lifecycle, chat params, local-only discovery
│   ├── src/metrics.rs    Fermion GET /api/status parser + compact metrics row formatter
│   ├── src/store.rs      workspace layout, loading, validation, CRUD (backends, profiles, system prompts, tag/search filter)
│   ├── src/chat.rs       D4: Slint-free OpenAI-compatible chat client — ChatParams, request builder, /v1/models fallback,
│   │                     SSE parser, llama.cpp timings, SpeedTracker estimate, chunked HTTP body decoding,
│   │                     stream_chat / ChatStream + cancel, in-memory Conversation state
│   ├── src/bootstrap.rs  OS config dir, bootstrap.json, default workspace proposal
│   ├── src/models_scan.rs recursive .gguf scan of model_directories
│   ├── src/watcher.rs    notify watcher + trailing-edge debounce
│   ├── src/process.rs    detached process supervisor: state machine, health polling, stop/restart, adopted processes
│   ├── src/discovery/    D3: OS process enumeration (macos.rs libproc+sysctl, linux.rs /proc, windows.rs CIM),
│   │   └── mod.rs        backend filtering, saved-profile matching, DiscoveryEngine::reconcile, temporary profiles,
│   │                     IP/port conflict detection
│   ├── src/port.rs       host normalization, occupied-port check, free-port proposal
│   ├── src/http.rs       minimal blocking HTTP status probe for local health endpoints
│   ├── tests/execution_integration.rs  real llama-server integration tests (D2 + D3 discovery/adoption/register/conflict + D4 streaming chat)
│   └── examples/watcher_rss.rs
├── tools/fake-llama-server/  test fixture binary (real executable: /health, /v1/models, streaming /v1/chat/completions with optional timings) used by headless D3/D4 UI tests
└── ui/                   llamanager binary (Slint)
    ├── ui/*.slint        theme, state/actions globals, widgets (incl. multiline TextArea), chooser, editor (runtime bar + Chat), temp (temporary profile detail + Chat), settings (+ system prompt CRUD + prompt editor), chat (separate ChatWindow: sidebar/import/params, bubbles, composer), dialogs, main
    ├── ui/icons/*.svg
    └── src/              main.rs, controller.rs (state + callbacks + runtime timer + port conflict + discovery/temp/register + prompt library + chat streaming/timer),
                          draft.rs (+ PromptDraft), view.rs (+ prompt rows/chat bubbles), ui_tests.rs
```

## Known limitations (D4)

D4 (system prompt library + chat):

* **Chat HTTP client** (`core/src/chat.rs`) is a minimal HTTP/1.1 client over plain TCP for
  local backends: no TLS, proxy, authentication, redirects or HTTP/2 (not needed for the
  loopback llama.cpp endpoint; remote/non-loopback hosts are not a goal). The full response
  body of a chat stream is processed incrementally; error bodies are capped at 64 KiB.
* **Conversation history is sent unbounded**: the whole conversation plus the system prompt is
  posted on every turn; there is no client-side token counting or automatic truncation to the
  model's context size (llama.cpp may reject or truncate an over-long prompt; use **New
  chat** to start fresh). Non-streaming tool/function calling, multi-modal content parts and
  `n_predict` are not used — requests use the OpenAI keys `model`, `messages`, `stream` and
  the six sidebar parameters (`max_tokens`, not `n_predict`).
* **Model fallback** (`/v1/models` when the profile has no `alias`/`served_model_name`) is
  resolved lazily in the reader thread at send time; the chat header shows
  `(first model from /v1/models)` rather than updating with the resolved id after the first
  send. The alias string is used verbatim (for a comma-separated llama.cpp alias list the
  first entry is used). The sidebar shows only the parameters declared by the runtime
  backend (llama.cpp six; Fermion `temperature`, `top_p`, `max_tokens`).
* **Estimated decode speed** counts every non-empty streamed text delta as one token and
  divides by the time between the first and the last token (TTFT excluded). It needs at least
  two deltas and a non-zero window, so a response delivered as a single chunk (or stopped
  after the first token) shows tokens/TTFT but no estimated speed. `reasoning_content`
  deltas go to the separate thinking section and are counted as generated tokens for
  speed/TTFT; `usage.completion_tokens` is
  displayed as the token count when the server sends it, but the estimated speed uses the
  received delta count. Server `timings` are preferred whenever present in the final chunk
  (or any chunk), using `predicted_per_second` or `predicted_n`/`predicted_ms`.
* **TTFT** is `timings.prompt_ms` when the server provides it, otherwise the client-measured
  time from request start to the first streamed token (which includes connection setup).
* **Stop generation** aborts the client socket; llama.cpp cancels the slot on disconnect. The
  partial text and statistics are kept in the bubble, marked `stopped` (speeds under 2 tokens
  are omitted). If the server ignores the disconnect, the slot is freed when the server
  notices; no further request is sent by this chat until Stop completes.
* **SSE parsing** expects standard blank-line-delimited `data:` events (OpenAI / llama.cpp
  format); comments (`:`), `event:`/`id:` lines are ignored, multi-line `data:` is joined with
  `\n`, and a malformed JSON `data:` line surfaces as a non-fatal chat error. Servers that
  send one `data:` line per event without blank-line separators are not supported.
* **Chat window lifetime**: the `ChatWindow` component is created lazily on first use and
  hidden (not destroyed) on close; closing clears the conversation, system prompt, import
  selection, errors and re-initializes parameters on reopen. Switching workspace or leaving
  to the chooser closes it. Closing the chat never stops the profile's process. If the
  attached process stops while the chat is open, streaming is cancelled and the chat stays
  open with a non-fatal error, disabled input/Send and status `Profile stopped`; it is
  re-enabled automatically only if the same profile id is running again (opening Chat again
  also resets it). A temporary profile that is registered or re-keyed while its chat is open
  is treated as stopped (its synthetic id disappears).
* **Splitter** drag uses `TouchArea` movement deltas; the width is clamped in the controller
  to 260–560 px and in Slint to at most 45 % of the window width (default 360 px, narrower
  than the central chat). The headless test invokes the same resize action instead of
  synthesizing a drag gesture; layout was reviewed in the screenshots.
* **Composer shortcut and selection**: plain **Enter** inserts a newline; **Cmd+Enter**
  (macOS) / **Ctrl+Enter** (other platforms; the Slint `control` modifier) sends via the
  same action as the **Send** button (ignored when the input is blank, parameters are
  invalid, the profile is stopped or a response is streaming). Bubble texts (user, answer,
  thinking) are read-only selectable text inputs copied one bubble at a time (no cross-bubble
  selection, no formatting/markdown); Cmd/Ctrl+A selects the whole bubble and Cmd/Ctrl+C
  copies it. No markdown rendering, token streaming animation or auto-scroll lock — new
  bubbles appear in a scroll view.
* **System prompt library**: tags are free-form comma-separated strings (trimmed to 48 chars,
  deduplicated case-insensitively on save; empty tags rejected on load from hand-written
  files). Search is case-insensitive substring matching where all whitespace-separated terms
  must appear in name, tags or text; tag chips match a whole tag case-insensitively. There is
  no import/export of prompt files beyond editing `system-prompts/*.json` directly (CRUD in
  Settings covers create/edit/delete). Importing a prompt in chat copies its text; deleting
  or editing the library entry afterwards does not change the chat text. A dirty prompt
  editor is not overwritten by an external reload (the dialog keeps what you typed), and
  saving while the edited file was deleted on disk recreates it under the same id.
* **Headless UI test scope**: native file dialogs are not involved in D4. The D4 flow uses
  the `fake-llama-server` fixture (deterministic echo replies; timing values are synthetic
  for the server-timings path, and the estimated path uses real inter-token delays); the real
  `llama-server` streaming chat is covered by the core integration test and was also
  exercised by the RSS measurement run of the real GUI.

D3 and earlier (unchanged):

* Discovery matches processes by **canonical executable path** of a configured Local Backend,
  so it only sees engines started from the exact `llama-server` file configured for a backend
  (a copy/symlink resolving to it is fine; another llama.cpp build is not). Processes of
  other users are ignored.
* The argv parser covers the flags of `llama-server` v1.1.1-dev listed above. Engine
  configuration through environment variables (`LLAMA_ARG_*`) is invisible to it: a process
  started with e.g. `LLAMA_ARG_PORT` but without `--port` is canonicalized with the built-in
  defaults and may not match a profile that sets the option explicitly.
* `-ngl auto`/`all` are accepted by the parser: `auto` is normalized to the default
  (omitted), `all` is kept as a string value, so it never equals an integer profile option.
  Registering such a process leaves `n_gpu_layers` unset (the saved profile then does not
  match until the flag is represented in `extra_args`).
* Extra/unknown arguments are normalized by grouping a flag with its following non-flag token
  and sorting those items by flag name (stable for repeated flags). This makes independent
  flags order-insensitive and `--flag=value` ≡ `--flag value`, but it cannot know whether an
  unknown flag takes multiple values or none; a lone positional value after a valueless
  unknown flag is grouped with it (consistently for profiles and processes).
* A process whose OS command line cannot be read at all is skipped; argument strings that are
  not valid UTF-8 are decoded lossily. On macOS `KERN_PROCARGS2` buffers up to 1 MiB cover
  normal command lines. A process is treated as dead when it is a zombie (already exited;
  relevant when its parent has not reaped it).
* Unparseable backend processes appear as temporary profiles with a best-effort sniffed
  `--host`/`--port` (for display and conflicts) and the raw command; they cannot be registered
  (Stop only), as required by SPEC §4.5.
* Uptime of adopted processes uses the process start time reported by the OS (second
  precision on macOS/Linux); if it is unavailable the uptime starts when the process is
  adopted. Restart of an adopted process loses the external process's original exit status
  (the replacement is a normal supervised child).
* If two saved profiles are identical and only one process runs, the first by id is shown
  running (claimed ids/pids prevent double attribution); a second identical process claims the
  next identical profile, and further ones become temporary profiles.
* Conflicts use the configured/effective **host strings** after normalization
  (`localhost` ≡ `127.0.0.1`); wildcard binds (`0.0.0.0`, `::`) are not treated as equal to
  loopback, per SPEC §4.6 ("other IPs remain distinct"). A registered temporary profile on the
  same `host:port` as another saved stopped profile simply becomes another saved profile (the
  conflict rule only involves temporary profiles).
* The port-conflict dialog still treats non-llama-server listeners (or processes of other
  backends) as an "unknown process"; only processes matching a configured Local Backend
  executable are discoverable and named.
* An app restart in the same process cannot be tested for process reaping of the old
  supervisor in the headless UI test (Slint callbacks keep the old controller alive in the
  test process); the D3 core integration test covers "new core instance discovers the running
  process" directly and the UI test covers a new window/controller instance discovering a
  process started before it.
* Windows process discovery (PowerShell CIM query) compiles for Windows by design but has not
  been exercised on the macOS validation machine; Linux discovery (`/proc`) is implemented and
  unit-tested only for the platform-independent helpers on macOS.
* Native file/folder pickers (`Browse…`, `Add Folder…`, `Change Workspace…`) are OS dialogs and
  are therefore not exercised by the automated headless tests; their results feed the same
  controller paths that the tests cover (path fields can also be typed directly).
* Start is enabled only for saved, clean profiles (save or revert unsaved edits first); Restart
  is offered in `running` and `error` states, Start in `stopped` and `error`, Stop in
  `starting`, `running` and `error` (clearing the error).
* The port check and proposal probe the local machine (`host` resolved from the profile,
  `localhost` ≡ `127.0.0.1`); a host that is not a local interface is accepted by the check and
  then fails at spawn/bind time with a non-fatal error state.
* Detachment and signals are implemented for Unix (`setsid`, process-group `kill`) with a
  Windows abstraction (`DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP`, `taskkill`) that has not
  been exercised yet; macOS is the validated platform.
* Native file/folder pickers (`Browse…`, `Add Folder…`, `Change Workspace…`) are OS dialogs and
  are therefore not exercised by the automated headless tests; their results feed the same
  controller paths that the tests cover (path fields can also be typed directly).
* Slint's `ScrollView` shows its scrollbar only while scrolling (overlay style), like the
  standard Fluent widgets.
