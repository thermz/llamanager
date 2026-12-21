# PLAN — llamanager

> Deliverable-based development plan for the app described in [SPEC.md](SPEC.md).
> Date: 2026-12-21. Status: approved.

## 1. Approach

- **4 deliverables**, in sequential order. Each one leaves the app in a
  **consistent and usable** state (launchable, with no broken features or incoherent
  placeholders).
- The **Chat is the last deliverable** (D4), together with the system prompt library.
- Each deliverable includes: implementation, automated tests where appropriate, manual
  verification, and a RAM usage check.
- Stack: **Rust + Slint**, app code in `llamanager/manager/` (crates `core` + `ui`).
- D1 prerequisite: installing the Rust toolchain (`rustup`) and Slint build dependencies.

### Dependencies and main areas

```
D1 Configuration ──► D2 Execution ──► D3 Discovery/Adoption ──► D4 System Prompt + Chat
```

## 2. Deliverables summary

| ID | Title | Result for the user | Depends on |
|---|---|---|---|
| **D1** | Foundations, workspace, Local Backends, Profiles and command preview | I can configure backends and profiles and see the generated command; the app is ready for execution | — |
| **D2** | Process execution | I can start/stop/restart profiles, see status/PID/uptime, and handle port conflicts | D1 |
| **D3** | Process discovery, adoption, temporary profiles and conflicts | I regain control of already-running models after a restart and register external processes | D2 |
| **D4** | System prompt library and Chat | I can test models from the chat with streaming, parameters and importable system prompts | D3 |

---

## D1 — Foundations, workspace, Local Backends, Profiles and command preview

**Goal**: launchable app with all configuration manageable and the launch command
visible, without launching processes yet.

**Scope**

- Rust project scaffolding (crates `core` and `ui`), Slint dark theme, app name
  `llamanager`, English UI, master-detail layout.
- Bootstrap config in the OS config directory; **first launch** with workspace choice
  (default: the app/llamanager directory); workspace change from settings with
  confirmation and full refresh.
- Workspace layout: `backends/`, `profiles/`, `system-prompts/`, `settings.json`.
- JSON config store with `schema_version`, validation, non-fatal errors, atomic writes;
  `settings.json` with `model_directories` and `watcher_enabled`.
- Refresh: manual button + watcher (`notify`) with debounce, disableable; verify watcher
  RAM usage.
- Adapter registry with the **llama.cpp adapter** (v1): identity/version, resolution of
  `llama-server`/`llama-server.exe` from the directory, Local Backend validation.
- CRUD **Local Backends** (name, adapter from the `engine (version)` dropdown, directory).
- CRUD **Profiles**: name, backend, `.gguf` model (file picker + quick list from
  `model_directories`), host, port, common options form generated from the adapter
  schema, `extra_args` editor, validation.
- Live **command preview** + Copy button.
- Profiles in `stopped` state; Start/Stop/Chat buttons not active yet (or absent).

**Acceptance / exit criteria**

- The app launches on macOS, asks for the workspace on first launch, remembers it, allows
  changing it with a full refresh.
- I can create/edit/delete Local Backends; with a directory lacking the executable,
  validation reports the error.
- I can create/edit/duplicate/delete profiles; the generated JSON is valid and reloadable;
  the command preview matches expectations (compared with the lab's `serve.sh` for a
  sample profile).
- Editing a file in `profiles/` or `backends/` is detected by the watcher (or manual
  Refresh) without restarting; an invalid file is reported without crashing.
- RAM measured in line with the target; no webview.

---

## D2 — Process execution

**Goal**: the app becomes the operational dashboard for models: start, stop, restart,
status, port.

**Scope**

- Process supervisor (`core`): **detached** spawn of the child with the adapter's argv,
  null stdio, PID handling, state
  `stopped/starting/running/stopping/error`, exit code on abnormal exit.
- Health polling (about 2 s) through the adapter probe; transition
  `starting → running`; startup timeout (llama.cpp: 120 s).
- Graceful stop: adapter strategy + 10 s timeout + forced kill; Restart.
- **App close**: no termination of children; verify processes stay alive.
- Occupied port check before Start: identify the occupier (saved profile, known process
  or unknown) and **blocking dialog** proposing a free port; update the profile only after
  confirmation.
- Dashboard: state, PID, uptime, port; periodic updates.
- Chat button still inactive (comes in D4).

**Acceptance / exit criteria**

- I start a llama.cpp profile (e.g. `qwen3.5-4b-3d-coder`): state `starting` → `running`,
  correct PID and uptime, `/health` responds.
- Stop: process terminated, state `stopped`; Restart works.
- Occupied port: Start blocked, dialog with occupier and free port proposal; confirm
  updates the profile and starts; cancel changes nothing.
- I close the app with active models: processes remain running (verify with `ps`/`curl`).
- Forced process exit (external kill): state moves to `error`.
- Unit tests for state machine and port check; RAM verified.

---

## D3 — Process discovery, adoption, temporary profiles, conflicts

**Goal**: full resilience: the app finds and correctly displays everything already
running.

**Scope**

- Per-OS process scanning (macOS/Linux/Windows; current user only), filtered by the
  executables of configured Local Backends.
- **Command-line parser** in the llama.cpp adapter → **canonical LaunchSpec** (short/long
  aliases, `--flag=value`/`--flag value`, booleans, normalized defaults, extra args
  included).
- Full canonical comparison with the LaunchSpecs of saved profiles:
  - match → running profile (PID, uptime, host:port);
  - no match → **temporary profile** with deduced data.
- **Temporary profiles**: dashed row/`Temporary` badge, Stop and **Register** actions
  (pre-filled dialog → saves `profiles/<id>.json`); unparseable processes shown as
  temporary profiles with raw command, Stop only.
- **IP/port conflict**: normalization `localhost` ≡ `127.0.0.1`, other interfaces
  distinct; light yellow highlight + ⚠️ on both rows (active temporary profile and stopped
  saved profile).
- Integration with manual refresh/watcher and with D2 (Stop/Restart also on adopted
  processes; Start of a profile conflicting with an existing process).
- Unit tests for parser, canonicalization and host/port normalization.

**Acceptance / exit criteria**

- I start a `llama-server` process outside the app with a command identical to a profile:
  at app startup (or refresh) it shows as that profile running, with PID and port.
- I start a non-matching external process: it shows as a dashed temporary profile; Stop
  works; Register creates the JSON and the profile becomes saved/running.
- External process with the same `host:port` as a stopped saved profile: both rows yellow
  + ⚠️; the conflict disappears once the overlap is resolved.
- App restart after D2: active models left running are adopted correctly.
- Double start with duplicate/identical profile: deterministic behavior (match on the
  first by id, no crash).

---

## D4 — System prompt library and Chat (last deliverable)

**Goal**: complete the app with interactive model testing.

**Scope**

- **System prompt library**: CRUD in settings (name, tags, text), saved under
  `system-prompts/<id>.json`, search and tag filter.
- **Chat window** (separate, from the Chat button on a running profile, including
  temporary ones if supported):
  - **resizable left sidebar** (splitter), narrower than the central chat:
    - import from the library with text search and tag filter (import copies the text, does
      not modify the library), large textarea editable on the fly;
    - parameters `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `max_tokens`
      with defaults from the profile (or adapter defaults) and Reset defaults button;
      session-only overrides;
  - central chat area with bubbles (user right, model left), input, Send, New chat, stop
    generation;
  - **SSE streaming** on `/v1/chat/completions` with `model` = alias;
  - **decode speed** per response: server `timings` if available, otherwise client-side
    calculation (tokens/decode time excluding TTFT), marked as estimated;
  - **ephemeral** conversation (in memory, cleared on close);
  - handling a profile stopped during chat (input disabled/error).
- No log capture, no chat persistence, no prompt export.

**Acceptance / exit criteria**

- From a running llama.cpp profile I open Chat, import a system prompt filtering by tag,
  edit it on the fly and send a message: streamed bubble response.
- The displayed decode speed matches the server timings (within tolerance); when the model
  does not expose them or they are missing, the estimated speed is shown.
- Changing temperature/top-k/max tokens changes the request; Reset restores defaults; the
  profile JSON is not modified.
- Closing the window clears the chat; reopening shows an empty chat.
- Test with a real server (e.g. `qwen3.5-4b-3d-coder`): full functionality; RAM measured
  with the chat open.

---

## 3. Cross-cutting activities

- **Testing**:
  - Rust unit tests for config store/validation, command-line parser, canonical
    LaunchSpec/fingerprint, host/port normalization, state machine, speed calculation;
  - integration tests with a real `llama-server` (start/stop/health, adoption, streaming
    chat) using small models already present;
  - manual UI verification for each deliverable;
  - RAM measurement (Activity Monitor / `ps` RSS) at each deliverable.
- **Quality**: no panics on external input; errors shown in the UI; atomic JSON writes;
  `core` code with no dependency on Slint.
- **Documentation**: update `manager/README.md` with build/run instructions and status at
  each deliverable; SPEC as reference.

## 4. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Slint ergonomics for complex forms/tables | UI delay | Minimal styling; custom widgets where needed; Avalonia fallback only if blocking. |
| Filesystem watcher heavy or unreliable | RAM/robustness | Measure in D1; settings toggle; fallback to manual Refresh only. |
| Parsing llama.cpp command lines (aliases, defaults, flags) | False temporary profiles/conflicts | Parser tested against real cases from the lab; `extra_args` preserved; versioned adapter. |
| Process discovery differs on Windows/Linux | Portability | OS abstraction in core; macOS validation then Windows/Linux; tests on real processes. |
| Detached processes/stop on Windows | Orphan or unstopped processes | Detached creation and stop via adapter with dedicated test during Windows phase. |
| Memory under pressure (large models in RAM during tests) | Skewed RAM measurements | Test with small models; stop unneeded servers before verification. |
| Chat timings unavailable in streaming | Missing speed | Client-side fallback calculation labelled "estimated". |
| Workspace/refresh in flight | Data loss or inconsistent state | Full refresh with confirmation; atomic writes; no impact on processes. |
