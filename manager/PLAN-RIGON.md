# PLAN-RIGON — Decoupled agent bridge and `rigon` CLI

> Development plan for the `rigon` (Rig On) task CLI and the final agent decoupling.
> Date: 2027-01-01. Status: implemented (P1–P4).

## 1. Decisions and ground rules

- **Profiles stay in llamanager**: the CLI does not invent its own provider/model
  configuration. It reads the same workspace (`profiles/`, `backends/`, `agents/`,
  `agent-sessions/`) and the same runtime profile model as the desktop app.
- **Engine ownership**: `llamanager-agent` owns the Rig loop, tools, approval policy,
  sub-agents, events, model resolution and the agent session domain (schema + store).
- **Domain ownership**: `llamanager-core` owns workspace layout, profiles/backends,
  adapters, runtime processes/discovery and produces a neutral resolved runtime target.
- **Generic persistence only**: a small neutral helper owns atomic file writes; core and
  agent decide *what* they store, not *how* bytes are written.
- **The bridge is an adapter, not a dumping ground**: it translates a resolved runtime
  target + options into `AgentConfig` (and exposes the session directory). It has no
  state, no UI, no process ownership, no event loop. GUI and CLI both call it so they
  cannot drift on dialect/model/defaults.
- **CLI scope for now**: launch agentic tasks only (`rigon`). No profile management
  subcommands, no interactive REPL, no remote-profile implementation yet (only the
  target kind is modelled for future use).
- **Permissions**: no `--approval` argument. Default is `ask always`; passing `--allow`
  switches to allow-all. `conservative` is not exposed by the CLI.
- **Profile vs model**: `--profile` is the primary selector; no `--model` flag.
- **Local vs remote**: all current profiles are local. `--force-on` only applies to
  local targets; a future remote target cannot be force-started.

## 2. Macro deliverables

| ID | Deliverable | Result | Status |
|---|---|---|---|
| **P1** | Agent domain cleanup and decoupling | `llamanager-agent` no longer depends on `llamanager-core`; owns session store, model resolution, defaults, configurable limits; `tools` private; UI updated | ✅ |
| **P2** | Bridge adapter crate | `llamanager-bridge` exposes pure profile/runtime → `AgentConfig` translation + session directory; GUI uses the shared contract | ✅ |
| **P3** | `rigon` CLI | New `manager/cli` crate with binary `rigon`: profile selection, workspace/workdir, prompt input, `--force-on`/`--stop-after`, `--tools`, `--allow` (default ask always), `--format text|json|jsonl`, sessions, timeout, exit codes | ✅ |
| **P4** | Tests, docs and verification | Unit/integration tests for bridge/session/CLI, docs (`RIGON.md`, harness docs updated), workspace test suite and live smoke against a real local profile if available | ✅ |

---

## P1 — Agent domain cleanup and decoupling

**Work**

- Add neutral `manager/persist` (`llamanager-persist`) with atomic write helpers used by
  core and agent.
- Move `agent_store` from `core` to `llamanager-agent::session`:
  - neutral `AgentSessionFile` / `AgentTranscriptEntry` schema (same JSON fields for
    compatibility, no UI-only `thinking_streaming` persisted);
  - store functions take the **sessions directory** as a parameter (no hardcoded workspace
    layout); ids, titles, schema version, rename/delete/load/list live in agent;
  - keep schema v1 compatibility with existing files.
- Move `resolve_model` (`GET /v1/models` fallback) into `llamanager-agent`; remove the
  `llamanager-core` dependency from `agent/Cargo.toml`.
- API cleanup: make `tools` private and re-export only `ApprovalDecision`, `ApprovalMode`,
  `SubagentPreset`; remove unused `schemars`/`derive` dependency; add
  `DEFAULT_SYSTEM_PROMPT`; add optional `max_tokens`, `max_depth`, `terminal_enabled`,
  `approval_mode` to `AgentConfig` (defaults preserve current behaviour; 32768 max tokens).
- Update UI controller imports/mapping to the agent session module; UI keeps presentation
  mapping and UI-only state.

**Exit criteria**

- `cargo tree -p llamanager-agent` contains no `llamanager-*` app crate (except neutral
  persistence).
- Agent crate tests (engine, tools, sub-agents, session store) pass.
- Existing session JSON files still load; UI compiles and its tests pass.

---

## P2 — Bridge adapter crate

**Work**

- New crate `manager/bridge` (`llamanager-bridge`), depending on core + agent.
- Pure functions/types:
  - `TargetKind` (`Local`, future `Remote`) and `ProfileTarget`/resolution helpers;
  - `model_alias_for_profile(profile, adapter)` (Fermion `served_model_name`, first
    `alias`, else `None`);
  - `agent_config_for_profile(...) -> AgentConfig` (endpoint, model, dialect, workspace
    jail, prompt, limits, policy);
  - `session_store_dir(workspace_root) -> PathBuf`;
  - `default_agent_options()` (system prompt, max turns, policy defaults).
- No state, no Supervisor, no UI types, no event handling.
- UI controller uses the bridge for session directory and agent config construction where
  applicable.

**Exit criteria**

- Bridge unit tests cover dialect/model alias mapping and session dir.
- UI uses the shared helpers for its agent integration; no Rig types leak into UI.

---

## P3 — `rigon` CLI

**Work** — new crate `manager/cli` (`llamanager-cli`, `[[bin]] name = "rigon"`).

- Manual/clean argument parser with `--help`/`--version`.
- `-p, --profile <id>` required; `--llmg-workspace <dir>` (default env/bootstrap workspace);
  `--workdir <dir>` (task jail, default cwd).
- Prompt: positional, `-`/stdin, or `--prompt-file <path>`.
- `--system <text>` / `--system-file <path>`.
- `--tools <csv>` allowlist; default all tools (read_file,list_dir,search_files,write_file,edit_file,ask_user,terminal,task);
  `all` allowed; `terminal` enables terminal opt-in; `task` enables sub-agents.
- Permissions: default `ask always`; `--allow` = allow-all. No `--approval` argument, no
  conservative mode. Interactive approval prompt on TTY; in non-TTY approval requests are
  denied back to the model with a clear reason. `ask_user` answered interactively on TTY,
  otherwise a non-interactive refusal is returned.
- `--force-on`: local profile off → start via core Supervisor from the profile's launch
  spec, wait until healthy, leave running by default. Already healthy at the profile
  address → treat as running. Port occupied but unhealthy → error. Remote target →
  `--force-on` error.
- `--stop-after`: stop the profile at exit (only meaningful for local profiles).
- `--max-turns <n>`, `--timeout <secs>`, cancellation on Ctrl-C (best effort), overall
  timeout via worker + cancel.
- Sessions: default ephemeral; `--save` creates a session file; `--session <id>` resumes
  existing history and updates that file on completion. CLI writes minimal transcript
  entries (user/assistant) + full Rig history.
- Output:
  - `--format text` (default): final assistant text to stdout, diagnostics to stderr;
  - `--format json`: final `{ok, text, error?, session_id?}` object;
  - `--format jsonl`: one JSON event per line (`text_delta`, `thinking_delta`,
    `tool_call`, `tool_result`, `approval_request`, `question`, `done`, `error`);
  - `--verbose` shows tool/thinking progress on stderr in text mode.
- Exit codes: 0 ok, 1 agent/task error, 2 usage/config/profile (including stopped without
  `--force-on`), 3 runtime lifecycle/startup error, 4 timeout/cancelled.

**Exit criteria**

- `rigon --help` documents the surface.
- `rigon -p <profile> "..."` works headless with `--format text|json|jsonl`.
- Off profile without `--force-on` exits 2 with actionable message.
- `--allow` enables writes under `--tools ...`; default ask-always denies non-TTY
  approvals without hanging.
- `--save`/`--session` round-trip history in the agent session store.

---

## P4 — Tests, docs and verification

**Work**

- Bridge tests; CLI integration tests with a fake OpenAI server and a temp workspace
  (profile/backend files) covering: off-profile error, read-only JSON/text, JSONL events,
  `--allow` + write tool, session save/resume, `--force-on` error on invalid target.
- Docs: `manager/docs/RIGON.md` (usage, flags, exit codes, OpenCode examples, security
  notes), update `RIG-AGENT-HARNESS.md` (session storage moved to agent, bridge), README
  mention.
- Run `cargo test --llmg-workspace`; live smoke against a running local profile if available.

**Exit criteria**

- Full workspace test suite green.
- `rigon` usable from OpenCode as a bounded task command; docs match implementation.
