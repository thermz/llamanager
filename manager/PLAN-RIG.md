# PLAN-RIG — In-app agentic harness based on Rig

> Deliverable-based plan for the Rig-powered agentic harness of llamanager.
> Date: 2026-12-31. Status: approved — implementation complete (D5–D9).
> Scope: **Rig-based harness only** (not Collider/Pi, not the Rig coding-agent CLI/TUI).

## 1. Decisions and ground rules

- **Rig version**: start from the stable `0.47.2` (`=0.47.2` pin), with
  `default-features = false` and only the needed features (`agent`, `reqwest`,
  `rustls`, `derive`). Do not pull `rig-cli`, `rig-harness`, `rig-ecs` or Bevy.
- **No Collider / Pi**: the harness is built into llamanager; there is no external
  harness process or sidecar.
- **Version boundary**: a new workspace member `manager/agent`
  (`llamanager-agent`) is the only crate that knows Rig. `core` and `ui` never
  import Rig types.
- **Runtime compatibility**: the agent talks to the OpenAI-compatible endpoint of
  the running profile. llama.cpp uses the Rig `llamacpp` dialect; Fermion and
  MLX-VLM use an OpenAI-compatible client with an explicit `base_url`.
- **Tool set**: initial tools are file/workspace tools plus `ask_user`, the
  opt-in `terminal`, and sub-agents exposed as a `task` tool.
- **Session history**: simple JSON files in the workspace (`agent-sessions/`),
  no database, no server-side store. Atomic writes, errors non-fatal.
- **Async boundary**: Rig runs on a dedicated worker thread with a tokio
  current-thread runtime; events cross to the Slint UI through a channel drained
  by a UI timer, following the existing Chat pattern.
- **Rust MSRV**: bump `rust-version` from `1.85` to `1.97.1` (Rig's MSRV; the
  development machine already runs 1.100.1).

## 2. Deliverables summary

| ID | Title | Result for the user | Depends on | Status |
|---|---|---|---|---|
| **D5** | Rig engine and first Agent Window | From a running profile I open Agent, converse with streaming text/thinking and read-only workspace tools | — | ✅ |
| **D6** | Full tool set, policy, approvals, terminal and ask_user | The agent can write/edit files with diff preview, run commands opt-in, ask structured questions, under approval policy | D5 | ✅ |
| **D7** | Sub-agents as a tool (`task`) | The main agent delegates work to isolated sub-agents and receives results; nested activity is visible | D6 | ✅ |
| **D8** | File-based session history and resume | Sessions are auto-saved as JSON in the workspace; list, rename, delete and resume after restart | D7 | ✅ |
| **D9** | Hardening, runtime matrix and polish | Stable and documented across llama.cpp, Fermion and MLX-VLM with regression coverage | D8 | ✅ (live runtime probes documented as manual checklist) |

```text
D5 ──► D6 ──► D7 ──► D8 ──► D9
```

D5 is the riskiest deliverable because it includes the per-runtime tool-calling
verification. D6 precedes D7 because sub-agents must inherit the same tool
policy and approval path. D8 follows D7 so the session format already includes
tool calls and nested sub-agent events and does not need a second schema draft.

---

## D5 — Rig engine and first Agent Window

**Goal**: prove the Rig engine end to end inside the app with the safe,
read-only tool set, and close the tool-calling uncertainty for all runtimes.

**Scope**

- New crate `manager/agent` (`llamanager-agent`):
  - public, Slint-free API: `AgentSession`, `AgentEvent`
    (`TextDelta`, `ThinkingDelta`, `ToolCallStarted`, `ToolCallArgsDelta`,
    `ToolResult`, `TurnDone`, `Error`), `cancel()`, channel receiver;
  - model factory from a running profile (host, port, model/alias resolution
    like Chat) for llama.cpp, Fermion and MLX-VLM;
  - worker thread with a tokio current-thread runtime and Rig
    `run_channel`/stream event conversion;
  - read-only tools `read_file`, `list_dir`, `search_files` confined to the
    workspace, with path canonicalisation and symlink/traversal rejection;
  - turn limits, cancellation and basic error mapping.
- Adapter capability declaration `supports_tools()` and a per-runtime
  tool-calling verification (fake server automatic test plus manual checklist:
  llama.cpp with `--jinja`, Fermion, MLX-VLM with its tool parser).
- First Agent Window in Slint: open from a running profile, header with profile
  and model, timeline with user/assistant bubbles, collapsible thinking, tool
  cards with arguments and result, Stop button, disabled state when the profile
  is not running. Ephemeral session, like Chat.
- MSRV bump (`rust-version = "1.97.1"`).

**Acceptance / exit criteria**

- Fake server: text, thinking, tool call and tool result arrive as distinct
  events; Stop mid-turn ends the run without deadlock.
- At least one real runtime completes: prompt → `read_file`/`list_dir` tool
  call → final answer, visible in the UI.
- An attempt to read outside the workspace (including `..` and symlinks) is
  rejected.
- Tool-calling matrix documented for the three runtimes with outcome and limits.
- Profile stopped → Agent disabled; Stop during generation works; existing Chat
  is unaffected.

---

## D6 — Full tool set, policy, approvals, terminal and ask_user

**Goal**: the agent can modify the workspace and execute approved commands,
always under an explicit, visible policy.

**Scope**

- Tools added: `write_file`, `edit_file`, `ask_user`, `terminal` (disabled by
  default, opt-in per session); optional `delete_file` behind approval. Reuse
  `rig-tools` (`Workspace`, `Local`, `Shell`, diffs, spill, process groups)
  inside our wrappers.
- Per-session policy: workspace/cwd, enabled tools, approval mode (default
  conservative: ask for writes and terminal; alternatives "ask always" / "ask
  outside workspace" / "allow"); saved with the session.
- Approval flow: async tool wrapper emits `ApprovalRequest` to the UI and waits
  for `allow once / allow for session / deny`; a denial becomes a tool result
  for the model. Never block the UI thread; cancelling the turn resolves pending
  waits.
- `ask_user`: structured question with options/free text; the turn waits for
  the answer or cancellation.
- Terminal: streaming output, timeout, process-group kill, truncated/spilled
  output, mandatory approval unless policy explicitly allows it.
- Diff preview before `write_file`/`edit_file` (using `rig-tools` overlay and
  changed-file reporting).
- UI: richer tool cards (command, exit code, diff, collapsible output),
  approval cards and question cards in the timeline.

**Acceptance / exit criteria**

- Fake-server scenario: read, propose edit with diff, approve/deny, write, run
  an approved command, ask the user a question.
- Jail: writes outside the workspace, traversal and symlinks rejected; tests on
  Unix and Windows fallback.
- A denied approval does not break the turn: the model receives the reason and
  can adapt.
- Stop during approval/question/terminal closes everything and kills child
  processes.
- Terminal disabled → not offered to the model at all.

---

## D7 — Sub-agents as a tool (`task`)

**Goal**: the main agent delegates to isolated sub-agents and receives their
results, with visible nested activity and bounded recursion.

**Scope**

- `task` tool available to the main agent: creates a child Rig agent with a
  clean context, preset or generic system prompt, a subset of tools and its own
  `max_turns`, then exposes it through `Agent::into_tool()` / a `DynamicTool`
  wrapper.
- Presets loaded from workspace `agents/<id>.json` (`schema_version`, `name`,
  `description`, `system_prompt`, `enabled_tools`, `max_turns`); if no preset
  is named, a generic worker inherits the parent's system prompt/policy.
- Limits: maximum sub-agent depth (default 1, no recursion unless explicitly
  enabled), turn/time caps; sub-agents do not get their own saved sessions,
  their activity belongs to the parent session timeline.
- Nested events: every event carries `agent_path`/`agent_id`; UI shows an
  expandable `task` card with a sub-timeline of thinking and tool calls.
- Inheritance: same workspace, same policy and approval routing (approvals from
  a sub-agent arrive on the same UI, labelled); cancelling the parent cancels
  all children.
- Model: same running profile as the parent for the POC; the preset structure
  is ready for a per-preset model override later.

**Acceptance / exit criteria**

- Fake model: orchestrator calls `task("researcher", ...)`, the sub-agent uses
  `read_file`, returns a result, the orchestrator answers. Nested events visible
  and attributed.
- With depth 1, a sub-agent does not see (or cannot call) `task`.
- Stopping the parent terminates children and their pending waits/processes.
- Consecutive `task` calls do not share context; an invalid preset in `agents/`
  yields a non-fatal error or generic worker with a clear message.

---

## D8 — File-based session history and resume

**Goal**: agent sessions are saved automatically to the workspace; after a
restart the user can list, rename, delete and resume them.

**Scope**

- Workspace folder `agent-sessions/<id>.json`, one file per session, atomic
  writes (reusing the existing store/atomic helpers), non-fatal errors like
  other workspace configs.
- Schema v1: `schema_version`, `id`, `title` (from first prompt, renameable),
  `created_at`/`updated_at`, profile/runtime/model snapshot, `system_prompt`,
  parameters and policy, canonical transcript for rendering (messages,
  thinking, tool calls/results, sub-agent events) plus serialized Rig state
  (`AgentRun`/history) for resume.
- Saving at the end of each turn and on stop; a crash mid-turn keeps the last
  consistent state. Validate compatibility between transcript and Rig state.
- Resume via `Agent::resume(run)` when session, schema, tools and profile are
  compatible; if the profile is not running or tools changed, open read-only
  with a warning and allow starting a new turn from there. No DB, no complex
  migrations.
- UI: session list in Agent Window/sidebar (title, date, profile, model), New
  session, open, rename, delete with confirmation; corrupted file reported but
  does not block the list.
- Integrate `agent-sessions/` with the existing watcher/refresh without
  changing existing config layout.

**Acceptance / exit criteria**

- Two turns with tool calls and a sub-agent → close the app → reopen: session
  listed, full timeline shown, continuation with a follow-up prompt works.
- Atomicity: temp file + rename; corrupted or unknown-schema JSON does not crash
  the app.
- Rename/delete update the file; no DB and no files outside `agent-sessions/`.
- Very long session: resume works while the model fits the context; beyond the
  limit a clear error is shown (compaction deferred).

---

## D9 — Hardening, runtime matrix and polish

**Goal**: stable, documented harness across the three runtimes with regression
coverage.

**Scope**

- Final tool-calling matrix: llama.cpp (`--jinja`, tools chat template,
  streaming), Fermion (`tools`/`tool_choice`, tolerant parser, sampler
  profiles), MLX-VLM (MiniCPM5 tool parser and others); document incompatible
  models/templates and the UI message.
- Recovery from malformed/truncated tool calls, `max_turns`, context limits,
  per-session sampling parameters; UX parity with Chat where sensible (decode
  speed, thinking, stop).
- Lifecycle robustness: profile stopped/restarted mid-session, unreachable
  endpoint, app close during a turn or approval wait.
- Security review: workspace jail (paths, symlinks, mounts/Windows), approval
  policy, no secrets in session files/events.
- Tests, clippy, RAM measurement, updates to `SPEC.md`/`PLAN.md`/`README.md` and
  VCG notes; CI with MSRV 1.97.1.

**Acceptance / exit criteria**

- At least one real profile per runtime completes: read, approved edit, approved
  command, user question, sub-agent, save and resume.
- All automatic fake-server tests green; no regression on Chat, Discovery,
  metrics.
- Behavior documented and a clear message for models/runtimes without reliable
  tool calling.

---

## Explicit non-goals of this series

Collider/Pi adapters, databases, the Rig harness/ECS plugin system, MCP client,
the Rig CLI/TUI, automatic context compaction, cost/budget/telemetry plugins,
multi-provider model routing (only the factory/preset hook is prepared), and
persistence of thinking beyond what rendering needs.
