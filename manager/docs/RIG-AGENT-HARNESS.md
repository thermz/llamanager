# Rig agent harness (D5–D9, PLAN-RIGON)

The in-app agentic harness of llamanager is built on **Rig 0.47.2** (`rig` crate with
`default-features = false`, features `agent`, `reqwest`, `rustls`). It lives in the
workspace crate `manager/agent` (`llamanager-agent`), which is UI-free and has no
dependency on `llamanager-core`: it owns the Rig loop, tools, policy, model resolution and
the agent session domain. `manager/bridge` (`llamanager-bridge`) is the stateless adapter
that translates a llamanager runtime profile/target into an `AgentConfig` and exposes the
shared session directory; `manager/cli` (`rigon`) is the task CLI using the same bridge.

## Architecture

```text
Slint AgentWindow (ui/ui/agent.slint)
        │ Actions / App properties, 40 ms timer draining a channel
llamanager-bridge (manager/bridge, stateless adapter)
  ├── profile/target → AgentConfig (dialect, model alias, workdir, options)
  ├── sessions_dir(workspace) / presets_dir(workspace)
  └── TargetKind (Local now, Remote future)
        │
        ▼
llamanager-agent  (manager/agent; no dependency on core/UI)
  AgentSession thread + tokio current-thread runtime
  ├── model factory: Chat Completions wire per runtime
  ├── model id resolution (alias or GET /v1/models)
  ├── tool set + approval/question bridge
  ├── sub-agent `task` tool (configurable depth)
  ├── canonical Rig Conversation snapshot for resume
  └── session domain: schema + store (directory injected)
        │
        ▼  HTTP /v1/chat/completions (OpenAI-compatible)
llama.cpp · Fermion · MLX-VLM profile running in llamanager

Also consumed by: Slint AgentWindow (via controller) and `rigon` CLI (via bridge).
```

### Model factory

All three runtimes expose an OpenAI-compatible Chat Completions endpoint, so the harness
uses Rig's `.chat(model)` wire (not `.completion(model)`, which follows the Responses API
route on the generic OpenAI dialect):

- `llama.cpp` (`RuntimeDialect::LlamaCpp`): `OpenAIConfig::with_key(&LLAMACPP, "local").with_base_url(http://host:port/v1).client().chat(model)`.
- `Fermion` / `MLX-VLM` (`RuntimeDialect::OpenAiCompatible`): `OpenAIConfig::new("local").with_base_url(http://host:port/v1).client().chat(model)`.

The model name is resolved like Chat: profile alias / `served_model_name`, else the first
id from `GET /v1/models`. Adapters declare `supports_tools()`; the Agent button is enabled
only for a running profile whose adapter declares tool support.

## Tools

All paths are canonicalised and confined to the canonical workspace root (the llamanager
workspace). Symlinks escaping the root and `..` traversal are rejected.

| Tool | Since | Description |
|---|---|---|
| `read_file(path, offset?, limit?)` | D5 | Line-numbered UTF-8 text, up to 2000 lines per call |
| `list_dir(path?, depth?)` | D5 | Recursive listing, depth 1..5, skips `.git`/`target`/`node_modules` |
| `search_files(pattern, path?, glob?, case_sensitive?)` | D5 | Literal content search, up to 120 hits |
| `write_file(path, content)` | D6 | Create/overwrite with unified diff preview + approval |
| `edit_file(path, old_text, new_text, replace_all?)` | D6 | Exact replacement (unique unless `replace_all`), diff + approval |
| `ask_user(question, options?)` | D6 | Structured question; the turn suspends until the UI answers or cancels |
| `terminal(command, timeout_secs?)` | D6 | Opt-in per session; shell in workspace root, approval, timeout 1..120 s, process kill, capped output |
| `task(prompt, preset?)` | D7 | Delegates to an isolated sub-agent; nested events are shown in the timeline |

`terminal` is not even offered to the model unless enabled for the session.

## Policy and approvals

Per-session policy (saved with the session file):

- `terminal_enabled` (default `false`);
- `approval_mode`:
  - `conservative` (default): ask before `write_file`, `edit_file`, `terminal`;
  - `ask always`: ask before every tool except `ask_user`;
  - `allow`: no prompts (explicit opt-in, dangerous).

Approvals are `AgentEvent::ApprovalRequest` items rendered as cards with **Allow once**,
**Allow for session** (remembered per tool for the session) and **Deny**. A denial is
returned to the model as a tool output (`Permission denied by the user…`), not a fatal
error. `ask_user` emits `AgentEvent::Question`; the answer is sent back with
`AgentSession::respond_question`. Cancelling a turn resolves pending waits by dropping the
stream and clearing the pending maps; the UI marks pending cards as cancelled.

## Sub-agents (D7)

The parent agent sees a `task` dynamic tool (if `max_depth >= 1`). A call creates a fresh
Rig agent with a clean context, runs it, forwards its text/thinking/tool/approval/question
events tagged with `scope` (for example `task[researcher]` or `task[worker]`) and returns
its final text as the tool result.

Optional presets live in `<workspace>/agents/<id>.json`:

```json
{
  "schema_version": 1,
  "name": "researcher",
  "description": "Read-only researcher for the workspace",
  "system_prompt": "You inspect the workspace and report facts with file paths.",
  "enabled_tools": ["read_file", "list_dir", "search_files"],
  "max_turns": 6
}
```

- Unknown preset → tool error listing available presets (non-fatal for the turn).
- No preset → generic worker inheriting the parent system prompt.
- Child at depth 1 does not see `task` (no recursion by default); children share the
  workspace, policy/approval routing and cancellation.
- Model: same running profile as the parent (per-preset model override is a future hook).

## Session history (D8)

One JSON file per session in `<workspace>/agent-sessions/<id>.json`. The schema and store
live in `llamanager-agent::session` (domain ownership); the bridge supplies the directory
and the neutral `llamanager-persist` crate performs atomic JSON writes. Schema v2:

```json
{
  "schema_version": 2,
  "id": "session-...",
  "title": "auto from first prompt, renameable",
  "created_at": 1767200000,
  "updated_at": 1767200100,
  "profile_id": "my-profile",
  "profile_name": "My profile",
  "adapter_id": "llama.cpp",
  "model": "alias",
  "system_prompt": "...",
  "terminal_enabled": false,
  "approval_mode": "conservative",
  "conversation": { /* canonical Rig Conversation: messages, meta (ids/authors/timestamps), asides/turn records */ },
  "bubbles": [ /* transcript entries: user/assistant/thinking/tool/error/approval/question + scope; UI-only fields are not persisted */ ]
}
```

- Saved after each completed/cancelled turn, on policy/title change, on close and on
  switch; a crash mid-turn keeps the last consistent file.
- Resume uses `AgentSession::spawn_with_conversation` with the persisted `Conversation`,
  so the model keeps prior context (including tool calls/results) while entry ids,
  authors, asides and turn records stay intact for compaction/edit features.
- Session schema v2 replaces the bare `Vec<Message>` history; v1 files are ignored
  (delete old `agent-sessions/*.json` freely).
- Corrupt or unknown-schema files are skipped without blocking the session list.
- Opening a session whose profile is stopped or missing shows the transcript read-only
  with a notice; starting a fresh session is always available.
- Rename/delete act on the file; deleting a missing file is harmless. No database.

## Hardening notes (D9)

- Tool calls that are malformed or fail return a Rig tool error/result and the turn
  continues; the UI shows an error card only if the run itself fails.
- Profile stopped/restarted mid-session cancels the worker, marks the turn cancelled and
  disables the composer with a warning; restarting the profile and reopening/resuming
  restores the history.
- Session files contain no API keys or environment data (local endpoint only).
- Known limits (deferred): automatic context compaction, per-preset model routing,
  delete_file tool, MCP, persistence of thinking beyond the transcript, and multi-session
  concurrency (one worker per window).
