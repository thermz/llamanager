# Rig tool-calling matrix (D5)

Scope: `llamanager-agent` (Rig `0.47.2`) talking to the running profile's
OpenAI-compatible **Chat Completions** endpoint (`/v1/chat/completions`).

Important implementation note: Rig `0.47.2` exposes two completion wires. The
`.completion(model)` helper follows the provider's default route (Responses API
for the generic OpenAI dialect), while local servers implement Chat Completions.
The agent crate therefore builds every model with `.chat(model)`:

- llama.cpp: `OpenAIConfig::with_key(&LLAMACPP, "local").with_base_url(base_url).client().chat(model)`
- Fermion / MLX-VLM: `OpenAIConfig::new("local").with_base_url(base_url).client().chat(model)`

with `base_url = http://<host>:<port>/v1`.

## Automated coverage (fake OpenAI-compatible SSE server)

`cargo test -p llamanager-agent` verifies:

| Case | Result |
|---|---|
| Streaming text deltas → `AgentEvent::TextDelta` → `TurnDone` | pass |
| Tool call (`read_file`) streamed in argument fragments → tool executes in workspace jail → `role: "tool"` result sent back → final answer | pass |
| Request body carries `"tools"` with `read_file`, `list_dir`, `search_files` JSON schemas | pass |
| Cancellation mid-stream stops the turn (`TurnDone { cancelled: true }`) | pass |
| Path traversal (`../`), absolute path outside workspace and symlink escape rejected | pass |

## Per-runtime findings and verification checklist

| Runtime | Capability declaration | Tool-calling status | Notes / manual checklist |
|---|---|---|---|
| **llama.cpp** (`llama.cpp` dialect) | `supports_tools() == true` | Automatic fake server: pass. Live probe: to run | Requires a chat template with a tools branch and `--jinja` (already the adapter default; `--no-jinja` disables it and breaks tool calling). Verify with a real profile: prompt asking to read a workspace file → `tool_calls` in SSE → final answer. Streaming tool-call argument deltas may arrive in several fragments. |
| **Fermion / Neutrino** (OpenAI-compatible) | `supports_tools() == true` | Automatic fake server: pass. Live probe: to run | `fermion/server.py` documents handlers for `tools`, `tool_choice`, inbound assistant `tool_calls` and `role: "tool"` messages; decoding uses the model template's `tools` branch plus the tolerant parser in `fermion._toolcalls`. An optional `--tool-profile` sampler profile exists for tool-carrying requests (default `graded` unchanged). Verify with a Neutrino profile: same prompt → tool call → result. |
| **MLX-VLM** (OpenAI-compatible) | `supports_tools() == true` | Automatic fake server: pass. **Live probe: pass** (miniCPM5-15B-A2.5B-MLX 4-bit, `mlx-vlm` 0.8.6, `tool_parser=minicpm5`, port 8084) | The installed MLX-VLM server (`v0.8.6`) has a tools registry and per-model tool parsers (including `minicpm5`) plus a server `tool_parser` override and `role: "tool"` messages. Verify with the MiniCPM5 profile: prompt asking to read a file → parsed `tool_calls` → result. If the model/template emits malformed calls, Rig retries/handles invalid tool calls; the UI shows an error card if the run fails. |

### Live probe result — MLX-VLM / MiniCPM5 (2026-12-31)

`RIG_PROBE_ADAPTER` unset (OpenAI-compatible dialect), `cargo run -p llamanager-agent --example live_probe -- 127.0.0.1 8084 <workspace> - "<prompt>"`:

- `list_dir` and `read_file` were called by the model (`tool_calls` in SSE), executed in the workspace jail and returned as `role: "tool"` results.
- Final answer quoted the requested file content.
- `tool_parser=minicpm5` was reported by `GET /health`; streamed `tool_calls` arguments arrived fragmented and Rig assembled them correctly.

## Manual live probe procedure (same for all three runtimes)

1. Start one profile (llama.cpp, Fermion or MLX-VLM) from llamanager.
2. Select the profile → click **Agent** (enabled only when running and the
   adapter declares `supports_tools()`).
3. Create a small text file inside the workspace (the agent workspace root is
   the llamanager workspace).
4. Send: `List the files in the workspace and read the first one.`
5. Expected timeline: user bubble → tool card `list_dir` (`ok`) → tool card
   `read_file` (`ok`, arguments + file content) → assistant answer.
6. Verify Stop during generation, then **New session**, then stop the profile
   while Agent is open: the window must show the disabled notice and the
   session must cancel.

A failed live probe should be recorded here with the model name, chat template
and the raw server response so the `supports_tools()` declaration for that
runtime can be revisited.

## Tool set after D6/D7

- `read_file(path, offset?, limit?)` — line-numbered text, max 2000 lines per call.
- `list_dir(path?, depth?)` — recursive listing, depth 1..5, cap 300 entries;
  skips `.git`, `target`, `node_modules`; reports symlinks without following them.
- `search_files(pattern, path?, glob?, case_sensitive?)` — literal content
  search, up to 120 hits, skips binary/oversized files and build directories.
- `write_file(path, content)` — unified diff preview + approval.
- `edit_file(path, old_text, new_text, replace_all?)` — exact replacement + diff + approval.
- `ask_user(question, options?)` — suspends the turn until the UI answers.
- `terminal(command, timeout_secs?)` — opt-in per session, approval, timeout, capped output.
- `task(prompt, preset?)` — isolated sub-agent, depth 1, nested events tagged with `scope`.

All paths are canonicalised and must stay inside the canonical workspace root.
Approval modes and session history are documented in `RIG-AGENT-HARNESS.md`.
