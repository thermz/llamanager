# rigon — task CLI for llamanager agent profiles (PLAN-RIGON)

`rigon` (Rig On) runs bounded agentic tasks on a **llamanager runtime profile**. It does
not define its own providers or models: it reads the same workspace JSON as the desktop
app (`profiles/`, `backends/`, `agents/`, `agent-sessions/`) through
`llamanager-core` and `llamanager-bridge`, then drives `llamanager-agent`.

Binary: `rigon` from crate `manager/cli` (`llamanager-cli`).

## Installation (autoinstall)

Run the script for your OS from the repository root:

```bash
# macOS / Linux
./scripts/install_rigon.sh
# optional: ./scripts/install_rigon.sh --workspace /path/to/llamanager --install-dir "$HOME/.local/bin"
```

```powershell
# Windows PowerShell
powershell -ExecutionPolicy Bypass -File scripts\install_rigon.ps1
# optional: -Workspace C:\path\to\llamanager -InstallDir "$HOME\.local\bin"
```

What the installer does:

- builds `rigon` in release mode (`cargo build --release -p llamanager-cli`);
- installs `rigon` (or `rigon.exe`) to `~/.local/bin` (override with `--install-dir` /
  `-InstallDir` or `RIGON_INSTALL_DIR`);
- adds that directory to `PATH`;
- persists the llamanager configuration workspace in the **`LLAMANAGER_WORKSPACE`**
  environment variable (default: repository root), so `--llmg-workspace` can be omitted;
- on macOS/Linux writes `~/.config/llamanager/rigon.env` and a managed block in the shell
  rc files (`.zshenv`/`.zshrc`/`.bashrc`/`.profile`); on Windows sets User `Path` and
  `LLAMANAGER_WORKSPACE`;
- is idempotent: re-running updates the values without duplicating blocks.

Open a new terminal (or source the env file) before using `rigon` from CLI/OpenCode.
The configuration workspace (`LLAMANAGER_WORKSPACE`, `--llmg-workspace`) is where
`profiles/`, `backends/`, `agents/`, `agent-sessions/` live; `--workdir` remains the
task directory (default: current directory).

## Quick start

```bash
# build
cd manager && cargo build --release -p llamanager-cli
# binary: manager/target/release/rigon

# read-only task on a running profile
rigon -p minicpm5-15b-mlx --workdir "$PWD" --allow --format json \
  "Summarize the files in this directory."

# prompt from stdin (OpenCode style)
echo "List the TODO files and propose one fix." | \
  rigon -p qwen3.5-4b-3d-coder --workdir "$PWD" --allow --format text

# profile off: start it on demand, write files, persist a session
rigon -p minicpm5-15b-mlx --force-on --workdir "$PWD" \
  --tools read_file,list_dir,search_files,write_file,edit_file \
  --allow --save --format json \
  "Create docs/intro.md describing this repository."
```

## Options

| Option | Meaning |
|---|---|
| `-p, --profile <ID>` | Required. Profile id from the llamanager workspace. The profile carries model/alias, endpoint, dialect, options and capabilities. |
| `--llmg-workspace <DIR>` | llamanager configuration workspace root (`profiles/`, `backends/`, `agents/`, `agent-sessions/`). Default: `$LLAMANAGER_WORKSPACE`, else the workspace stored by the desktop app bootstrap. Distinct from `--workdir` (where the agent works). |
| `--workdir <DIR>` | Task working directory and tool jail. Default: current directory. |
| `--force-on` | If the local profile is off, start it through the core supervisor and wait for health. If the address already serves a healthy profile, it is treated as running. Remote targets (future) reject this flag. |
| `--stop-after` | Stop the local profile when `rigon` exits. Default: a runtime started by `rigon` stays warm (detached), matching the app's explicit-stop model. |
| `PROMPT` / `-` / `--prompt-file <FILE>` | Prompt text, stdin, or a file. |
| `--system <TEXT>` / `--system-file <FILE>` | System prompt override. Default: `DEFAULT_SYSTEM_PROMPT` from the agent crate. |
| `--tools <CSV>` | Tool allowlist. Default: all tools (`read_file,list_dir,search_files,write_file,edit_file,ask_user,terminal,task`); `all` is an explicit alias. `terminal` enables the terminal tool; `task` enables sub-agents (presets from `<llmg-workspace>/agents`). |
| `--allow` | Allow-all approval mode. **Default is ask always** (no `--approval` argument; conservative mode is not exposed by the CLI). |
| `--max-turns <N>` | Model turn limit (default 16). |
| `--timeout <SECS>` | Overall task timeout; cancels the turn and exits 4. |
| `--save` | Persist as a new agent session in `<workspace>/agent-sessions/`. Default: ephemeral. |
| `--session <ID>` | Resume an existing session (loads the Rig `Conversation`, appends user/assistant transcript entries, updates the file). |
| `--format text\|json\|jsonl` | Output format (below). |
| `--verbose` | In text mode, print tool progress/results to stderr. |

## Permissions

Default mode is **ask always**: every tool call (except `ask_user`) requires approval.

- On a terminal, `rigon` prompts on stderr/stdin: `Allow once [y] / Allow for session [s] / Deny [n]`.
- In non-interactive use (piped stdin, OpenCode), approval requests are denied back to the
  model with a clear reason (`Permission denied by the user…`). Pass `--allow` for
  autonomous tasks (pair it with an explicit `--tools` list).
- `ask_user` is interactive on a TTY; in non-interactive mode it returns
  "No user is available (non-interactive rigon)."

## Outputs

- `text` (default): final assistant text on stdout; diagnostics/approval/denials on stderr.
- `json`: one final object `{"ok": bool, "text": "...", "error": null|"...", "session_id": null|"..."}`.
- `jsonl`: one JSON event per line, from `AgentEvent`:
  `text_delta`, `thinking_delta`, `tool_call_started`, `tool_call_args_delta`,
  `tool_call_ready`, `tool_result`, `approval_request`, `question`, `done`, `error`.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | task completed |
| 1 | agent/runtime error (model error, truncation, cancelled turn, tool/agent failure) |
| 2 | usage/config error: missing profile/workspace/prompt, invalid args, profile stopped without `--force-on` |
| 3 | runtime lifecycle error: start/health failure, occupied unhealthy port, remote `--force-on` |
| 4 | overall timeout |

## Sessions

Sessions use the agent crate's schema/store (`llamanager_agent::session`), stored under
`<workspace>/agent-sessions/`. The CLI stores user/assistant transcript entries plus the
full serialized Rig `Conversation`, so a `--session <id>` run keeps prior context. Sessions saved
by the GUI can be resumed by the CLI and vice versa (schema v1).

## OpenCode integration

Use `rigon` as the command for a custom sub-agent/tool: pass `--workdir` of the project,
`--profile` of a local (or future remote) profile, `--format json` or `jsonl`, an explicit
`--tools` allowlist and `--allow` for autonomous writes; omit `--allow` for a safe ask-first
run on a terminal. No OpenCode provider profiling is needed: the local profile already
contains the model, endpoint and runtime dialect.
