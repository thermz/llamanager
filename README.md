# llamanager

**llamanager** is a local desktop manager for language models executed with
[llama.cpp](https://github.com/ggml-org/llama.cpp) or with the **Fermion** runtime
(v0.3.45, including Neutrino-2). It makes it easy to view, compose and govern model
launches: Local Backends, LLM Runtime Profiles written as JSON, detached process
supervision, process discovery/adoption, a system prompt library and a streaming chat
window.

The desktop application lives in [`manager/`](manager/) (Rust + [Slint](https://slint.dev/),
native binary, no webview). The architecture is backend-agnostic: llama.cpp and Fermion are
compiled-in runtime backends with stable ids (`llama.cpp`, `fermion`) and a Guaranteed
Compatibility Version (VCG).

## Repository layout

```
.
├── manager/          # Rust workspace: core library, Slint UI, tests, fixtures, docs
├── scripts/          # Optional helper scripts (download, serve/stop)
├── .gitignore        # Excludes local models, instance configs, binaries and build outputs
└── README.md

Local-only helpers or overrides can be placed in `customizations/`, which is gitignored.
```

Local assets are intentionally **not** tracked by git:

- model weights (`models/**/*.gguf`, etc.) and their `.download-ok` / logs;
- local instance configuration (`backends/`, `profiles/`, `system-prompts/`,
  `settings.json`);
- downloaded `llama.cpp/` binaries;
- runtime output (`logs/`, `run/`, `tts/`);
- Rust build output (`manager/target/`).

## Main features

- **Local Backends**: configured instances of a runtime environment — compiled-in
  `llama.cpp (v1.1.1-dev)` and `Fermion (v0.3.45)` runtime backends with stable ids.
  The executable directory is optional; when empty the executable is resolved from `PATH`.
  Legacy `llama.cpp@v1.1.1-dev` backend files remain valid without forced migration. A
  detected runtime version that differs from the VCG shows a small non-blocking ⚠️ warning.
- **LLM Runtime Profiles**: versioned JSON files under `profiles/`, linking a Local Backend
  to a model source (llama.cpp `.gguf`; Fermion local model alias/path), host/port, typed
  options validated by the runtime schema and raw `extra_args`. Includes command preview and
  copy. Fermion profiles offer only locally downloaded Neutrino language models
  (Neutrino-2, Neutrino-8B, Neutrino-0.6B; no downloads, Phonon speech models excluded) and a
  Neutrino-2 preset with `ctx = 131072`.
- **Process execution**: one detached child process per started profile, health polling,
  Start/Stop/Restart, PID/uptime, occupied-port detection with a free-port proposal.
- **Resilience**: startup process discovery reconciles running `llama-server` and
  `fermion serve` processes with saved profiles (canonical command-line comparison,
  including interpreter-launched Fermion scripts); unmatched processes appear as temporary
  profiles that can be stopped or registered; IP/port conflicts are highlighted.
- **Runtime metrics**: for the selected running Fermion profile, a compact runtime-bar row
  from `GET /api/status` shows model, context used/max, KV label/size, resident/footprint
  memory, decode tok/s, speculative decoding state and effort.
- **Workspace configuration**: human-readable JSON files, hot reload via manual Refresh and
  a native filesystem watcher (debounced, negligible overhead).
- **System prompt library + Chat**: saved prompts with tags, resizable sidebar, runtime
  declared session parameters (llama.cpp: six; Fermion: `temperature`, `top_p`,
  `max_tokens`), streaming responses (SSE), decode-speed reporting (server timings or
  client-side estimate), collapsible thinking, selectable/copyable bubbles, Cmd/Ctrl+Enter
  to send, ephemeral conversations.

See [`manager/SPEC.md`](manager/SPEC.md), the D2 runtime delta in
[`manager/SPEC-D2.md`](manager/SPEC-D2.md) and [`manager/PLAN.md`](manager/PLAN.md) for the
full specification and delivery plan.

## Requirements

- Current stable Rust toolchain (developed with Rust 1.100, edition 2024).
- On macOS: Xcode Command Line Tools. Slint renders with its built-in femtovg/OpenGL
  backend (`cmake`/`pkg-config` are not required).
- A local `llama.cpp` build providing `llama-server` (VCG `v1.1.1-dev`) and/or an existing
  **Fermion** installation providing `fermion` (VCG `v0.3.45`). Binaries are **not**
  bundled in this repository: install them separately and point a Local Backend to the
  folder containing `llama-server` / `fermion` (`llama-server.exe` / `fermion.exe` on
  Windows) or leave the directory empty to resolve them from `PATH`. The app does not
  install/download runtimes or models.
- For Fermion, the weights already downloaded by Fermion are used (`~/.fermion/models/` or
  `$FERMION_MODEL_DIR`, plus the local Hugging Face cache). Only downloaded language models
  (Neutrino-2, Neutrino-8B, Neutrino-0.6B) are selectable; Phonon speech models and
  Collider are out of scope. The app never triggers a model download.

## Build and run

```bash
cd manager
cargo build --release
./target/release/llamanager
```

On first launch the app asks for a **workspace** folder: this is where `backends/`,
`profiles/`, `system-prompts/` and `settings.json` live. The workspace choice is stored in
the OS configuration directory (macOS `~/Library/Application Support/llamanager/`, Linux
`~/.config/llamanager/`, Windows `%APPDATA%\llamanager\`), not in the repository.

Example configuration files (paths are illustrative):

```json
{
  "schema_version": 1,
  "id": "local-llama-cpp",
  "name": "Local llama.cpp",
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

```json
{
  "schema_version": 1,
  "id": "neutrino-2-local",
  "name": "Neutrino-2 (local)",
  "backend": "fermion-0-3-45",
  "model": "neutrino-2",
  "host": "127.0.0.1",
  "port": 8080,
  "options": {
    "ctx": 131072,
    "kv": "auto",
    "effort": "low"
  },
  "extra_args": []
}
```

```json
{
  "schema_version": 1,
  "id": "my-profile",
  "name": "My Profile",
  "backend": "local-llama-cpp",
  "model": "/path/to/models/my-model.gguf",
  "host": "127.0.0.1",
  "port": 8080,
  "options": {
    "alias": "my-profile",
    "ctx_size": 32768,
    "n_gpu_layers": 99,
    "flash_attn": "on",
    "jinja": true,
    "mlock": true
  },
  "extra_args": []
}
```

## Tests

```bash
cd manager
cargo test --workspace
cargo clippy --workspace --all-targets
```

The automated suite uses unit tests and fake servers only. The live Fermion/Neutrino-2
integration test (reduced context) is manual and is **not** part of the automatic suite:
it starts the real Fermion runtime with downloaded weights, verifies health/metrics/chat
(only `temperature`, `top_p`, `max_tokens`), discovery of the interpreter-launched
`fermion serve` process and graceful stop, then releases the port.

## Optional lab scripts (`scripts/`)

These shell helpers are aimed at a simple macOS lab layout and are optional; they expect
the repository root as working directory, a `llama.cpp/bin/llama-server` binary and local
`models/<name>/model.conf` files (all gitignored):

- `resilient_download.sh <repo_id> <filename> <output_path>` — resumable Hugging Face
  download with stall watchdog and SHA-256 verification; creates the model directory and
  `.download-ok` marker.
- `serve.sh <model-name>` / `stop.sh <model-name|all>` — start/stop `llama-server` using
  `models/<model-name>/model.conf` and `run/<name>.pid`.

## License

Copyright 2026 Riccardo Muzzi.

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for the full text.
