# llamanager

**llamanager** is a local desktop manager for language models executed with
[llama.cpp](https://github.com/ggml-org/llama.cpp). It makes it easy to view, compose and
govern model launches: Local Backends, LLM Runtime Profiles written as JSON, detached
process supervision, process discovery/adoption, a system prompt library and a streaming
chat window.

The desktop application lives in [`manager/`](manager/) (Rust + [Slint](https://slint.dev/),
native binary, no webview). The architecture is backend-agnostic: the llama.cpp support is
a compiled-in adapter, designed to be extended with further runtimes later.

## Repository layout

```
.
├── manager/          # Rust workspace: core library, Slint UI, tests, fixtures, docs
├── scripts/          # Optional helper scripts (download, serve/stop, TTS)
├── .gitignore        # Excludes local models, instance configs, binaries and build outputs
└── README.md
```

Local assets are intentionally **not** tracked by git:

- model weights (`models/**/*.gguf`, etc.) and their `.download-ok` / logs;
- local instance configuration (`backends/`, `profiles/`, `system-prompts/`,
  `settings.json`);
- downloaded `llama.cpp/` binaries;
- runtime output (`logs/`, `run/`, `tts/`);
- Rust build output (`manager/target/`).

## Main features

- **Local Backends**: configured instances of a backend runtime (for now the compiled-in
  `llama.cpp` adapter, e.g. `llama.cpp@v1.1.1-dev`), pointing to the directory containing
  the `llama-server` executable.
- **LLM Runtime Profiles**: versioned JSON files under `profiles/`, linking a Local Backend
  to a model source (`.gguf`), host/port, typed options validated by the adapter schema and
  raw `extra_args`. Includes command preview and copy.
- **Process execution**: one detached child process per started profile, health polling,
  Start/Stop/Restart, PID/uptime, occupied-port detection with a free-port proposal.
- **Resilience**: startup process discovery reconciles running `llama-server` processes
  with saved profiles (canonical command-line comparison); unmatched processes appear as
  temporary profiles that can be stopped or registered; IP/port conflicts are highlighted.
- **Workspace configuration**: human-readable JSON files, hot reload via manual Refresh and
  a native filesystem watcher (debounced, negligible overhead).
- **System prompt library + Chat**: saved prompts with tags, resizable sidebar, session
  parameters, streaming responses (SSE), decode-speed reporting (server timings or
  client-side estimate), collapsible thinking, selectable/copyable bubbles, Cmd/Ctrl+Enter
  to send, ephemeral conversations.

See [`manager/SPEC.md`](manager/SPEC.md) and [`manager/PLAN.md`](manager/PLAN.md) for the
full specification and delivery plan.

## Requirements

- Current stable Rust toolchain (developed with Rust 1.100, edition 2024).
- On macOS: Xcode Command Line Tools. Slint renders with its built-in femtovg/OpenGL
  backend (`cmake`/`pkg-config` are not required).
- A local `llama.cpp` build providing `llama-server` (and the adapter version expected by
  the profile). The binary is **not** bundled in this repository: install/download it
  separately and point a Local Backend to the folder containing `llama-server`
  (`llama-server.exe` on Windows).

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
  "adapter": "llama.cpp@v1.1.1-dev",
  "directory": "/path/to/llama.cpp/bin"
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

## Optional lab scripts (`scripts/`)

These shell helpers are aimed at a simple macOS lab layout and are optional; they expect
the repository root as working directory, a `llama.cpp/bin/llama-server` binary and local
`models/<name>/model.conf` files (all gitignored):

- `resilient_download.sh <repo_id> <filename> <output_path>` — resumable Hugging Face
  download with stall watchdog and SHA-256 verification; creates the model directory and
  `.download-ok` marker.
- `serve.sh <model-name>` / `stop.sh <model-name|all>` — start/stop `llama-server` using
  `models/<model-name>/model.conf` and `run/<name>.pid`.
- `speak.sh "text" [output.wav]` — Italian TTS helper: uses a local ZONOS3 server on
  `127.0.0.1:1919` when available, otherwise falls back to macOS `say -v Alice`.

## License

Copyright 2026 Riccardo Muzzi.

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for the full text.
