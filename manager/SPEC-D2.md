# SPEC DELTA — Deliverable D2: generic RuntimeBackend + Fermion / Neutrino-2

> **Companion to `manager/SPEC.md` (deliverable D1).** Read `SPEC.md` first: everything already
> specified there remains valid unless this delta explicitly changes or extends it. Where this
> document conflicts with `SPEC.md`, **this document wins**.
>
> Date: 2026-12-29. Status: approved (decisions collected in the D2 interview, Q1–Q13, all
> confirmed).
>
> This file is the complete **delta** for D2. It does not repeat D1 unchanged requirements; it
> lists only what must be added, changed, or retired relative to D1.

---

## 1. D2 scope and boundaries

### 1.1 Objective

Add a second runtime, **Fermion v0.3.45** with the **Neutrino-2** model, to the existing
`llamanager` application (a Rust core + Slint desktop UI) alongside the existing **llama.cpp**
integration, through a generalized generic runtime backend contract. The generalization is
not llama.cpp-specific: it introduces a Guaranteed Compatibility Version (VCG) and stable
runtime ids for both runtimes.

Functional parity with llama.cpp is required for D2:

- Local Backends (create/edit/delete, executable validation, health);
- profiles, option forms, command preview/copy;
- Start / Stop / Restart, health polling, PID/uptime;
- adoption of externally started processes (including `fermion serve`), temporary profiles,
  registration, IP/port conflicts;
- OpenAI streaming Chat;
- **plus** a compact Fermion metrics row in the runtime bar (delta §5.4).

### 1.2 Hard constraints / non-goals delta

- **Use the already-installed Fermion runtime and the already-downloaded weights.** No
  installer, updater or downloader for Fermion or models in the app. Never trigger an implicit
  model download (see §4.2 and Appendix B: `fermion serve` auto-downloads missing weights if
  invoked; D2 must prevent that by validating local weights before spawning).
- **Collider is an agent harness, not a runtime** and is explicitly **excluded** from D2: no
  harness abstraction, no harness UI, no Collider integration.
- **Speech/Phonon is excluded**: do not offer Phonon speech models and do not add
  transcription/speech UI. Only language models served by `fermion serve` are supported.
- **No persistent model registry / N:N compatibility table**: runtime/model compatibility is
  declared and validated by the runtime backend; a profile stays the union of runtime backend
  + model source + launch configuration.
- Everything in D1 §2 (model downloads, remote instances, router/gateway, logs, tray/autostart,
  auto-update, dynamic plugins, prompt export, chat persistence) remains out of scope.
- Existing **llama.cpp** behavior and existing workspace files must keep working without
  forced migration (see §2.1 and §3).

### 1.3 Existing D1 baseline (what an implementing agent can rely on)

D1 already provides:

- `manager/core/src/adapter/mod.rs`: compiled-in `Adapter` trait, `AdapterRegistry::with_builtin()`
  (currently registers only `LlamaCppAdapter`), `OptionSchema`/`OptionKind`/`DefaultValue`,
  executable resolution, `Lifecycle`, `LaunchSpec`/`ParseError`/`SpecError`.
- `manager/core/src/adapter/llama_cpp.rs`: the llama.cpp adapter with adapter id
  `llama.cpp@v1.1.1-dev`, option schema, validation, command build and `parse_argv`.
- `manager/core/src/adapter/spec.rs`: canonical `LaunchSpec` and normalization rules.
- `manager/core/src/model.rs`: `LocalBackend` (`schema_version`, `id`, `name`, `adapter`,
  `directory`), `Profile` (`schema_version`, `id`, `name`, `backend`, `model`, `host`, `port`,
  `options` BTreeMap, `extra_args`), `SystemPrompt`, `WorkspaceSettings`; schema v1;
  `deny_unknown_fields`.
- `manager/core/src/store.rs`: workspace load/validation, `BackendHealth::check`, atomic
  persistence, config issues; currently requires a non-empty `directory` and resolves
  executables only inside it.
- `manager/core/src/models_scan.rs`: `.gguf` recursive scanner.
- `manager/core/src/discovery/mod.rs`: process discovery by canonical executable, LaunchSpec
  matching, adoption, temporary profiles, conflicts; currently matches OS process executables
  directly.
- `manager/core/src/chat.rs`: OpenAI streaming chat, SSE parser, client-side speed fallback,
  `PARAM_KEYS` (six params) and `ChatParams`.
- `manager/core/src/process.rs`: detached supervisor, health polling, stop/restart/adoption.
- `manager/ui/src/controller.rs`, `draft.rs`, `view.rs`, `ui_tests.rs` and
  `manager/ui/ui/*.slint`: Local Backends UI, profile editor, option form, command preview,
  runtime bar, settings, chat sidebar.

D2 must extend these paths generically rather than special-casing Fermion throughout the core.

---

## 2. Delta to the RuntimeBackend (Adapter) contract — SPEC §4.3

Keep and extend the existing compiled-in `Adapter` trait as the **RuntimeBackend** contract
(the internal/documentary name is "RuntimeBackend"; the trait may keep its name `Adapter`).
Do not introduce dynamic plugins. Each runtime has one compiled-in implementation.

### 2.1 Identity, stable ids and legacy id compatibility

Replace D1's version-pinned adapter id model with stable runtime ids plus VCG metadata:

| Runtime | Stable runtime id | Engine display name | VCG | Label shown in dropdowns |
|---|---|---|---|---|
| llama.cpp | `llama.cpp` | `llama.cpp` | `v1.1.1-dev` | `llama.cpp (v1.1.1-dev)` |
| Fermion | `fermion` | `Fermion` | `v0.3.45` | `Fermion (v0.3.45)` |

- The registry must resolve **both** stable ids and the legacy llama.cpp id
  `llama.cpp@v1.1.1-dev`. The legacy id is an alias of `llama.cpp` everywhere the adapter id is
  looked up: backend loading/validation/health, profile validation, discovery matching,
  process matching, UI labels and saving.
- Existing `backends/*.json` files containing `"adapter": "llama.cpp@v1.1.1-dev"` remain valid
  and usable **without forced migration**. Do not bulk-rewrite files; do not exclude them as
  unknown adapters. A backend edited and explicitly saved through the UI may be written with
  the stable id `llama.cpp`; untouched legacy files must still work.
- LaunchSpec identity/matching: `llama.cpp@v1.1.1-dev` and `llama.cpp` identify the same
  runtime. New `LaunchSpec.adapter_id` values use the stable id. A saved profile whose backend
  file still contains the legacy id must match a process parsed with either spelling.
- Reject unknown ids as before (config issue), except that the legacy alias is known.

### 2.2 Version / Guaranteed Compatibility Version (VCG)

- Each runtime backend declares its **VCG** in metadata (see table above). The VCG is the
  version against which the integration is guaranteed compatible.
- Version detection:
  - Fermion: execute the resolved `fermion` executable with `--version`; expected output
    `fermion 0.3.45` → normalized `v0.3.45`.
  - llama.cpp: if the resolved executable exposes its version in a machine-parseable way,
    compare it; if not detectable, treat the version as unknown (no forced warning).
  - Detection must be cheap/cached appropriately and must never block startup or a UI action;
    failure/timeouts are non-fatal.
- **Mismatch (or, for Fermion, undetectable version while the executable resolves) is
  non-fatal**:
  - the backend stays valid, profiles stay editable and startable;
  - the app runs normally;
  - show a small **⚠️ warning** in the **Local Backends** section (settings) explaining a
    possible minor integration instability, and also next to the runtime selector/bar in the
    profile editor when that backend is selected;
  - it is **not** a blocking `ValidationIssue::error` and must not exclude the backend/profile.
- VCG applies generically to both runtimes (Fermion `v0.3.45`, llama.cpp `v1.1.1-dev`).

### 2.3 Executable resolution — directory optional, PATH fallback

Change for **both** runtimes:

- If `LocalBackend.directory` is non-empty: resolve the backend directory relative to the
  workspace root (existing behavior), validate it exists/is a directory, and locate the
  runtime executable inside it (`llama-server`/`llama-server.exe`, `fermion`/`fermion.exe`).
- If `LocalBackend.directory` is empty/omitted: resolve the executable by name **from `PATH`**
  (`llama-server` / `fermion`, plus `.exe` on Windows). Return a clear error if not found or
  not executable.
- Existing semantics inside a provided directory (existence, executable permission checks,
  `ExecutableNotFound`/`NotExecutable`/`DirectoryMissing`/`NotADirectory`/`Io`) are preserved;
  add a PATH-specific error/behavior with clear user message.
- Update all callers of executable resolution: backend health, backend validation, command
  build, discovery/matching, UI executable check/draft validation. Existing tests that assume
  an empty directory is always an error for llama.cpp must be updated to the new contract.
- A provided path may be an absolute path (e.g. `~/.local/bin`), workspace-relative, or empty
  (PATH). Resolved symlinks must canonicalize for process identity comparisons.

### 2.4 Additional runtime backend responsibilities/capabilities

Extend the contract (behavior, not just naming) with:

1. **Version detection** against VCG (§2.2).
2. **Process identity / effective argv hook** used by discovery: decide whether an OS process
   belongs to this runtime backend even when the runtime is launched through an interpreter or
   wrapper, and provide the effective argv to feed the command parser. Default behavior keeps
   direct executable matching (llama.cpp); Fermion supplies the wrapper-aware behavior (§7).
3. **Model compatibility declaration**: supported model sources/formats and validation of a
   profile's `model`; used to filter the selector. Not persisted as a registry (§3.2, §4.2).
4. **Chat parameter capabilities**: declarative ordered list of chat parameters supported by
   the runtime, with key/label/kind/range, used by chat request building and to render only
   supported fields in the sidebar (§6).
5. **Option schema presets (suggested values)**: optional metadata on an option (used for
   Fermion `ctx` presets 32K/65K/131K/custom); the existing form generation adapts to it.
6. **Optional runtime metrics reader**: a hook to fetch/parse runtime status for the selected
   active profile (Fermion `GET /api/status`, §4.9/§5.4). No metrics polling for llama.cpp.

The core must stay runtime-agnostic: llama.cpp and Fermion both implement these hooks.

---

## 3. Delta to persistence/data model — SPEC §5.3

**No `schema_version` bump.** All files remain `schema_version: 1`. Existing workspace files
must load unchanged. `deny_unknown_fields` remains in force (no new fields on `Profile` or
`LocalBackend` required).

### 3.1 Local Backend JSON delta

Existing D1 example remains valid, and the adapter value gains stable id + legacy alias.

- `adapter`: stable ids `llama.cpp` / `fermion` for new backends; legacy
  `llama.cpp@v1.1.1-dev` accepted as alias of `llama.cpp` (no forced migration).
- `directory`: **optional / may be empty string**. If empty or omitted, executable resolution
  uses `PATH`. Existing JSON with a directory stays valid. Add `#[serde(default)]`-style
  tolerance so omitting `directory` parses as empty.
- Example new llama.cpp backend (stable id still with directory):

```json
{
  "schema_version": 1,
  "id": "llama-cpp-1-1-1-dev",
  "name": "llama.cpp (v1.1.1-dev)",
  "adapter": "llama.cpp",
  "directory": "/path/to/llama.cpp/bin"
}
```

- Example Fermion backend (PATH resolution; or set `directory` to e.g. a folder containing
  the `fermion` launcher):

```json
{
  "schema_version": 1,
  "id": "fermion-0-3-45",
  "name": "Fermion (v0.3.45)",
  "adapter": "fermion",
  "directory": ""
}
```

- Validation: schema version/id/name as D1; adapter must be known (incl. legacy alias);
  executable must resolve from directory when non-empty, otherwise from `PATH`. The error
  field for failed resolution remains `directory` (UI sentence explains PATH/directory).
  VCG mismatch is a non-blocking warning, not a config validation error/issue that excludes
  the backend.

### 3.2 Profile JSON delta

No new fields. `model` remains generic but its meaning per runtime is:

- llama.cpp: `.gguf` path (unchanged D1 behavior).
- Fermion: Fermion model alias (`neutrino-2`, `neutrino-8b`, `neutrino-0.6b`) or a local
  model path for custom models. Aliases are stored as the canonical nickname; `options` keys
  follow the runtime schema.

Fermion / Neutrino-2 example:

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

- Profile validation: backend exists; runtime backend compatible with the profile's backend
  (same compatibility rule as D1, now comparing runtime identity including legacy alias);
  options conform to the runtime schema; base fields as D1.
- Model availability validation:
  - llama.cpp: unchanged D1 rules (missing `.gguf` is a warning, wrong extension/dir errors).
  - Fermion: catalog model not locally available (weights absent) is a **blocking error** at
    validation/start to guarantee no implicit download; local custom model path must exist and
    be a supported Fermion model source. See §4.2/§4.8.
- `extra_args` remain appended verbatim in order; validation as D1.

### 3.3 Workspace settings

No delta (`model_directories` still drives the llama.cpp `.gguf` quick picker; Fermion uses
its own local downloaded-model discovery, §4.2).

---

## 4. New runtime: Fermion v0.3.45 and Neutrino-2

Add a new compiled-in runtime backend module (e.g. `core/src/adapter/fermion.rs`) registered
alongside `LlamaCppAdapter` in `AdapterRegistry::with_builtin()`.

### 4.1 Identity, executable, version, process identity

- Stable runtime id: `fermion`; engine name `Fermion`; VCG `v0.3.45`; label
  `Fermion (v0.3.45)`.
- Executable: `fermion` (Unix) / `fermion.exe` (Windows), resolved from backend `directory`
  when provided otherwise from `PATH` (§2.3).
- Version detection: run `<fermion> --version` (installed version outputs `fermion 0.3.45`),
  parse version token into `v0.3.45`; compare with VCG (non-fatal warning, §2.2).
- Launcher/process identity: the installed `fermion` is a script executed by an interpreter.
  On macOS/Linux an external process looks like:

  ```text
  .../fermion-research/bin/python .../fermion-research/bin/fermion serve neutrino-2 --host 127.0.0.1 --port 8000 --kv auto --effort low
  ```

  OS `exe` is the Python interpreter and `argv[0]` is the interpreter, `argv[1]` the fermion
  launcher script. The adapter's process-identity hook must recognize this form when the
  launcher script (arg or `argv[0]` as applicable) canonicalizes to the resolved `fermion`
  executable, and pass an effective argv beginning with the launcher script path so the
  command parser sees `fermion serve ...`.
- Spawn/preview: invoke the resolved `fermion` launcher directly with argv
  `["serve", ...]` (no shell). The launcher shebang handles the interpreter.

### 4.2 Model catalog, local discovery, compatibility, selection

- Fermion models offered by the app are the **language models** served by `fermion serve`:
  - Neutrino-2 → alias `neutrino-2` (canonical repo `FermionResearch/Neutrino-2`);
  - Neutrino-8B → alias `neutrino-8b` (repo `fermionresearch/Neutrino-8B`);
  - Neutrino-0.6B → alias `neutrino-0.6b` (repo `fermionresearch/Neutrino-0.6B`).
- Exclude:
  - **all Phonon speech models** (no speech UI);
  - any model whose weights are **not already downloaded locally**.
- Local-only discovery (no network calls; never download):
  - Check Fermion's local model directory: `$FERMION_MODEL_DIR` if set, else
    `$FERMION_HOME/models` if set, else `~/.fermion/models` (also consider Fermion's other
    documented local search dirs if mirroring its own detection; at minimum the model dir and
    local Hugging Face cache). Neutrino-2 weights are files such as `neutrino-2-mac.weights`
    (Apple silicon) / `neutrino-2-server.weights` (CPU/CUDA), optionally with
    `neutrino-2-draft-*.weights`; the model directory search should mirror Fermion's
    `is_local_installed()`/`resolve_model_path()` logic (local file existence with expected
    model magic/suffix; no network). Neutrino-2 is considered downloaded when a suitable local
    Neutrino-2 weights file exists.
  - Neutrino-8B / Neutrino-0.6B are LLM containers cached by Hugging Face; mirror Fermion's
    local cache test: `<HF_HUB_CACHE or ~/.cache/huggingface/hub>/models--<org>--<Repo>/snapshots/<rev>/`
    contains at least one non-empty entry (e.g. `models--fermionresearch--Neutrino-8B`,
    `models--fermionresearch--Neutrino-0.6B`), and/or local files in the Fermion model dirs.
  - This is a local filesystem check only; do not call anything that can hit the network.
- The model selector in the profile editor for Fermion lists only downloaded compatible
  language models (display name + alias as stored). No implicit download on selection or
  preview. The model text field also accepts a local model path for custom models.
- Custom/local model path rules: accepted if it exists locally and is a Fermion-supported
  source: catalog alias, local model directory, TRTC `.bin` container, or local weights path
  accepted by `fermion serve`; the app stores the path in `profile.model`. It is **not** a
  general arbitrary-GGUF runtime: legacy GGUF requires `--allow-legacy-gguf` via `extra_args`
  and is only allowed if explicitly supplied by the user (no implicit acceptance of `.gguf`).
- RuntimeBackend model compatibility validation: reject unsupported model sources with a
  clear error; for catalog aliases require local availability (missing weights = blocking
  error before start so `fermion serve` never auto-downloads). Compatibility is declarative
  in the runtime backend; no persistent registry.
- **Neutrino-2 preset**: when creating a new profile whose runtime is Fermion and whose model
  resolves to `neutrino-2`, pre-fill `options.ctx = 131072` (131K tokens) in the draft.
  (The 131K preset does not apply to the other Fermion models.)

### 4.3 Option schema and Neutrino-2 preset

Fermion `fermion serve` flags exposed as typed profile options (JSON key → CLI). Order = form
and command-line order. Host and port stay base profile fields and are emitted separately.

| Group | Key | Type / UI | CLI flag | Schema default / notes |
|---|---|---|---|---|
| Server | `ctx` | Int tokens, min 512; UI presets **32K = 32768**, **65K = 65536**, **131K = 131072** + custom token count | `--ctx` | No fixed schema default (engine default 32K when omitted). Neutrino-2 profile preset writes `131072`. Parser accepts `32k`/`65k`/`131k`/`128k`/... and numeric tokens ≥512; canonical value is integer tokens. Note: Fermion may clamp effective context to fit memory; actual value is reported in `/api/status` `max_seq`. |
| Server | `kv` | Enum `auto`, `compact`, `balanced`, `fp16`, `fkv5` | `--kv` | Default `auto`. |
| Server | `effort` | Enum `none`, `low`, `medium`, `high`, `xhigh` | `--effort` | **No default override**: unset by default (never written/emitted unless user/profile sets it); runtime applies its own default. |
| Server | `served_model_name` | String, non-empty, max 256 | `--served-model-name` | Unset by default. |
| Sampling | `temperature` | Float `0.0..5.0` | `--temperature` | Unset by default in schema (runtime default applies; for Neutrino-2 0.6, other models 0.01). |
| Sampling | `top_p` | Float `0.0..1.0` | `--top-p` | Unset by default (runtime default; Neutrino-2 0.95, others 1.0). |
| Sampling | `max_new` | Int ≥ 1 (upper bound e.g. 1_000_000) | `--max-new` | Unset by default (runtime default; Neutrino-2 16384, others 1024). |
| Speculative | `no_spec` | Bool | `--no-spec` when true | Default `false` (flag omitted when false/unset). |

- The option form should let the user edit `ctx` via the 32K/65K/131K presets or a custom
  integer, while still storing/displaying integer token counts.
- All other `fermion serve` flags are passed through `extra_args` verbatim in order (e.g.
  `--draft`, `--spec`, `--backend`, `--device`, `--kv-dtype`, `--yarn-factor`, `--api-key`,
  `--allow-legacy-gguf`, `--max-new-ceiling`, `--stuck-detector`, etc.).
- Unknown keys in `profile.options` are validation errors; types/ranges are validated using
  the generic schema machinery, reporting per-key `options.<key>` issues.
- The existing generic option form/renderer must remain usable for the new schema (add preset
  metadata support for `ctx`).

### 4.4 Generated command

Deterministic layout:

```text
<resolved-fermion> serve <model> --host <host> --port <port> [schema options in order] [extra_args...]
```

- `<model>` is `profile.model` (alias or local path).
- Options emitted only when present in `profile.options` (absent = engine default), except
  that the Neutrino-2 preset simply pre-fills `ctx` in the draft; once saved it is a normal
  explicit option. `no_spec: true` emits `--no-spec`; `false` or absent emits nothing.
- `extra_args` appended verbatim at the end, in order, no reinterpretation.
- Same inputs always produce the same argv; command preview shows the resolved launcher path.

### 4.5 Command parsing and canonical LaunchSpec

`parse_launch_spec`/`parse_argv` for Fermion must:

- Accept:
  - `fermion serve <MODEL> [flags]`;
  - `fermion serve --model <MODEL> [flags]` (same as positional);
  - the interpreter-launched effective argv from §4.1/§7 (`<script> serve ...`, or detect and
    drop a leading interpreter + script pair);
  - flags in `--flag=value` and `--flag value` forms; repeated flags last-wins.
- Extract base fields: model (required — error `MissingModel` if absent), `--host` (default
  `127.0.0.1`, normalized), `--port` (default `8000`, validated 1..65535).
- Recognize schema flags:
  - `--ctx` (named shorthands and numeric → canonical integer token count);
  - `--kv` (validate enum; default `auto`);
  - `--effort` (validate enum; only present if explicitly passed);
  - `--served-model-name`, `--temperature`, `--top-p`, `--max-new`, `--no-spec`.
- Normalize deterministic defaults away so an explicit engine default equals omitted:
  host `127.0.0.1`, port `8000`, `kv=auto`, `no_spec=false`, and for Neutrino-2 the default
  `ctx=32768`; do not fabricate defaults for options with no fixed/profile default (e.g.
  `effort` unset stays unset; model-dependent defaults are normalized only when deterministic).
- Canonical model: normalize known catalog aliases (e.g. `neutrino2`/`n2` → `neutrino-2`,
  `neutrino`/`8b`/`neutrino-8b` → `neutrino-8b`, `0.6b`/`draft`/`neutrino-0.6b` →
  `neutrino-0.6b`); local model paths canonicalize like other paths (absolute, symlinks
  resolved when existing, lexical cleanup otherwise).
- Unknown/remaining arguments preserved as normalized `extra` items with the same rules as
  D1 `spec.rs` (order-insensitive independent flags, values preserved, flag+value paired,
  `--x=y` ≡ `--x y`).
- Canonical executable: resolved launcher path canonicalized (symlinks resolved).
- Round-trip guarantee: `build_command` output parsed by `parse_launch_spec` with the same
  cwd yields an equal LaunchSpec for any valid profile (including `extra_args`).

### 4.6 Lifecycle, health, stop, adoption

Parity with llama.cpp:

- Readiness probe: `GET /health` on `host:port`; `200` = ready; connection refused / other
  status while process alive = still starting; `503` unhealthy/stuck = not ready. Poll ~2 s,
  probe timeout ~1.5 s, startup timeout 120 s.
- Stop: graceful SIGTERM/terminate, wait up to 10 s, then forced kill; state transitions as D1.
- Start/Stop/Restart, detached child surviving app exit, PID/uptime, occupied-port blocking +
  free-port proposal work identically.
- Discovery/adoption: external `fermion serve` processes are discovered through the process
  identity hook (§4.1, §7), parsed to LaunchSpec, matched to saved profiles or shown as
  temporary profiles; actions Stop/Register/adopt/restart and IP/port conflicts work as D1.
- Lifecycle hook values are declared by the Fermion backend, not hard-coded in core.

### 4.7 Chat capability

- Uses the same OpenAI streaming client (`POST /v1/chat/completions`, `stream: true`).
- Supported request parameters declared by the Fermion runtime backend: **only
  `temperature`, `top_p`, `max_tokens`**. Do not show/validate/send `top_k`, `min_p`,
  `repeat_penalty` for Fermion (Fermion's per-request body does not accept them; repetition
  penalty is a server-start flag available via `extra_args`).
- Request `model`: `options.served_model_name` when set, otherwise the model id returned by
  `GET /v1/models` for the running server (Fermion exposes the profile model alias by default;
  `/v1/models` returns `data[0].id` plus context fields). If `/v1/models` fails, fall back to
  the profile alias/path stem as D1 does for missing alias.
- Chat sidebar parameters come from the runtime backend capability declaration:
  - llama.cpp: unchanged six (`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`,
    `max_tokens`);
  - Fermion: three (`temperature`, `top_p`, `max_tokens`).
  Initial values from profile `options` where keys match (Fermion profile option keys
  `temperature`/`top_p` can seed chat), otherwise runtime schema defaults; `max_tokens` unset
  unless set in session; Reset defaults only affects supported params. Existing validation
  ranges remain.
- Streaming display, stop generation, ephemeral conversation, reasoning/SSE handling and speed
  reporting follow D1 §6.3. If the server provides timings in the stream/response use them;
  otherwise client-side estimated decode speed is shown. No Fermion-specific chat window.

### 4.8 Validation and start behavior

- `validate_profile` for Fermion checks:
  - backend adapter resolves to `fermion` (compatible with runtime; legacy alias applies only
    to llama.cpp);
  - options schema validation (per-key errors);
  - `model` non-empty/trimmed; catalog alias is one of the three language models AND weights
    are locally available (blocking error if missing); custom local path exists and is a
    supported Fermion model source; explain in the message that the app does not download
    models.
  - executable issues remain reported via backend health as in D1.
- Start must re-check/block if weights became unavailable, before spawning `fermion serve`, to
  avoid Fermion's auto-download.
- Version mismatch never blocks validation/start.

### 4.9 Metrics from `GET /api/status`

- Fermion runtime backend exposes a metrics reader parsing `GET /api/status` JSON (short
  timeout, e.g. 1–2 s) into typed fields used by UI:
  - `model` (fallback `model_display`), `model_display`;
  - `cached_tokens` (context used), `max_seq` (context max);
  - `kv_label`, `kv_mb`, `kv_bytes`;
  - `resident_gb`, `phys_footprint_gb`;
  - `last_decode_tok_s` (may be null/absent);
  - `spec_enabled`, `spec_auto_disabled`, `spec_label`;
  - `effort`.
  (Other payload fields such as `pid`, `port`, `uptime_s`, `version`, `status`, `queue`,
  `stuck_detector` may be ignored.)
- Fetch only for the **selected running Fermion profile** (see §5.4); no polling for stopped
  or non-selected profiles. Failure/timeout/malformed JSON is non-fatal (no effect on health
  or process state); UI shows placeholders.

---

## 5. Delta to UI/UX — SPEC §6

### 5.1 Visible naming

Keep the user-visible name **Local Backends** for the section (D1). "Runtime Environment" is
an internal/documentary term only; do not rename UI sections/labels to "Runtime Environment".

### 5.2 Local Backends editor/list deltas

- Runtime backend dropdown lists compiled-in runtimes with labels `llama.cpp (v1.1.1-dev)` and
  `Fermion (v0.3.45)` (when creating/editing backends; existing legacy adapter files show the
  same label and remain editable).
- Directory field becomes optional: show placeholder/help such as "Directory (optional; leave
  empty to use PATH)" and accept empty. Executable check/validation uses directory when
  provided else PATH. Saving an empty directory is allowed if the executable resolves via PATH
  (or validation reports the PATH lookup failure on the directory field).
- VCG/version warning: small ⚠️ indicator plus explanatory text in the Local Backends list for
  backends whose detected runtime version mismatches VCG (or cannot be determined), stating a
  possible minor integration instability; non-blocking; shown alongside backend health status.
  Also surfaced in the profile editor runtime bar/selector when a mismatched backend is
  selected.
- Existing CRUD, confirmation, validation and health status remain.

### 5.3 Profile editor/model selector deltas

- Behave per selected backend runtime:
  - llama.cpp: existing `.gguf` model field, quick picker from `model_directories`, browse;
  - Fermion: model selector lists **only downloaded** Fermion language models
    (Neutrino-2, Neutrino-8B, Neutrino-0.6B) as aliases/display names, excluding Phonon and
    absent models, with no download action; the field also accepts/edits a local model path.
  - Switching backend/model updates the option schema/draft as D1 (`set_schema` preserving
    matching keys); applying the Neutrino-2 preset sets `ctx=131072` for a new profile with
    model `neutrino-2`.
- Option form supports `ctx` presets 32K/65K/131K/custom (custom integer input) and the other
  Fermion options via the generic schema renderer; command preview shows `fermion serve ...`.
- Model note/validation messages follow runtime validation (missing downloaded weights error
  for Fermion with no implicit download; llama behavior unchanged).
- Profile detail/runtime bar: still shows Start/Stop/Restart, PID/uptime, command preview,
  chat button; Fermion selected running profiles add the compact metrics row (below).
- No Collider or Phonon UI.

### 5.4 Fermion metrics row (compact runtime-bar row)

For the **selected running Fermion profile** only, show one compact row in the runtime bar
with, in order:

1. **model** (`model` / `model_display`);
2. **context used/max** (`cached_tokens` / `max_seq`, e.g. `18 492 / 131 072`);
3. **KV label + size** (`kv_label` + `kv_mb` / `kv_bytes`);
4. **resident/footprint memory** (`resident_gb` and `phys_footprint_gb`);
5. **decode tok/s** (`last_decode_tok_s`, placeholder when null);
6. **spec/draft state** (`spec_enabled`, `spec_auto_disabled`, `spec_label`; e.g. draft-tree /
   off / auto-disabled);
7. **effort** (`effort`).

Refresh on the existing runtime UI tick/status refresh for the selected running Fermion
profile only; missing/null fields render placeholders; errors do not alter health state. No
metrics row for llama.cpp or stopped profiles.

---

## 6. Delta to Chat UI/behavior — SPEC §6.3

- Sidebar parameters are generated from the active runtime backend's declared supported chat
  params (llama.cpp: six as D1; Fermion: `temperature`, `top_p`, `max_tokens`).
- All other chat behavior (import system prompt, editable textarea, reset defaults, session-only
  overrides, bubbles, streaming, stop generation, New chat, ephemeral memory, speed display
  with server timings or estimated client speed) remains D1.
- The chat window model name resolution uses the Fermion rules in §4.7; do not send unsupported
  params to Fermion.

---

## 7. Delta to discovery/adoption — SPEC §4.5/§4.6

- Replace direct executable-only matching in `discovery` with a runtime-backend process
  identity hook so wrapped/interpreter-launched processes can be matched:
  - llama.cpp default: canonical OS exe equals resolved `llama-server` path (unchanged);
  - Fermion: canonical OS process may be the Python interpreter; inspect argv to find the
    launcher script path (`argv[1]`/launcher) canonicalized equal to resolved `fermion`
    executable; build effective argv as `[launcher_path, serve, ...]` for parsing and
    preserve OS executable identity as needed for canonical spec matching; avoid matching
    unrelated Python processes.
- Parsed LaunchSpec matching against saved profiles and temporary profiles remains as D1,
  with adapter identity normalized (legacy llama id ≡ stable id). External `fermion serve`
  processes (e.g. launched manually with `fermion serve neutrino-2 --host ... --port ... --kv
  auto --effort low`) are either adopted as matching saved profiles or shown as dashed
  temporary profiles (Stop/Register); conflicts/temp behavior identical to D1.
- `TemporaryProfile` deduction/registration uses the Fermion adapter schema/parser; a parsed
  Fermion command pre-fills a Fermion profile draft (model alias/path, host/port, set
  options, extra args); unparseable commands remain Stop-only temporary profiles with raw
  command.

---

## 8. Delta to lifecycle/process supervisor — SPEC §4.2/§6.2

- No supervisor state-machine redesign required; it consumes the adapter's `Lifecycle`
  hooks as in D1. Add Fermion lifecycle values (§4.6).
- Health polling/adoption uses the profile's backend adapter (both runtimes).
- Detached child/no kill on app exit/explicit stop semantics unchanged for both runtimes.

---

## 9. Delta to testing — D1 acceptance and test strategy

### 9.1 Automated suite (must stay fast, no live Fermion)

Unit tests + fake server **only**:

- Generic runtime backend/VCG metadata tests; stable ids; legacy
  `llama.cpp@v1.1.1-dev` resolution/loading/matching/saving; VCG mismatch warning state
  non-blocking.
- Executable resolution tests for directory present, directory missing/invalid, and PATH
  fallback (both adapters; Windows/Unix naming).
- Fermion option schema/validation tests: each key, ranges, enums, no-`effort` default,
  unknown options; Neutrino-2 preset `ctx=131072` only for neutrino-2.
- Fermion command build, parse (`fermion serve <model>`, `--model`, interpreter-launched
  form, `=` vs space, shorthands 32k/65k/131k, defaults normalization, extra args) and
  LaunchSpec round-trip.
- Fermion local model discovery tests with temp dirs/fake model files: downloaded-only,
  Phonon excluded, aliases mapping, custom local path validation, missing weights blocked.
- Discovery/adoption test with simulated process argv for interpreter-launched Fermion
  (process identity hook) and existing llama.cpp flow regression.
- Chat parameter capability tests (llama six vs Fermion three; sidebar/request building only
  sends supported keys; model resolution `served_model_name` vs `/v1/models`).
- Fake HTTP server tests for Fermion `/health`, `/api/status` metrics parsing (including
  null/missing fields and malformed/failed responses) and OpenAI streaming chat with the
  three supported parameters; status failure non-fatal; metrics polling only for selected
  active Fermion profile where UI/controller logic is testable.
- UI/draft/view tests for new backend editor optional directory, adapter labels, VCG warning
  presentation data, Fermion model list, preset and option form.
- **Do not** include a full live Fermion/Neutrino-2 run in the automated suite (too slow).

### 9.2 Manual live integration test (not automated)

Performed manually by the implementer/agent after implementation, using the installed
Fermion and downloaded weights, with a **reduced context** (e.g. `ctx` small/custom or 32K)
to keep it quick: create Fermion Local Backend (directory/PATH + version/VCG warning),
create Neutrino-2 profile with preset, command preview/copy, Start/health/Stop/Restart,
metrics row from `/api/status`, streaming chat with the three supported params, external
`fermion serve` adoption or temporary profile, conflict behavior, legacy llama.cpp file
compatibility regression. This manual test is not part of `cargo test`.

---

## 10. D2 acceptance criteria (delta to D1 §10)

1. Both runtimes appear in the Local Backend runtime dropdown with labels
   `llama.cpp (v1.1.1-dev)` and `Fermion (v0.3.45)`; stable ids `llama.cpp` and `fermion` are
   saved; legacy `llama.cpp@v1.1.1-dev` files load and work without migration.
2. Local Backend directory is optional for both runtimes; empty directory resolves from
   `PATH`; executable errors are clear; VCG mismatch shows a small non-blocking ⚠️ warning in
   Local Backends and the profile runtime bar.
3. Creating a Fermion profile shows only downloaded language models (Neutrino-2, Neutrino-8B,
   Neutrino-0.6B), never Phonon or undownloaded models; Neutrino-2 preset starts with
   `ctx=131072`; `ctx` supports 32K/65K/131K/custom; other Fermion options match §4.3;
   all other `fermion serve` flags work via `extra_args`; no model download is triggered.
4. Fermion command preview shows deterministic `fermion serve <model> --host ... --port ...`
   with options; parsing recognizes external/interpreter-launched commands and LaunchSpec
   matches/round-trips.
5. Fermion Start/Stop/Restart/health/PID/uptime, occupied-port handling, detached survival,
   external `fermion serve` adoption, temporary profiles/register and IP/port conflicts behave
   with llama.cpp parity.
6. Fermion missing weights are blocked before spawn; a custom local model path is accepted
   if it is a valid Fermion source; no implicit download/install/update exists.
7. Fermion chat streams via OpenAI endpoint, sends only `temperature`, `top_p`, `max_tokens`,
   resolves model via `served_model_name` or `/v1/models`, and displays speed; llama.cpp chat
   retains all six params.
8. Selected running Fermion profile shows the compact metrics row with model, context
   used/max, KV label/size, resident/footprint memory, decode tok/s, spec/draft state and
   effort from `/api/status`; missing fields/errors are harmless; llama.cpp/stopped profiles
   show no row.
9. Collider and Phonon are absent; no persistent model registry; existing llama.cpp
   functionality and D1 acceptance tests remain green; automated suite uses unit tests + fake
   server only, with the reduced-context live Fermion/Neutrino-2 test manual.

---

## Appendix A — Likely affected existing components (implementation map)

| Area | File(s) (D1 paths) | Delta needed |
|---|---|---|
| Adapter contract & registry | `manager/core/src/adapter/mod.rs` | stable ids, VCG metadata, legacy lookup alias, directory-optional executable resolution, process identity, supported chat params, model compatibility, optional metrics, option presets. |
| llama.cpp adapter | `manager/core/src/adapter/llama_cpp.rs` | stable identity `llama.cpp` + VCG `v1.1.1-dev`, legacy id accepted, directory/PATH resolution, supported chat param declaration, process identity default. |
| Fermion adapter (new) | `manager/core/src/adapter/fermion.rs` | new compiled-in runtime backend per §4. |
| Spec | `manager/core/src/adapter/spec.rs` | runtime id normalization/legacy equivalence, model alias/path canonicalization for Fermion, defaults normalization rules. |
| Persistence / validation | `manager/core/src/model.rs`, `store.rs`, `ui/src/draft.rs`, `ui/src/view.rs` | optional `directory`, stable/legacy adapter ids, VCG warning data, Fermion model validation, executable resolution paths. |
| Model discovery | `manager/core/src/models_scan.rs` (or new module) | Fermion downloaded language models local discovery, Phonon excluded, `model_directories` `.gguf` scan unchanged. |
| Discovery/adoption | `manager/core/src/discovery/mod.rs` | hook-based process matching/effective argv; legacy adapter identity; Fermion adoption/temporary profiles. |
| Chat | `manager/core/src/chat.rs`, `ui/src/controller.rs`, `ui/ui/chat.slint` | per-runtime chat param capabilities; Fermion model resolution; sidebar only shows supported params (llama six / Fermion three). |
| Lifecycle/process | `manager/core/src/process.rs` | consume Fermion `Lifecycle` hooks; no state-machine redesign. |
| UI backend/profile | `ui/src/controller.rs`, `draft.rs`, `view.rs`, `ui/ui/settings.slint`, `editor.slint`, `state.slint` | stale names, directory optional UI, VCG warning, Fermion model selector/preset, `ctx` presets, metrics row. |
| Tests / fake server | `manager/core` tests, `manager/ui/src/ui_tests.rs`, `manager/tools/fake-llama-server` | unit/fake-server coverage for all §9.1; no live Fermion in automated suite. |
| Documentation | `manager/SPEC.md`, `manager/PLAN.md` / README as needed | D2 spec is this file; update status/references if required (do not silently contradict this delta). |

## Appendix B — Fermion 0.3.45 reference facts (avoid reverse engineering)

Installed reference in the current environment:

- Launcher: `~/.local/bin/fermion` (symlink into a uv tool environment, Python script with
  shebang to that tool's Python; invoke, do not parse as binary). `fermion --version` outputs
  `fermion 0.3.45`.
- `fermion serve --help` summary: positional `MODEL` (or `--model MODEL`) is required (bare
  `fermion serve` prints model list and exits 2); model accepts alias, repo id, local model
  directory or TRTC `.bin`; optional `--allow-legacy-gguf` for legacy GGUF.
- Relevant serve flags/defaults:
  - `--host HOST` default `127.0.0.1`; `--port PORT` default `8000`;
  - `--ctx CTX`: Neutrino-2 context; accepts `32k` (default = 32768), `65k`, `131k` or token
    count (integer ≥ 512); actual `max_seq` may be fitted to memory and is reported by
    `/api/status`;
  - `--kv {auto,compact,balanced,fp16,fkv5}`;
  - `--effort {none,low,medium,high,xhigh}`; server applies its own default when omitted
    (state default `medium` in the server, but the app must not impose an override — leave
    unset in profile unless chosen);
  - `--no-spec` (Neutrino-2 disable speculative draft head; same output);
  - `--temperature` (Neutrino-2 default 0.6, other models 0.01);
  - `--top-p` (Neutrino-2 default 0.95, other models 1.0);
  - `--max-new` (Neutrino-2 default 16384, other models 1024);
  - `--served-model-name` (id reported by `/v1/models`, default container/catalog name);
  - plus many other server flags (`--draft`, `--spec`, `--backend`, `--device`, `--dtype`,
    `--kv-dtype`, `--yarn-factor`, `--parallel`, `--queue-*`, `--compact`, `--api-key`,
    `--cors`, `--threads`, `--max-new-ceiling` default 4096, `--session-ctx`, `--stuck-*`, ...)
    — all available via `extra_args`.
- Endpoints (single Python process):
  - `GET /health` and `GET /api/status`; `200` with status JSON when healthy, `503` with
    `"status":"unhealthy"` and `"error"` when the stuck detector trips;
  - `GET /v1/models` returns `{"object":"list","data":[{"id":...,"context_window":...,"context_length":...,"max_model_len":...}]}`;
  - `POST /v1/chat/completions` OpenAI-compatible streaming; per-request body accepts
    `temperature`, `top_p`, `max_tokens` (alias `max_completion_tokens`), `thinking_budget`,
    `seed`, `stop`, `tools`; does **not** accept `top_k`, `min_p`, `repeat_penalty`
    (repeat penalty is a server-start flag `--rep-penalty` via `extra_args`).
- `/api/status` observed fields: `status`, `version`, `port`, `pid`, `uptime_s`, `model`,
  `model_display`, `org_name`, `resident_gb`, `phys_footprint_gb`, `spec_enabled`,
  `spec_auto_disabled`, `spec_label`, `kv_mode`, `kv_label`, `kv_blk_skip`, `kv_bytes`,
  `kv_mb`, `cached_tokens`, `conversation_caches`, snapshot fields, `adapter`, `max_seq`,
  `slots`, `queue`, `stuck_detector`, `effort`, `temperature`, `last_spec_tau`,
  `last_spec_k_eff`, `last_decode_tok_s`. Example live values for a running Neutrino-2:
  `model: "neutrino-2"`, `max_seq: 32768`, `cached_tokens: 18492`,
  `kv_label: "Fermion-KV (Balanced)"`, `kv_mb: 303.3`, `resident_gb: 5.47`,
  `phys_footprint_gb: 6.058`, `spec_enabled: true`, `spec_label: "draft-tree"`,
  `effort: "low"`.
- Process shape observed when externally started:
  `/Users/.../fermion-research/bin/python /Users/.../fermion-research/bin/fermion serve neutrino-2 --host 127.0.0.1 --port 8000 --kv auto --effort low`
  (OS process exe is Python, argv[1] is the fermion launcher script).
- Weights/catalog facts:
  - Fermion model directory: `$FERMION_MODEL_DIR`, else `$FERMION_HOME/models`, else
    `~/.fermion/models/`; currently contains `neutrino-2-mac.weights` (~4.5 GiB) and
    `neutrino-2-draft-mac-v4.weights` (~131 MB draft weights), plus a local Hugging Face
    cache under `~/.fermion/.hf` / HF cache; server weights variant
    `neutrino-2-server.weights` for CPU/CUDA.
  - Language catalog entries and aliases:
    - `FermionResearch/Neutrino-2` (aliases `neutrino-2`, `neutrino2`, `n2`),
      downloaded check is local Neutrino-2 weights file;
    - `fermionresearch/Neutrino-8B` (aliases `neutrino`, `neutrino-8b`, `8b`),
      downloaded check is Hugging Face cache directory presence (no network);
    - `fermionresearch/Neutrino-0.6B` (aliases `neutrino-0.6b`, `0.6b`, `draft`),
      same local cache check.
  - Speech entries (Phonon-1 family, Phonon-2/2.5/Nano) are excluded from selection/UI.
  - `fermion serve` calls `ensure_weights(..., auto_download=True)`: if the app spawns it
    with missing weights, it would download. D2 validation must ensure weights exist before
    spawn; the app never offers or triggers downloads itself.
- Installed Fermion package source (for reference if needed):
  `~/.local/share/uv/tools/fermion-research/lib/python3.12/site-packages/fermion/`
  (`cli.py` serve argument parser ~lines 1495–1610, `_neutrino2/server.py` endpoints/status,
  `_neutrino2/profiles.py` `parse_ctx_tokens`/`resolve_effective_kv_and_ctx`/`is_local_installed`,
  `models.py` local-only model detection, `_catalog.py` catalog/aliases). Do not depend on
  accessing this path at runtime; it is documentation for the implementation.

## Appendix C — Decision ledger (Q1–Q13)

| # | Decision captured in this delta |
|---|---|
| Q1 | Consume existing Fermion installation and weights; no installer/downloader in the GUI (§1.2). |
| Q2 | Keep/extend `Adapter` as generic RuntimeBackend; VCG metadata (Fermion `v0.3.45`); mismatch non-fatal ⚠️ warning in Local Backends; directory if provided else PATH (§2). |
| Q3 | Full parity with llama.cpp: backend, profiles, preview, start/stop/restart, health, external adoption, temporary profiles, port conflicts, OpenAI streaming chat, compact Fermion metrics (§1.1, §4, §7). |
| Q4 | Neutrino-2 preset ctx = 131072; options `ctx` (32K/65K/131K/custom), `kv=auto`, `effort` no default override, `temperature`, `top_p`, `max_new`, `no_spec`, `served_model_name`; rest via `extra_args` (§4.3). |
| Q5 | Model field uses Fermion alias (`neutrino-2`); selector lists downloaded Fermion models; local model path accepted for custom models (§3.2, §4.2). |
| Q6 | No persistent model registry/N:N table; RuntimeBackend declares supported formats/models and validates; selector filters compatible models; profile is runtime+model union (§1.2, §2.4, §4.2). |
| Q7 | Generalize RuntimeBackend + VCG to both runtimes; stable ids `llama.cpp`/`fermion`; VCG metadata; non-blocking warning; legacy `llama.cpp@v1.1.1-dev` valid without forced migration (§2.1, §2.2). |
| Q8 | Accept downloaded language models Neutrino-2, Neutrino-8B, Neutrino-0.6B; selector shows only downloaded models, no implicit downloads; exclude Phonon speech models (§4.2). |
| Q9 | Keep visible name Local Backends; "Runtime Environment" internal/documentary; VCG warning appears in Local Backends and profile runtime bar (§5.1, §5.2). |
| Q10 | Compact metrics row in runtime bar of selected running Fermion profile: model, context used/max, KV label+size, resident/footprint memory, decode tok/s, spec/draft state, effort from `/api/status` only for active Fermion profile (§4.9, §5.4). |
| Q11 | RuntimeBackend declares supported Chat params; Fermion shows only `temperature`, `top_p`, `max_tokens`; llama.cpp keeps six (§4.7, §6). |
| Q12 | Automated suite = unit tests + fake server only; full reduced-context live Fermion/Neutrino-2 test is manual and must not be in automatic suite (§9). |
| Q13 | All of the above consolidated and approved; implementation proceeds against this delta + SPEC.md. |
