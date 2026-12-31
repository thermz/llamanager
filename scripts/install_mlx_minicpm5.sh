#!/bin/bash
# install_mlx_minicpm5.sh — install MLX-VLM (Apple Silicon) and the MiniCPM5-15B-A2.5B
# MLX 4-bit model for llamanager, then create the local backend/profile JSON files.
#
# Usage:
#   scripts/install_mlx_minicpm5.sh [--no-config] [--force-config]
#
# Environment overrides:
#   MLX_HOME       runtime folder (default: <workspace>/mlx-vlm)
#   MODEL_DIR      model snapshot folder (default: <workspace>/models/minicpm5-15b-a2.5b-mlx)
#   MLX_REVISION   Hugging Face model revision (default: pinned commit below)
#   MLX_VLM_SPEC   pip requirement for mlx-vlm (default: pinned upstream commit below)
#   PYTHON_VERSION Python version for the venv (default: 3.12)
#
# The app itself never downloads models at runtime; this is the explicit distribution helper
# that prepares a local MLX backend + MiniCPM5 model snapshot.
set -euo pipefail

ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
REPO="openbmb/MiniCPM5-15B-A2.5B-MLX"
REVISION="${MLX_REVISION:-233b013dd0f63b6797f6df964957da157bc35287}"
MLX_HOME="${MLX_HOME:-$ROOT/mlx-vlm}"
VENV="$MLX_HOME/.venv"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/minicpm5-15b-a2.5b-mlx}"
MLX_VLM_SPEC="${MLX_VLM_SPEC:-git+https://github.com/Neywa-Labs/mlx-vlm.git@d2fb697a2ff008f7db83daf6f8dacbba8babcf42}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
MODEL_SHA256="ca6168b04de886fe174293a7d00181f6931d54683daace054a024837663943d1"

WRITE_CONFIG=1
FORCE_CONFIG=0

for arg in "$@"; do
  case "$arg" in
    --no-config) WRITE_CONFIG=0 ;;
    --force-config) FORCE_CONFIG=1 ;;
    -h|--help)
      sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (try --help)" >&2
      exit 64
      ;;
  esac
done

log() { printf '[mlx-minicpm5] %s\n' "$*"; }
fsize() { stat -f%z "$1" 2>/dev/null || echo 0; }
file_sha() { shasum -a 256 "$1" | awk '{print $1}'; }

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "ERROR: MLX-VLM requires macOS on Apple Silicon (arm64)." >&2
  exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "ERROR: 'uv' is required. Install it e.g. with: brew install uv" >&2
  exit 1
fi
if ! command -v curl >/dev/null 2>&1; then
  echo "ERROR: 'curl' is required." >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# 1. Isolated Python environment with pinned MLX-VLM
# ---------------------------------------------------------------------------
log "Preparing MLX-VLM environment in $VENV"
mkdir -p "$MLX_HOME"
if [ ! -x "$VENV/bin/python" ] || ! "$VENV/bin/python" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] >= (3, 11) else 1)' 2>/dev/null; then
  log "Creating Python $PYTHON_VERSION venv (uv)"
  uv venv --python "$PYTHON_VERSION" "$VENV"
fi
log "Installing pinned mlx-vlm: $MLX_VLM_SPEC"
uv pip install --python "$VENV/bin/python" "$MLX_VLM_SPEC"

log "Verifying Python, mlx-vlm and Metal"
"$VENV/bin/python" - <<'PY'
import importlib.metadata as metadata
import mlx.core as mx
import mlx_vlm  # noqa: F401

version = metadata.version("mlx-vlm")
print(f"mlx-vlm {version}; Metal available: {mx.metal.is_available()}")
assert mx.metal.is_available(), "Metal is not available in this Python environment"
PY

# ---------------------------------------------------------------------------
# 2. Resumable, verified download of the official MiniCPM5 MLX snapshot
# ---------------------------------------------------------------------------
fetch_file() {
  local name="$1"
  local expected="$2"
  local sha="${3:-}"
  local out="$MODEL_DIR/$name"
  local url="https://huggingface.co/$REPO/resolve/$REVISION/$name"

  if [ -f "$out" ]; then
    local have
    have="$(fsize "$out")"
    if [ "$have" -eq "$expected" ]; then
      if [ -z "$sha" ] || [ "$(file_sha "$out")" = "$sha" ]; then
        log "OK   $name ($expected bytes, already present)"
        return 0
      fi
    elif [ "$have" -gt "$expected" ]; then
      log "Removing oversized/invalid $name ($have > $expected)"
      rm -f "$out"
    fi
  fi

  mkdir -p "$MODEL_DIR"
  local attempts=0
  while :; do
    local have
    have="$(fsize "$out")"
    if [ "$have" -eq "$expected" ]; then
      break
    fi
    attempts=$((attempts + 1))
    if [ "$attempts" -gt 100 ]; then
      echo "ERROR: too many download attempts for $name" >&2
      exit 1
    fi
    log "GET  $name (attempt $attempts, $have/$expected bytes)"
    # --speed-limit/--speed-time abort stalled connections; -C - resumes from the partial file.
    curl -L --fail --silent --show-error \
      --connect-timeout 30 --retry 3 --retry-delay 2 \
      --speed-limit 102400 --speed-time 45 \
      -C - -o "$out" "$url" || true
    have="$(fsize "$out")"
    if [ "$have" -gt "$expected" ]; then
      log "Oversized partial file, restarting $name"
      rm -f "$out"
    fi
    if [ "$(fsize "$out")" -eq "$expected" ]; then
      break
    fi
    sleep 2
  done

  if [ -n "$sha" ]; then
    local actual
    actual="$(file_sha "$out")"
    if [ "$actual" != "$sha" ]; then
      echo "ERROR: SHA-256 mismatch for $name: expected $sha, got $actual" >&2
      rm -f "$out"
      exit 2
    fi
    log "SHA-256 OK: $name"
  fi
}

log "Downloading MiniCPM5-15B-A2.5B-MLX (revision $REVISION) into $MODEL_DIR"
fetch_file ".gitattributes" 1519
fetch_file "README-cn.md" 100629
fetch_file "README.md" 102636
fetch_file "chat_template.jinja" 5862
fetch_file "config.json" 975
fetch_file "generation_config.json" 213
fetch_file "model.safetensors" 9220689496 "$MODEL_SHA256"
fetch_file "model.safetensors.index.json" 68603
fetch_file "special_tokens_map.json" 551
fetch_file "tokenizer.json" 9894271
fetch_file "tokenizer_config.json" 94391

log "Validating MLX snapshot structure"
"$VENV/bin/python" - "$MODEL_DIR" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
config = json.loads((root / "config.json").read_text())
assert isinstance(config, dict), "config.json must be an object"
assert config.get("model_type") == "minicpm5_moe", f"unexpected model_type: {config.get('model_type')}"
for name in ("tokenizer.json", "tokenizer_config.json"):
    assert (root / name).is_file(), f"missing {name}"
weights = root / "model.safetensors"
assert weights.is_file() and weights.stat().st_size == 9220689496, "invalid model.safetensors"
print(f"snapshot ok: {config.get('model_type')}, {config.get('architectures')}, weights={weights.stat().st_size} bytes")
PY
touch "$MODEL_DIR/.download-ok"

# ---------------------------------------------------------------------------
# 3. Local Backend + profile JSON for llamanager
# ---------------------------------------------------------------------------
if [ "$WRITE_CONFIG" = "1" ]; then
  BACKEND_DIR_FIELD="$VENV/bin"
  MODEL_FIELD="$MODEL_DIR"
  if [ "$MLX_HOME" = "$ROOT/mlx-vlm" ]; then
    BACKEND_DIR_FIELD="mlx-vlm/.venv/bin"
  fi
  if [ "$MODEL_DIR" = "$ROOT/models/minicpm5-15b-a2.5b-mlx" ]; then
    MODEL_FIELD="models/minicpm5-15b-a2.5b-mlx"
  fi
  mkdir -p "$ROOT/backends" "$ROOT/profiles"
  BACKEND_FILE="$ROOT/backends/mlx-vlm.json"
  PROFILE_FILE="$ROOT/profiles/minicpm5-15b-mlx.json"
  if [ ! -f "$BACKEND_FILE" ] || [ "$FORCE_CONFIG" = "1" ]; then
    cat > "$BACKEND_FILE" <<EOF
{
  "schema_version": 1,
  "id": "mlx-vlm",
  "name": "MLX-VLM (v0.8.6)",
  "adapter": "mlx-vlm",
  "directory": "$BACKEND_DIR_FIELD"
}
EOF
    log "Wrote $BACKEND_FILE"
  else
    log "Keeping existing $BACKEND_FILE (use --force-config to overwrite)"
  fi
  if [ ! -f "$PROFILE_FILE" ] || [ "$FORCE_CONFIG" = "1" ]; then
    cat > "$PROFILE_FILE" <<EOF
{
  "schema_version": 1,
  "id": "minicpm5-15b-mlx",
  "name": "MiniCPM5 15B MLX 4-bit",
  "backend": "mlx-vlm",
  "model": "$MODEL_FIELD",
  "host": "127.0.0.1",
  "port": 8084,
  "options": {
    "enable_thinking": true,
    "thinking_budget": 512,
    "max_tokens": 4096,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0
  },
  "extra_args": []
}
EOF
    log "Wrote $PROFILE_FILE"
  else
    log "Keeping existing $PROFILE_FILE (use --force-config to overwrite)"
  fi
fi

log "Done. Start llamanager, Refresh, then start the profile 'MiniCPM5 15B MLX 4-bit'."
log "Runtime python: $VENV/bin/python"
log "Model snapshot: $MODEL_DIR"
