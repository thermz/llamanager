#!/bin/sh
# Auto-install script for rigon (macOS / Linux, POSIX sh).
#
# - builds the rigon release binary (llamanager-cli)
# - installs it to ~/.local/bin (or $RIGON_INSTALL_DIR)
# - persists PATH and LLAMANAGER_WORKSPACE for the current user's shells
#   via ~/.config/llamanager/rigon.env + a managed block in shell rc files
# - idempotent: re-running replaces the managed block and updates values
#
# Usage:
#   scripts/install_rigon.sh [--workspace DIR] [--install-dir DIR] [--skip-build]
#
# Environment:
#   RIGON_INSTALL_DIR   installation directory (default: $HOME/.local/bin)
#   LLAMANAGER_WORKSPACE  default workspace (default: this repository root)

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
INSTALL_DIR="${RIGON_INSTALL_DIR:-$HOME/.local/bin}"
WORKSPACE="${LLAMANAGER_WORKSPACE:-$REPO_ROOT}"
SKIP_BUILD=0

usage() {
    cat <<'USAGE'
Usage: scripts/install_rigon.sh [OPTIONS]

Options:
  --workspace DIR      llamanager configuration workspace to persist in
                       LLAMANAGER_WORKSPACE (default: this repository root)
  --install-dir DIR    where to install the rigon binary (default: ~/.local/bin)
  --skip-build         do not rebuild; use manager/target/release/rigon if present
  -h, --help           show this help
USAGE
}

while [ $# -gt 0 ]; do
    case "$1" in
        --workspace)
            [ $# -ge 2 ] || { echo "install_rigon: --workspace requires a directory" >&2; exit 2; }
            WORKSPACE="$2"; shift 2 ;;
        --workspace=*) WORKSPACE="${1#--workspace=}"; shift ;;
        --install-dir)
            [ $# -ge 2 ] || { echo "install_rigon: --install-dir requires a directory" >&2; exit 2; }
            INSTALL_DIR="$2"; shift 2 ;;
        --install-dir=*) INSTALL_DIR="${1#--install-dir=}"; shift ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "install_rigon: unknown option '$1'" >&2; usage >&2; exit 2 ;;
    esac
done

abs_path() {
    case "$1" in
        /*) printf '%s' "$1" ;;
        *) printf '%s/%s' "$(pwd)" "$1" ;;
    esac
}

WORKSPACE=$(abs_path "$WORKSPACE")
INSTALL_DIR=$(abs_path "$INSTALL_DIR")

if [ ! -d "$WORKSPACE" ]; then
    echo "install_rigon: workspace directory does not exist: $WORKSPACE" >&2
    exit 1
fi

if [ "$SKIP_BUILD" -eq 0 ]; then
    if ! command -v cargo >/dev/null 2>&1; then
        echo "install_rigon: cargo not found in PATH (install Rust or use --skip-build)" >&2
        exit 1
    fi
    echo "install_rigon: building rigon (release)…"
    (cd "$REPO_ROOT/manager" && cargo build --release -p llamanager-cli)
fi

SRC="$REPO_ROOT/manager/target/release/rigon"
if [ ! -x "$SRC" ]; then
    echo "install_rigon: binary not found at $SRC (run without --skip-build first)" >&2
    exit 1
fi

mkdir -p "$INSTALL_DIR"
cp "$SRC" "$INSTALL_DIR/rigon"
chmod 755 "$INSTALL_DIR/rigon"
echo "install_rigon: installed $INSTALL_DIR/rigon"

# Shared env file sourced by the managed rc block.
ENV_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/llamanager"
ENV_FILE="$ENV_DIR/rigon.env"
mkdir -p "$ENV_DIR"

q_ws=$(printf '%s' "$WORKSPACE" | sed "s/'/'\\\\''/g")
q_dir=$(printf '%s' "$INSTALL_DIR" | sed "s/'/'\\\\''/g")
cat > "$ENV_FILE" <<ENVEOF
# Managed by llamanager scripts/install_rigon.sh
export LLAMANAGER_WORKSPACE='$q_ws'
case ":\$PATH:" in
  *':$q_dir:'*) ;;
  *) export PATH='$q_dir'":\$PATH" ;;
esac
ENVEOF

START_MARK='# >>> llamanager rigon >>>'
END_MARK='# <<< llamanager rigon <<<'

update_rc() {
    rc="$1"
    [ -f "$rc" ] || : > "$rc"
    tmp=$(mktemp "${TMPDIR:-/tmp}/rigon-rc.XXXXXX")
    awk -v start="$START_MARK" -v end="$END_MARK" '
        $0 == start { skip = 1; next }
        $0 == end { skip = 0; next }
        !skip { print }
    ' "$rc" > "$tmp"
    {
        printf '%s\n' "$START_MARK"
        printf '[ -f "%s" ] && . "%s"\n' "$ENV_FILE" "$ENV_FILE"
        printf '%s\n' "$END_MARK"
    } >> "$tmp"
    mv "$tmp" "$rc"
}

# Update existing rc files and add zsh's always-read .zshenv when zsh exists.
updated=""
for rc in "$HOME/.profile" "$HOME/.bashrc" "$HOME/.zshrc"; do
    if [ -f "$rc" ]; then
        update_rc "$rc"
        updated="$updated $rc"
    fi
done
if command -v zsh >/dev/null 2>&1; then
    [ -f "$HOME/.zshenv" ] || : > "$HOME/.zshenv"
    update_rc "$HOME/.zshenv"
    updated="$updated $HOME/.zshenv"
fi
if command -v bash >/dev/null 2>&1; then
    [ -f "$HOME/.bashrc" ] || : > "$HOME/.bashrc"
    update_rc "$HOME/.bashrc"
    case "$updated" in *"$HOME/.bashrc"*) ;; *) updated="$updated $HOME/.bashrc" ;; esac
fi
if [ -z "$updated" ]; then
    update_rc "$HOME/.profile"
    updated="$HOME/.profile"
fi

echo "install_rigon: workspace set to $WORKSPACE (LLAMANAGER_WORKSPACE)"
echo "install_rigon: env file: $ENV_FILE"
echo "install_rigon: updated shell rc:$updated"
echo "install_rigon: done. Open a new terminal (or source the env file) and run: rigon --version"
"$INSTALL_DIR/rigon" --version || true
