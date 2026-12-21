#!/bin/bash
# stop.sh <model-name|all> — ferma llama-server del modello indicato.
set -uo pipefail
DIR="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="${1:?Uso: stop.sh <model-name|all>}"

stop_one() {
  local name="$1" pidfile="$DIR/run/$1.pid" pid
  [ -f "$pidfile" ] || { echo "$name: non in esecuzione"; return 0; }
  pid=$(cat "$pidfile")
  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null
    for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
    kill -9 "$pid" 2>/dev/null || true
    echo "$name: fermato (PID $pid)"
  else
    echo "$name: PID $pid non attivo"
  fi
  rm -f "$pidfile"
}

if [ "$TARGET" = "all" ]; then
  for f in "$DIR"/run/*.pid; do
    [ -f "$f" ] || continue
    stop_one "$(basename "$f" .pid)"
  done
else
  stop_one "$TARGET"
fi
