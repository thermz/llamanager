#!/bin/bash
# serve.sh <model-name> — avvia llama-server per il modello indicato
# (legge models/<model-name>/model.conf) su 127.0.0.1:<PORT>.
set -euo pipefail

DIR="$(cd "$(dirname "$0")/.." && pwd)"
NAME="${1:?Uso: serve.sh <model-name>}"
CONF="$DIR/models/$NAME/model.conf"
[ -f "$CONF" ] || { echo "Config non trovata: $CONF" >&2; exit 1; }
# shellcheck disable=SC1090
source "$CONF"

MODEL_PATH="$DIR/$MODEL"
if [ ! -f "$MODEL_PATH" ]; then
  echo "Modello non trovato: $MODEL_PATH (esegui prima il download)" >&2
  exit 1
fi

BIN="$DIR/llama.cpp/bin/llama-server"
mkdir -p "$DIR/run" "$DIR/logs"
PIDFILE="$DIR/run/$NAME.pid"
LOGFILE="$DIR/logs/$NAME.log"

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "$NAME è già in esecuzione (PID $(cat "$PIDFILE")) su http://127.0.0.1:$PORT"
  exit 0
fi

nohup "$BIN" \
  -m "$MODEL_PATH" \
  -a "$ALIAS" \
  --jinja \
  --reasoning-format deepseek \
  -ngl 99 \
  -c "$CTX" \
  -fa on -ctk q8_0 -ctv q8_0 \
  -b 2048 -ub 512 \
  -t 10 -tb 10 \
  -np 1 \
  -lm mlock \
  --host 127.0.0.1 \
  --port "$PORT" \
  --metrics \
  "${EXTRA_ARGS[@]}" \
  >>"$LOGFILE" 2>&1 &
echo $! >"$PIDFILE"

for i in $(seq 1 120); do
  if curl -fsS -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "$NAME pronto su http://127.0.0.1:$PORT (PID $(cat "$PIDFILE"), alias $ALIAS)"
    exit 0
  fi
  if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "ERRORE: llama-server è terminato, vedi $LOGFILE" >&2
    tail -n 20 "$LOGFILE" >&2
    exit 1
  fi
  sleep 1
done

echo "Timeout in attesa che $NAME diventi pronto, vedi $LOGFILE" >&2
exit 1
