#!/bin/bash
# resilient_download.sh — download deterministico e "anti-stallo" da Hugging Face.
#
# Uso:
#   resilient_download.sh <repo_id> <filename> <output_path>
#
# Cosa fa:
#   1. Legge da HF API dimensione attesa e SHA-256 del file (LFS).
#   2. Scarica con curl riprendibile (-C -) in un processo separato.
#   3. Un watchdog controlla ogni POLL_INTERVAL secondi se il file cresce:
#      se resta fermo per STALL_TIMEOUT secondi, termina curl e riprende
#      da dove era rimasto (nessun intervento manuale).
#   4. Ripete finché il file non ha la dimensione attesa, poi verifica SHA-256
#      e crea il marker .download-ok nella directory del modello.
#
# Variabili d'ambiente opzionali:
#   STALL_TIMEOUT (default 45)   secondi senza crescita => stallo
#   POLL_INTERVAL (default 5)    intervallo di controllo watchdog
#   MAX_RESTARTS  (default 500)  numero massimo di riprese
#   SPEED_LIMIT   (default 102400) byte/s sotto cui curl considera la connessione lenta
set -uo pipefail

if [ $# -lt 3 ]; then
  echo "Uso: $0 <repo_id> <filename> <output_path>" >&2
  exit 64
fi

REPO="$1"
FILE="$2"
OUT="$3"
STALL_TIMEOUT="${STALL_TIMEOUT:-45}"
POLL_INTERVAL="${POLL_INTERVAL:-5}"
MAX_RESTARTS="${MAX_RESTARTS:-500}"
SPEED_LIMIT="${SPEED_LIMIT:-102400}"
CONNECT_TIMEOUT="${CONNECT_TIMEOUT:-30}"
SPEED_TIME="${SPEED_TIME:-30}"

DIR="$(dirname "$OUT")"
mkdir -p "$DIR"
LOG="$DIR/download.log"
URL="https://huggingface.co/$REPO/resolve/main/$FILE"

log() { printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$LOG"; }
fsize() { stat -f%z "$1" 2>/dev/null || echo 0; }
human() { awk -v b="$1" 'BEGIN{ if (b>=1073741824) printf "%.2f GiB", b/1073741824; else if (b>=1048576) printf "%.2f MiB", b/1048576; else printf "%.1f KiB", b/1024 }'; }

log "=== Download: $REPO / $FILE ==="
log "destinazione: $OUT"

# --- Metadati (dimensione + sha256) da Hugging Face API --------------------
META_JSON=$(curl -fsSL -m 30 "https://huggingface.co/api/models/$REPO?blobs=true") || {
  log "ERRORE: impossibile leggere i metadati di $REPO"; exit 1;
}
read -r EXPECTED SHA <<<"$(printf '%s' "$META_JSON" | REPO="$REPO" FILE="$FILE" python3 -c '
import json, os, sys
d = json.load(sys.stdin)
repo, fn = os.environ["REPO"], os.environ["FILE"]
for s in d.get("siblings", []):
    if s.get("rfilename") == fn:
        lfs = s.get("lfs") or {}
        print(lfs.get("size") or s.get("size") or 0, lfs.get("sha256") or "")
        break
else:
    print(0, "")
')"

if [ -z "${EXPECTED:-}" ] || [ "$EXPECTED" -le 0 ] 2>/dev/null; then
  log "ERRORE: file '$FILE' non trovato o senza dimensione nel repo $REPO"; exit 1
fi
log "dimensione attesa: $EXPECTED byte ($(human "$EXPECTED")) | sha256 atteso: ${SHA:-non disponibile}"

# Già completo e verificato?
if [ -f "$OUT" ] && [ "$(fsize "$OUT")" -eq "$EXPECTED" ] && [ -f "$DIR/.download-ok" ]; then
  ACT=$(shasum -a 256 "$OUT" | awk '{print $1}')
  if [ -z "$SHA" ] || [ "$ACT" = "$SHA" ]; then
    log "già completo e verificato, niente da fare."
    exit 0
  fi
fi

# --- Ciclo di download con watchdog ----------------------------------------
restarts=0
while :; do
  HAVE=$(fsize "$OUT")
  if [ "$HAVE" -eq "$EXPECTED" ]; then break; fi
  if [ "$HAVE" -gt "$EXPECTED" ]; then
    log "file più grande del previsto ($HAVE > $EXPECTED): lo rimuovo e riparto da zero"
    rm -f "$OUT"; HAVE=0
  fi
  restarts=$((restarts + 1))
  if [ "$restarts" -gt "$MAX_RESTARTS" ]; then
    log "FALLITO: superati $MAX_RESTARTS tentativi"; exit 1
  fi
  pct=$(awk -v a="$HAVE" -v b="$EXPECTED" 'BEGIN{printf "%.1f", a*100/b}')
  log "tentativo $restarts: riprendo da $HAVE byte ($pct%)"

  curl -L --fail --silent --show-error --connect-timeout "$CONNECT_TIMEOUT" \
       --speed-limit "$SPEED_LIMIT" --speed-time "$SPEED_TIME" \
       -C - -o "$OUT" "$URL" >>"$LOG" 2>&1 &
  CPID=$!

  last_size="$HAVE"
  last_change=$(date +%s)
  last_report=$last_change
  STALLED=0

  while kill -0 "$CPID" 2>/dev/null; do
    sleep "$POLL_INTERVAL"
    kill -0 "$CPID" 2>/dev/null || break
    sz=$(fsize "$OUT")
    now=$(date +%s)
    if [ "$sz" -gt "$last_size" ]; then
      last_size="$sz"
      last_change="$now"
    fi
    stalled=$((now - last_change))
    if [ $((now - last_report)) -ge 30 ]; then
      pct=$(awk -v a="$sz" -v b="$EXPECTED" 'BEGIN{printf "%.1f", a*100/b}')
      spd=$(awk -v a="$sz" -v b="$last_size" 'BEGIN{print 0}')
      log "progresso: $sz/$EXPECTED byte ($pct%) — $(human "$sz")"
      last_report="$now"
    fi
    if [ "$stalled" -ge "$STALL_TIMEOUT" ]; then
      log "STALLO rilevato: nessuna crescita da ${stalled}s (a $sz byte, $(awk -v a="$sz" -v b="$EXPECTED" 'BEGIN{printf "%.1f", a*100/b}')%). Interrompo curl e riprendo."
      kill "$CPID" 2>/dev/null
      sleep 1
      kill -9 "$CPID" 2>/dev/null
      STALLED=1
      break
    fi
  done
  wait "$CPID" 2>/dev/null
  rc=$?

  HAVE=$(fsize "$OUT")
  if [ "$HAVE" -eq "$EXPECTED" ]; then
    log "dimensione completa raggiunta: $HAVE byte (curl rc=$rc)"
    break
  fi
  if [ "$STALLED" -eq 1 ]; then
    log "watchdog: riavvio download da $HAVE byte"
  else
    log "curl terminato rc=$rc a $HAVE/$EXPECTED byte ($(awk -v a="$HAVE" -v b="$EXPECTED" 'BEGIN{printf "%.1f", a*100/b}')%), riprovo tra 2s"
  fi
  sleep 2
done

# --- Verifica integrità -----------------------------------------------------
if [ -n "$SHA" ]; then
  log "verifica SHA-256 di $(basename "$OUT") (può richiedere qualche secondo)..."
  ACT=$(shasum -a 256 "$OUT" | awk '{print $1}')
  if [ "$ACT" != "$SHA" ]; then
    log "SHA-256 MISMATCH: atteso $SHA, ottenuto $ACT. Rimuovo il file corrotto."
    rm -f "$OUT" "$DIR/.download-ok"
    exit 2
  fi
  log "SHA-256 OK: $ACT"
else
  log "ATTENZIONE: SHA-256 non fornito da HF, verifico solo la dimensione."
fi
touch "$DIR/.download-ok"
log "=== COMPLETATO: $OUT ==="
