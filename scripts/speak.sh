#!/bin/bash
# speak.sh — aggiornamento vocale in italiano per il progetto llamanager.
# Usa il server locale ZONOS3-Mini (voce Ginevra, it) su :1919; se non
# risponde, ripiega sulla voce italiana di macOS "Alice".
# Uso: speak.sh "testo" [file_output.wav]
set -uo pipefail

DIR="$(cd "$(dirname "$0")/.." && pwd)"
TEXT="${1:?testo mancante}"
OUT="${2:-$DIR/tts/last.wav}"
VOICE="default_792987ff6236e50d"   # Ginevra (it)
mkdir -p "$(dirname "$OUT")"

BODY=$(python3 - "$TEXT" "$VOICE" <<'PY'
import json, sys
print(json.dumps({
    "text": sys.argv[1],
    "language": "it",
    "speaker_embedding_id": sys.argv[2],
    "stream": False,
    "format": "wav",
    "seed": 7,
}))
PY
)

if ! curl -fsS -m 180 http://127.0.0.1:1919/v2/generate \
     -H 'Content-Type: application/json' -d "$BODY" -o "$OUT" || [ ! -s "$OUT" ]; then
  echo "(Zonos3 non disponibile: uso la voce italiana Alice di macOS)" >&2
  OUT="${OUT%.wav}.aiff"
  say -v Alice -o "$OUT" "$TEXT"
fi

# Riproduzione: afplay, poi ffplay. Se l'audio non è disponibile, il file resta salvato.
afplay "$OUT" 2>/dev/null || ffplay -nodisp -autoexit -loglevel quiet "$OUT" >/dev/null 2>&1 || \
  echo "audio di sistema non disponibile: messaggio salvato in $OUT" >&2
