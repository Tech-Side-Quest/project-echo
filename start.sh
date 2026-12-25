#!/usr/bin/env bash
# PROJECT ECHO — start the local agent and dashboard (http://127.0.0.1:8765). Checks prerequisites first.
set -uo pipefail
cd "$(dirname "$0")"
ok() { printf "  \033[32m✓\033[0m %s\n" "$*"; }
warn() { printf "  \033[33m!\033[0m %s\n" "$*"; }
bad() { printf "  \033[31m✗\033[0m %s\n" "$*"; FAIL=1; }
FAIL=0
PORT="${ECHO_PORT:-8765}"
echo "ECHO preflight"
[[ "$(uname -s)/$(uname -m)" == "Darwin/arm64" ]] && ok "macOS on Apple Silicon" || bad "needs macOS on Apple Silicon"
[[ -x .venv/bin/python ]] && ok "Python env ($(.venv/bin/python -V))" || bad "no .venv — run ./setup.sh"
command -v ffmpeg >/dev/null && ok "ffmpeg ($(ffmpeg -version | head -1 | cut -d' ' -f3))" || bad "ffmpeg missing — brew install ffmpeg"
if [[ -x .venv/bin/python ]]; then
  .venv/bin/python - <<'PY' && ok "models verified against models/MANIFEST.json (SHA-256)" || bad "model files missing or changed — run ./setup.sh"
import sys
sys.path.insert(0, ".")
from backend.perception.mirage import verify_models
r = verify_models()
sys.exit(0 if r.get("verified") else 1)
PY
  .venv/bin/python -c "import faster_whisper" 2>/dev/null && ok "Whisper small installed (voice commands, English + Hinglish)" || warn "Whisper small not installed: voice commands use Whistle (English only, no start/stop re-check; see docs/SPEECH.md)"
fi
command -v say >/dev/null && ok "macOS speech (say)" || warn "'say' not found: replies will be text-only"
.venv/bin/python scripts/fetch_tts.py --verify >/dev/null 2>&1; rc=$?
if [[ $rc -eq 0 ]]; then ok "local voice models verified (SHA-256)"
elif [[ $rc -eq 3 ]]; then ok "speech output: macOS say (optional neural voices: ECHO_TTS_ENGINES=kokoro ./setup.sh, see MODEL_LICENSES.md)"
else warn "voice model files changed or incomplete: ECHO falls back to macOS say (re-run ./setup.sh)"; fi
.venv/bin/python -c "import mlx.core" 2>/dev/null && ok "MLX (Apple GPU, used by the optional Hima voice)" || warn "MLX missing: the optional Hima MLX voice is unavailable, macOS say is used (./setup.sh)"
command -v espeak-ng >/dev/null && ok "espeak-ng (only for the optional Kokoro voice)" || ok "espeak-ng not installed (only needed if you switch to Kokoro)"
if [[ -f .env ]]; then
  perm=$(stat -f %Lp .env); [[ "$perm" == "600" ]] && ok ".env present (mode 600)" || warn ".env permissions are $perm; recommended: chmod 600 .env"
  if grep -qE '^ECHO_DISCORD_WEBHOOK_URL=.+' .env; then ok "Discord webhook configured (alerts need internet)"
  elif grep -qE '^ECHO_DISCORD_TOKEN=.+' .env; then ok "Discord bot configured (alerts need internet)"
  else warn "Discord not configured: local + voice alerts only (docs/DISCORD_SETUP.md)"; fi
else
  warn "no .env: Discord off (cp .env.example .env)"
fi
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then bad "port $PORT already in use (is ECHO already running?)"; fi
DEVS=$(ffmpeg -hide_banner -f avfoundation -list_devices true -i "" 2>&1 || true)
NCAM=$(printf "%s\n" "$DEVS" | sed -n '/video devices/,/audio devices/p' | grep -E '\[[0-9]+\] ' | grep -vi 'capture screen' | wc -l | tr -d ' ')
[[ "$NCAM" -gt 0 ]] && ok "$NCAM camera device(s) found (macOS may ask for Camera permission on first run)" || warn "no camera found: ECHO will start and keep retrying"
[[ $FAIL -eq 0 ]] || { echo "preflight failed"; exit 1; }
echo
echo "ECHO → http://127.0.0.1:$PORT   (local only; Ctrl-C to stop)"
exec .venv/bin/python -m backend.app
