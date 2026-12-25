#!/usr/bin/env bash
# PROJECT ECHO — one-time setup. Needs internet ONCE (Python packages + model files); afterwards ECHO runs offline.
# Does not need administrator rights. Does not touch system settings.
set -euo pipefail
cd "$(dirname "$0")"
say_() { printf "\033[1m[setup]\033[0m %s\n" "$*"; }
die() { printf "\033[31m[setup] %s\033[0m\n" "$*" >&2; exit 1; }

[[ "$(uname -s)" == "Darwin" ]] || die "ECHO targets macOS (Apple Silicon)."
[[ "$(uname -m)" == "arm64" ]] || die "Apple Silicon (arm64) required: the Cactus engine build is arm64."
PY="${ECHO_PYTHON:-$(command -v python3.13 || command -v python3.12 || command -v python3 || true)}"
[[ -n "$PY" ]] || die "Python 3.12+ not found (brew install python@3.13)."
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' || die "Python 3.12+ required, found $("$PY" -V)."
command -v ffmpeg >/dev/null || die "ffmpeg not found (brew install ffmpeg). It is used for camera capture."

if [[ ! -d .venv ]]; then say_ "creating .venv with $("$PY" -V)"; "$PY" -m venv .venv; fi
say_ "installing pinned packages (requirements.lock.txt)"
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -r requirements.lock.txt

say_ "fetching + verifying Cactus models (Mirage, Whistle, Needle 3, engine; pinned revisions, SHA-256 checked)"
.venv/bin/python scripts/fetch_models.py

# Neural voices are optional and never downloaded by default. Hima (ECHO's original voice) declares licence
# "other" with no terms, so it is fetched only when asked for. See MODEL_LICENSES.md.
if [[ -n "${ECHO_TTS_ENGINES:-}" ]]; then
  [[ "$ECHO_TTS_ENGINES" == *hima* ]] && say_ "note: Hima's licence is \"other\" with no terms stated (MODEL_LICENSES.md); you are fetching it for your own use"
  say_ "fetching + verifying the voice(s) you asked for: $ECHO_TTS_ENGINES (pinned revisions, SHA-256 checked)"
  .venv/bin/python scripts/fetch_tts.py $ECHO_TTS_ENGINES || say_ "voice model unavailable: ECHO will speak with macOS say"
else
  say_ "speech output: macOS say (no download). Optional voices: ECHO_TTS_ENGINES=kokoro ./setup.sh (Apache-2.0) or hima_mlx (see MODEL_LICENSES.md)"
fi
command -v espeak-ng >/dev/null || say_ "optional: the Kokoro voice (VOICE LAB) needs espeak-ng: brew install espeak-ng (no admin rights needed)"

if [[ "${ECHO_HINGLISH_FALLBACK:-whisper-small}" == "whisper-small" ]]; then
  say_ "fetching Whisper small (faster-whisper int8, pinned revision): the default recogniser for voice commands"
  .venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("Systran/faster-whisper-small", revision="536b0662742c02347bc0e980a01041f333bce120")
print("[setup] whisper small at", p)
PY
fi

[[ -f .env ]] || { cp .env.example .env; chmod 600 .env; say_ "created .env from .env.example (placeholders only; Discord stays off until you fill it in — docs/DISCORD_SETUP.md)"; }
mkdir -p data
say_ "done. Start with ./start.sh"
