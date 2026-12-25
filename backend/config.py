"""Paths, environment and default parameters for PROJECT ECHO.

Everything ECHO needs at runtime is local. Importing this module loads `.env`
(without overriding variables already set) and :func:`offline_environment`
pins the Cactus SDK to the project's checksum-verified engine and weights so it
never contacts the network at runtime:

* ``CACTUS_TELEMETRY=0`` / ``DO_NOT_TRACK=1`` disable the SDK's usage counter.
* ``HF_HUB_OFFLINE=1`` stops huggingface_hub from making requests.
* ``CACTUS_LIB_PATH`` / ``CACTUS_*_WEIGHTS`` point at ./models, which bypasses
  ``fetch.fetch_weights`` (that function pings Hugging Face on every call).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
ENGINE_PATH = MODELS_DIR / "engine" / "libcactus.dylib"
MIRAGE_WEIGHTS = MODELS_DIR / "mirage.cact"
WHISTLE_WEIGHTS = MODELS_DIR / "whistle.cact"
NEEDLE_WEIGHTS = MODELS_DIR / "needle3.cact"
MANIFEST_PATH = MODELS_DIR / "MANIFEST.json"
FRONTEND_DIR = ROOT / "frontend"
CONFIG_DIR = ROOT / "config"


def _load_dotenv(path: Path) -> None:
    """Minimal KEY=VALUE loader. Existing environment variables win."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.environ.get("ECHO_DATA_DIR", ROOT / "data"))
DB_PATH = DATA_DIR / "echo.sqlite"
REFERENCES_DIR = DATA_DIR / "references"
SNAPSHOTS_DIR = DATA_DIR / "snapshots"

HOST = os.environ.get("ECHO_HOST", "127.0.0.1")
PORT = int(os.environ.get("ECHO_PORT", "8765"))
THREADS = int(os.environ.get("ECHO_THREADS", "4"))
HINGLISH_FALLBACK = os.environ.get("ECHO_HINGLISH_FALLBACK", "whisper-small").strip().lower()
# Recogniser for push-to-talk commands (issue #2): "whisper-small" (default when installed) or "whistle" (low latency;
# its state-changing commands are re-checked by Whisper small when that is installed). See docs/SPEECH.md.
SPEECH = os.environ.get("ECHO_SPEECH", "whisper-small").strip().lower()
DISPLAY_TZ = os.environ.get("ECHO_DISPLAY_TZ", "Asia/Kolkata")


def offline_environment() -> None:
    os.environ["CACTUS_TELEMETRY"] = "0"
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    if ENGINE_PATH.is_file():
        os.environ["CACTUS_LIB_PATH"] = str(ENGINE_PATH)
    if WHISTLE_WEIGHTS.is_file():
        os.environ["CACTUS_WHISTLE_WEIGHTS"] = str(WHISTLE_WEIGHTS)
    if NEEDLE_WEIGHTS.is_file():
        os.environ["CACTUS_NEEDLE_WEIGHTS"] = str(NEEDLE_WEIGHTS)


_WEBHOOK_RE = re.compile(r"https://(?:discord\.com|discordapp\.com|ptb\.discord\.com|canary\.discord\.com)/api/webhooks/\d{5,25}/[A-Za-z0-9_\-]{20,100}")
_SECRET_RE = re.compile(r"https?://[^\s\"']*/api/webhooks/[^\s\"']+|(?<![A-Za-z0-9_\-])[A-Za-z0-9_\-]{24,}\.[A-Za-z0-9_\-]{6,}\.[A-Za-z0-9_\-]{27,}")


def redact(text) -> str:
    """Remove anything that looks like a Discord webhook URL or bot token from a message before it is stored or shown."""
    return _SECRET_RE.sub("[redacted]", str(text)) if text is not None else ""


@dataclass
class DiscordConfig:
    token: str = field(default="", repr=False)
    guild_id: int | None = None
    allowed_user_ids: frozenset[int] = frozenset()
    alerts_channel_id: int | None = None
    chat_channel_id: int | None = None
    events_channel_id: int | None = None
    # A channel webhook (alerts only, no commands). A secret: read from .env, never logged, shown or stored elsewhere.
    webhook_url: str = field(default="", repr=False)
    webhook_invalid: bool = False

    @property
    def bot_configured(self) -> bool:
        return bool(self.token and self.guild_id and self.allowed_user_ids and self.alerts_channel_id)

    @property
    def configured(self) -> bool:
        """Discord alerts can be delivered: through the webhook, or through the bot."""
        return bool(self.webhook_url) or self.bot_configured

    @property
    def mode(self) -> str:
        return "webhook" if self.webhook_url else ("bot" if self.bot_configured else "off")

    @property
    def webhook_hint(self) -> str | None:
        """A masked form that is safe to show: host and the last 4 digits of the webhook id, never the token."""
        if not self.webhook_url:
            return None
        host, _, rest = self.webhook_url.removeprefix("https://").partition("/api/webhooks/")
        return f"{host}/api/webhooks/…{rest.split('/', 1)[0][-4:]}/••••••"

    def missing(self) -> list[str]:
        if self.webhook_url:
            return []
        out = ["ECHO_DISCORD_WEBHOOK_URL (invalid format)"] if self.webhook_invalid else []
        if not self.token:
            out.append("ECHO_DISCORD_TOKEN")
        if not self.guild_id:
            out.append("ECHO_DISCORD_GUILD_ID")
        if not self.allowed_user_ids:
            out.append("ECHO_DISCORD_ALLOWED_USER_IDS")
        if not self.alerts_channel_id:
            out.append("ECHO_DISCORD_ALERTS_CHANNEL_ID")
        return out


def _int_or_none(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw.isdigit() else None


def discord_config() -> DiscordConfig:
    hook = os.environ.get("ECHO_DISCORD_WEBHOOK_URL", "").strip()
    ids = frozenset(int(x) for x in os.environ.get("ECHO_DISCORD_ALLOWED_USER_IDS", "").replace(" ", "").split(",") if x.isdigit())
    return DiscordConfig(
        token=os.environ.get("ECHO_DISCORD_TOKEN", "").strip(),
        guild_id=_int_or_none("ECHO_DISCORD_GUILD_ID"),
        allowed_user_ids=ids,
        alerts_channel_id=_int_or_none("ECHO_DISCORD_ALERTS_CHANNEL_ID"),
        chat_channel_id=_int_or_none("ECHO_DISCORD_CHAT_CHANNEL_ID"),
        events_channel_id=_int_or_none("ECHO_DISCORD_EVENTS_CHANNEL_ID"),
        webhook_url=hook if _WEBHOOK_RE.fullmatch(hook) else "",
        webhook_invalid=bool(hook) and not _WEBHOOK_RE.fullmatch(hook),
    )


# ---------------------------------------------------------------------------
# Tunable parameters. These are STARTING values for testing, not validated
# production defaults; every one is editable from the dashboard and persisted.
# ---------------------------------------------------------------------------
@dataclass
class PerceptionSettings:
    capture_width: int = 1280
    capture_height: int = 720
    capture_fps: int = 15
    inference_max_side: int = 960        # frames are resized to this before Mirage
    idle_interval_s: float = 1.0         # observation period when nothing is happening
    burst_interval_s: float = 0.3        # period after motion or while an object is uncertain
    burst_hold_s: float = 6.0            # stay in burst mode this long after the last trigger
    motion_trigger: float = 0.02         # fraction of changed pixels that triggers a burst
    min_score: float = 0.25              # Mirage detection confidence filter
    preview_fps: float = 8.0             # JPEG preview frames pushed to the dashboard
    preview_max_side: int = 960


@dataclass
class MatchSettings:
    found_threshold: float = 0.55        # fused score at/above which the object counts as found
    absent_threshold: float = 0.30       # below this at the anchor (and no candidate) the object is absent
    anchor_ncc_present: float = 0.60     # anchor patch vs last confirmed patch
    background_ncc_absent: float = 0.70  # anchor patch vs calibration background: desk visible again
    orb_min_inliers: int = 8
    min_size_cue: float = 0.19           # reject candidates whose area differs > ~3x from the enrolled area


@dataclass
class StateSettings:
    present_confirm_hits: int = 3        # consecutive matches to establish presence
    missing_candidate_misses: int = 3    # consecutive valid misses to enter MISSING_CANDIDATE
    confirm_missing_misses: int = 6      # misses required before CONFIRMED_MISSING ...
    confirm_missing_s: float = 8.0       # ... and at least this long since the first valid miss
    reappear_confirm_hits: int = 3       # consecutive matches to confirm REAPPEARED
    move_threshold: float = 0.08         # normalised centre displacement treated as a move
    move_confirm_hits: int = 2
    move_min_score: float = 0.70         # only strong matches count as evidence of a move (weak ones may be another object)
    move_max_overlap: float = 0.30       # boxes overlapping more than this (of the smaller box) = same spot, re-boxed
    occlusion_timeout_s: float = 120.0   # OCCLUSION_POSSIBLE longer than this is reported (not as missing)
    camera_gap_s: float = 3.0            # no frame for this long = camera unavailable


@dataclass
class PrivacySettings:
    camera_paused: bool = False
    mic_muted: bool = False
    privacy_mode: bool = False           # pauses camera + mic, blocks snapshots everywhere
    snapshot_retention_days: int = 7
    remote_snapshots: bool = False       # allow /snapshot and evidence over Discord
    evidence_uploads: bool = False       # attach evidence crops to Discord alerts
    store_reference_images: bool = True


@dataclass
class VoiceSettings:
    voice: str = "Aman"                  # macOS voice; falls back to the system default if missing
    rate_wpm: int = 185
    volume: float = 0.9
    muted: bool = False
    personality: str = "hinglish"        # hinglish | echo_bro (both speak the random Hinglish lines) | professional | friendly | sarcastic | minimal
    tts_engine: str = "hima_mlx"         # hima_mlx (approved by the user) | kokoro | hima_onnx | macos | indus — see docs/VOICE_MODEL_EVALUATION.md
    neural_voice: str = "Siddharth"      # neural voice (Hima: Siddharth/Ishaan/Nikhil male; Kokoro: hm_psi/hm_omega male); unknown -> engine default
    speak_last_seen: bool = False        # append "Last seen, <stored time>." to spoken missing alerts
    speech_rate: float = 1.0             # 0.75..1.35; native for say/Kokoro, pitch-preserving time-stretch otherwise
    speech_profile: str = "auto"         # auto (engine default) | native_mixed | phonetic_devanagari | roman
    stt_language: str = "en"             # Whistle language; Hinglish goes through the fallback
    hands_free: bool = False             # VAD + "Echo ..." wake phrase; push-to-talk otherwise
    input_device: str | None = None


@dataclass
class NotificationSettings:
    local_desktop: bool = True
    voice_alerts: bool = True
    discord_alerts: bool = True
    max_retries: int = 8
    alert_max_age_s: float = 3600.0      # undelivered alerts older than this expire
    low_confidence_immediate: bool = False


@dataclass
class AgentSettings:
    router: str = "parser-first"         # parser-first | needle-first | parser-only | needle-only (chosen from measured accuracy)
    speak_text_replies: bool = False     # speak replies to typed commands too (voice commands are always answered aloud)


# enumerated / bounded settings: a bad PATCH value is ignored rather than stored
_CHOICES = {
    ("voice", "tts_engine"): ("macos", "hima_onnx", "hima_mlx", "kokoro", "indus"),
    ("voice", "personality"): ("echo_bro", "hinglish", "friendly", "professional", "sarcastic", "minimal"),
    ("voice", "speech_profile"): ("auto", "native_mixed", "phonetic_devanagari", "roman", "raw_mixed"),
}
_RANGES = {("voice", "speech_rate"): (0.75, 1.35), ("voice", "volume"): (0.0, 1.0)}


@dataclass
class Settings:
    perception: PerceptionSettings = field(default_factory=PerceptionSettings)
    matching: MatchSettings = field(default_factory=MatchSettings)
    state: StateSettings = field(default_factory=StateSettings)
    privacy: PrivacySettings = field(default_factory=PrivacySettings)
    voice: VoiceSettings = field(default_factory=VoiceSettings)
    notifications: NotificationSettings = field(default_factory=NotificationSettings)
    agent: AgentSettings = field(default_factory=AgentSettings)

    def to_dict(self) -> dict:
        return asdict(self)

    def apply(self, patch: dict) -> list[str]:
        """Apply a nested {group: {key: value}} patch with type coercion. Returns changed paths."""
        changed = []
        for group, values in (patch or {}).items():
            target = getattr(self, group, None)
            if target is None or not isinstance(values, dict):
                continue
            for key, value in values.items():
                if not hasattr(target, key):
                    continue
                current = getattr(target, key)
                try:
                    if isinstance(current, bool):
                        value = value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")
                    elif isinstance(current, int):
                        value = int(value)
                    elif isinstance(current, float):
                        value = float(value)
                    elif current is None or isinstance(current, str):
                        value = None if value in (None, "") else str(value)
                except (TypeError, ValueError):
                    continue
                allowed = _CHOICES.get((group, key))
                if allowed is not None and value not in allowed:
                    continue
                if (group, key) in _RANGES:
                    lo, hi = _RANGES[(group, key)]
                    value = min(hi, max(lo, value))
                if value != current:
                    setattr(target, key, value)
                    changed.append(f"{group}.{key}")
        return changed
