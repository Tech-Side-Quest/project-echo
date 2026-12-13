"""Local delivery channels: macOS desktop notification and ECHO's voice."""
from __future__ import annotations

import subprocess

from .outbox import DeliveryError

# Fixed AppleScript; title and body are passed as argv items, never interpolated into the script.
_NOTIFY = ["osascript", "-e", "on run argv", "-e", "display notification (item 2 of argv) with title (item 1 of argv)",
           "-e", "end run"]


class LocalDesktopChannel:
    name = "local"

    def __init__(self, enabled=lambda: True) -> None:
        self.enabled = enabled

    def available(self) -> tuple[bool, str]:
        return True, ""

    def deliver(self, item: dict) -> dict:
        if not self.enabled():
            raise DeliveryError("desktop notifications disabled in settings", retryable=False)
        body = item["body"].split("\n")[0][:220]
        try:
            r = subprocess.run(_NOTIFY + [f"ECHO · {item['title']}"[:120], body], capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise DeliveryError(f"osascript failed: {exc}")
        if r.returncode != 0:
            raise DeliveryError(f"osascript: {r.stderr.strip()[:200]}", retryable=False)
        return {"via": "osascript display notification"}


class VoiceChannel:
    name = "voice"

    def __init__(self, tts, enabled=lambda: True) -> None:
        self.tts = tts
        self.enabled = enabled

    def available(self) -> tuple[bool, str]:
        return True, ""          # local and always reachable; mute/disable are policy, decided at enqueue time

    def deliver(self, item: dict) -> dict:
        if not self.enabled() or self.tts.settings.muted:
            raise DeliveryError("voice muted or voice alerts disabled", retryable=False)
        text = (item.get("payload") or {}).get("spoken") or item["title"]
        ok = self.tts.speak(text, wait=False, source="alert")      # alerts queue behind each other, never overlap
        if not ok:
            raise DeliveryError("speech synthesis unavailable", retryable=False)
        return {"via": "local speech", "engine": self.tts.settings.tts_engine, "queued": True}
