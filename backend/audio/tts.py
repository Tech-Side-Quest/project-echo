"""Local speech output with the native macOS `say` command (offline, installed voices only).

``speaking`` is the half-duplex signal: while it is set (and for a short tail
afterwards) the microphone engine discards input, so ECHO never transcribes
its own voice and executes it as a command.
"""
from __future__ import annotations

import logging
import re
import subprocess
import threading
import time

from ..config import VoiceSettings

log = logging.getLogger("echo.tts")
TAIL_S = 0.45            # keep the mic suppressed this long after speech ends (room echo)
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿️]")


def installed_voices() -> list[dict]:
    try:
        out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    voices = []
    for line in out.splitlines():
        m = re.match(r"^(.+?)\s{2,}([a-z]{2}_[A-Z]{2})\s+#", line)
        if m:
            voices.append({"name": m.group(1).strip(), "locale": m.group(2)})
    return voices


class Speaker:
    def __init__(self, settings: VoiceSettings, on_state=None) -> None:
        self.settings = settings
        self.on_state = on_state or (lambda speaking, text: None)
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._until = 0.0
        self.voices = installed_voices()
        self.voice_in_use: str | None = None
        self.last_text: str | None = None
        self.last_ms: float | None = None
        self.available = bool(self.voices) or _say_exists()
        self._no_tail_for: subprocess.Popen | None = None
        self.last_end_mono: float | None = None

    @property
    def speaking(self) -> bool:
        p = self._proc
        return (p is not None and p.poll() is None) or time.monotonic() < self._until

    def _voice(self) -> str | None:
        names = {v["name"] for v in self.voices}
        if self.settings.voice in names:
            return self.settings.voice
        for fallback in ("Aman", "Rishi", "Samantha"):
            if fallback in names:
                return fallback
        return None

    def speak(self, text: str, wait: bool = False) -> bool:
        if self.settings.muted or not text:
            return False
        clean = _EMOJI.sub("", text).replace("💀", "").strip()
        if not clean:
            return False
        self.stop()
        voice = self._voice()
        vol = max(0.0, min(1.0, self.settings.volume))
        cmd = ["say", "-r", str(int(self.settings.rate_wpm))]
        if voice:
            cmd += ["-v", voice]
        cmd.append(f"[[volm {vol:.2f}]] {clean}")
        try:
            with self._lock:
                self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as exc:
            log.warning("say failed: %s", exc)
            return False
        self.voice_in_use, self.last_text = voice or "system default", clean
        self.on_state(True, clean)
        t0 = time.perf_counter()

        def watch(p=self._proc):
            p.wait()
            self.last_ms = round((time.perf_counter() - t0) * 1000)
            self.last_end_mono = time.monotonic()
            if self._no_tail_for is not p:
                self._until = time.monotonic() + TAIL_S
            self.on_state(False, clean)

        th = threading.Thread(target=watch, daemon=True)
        th.start()
        if wait:
            th.join(timeout=60)
        return True

    def stop(self, barge_in: bool = False) -> None:
        """Stop speaking. ``barge_in``: the user explicitly pressed push-to-talk, so no echo tail is applied."""
        with self._lock:
            p = self._proc
            if p is not None and p.poll() is None:
                if barge_in:
                    self._no_tail_for = p
                p.terminate()
                try:
                    p.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    p.kill()
            self._until = 0.0 if barge_in else (time.monotonic() + TAIL_S if p is not None else self._until)

    def info(self) -> dict:
        return {"available": self.available, "voice": self._voice(), "requested_voice": self.settings.voice, "muted": self.settings.muted,
                "rate_wpm": self.settings.rate_wpm, "volume": self.settings.volume, "speaking": self.speaking,
                "last_text": self.last_text, "last_duration_ms": self.last_ms, "engine": "macOS say (offline)",
                "voices": [v for v in self.voices if v["locale"] in ("en_IN", "hi_IN", "en_US", "en_GB")][:40]}


def _say_exists() -> bool:
    try:
        return subprocess.run(["which", "say"], capture_output=True).returncode == 0
    except OSError:
        return False
