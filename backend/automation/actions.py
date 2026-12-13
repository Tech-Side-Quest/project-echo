"""Allow-listed local automation. Nothing else can be triggered.

Each action is a fixed Python function with fixed commands. Arguments are
validated by the tool registry (enum action, bounded minutes, bounded text) and
are passed to subprocesses as argv items, never interpolated into a script or
a shell. There is no generic AppleScript, shell, file or URL action.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
from pathlib import Path

from ..core import clock

log = logging.getLogger("echo.automation")

_NOTIFY = ["osascript", "-e", "on run argv", "-e", "display notification (item 2 of argv) with title (item 1 of argv)", "-e", "end run"]
# Fixed script: pauses Music.app only if it is already running (never launches it).
_PAUSE_MUSIC = ["osascript", "-e", 'if application "Music" is running then tell application "Music" to pause']


def _app_installed(name: str) -> bool:
    return any(Path(d, f"{name}.app").exists() for d in ("/Applications", str(Path.home() / "Applications"), "/System/Applications"))


class Automation:
    ACTIONS = ("open_obsidian", "start_timer", "pause_music", "show_reminder")

    def __init__(self, speak=lambda text: None, audit=lambda actor, action, details: None) -> None:
        self.speak = speak
        self.audit = audit
        self.timers: list[dict] = []
        self._lock = threading.Lock()

    def _notify(self, title: str, body: str) -> bool:
        try:
            return subprocess.run(_NOTIFY + [title[:120], body[:220]], capture_output=True, timeout=5).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def run(self, action: str, minutes: float | None = None, text: str | None = None, actor: str = "voice") -> dict:
        if action not in self.ACTIONS:
            return {"error": f"action {action!r} is not allow-listed"}
        self.audit(actor, "automation.run", {"action": action, "minutes": minutes, "text": text})
        if action == "open_obsidian":
            if not _app_installed("Obsidian"):
                return {"error": "Obsidian is not installed in /Applications", "reply": "Obsidian installed nahi hai is Mac pe."}
            r = subprocess.run(["open", "-a", "Obsidian"], capture_output=True, text=True, timeout=10)
            return {"ok": r.returncode == 0, "reply": "Opening Obsidian." if r.returncode == 0 else f"Could not open Obsidian: {r.stderr.strip()[:120]}"}
        if action == "pause_music":
            if shutil.which("osascript") is None:
                return {"error": "osascript unavailable"}
            r = subprocess.run(_PAUSE_MUSIC, capture_output=True, text=True, timeout=10)
            return {"ok": r.returncode == 0, "reply": "Music paused (if it was playing)." if r.returncode == 0 else
                    f"Could not pause music: {r.stderr.strip()[:160]}"}
        if action == "start_timer":
            if not minutes:
                return {"error": "timer needs a duration"}
            return self._timer(minutes, text or "Timer done", kind="timer")
        if action == "show_reminder":
            if minutes:
                return self._timer(minutes, text or "Reminder", kind="reminder")
            ok = self._notify("ECHO reminder", text or "Reminder")
            return {"ok": ok, "reply": f"Reminder shown: {text}" if ok else "Could not show the reminder."}
        return {"error": "unreachable"}

    def _timer(self, minutes: float, text: str, kind: str) -> dict:
        due = clock.now() + minutes * 60
        item = {"id": int(time.time() * 1000), "kind": kind, "text": text, "due": due, "minutes": minutes}

        def fire():
            with self._lock:
                if item not in self.timers:
                    return          # cancelled
                self.timers.remove(item)
            self._notify(f"ECHO {kind}", text)
            self.speak(f"{text}." if kind == "reminder" else f"Timer done: {minutes:g} minutes.")

        th = threading.Timer(minutes * 60, fire)
        th.daemon = True
        with self._lock:
            self.timers.append(item)
        th.start()
        return {"ok": True, "timer": item, "reply": f"{kind.capitalize()} set for {minutes:g} min (until {clock.local_short(due)})."}

    def info(self) -> dict:
        return {"allow_list": list(self.ACTIONS), "obsidian_installed": _app_installed("Obsidian"),
                "timers": [{k: v for k, v in t.items()} for t in self.timers]}
