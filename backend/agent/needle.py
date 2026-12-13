"""Needle 3 tool router (Cactus, 35 MB, local).

Needle is a tool-calling model, not a chat model: text in, a schema-constrained
JSON tool call out (or an empty call = refusal). We use ``complete()`` (one
turn, no execution) so ECHO's own registry validates and permission-checks the
proposed call before anything runs; tool results are never fed back to Needle,
so nothing the camera reads (OCR) or a memory row contains can steer it.

Following the official guidance ("keep a toolset small"), Needle sees a reduced
core toolset, not all of ECHO's tools. Registered object names are passed as
system *facts*, never as instructions.
"""
from __future__ import annotations

import json
import logging
import threading
import time

from .. import config

log = logging.getLogger("echo.needle")

CORE_TOOLS = ["find_object", "get_last_seen", "create_watch_rule", "delete_watch_rule", "list_watch_rules",
              "capture_snapshot", "get_scene_changes", "register_object"]
MINIMAL_TOOLS = ["find_object", "create_watch_rule", "delete_watch_rule", "capture_snapshot", "register_object"]

EXECUTE_AT = 0.5        # act at/above this calibrated confidence
CONFIRM_AT = 0.1        # between CONFIRM_AT and EXECUTE_AT: show the call and ask


def needle_schema(name: str) -> dict:
    """Hand-written, minimal schemas: plain names and few arguments help a small model."""
    obj = {"type": "string", "description": "the object's name, e.g. wallet, keys, headphones"}
    S = {
        "find_object": ("Find where a registered object is or was last seen", {"object_name": obj}, ["object_name"]),
        "get_last_seen": ("Tell when a registered object was last seen", {"object_name": obj}, ["object_name"]),
        "create_watch_rule": ("Watch an object and alert the user if it disappears, moves or comes back",
                              {"object_name": obj,
                               "condition": {"type": "string", "enum": ["object_missing", "object_moved", "object_reappeared"],
                                             "description": "object_missing when it disappears or goes missing"},
                               "notify_discord": {"type": "boolean", "description": "true if the user wants a Discord message"}},
                              ["object_name"]),
        "delete_watch_rule": ("Stop watching an object", {"object_name": obj}, ["object_name"]),
        "list_watch_rules": ("List what ECHO is watching", {}, []),
        "capture_snapshot": ("Show the last picture of an object", {"object_name": obj}, []),
        "get_scene_changes": ("Report what changed on the desk recently", {"minutes": {"type": "integer", "description": "time window in minutes"}}, []),
        "register_object": ("Remember the object being shown to the camera under a name",
                            {"name": {"type": "string", "description": "name for the object, e.g. wallet"}}, ["name"]),
    }
    desc, props, req = S[name]
    return {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": req}}


def to_registry_args(name: str, args: dict) -> dict:
    """Map Needle's simplified arguments onto the registry's schema."""
    a = dict(args or {})
    if name == "create_watch_rule":
        chans = ["local", "voice"] + (["discord"] if a.pop("notify_discord", False) else [])
        a["channels"] = chans
        a.setdefault("condition", "object_missing")
    return a


class NeedleRouter:
    def __init__(self, tools: list[str] | None = None) -> None:
        self.tools = tools or CORE_TOOLS
        self.agent = None
        self._facts_key = None
        self.load_ms: float | None = None
        self.error: str | None = None
        self.calls = 0
        self._lock = threading.Lock()

    def _ensure(self, objects: list[str]) -> None:
        key = (tuple(self.tools), tuple(sorted(objects)))
        if self.agent is not None and key == self._facts_key:
            return
        config.offline_environment()
        import cactus
        t0 = time.perf_counter()
        facts = {"assistant": "ECHO, a desk camera assistant", "registered_objects": ", ".join(sorted(objects)) or "none"}
        if self.agent is not None:
            try:
                self.agent.close()
            except Exception:
                pass
        self.agent = cactus.Needle(tools=[needle_schema(n) for n in self.tools], system=json.dumps(facts),
                                   weights=None, stateless=True)
        self._facts_key = key
        self.load_ms = round((time.perf_counter() - t0) * 1000, 1)

    def route(self, text: str, objects: list[str]) -> dict:
        with self._lock:
            try:
                self._ensure(objects)
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                return {"ok": False, "error": self.error}
            t0 = time.perf_counter()
            r = self.agent.complete(text, max_new_tokens=160)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            self.calls += 1
        calls = r.get("function_calls") or []
        held = r.get("suppressed_calls") or []
        conf = r.get("confidence")
        decision = "refused"
        if calls and conf is not None and conf >= EXECUTE_AT:
            decision = "execute"
        elif calls or held:
            decision = "confirm" if (conf or 0) >= CONFIRM_AT or held else "refused"
        best = (calls or held or [None])[0]
        return {"ok": True, "ms": ms, "type": r.get("type"), "confidence": conf, "reasoning": r.get("reasoning"),
                "calls": calls, "suppressed": held, "validation": r.get("validation"), "decision": decision,
                "tool": best["name"] if best else None,
                "args": to_registry_args(best["name"], best.get("arguments") or {}) if best else None}

    def info(self) -> dict:
        return {"loaded": self.agent is not None, "tools": self.tools, "load_ms": self.load_ms, "calls": self.calls,
                "error": self.error, "execute_at": EXECUTE_AT, "confirm_at": CONFIRM_AT, "weights": "models/needle3.cact (35.3 MB)"}
