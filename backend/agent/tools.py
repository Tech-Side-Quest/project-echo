"""Tool registry: the only way voice, dashboard, Discord or Needle can make ECHO act.

Every tool has a strict pydantic argument model (extra fields forbidden) and a
permission profile. ``execute`` validates arguments BEFORE running anything,
enforces the permission profile for the calling source, and returns a uniform
outcome that the orchestrator logs to SQLite (tool_calls).

There is no shell tool, no file tool and no code-execution tool. Automation is
limited to the allow-list in backend/automation.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


ObjName = Field(min_length=1, max_length=40, description="registered object name, e.g. wallet")


class RegisterObjectArgs(Args):
    name: str = Field(min_length=1, max_length=40, description="name to remember the object by, e.g. wallet")
    category: str | None = Field(None, max_length=40)


class NoArgs(Args):
    pass


class ObjectArgs(Args):
    object_name: str = ObjName


class HistoryArgs(Args):
    object_name: str = ObjName
    hours: float = Field(24.0, gt=0, le=24 * 30)


class ChangesArgs(Args):
    minutes: int = Field(60, ge=1, le=60 * 24 * 7)
    since: Literal["today"] | None = None


class WatchArgs(Args):
    object_name: str | None = Field(None, max_length=40)
    condition: Literal["object_missing", "object_reappeared", "object_moved", "occlusion_prolonged", "zone_new_object",
                       "person_returned", "camera_failure"] = "object_missing"
    channels: list[Literal["local", "voice", "discord"]] = Field(default_factory=lambda: ["local", "voice"], min_length=1, max_length=3)
    min_absence_s: float = Field(0.0, ge=0, le=86400)
    immediate_low_confidence: bool = False
    zone_name: str | None = Field(None, max_length=40)


class RuleRefArgs(Args):
    object_name: str | None = Field(None, max_length=40)
    rule_id: str | None = Field(None, max_length=64)


class PauseArgs(RuleRefArgs):
    minutes: float = Field(10.0, gt=0, le=24 * 60)


class EventsArgs(Args):
    limit: int = Field(10, ge=1, le=50)


class StatusArgs(Args):
    detail: bool = False


class SnapshotArgs(Args):
    object_name: str | None = Field(None, max_length=40)
    remote: bool = False


class NotifyArgs(Args):
    message: str = Field(min_length=1, max_length=300)
    channel: Literal["local", "discord"] = "local"


class SpeakArgs(Args):
    text: str = Field(min_length=1, max_length=400)


class PrivacyArgs(Args):
    enabled: bool = True


class AutomationArgs(Args):
    action: Literal["open_obsidian", "start_timer", "pause_music", "show_reminder"]
    minutes: float | None = Field(None, gt=0, le=240)
    text: str | None = Field(None, max_length=120)


class DeleteObjectArgs(Args):
    object_name: str = ObjName


@dataclass
class ToolSpec:
    name: str
    description: str
    args: type[Args]
    handler: Callable[[Args, "Ctx"], dict] | None = None
    remote: bool = False            # may be called from Discord
    confirm: bool = False           # consequential: needs an explicit confirmation step
    blocked_in_privacy: bool = False
    needs_camera: bool = False


@dataclass
class Ctx:
    source: str                     # voice | text | dashboard | discord | needle-eval
    user_ref: str | None = None
    confirmed: bool = False
    transcript: str | None = None


@dataclass
class Outcome:
    ok: bool
    tool: str
    args: dict = field(default_factory=dict)
    result: Any = None
    error: str | None = None
    duration_ms: float = 0.0
    needs_confirmation: str | None = None    # token, when the call waits for a confirmation


SPECS: list[ToolSpec] = [
    ToolSpec("register_object", "Remember the object the user is showing to the camera under a name.", RegisterObjectArgs,
             needs_camera=True, blocked_in_privacy=True),
    ToolSpec("list_registered_objects", "List the objects ECHO remembers.", NoArgs, remote=True),
    ToolSpec("find_object", "Where is a registered object now, or where was it last confirmed.", ObjectArgs, remote=True),
    ToolSpec("get_last_seen", "When and where a registered object was last seen by the camera.", ObjectArgs, remote=True),
    ToolSpec("get_current_scene", "What the camera sees on the desk right now.", NoArgs, remote=True, blocked_in_privacy=True),
    ToolSpec("get_object_history", "Sightings and state changes of a registered object.", HistoryArgs, remote=True),
    ToolSpec("get_scene_changes", "What changed on the desk recently (disappeared, moved, reappeared).", ChangesArgs, remote=True),
    ToolSpec("create_watch_rule", "Watch an object and notify the user when it disappears, moves or reappears.", WatchArgs, remote=True),
    ToolSpec("pause_watch_rule", "Pause a monitoring rule for some minutes.", PauseArgs, remote=True),
    ToolSpec("resume_watch_rule", "Resume a paused monitoring rule.", RuleRefArgs, remote=True),
    ToolSpec("delete_watch_rule", "Stop watching an object (delete its monitoring rules).", RuleRefArgs, remote=True),
    ToolSpec("list_watch_rules", "List the active monitoring rules.", NoArgs, remote=True),
    ToolSpec("get_recent_events", "Recent events: disappearances, reappearances, moves, camera problems.", EventsArgs, remote=True),
    ToolSpec("get_system_status", "Camera, models, monitoring and connection status.", StatusArgs, remote=True),
    ToolSpec("capture_snapshot", "The last confirmed picture of an object, or a picture of the desk now.", SnapshotArgs, remote=True,
             blocked_in_privacy=True),
    ToolSpec("send_notification", "Send the user a notification.", NotifyArgs, confirm=False),
    ToolSpec("speak_response", "Say something out loud.", SpeakArgs),
    ToolSpec("enable_privacy_mode", "Turn privacy mode on (camera and microphone paused) or off.", PrivacyArgs, remote=True),
    ToolSpec("run_automation", "Run an allow-listed local action (open Obsidian, timer, reminder, pause music).", AutomationArgs),
    ToolSpec("delete_object_memory", "Forget an object and delete all its stored observations and pictures.", DeleteObjectArgs, confirm=True),
]


class ToolRegistry:
    def __init__(self, privacy_on: Callable[[], bool] = lambda: False) -> None:
        self.specs: dict[str, ToolSpec] = {s.name: ToolSpec(**s.__dict__) for s in SPECS}
        self.privacy_on = privacy_on
        self._pending: dict[str, tuple[float, str, dict, Ctx]] = {}

    def bind(self, name: str, handler: Callable[[Args, Ctx], dict]) -> None:
        self.specs[name].handler = handler

    def names(self) -> list[str]:
        return list(self.specs)

    def schema(self, name: str) -> dict:
        s = self.specs[name]
        params = s.args.model_json_schema()
        params.pop("title", None)
        for p in params.get("properties", {}).values():
            p.pop("title", None)
        return {"name": s.name, "description": s.description, "parameters": params}

    def validate(self, name: str, raw: dict | None) -> tuple[Args | None, str | None]:
        spec = self.specs.get(name)
        if spec is None:
            return None, f"unknown tool: {name}"
        try:
            return spec.args.model_validate(raw or {}), None
        except ValidationError as exc:
            return None, "; ".join(f"{'.'.join(map(str, e['loc'])) or 'arguments'}: {e['msg']}" for e in exc.errors())

    def execute(self, name: str, raw: dict | None, ctx: Ctx) -> Outcome:
        t0 = time.perf_counter()
        spec = self.specs.get(name)
        if spec is None:
            return Outcome(False, name, raw or {}, error=f"unknown tool: {name}")
        args, err = self.validate(name, raw)
        if err:
            return Outcome(False, name, raw or {}, error=f"invalid arguments: {err}")
        if ctx.source == "discord" and not spec.remote:
            return Outcome(False, name, args.model_dump(), error=f"{name} is not allowed remotely")
        if spec.blocked_in_privacy and self.privacy_on() and not (name == "capture_snapshot" and getattr(args, "object_name", None)):
            return Outcome(False, name, args.model_dump(), error="privacy mode is on: camera features are paused")
        if spec.confirm and not ctx.confirmed:
            token = uuid.uuid4().hex[:10]
            self._pending[token] = (time.time(), name, args.model_dump(), ctx)
            return Outcome(False, name, args.model_dump(), needs_confirmation=token,
                           error="this action needs confirmation", duration_ms=round((time.perf_counter() - t0) * 1000, 2))
        if spec.handler is None:
            return Outcome(False, name, args.model_dump(), error=f"{name} is not available")
        try:
            result = spec.handler(args, ctx)
            ok = not (isinstance(result, dict) and result.get("error"))
            return Outcome(ok, name, args.model_dump(), result=result, error=result.get("error") if isinstance(result, dict) else None,
                           duration_ms=round((time.perf_counter() - t0) * 1000, 2))
        except Exception as exc:
            return Outcome(False, name, args.model_dump(), error=f"{type(exc).__name__}: {exc}",
                           duration_ms=round((time.perf_counter() - t0) * 1000, 2))

    def confirm(self, token: str, source: str) -> Outcome:
        item = self._pending.pop(token, None)
        if item is None or time.time() - item[0] > 120:
            return Outcome(False, "confirm", error="confirmation expired or unknown")
        _, name, args, ctx = item
        if source == "discord" and ctx.source != "discord":
            return Outcome(False, name, args, error="confirmations from another interface are not accepted")
        ctx.confirmed = True
        return self.execute(name, args, ctx)
