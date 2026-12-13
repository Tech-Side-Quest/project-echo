"""Typed monitoring-rule schema.

A rule is data, never code: conditions are a closed enum evaluated by
deterministic Python in rules/engine.py. Nothing here is ever passed to eval().
Unknown fields are rejected (extra="forbid"), so an agent or a remote message
cannot smuggle extra behaviour into a rule.
"""
from __future__ import annotations

import re
import uuid
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Condition(str, Enum):
    object_missing = "object_missing"            # object confirmed no longer visible
    object_reappeared = "object_reappeared"      # confirmed visible again after a confirmed absence
    object_moved = "object_moved"                # confirmed at a new location / zone
    occlusion_prolonged = "occlusion_prolonged"  # last location covered for a long time
    zone_new_object = "zone_new_object"          # a new stationary object appears in a named zone
    camera_failure = "camera_failure"            # the camera stopped delivering frames
    person_returned = "person_returned"          # a person is seen at the desk after an absence


OBJECT_CONDITIONS = {Condition.object_missing, Condition.object_reappeared, Condition.object_moved, Condition.occlusion_prolonged}
ZONE_CONDITIONS = {Condition.zone_new_object}
SYSTEM_CONDITIONS = {Condition.camera_failure, Condition.person_returned}


class Channel(str, Enum):
    local = "local"      # macOS desktop notification
    voice = "voice"      # spoken by ECHO
    discord = "discord"  # private Discord channel (needs internet + configured bot)


class Schedule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    days: list[int] | None = Field(None, description="0 = Monday ... 6 = Sunday; None = every day")
    start: str | None = Field(None, description="HH:MM in the display time zone")
    end: str | None = Field(None, description="HH:MM in the display time zone")

    @field_validator("start", "end")
    @classmethod
    def _hhmm(cls, v):
        if v is not None and not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", v):
            raise ValueError("time must be HH:MM (24 h)")
        return v

    @field_validator("days")
    @classmethod
    def _days(cls, v):
        if v is not None and (not v or any(d not in range(7) for d in v)):
            raise ValueError("days must be integers 0..6")
        return sorted(set(v)) if v else v


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=False)

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str = Field(min_length=1, max_length=80)
    target_type: Literal["object", "zone", "system"]
    target_id: str | None = None
    target_name: str | None = Field(None, max_length=80)
    condition: Condition
    min_absence_s: float = Field(0.0, ge=0, le=86400, description="extra persistence on top of the state machine's confirmation")
    immediate_low_confidence: bool = Field(False, description="also alert at MISSING_CANDIDATE, clearly marked unconfirmed")
    channels: list[Channel] = Field(default_factory=lambda: [Channel.local, Channel.voice])
    cooldown_s: float = Field(60.0, ge=0, le=86400)
    max_per_hour: int = Field(6, ge=1, le=60)
    schedule: Schedule | None = None
    expires_at: float | None = None
    action: str | None = Field(None, max_length=40, description="id of an allow-listed automation action")
    include_evidence: bool = False
    active: bool = True
    paused_until: float | None = None
    created_by: str = Field("dashboard", max_length=20)
    created_at: float | None = None
    last_triggered_at: float | None = None
    updated_at: float | None = None

    @field_validator("channels")
    @classmethod
    def _channels(cls, v):
        if not v:
            raise ValueError("at least one notification channel is required")
        return list(dict.fromkeys(v))

    @model_validator(mode="after")
    def _target_matches_condition(self):
        if self.condition in OBJECT_CONDITIONS and (self.target_type != "object" or not self.target_id):
            raise ValueError(f"{self.condition.value} needs an object target")
        if self.condition in ZONE_CONDITIONS and (self.target_type != "zone" or not self.target_id):
            raise ValueError(f"{self.condition.value} needs a zone target")
        if self.condition in SYSTEM_CONDITIONS and self.target_type != "system":
            raise ValueError(f"{self.condition.value} is a system rule")
        return self

    def describe(self) -> str:
        what = {
            Condition.object_missing: f"{self.target_name or 'object'} is no longer visible",
            Condition.object_reappeared: f"{self.target_name or 'object'} is visible again",
            Condition.object_moved: f"{self.target_name or 'object'} moves from its usual location",
            Condition.occlusion_prolonged: f"{self.target_name or 'object'} stays covered",
            Condition.zone_new_object: f"a new object appears in {self.target_name or 'the zone'}",
            Condition.camera_failure: "the camera stops working",
            Condition.person_returned: "someone returns to the desk",
        }[self.condition]
        extra = f" for {int(self.min_absence_s)} s" if self.min_absence_s else ""
        via = ", ".join(c.value for c in self.channels)
        return f"When {what}{extra}, notify via {via}"

    def public(self) -> dict:
        d = self.model_dump(mode="json")
        d["summary"] = self.describe()
        return d
