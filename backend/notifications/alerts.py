"""Turns a fired rule into outbox items, one per channel.

Facts come from stored rows only (event, transitions, observations). The
personality layer adds a title and an optional flavour line; it never changes
the facts. Every item has a dedupe key ``rule:episode:channel``, so one
disappearance produces at most one alert per channel even across restarts.

Policy decided here, at enqueue time, and recorded on the item:
  * voice muted / voice alerts off  -> stored as suppressed (with the reason)
  * desktop notifications off       -> suppressed
  * Discord not configured          -> suppressed ("not configured")
  * Discord configured but offline  -> stays pending; the outbox delivers it when
    the bot reconnects (unless it expired or became stale meanwhile)
"""
from __future__ import annotations

import logging

from ..config import Settings
from ..core import clock
from ..memory.store import MemoryStore
from ..rules.schema import Rule
from . import personality

log = logging.getLogger("echo.alerts")


def _fmt_duration(s: float | None) -> str | None:
    if s is None:
        return None
    s = max(0.0, s)
    if s < 90:
        return f"{s:.0f} s"
    if s < 5400:
        return f"{s / 60:.0f} min"
    return f"{s / 3600:.1f} h"


class AlertService:
    def __init__(self, settings: Settings, store: MemoryStore, outbox, discord_configured=lambda: False,
                 object_state=lambda oid: None) -> None:
        self.settings = settings
        self.store = store
        self.outbox = outbox
        self.discord_configured = discord_configured
        self.object_state = object_state

    # ------------------------------------------------------------------ facts
    def facts(self, event: dict, rule: Rule | None) -> dict:
        d = event.get("details") or {}
        oid = event.get("object_id")
        obj = self.store.get_object(oid) if oid else None
        f = {"name": obj["name"] if obj else None, "zone": d.get("zone"), "near": d.get("near"),
             "rule": rule.describe() if rule else None, "event_id": event.get("id"), "kind": event.get("kind")}
        k = event.get("kind")
        if k in ("object_missing", "missing_candidate"):
            last = self.store.last_found(oid, before=event["t"]) if oid else None
            if last:
                f["last_seen"] = clock.local(last["t"])
                f["last_seen_t"] = last["t"]
                f["last_seen_clock"] = clock.clock_12h(last["t"])
            if d.get("first_miss"):
                f["first_absent"] = clock.local(d["first_miss"])
            f["confirmed"] = clock.local(event["t"]) if k == "object_missing" else None
            # why it is not visible, as the state machine recorded it (no guessing): covered / location empty / no match
            f["cause"] = d.get("cause")
            f["removal_evidence"] = bool(d.get("removal_evidence"))
            f["already_reported"] = bool(d.get("already_reported"))
        elif k == "object_reappeared":
            f["confirmed"] = clock.local(event["t"])
            for m in self.store.events(kind="object_missing", oid=oid, limit=20) if oid else []:
                if m.get("episode") == event.get("episode"):
                    lf = (m.get("details") or {}).get("last_found")
                    f["absent_for"] = _fmt_duration(event["t"] - lf) if lf else None
                    break
        elif k == "object_moved":
            f["confirmed"] = clock.local(event["t"])
            f["from_zone"] = d.get("from_zone")
        elif k in ("camera_unavailable", "camera_restored"):
            f["camera"] = d.get("camera")
            f["confirmed"] = clock.local(event["t"])
        elif k == "zone_new_object":
            f["zone"] = d.get("zone")
            f["label"] = d.get("label")
            f["confirmed"] = clock.local(event["t"])
        elif k == "person_returned":
            f["away"] = _fmt_duration(d.get("away_s"))
            f["confirmed"] = clock.local(event["t"])
        elif k == "occlusion_prolonged":
            f["confirmed"] = clock.local(d.get("occluded_since") or event["t"])
            f["occluder"] = d.get("occluder")
        return f

    # ------------------------------------------------------------------ fire
    def on_fire(self, rule: Rule, event: dict, kind: str) -> list[dict]:
        """Called by the rule engine after it recorded a 'fired' decision."""
        ek = event["kind"]
        render_kind = "missing_unconfirmed" if kind == "low_confidence" else ek
        facts = self.facts(event, rule)
        v = self.settings.voice
        msg = personality.render(render_kind, v.personality, facts, seed=str(event.get("id")),
                                 speak_last_seen=bool(getattr(v, "speak_last_seen", False)))
        episode = event.get("episode") or f"event-{event['id']}"
        if kind == "low_confidence":
            episode = f"candidate-{event['id']}"
        evidence = []
        if rule.include_evidence:
            for sid in (event.get("before_snapshot_id"), event.get("after_snapshot_id")):
                snap = self.store.get_snapshot(sid) if sid else None
                if snap and (snap.get("crop_path") or snap.get("path")):
                    evidence.append(snap.get("crop_path") or snap["path"])
        payload = {"kind": render_kind, "flavour": msg["flavour"], "spoken": msg["spoken"], "display": msg["text"], "facts": facts, "personality":
                   self.settings.voice.personality, "evidence": evidence, "confidence": "unconfirmed" if kind == "low_confidence" else "confirmed"}
        n = self.settings.notifications
        out = []
        for ch in [c.value for c in rule.channels]:
            reason = None
            if ch == "voice" and (self.settings.voice.muted or not n.voice_alerts):
                reason = "voice muted" if self.settings.voice.muted else "voice alerts disabled in settings"
            elif ch == "local" and not n.local_desktop:
                reason = "desktop notifications disabled in settings"
            elif ch == "discord" and not n.discord_alerts:
                reason = "Discord alerts disabled in settings"
            elif ch == "discord" and not self.discord_configured():
                reason = "Discord not configured (see docs/DISCORD_SETUP.md)"
            item = self.outbox.enqueue(channel=ch, dedupe_key=f"{rule.id}:{episode}:{ch}", title=msg["title"], body=msg["facts_text"],
                                       payload=payload, event_id=event.get("id"), rule_id=rule.id, object_id=event.get("object_id"),
                                       episode=episode, suppressed_reason=reason)
            if item:
                out.append(item)
        return out

    # ------------------------------------------------------------------ staleness
    def is_stale(self, item: dict) -> str | None:
        """An undelivered alert that no longer describes reality is expired, not replayed."""
        kind = (item.get("payload") or {}).get("kind")
        oid = item.get("object_id")
        if not oid:
            return None
        state = self.object_state(oid)
        if state is None and self.store.get_object(oid) is None:
            return "object was deleted"
        if kind in ("object_missing", "missing_unconfirmed") and state in ("PRESENT", "REAPPEARED", "MOVED"):
            return f"object is visible again ({state}); stale missing alert not sent"
        return None
