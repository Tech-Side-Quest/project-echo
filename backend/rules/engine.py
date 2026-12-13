"""Deterministic rule evaluation.

The agent proposes a rule, the schema validates it, this engine evaluates it,
and the notification layer delivers. Inputs are stored events (dicts from
memory/store.py); outputs are "fires" handed to a callback. Each decision is
persisted in rule_triggers with an outcome, so every alert (and every alert NOT
sent, and why) is auditable.

Guarantees:
  * one fire per rule per episode (UNIQUE(rule_id, episode) in SQLite, so this
    survives restarts) — an already-missing object never re-alerts on every
    evaluation; a new disappearance needs a confirmed reappearance first. A
    covered object reported "not visible" and later confirmed gone is one
    episode, so it alerts once;
  * cooldown and max-per-hour are enforced from persisted trigger history;
  * paused / expired / out-of-schedule rules record a suppressed outcome.
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime
from zoneinfo import ZoneInfo

from .. import config
from ..core import clock
from ..memory.store import MemoryStore
from .schema import Condition, Rule

log = logging.getLogger("echo.rules")
_TZ = ZoneInfo(config.DISPLAY_TZ)

# "no longer visible" covers a confirmed absence and a covered location (the user's choice: both alert)
NOT_VISIBLE_STATES = ("CONFIRMED_MISSING", "OCCLUSION_POSSIBLE", "MISSING_CANDIDATE")

EVENT_TO_CONDITION = {
    "object_missing": Condition.object_missing,
    "object_reappeared": Condition.object_reappeared,
    "object_moved": Condition.object_moved,
    "occlusion_prolonged": Condition.occlusion_prolonged,
    "zone_new_object": Condition.zone_new_object,
    "camera_unavailable": Condition.camera_failure,
    "person_returned": Condition.person_returned,
}


def in_schedule(rule: Rule, t: float) -> bool:
    sc = rule.schedule
    if sc is None:
        return True
    dt = datetime.fromtimestamp(t, _TZ)
    if sc.days is not None and dt.weekday() not in sc.days:
        return False
    if sc.start and sc.end:
        hm = dt.strftime("%H:%M")
        return sc.start <= hm < sc.end if sc.start <= sc.end else (hm >= sc.start or hm < sc.end)
    return True


class RuleEngine:
    def __init__(self, store: MemoryStore, on_fire=None) -> None:
        self.store = store
        self.on_fire = on_fire or (lambda rule, event, kind: None)
        self._pending: dict[tuple[str, str], dict] = {}   # (rule_id, episode) -> event waiting for min_absence_s
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ CRUD
    def create(self, rule: Rule) -> Rule:
        rule.created_at = rule.created_at or clock.now()
        saved = self.store.save_rule(rule.model_dump(mode="json"))
        self.store.audit(rule.created_by, "rule.create", {"rule_id": rule.id, "summary": rule.describe()})
        return Rule.model_validate(_clean(saved))

    def get(self, rid: str) -> Rule | None:
        d = self.store.get_rule(rid)
        return Rule.model_validate(_clean(d)) if d else None

    def list(self) -> list[Rule]:
        return [Rule.model_validate(_clean(d)) for d in self.store.list_rules()]

    def update(self, rid: str, actor: str, **changes) -> Rule | None:
        rule = self.get(rid)
        if rule is None:
            return None
        data = rule.model_dump(mode="json")
        data.update(changes)
        new = Rule.model_validate(_clean(data))       # re-validated: invalid edits are rejected
        self.store.save_rule(new.model_dump(mode="json"))
        self.store.audit(actor, "rule.update", {"rule_id": rid, "changes": {k: str(v) for k, v in changes.items()}})
        return self.get(rid)

    def pause(self, rid: str, seconds: float | None, actor: str) -> Rule | None:
        until = clock.now() + seconds if seconds else None
        return self.update(rid, actor, active=bool(seconds), paused_until=until) if seconds else self.update(rid, actor, active=False, paused_until=None)

    def resume(self, rid: str, actor: str) -> Rule | None:
        return self.update(rid, actor, active=True, paused_until=None)

    def delete(self, rid: str, actor: str) -> bool:
        ok = self.store.delete_rule(rid)
        if ok:
            self.store.audit(actor, "rule.delete", {"rule_id": rid})
        return ok

    # ------------------------------------------------------------------ evaluation
    def _gate(self, rule: Rule, t: float) -> str | None:
        """Why a matching rule must not fire now (None = may fire)."""
        if not rule.active:
            return "rule inactive"
        if rule.paused_until and t < rule.paused_until:
            return f"paused until {clock.local_short(rule.paused_until)}"
        if rule.expires_at and t >= rule.expires_at:
            return "rule expired"
        if not in_schedule(rule, t):
            return "outside the rule's schedule"
        if rule.last_triggered_at and t - rule.last_triggered_at < rule.cooldown_s:
            return f"cooldown ({int(rule.cooldown_s)} s)"
        if self.store.triggers_since(rule.id, t - 3600) >= rule.max_per_hour:
            return f"max {rule.max_per_hour} alerts per hour reached"
        return None

    def on_event(self, event: dict) -> list[dict]:
        """Evaluate every rule against one stored event. Returns the decisions taken."""
        kind = event.get("kind")
        cond = EVENT_TO_CONDITION.get(kind)
        low_conf = kind == "missing_candidate"
        if cond is None and not low_conf:
            return []
        decisions = []
        t = event["t"]
        for rule in self.list():
            if low_conf:
                if not (rule.condition == Condition.object_missing and rule.immediate_low_confidence):
                    continue
            elif rule.condition != cond:
                continue
            if rule.target_type == "object" and rule.target_id != event.get("object_id"):
                continue
            if rule.target_type == "zone" and rule.target_id != (event.get("details") or {}).get("zone_id"):
                continue
            episode = event.get("episode") or f"event-{event['id']}"
            if low_conf:
                episode = f"candidate-{event['id']}"
            if rule.condition == Condition.object_missing and rule.min_absence_s and not low_conf:
                first = (event.get("details") or {}).get("first_miss") or t
                if t - first < rule.min_absence_s:
                    with self._lock:
                        self._pending[(rule.id, episode)] = {"event": event, "due": first + rule.min_absence_s}
                    decisions.append({"rule_id": rule.id, "outcome": "waiting", "due": first + rule.min_absence_s})
                    continue
            decisions.append(self._decide(rule, event, episode, t, "low_confidence" if low_conf else "confirmed"))
        return decisions

    def _decide(self, rule: Rule, event: dict, episode: str, t: float, kind: str) -> dict:
        why_not = self._gate(rule, t)
        outcome = "fired" if why_not is None else "suppressed"
        if not self.store.record_trigger(rule.id, episode, t, event.get("id"), outcome if why_not is None else f"suppressed: {why_not}"):
            return {"rule_id": rule.id, "outcome": "duplicate", "episode": episode}
        if why_not is None:
            try:
                self.on_fire(rule, event, kind)
            except Exception:
                log.exception("rule fire handler failed")
            if rule.action:
                self.store.audit("rules", "rule.action.requested", {"rule_id": rule.id, "action": rule.action})
        return {"rule_id": rule.id, "outcome": outcome, "reason": why_not, "episode": episode}

    def tick(self, t: float, object_state) -> list[dict]:
        """Release events that were waiting for a rule's extra min_absence_s, if the object is still missing."""
        out = []
        with self._lock:
            due = [(k, v) for k, v in self._pending.items() if v["due"] <= t]
            for k, _ in due:
                del self._pending[k]
        for (rid, episode), item in due:
            rule = self.get(rid)
            ev = item["event"]
            if rule is None:
                continue
            if object_state(ev.get("object_id")) not in NOT_VISIBLE_STATES:
                self.store.record_trigger(rid, episode, t, ev.get("id"), "suppressed: object visible again before min_absence_s")
                out.append({"rule_id": rid, "outcome": "suppressed", "reason": "object visible again"})
                continue
            out.append(self._decide(rule, ev, episode, t, "confirmed"))
        return out


def _clean(d: dict) -> dict:
    """Drop storage-only keys the schema forbids."""
    allowed = set(Rule.model_fields)
    return {k: v for k, v in d.items() if k in allowed}
