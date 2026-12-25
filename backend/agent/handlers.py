"""Tool implementations. Every answer is built from stored rows or the latest
observation; nothing is generated. Each handler returns a dict with a short
factual ``reply`` (what ECHO says / posts) plus the structured data behind it.
"""
from __future__ import annotations

import logging
import time
import uuid

from ..core import clock
from ..notifications import personality
from ..rules.schema import Channel, Condition, Rule
from .tools import Ctx

log = logging.getLogger("echo.handlers")

STATE_WORDS = {
    "PRESENT": "on the desk", "MOVED": "on the desk (just moved)", "REAPPEARED": "visible again",
    "OCCLUSION_POSSIBLE": "probably covered by something (its last location is blocked)",
    "MISSING_CANDIDATE": "not matched in the last few observations (verifying, not confirmed missing)",
    "CONFIRMED_MISSING": "no longer visible to the camera", "CAMERA_UNAVAILABLE": "unknown: the camera is unavailable",
    "UNKNOWN": "not yet re-checked since ECHO started", "ENROLLED": "registered but not yet seen on the desk",
}


def _ago(t: float | None) -> str:
    if t is None:
        return "never"
    return "just now" if clock.now() - t < 5 else f"{clock.ago(t)} ago"


class Handlers:
    def __init__(self, app) -> None:
        self.app = app          # the EchoApp service container (settings, store, monitor, rules, tts, ...)

    # ------------------------------------------------------------------ helpers
    @property
    def store(self):
        return self.app.store

    @property
    def p(self) -> str:
        return self.app.settings.voice.personality

    def _obj(self, name: str | None):
        if not name:
            return None
        return self.store.resolve_object(name)

    def _not_registered(self, name: str) -> dict:
        return {"error": f"no registered object called {name!r}", "reply": personality.reply("not_registered", self.p, name=name),
                "registered": [o["name"] for o in self.store.list_objects()]}

    def _where(self, obj: dict, view: dict | None) -> str:
        box = (view or {}).get("anchor") or obj.get("last_box")
        zone = (view or {}).get("zone") or obj.get("last_zone")
        near = ((view or {}).get("near") or [{}])[0].get("label") if (view or {}).get("near") else None
        parts = []
        if zone:
            parts.append(f"in {zone}")
        elif box:
            parts.append(self.app.monitor.coarse_position(box))
        if near:
            parts.append(f"near the {near}")
        return " ".join(parts) or "on the desk"

    # ------------------------------------------------------------------ objects
    def register_object(self, a, ctx: Ctx) -> dict:
        if self._obj(a.name) and self._obj(a.name)["name"].lower() == a.name.lower():
            return {"error": f"{a.name} is already registered", "reply": f"{a.name} pehle se registered hai." if self.p == "hinglish"
                    else f"{a.name} is already registered."}
        mon = self.app.monitor
        if self.app.camera is None or not self.app.camera.healthy():
            return {"error": "camera not available", "reply": "Camera available nahi hai, enroll nahi kar sakta." if self.p == "hinglish"
                    else "The camera is not available, so I can't enroll anything right now."}
        proposal = mon.propose_enrollment(a.name.strip().lower(), ctx.source)
        if proposal.get("error"):
            return {"error": proposal["error"], "reply": proposal["error"]}
        n = len(proposal["candidates"])
        reply = personality.reply("enroll_prompt", self.p, name=a.name)
        if n == 0:
            reply = ("Mujhe koi object clearly nahi dikh raha. Dashboard pe box draw kar do." if self.p == "hinglish"
                     else "I can't see a clear object. Draw a box around it on the dashboard.")
        return {"pending_enrollment": proposal["id"], "candidates": n, "proposal": proposal, "reply": reply}

    def list_registered_objects(self, a, ctx: Ctx) -> dict:
        objs = self.store.list_objects()
        out = [{"name": o["name"], "state": self.app.monitor.object_state(o["id"]) or o["state"],
                "last_seen": clock.local(o["last_seen_at"]) if o.get("last_seen_at") else None, "references": len(o["references"])}
               for o in objs]
        reply = ("No objects registered yet." if not out else
                 "I remember: " + ", ".join(f"{o['name']} ({STATE_WORDS.get(o['state'], o['state']).split(' (')[0]})" for o in out) + ".")
        return {"objects": out, "reply": reply}

    def find_object(self, a, ctx: Ctx) -> dict:
        obj = self._obj(a.object_name)
        if not obj:
            return self._not_registered(a.object_name)
        view = self.app.monitor.object_view(obj["id"]) or {}
        state = view.get("state") or obj["state"]
        last = self.store.last_found(obj["id"])
        when = f"{clock.local_short(last['t'])} ({_ago(last['t'])})" if last else None
        name = obj["name"]
        if state in ("PRESENT", "MOVED", "REAPPEARED"):
            reply = f"Your {name} is {self._where(obj, view)}" + (f". Last confirmed {_ago(view.get('last_found_t'))}." if view.get("last_found_t") else ".")
        elif state == "CONFIRMED_MISSING":
            reply = f"Your {name} is no longer visible to the camera." + (f" Last confirmed {self._where(obj, view)} at {when}." if when else "")
        elif state in ("UNKNOWN", "CAMERA_UNAVAILABLE", "ENROLLED"):
            reply = f"I can't confirm where your {name} is right now ({STATE_WORDS[state]})." + (f" Last confirmed {self._where(obj, view)} at {when}." if when else "")
        else:
            reply = f"Your {name} is {STATE_WORDS.get(state, state)}." + (f" Last confirmed {self._where(obj, view)} at {when}." if when else "")
        return {"object": name, "state": state, "reason": view.get("reason"), "location": self._where(obj, view),
                "box": view.get("anchor") or obj.get("last_box"), "zone": view.get("zone") or obj.get("last_zone"),
                "last_confirmed": last and {"t": last["t"], "local": clock.local(last["t"]), "observation_id": last["id"],
                                            "match_score": last["match_score"], "method": last["method"]},
                "source": "live state machine + observations table", "reply": reply}

    def get_last_seen(self, a, ctx: Ctx) -> dict:
        obj = self._obj(a.object_name)
        if not obj:
            return self._not_registered(a.object_name)
        last = self.store.last_found(obj["id"])
        if not last:
            return {"object": obj["name"], "last_seen": None, "reply": f"I have never confirmed seeing your {obj['name']} on the desk."}
        if last.get("zone"):
            where = f"in {last['zone']}"
        elif last.get("box"):
            where = self.app.monitor.coarse_position(last["box"])
        else:
            where = "on the desk"
        near = (last.get("nearby") or [{}])[0].get("label") if last.get("nearby") else None
        state = self.app.monitor.object_state(obj["id"]) or obj["state"]
        now_part = " It is still visible." if state in ("PRESENT", "MOVED", "REAPPEARED") else ""
        reply = (f"Your {obj['name']} was last seen at {clock.local_short(last['t'])} ({_ago(last['t'])}), "
                 f"{where}" + (f", near the {near}" if near else "") + "." + now_part)
        return {"object": obj["name"], "last_seen": clock.local(last["t"]), "t": last["t"], "box": last["box"], "zone": last.get("zone"),
                "near": near, "observation_id": last["id"], "state_now": state, "match_score": last["match_score"],
                "snapshot_id": last.get("snapshot_id"), "reply": reply}

    def get_current_scene(self, a, ctx: Ctx) -> dict:
        r = self.app.monitor.last_result
        if not r:
            return {"error": "no observation yet", "reply": "I haven't processed a frame yet."}
        age = clock.now() - r["t"]
        labels = {}
        for d in r["detections"]:
            if d["label"] in ("table", "desk", "wall", "floor"):
                continue
            labels[d["label"]] = labels.get(d["label"], 0) + 1
        objs = [{"name": o["name"], "state": o["state"]} for o in r["objects"]]
        seen = ", ".join(f"{n} {k}" if n > 1 else k for k, n in sorted(labels.items(), key=lambda x: -x[1])[:10]) or "nothing I can name"
        mine = "; ".join(f"your {o['name']}: {STATE_WORDS.get(o['state'], o['state']).split(' (')[0]}" for o in objs)
        reply = f"Mirage sees: {seen}." + (f" {mine.capitalize()}." if mine else "") + (f" (observation {age:.0f} s old)" if age > 5 else "")
        return {"labels": labels, "detections": len(r["detections"]), "registered": objs, "observation_age_s": round(age, 1),
                "scene_quality": r["scene_quality"], "reply": reply}

    def get_object_history(self, a, ctx: Ctx) -> dict:
        obj = self._obj(a.object_name)
        if not obj:
            return self._not_registered(a.object_name)
        since = clock.now() - a.hours * 3600
        trs = self.store.transitions(obj["id"], since=since, limit=50)
        evs = self.store.events(since=since, oid=obj["id"], limit=50)
        n_obs = self.store.observation_count(obj["id"])
        items = [{"t": e["t"], "local": clock.local_short(e["t"]), "kind": e["kind"], "summary": e["summary"]} for e in evs]
        if not items:
            reply = f"No recorded changes for your {obj['name']} in the last {a.hours:g} h."
        else:
            reply = f"{obj['name'].capitalize()} in the last {a.hours:g} h: " + "; ".join(f"{i['local']} {i['kind'].replace('object_', '').replace('_', ' ')}"
                                                                                       for i in reversed(items[:6])) + "."
        return {"object": obj["name"], "events": items, "transitions": [{"t": t["t"], "from": t["from_state"], "to": t["to_state"],
                                                                          "reason": t["reason"]} for t in trs],
                "observations_stored": n_obs, "reply": reply}

    def get_scene_changes(self, a, ctx: Ctx) -> dict:
        since = clock.start_of_local_day() if a.since == "today" else clock.now() - a.minutes * 60
        kinds = ("object_missing", "object_reappeared", "object_moved", "occlusion_prolonged", "zone_new_object", "camera_unavailable",
                 "camera_restored", "object_established", "person_returned")
        evs = [e for e in self.store.events(since=since, limit=100) if e["kind"] in kinds]
        names = {o["id"]: o["name"] for o in self.store.list_objects()}
        items = [{"t": e["t"], "local": clock.local_short(e["t"]), "kind": e["kind"], "object": names.get(e.get("object_id")),
                  "summary": e["summary"]} for e in evs]
        span = "today" if a.since == "today" else f"in the last {a.minutes} min"
        if not items:
            reply = f"No changes recorded {span}."
        else:
            reply = f"{len(items)} change{'s' if len(items) != 1 else ''} {span}: " + "; ".join(f"{i['local']} {i['summary']}" for i in reversed(items[:5])) + "."
        return {"since": since, "changes": items, "reply": reply}

    # ------------------------------------------------------------------ rules
    def _find_rules(self, object_name: str | None, rule_id: str | None) -> tuple[list[Rule], str | None]:
        rules = self.app.rules.list()
        if rule_id:
            r = [x for x in rules if x.id == rule_id or x.id.startswith(rule_id)]
            return r, None if r else f"no rule {rule_id}"
        if object_name:
            obj = self._obj(object_name)
            if not obj:
                return [], f"no registered object called {object_name!r}"
            r = [x for x in rules if x.target_id == obj["id"]]
            return r, None if r else f"no rules for {obj['name']}"
        # No object named: ask, even when only one rule exists. Guessing here turned an incomplete "stop watching"
        # into deleting the built-in camera-failure rule (issue #2: incomplete commands never act).
        return [], "which rule? say the object name" if rules else "there are no rules"

    def create_watch_rule(self, a, ctx: Ctx) -> dict:
        cond = Condition(a.condition)
        chans = [Channel(c) for c in a.channels]
        if cond == Condition.zone_new_object:
            prof = self.app.monitor.profile or {}
            zones = [z for z in prof.get("zones", []) if z["kind"] == "zone"]
            z = next((z for z in zones if a.zone_name and a.zone_name.lower() in z["name"].lower()), None) or (zones[0] if len(zones) == 1 and not a.zone_name else None)
            if not z:
                return {"error": "zone not found", "reply": "Which zone? Define zones in calibration first." if not zones else
                        f"I know these zones: {', '.join(x['name'] for x in zones)}."}
            target = ("zone", z["id"], z["name"])
        elif cond in (Condition.camera_failure, Condition.person_returned):
            target = ("system", None, "desk" if cond == Condition.person_returned else "camera")
        else:
            obj = self._obj(a.object_name)
            if not obj:
                return self._not_registered(a.object_name or "that")
            target = ("object", obj["id"], obj["name"])
        existing = [r for r in self.app.rules.list() if r.condition == cond and r.target_id == target[1] and r.target_type == target[0]]
        actor = ctx.source if ctx.source in ("voice", "discord", "dashboard", "text") else "agent"
        if existing:
            r = existing[0]
            merged = list(dict.fromkeys([*r.channels, *chans]))
            rule = self.app.rules.update(r.id, actor, channels=[c.value for c in merged], active=True, paused_until=None,
                                         min_absence_s=a.min_absence_s or r.min_absence_s,
                                         immediate_low_confidence=a.immediate_low_confidence or r.immediate_low_confidence)
            created = False
        else:
            rule = self.app.rules.create(Rule(name=f"{target[2]}: {cond.value.replace('_', ' ')}", target_type=target[0], target_id=target[1],
                                              target_name=target[2], condition=cond, channels=chans, min_absence_s=a.min_absence_s,
                                              immediate_low_confidence=a.immediate_low_confidence, created_by=actor))
            created = True
        via = ", ".join("Discord" if c.value == "discord" else ("voice" if c.value == "voice" else "desktop") for c in rule.channels)
        reply = personality.reply("watch_created", self.p, name=target[2], via=via) if cond == Condition.object_missing else \
            f"Okay. Rule: {rule.describe()}."
        warn = None
        if Channel.discord in rule.channels and not self.app.discord_cfg.configured:
            warn = "Discord is not configured yet, so Discord alerts will be recorded as not sent. See docs/DISCORD_SETUP.md."
        elif Channel.discord in rule.channels and not self.app.discord.available()[0]:
            warn = f"Discord is {self.app.discord.status} right now; alerts wait in the outbox until it reconnects."
        if warn:
            reply += " " + warn
        self.app.bus.publish("rules", None)
        return {"rule": rule.public(), "created": created, "warning": warn, "reply": reply}

    def pause_watch_rule(self, a, ctx: Ctx) -> dict:
        rules, err = self._find_rules(a.object_name, a.rule_id)
        if err:
            return {"error": err, "reply": err.capitalize() + "."}
        out = [self.app.rules.pause(r.id, a.minutes * 60, ctx.source).public() for r in rules]
        self.app.bus.publish("rules", None)
        return {"rules": out, "reply": f"Paused {len(out)} rule{'s' if len(out) != 1 else ''} for {a.minutes:g} min."}

    def resume_watch_rule(self, a, ctx: Ctx) -> dict:
        rules, err = self._find_rules(a.object_name, a.rule_id)
        if err:
            return {"error": err, "reply": err.capitalize() + "."}
        out = [self.app.rules.resume(r.id, ctx.source).public() for r in rules]
        self.app.bus.publish("rules", None)
        return {"rules": out, "reply": f"Resumed {len(out)} rule{'s' if len(out) != 1 else ''}."}

    def delete_watch_rule(self, a, ctx: Ctx) -> dict:
        rules, err = self._find_rules(a.object_name, a.rule_id)
        if err:
            return {"error": err, "reply": err.capitalize() + "."}
        for r in rules:
            self.app.rules.delete(r.id, ctx.source)
        self.app.bus.publish("rules", None)
        name = rules[0].target_name if rules else ""
        return {"deleted": [r.id for r in rules], "reply": f"Stopped watching {name}." if name else f"Deleted {len(rules)} rule(s)."}

    def list_watch_rules(self, a, ctx: Ctx) -> dict:
        rules = [r.public() for r in self.app.rules.list()]
        now = clock.now()
        live = [r for r in rules if r["active"] and not (r.get("paused_until") and r["paused_until"] > now)]
        reply = "No monitoring rules." if not rules else "; ".join(
            r["summary"] + ("" if r in live else " (paused)") for r in rules[:6]) + "."
        return {"rules": rules, "active": len(live), "reply": reply}

    # ------------------------------------------------------------------ events / status
    def get_recent_events(self, a, ctx: Ctx) -> dict:
        evs = [e for e in self.store.events(limit=a.limit * 3) if e["kind"] not in ("missing_candidate", "occlusion_possible")][:a.limit]
        items = [{"id": e["id"], "t": e["t"], "local": clock.local_short(e["t"]), "kind": e["kind"], "summary": e["summary"],
                  "severity": e["severity"]} for e in evs]
        reply = "No events yet." if not items else "; ".join(f"{i['local']} {i['summary']}" for i in items[:5]) + "."
        return {"events": items, "reply": reply}

    def get_system_status(self, a, ctx: Ctx) -> dict:
        st = self.app.status()
        cam = st["camera"]
        mon = st["monitoring"]
        objs = st["objects"]
        parts = [f"Camera {cam.get('status')}" + (f" ({cam.get('source')})" if cam.get("source") else ""),
                 f"monitoring {'paused: ' + mon['paused_reason'] if mon.get('paused_reason') else 'active'}",
                 f"{len(objs)} object{'s' if len(objs) != 1 else ''} registered", f"{st['rules']['active']} active rule(s)",
                 f"Discord {st['discord']['status']}"]
        if st["metrics"].get("mirage_ms"):
            parts.append(f"Mirage {st['metrics']['mirage_ms']:.0f} ms per observation")
        return {"status": st if a.detail else {k: st[k] for k in ("camera", "monitoring", "discord", "privacy", "models")},
                "reply": ", ".join(parts) + "."}

    # ------------------------------------------------------------------ snapshots
    def capture_snapshot(self, a, ctx: Ctx) -> dict:
        pv = self.app.settings.privacy
        remote = ctx.source == "discord" or a.remote
        if remote and not pv.remote_snapshots:
            return {"error": "remote snapshots are disabled", "reply": "Remote snapshots are off. Enable them in ECHO's privacy settings "
                    "on this Mac if you want pictures over Discord."}
        if a.object_name:
            obj = self._obj(a.object_name)
            if not obj:
                return self._not_registered(a.object_name)
            snap = self.store.latest_snapshot(obj["id"])
            if not snap:
                return {"error": "no stored picture", "reply": f"I don't have a stored picture of your {obj['name']} yet."}
            rel = snap.get("crop_path") or snap.get("path")
            kind = "last confirmed sighting" if snap["kind"] == "sighting" else f"{snap['kind']} picture"
            return {"snapshot_id": snap["id"], "image_path": rel, "t": snap["t"], "url": f"/api/snapshots/{snap['id']}",
                    "reply": f"Your {obj['name']}: {kind} from {clock.local_short(snap['t'])} ({_ago(snap['t'])}). This is a stored crop, not a live view."}
        if pv.privacy_mode or pv.camera_paused:
            return {"error": "camera paused", "reply": "Camera is paused for privacy."}
        frame = self.app.camera.latest() if self.app.camera else None
        if frame is None:
            return {"error": "no frame", "reply": "No camera frame available."}
        rel = self.app.monitor._save_image(frame.image, "manual", None, frame.t)
        sid = self.store.add_snapshot(t=frame.t, camera_id=self.app.monitor.camera_id, kind="manual", path=rel,
                                      w=frame.image.shape[1], h=frame.image.shape[0])
        self.store.audit(ctx.source, "snapshot.capture", {"snapshot_id": sid, "remote": remote})
        return {"snapshot_id": sid, "image_path": rel, "t": frame.t, "url": f"/api/snapshots/{sid}",
                "reply": f"Captured the desk at {clock.local_short(frame.t)}."}

    # ------------------------------------------------------------------ output
    def send_notification(self, a, ctx: Ctx) -> dict:
        if a.channel == "discord" and not self.app.discord_cfg.configured:
            return {"error": "Discord not configured", "reply": "Discord is not configured (see docs/DISCORD_SETUP.md)."}
        item = self.app.outbox.enqueue(channel=a.channel, dedupe_key=f"manual:{uuid.uuid4().hex}", title="ECHO message", body=a.message,
                                       payload={"kind": "manual", "spoken": a.message})
        return {"notification_id": item["id"] if item else None, "status": "queued",
                "reply": f"Queued for {a.channel}. Delivery status is shown in the notification log."}

    def speak_response(self, a, ctx: Ctx) -> dict:
        ok = self.app.tts.speak(a.text)
        return {"spoken": ok, "reply": a.text if ok else "Voice output is muted."}

    def enable_privacy_mode(self, a, ctx: Ctx) -> dict:
        self.app.set_privacy(a.enabled, actor=ctx.source)
        return {"privacy_mode": a.enabled, "reply": ("Privacy mode on: camera and microphone are paused, no snapshots."
                                                    if a.enabled else "Privacy mode off: monitoring resumed.")}

    def run_automation(self, a, ctx: Ctx) -> dict:
        r = self.app.automation.run(a.action, a.minutes, a.text, actor=ctx.source)
        r.setdefault("reply", r.get("error") or "Done.")
        return r

    def delete_object_memory(self, a, ctx: Ctx) -> dict:
        obj = self._obj(a.object_name)
        if not obj:
            return self._not_registered(a.object_name)
        for r in self.app.rules.list():
            if r.target_id == obj["id"]:
                self.app.rules.delete(r.id, ctx.source)
        self.app.monitor.forget(obj["id"])
        res = self.store.delete_object(obj["id"])
        self.store.audit(ctx.source, "object.deleted", res)
        self.app.bus.publish("objects", None)
        self.app.bus.publish("rules", None)
        return {**res, "reply": f"Forgot your {obj['name']} and deleted its {res.get('observations', 0)} observations and pictures."}

    def bind_all(self, registry) -> None:
        for name in registry.names():
            fn = getattr(self, name, None)
            if fn is not None:
                registry.bind(name, fn)
