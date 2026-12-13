"""The vision monitor: frames in, grounded object states and events out.

    camera (latest frame) ─▶ scene quality ─▶ Mirage ─▶ overlay tracker
        ─▶ personal-object matcher (per enrolled object) ─▶ temporal state machine
        ─▶ SQLite (observations, transitions, events, evidence crops) ─▶ rule engine

``process(frame)`` is one deterministic step and is what the recorded-video
evaluator calls too. ``run()`` wraps it in an adaptive loop: ~1 observation/s
when nothing happens, bursts (~3/s) after motion or while any object is in a
transitional state. Camera capture runs independently at its own rate; the
dashboard shows both rates separately.
"""
from __future__ import annotations

import base64
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..config import Settings
from ..core import clock
from ..core.bus import EventBus
from ..matching import features as F
from ..matching.matcher import HybridMatcher, MatchResult, ObjectModel, Reference, label_family, update_anchor_patch
from ..memory.store import MemoryStore
from ..metrics.stats import Metrics
from ..temporal.state_machine import Evidence, ObjectStateMachine, ObjState, Transition
from ..tracking.tracker import Tracker
from .camera import Camera, Frame
from .mirage import Detection, MirageEngine
from .scene import SceneMonitor

log = logging.getLogger("echo.monitor")

TRANSITIONAL = {ObjState.MISSING_CANDIDATE, ObjState.OCCLUSION_POSSIBLE, ObjState.UNKNOWN, ObjState.ENROLLED}
MAX_FRAME_AGE_S = 2.5          # an older frame is stale (stalled capture, sleep/wake): it is skipped, never evidence
SWITCH_WARMUP_S = 1.5          # after a camera (re)start, frames this young are skipped (auto exposure settling)
SWITCH_MIN_FRAMES = 5
OBS_HEARTBEAT_S = 5.0          # store an unchanged "found" observation at most this often
SIGHTING_SNAPSHOT_S = 60.0     # keep a fresh "last confirmed sighting" crop at most this often


@dataclass
class Tracked:
    model: ObjectModel
    sm: ObjectStateMachine
    last: MatchResult | None = None
    last_status: str | None = None
    last_obs_t: float = 0.0
    last_sighting_snap_t: float = 0.0
    last_sighting_snap_id: int | None = None
    last_found_box: list | None = None
    last_nearby: list = field(default_factory=list)


def _jpeg(img: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""


def _thumb_b64(img: np.ndarray, max_side: int = 160) -> str:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w, 1))
    if s < 1:
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return "data:image/jpeg;base64," + base64.b64encode(_jpeg(img, 80)).decode()


class VisionMonitor:
    def __init__(self, settings: Settings, store: MemoryStore, bus: EventBus, metrics: Metrics, mirage: MirageEngine,
                 on_event=None, camera_id: str = "camera") -> None:
        self.settings = settings
        self.store = store
        self.bus = bus
        self.metrics = metrics
        self.mirage = mirage
        self.on_event = on_event or (lambda ev: None)
        self.camera: Camera | None = None
        self.camera_id = camera_id
        self.scene = SceneMonitor()
        self.tracker = Tracker()
        self.matcher = HybridMatcher(settings.matching)
        self.objects: dict[str, Tracked] = {}
        self.profile: dict | None = None
        self.background: np.ndarray | None = None
        self.last_result: dict | None = None
        self.last_frame: Frame | None = None
        self.last_detections: list[Detection] = []
        self.pending_enrollment: dict | None = None
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._burst_until = 0.0
        self._last_seq = 0
        self.skipped_frames = 0
        self.observations = 0
        self.camera_outage: dict | None = None
        self._person_absent_since: float | None = None
        self._person_streak = 0
        self._zone_fired: set = set()
        self.paused_reason: str | None = None
        self.warmup_until = 0.0              # monotonic: frames before this are not observed (camera just (re)started)
        self.warmup_frames = 0               # camera frame count that must be exceeded before observing
        self.input_label = "LIVE CAMERA"     # or "RECORDED FILE · name": shown on every view and stored with events

    # ------------------------------------------------------------------ objects
    def load_objects(self, t: float | None = None) -> None:
        t = clock.now() if t is None else t
        with self._lock:
            self.objects.clear()
            for obj in self.store.list_objects():
                self._load_object(obj, t)

    def _load_object(self, obj: dict, t: float) -> Tracked:
        labels = set(label_family(obj["name"])) | set((obj.get("matching") or {}).get("enrolled_labels") or [])
        if obj.get("category"):
            labels |= label_family(obj["category"])
        model = ObjectModel(obj["id"], obj["name"], obj.get("category"), labels)
        for ref in obj.get("references") or []:
            p = self.store.abs_path(ref["path"])
            if p is None:
                continue
            img = cv2.imread(str(p))
            if img is None:
                continue
            mp = p.with_suffix(".mask.png")
            mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) if mp.exists() else None
            box = ref.get("box")
            area = (box[2] - box[0]) * (box[3] - box[1]) if box and ref["kind"] in ("desk", "manual") else None
            model.add_reference(Reference(ref["kind"], img, mask, area))
        sm, tr = ObjectStateMachine.restore(obj["id"], self.settings.state, obj.get("state") or "ENROLLED", obj.get("state_since"),
                                            obj.get("last_box"), obj.get("last_zone"), obj.get("last_seen_at"),
                                            (obj.get("matching") or {}).get("open_episode"), t)
        tracked = Tracked(model, sm)
        tracked.last_found_box = obj.get("last_box")
        self.objects[obj["id"]] = tracked
        if tr is not None:
            self._persist_transition(tracked, tr, None, None)
        return tracked

    # ------------------------------------------------------------------ calibration
    def apply_profile(self, profile: dict | None) -> None:
        with self._lock:
            self.profile = profile
            self.background = None
            if profile and profile.get("background_path"):
                p = self.store.abs_path(profile["background_path"])
                if p is not None:
                    self.background = cv2.imread(str(p))
            self.scene.set_reference(self.background)
            if profile and self.last_frame is not None:
                self.scene.set_desk_region(profile.get("desk_region"), self.last_frame.image.shape[:2])

    def desk_region(self) -> list | None:
        return (self.profile or {}).get("desk_region") or None

    def zones(self, kind: str = "zone") -> list[dict]:
        return [z for z in (self.profile or {}).get("zones", []) if z["kind"] == kind]

    def zone_of(self, box) -> str | None:
        if not box:
            return None
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        for z in self.zones():
            r = z["rect"]
            if r[0] <= cx <= r[2] and r[1] <= cy <= r[3]:
                return z["name"]
        return None

    def coarse_position(self, box) -> str:
        cx = (box[0] + box[2]) / 2
        return "on the left side of the view" if cx < 0.36 else ("on the right side of the view" if cx > 0.64 else "in the middle of the view")

    # ------------------------------------------------------------------ main step
    def process(self, frame: Frame, now: float | None = None) -> dict:
        """One observation: everything from pixels to persisted state changes."""
        t = frame.t if now is None else now
        t0 = time.perf_counter()
        s = self.settings
        img = frame.image
        q = self.scene.measure(img)
        if self.profile and self.scene.desk_mask is None and self.profile.get("desk_region"):
            self.scene.set_desk_region(self.profile["desk_region"], img.shape[:2])
        t1 = time.perf_counter()
        age_at_start = max(0.0, time.time() - frame.t) if now is None else 0.0
        res = self.mirage.describe(img, max_side=s.perception.inference_max_side, min_score=s.perception.min_score)
        t2 = time.perf_counter()
        dets = res.detections
        self.tracker.update(dets, t)
        gray = F.gray(img)
        bg = None
        if self.background is not None:
            bg = self.background if self.background.shape[:2] == img.shape[:2] else cv2.resize(self.background, (img.shape[1], img.shape[0]))
        exclusions = [z["rect"] for z in self.zones("exclusion")]
        transitions_out, events_out = [], []
        with self._lock:
            for oid, tr in list(self.objects.items()):
                tm = time.perf_counter()
                anchor = tr.sm.anchor_box
                mr = self.matcher.evaluate(img, dets, tr.model, anchor, bg, self.desk_region(), exclusions, gray)
                self.metrics.lat("match_ms").add((time.perf_counter() - tm) * 1000)
                tr.last = mr
                zone = self.zone_of(mr.box) if mr.box else None
                ev = Evidence(t=t, camera_ok=True, quality=q.quality, status=mr.status, box=mr.box, zone=zone, score=mr.score, why=mr.why,
                              method=mr.method)
                trs = tr.sm.step(ev)
                if mr.status == "found" and mr.box:
                    if mr.method == "fusion" and mr.score >= 0.65 or mr.method == "anchor-template" and mr.score >= 0.8:
                        update_anchor_patch(tr.model, gray, mr.box)
                    tr.last_found_box = mr.box
                    tr.last_nearby = self._nearby(mr.box, dets)
                obs_id, snap_id = self._persist_observation(tr, ev, mr, frame, img)
                for x in trs:
                    rec = self._persist_transition(tr, x, frame, img)
                    transitions_out.append(rec["transition"])
                    if rec.get("event"):
                        events_out.append(rec["event"])
            persons = [d for d in dets if d.is_person]
            events_out += self._person_logic(persons, t)
            events_out += self._zone_logic(t)
        t3 = time.perf_counter()
        frame_age = max(0.0, time.time() - frame.t) if now is None else 0.0      # when the result is ready
        m = self.metrics
        m.lat("mirage_ms").add(res.model_ms)
        m.lat("scene_ms").add((t1 - t0) * 1000)
        m.lat("observation_total_ms").add((t3 - t0) * 1000)
        m.lat("frame_age_at_inference_ms").add(age_at_start * 1000)
        m.lat("result_age_ms").add(frame_age * 1000)
        m.rate("inference").tick()
        self.observations += 1
        result = {
            "seq": frame.seq, "t": t, "input": self.input_label, "w": img.shape[1], "h": img.shape[0], "scene_quality": q.to_dict(),
            "detections": [d.to_dict() for d in dets],
            "tracks": [{"id": x["id"], "label": x["label"], "box": [round(v, 4) for v in x["box"]], "confirmed": x["confirmed"]}
                       for x in self.tracker.tracks if x["matched"]],
            "relations": res.relations[:20],
            "objects": [self.object_view(oid) for oid in self.objects],
            "timings": {"mirage_ms": res.model_ms, "prep_ms": res.prep_ms, "scene_ms": round((t1 - t0) * 1000, 2),
                        "match_and_state_ms": round((t3 - t2) * 1000, 2), "total_ms": round((t3 - t0) * 1000, 2),
                        "frame_age_ms": round(frame_age * 1000, 1), "frame_age_at_inference_ms": round(age_at_start * 1000, 1), "inference_w": res.width, "inference_h": res.height},
            "transitions": transitions_out, "events": events_out,
        }
        self.last_result, self.last_frame, self.last_detections = result, frame, dets
        if q.motion > s.perception.motion_trigger or any(o.sm.state in TRANSITIONAL and not (o.sm.state == ObjState.ENROLLED and
                                                         t - (o.sm.since or t) > 60) for o in self.objects.values()) \
                or self.pending_enrollment is not None:
            self._burst_until = time.monotonic() + s.perception.burst_hold_s
        return result

    # ------------------------------------------------------------------ camera health
    def camera_down(self, reason: str, t: float | None = None) -> list[dict]:
        """Feed 'no camera' evidence to every object; returns transitions (no missing conclusions are drawn)."""
        t = clock.now() if t is None else t
        out = []
        with self._lock:
            for tr in self.objects.values():
                for x in tr.sm.step(Evidence(t=t, camera_ok=False)):
                    out.append(self._persist_transition(tr, x, None, None)["transition"])
        return out

    def camera_status(self, status: str, detail: str) -> None:
        t = clock.now()
        if status == "unavailable" and self.camera_outage is None and (self.camera and self.camera.frames_read > 0):
            self.camera_outage = {"id": f"cam-{int(t * 1000)}", "since": t, "detail": detail}
            ev = self.store.add_event(t=t, kind="camera_unavailable", severity="warning", episode=self.camera_outage["id"],
                                      summary=f"Camera stopped delivering frames ({detail}). Object monitoring is paused; "
                                              "no missing-object conclusions are drawn during the outage.",
                                      details={"camera": self.camera.source if self.camera else None, "detail": detail})
            self.camera_down(detail, t)
            self._emit(ev)
        elif status == "live" and self.camera_outage is not None:
            outage, self.camera_outage = self.camera_outage, None
            ev = self.store.add_event(t=t, kind="camera_restored", severity="info", episode=outage["id"],
                                      summary=f"Camera restored after {t - outage['since']:.0f} s; revalidating the scene before "
                                              "trusting object states.", details={"outage_s": round(t - outage["since"], 1)})
            self._emit(ev)
        self.bus.publish("camera", self.camera.info() if self.camera else {"status": status, "detail": detail})

    # ------------------------------------------------------------------ persistence helpers
    def _nearby(self, box, dets: list[Detection]) -> list[dict]:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        out = []
        area = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
        for d in dets:
            if d.is_person or d.is_surface or d.area > 0.4:
                continue
            ix = max(0.0, min(box[2], d.box[2]) - max(box[0], d.box[0]))
            iy = max(0.0, min(box[3], d.box[3]) - max(box[1], d.box[1]))
            if ix * iy / min(area, max(1e-6, d.area)) >= 0.5:
                continue                      # mostly the same region: the object itself (a second box of it), not a neighbour
            dx, dy = (d.box[0] + d.box[2]) / 2 - cx, (d.box[1] + d.box[3]) / 2 - cy
            dist = (dx * dx + dy * dy) ** 0.5
            if 0.02 < dist < 0.3:
                rel = ("right of" if dx < 0 else "left of") if abs(dx) >= abs(dy) else ("below" if dy < 0 else "above")
                out.append({"label": d.label, "relation": f"object is {rel} the {d.label}", "distance": round(dist, 3)})
        return sorted(out, key=lambda x: x["distance"])[:3]

    def _save_image(self, img: np.ndarray, kind: str, oid: str | None, t: float) -> str:
        day = time.strftime("%Y-%m-%d", time.localtime(t))
        d = self.store.snapshots_dir / day
        d.mkdir(parents=True, exist_ok=True)
        name = f"{int(t * 1000)}_{kind}_{(oid or 'scene')[:8]}.jpg"
        (d / name).write_bytes(_jpeg(img, 88))
        return str(Path("snapshots") / day / name)

    def _crop_for_evidence(self, img: np.ndarray, box) -> np.ndarray:
        c, _ = F.crop(img, box, pad=0.8)
        h, w = c.shape[:2]
        s = min(1.0, 480 / max(h, w, 1))
        return cv2.resize(c, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else c

    def _persist_observation(self, tr: Tracked, ev: Evidence, mr: MatchResult, frame: Frame, img: np.ndarray):
        t = ev.t
        changed = mr.status != tr.last_status
        moved = mr.status == "found" and tr.last_found_box is not None and mr.box is not None and \
            abs((mr.box[0] + mr.box[2]) - (tr.last_found_box[0] + tr.last_found_box[2])) > 0.04
        if not (changed or moved or t - tr.last_obs_t >= OBS_HEARTBEAT_S):
            tr.last_status = mr.status
            return None, None
        snap_id = None
        if mr.status == "found" and mr.box and tr.sm.state == ObjState.PRESENT and t - tr.last_sighting_snap_t >= SIGHTING_SNAPSHOT_S \
                and not self.settings.privacy.privacy_mode:
            path = self._save_image(self._crop_for_evidence(img, mr.box), "sighting", tr.model.object_id, t)
            snap_id = self.store.add_snapshot(t=t, camera_id=self.camera_id, kind="sighting", path=None, crop_path=path,
                                              object_id=tr.model.object_id, box=mr.box, w=img.shape[1], h=img.shape[0])
            tr.last_sighting_snap_t, tr.last_sighting_snap_id = t, snap_id
        obs_id = self.store.add_observation(t=t, camera_id=self.camera_id, object_id=tr.model.object_id, status=mr.status, box=mr.box,
                                            model_label=mr.label, model_score=mr.model_score, match_score=round(mr.score, 4),
                                            quality=ev.quality, zone=ev.zone, nearby=tr.last_nearby if mr.status == "found" else None,
                                            snapshot_id=snap_id, method=mr.method, frame_seq=frame.seq)
        tr.last_status, tr.last_obs_t = mr.status, t
        if mr.status == "found":
            self.store.update_object(tr.model.object_id, last_seen_at=t, last_box=mr.box, last_zone=ev.zone, last_observation_id=obs_id)
        return obs_id, snap_id

    def _persist_transition(self, tr: Tracked, x: Transition, frame: Frame | None, img: np.ndarray | None) -> dict:
        oid = tr.model.object_id
        tid = self.store.add_transition(t=x.t, object_id=oid, from_state=x.from_state.value, to_state=x.to_state.value,
                                        reason=x.reason, details=x.details, episode=x.episode)
        matching = dict((self.store.get_object(oid) or {}).get("matching") or {})
        matching["open_episode"] = tr.sm.episode
        self.store.update_object(oid, state=tr.sm.state.value, state_since=tr.sm.since, matching=matching,
                                 last_box=tr.sm.anchor_box, last_zone=tr.sm.anchor_zone)
        rec = {"transition": {"id": tid, "t": x.t, "object_id": oid, "object": tr.model.name, "from": x.from_state.value,
                              "to": x.to_state.value, "reason": x.reason, "episode": x.episode}}
        kind = x.event_kind
        if kind and kind != "missing_candidate_cleared":
            before = after = None
            if img is not None and not self.settings.privacy.privacy_mode:
                if kind in ("object_missing", "occlusion_prolonged", "occlusion_possible") and tr.sm.anchor_box:
                    before = tr.last_sighting_snap_id
                    path = self._save_image(self._crop_for_evidence(img, tr.sm.anchor_box), "after", oid, x.t)
                    after = self.store.add_snapshot(t=x.t, camera_id=self.camera_id, kind="event", path=None, crop_path=path,
                                                    object_id=oid, box=tr.sm.anchor_box, w=img.shape[1], h=img.shape[0])
                elif kind in ("object_reappeared", "object_moved", "object_established") and x.details.get("box"):
                    path = self._save_image(self._crop_for_evidence(img, x.details["box"]), "seen", oid, x.t)
                    after = self.store.add_snapshot(t=x.t, camera_id=self.camera_id, kind="event", path=None, crop_path=path,
                                                    object_id=oid, box=x.details["box"], w=img.shape[1], h=img.shape[0])
                    if kind == "object_moved":
                        before = tr.last_sighting_snap_id
            if kind in ("object_established", "object_reappeared", "object_moved") and img is not None:
                self._maybe_add_desk_reference(tr, img, x.details.get("box"), x.t)
            details = dict(x.details)
            details["transition_reason"] = x.reason
            details["input"] = self.input_label
            details["near"] = tr.last_nearby[0]["label"] if tr.last_nearby else None
            details["zone"] = details.get("zone") or tr.sm.anchor_zone
            severity = {"object_missing": "alert", "occlusion_prolonged": "warning", "object_reappeared": "info",
                        "object_moved": "info"}.get(kind, "info")
            ev = self.store.add_event(t=x.t, kind=kind, object_id=oid, severity=severity, summary=self._summary(kind, tr, x),
                                      details=details, transition_id=tid, episode=x.episode, before_snapshot_id=before,
                                      after_snapshot_id=after)
            rec["event"] = ev
            self._emit(ev)
        self.bus.publish("transition", rec["transition"])
        return rec

    def _summary(self, kind: str, tr: Tracked, x: Transition) -> str:
        n = tr.model.name
        where = x.details.get("zone") or tr.sm.anchor_zone
        return {
            "object_missing": f"{n} is no longer visible to the camera" + (f" (last confirmed in {where})" if where else "") +
                              {"occlusion": "; its last location is covered", "location empty": "; the empty desk is visible where it was"}
                              .get(x.details.get("cause"), "") + ("; same incident as the earlier alert" if x.details.get("already_reported") else ""),
            "object_reappeared": f"{n} is visible again" + (f" in {where}" if where else ""),
            "object_moved": f"{n} moved" + (f" from {x.details.get('from_zone')} to {where}" if x.details.get("from_zone") and where else ""),
            "occlusion_possible": f"{n}'s last location is covered; not counted as missing",
            "occlusion_prolonged": f"{n}'s last location has been covered for a long time",
            "missing_candidate": f"{n} not matched in recent observations; verifying before concluding anything",
            "object_established": f"{n} confirmed on the desk" + (f" in {where}" if where else ""),
        }.get(kind, f"{n}: {kind}")

    def _maybe_add_desk_reference(self, tr: Tracked, img: np.ndarray, box, t: float) -> None:
        if not box or tr.last is None or tr.last.score < 0.7 or sum(r.kind == "desk" for r in tr.model.references) >= 4:
            return
        c, pbox = F.crop(img, box)
        if c.shape[0] < 12 or c.shape[1] < 12:
            return
        d = self.store.references_dir / tr.model.object_id
        d.mkdir(parents=True, exist_ok=True)
        name = f"desk_{int(t * 1000)}.jpg"
        (d / name).write_bytes(_jpeg(c, 92))
        self.store.add_reference(tr.model.object_id, str(Path("references") / tr.model.object_id / name), "desk", box, img.shape[1], img.shape[0])
        tr.model.add_reference(Reference("desk", c.copy(), None, (box[2] - box[0]) * (box[3] - box[1])))

    def _emit(self, ev: dict) -> None:
        self.bus.publish("event", ev)
        try:
            self.on_event(ev)
        except Exception:
            log.exception("event handler failed")

    # ------------------------------------------------------------------ person / zone logic (experimental)
    def _person_logic(self, persons: list[Detection], t: float) -> list[dict]:
        region = self.desk_region()
        from ..matching.matcher import _inside
        present = any(_inside(((p.box[0] + p.box[2]) / 2, (p.box[1] + p.box[3]) / 2), region) for p in persons)
        out = []
        if present:
            self._person_streak += 1
            if self._person_absent_since is not None and t - self._person_absent_since >= 120 and self._person_streak >= 2:
                away = t - self._person_absent_since
                ev = self.store.add_event(t=t, kind="person_returned", severity="info", episode=f"person-{int(t * 1000)}",
                                          summary=f"A person is at the desk again after {away / 60:.0f} min (person detection only; "
                                                  "nobody is identified)", details={"away_s": round(away)})
                self._emit(ev)
                out.append(ev)
                self._person_absent_since = None
            if self._person_streak >= 2:
                self._person_absent_since = None
        else:
            self._person_streak = 0
            if self._person_absent_since is None:
                self._person_absent_since = t
        return out

    def _zone_logic(self, t: float) -> list[dict]:
        zones = self.zones()
        if not zones:
            return []
        out = []
        registered = [o.sm.anchor_box for o in self.objects.values() if o.sm.anchor_box]
        from ..tracking.tracker import iou
        for trk in self.tracker.tracks:
            if not trk["confirmed"] or not trk["matched"] or trk["hits"] < 4 or t - trk["first_t"] < 3:
                continue
            if trk["label"] in ("person", "hand", "hands", "arm") or any(iou(trk["box"], b) > 0.3 for b in registered):
                continue
            z = None
            cx, cy = (trk["box"][0] + trk["box"][2]) / 2, (trk["box"][1] + trk["box"][3]) / 2
            for zone in zones:
                r = zone["rect"]
                if r[0] <= cx <= r[2] and r[1] <= cy <= r[3]:
                    z = zone
            if z is None or (trk["id"], z["id"]) in self._zone_fired:
                continue
            self._zone_fired.add((trk["id"], z["id"]))
            ev = self.store.add_event(t=t, kind="zone_new_object", severity="info", episode=f"zone-{z['id'][:8]}-{trk['id']}",
                                      summary=f"New object ({trk['label']}) in {z['name']}",
                                      details={"zone_id": z["id"], "zone": z["name"], "label": trk["label"], "first_seen": trk["first_t"],
                                               "box": trk["box"]})
            self._emit(ev)
            out.append(ev)
        return out

    # ------------------------------------------------------------------ views
    def object_view(self, oid: str) -> dict:
        tr = self.objects.get(oid)
        if tr is None:
            return {}
        return {"id": oid, "name": tr.model.name, "state": tr.sm.state.value, "since": tr.sm.since, "reason": tr.sm.last_reason,
                "anchor": tr.sm.anchor_box, "zone": tr.sm.anchor_zone, "last_found_t": tr.sm.last_found_t,
                "match": tr.last.to_dict() if tr.last else None, "refs": len(tr.model.references),
                "streaks": {"found": tr.sm.found_streak, "miss": tr.sm.miss_streak, "candidate_misses": tr.sm.candidate_misses,
                            "first_miss_t": tr.sm.first_miss_t}, "near": tr.last_nearby[:2]}

    def object_state(self, oid: str | None) -> str | None:
        tr = self.objects.get(oid) if oid else None
        return tr.sm.state.value if tr else None

    # ------------------------------------------------------------------ enrollment
    def propose_enrollment(self, name: str, source: str, reenroll_id: str | None = None) -> dict:
        frame, dets = self.last_frame, self.last_detections
        if frame is None:
            return {"error": "no camera frame yet"}
        fam = label_family(name)
        cands = [d for d in dets if not d.is_person and not d.is_surface and d.area < 0.5]

        def rank(d: Detection):
            cx, cy = (d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2
            central = 1 - min(1.0, ((cx - 0.5) ** 2 + (cy - 0.5) ** 2) ** 0.5 * 1.6)
            return (d.label in fam, d.score * 0.4 + central * 0.4 + min(d.area * 8, 0.2))

        cands.sort(key=rank, reverse=True)
        img = frame.image
        proposal = {"id": uuid.uuid4().hex[:10], "name": name, "source": source, "t": frame.t, "seq": frame.seq, "reenroll_id": reenroll_id,
                    "candidates": [{"i": i, "label": d.label, "score": round(d.score, 3), "box": [round(v, 4) for v in d.box],
                                    "label_matches_name": d.label in fam, "thumb": _thumb_b64(F.crop(img, d.box, 0.08)[0]),
                                    "mask": d.mask} for i, d in enumerate(cands[:6])],
                    "frame": frame, "frame_thumb": _thumb_b64(img, 480)}
        self.pending_enrollment = proposal
        self._burst_until = time.monotonic() + 10
        return self.public_proposal(proposal)

    @staticmethod
    def public_proposal(p: dict | None) -> dict | None:
        if p is None:
            return None
        return {k: v for k, v in p.items() if k != "frame"} | {"candidates": [{k: v for k, v in c.items() if k != "mask"}
                                                                             for c in p["candidates"]]}

    def confirm_enrollment(self, proposal_id: str, candidate: int | None = None, box: list | None = None, on_desk: bool = False,
                           store_images: bool = True) -> dict:
        p = self.pending_enrollment
        if p is None or p["id"] != proposal_id:
            return {"error": "no such pending enrollment (it may have expired)"}
        frame: Frame = p["frame"]
        if box is None:
            if candidate is None or not (0 <= candidate < len(p["candidates"])):
                return {"error": "choose a candidate box or draw one"}
            c = p["candidates"][candidate]
            box, label, mask = c["box"], c["label"], c.get("mask")
        else:
            box = [max(0.0, min(1.0, float(v))) for v in box]
            if box[2] - box[0] < 0.01 or box[3] - box[1] < 0.01:
                return {"error": "box too small"}
            label, mask = self._label_for_box(box), None
        return self.enroll(p["name"], frame.image, box, label, mask, on_desk, frame.t, store_images, proposal=p)

    def _label_for_box(self, box) -> str | None:
        from ..tracking.tracker import iou
        best = max(self.last_detections, key=lambda d: iou(d.box, box), default=None)
        return best.label if best is not None and iou(best.box, box) > 0.4 else None

    def enroll(self, name: str, img: np.ndarray, box: list, label: str | None, mask, on_desk: bool, t: float,
               store_images: bool = True, proposal: dict | None = None) -> dict:
        reenroll = (proposal or {}).get("reenroll_id")
        if reenroll:                                           # same object, new view (e.g. after switching camera): add a reference
            obj = self.store.get_object(reenroll)
            if obj is None:
                return {"error": "that object no longer exists"}
            m = dict(obj.get("matching") or {})
            if label and label not in (m.get("enrolled_labels") or []):
                m["enrolled_labels"] = [*(m.get("enrolled_labels") or []), label]
                self.store.update_object(reenroll, matching=m)
        else:
            try:
                obj = self.store.create_object(name, category=None, aliases=[],
                                               matching={"enrolled_labels": [label] if label else [], "enrolled_at": t,
                                                         "method": "hybrid: histogram+orb+size+label+continuity+anchor+background"})
            except ValueError as exc:
                return {"error": str(exc)}
        oid = obj["id"]
        c, pbox = F.crop(img, box)
        cmask = F.polygon_mask(mask, img.shape, pbox) if mask else None
        kind = "desk" if on_desk else "enrollment"
        d = self.store.references_dir / oid
        d.mkdir(parents=True, exist_ok=True)
        rel = str(Path("references") / oid / f"{kind}_{int(t * 1000)}.jpg")
        (self.store.data_dir / rel).write_bytes(_jpeg(c, 92))
        if cmask is not None:
            cv2.imwrite(str((self.store.data_dir / rel)).replace(".jpg", ".mask.png"), cmask)
        self.store.add_reference(oid, rel, kind, box, img.shape[1], img.shape[0])
        self.store.audit("enrollment", "object.reenrolled" if reenroll else "object.enrolled",
                         {"object_id": oid, "name": name, "label": label, "kind": kind, "box": box, "source": (proposal or {}).get("source"),
                          "camera": self.camera_id})
        with self._lock:
            tracked = self._load_object(self.store.get_object(oid), t)
            if reenroll:                                       # old position/anchor belong to the old view; see it again first
                x = tracked.sm.reacquire(t, "re-enrolled from the current camera view")
                tracked.model.anchor_patch, tracked.model.anchor_patch_box = None, None
                tracked.last_found_box, tracked.last_nearby, tracked.last = None, [], None
                self._persist_transition(tracked, x, None, None)
            if on_desk:
                tracked.sm.anchor_box = list(box)
                update_anchor_patch(tracked.model, F.gray(img), box)
        self.pending_enrollment = None
        self.store.add_event(t=t, kind="object_enrolled", object_id=oid,
                             summary=f"{name} {'re-enrolled' if reenroll else 'enrolled'} ({'on the desk' if on_desk else 'shown to the camera'})",
                             details={"label": label, "box": box, "reenroll": bool(reenroll), "camera": self.camera_id})
        self.bus.publish("objects", None)
        return {"object_id": oid, "name": name, "label": label, "reference": rel, "thumb": _thumb_b64(c), "reenrolled": bool(reenroll)}

    def forget(self, oid: str) -> None:
        with self._lock:
            self.objects.pop(oid, None)

    # ------------------------------------------------------------------ camera switching
    def begin_warmup(self, frames_already: int = 0) -> None:
        self.warmup_until = time.monotonic() + SWITCH_WARMUP_S
        self.warmup_frames = frames_already + SWITCH_MIN_FRAMES

    def clear_view(self) -> None:
        """Drop everything derived from the previous camera's pixels (boxes, tracks, preview result)."""
        with self._lock:
            self.last_result, self.last_frame, self.last_detections = None, None, []
            self.tracker = Tracker()
            self.scene = SceneMonitor()
            self._last_seq = 0
            self._person_absent_since, self._person_streak = None, 0
            self.pending_enrollment = None
        self.bus.publish("perception", {"cleared": True, "input": self.input_label, "objects": [], "detections": [], "tracks": [],
                                        "transitions": [], "events": []})

    def reacquire_all(self, reason: str, t: float | None = None) -> int:
        """New camera view: positions, anchor patches and open incidents from the old view are not reused. Objects keep
        their references, history and rules, and must be seen again before any absence is concluded."""
        t = clock.now() if t is None else t
        n = 0
        with self._lock:
            for tr in self.objects.values():
                x = tr.sm.reacquire(t, reason)
                tr.model.anchor_patch, tr.model.anchor_patch_box = None, None
                tr.last_found_box, tr.last_nearby, tr.last = None, [], None
                self._persist_transition(tr, x, None, None)
                n += 1
        return n

    # ------------------------------------------------------------------ loop
    def start(self, camera: Camera) -> None:
        self.camera = camera
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="vision", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def interval(self) -> float:
        p = self.settings.perception
        return p.burst_interval_s if time.monotonic() < self._burst_until else p.idle_interval_s

    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            pv = self.settings.privacy
            try:
                if pv.privacy_mode or pv.camera_paused:
                    self.paused_reason = "privacy mode" if pv.privacy_mode else "camera paused"
                    self._stop.wait(0.5)
                    continue
                self.paused_reason = None
                cam = self.camera
                if cam is None or not self.mirage.ready:
                    self._stop.wait(0.5)
                    continue
                if not cam.healthy():
                    if self.camera_outage is not None:
                        self.camera_down("no frames")
                    self._stop.wait(self.settings.perception.idle_interval_s)
                    continue
                frame = cam.wait_newer(self._last_seq, timeout=1.0)
                if frame is None:
                    continue
                if time.monotonic() < self.warmup_until or cam.frames_read < self.warmup_frames:
                    self.paused_reason = "camera warming up"
                    self._last_seq = frame.seq
                    continue
                if time.time() - frame.t > MAX_FRAME_AGE_S:
                    self.metrics.inc("stale_frames_skipped")      # a stale frame says nothing about the desk now
                    self._last_seq = frame.seq
                    continue
                if self._last_seq:
                    self.skipped_frames += max(0, frame.seq - self._last_seq - 1)
                self._last_seq = frame.seq
                result = self.process(frame)
                self.bus.publish("perception", result)
            except Exception:
                log.exception("observation failed")
                self.metrics.inc("observation_errors")
                self._stop.wait(1.0)
            wait = self.interval() - (time.monotonic() - started)
            if wait > 0:
                self._stop.wait(wait)
