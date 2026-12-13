"""Temporal object state machine.

One detector miss is not evidence that an object left. Each registered object
moves through explicit states, and every transition carries a human-readable
reason built from the evidence that caused it:

    ENROLLED ──(N matches)──▶ PRESENT ──(N valid misses)──▶ MISSING_CANDIDATE
        ──(M misses and T seconds since the first miss)──▶ CONFIRMED_MISSING
        ──(K consecutive matches)──▶ REAPPEARED ──▶ PRESENT

    PRESENT ──(match far from the confirmed location, twice)──▶ MOVED ──▶ PRESENT
    PRESENT/MISSING_CANDIDATE ──(something covers the last location)──▶ OCCLUSION_POSSIBLE
    any ──(no camera frames)──▶ CAMERA_UNAVAILABLE ──(frames return)──▶ UNKNOWN ──▶ revalidated
    any ──(camera switched to another view)──▶ ENROLLED (must be reacquired; absence is not concluded meanwhile)

Not-visible incidents (what notifications are about): from the first valid observation in which the object is not
seen (absent at its location, or the location covered) until the object is confirmed visible again. Once the object
has not been visible for ``confirm_missing_s`` across ``confirm_missing_misses`` valid observations, the incident is
reported ONCE as ``object_missing`` -- whether the location is covered (state stays OCCLUSION_POSSIBLE, cause
"occlusion") or empty (CONFIRMED_MISSING). The incident id is the episode: a covered object that later turns out to
be gone keeps the same episode, so the rule engine's UNIQUE(rule, episode) prevents a second alert. A reported
incident ends with REAPPEARED.

Safeguards:
  * absence observed under degraded conditions (lighting change, camera moved,
    heavy foreground motion, too dark) is downgraded to "uncertain" and never
    advances the missing timer;
  * camera failure resets the missing timer: an outage cannot "age" an absence;
  * in MISSING_CANDIDATE one stray match does not reset the timer; two
    consecutive matches clear it (hysteresis);
  * CONFIRMED_MISSING can only be entered again after a confirmed REAPPEARED,
    so one absence episode produces one missing transition;
  * a covered location counts towards "not visible" only under usable scene quality (not dark, not camera moved).

The machine is pure: no I/O, no clock. Callers pass timestamps, which makes it
deterministic and unit-testable with synthetic evidence.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

from ..config import StateSettings


class ObjState(str, Enum):
    UNREGISTERED = "UNREGISTERED"
    ENROLLED = "ENROLLED"
    PRESENT = "PRESENT"
    MOVED = "MOVED"
    OCCLUSION_POSSIBLE = "OCCLUSION_POSSIBLE"
    MISSING_CANDIDATE = "MISSING_CANDIDATE"
    CONFIRMED_MISSING = "CONFIRMED_MISSING"
    REAPPEARED = "REAPPEARED"
    CAMERA_UNAVAILABLE = "CAMERA_UNAVAILABLE"
    UNKNOWN = "UNKNOWN"


# Event kinds produced by transitions into these states (others are recorded but not events).
EVENT_KIND = {
    ObjState.CONFIRMED_MISSING: "object_missing",
    ObjState.REAPPEARED: "object_reappeared",
    ObjState.MOVED: "object_moved",
    ObjState.OCCLUSION_POSSIBLE: "occlusion_possible",
    ObjState.MISSING_CANDIDATE: "missing_candidate",
}


@dataclass
class Evidence:
    """What one observation says about one object."""
    t: float
    camera_ok: bool = True
    quality: str = "ok"            # ok | lighting_change | camera_moved | heavy_motion | dark
    status: str = "absent"         # found | absent | uncertain | occluded
    box: list[float] | None = None # normalised [x1, y1, x2, y2]
    zone: str | None = None
    score: float | None = None
    why: str = ""                  # matcher's explanation
    method: str = ""               # matcher's method ("background" = the empty desk is visible where it was)


@dataclass
class Transition:
    t: float
    from_state: ObjState
    to_state: ObjState
    reason: str
    details: dict = field(default_factory=dict)
    episode: str | None = None

    @property
    def event_kind(self) -> str | None:
        if self.details.get("not_visible"):
            return "object_missing"          # covered for the configured absence time: same alert as a confirmed absence
        if self.details.get("prolonged"):
            return "occlusion_prolonged"
        if self.from_state == ObjState.MISSING_CANDIDATE and self.to_state == ObjState.PRESENT:
            return "missing_candidate_cleared"
        if self.from_state == ObjState.ENROLLED and self.to_state == ObjState.PRESENT:
            return "object_established"
        if self.to_state == ObjState.CAMERA_UNAVAILABLE:
            return None  # camera failure is reported once at system level, not per object
        return EVENT_KIND.get(self.to_state)


def _center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _overlap_min(a, b) -> float:
    """Intersection area divided by the smaller box's area (1.0 = one box inside the other)."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return iw * ih / small if small > 0 else 0.0


def _dist(a, b) -> float:
    (ax, ay), (bx, by) = _center(a), _center(b)
    return math.hypot(ax - bx, ay - by)


def _fmt_s(s: float) -> str:
    return f"{s:.1f} s"


class ObjectStateMachine:
    def __init__(self, object_id: str, settings: StateSettings, state: ObjState = ObjState.ENROLLED,
                 since: float | None = None, anchor_box: list | None = None, anchor_zone: str | None = None,
                 last_found_t: float | None = None, episode: str | None = None) -> None:
        self.object_id = object_id
        self.s = settings
        self.state = ObjState(state)
        self.since = since
        self.anchor_box = anchor_box          # confirmed location
        self.anchor_zone = anchor_zone
        self.last_found_t = last_found_t
        self.episode = episode                # open absence episode id (CONFIRMED_MISSING .. REAPPEARED)
        self.found_streak = 0
        self.miss_streak = 0                  # consecutive valid misses
        self.candidate_misses = 0             # valid misses since the first miss of this candidate period
        self.first_miss_t: float | None = None
        self.move_streak = 0
        self.move_box: list | None = None
        self.occlusion_since: float | None = None
        self.occlusion_reported = False
        self.unseen_since: float | None = None    # first valid not-visible observation of the current incident
        self.unseen_obs = 0                       # valid not-visible observations in the current incident
        self.state_before_camera: ObjState | None = None
        self.last_reason = ""

    # ---------------------------------------------------------------- persistence
    def to_dict(self) -> dict:
        return {"state": self.state.value, "since": self.since, "anchor_box": self.anchor_box, "anchor_zone": self.anchor_zone,
                "last_found_t": self.last_found_t, "episode": self.episode, "found_streak": self.found_streak,
                "miss_streak": self.miss_streak, "candidate_misses": self.candidate_misses, "first_miss_t": self.first_miss_t,
                "reason": self.last_reason}

    @classmethod
    def restore(cls, object_id: str, settings: StateSettings, saved_state: str, since: float | None,
                anchor_box, anchor_zone, last_found_t, episode, t: float) -> tuple["ObjectStateMachine", Transition | None]:
        """After a restart nothing about the current scene is known yet.

        PRESENT-like states become UNKNOWN until the scene is revalidated; a confirmed
        absence stays CONFIRMED_MISSING (the object must be seen again to clear it);
        ENROLLED stays ENROLLED.
        """
        st = ObjState(saved_state) if saved_state in ObjState.__members__ else ObjState.UNKNOWN
        m = cls(object_id, settings, st, since, anchor_box, anchor_zone, last_found_t, episode)
        if st in (ObjState.PRESENT, ObjState.MOVED, ObjState.REAPPEARED, ObjState.OCCLUSION_POSSIBLE,
                  ObjState.MISSING_CANDIDATE, ObjState.CAMERA_UNAVAILABLE):
            return m, m._go(t, ObjState.UNKNOWN, f"ECHO restarted while the object was {st.value}; revalidating the scene "
                                                 "before trusting the old state", {"restored_from": st.value})
        return m, None

    # ---------------------------------------------------------------- core
    def _go(self, t: float, to: ObjState, reason: str, details: dict | None = None, episode: str | None = None) -> Transition:
        tr = Transition(t, self.state, to, reason, dict(details or {}), episode)
        self.state, self.since, self.last_reason = to, t, reason
        if to == ObjState.PRESENT:
            self.unseen_since, self.unseen_obs = None, 0
        return tr

    def reacquire(self, t: float, reason: str) -> Transition:
        """The camera now shows a different view: nothing known about positions carries over. The object must be seen
        again (ENROLLED semantics) before any absence can be concluded; an open incident is closed without an alert."""
        self._reset_counts()
        self.anchor_box = self.anchor_zone = None
        self.episode = None
        self.occlusion_since, self.occlusion_reported = None, False
        self.state_before_camera = None
        return self._go(t, ObjState.ENROLLED, reason, {"reacquire": True})

    def _unseen(self, t: float) -> None:
        if self.unseen_since is None:
            self.unseen_since = t
        self.unseen_obs += 1

    def _not_visible_long_enough(self, t: float) -> bool:
        return self.unseen_since is not None and self.unseen_obs >= self.s.confirm_missing_misses \
            and t - self.unseen_since >= self.s.confirm_missing_s

    def _open_episode(self, t: float) -> str:
        if self.episode is None:
            self.episode = f"{self.object_id[:8]}-{int(t * 1000)}"
        return self.episode

    def step(self, ev: Evidence) -> list[Transition]:
        s, out = self.s, []
        t = ev.t

        # -- camera -------------------------------------------------------------
        if not ev.camera_ok:
            if self.state != ObjState.CAMERA_UNAVAILABLE:
                self.state_before_camera = self.state
                out.append(self._go(t, ObjState.CAMERA_UNAVAILABLE, "camera is not delivering frames: no observations are "
                                    "possible, so no conclusion about the object is drawn", {"previous": self.state.value}))
            self._reset_counts()
            return out
        if self.state == ObjState.CAMERA_UNAVAILABLE:
            prev = self.state_before_camera or ObjState.UNKNOWN
            if prev in (ObjState.CONFIRMED_MISSING, ObjState.ENROLLED):
                out.append(self._go(t, prev, f"camera restored; returning to {prev.value} (that state needs new evidence to change)"))
            else:
                out.append(self._go(t, ObjState.UNKNOWN, "camera restored; revalidating the scene before trusting the old state",
                                    {"before_outage": prev.value}))
            self._reset_counts()

        status = ev.status
        if status == "absent" and ev.quality != "ok":
            status = "uncertain"      # absence under degraded conditions is not trusted

        if status == "found":
            out += self._on_found(ev)
        elif status == "absent":
            out += self._on_absent(ev)
        elif status == "occluded":
            out += self._on_occluded(ev)
        else:
            out += self._on_uncertain(ev, degraded=ev.quality != "ok")
        return out

    def _reset_counts(self) -> None:
        self.found_streak = self.miss_streak = self.candidate_misses = self.move_streak = 0
        self.first_miss_t = None
        self.unseen_since, self.unseen_obs = None, 0      # an outage cannot age an absence (an open episode is kept)
        self.move_box = None

    # ---------------------------------------------------------------- found
    def _on_found(self, ev: Evidence) -> list[Transition]:
        s, t, out = self.s, ev.t, []
        self.found_streak += 1
        self.miss_streak = 0
        self.last_found_t = t
        self.occlusion_since, self.occlusion_reported = None, False
        detail = {"box": ev.box, "zone": ev.zone, "score": ev.score, "match": ev.why}
        st = self.state

        if self.episode and st in (ObjState.UNKNOWN, ObjState.OCCLUSION_POSSIBLE, ObjState.MISSING_CANDIDATE):
            # a reported not-visible incident is still open: it ends with a confirmed reappearance, like a confirmed absence
            if self.found_streak >= s.reappear_confirm_hits:
                ep = self.episode
                out.append(self._go(t, ObjState.REAPPEARED, f"{self.found_streak} consecutive matching observations after it was "
                                    "reported not visible" + (f", now in {ev.zone}" if ev.zone else ""), detail, episode=ep))
                self._set_anchor(ev)
                self.episode = None
                self.first_miss_t, self.candidate_misses = None, 0
                out.append(self._go(t, ObjState.PRESENT, "position re-established after reappearance", detail, episode=ep))
        elif st in (ObjState.ENROLLED, ObjState.UNKNOWN):
            if self.found_streak >= s.present_confirm_hits:
                was = st
                self._set_anchor(ev)
                self.first_miss_t, self.candidate_misses = None, 0
                reason = (f"{self.found_streak} consecutive matching observations" +
                          (f" in {ev.zone}" if ev.zone else "") + ("; scene revalidated" if was == ObjState.UNKNOWN else "; position established"))
                out.append(self._go(t, ObjState.PRESENT, reason, detail))
        elif st == ObjState.MISSING_CANDIDATE:
            if self.found_streak >= 2:
                missed_for = t - (self.first_miss_t or t)
                self._set_anchor(ev)
                n = self.candidate_misses
                self.first_miss_t, self.candidate_misses = None, 0
                out.append(self._go(t, ObjState.PRESENT, f"seen again after {n} missed observations over {_fmt_s(missed_for)}: "
                                    "a transient detection failure, not a disappearance", detail))
        elif st == ObjState.OCCLUSION_POSSIBLE:
            if self.found_streak >= 2:
                self._set_anchor(ev)
                self.first_miss_t, self.candidate_misses = None, 0
                out.append(self._go(t, ObjState.PRESENT, "visible again after a possible occlusion", detail))
        elif st == ObjState.CONFIRMED_MISSING:
            if self.found_streak >= s.reappear_confirm_hits:
                ep = self.episode
                out.append(self._go(t, ObjState.REAPPEARED, f"{self.found_streak} consecutive matching observations after a "
                                    "confirmed absence" + (f", now in {ev.zone}" if ev.zone else ""), detail, episode=ep))
                self._set_anchor(ev)
                self.episode = None
                self.first_miss_t, self.candidate_misses = None, 0
                out.append(self._go(t, ObjState.PRESENT, "position re-established after reappearance", detail, episode=ep))
        elif st == ObjState.PRESENT:
            # a sighting while present ends any partial absence: earlier stray misses must not shorten a later one
            self.first_miss_t, self.candidate_misses = None, 0
            self.unseen_since, self.unseen_obs = None, 0
            out += self._check_move(ev, detail)
        return out

    def _set_anchor(self, ev: Evidence) -> None:
        if ev.box:
            self.anchor_box, self.anchor_zone = list(ev.box), ev.zone
        self.move_streak, self.move_box = 0, None

    def _move_evidence(self, ev: Evidence) -> bool:
        """A move needs a strong match whose box is clearly somewhere else. A weak match may be a different object,
        and a box overlapping the old one is usually the same object boxed differently (partial / whole)."""
        if ev.score is not None and ev.score < self.s.move_min_score:
            return False
        return _overlap_min(ev.box, self.anchor_box) <= self.s.move_max_overlap

    def _check_move(self, ev: Evidence, detail: dict) -> list[Transition]:
        if not ev.box or not self.anchor_box:
            if ev.box:
                self._set_anchor(ev)
            return []
        d = _dist(ev.box, self.anchor_box)
        zone_changed = ev.zone is not None and self.anchor_zone is not None and ev.zone != self.anchor_zone
        if (d > self.s.move_threshold or zone_changed) and not self._move_evidence(ev):
            self.move_streak, self.move_box = 0, None   # weak or overlapping: not evidence of a move, and no drift
            return []
        if d > self.s.move_threshold or zone_changed:
            if self.move_box is not None and _dist(ev.box, self.move_box) <= self.s.move_threshold:
                self.move_streak += 1
            else:
                self.move_streak, self.move_box = 1, list(ev.box)
            if self.move_streak >= self.s.move_confirm_hits:
                t, frm_zone, frm_box = ev.t, self.anchor_zone, self.anchor_box
                where = (f"from {frm_zone} to {ev.zone}" if zone_changed else f"by {d:.2f} of the frame width")
                tr1 = self._go(t, ObjState.MOVED, f"matched {self.move_streak} times away from its confirmed location ({where})",
                               {**detail, "from_box": frm_box, "from_zone": frm_zone, "distance": round(d, 3)}, episode=f"move-{int(t * 1000)}")
                self._set_anchor(ev)
                tr2 = self._go(t, ObjState.PRESENT, "new location confirmed", detail)
                return [tr1, tr2]
        else:
            self.move_streak, self.move_box = 0, None
            # small drift: follow the object slowly so the anchor stays accurate
            a = self.anchor_box
            self.anchor_box = [round(0.8 * a[i] + 0.2 * ev.box[i], 4) for i in range(4)]
        return []

    # ---------------------------------------------------------------- absent (valid evidence)
    def _on_absent(self, ev: Evidence) -> list[Transition]:
        s, t, out = self.s, ev.t, []
        self.found_streak = 0
        st = self.state
        detail = {"match": ev.why, "score": ev.score}
        if st in (ObjState.ENROLLED, ObjState.CONFIRMED_MISSING):
            return out
        if self.first_miss_t is None:
            self.first_miss_t = t
        self.miss_streak += 1
        self.candidate_misses += 1
        self._unseen(t)
        if st in (ObjState.PRESENT, ObjState.UNKNOWN, ObjState.OCCLUSION_POSSIBLE):
            if self.miss_streak >= s.missing_candidate_misses:
                out.append(self._go(t, ObjState.MISSING_CANDIDATE, f"{self.miss_streak} consecutive valid observations without a "
                                    f"match at the last confirmed location ({ev.why or 'no match'})",
                                    {**detail, "first_miss": self.first_miss_t}))
        elif st == ObjState.MISSING_CANDIDATE:
            # the incident clock: covered and empty observations both count, so "covered, then gone" is not timed twice
            waited = t - self.unseen_since
            if self._not_visible_long_enough(t):
                reported = self.episode is not None             # already reported while covered: same episode, no new alert
                ep = self._open_episode(t)
                removal = ev.method == "background"
                out.append(self._go(t, ObjState.CONFIRMED_MISSING, f"not visible for {_fmt_s(waited)} across {self.unseen_obs} "
                                    "valid observations; the object is no longer visible to the camera" +
                                    ("; the empty desk is visible where it was" if removal else ""),
                                    {**detail, "first_miss": self.unseen_since, "last_found": self.last_found_t,
                                     "absent_for_s": round(waited, 2), "misses": self.unseen_obs, "cause": "location empty" if removal else "no match",
                                     "removal_evidence": removal, "already_reported": reported}, episode=ep))
        return out

    # ---------------------------------------------------------------- occluded / uncertain
    def _on_occluded(self, ev: Evidence) -> list[Transition]:
        t, out = ev.t, []
        self.found_streak = 0
        st = self.state
        if st in (ObjState.ENROLLED, ObjState.CONFIRMED_MISSING):
            return out
        if ev.quality not in ("dark", "camera_moved"):
            self._unseen(t)                       # covered = not visible (the user's choice), under a usable view only
        if st in (ObjState.PRESENT, ObjState.MISSING_CANDIDATE, ObjState.UNKNOWN):
            self.occlusion_since = t
            self.occlusion_reported = False
            self.miss_streak = self.candidate_misses = 0
            self.first_miss_t = None              # the empty-location count restarts; the not-visible incident clock does not
            out.append(self._go(t, ObjState.OCCLUSION_POSSIBLE, f"something is covering the last confirmed location ({ev.why}); "
                                "not visible, but not evidence that it was removed", {"match": ev.why}))
        if self.state == ObjState.OCCLUSION_POSSIBLE and self.episode is None and self._not_visible_long_enough(t):
            ep = self._open_episode(t)
            out.append(Transition(t, ObjState.OCCLUSION_POSSIBLE, ObjState.OCCLUSION_POSSIBLE,
                                  f"not visible for {_fmt_s(t - self.unseen_since)} across {self.unseen_obs} valid observations: "
                                  f"its last location is covered ({ev.why}); reported as not visible",
                                  {"not_visible": True, "cause": "occlusion", "removal_evidence": False, "match": ev.why,
                                   "first_miss": self.unseen_since, "last_found": self.last_found_t,
                                   "absent_for_s": round(t - self.unseen_since, 2), "misses": self.unseen_obs}, ep))
        elif st == ObjState.OCCLUSION_POSSIBLE and not self.occlusion_reported and self.occlusion_since is not None \
                and t - self.occlusion_since >= self.s.occlusion_timeout_s:
            self.occlusion_reported = True
            out.append(Transition(t, st, st, f"still covered after {_fmt_s(t - self.occlusion_since)}; the object may be under "
                                  "something or may have been taken while covered", {"match": ev.why, "prolonged": True}))
        return out

    def _on_uncertain(self, ev: Evidence, degraded: bool) -> list[Transition]:
        # Neither confirms nor refutes. Streaks are held, not reset: hysteresis.
        self.found_streak = 0
        return []
