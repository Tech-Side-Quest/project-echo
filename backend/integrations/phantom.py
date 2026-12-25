"""PHANTOM bridge (Tech Side Quest EP.006): ECHO's voice input from PHANTOM's selected-speaker stream.

PHANTOM extracts the voice of the person selected in its camera view and sends ECHO finished utterances of
that extracted audio. ECHO runs its normal pipeline on them (Whistle, the Hinglish fallback, the parser,
Needle, the validated tool registry, the reply and speech). This module adds only the attention contract:

* PHANTOM announces every change of the selected person as a new *selection epoch* (``update``).
* An utterance is accepted only if it carries the current session and epoch, both when it arrives and again
  after it has been transcribed, right before a tool can be chosen (``gate``). Audio of a person who is no
  longer selected therefore can never reach a tool, even if the selection changes mid-transcription.
* A change of epoch also drops any confirmation ECHO was waiting for ("say yes to confirm"), so the next
  person cannot confirm the previous person's request.
* Routing pauses while PHANTOM reports the target as uncertain.
* Hands-free speech is acted on only when it addresses ECHO by name ("Echo, ..."): PHANTOM hears everything the
  selected person says, and ECHO must not turn ordinary conversation into actions. Checked on Whistle's text
  before the fallback model runs (measured EP.006: the Hinglish fallback can hallucinate commands from
  non-command English speech).

Selection is attention routing, not authentication: it decides whose extracted speech ECHO listens to.
Nothing here identifies a person. Audio is never written to disk.
"""
from __future__ import annotations

import base64
import threading
import time

import numpy as np

ROUTABLE_STATES = {"SELECTED", "TRACKING", "ACTIVE", "SILENT"}
MAX_SECONDS = 15.0


class PhantomBridge:
    def __init__(self, app) -> None:
        self.app = app
        self.lock = threading.Lock()
        self.session: str | None = None
        self.epoch = -1
        self.track: int | None = None
        self.method: str | None = None
        self.target_state = "NONE"
        self.updated_at: float | None = None
        self.stats = {"accepted": 0, "stale_on_arrival": 0, "stale_after_transcript": 0, "paused": 0, "busy": 0}
        self.last: dict | None = None

    # ------------------------------------------------------------------ attention
    def update(self, session: str, epoch: int, track: int | None, method: str | None, state: str) -> dict:
        with self.lock:
            changed = session != self.session or epoch != self.epoch
            self.session, self.epoch, self.track = str(session), int(epoch), (None if track is None else int(track))
            self.method, self.target_state, self.updated_at = method, str(state or "NONE").upper(), time.time()
        if changed:
            orch = self.app.orchestrator
            dropped = orch.pending is not None
            orch.pending = None  # a waiting "say yes" belongs to the previous selection
            if self.app.monitor.pending_enrollment is not None:
                self.app.monitor.pending_enrollment = None
                self.app.bus.publish("enrollment", None)
            self.app.bus.publish("phantom", self.public())
            return {**self.public(), "dropped_pending_confirmation": dropped}
        self.app.bus.publish("phantom", self.public())
        return self.public()

    def why_not(self, session: str, epoch: int) -> str | None:
        """None when an utterance of (session, epoch) may be routed now; otherwise the reason."""
        with self.lock:
            if self.session is None:
                return "no PHANTOM session is attached"
            if str(session) != self.session or int(epoch) != self.epoch:
                return f"stale: utterance from epoch {epoch}, the current selection is epoch {self.epoch}"
            if self.track is None:
                return "nobody is selected"
            if self.target_state not in ROUTABLE_STATES:
                return f"routing paused: target is {self.target_state}"
        return None

    def end(self, session: str) -> dict:
        with self.lock:
            if self.session == str(session):
                self.session, self.epoch, self.track, self.target_state = None, -1, None, "NONE"
        self.app.orchestrator.pending = None
        return self.public()

    def public(self) -> dict:
        return {"session": self.session, "epoch": self.epoch, "track": self.track, "method": self.method,
                "target_state": self.target_state, "updated_at": self.updated_at, "stats": dict(self.stats)}

    # ------------------------------------------------------------------ audio
    @staticmethod
    def decode(pcm_b64: str, sample_rate: int = 16000) -> np.ndarray:
        if int(sample_rate) != 16000:
            raise ValueError("PHANTOM sends 16 kHz mono float32")
        x = np.frombuffer(base64.b64decode(pcm_b64), dtype="<f4").astype(np.float32)
        if len(x) > MAX_SECONDS * 16000:
            raise ValueError(f"utterance longer than {MAX_SECONDS:.0f} s")
        if not np.isfinite(x).all():
            raise ValueError("non-finite samples")
        return x

    def utterance(self, body: dict) -> dict:
        session, epoch = body.get("session"), int(body.get("epoch", -2))
        reason = self.why_not(session, epoch)
        if reason:
            self.stats["paused" if reason.startswith("routing paused") else "stale_on_arrival"] += 1
            return {"routed": False, "reason": reason}
        x = self.decode(body["pcm_b64"], body.get("sample_rate", 16000))
        track = body.get("track")
        uid = str(body.get("utterance_id", ""))[:40]

        def gate(text: str) -> str | None:
            r = self.why_not(session, epoch)
            if r:
                self.stats["stale_after_transcript"] += 1
            return r

        out = self.app.orchestrator.handle_audio(x, "voice", f"PHANTOM extracted · track {track} · epoch {epoch} · {uid}", gate=gate,
                                                 require_wake=bool(body.get("require_wake", True)),
                                                 deny_channels=set() if body.get("allow_discord") else {"discord"},
                                                 asr=body.get("asr") or None)
        routed = not out.get("gated") and not out.get("ignored")
        if routed:
            self.stats["accepted"] += 1
        self.last = {"t": time.time(), "utterance_id": uid, "epoch": epoch, "track": track, "routed": routed,
                     "tool": out.get("tool"), "reply": out.get("reply")}
        if out.get("not_addressed"):
            self.stats["not_addressed"] = self.stats.get("not_addressed", 0) + 1
        reason = out.get("gate_reason") or ("not addressed to ECHO (no wake word)" if out.get("not_addressed") else
                                            "ignored by the self-echo guard" if out.get("ignored") else None)
        return {"routed": routed, "reason": reason, **out}

    def transcribe(self, body: dict) -> dict:
        """Transcription only (interim text, or the raw-mixture A/B). Never routes, never acts.
        Shares the speech model with the agent, so it answers busy instead of waiting."""
        x = self.decode(body["pcm_b64"], body.get("sample_rate", 16000))
        orch = self.app.orchestrator
        if not orch._lock.acquire(blocking=False):
            self.stats["busy"] += 1
            return {"busy": True}
        try:
            names = orch.refresh_vocabulary()
            stt = self.app.stt
            rec = stt.get(body.get("asr")) if body.get("asr") else stt.primary
            if rec is None:
                return {"error": f"speech backend {body.get('asr')!r} is not installed"}
            lang = "en" if rec is stt.primary else ("hi" if rec is stt.fallback else "en|hi")
            r = rec.transcribe(x, language=lang, keywords=["echo", *names])
            if body.get("fallback") and rec is stt.primary and stt.fallback is not None:
                h = self.app.stt.fallback.transcribe(x, language="hi", keywords=names)
                r = {**r, "fallback": {"text": h["text"], "ms": h["ms"], "label": h["label"], "language": h.get("language")}}
            return r
        finally:
            orch._lock.release()

    def phase(self) -> str:
        """What ECHO is doing now, read from the live trace of the command in progress (not inferred):
        TRANSCRIBING, THINKING, ACTION_EXECUTING, RESPONDING (speaking) or IDLE."""
        orch = self.app.orchestrator
        busy = orch._lock.locked()
        tr = orch.current_trace
        if busy and tr is not None and tr.steps:
            last = tr.steps[-1]["step"]
            if last == "VOICE INPUT":
                return "TRANSCRIBING"
            if last == "VALIDATED ARGUMENTS":
                return "ACTION_EXECUTING"
            if last == "RESULT":
                return "RESPONDING" if self.app.tts.speaking else "THINKING"
            return "THINKING"
        if busy:
            return "TRANSCRIBING"
        if self.app.tts.speaking:
            return "RESPONDING"
        return "IDLE"

    def state(self) -> dict:
        tts = self.app.tts
        end = getattr(tts, "last_end_mono", None)
        rules = [r.public() for r in self.app.rules.list()]
        active = [{"id": r.get("id"), "name": r.get("name"), "target": r.get("target_name"), "condition": r.get("condition"),
                   "active": r.get("active")} for r in rules if r.get("active") and not r.get("deleted")]
        return {"attention": self.public(), "speaking": bool(tts.speaking), "phase": self.phase(),
                "since_speech_end_s": None if end is None else round(time.monotonic() - end, 2),
                "pending_confirmation": self.app.orchestrator.pending is not None,
                "objects": [o["name"] for o in self.app.store.list_objects()],
                "watch_rules": active, "last": self.last, "asr_backends": self.app.stt.backends()}

    def select_asr(self, body: dict) -> dict:
        """Preload the speech backend PHANTOM will name in its utterances (so the first command does not pay the
        load time), and free optional backends that are no longer selected. Whistle always stays loaded."""
        name = body.get("backend") or "whistle"
        stt = self.app.stt
        rec = stt.get(name)
        if rec is None:
            return {"error": f"speech backend {name!r} is not installed", "asr_backends": stt.backends()}
        for other in stt.optional.values():
            if other is not rec and other.model is not None and not self.app.orchestrator._lock.locked():
                other.unload()
        if body.get("preload", True) and getattr(rec, "model", 1) is None:
            rec.load()
        return {"selected": name, "asr_backends": stt.backends()}
