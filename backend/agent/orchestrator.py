"""The agent loop for one instruction, with a visible trace.

    VOICE INPUT -> TRANSCRIPT -> TOOL SELECTION -> VALIDATED ARGUMENTS -> EXECUTION -> RESULT

Speech: Whistle (English, 16.9 MB) first. If the deterministic parser cannot
map Whistle's text to a tool, and the Hinglish fallback is installed, the same
audio is transcribed again by Whisper small (local, int8). Both attempts are
shown in the trace. Audio is never written to disk and never sent anywhere.

Routing (settings.agent.router):
  parser-first  parser, then Needle when the parser has no intent (default)
  needle-first  Needle, then the parser when Needle refuses or is unsure
  parser-only / needle-only  for evaluation
Every proposed call is validated by the tool registry before it runs.

Safety: ECHO's own speech is dropped at the microphone (half-duplex), and as a
second guard a transcript that matches what ECHO just said is ignored.
"""
from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from difflib import SequenceMatcher

import numpy as np

from ..core import clock
from ..notifications import personality
from .parser import WAKE, CommandParser, Parsed, cue_words, normalize, polarity
from .tools import Ctx, Outcome

log = logging.getLogger("echo.agent")

# tools whose meaning is the opposite of a spoken start / stop verb (Needle must never be followed into them)
STARTS = {"create_watch_rule", "resume_watch_rule"}
STOPS = {"delete_watch_rule", "pause_watch_rule"}
VERIFY_TOOLS = STARTS | STOPS   # rule changes whose polarity a misheard word can invert (issue #2)
# the wake word, as recognisers write it; two in one utterance mean two commands (a second voice leaking in) or a
# recogniser looping, so a rule change in such a transcript is not acted on (issue #2)
WAKE_ANY = re.compile(r"\b(?:echo|eco|ecco|ekko|eko)\b|इको|ईको|एको|इक्को")

YES = re.compile(r"^(yes|yeah|yep|haan|haa|ha|han|ji|ok|okay|confirm|confirmed|do it|kar do|theek hai|sure|correct|first one|pehla)\b")
NO = re.compile(r"^(no|nope|nahi|nahin|na|cancel|mat karo|stop|rehne do)\b")
ORDINAL = {"first": 0, "pehla": 0, "one": 0, "second": 1, "doosra": 1, "dusra": 1, "two": 1, "third": 2, "teesra": 2, "three": 2}


WAKE = re.compile(r"\b(echo|eko|ecco|eco|ekko|ekho)\b")
WAKE_DEVANAGARI = {"इको", "ईको", "एको", "इक्को", "ऐको", "एक्को"}


def addressed_to_echo(text: str) -> bool:
    """The wake word within the first three words of the transcript (Latin, or Devanagari from a multilingual model)."""
    words = re.sub(r"[^a-z\u0900-\u097f ]+", " ", (text or "").lower()).split()[:3]
    return bool(WAKE.search(" ".join(words))) or any(w in WAKE_DEVANAGARI for w in words)


class Trace:
    def __init__(self, bus, source: str) -> None:
        self.id = uuid.uuid4().hex[:10]
        self.bus = bus
        self.source = source
        self.t0 = time.perf_counter()
        self.steps: list[dict] = []
        self.bus.publish("trace", {"id": self.id, "source": source, "t": clock.now(), "start": True})

    def step(self, name: str, status: str = "done", **data) -> dict:
        s = {"step": name, "status": status, "at_ms": round((time.perf_counter() - self.t0) * 1000, 1), **data}
        self.steps.append(s)
        self.bus.publish("trace", {"id": self.id, "source": self.source, **s})
        return s

    @property
    def total_ms(self) -> float:
        return round((time.perf_counter() - self.t0) * 1000, 1)


class Orchestrator:
    def __init__(self, app) -> None:
        self.app = app
        self.parser = CommandParser()
        self.pending: dict | None = None         # waiting for yes/no: {"kind": "needle"|"registry", ...}
        self._lock = threading.Lock()
        self._deny_channels: set[str] = set()
        self.last_trace: list[dict] = []
        self.current_trace: Trace | None = None  # the command being handled now (read by the PHANTOM bridge)

    # ------------------------------------------------------------------ vocabulary
    def refresh_vocabulary(self) -> list[str]:
        objs = self.app.store.list_objects()
        self.parser.set_objects([(o["name"], o.get("aliases") or []) for o in objs])
        return [o["name"] for o in objs]

    # ------------------------------------------------------------------ audio entry
    def handle_audio(self, samples: np.ndarray, source: str = "voice", how: str = "push-to-talk", gate=None,
                     require_wake: bool = False, deny_channels: set[str] | None = None, asr: str | None = None) -> dict:
        """deny_channels: alert channels this input may not add to a rule (PHANTOM demo: Discord unless enabled).
        asr: speech backend to use instead of Whistle (+ fallback), e.g. "whisper-turbo" (PHANTOM Fusion's selector)."""
        with self._lock:
            self._deny_channels = set(deny_channels or ())
            try:
                return self._handle_audio(samples, source, how, gate, require_wake, asr)
            finally:
                self._deny_channels = set()

    def _handle_audio(self, samples, source, how, gate, require_wake, asr=None) -> dict:
        """gate: optional callable(transcript) -> reason | None, checked after transcription and before any tool
        is chosen. A reason stops the utterance there (used by the PHANTOM bridge for stale selections).
        require_wake: hands-free input (PHANTOM) is acted on only if the transcript of the recogniser in use (``asr``,
        else Whistle) addresses ECHO by name in its first words; otherwise nothing else runs (no fallback, no router)."""
        if True:  # the caller (handle_audio) holds self._lock
            tr = Trace(self.app.bus, source)
            self.current_trace = tr
            dur = len(samples) / 16000
            rms = float(np.sqrt(np.mean(np.square(samples)))) if len(samples) else 0.0
            tr.step("VOICE INPUT", duration_s=round(dur, 2), rms=round(rms, 4), capture=how, stored_on_disk=False)
            if rms < 0.002:
                tr.step("TRANSCRIPT", status="failed", error="audio too quiet")
                return self._finish(tr, None, None, "voice", reply=("Kuch sunai nahi diya." if self.app.settings.voice.personality in ("hinglish", "echo_bro")
                                                                    else "I didn't hear anything."), speak=True)
            names = self.refresh_vocabulary()
            stt = self.app.stt
            rec = stt.get(asr) if asr else stt.default()
            note = None
            if rec is None:
                rec, note = stt.primary, f"requested speech backend {asr!r} is not installed; used Whistle"
            lang = "en" if rec is stt.primary else ("hi" if rec is stt.fallback else "en|hi")
            try:
                w = rec.transcribe(samples, language=lang, keywords=["echo", *names])
            except Exception as exc:
                tr.step("TRANSCRIPT", status="failed", model=getattr(rec, "label", None), error=f"{type(exc).__name__}: {exc}"[:300])
                return self._finish(tr, None, None, "voice", reply="Speech recognition failed.", speak=True)
            rec_name = getattr(rec, "name", "whistle")
            self.app.metrics.lat(f"{rec_name}_ms" if rec is not stt.primary else "whistle_ms").add(w["ms"])
            tr.step("TRANSCRIPT", model=w["label"], text=w["text"], ms=w["ms"], language=w.get("language") or lang,
                    **({"note": note} if note else {}), **({"lang_probs": w["lang_probs"]} if w.get("lang_probs") else {}),
                    **({"no_speech_prob": w["no_speech_prob"]} if "no_speech_prob" in w else {}))
            if self._is_echo(w["text"]):
                tr.step("RESULT", status="ignored", reason="transcript matches ECHO's own last reply (self-echo guard)")
                return {"ignored": True, "trace": tr.steps}
            if require_wake and not addressed_to_echo(w["text"]):
                tr.step("RESULT", status="ignored", reason="not addressed to ECHO (hands-free input needs the wake word)")
                self.last_trace = tr.steps
                return {"trace_id": tr.id, "ignored": True, "not_addressed": True, "transcript": w["text"],
                        "stt_model": rec_name, "trace": tr.steps, "tool": None, "reply": None}
            text = w["text"]
            parsed = self.parser.parse(text)
            stt_model = rec_name
            retry = parsed.question is None or parsed.intent == "polarity-unclear"
            if rec is stt.primary and not parsed.ok and retry and stt.fallback is not None and not self._yes_no(text):
                try:
                    h = stt.fallback.transcribe(samples, language="hi", keywords=names)
                    self.app.metrics.lat("whisper_fallback_ms").add(h["ms"])
                    hp = self.parser.parse(h["text"])
                    tr.step("TRANSCRIPT", model=h["label"], text=h["text"], ms=h["ms"], language=h.get("language"),
                            reason="Whistle text did not map to a command; retried with the local Hinglish fallback")
                    if hp.ok or hp.question or self._yes_no(h["text"]):
                        text, parsed, stt_model = h["text"], hp, "whisper-small"
                except Exception as exc:
                    tr.step("TRANSCRIPT", status="failed", model="whisper-small", error=f"{type(exc).__name__}: {exc}")
            if parsed.ok and parsed.tool in VERIFY_TOOLS and len(WAKE_ANY.findall(text.lower())) >= 2:
                tr.step("SAFEGUARD", rule="more than one wake word", text=text,
                        reason="two commands or a repeating transcript: a rule change is not guessed from it")
                return self._finish(tr, None, None, source, speak=source == "voice", text=text, stt_model=stt_model,
                                    router="safeguard", reply="I heard more than one command. Please say it again, one at a time.")
            if rec is stt.primary and stt_model == "whistle" and parsed.ok and parsed.tool in VERIFY_TOOLS \
                    and stt.fallback is not None:
                # Issue #2: Whistle can confidently hear "stop" as "start". A rule change it heard is acted on only if
                # a second recogniser (Whisper small) reads the same action on the same object; otherwise ask.
                try:
                    h = stt.fallback.transcribe(samples, language="hi", keywords=names)
                    self.app.metrics.lat("whisper_fallback_ms").add(h["ms"])
                    hp = self.parser.parse(h["text"])
                    agree = hp.ok and hp.tool == parsed.tool and \
                        (hp.args or {}).get("object_name") == (parsed.args or {}).get("object_name")
                    tr.step("VERIFY", model=h["label"], text=h["text"], ms=h["ms"], tool=hp.tool, agrees=agree,
                            reason="rule changes heard by Whistle are re-checked by a second recogniser")
                    if not agree:
                        return self._finish(tr, None, None, source, speak=source == "voice", text=text, stt_model=stt_model,
                                            router="verification",
                                            reply="I'm not sure whether you said start or stop. Please say it again.")
                except Exception as exc:
                    tr.step("VERIFY", status="failed", model="whisper-small", error=f"{type(exc).__name__}: {exc}"[:300])
                    return self._finish(tr, None, None, source, speak=source == "voice", text=text, stt_model=stt_model,
                                        router="verification", reply="I couldn't double-check that. Please say it again.")
            if gate is not None:
                reason = gate(text)
                if reason:
                    tr.step("RESULT", status="ignored", reason=reason)
                    self.last_trace = tr.steps
                    return {"trace_id": tr.id, "gated": True, "gate_reason": reason, "transcript": text,
                            "stt_model": stt_model, "trace": tr.steps, "tool": None, "reply": None}
            out = self._route(tr, text, parsed, source, None, stt_model)
            out.setdefault("transcript", text)
            out.setdefault("stt_model", stt_model)
            return out

    # ------------------------------------------------------------------ text entry
    def handle_text(self, text: str, source: str = "text", user_ref: str | None = None) -> dict:
        with self._lock:
            tr = Trace(self.app.bus, source)
            self.current_trace = tr
            tr.step("TRANSCRIPT", model="typed" if source != "discord" else "discord message", text=text, ms=0)
            self.refresh_vocabulary()
            return self._route(tr, text, self.parser.parse(text), source, user_ref, None)

    # ------------------------------------------------------------------ routing
    def _yes_no(self, text: str) -> str | None:
        t = WAKE.sub("", normalize(text)).strip()
        if YES.match(t):
            return "yes"
        if NO.match(t):
            return "no"
        return None

    def _is_echo(self, text: str) -> bool:
        last = self.app.tts.last_text
        if not last or not text:
            return False
        if time.monotonic() - (self.app.tts.last_end_mono or 0) > 4.0 and not self.app.tts.speaking:
            return False
        # ECHO may have spoken Devanagari; Whistle hears it in Latin letters, so compare with the romanized form too
        forms = [last, getattr(self.app.tts, "last_text_roman", None)]
        return any(SequenceMatcher(None, normalize(text), normalize(f)).ratio() > 0.6 for f in forms if f)

    def _route(self, tr: Trace, text: str, parsed: Parsed, source: str, user_ref: str | None, stt_model: str | None) -> dict:
        ctx = Ctx(source=source, user_ref=user_ref, transcript=text)
        # pending confirmation / enrollment choice?
        yn = self._yes_no(text)
        mon = self.app.monitor
        if mon.pending_enrollment is not None and source != "discord":
            t = normalize(text)
            pick = next((v for k, v in ORDINAL.items() if re.search(rf"\b{k}\b", t)), None)
            if yn == "yes" or (pick is not None and re.search(r"\b(one|box|wala|this|that)\b", t)):
                idx = pick or 0
                tr.step("TOOL SELECTION", router="confirmation", tool="register_object (confirm)", candidate=idx)
                res = mon.confirm_enrollment(mon.pending_enrollment["id"], candidate=idx)
                tr.step("EXECUTION", ok="error" not in res)
                reply = res.get("error") or personality.reply("enrolled", self.app.settings.voice.personality, name=res.get("name"))
                self.app.bus.publish("enrollment", None)
                return self._finish(tr, "register_object", res, source, reply=reply, speak=source == "voice")
            if yn == "no":
                mon.pending_enrollment = None
                self.app.bus.publish("enrollment", None)
                tr.step("TOOL SELECTION", router="confirmation", tool=None, decision="cancelled enrollment")
                return self._finish(tr, None, None, source, reply="Okay, cancelled.", speak=source == "voice")
        if self.pending is not None and yn is not None:
            p, self.pending = self.pending, None
            if time.time() - p["t"] > 120 or p["source"] != source:
                tr.step("TOOL SELECTION", router="confirmation", decision="expired")
                return self._finish(tr, None, None, source, reply="That request expired. Please say it again.", speak=source == "voice")
            if yn == "no":
                tr.step("TOOL SELECTION", router="confirmation", decision="cancelled")
                return self._finish(tr, None, None, source, reply="Okay, cancelled.", speak=source == "voice")
            tr.step("TOOL SELECTION", router="confirmation", tool=p["tool"], decision="confirmed by user")
            if p["kind"] == "registry":
                out = self.app.registry.confirm(p["token"], source)
                return self._after_exec(tr, out, text, source, user_ref, stt_model, "confirmation")
            ctx.confirmed = True
            return self._execute(tr, p["tool"], p["args"], ctx, text, stt_model, "needle (confirmed)")

        mode = self.app.settings.agent.router
        names = sorted({name for _, name in self.parser.vocab})
        cands = []
        if mode in ("parser-first", "parser-only"):
            cands.append({"router": "parser", "tool": parsed.tool, "args": parsed.args, "intent": parsed.intent, "question": parsed.question})
            if parsed.ok:
                tr.step("TOOL SELECTION", router="deterministic parser", tool=parsed.tool, intent=parsed.intent, candidates=cands)
                return self._execute(tr, parsed.tool, parsed.args, ctx, text, stt_model, "parser")
            if parsed.question:
                tr.step("TOOL SELECTION", router="deterministic parser", tool=parsed.tool, decision="clarify", question=parsed.question)
                return self._finish(tr, None, None, source, reply=parsed.question, speak=source == "voice", text=text, stt_model=stt_model,
                                    router="parser", candidates=cands)
            if mode == "parser-only":
                return self._unknown(tr, text, source, stt_model, cands)
        nr = self._needle(text, names)
        if nr is not None:
            cands.append({"router": "needle", "tool": nr.get("tool"), "args": nr.get("args"), "confidence": nr.get("confidence"),
                          "decision": nr.get("decision"), "ms": nr.get("ms")})
        if nr and nr.get("ok"):
            self.app.metrics.lat("needle_ms").add(nr["ms"])
            nt = normalize(text)
            pol, cues = polarity(nt), cue_words(nt)
            if (nr.get("tool") in STOPS and (pol in ("start", "both") or "start" in cues)) or \
                    (nr.get("tool") in STARTS and (pol in ("stop", "both") or "stop" in cues)):
                # e.g. "start watching" routed by the model to delete_watch_rule: never act on, or offer, the opposite
                tr.step("TOOL SELECTION", router="Needle 3 (35 MB)", tool=nr["tool"], confidence=nr["confidence"], ms=nr["ms"],
                        decision=f"rejected: contradicts the spoken verb ({pol or '/'.join(sorted(cues))})", candidates=cands)
                return self._finish(tr, None, None, source, reply="I'm not sure whether you said start or stop. Please say it again.",
                                    speak=source == "voice", text=text, stt_model=stt_model, router="needle", candidates=cands)
            on = (nr.get("args") or {}).get("object_name")
            if on and nr.get("tool") != "register_object" and not self.app.store.resolve_object(on):
                tr.step("TOOL SELECTION", router="Needle 3 (35 MB)", tool=nr["tool"], confidence=nr["confidence"], ms=nr["ms"],
                        decision=f"rejected: {on!r} is not a registered object", candidates=cands)
                return self._finish(tr, None, None, source, reply=personality.reply("not_registered", self.app.settings.voice.personality, name=on),
                                    speak=source == "voice", text=text, stt_model=stt_model, router="needle", candidates=cands)
            if nr["decision"] == "execute":
                tr.step("TOOL SELECTION", router="Needle 3 (35 MB)", tool=nr["tool"], confidence=nr["confidence"], ms=nr["ms"],
                        decision="execute", candidates=cands)
                return self._execute(tr, nr["tool"], nr["args"], ctx, text, stt_model, "needle")
            if nr["decision"] == "confirm" and nr.get("tool") and source != "discord":
                self.pending = {"kind": "needle", "tool": nr["tool"], "args": nr["args"], "t": time.time(), "source": source}
                q = f"Did you mean {nr['tool'].replace('_', ' ')} {self._argtext(nr['args'])}? Say yes or no."
                tr.step("TOOL SELECTION", router="Needle 3 (35 MB)", tool=nr["tool"], confidence=nr["confidence"], ms=nr["ms"],
                        decision="ask for confirmation (confidence below execute threshold)", candidates=cands)
                return self._finish(tr, None, None, source, reply=q, speak=source == "voice", text=text, stt_model=stt_model,
                                    router="needle", candidates=cands)
        if mode == "needle-first":
            cands.insert(0, {"router": "parser", "tool": parsed.tool, "args": parsed.args, "question": parsed.question})
            if parsed.ok:
                tr.step("TOOL SELECTION", router="deterministic parser (after Needle)", tool=parsed.tool, candidates=cands)
                return self._execute(tr, parsed.tool, parsed.args, ctx, text, stt_model, "parser")
            if parsed.question:
                tr.step("TOOL SELECTION", router="deterministic parser", decision="clarify", question=parsed.question, candidates=cands)
                return self._finish(tr, None, None, source, reply=parsed.question, speak=source == "voice", text=text, stt_model=stt_model)
        return self._unknown(tr, text, source, stt_model, cands)

    def _needle(self, text: str, names: list[str]) -> dict | None:
        if self.app.settings.agent.router == "parser-only" or self.app.needle is None:
            return None
        try:
            return self.app.needle.route(text, names)
        except Exception as exc:
            log.exception("needle failed")
            return {"ok": False, "error": str(exc)}

    @staticmethod
    def _argtext(args: dict | None) -> str:
        if not args:
            return ""
        return "(" + ", ".join(f"{k}={v}" for k, v in args.items() if k != "channels") + ")"

    def _unknown(self, tr: Trace, text: str, source: str, stt_model, cands) -> dict:
        tr.step("TOOL SELECTION", status="failed", decision="no tool selected", candidates=cands)
        q = ("Try: 'where is my wallet', 'watch my wallet and tell me on Discord', 'what changed today'.")
        reply = personality.reply("clarify", self.app.settings.voice.personality, question=q)
        return self._finish(tr, None, None, source, reply=reply, speak=source == "voice", text=text, stt_model=stt_model, candidates=cands)

    def _execute(self, tr: Trace, tool: str, args: dict, ctx: Ctx, text: str, stt_model, router: str) -> dict:
        if self._deny_channels and tool == "create_watch_rule":
            asked = list((args or {}).get("channels") or ["local", "voice"])
            kept = [c for c in asked if c not in self._deny_channels] or ["local", "voice"]
            if kept != asked:
                tr.step("POLICY", removed=[c for c in asked if c not in kept],
                        reason="alert channel not enabled for this input (PHANTOM demo: Discord is off unless enabled)")
            args = {**(args or {}), "channels": kept}
        valid, err = self.app.registry.validate(tool, args)
        if err:
            tr.step("VALIDATED ARGUMENTS", status="failed", tool=tool, raw=args, error=err)
            return self._finish(tr, tool, {"error": err}, ctx.source, reply=f"I couldn't use those arguments: {err}", speak=ctx.source == "voice",
                                text=text, stt_model=stt_model, router=router, args=args, ok=False)
        tr.step("VALIDATED ARGUMENTS", tool=tool, args=valid.model_dump(), schema=self.app.registry.specs[tool].args.__name__)
        out = self.app.registry.execute(tool, args, ctx)
        return self._after_exec(tr, out, text, ctx.source, ctx.user_ref, stt_model, router)

    def _after_exec(self, tr: Trace, out: Outcome, text, source, user_ref, stt_model, router) -> dict:
        if out.needs_confirmation:
            self.pending = {"kind": "registry", "token": out.needs_confirmation, "tool": out.tool, "t": time.time(), "source": source}
            tr.step("EXECUTION", status="waiting", tool=out.tool, reason="consequential action: needs confirmation")
            reply = f"This will {out.tool.replace('_', ' ')} {self._argtext(out.args)}. Say yes to confirm."
            return self._finish(tr, out.tool, {"needs_confirmation": out.needs_confirmation}, source, reply=reply, speak=source == "voice",
                                text=text, stt_model=stt_model, router=router, args=out.args, ok=False, confirm_token=out.needs_confirmation)
        tr.step("EXECUTION", status="done" if out.ok else "failed", tool=out.tool, ms=out.duration_ms, error=out.error)
        res = out.result if isinstance(out.result, dict) else {"value": out.result}
        reply = (res or {}).get("reply") or out.error or "Done."
        if out.error and "privacy" in out.error:
            reply = "Privacy mode is on, so camera features are paused."
        return self._finish(tr, out.tool, res, source, reply=reply, speak=source == "voice", text=text, stt_model=stt_model,
                            router=router, args=out.args, ok=out.ok, user_ref=user_ref, error=out.error)

    def _finish(self, tr: Trace, tool, result, source, reply: str, speak: bool = False, text=None, stt_model=None, router=None,
                candidates=None, args=None, ok=True, user_ref=None, error=None, confirm_token=None) -> dict:
        speak = speak or (source in ("text", "dashboard") and self.app.settings.agent.speak_text_replies)
        spoke = False
        if speak and reply:
            spoke = self.app.tts.speak(reply)
        tr.step("RESULT", ok=ok, reply=reply, spoken=spoke, total_ms=tr.total_ms)
        public = {k: v for k, v in (result or {}).items() if k not in ("proposal",)} if isinstance(result, dict) else result
        try:
            self.app.store.log_tool_call({"t": clock.now(), "source": source, "user_ref": user_ref, "instruction": text, "transcript": text,
                                          "stt_model": stt_model, "router": router, "candidates": candidates, "selected": tool,
                                          "arguments": args, "result": _jsonable(public), "ok": ok and tool is not None, "error": error,
                                          "duration_ms": tr.total_ms, "trace": tr.steps})
        except Exception:
            log.exception("tool call log failed")
        self.last_trace = tr.steps
        self.app.metrics.lat("command_total_ms").add(tr.total_ms)
        return {"trace_id": tr.id, "tool": tool, "ok": ok, "reply": reply, "result": result, "trace": tr.steps,
                "confirm_token": confirm_token, "error": error}


def _jsonable(x, depth: int = 0):
    if depth > 6:
        return None
    if isinstance(x, dict):
        return {str(k): _jsonable(v, depth + 1) for k, v in x.items() if not (isinstance(v, str) and v.startswith("data:image"))}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v, depth + 1) for v in x[:50]]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)
