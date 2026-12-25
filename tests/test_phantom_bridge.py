"""PHANTOM bridge (EP.006): epoch gating, pausing and transcription-only calls.

Speech recognition is stubbed here (unit tests never load a model): the stub returns a fixed transcript,
which is what lets these tests check the routing contract itself. The real-model path is exercised by
PHANTOM's integration benchmark.
"""
from __future__ import annotations

import base64

import numpy as np
from fastapi.testclient import TestClient


class StubWhistle:
    def __init__(self, text: str, on_call=None):
        self.text, self.on_call, self.calls = text, on_call, 0

    def transcribe(self, samples, language="en", keywords=None):
        self.calls += 1
        if self.on_call:
            self.on_call()
        return {"text": self.text, "language": "en", "model": "stub", "label": "STUB (test only)", "ms": 0.1}


def pcm(seconds=1.0, amp=0.1):
    t = np.arange(int(16000 * seconds)) / 16000
    return base64.b64encode((amp * np.sin(2 * np.pi * 220 * t)).astype("<f4").tobytes()).decode()


def setup(app, text):
    app.store.create_object("wallet")
    app.monitor.load_objects()
    app.stt.fallback = None
    app.stt.primary = StubWhistle(text)
    return app.phantom


def test_current_epoch_is_routed_and_acts(app):
    b = setup(app, "echo watch my wallet")
    b.update("s1", 3, 1, "mouse", "SELECTED")
    r = b.utterance({"session": "s1", "epoch": 3, "track": 1, "pcm_b64": pcm()})
    assert r["routed"] and r["tool"] == "create_watch_rule"
    assert any(x.public()["target_name"] == "wallet" for x in app.rules.list())


def test_stale_epoch_on_arrival_never_reaches_a_tool(app):
    b = setup(app, "echo stop watching my wallet")
    b.update("s1", 4, 2, "gesture", "SELECTED")
    r = b.utterance({"session": "s1", "epoch": 3, "track": 1, "pcm_b64": pcm()})
    assert not r["routed"] and "stale" in r["reason"]
    assert app.stt.primary.calls == 0 and app.store.tool_calls(5) == []


def test_selection_change_during_transcription_is_gated(app):
    b = setup(app, "echo watch my wallet")
    b.update("s1", 1, 1, "mouse", "SELECTED")
    app.stt.primary.on_call = lambda: b.update("s1", 2, 2, "mouse", "SELECTED")  # someone else selected mid-way
    r = b.utterance({"session": "s1", "epoch": 1, "track": 1, "pcm_b64": pcm()})
    assert not r["routed"] and r["gated"] and "stale" in r["reason"]
    assert r["transcript"] == "echo watch my wallet"   # it was heard, and deliberately not acted on
    assert not [x for x in app.rules.list() if x.public()["target_name"] == "wallet"]
    assert b.stats["stale_after_transcript"] == 1


def test_uncertain_target_pauses_routing(app):
    b = setup(app, "echo watch my wallet")
    b.update("s1", 1, 1, "mouse", "UNCERTAIN")
    r = b.utterance({"session": "s1", "epoch": 1, "track": 1, "pcm_b64": pcm()})
    assert not r["routed"] and "paused" in r["reason"]


def test_epoch_change_drops_a_pending_confirmation(app):
    b = setup(app, "x")
    b.update("s1", 1, 1, "mouse", "SELECTED")
    app.orchestrator.pending = {"kind": "needle", "tool": "delete_watch_rule", "args": {}, "t": 0, "source": "voice"}
    r = b.update("s1", 2, 2, "gesture", "SELECTED")
    assert r["dropped_pending_confirmation"] and app.orchestrator.pending is None


def test_transcribe_only_never_acts(app):
    b = setup(app, "echo watch my wallet")
    r = b.transcribe({"pcm_b64": pcm()})
    assert r["text"] == "echo watch my wallet"
    assert app.store.tool_calls(5) == [] and not [x for x in app.rules.list() if x.public()["target_name"] == "wallet"]


def test_rejects_bad_audio(app):
    b = setup(app, "x")
    b.update("s1", 1, 1, "mouse", "SELECTED")
    import pytest
    with pytest.raises(ValueError):
        b.utterance({"session": "s1", "epoch": 1, "pcm_b64": pcm(16.0)})
    with pytest.raises(ValueError):
        b.decode(pcm(), sample_rate=48000)


def test_http_endpoints_and_host_guard(app):
    from backend.app import create_app
    setup(app, "echo watch my wallet")
    with TestClient(create_app(app, start=False), base_url="http://127.0.0.1:8765") as c:
        assert c.post("/api/phantom/attention", json={"session": "s9", "epoch": 1, "track": 2, "method": "mouse",
                                                       "state": "SELECTED"}).json()["epoch"] == 1
        r = c.post("/api/phantom/utterance", json={"session": "s9", "epoch": 1, "track": 2, "pcm_b64": pcm()}).json()
        assert r["routed"] and r["tool"] == "create_watch_rule"
        st = c.get("/api/phantom/state").json()
        assert st["attention"]["track"] == 2 and any(w["target"] == "wallet" for w in st["watch_rules"])
        assert c.post("/api/phantom/utterance", json={"session": "s9", "epoch": 0, "pcm_b64": pcm()}).json()["routed"] is False
        assert c.post("/api/phantom/end", json={"session": "s9"}).json()["session"] is None
    with TestClient(create_app(app, start=False), base_url="http://evil.example") as c:
        assert c.get("/api/phantom/state").status_code == 403


def test_phase_is_read_from_the_live_trace(app):
    b = setup(app, "echo watch my wallet")
    b.update("s1", 1, 1, "mouse", "SELECTED")
    seen = []
    app.stt.primary.on_call = lambda: seen.append(b.phase())   # called while Whistle is running
    assert b.phase() == "IDLE"
    b.utterance({"session": "s1", "epoch": 1, "track": 1, "pcm_b64": pcm()})
    assert seen == ["TRANSCRIBING"]
    assert b.state()["phase"] in ("IDLE", "RESPONDING")   # RESPONDING only if the test machine's TTS is speaking


def test_hands_free_speech_needs_the_wake_word(app):
    b = setup(app, "keep protecting my wallet")             # no "echo": ordinary conversation
    b.update("s1", 1, 1, "mouse", "SELECTED")
    r = b.utterance({"session": "s1", "epoch": 1, "track": 1, "pcm_b64": pcm()})
    assert not r["routed"] and r.get("not_addressed") and r["tool"] is None
    assert not [x for x in app.rules.list() if x.public()["target_name"] == "wallet"]
    from backend.agent.orchestrator import addressed_to_echo
    assert addressed_to_echo("Echo, keep protecting SpongeBob.") and addressed_to_echo("hey echo watch my wallet")
    assert not addressed_to_echo("I told my friend to watch the wallet, echo that later")
