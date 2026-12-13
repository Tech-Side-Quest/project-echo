"""Speech layer: normalization (facts unchanged), ECHO BRO templates, and the speech worker (queue, no overlap,
cancel, mic gate, fallback). No model is loaded and nothing is played: a FakeEngine returns a SYNTHETIC tone and the
player is injected."""
import threading
import time

import numpy as np
import pytest

from backend.audio.speech import engines as E
from backend.audio.speech.normalize import normalize, spoken_time
from backend.audio.speech.service import SpeechService
from backend.config import VoiceSettings
from backend.notifications import personality


# ----------------------------------------------------------------------------- normalization
@pytest.mark.parametrize("h,m,ampm,want", [(8, 35, "PM", "eight thirty-five PM"), (20, 5, None, "eight oh five PM"),
                                            (0, 0, None, "twelve AM"), (12, 0, None, "twelve PM")])
def test_spoken_time(h, m, ampm, want):
    assert spoken_time(h, m, ampm) == want


def test_native_mixed_keeps_facts_and_strips_emoji():
    n = normalize("Bhai, wallet gayab hai 💀. Last seen at 8:35 PM.", "native_mixed")
    assert "💀" not in n.text
    assert "wallet" in n.text                              # object name kept in English
    assert "eight thirty-five PM" in n.text                # the time is the same time, only spelled out
    assert "गायब" in n.text and n.text.rstrip().endswith(".")


def test_english_sentences_get_english_numbers():
    n = normalize("Your wallet was last seen 2 minutes ago.", "native_mixed")
    assert "two minutes ago" in n.text


def test_roman_profile_has_no_devanagari():
    n = normalize("भाई, कैमरा disconnect हो गया। अब मैं literally अंधा हूँ।", "roman")
    assert not any("ऀ" <= c <= "ॿ" for c in n.text)
    assert "camera" in n.text.lower() or "kaimra" in n.text.lower()


def test_time_without_ampm_keeps_the_next_word_separate():
    n = normalize("Coke 20:05 pe desk se gayab hua (zone A)!!!", "native_mixed")
    assert "eight oh five PM पे" in n.text and ", !" not in n.text and n.text.endswith("!")
    assert "AM" not in normalize("Meeting at 10:15 Amsterdam time", "roman").text.split("AM ")[-1][:3]


def test_pronunciation_override_is_whole_word_and_first():
    n = normalize("Coke near the cokebottle", "native_mixed", {"coke": "कोक"})
    assert "कोक" in n.text and "cokebottle" in n.text


def test_normalization_never_invents_numbers():
    for text in ["Wallet 3 baar move hua.", "Last seen at 7:42 PM near the laptop.", "Camera 10 seconds se offline hai."]:
        n = normalize(text, "native_mixed")
        assert not any(c.isdigit() for c in n.text)            # digits are spelled out ...
    assert "seven forty-two PM" in normalize("Last seen at 7:42 PM.", "native_mixed").text   # ... to the same value


# ----------------------------------------------------------------------------- ECHO BRO
def test_echo_bro_spoken_line_only_uses_known_facts():
    facts = {"name": "wallet", "zone": None, "near": None, "last_seen_clock": None}
    for seed in range(20):
        line = personality.spoken_line("object_missing", facts, seed=str(seed))
        assert "{" not in line and "None" not in line
        assert "wallet" in line.lower() or "वॉलेट" in line


def test_last_seen_time_is_spoken_only_when_enabled_and_known():
    facts = {"name": "wallet", "zone": "desk", "near": "laptop", "last_seen_clock": "8:35 PM"}
    for s in range(20):
        assert "PM" not in personality.spoken_line("object_missing", facts, seed=str(s))
        assert personality.spoken_line("object_missing", facts, seed=str(s), speak_last_seen=True).endswith("Last seen, 8:35 PM.")
        no_time = personality.spoken_line("object_missing", {**facts, "last_seen_clock": None}, seed=str(s), speak_last_seen=True)
        assert "Last seen" not in no_time                       # never an invented time


def test_echo_bro_never_accuses_anyone():
    facts = {"name": "coke", "zone": "desk", "near": "laptop", "last_seen_clock": "8:35 PM"}
    bad = ("stole", "chor", "चोर", "चुराया", "thief", "churaya", "liya kisne", "किसने लिया")
    for kind in ("object_missing", "object_moved", "object_reappeared"):
        for s in range(30):
            line = personality.spoken_line(kind, facts, seed=str(s)) or ""
            assert not any(b in line.lower() for b in bad), line


def test_render_keeps_facts_for_echo_bro():
    facts = {"name": "wallet", "state": "CONFIRMED_MISSING", "zone": "desk", "last_seen": "20:35:00", "last_seen_clock": "8:35 PM",
             "last_seen_ago": "2 min ago", "confidence_note": "", "near": None}
    msg = personality.render("object_missing", "echo_bro", facts, seed="1")
    assert "spoken" in msg and msg["spoken"]
    assert "wallet" in msg["text"].lower() and "20:35:00" in msg["facts_text"]     # facts block is personality-independent


# ----------------------------------------------------------------------------- speech worker
class FakeEngine(E.TTSEngine):
    """SYNTHETIC: a 440 Hz tone whose length follows the text. Not a voice."""
    key, label, backend, sample_rate, default_profile = "fake", "Fake", "test", 16000, "native_mixed"

    def __init__(self, fail=False, delay=0.0):
        super().__init__()
        self.voices, self.default_voice, self.fail, self.delay, self.calls = ["v"], "v", fail, delay, []

    def synth(self, text, voice=None, speed=1.0, seed=0):
        if self.fail:
            raise RuntimeError("boom")
        self.calls.append(text)
        time.sleep(self.delay)
        n = int(self.sample_rate * 0.02 * max(1, len(text) // 10))
        return 0.1 * np.sin(np.arange(n) * 2 * np.pi * 440 / self.sample_rate).astype(np.float32)


class Recorder:
    def __init__(self, hold=0.0):
        self.active = 0
        self.max_active = 0
        self.played = []
        self.hold = hold
        self.lock = threading.Lock()

    def __call__(self, audio, sr, cancel):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        t_end = time.monotonic() + self.hold
        while time.monotonic() < t_end and not cancel.is_set():
            time.sleep(0.005)
        with self.lock:
            self.active -= 1
            self.played.append(len(audio))


def make_service(tmp_path, player, engine=None, **voice):
    s = VoiceSettings(**({"tts_engine": "macos", "muted": False} | voice))
    svc = SpeechService(s, tmp_path, player=player)
    svc.fallback = engine or FakeEngine()          # stands in for macOS say so no audio is produced
    return svc


def test_alerts_queue_and_never_overlap(tmp_path):
    rec = Recorder(hold=0.03)
    svc = make_service(tmp_path, rec)
    for i in range(4):
        svc.speak(f"Alert number {i}. Second sentence here.", source="alert")
    assert svc.speaking                                  # mic gate closes immediately, before synthesis
    deadline = time.monotonic() + 5
    while svc._busy and time.monotonic() < deadline:
        time.sleep(0.01)
    assert rec.max_active == 1                           # one utterance at a time
    assert len(svc.history) == 4
    svc.shutdown()


def test_speaking_gate_holds_for_tail_then_opens(tmp_path):
    svc = make_service(tmp_path, Recorder())
    svc.speak("Done bhai.", wait=True)
    assert svc.speaking                                  # still inside the room-echo tail
    time.sleep(0.6)
    assert not svc.speaking
    svc.shutdown()


def test_reply_cancels_current_speech(tmp_path):
    rec = Recorder(hold=2.0)
    svc = make_service(tmp_path, rec)
    svc.speak("A long alert that would take a while.", source="alert")
    time.sleep(0.15)
    t0 = time.monotonic()
    svc.speak("Haan bhai.", source="reply", wait=True)
    assert time.monotonic() - t0 < 2.5                    # did not wait for the first one to finish
    assert svc.last["original"] == "Haan bhai."
    svc.shutdown()


def test_barge_in_stop_opens_mic_immediately(tmp_path):
    svc = make_service(tmp_path, Recorder(hold=2.0))
    svc.speak("Something long.", source="alert")
    time.sleep(0.1)
    svc.stop(barge_in=True)
    deadline = time.monotonic() + 3
    while svc._busy and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not svc.speaking
    svc.shutdown()


def test_neural_failure_falls_back_and_is_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "make", lambda key, voice=None: FakeEngine(fail=True))
    rec = Recorder()
    svc = make_service(tmp_path, rec, tts_engine="kokoro")
    svc.speak("Bhai, wallet gayab hai.", wait=True)
    assert svc.last["fallback"] is True and svc.fallbacks == 1
    assert rec.played                                    # the alert was still spoken
    svc.shutdown()


def test_cache_serves_repeat_utterance(tmp_path):
    eng = FakeEngine()
    svc = make_service(tmp_path, Recorder(), engine=eng)
    svc.speak("Case closed.", wait=True)
    svc.speak("Case closed.", wait=True)
    assert len(eng.calls) == 1 and svc.last["cached"] is True
    svc.shutdown()


def test_muted_says_nothing(tmp_path):
    rec = Recorder()
    svc = make_service(tmp_path, rec, muted=True)
    assert svc.speak("hello") is False and not svc.speaking
    svc.shutdown()


def test_self_echo_guard_matches_romanized_hinglish(app):
    app.tts.last_text = "भाई, wallet गायब है।"
    app.tts.last_text_roman = normalize(app.tts.last_text, "roman").text
    app.tts.last_end_mono = time.monotonic()
    assert app.orchestrator._is_echo(app.tts.last_text_roman.lower())


# ----------------------------------------------------------------------------- settings + API guards
def test_bad_voice_settings_are_ignored():
    from backend.config import Settings
    s = Settings()
    s.apply({"voice": {"tts_engine": "cloud_tts", "speech_rate": 5, "personality": "rude"}})
    assert s.voice.tts_engine == Settings().voice.tts_engine and s.voice.speech_rate == 1.35 and s.voice.personality != "rude"


def test_voice_sample_route_cannot_escape_its_folder(app, monkeypatch):
    from fastapi.testclient import TestClient
    from backend.app import create_app
    with TestClient(create_app(app, start=False), base_url="http://127.0.0.1:8765") as client:
        for p in ["../../.env", "..%2F..%2F.env", "manifest.json", "macos/../../../backend/config.py"]:
            r = client.get(f"/api/voice/samples/{p}")
            assert r.status_code == 404, p
        r = client.post("/api/voice/preview", json={"text": "Last seen at 8:35 PM", "engine": "macos"})
        assert r.status_code == 200 and "eight thirty-five PM" in r.json()["text"]


def test_kokoro_text_cannot_become_an_espeak_option():
    k = E.Kokoro()
    if not k.espeak:
        pytest.skip("espeak-ng not installed")
    assert k.phonemes("-v en hello")                      # read as words, not parsed as "-v en"
    assert k.phonemes("Last seen at eight PM").endswith("ɛm")


# ----------------------------------------------------------------------------- approved notification voice
def test_defaults_are_the_approved_voice():
    v = VoiceSettings()
    assert (v.tts_engine, v.neural_voice, v.personality, v.speak_last_seen) == ("hima_mlx", "Siddharth", "hinglish", False)


def test_event_alerts_are_spoken_by_the_configured_engine_and_voice(tmp_path, monkeypatch):
    """An alert delivered through the voice channel (not Voice Lab) uses settings.tts_engine / neural_voice."""
    from backend.notifications.channels import VoiceChannel
    made = []

    class FakeHima(FakeEngine):
        key = "hima_mlx"

        def __init__(self, voice=None):
            super().__init__()
            self.voices, self.default_voice, self.voice_calls = ["Siddharth", "Nikhil"], voice or "Nikhil", []

        def synth(self, text, voice=None, speed=1.0, seed=0):
            self.voice_calls.append((text, voice))
            return super().synth(text, voice, speed, seed)

    def make(key, voice=None):
        made.append(key)
        return FakeHima(voice)
    monkeypatch.setattr(E, "make", make)
    monkeypatch.setattr(FakeHima, "available", lambda self: (True, ""), raising=False)
    svc = SpeechService(VoiceSettings(muted=False), tmp_path, player=Recorder())
    svc.fallback = FakeEngine()
    ch = VoiceChannel(svc)
    line = personality.spoken_line("object_missing", {"name": "wallet", "cause": "no match"})
    out = ch.deliver({"title": "Wallet no longer visible", "payload": {"spoken": line}})
    deadline = time.monotonic() + 5
    while (svc._busy or not svc.history) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert out["engine"] == "hima_mlx" and made and set(made) == {"hima_mlx"}
    assert svc.last["fallback"] is False and svc.last["original"] == line
    assert (svc.last["engine"], svc.last["voice"], svc.last["source"]) == ("hima_mlx", "Siddharth", "alert")
    assert {v for _, v in svc.engine.voice_calls} == {"Siddharth"}
    svc.shutdown()


def test_hima_mlx_runs_on_one_thread_whichever_thread_calls():
    """MLX streams are bound to the thread that created them; every MLX call must go through one executor thread."""
    seen = []
    h = E.HimaMlx.__new__(E.HimaMlx)
    h._ex = None
    for _ in range(3):
        t = threading.Thread(target=lambda: seen.append(h._mlx(lambda: threading.current_thread().name)))
        t.start(); t.join()
    assert len(set(seen)) == 1 and seen[0].startswith("hima-mlx")
    h._ex.shutdown(wait=True)
