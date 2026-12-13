"""SpeechService: ECHO's voice output. Drop-in replacement for the old macOS-only Speaker.

    speak(text)  ->  queue  ->  worker thread:  normalize (per engine) -> synthesize sentence by sentence -> play
                                                                 \\-> bounded utterance cache (complete utterances only)

* One worker thread owns synthesis and playback, so spoken notifications never overlap and the camera, Mirage, memory
  and rule threads never wait for speech. ONNX Runtime / MLX release the GIL while they compute.
* The first sentence starts playing while later sentences are still being synthesized (streaming engines play
  80 ms frames as they are produced), so time-to-first-audio is one sentence, not the whole reply.
* ``speaking`` is the half-duplex signal the microphone reads: it is true from the moment an utterance starts
  until playback ends plus a short tail, so ECHO never transcribes itself.
* If the neural engine is missing or fails, the utterance is spoken with macOS ``say`` instead (and the fallback is
  counted and shown), so a broken model never silences alerts.
"""
from __future__ import annotations

import collections
import gc
import hashlib
import logging
import re
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import engines as E
from .normalize import Normalized, normalize

log = logging.getLogger("echo.speech")
TAIL_S = 0.45                       # keep the microphone suppressed this long after playback (room echo)
FIXED_PHRASES = ["ठीक है भाई।", "Case closed.", "Monitoring चालू है।", "भाई, कैमरा disconnect हो गया।",
                 "Done भाई। कुछ बदला तो बता दूँगा।", "चिंता मत कर भाई, monitoring चालू है।"]


@dataclass
class Utterance:
    text: str
    source: str = "reply"           # reply | alert | test
    engine: str | None = None       # override (Voice Lab)
    voice: str | None = None
    done: threading.Event = field(default_factory=threading.Event)
    result: dict = field(default_factory=dict)


class AudioCache:
    """Bounded LRU of complete utterances on disk (data/tts_cache), keyed by engine, voice, rate and normalized text."""

    def __init__(self, folder: Path, max_items: int = 96, max_mb: float = 40.0, retention_days: float = 14.0) -> None:
        self.folder = folder
        self.max_items, self.max_bytes, self.retention_s = max_items, max_mb * 1e6, retention_days * 86400
        self.hits = self.misses = 0
        self.folder.mkdir(parents=True, exist_ok=True)
        self.prune()

    @staticmethod
    def key(engine: str, voice: str | None, rate: float, text: str) -> str:
        return hashlib.sha256(f"{engine}|{voice}|{rate:.2f}|{text}".encode()).hexdigest()[:24]

    def get(self, key: str) -> tuple[np.ndarray, int] | None:
        p = self.folder / f"{key}.wav"
        if not p.exists():
            self.misses += 1
            return None
        p.touch()
        self.hits += 1
        with wave.open(str(p)) as w:
            return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768, w.getframerate()

    def put(self, key: str, audio: np.ndarray, sr: int) -> None:
        p = self.folder / f"{key}.wav"
        with wave.open(str(p), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
        self.prune()

    def prune(self) -> None:
        files = sorted(self.folder.glob("*.wav"), key=lambda f: f.stat().st_mtime, reverse=True)
        total, now = 0, time.time()
        for i, f in enumerate(files):
            total += f.stat().st_size
            if i >= self.max_items or total > self.max_bytes or now - f.stat().st_mtime > self.retention_s:
                f.unlink(missing_ok=True)

    def clear(self) -> int:
        n = 0
        for f in self.folder.glob("*.wav"):
            f.unlink(missing_ok=True)
            n += 1
        return n

    def info(self) -> dict:
        files = list(self.folder.glob("*.wav"))
        return {"items": len(files), "mb": round(sum(f.stat().st_size for f in files) / 1e6, 2), "hits": self.hits, "misses": self.misses,
                "max_items": self.max_items, "max_mb": self.max_bytes / 1e6, "retention_days": self.retention_s / 86400}


def _sentences(text: str) -> list[str]:
    return [s for s in (p.strip() for p in re.split(r"(?<=[.!?।])\s+", text)) if s]


class SpeechService:
    def __init__(self, settings, data_dir: Path, on_state=None, pronunciations=None, player=None) -> None:
        self.settings = settings                      # VoiceSettings
        self.on_state = on_state or (lambda speaking, text: None)
        self.pronunciations = pronunciations or (lambda: {})
        self._player = player                         # injectable for tests: callable(audio, sr, cancel_event)
        self.cache = AudioCache(Path(data_dir) / "tts_cache")
        self.fallback = E.MacSay(settings.voice)
        self.engine: E.TTSEngine | None = None
        self.engine_key: str | None = None
        self._load_lock = threading.Lock()
        self._q: collections.deque[Utterance] = collections.deque()
        self._cv = threading.Condition()
        self._cancel = threading.Event()
        self._busy = False
        self._barged = False
        self._until = 0.0
        self.status = "idle"
        self.last_text: str | None = None
        self.last_end_mono: float | None = None
        self.voice_in_use: str | None = None
        self.last: dict = {}
        self.history: collections.deque[dict] = collections.deque(maxlen=30)
        self.fallbacks = 0
        self.available = True
        self._stop = False
        self._worker = threading.Thread(target=self._run, name="speech", daemon=True)
        self._worker.start()

    # ------------------------------------------------------------------ engine lifecycle
    def ensure_engine(self) -> E.TTSEngine | None:
        """Load the engine named in settings (and unload any other). Only one neural model is resident."""
        want = self.settings.tts_engine
        if want == "macos":
            self._unload()
            return self.fallback
        with self._load_lock:
            if self.engine_key == want and self.engine and self.engine.loaded:
                return self.engine
            self._unload()
            try:
                eng = E.make(want, self.settings.neural_voice)
                ok, why = eng.available()
                if not ok:
                    raise E.EngineError(why)
                eng.load()
                for phrase in FIXED_PHRASES[:1]:
                    eng.synth(self._norm(phrase, eng).text, eng.default_voice)      # warm-up (first call builds kernels)
                self.engine, self.engine_key = eng, want
                log.info("speech engine %s ready in %s ms", want, eng.init_ms)
                threading.Thread(target=self._precache, daemon=True).start()
                return eng
            except Exception as exc:
                log.warning("speech engine %s unavailable, using macOS say: %s", want, exc)
                self.last_error = f"{want}: {exc}"
                self.engine, self.engine_key = None, None
                return None

    def _unload(self) -> None:
        if self.engine is not None:
            self.engine.close()
            self.engine, self.engine_key = None, None
            gc.collect()

    def _precache(self) -> None:
        """Complete common utterances, rendered once (no fragment concatenation)."""
        for phrase in FIXED_PHRASES:
            if self._stop or self._busy:
                return
            eng = self.engine
            if eng is None:
                return
            n = self._norm(phrase, eng)
            k = self.cache.key(eng.key, eng.default_voice, self.settings.speech_rate, n.text)
            if not (self.cache.folder / f"{k}.wav").exists():
                try:
                    audio = eng.synth(n.text, eng.default_voice, seed=_seed(n.text))
                    self.cache.put(k, self._rate(eng, audio), eng.sample_rate)
                except Exception:
                    return

    # ------------------------------------------------------------------ public API (same as the old Speaker)
    @property
    def speaking(self) -> bool:
        return self._busy or time.monotonic() < self._until

    def speak(self, text: str, wait: bool = False, source: str = "reply", engine: str | None = None, voice: str | None = None) -> bool:
        if self.settings.muted or not text or not text.strip():
            return False
        u = Utterance(text.strip(), source, engine, voice)
        with self._cv:
            if source == "reply":                 # a direct answer replaces whatever was queued or playing
                self._q.clear()
                if self._busy:
                    self._cancel.set()
            elif len(self._q) >= 6:               # alerts queue in order, bounded
                self._q.popleft()
            self._q.append(u)
            self._busy = True                     # the mic gate closes now, before synthesis starts
            self._cv.notify()
        self.on_state(True, u.text)
        if wait:
            u.done.wait(timeout=60)
        return True

    def stop(self, barge_in: bool = False) -> None:
        with self._cv:
            self._q.clear()
            self._cancel.set()
            self._barged = barge_in               # the user talked over ECHO: reopen the mic without the echo tail
        self._until = 0.0 if barge_in else time.monotonic() + TAIL_S

    def shutdown(self) -> None:
        self._stop = True
        self.stop()
        with self._cv:
            self._cv.notify()
        self._unload()

    # ------------------------------------------------------------------ worker
    def _run(self) -> None:
        while not self._stop:
            with self._cv:
                while not self._q and not self._stop:
                    if self._busy:
                        self._busy = False
                        self._until = 0.0 if self._barged else time.monotonic() + TAIL_S
                        self.status = "idle"
                    self._cv.wait()
                if self._stop:
                    return
                u = self._q.popleft()
                self._cancel.clear()
                self._barged = False
            try:
                u.result = self._say(u)
            except Exception as exc:
                log.exception("speech failed")
                u.result = {"error": f"{type(exc).__name__}: {exc}"}
            finally:
                self.last_end_mono = time.monotonic()
                u.done.set()
                if not self._q:
                    self.on_state(False, u.text)

    def _norm(self, text: str, eng: E.TTSEngine, voice: str | None = None) -> Normalized:
        prof = eng.profile_for(voice or eng.default_voice) if isinstance(eng, E.MacSay) else self.settings.speech_profile or eng.default_profile
        if prof == "auto":
            prof = eng.default_profile
        return normalize(text, prof, self.pronunciations())

    def _rate(self, eng: E.TTSEngine, audio: np.ndarray) -> np.ndarray:
        r = self.settings.speech_rate
        return audio if eng.supports_speed else E.time_stretch(audio, r, eng.sample_rate)

    def _say(self, u: Utterance) -> dict:
        t0 = time.perf_counter()
        if u.engine and u.engine != self.engine_key and u.engine != "macos":
            eng = E.make(u.engine, u.voice)               # Voice Lab: transient engine, unloaded right after
            eng.load()
            transient = True
        else:
            eng = self.fallback if (u.engine == "macos" or self.settings.tts_engine == "macos") else (self.ensure_engine() or self.fallback)
            transient = False
        used_fallback = eng is self.fallback and self.settings.tts_engine != "macos" and u.engine != "macos"
        if used_fallback:
            self.fallbacks += 1
        voice = u.voice or (self.settings.voice if eng is self.fallback else self.settings.neural_voice)
        if voice not in eng.voices:
            voice = eng.default_voice
        n = self._norm(u.text, eng, voice)
        self.voice_in_use, self.last_text = f"{eng.label} · {voice}", u.text
        self.last_text_roman = normalize(u.text, "roman").text            # what the English recognizer would hear (self-echo guard)
        self.status = "synthesizing"
        speed = self.settings.speech_rate if eng.supports_speed else 1.0
        key = self.cache.key(eng.key, voice, self.settings.speech_rate, n.text)
        cached = self.cache.get(key)
        first_audio_ms = None
        synth_ms = 0.0
        played = []
        try:
            if cached is not None:
                audio, sr = cached
                first_audio_ms = round((time.perf_counter() - t0) * 1000, 1)
                self._play(audio, sr)
                played.append(audio)
            else:
                for chunk in self._produce(eng, n.text, voice, speed):
                    if self._cancel.is_set():
                        break
                    if first_audio_ms is None:
                        first_audio_ms = round((time.perf_counter() - t0) * 1000, 1)
                    self._play(chunk, eng.sample_rate)
                    played.append(chunk)
                synth_ms = self._last_synth_ms
                if played and not self._cancel.is_set() and len(n.text) <= 160:
                    self.cache.put(key, np.concatenate(played), eng.sample_rate)
        finally:
            if transient:
                eng.close()
                gc.collect()
        audio_s = sum(len(c) for c in played) / eng.sample_rate
        res = {"engine": eng.key, "label": eng.label, "voice": voice, "backend": eng.backend, "original": u.text, "normalized": n.text,
               "profile": n.profile, "steps": n.steps, "cached": cached is not None, "first_audio_ms": first_audio_ms,
               "synth_ms": round(synth_ms, 1), "audio_s": round(audio_s, 2), "rtf": round(synth_ms / 1000 / audio_s, 3) if audio_s and synth_ms else None,
               "total_ms": round((time.perf_counter() - t0) * 1000, 1), "fallback": used_fallback, "cancelled": self._cancel.is_set(),
               "source": u.source, "t": time.time()}
        self.last = res
        self.history.appendleft(res)
        return res

    def _produce(self, eng: E.TTSEngine, text: str, voice: str, speed: float):
        """Yield audio sentence by sentence (or frame by frame for streaming engines), synthesizing ahead of playback."""
        self._last_synth_ms = 0.0
        q: collections.deque = collections.deque()
        done = threading.Event()
        err: list[Exception] = []
        ready = threading.Condition()

        def producer():
            try:
                for i, sentence in enumerate(_sentences(text) or [text]):
                    if self._cancel.is_set():
                        break
                    s0 = time.perf_counter()
                    parts = eng.stream(sentence, voice, speed, seed=_seed(sentence)) if eng.streaming else [eng.synth(sentence, voice, speed, seed=_seed(sentence))]
                    for part in parts:
                        self._last_synth_ms += (time.perf_counter() - s0) * 1000
                        part = self._rate(eng, part) if not eng.streaming else part
                        with ready:
                            q.append(part)
                            ready.notify()
                        s0 = time.perf_counter()
                        if self._cancel.is_set():
                            break
            except Exception as exc:
                err.append(exc)
            finally:
                done.set()
                with ready:
                    ready.notify()

        threading.Thread(target=producer, daemon=True).start()
        while True:
            with ready:
                while not q and not done.is_set():
                    ready.wait(0.1)
                if q:
                    item = q.popleft()
                elif done.is_set():
                    break
                else:
                    continue
            yield item
        if err:
            raise err[0]

    def _play(self, audio: np.ndarray, sr: int) -> None:
        if self._cancel.is_set() or len(audio) == 0:
            return
        self.status = "speaking"
        audio = (audio * float(np.clip(self.settings.volume, 0.0, 1.0))).astype(np.float32)
        if self._player is not None:
            self._player(audio, sr, self._cancel)
            return
        import sounddevice as sd
        block = sr // 10
        with sd.OutputStream(samplerate=sr, channels=1, dtype="float32") as out:
            for i in range(0, len(audio), block):
                if self._cancel.is_set():
                    break
                out.write(audio[i:i + block].reshape(-1, 1))

    # ------------------------------------------------------------------ Voice Lab helpers
    def preview(self, text: str, engine: str | None = None, voice: str | None = None) -> dict:
        """Normalized text for an engine without speaking (Voice Lab)."""
        key = engine or self.settings.tts_engine
        eng = self.fallback if key == "macos" else (self.engine if self.engine_key == key and self.engine else E.make(key, voice))
        return self._norm(text, eng, voice).to_dict() | {"engine": key}

    def synth_to_wav(self, text: str, engine: str, voice: str | None) -> tuple[bytes, dict]:
        """Synthesize with any engine (loaded transiently unless it is the active one) and return WAV bytes. Not played."""
        import io
        active = engine == self.engine_key and self.engine is not None
        eng = self.engine if active else (self.fallback if engine == "macos" else E.make(engine, voice))
        if not eng.loaded and engine != "macos":
            eng.load()
        try:
            v = voice if voice in eng.voices else eng.default_voice
            n = self._norm(text, eng, v)
            t0 = time.perf_counter()
            audio = eng.synth(n.text, v, seed=_seed(n.text))
            ms = (time.perf_counter() - t0) * 1000
        finally:
            if not active and engine != "macos":
                eng.close()
                gc.collect()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(eng.sample_rate)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
        dur = len(audio) / eng.sample_rate
        return buf.getvalue(), {"engine": engine, "voice": v, "normalized": n.text, "steps": n.steps, "synth_ms": round(ms, 1),
                                "audio_s": round(dur, 2), "rtf": round(ms / 1000 / dur, 3) if dur else None, "label": eng.label}

    def info(self) -> dict:
        eng = self.engine if self.engine_key else (self.fallback if self.settings.tts_engine == "macos" else None)
        return {"engine": self.settings.tts_engine, "active": eng.info() if eng else None, "loaded_engine": self.engine_key,
                "fallback": "macOS say", "fallbacks_used": self.fallbacks, "status": self.status if self._busy else "idle",
                "speaking": self.speaking, "queue": len(self._q), "voice": self.voice_in_use, "requested_voice": self.settings.voice,
                "neural_voice": self.settings.neural_voice, "rate": self.settings.speech_rate, "volume": self.settings.volume,
                "muted": self.settings.muted, "profile": self.settings.speech_profile, "last": self.last, "cache": self.cache.info(),
                "last_text": self.last_text, "error": getattr(self, "last_error", None), "available": True,
                "engine_label": eng.label if eng else None}


def _seed(text: str) -> int:
    """Deterministic take per sentence: the same sentence always sounds the same (cacheable, no surprise variation)."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
