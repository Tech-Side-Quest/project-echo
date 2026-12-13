"""Microphone input: push-to-talk, optional hands-free VAD, waveform levels.

* The input stream runs continuously only to draw the level meter; samples are
  kept in a short ring buffer (6 s) and discarded unless an utterance is being
  captured. Nothing is written to disk.
* Push-to-talk: ``begin()`` .. ``end()`` returns that utterance's samples.
* Hands-free (optional): an energy VAD with an adaptive noise floor segments
  utterances (start when the level stays above floor x 3 for 120 ms; end after
  700 ms of silence; max 12 s).
* Half-duplex: while ECHO is speaking (``is_speaking()``), input is dropped and
  any utterance in progress is cancelled, so ECHO cannot hear itself.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque

import numpy as np

log = logging.getLogger("echo.mic")
SAMPLE_RATE = 16000
BLOCK = 512   # 32 ms


class Microphone:
    def __init__(self, is_speaking=lambda: False, on_level=None, on_utterance=None, device: str | None = None) -> None:
        self.is_speaking = is_speaking
        self.on_level = on_level or (lambda level, state: None)
        self.on_utterance = on_utterance or (lambda samples, reason: None)
        self.device = device
        self.stream = None
        self.status = "stopped"
        self.error: str | None = None
        self.rate = SAMPLE_RATE
        self._ring: deque[np.ndarray] = deque(maxlen=int(6 * SAMPLE_RATE / BLOCK))
        self._capture: list[np.ndarray] | None = None
        self._capture_started = 0.0
        self._lock = threading.Lock()
        self.muted = False
        self.hands_free = False
        self._floor = 0.004
        self._vad_on = 0
        self._vad_silence = 0
        self._vad_buf: list[np.ndarray] | None = None
        self.dropped_while_speaking = 0
        self.level = 0.0
        self._last_emit = 0.0

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        import sounddevice as sd
        try:
            dev = self._device_index(sd)
            info = sd.query_devices(dev, "input") if dev is not None else sd.query_devices(kind="input")
            self.rate = SAMPLE_RATE
            try:
                sd.check_input_settings(device=dev, samplerate=SAMPLE_RATE, channels=1, dtype="float32")
            except Exception:
                self.rate = int(info["default_samplerate"])
            self.stream = sd.InputStream(device=dev, samplerate=self.rate, channels=1, dtype="float32",
                                         blocksize=int(BLOCK * self.rate / SAMPLE_RATE), callback=self._callback)
            self.stream.start()
            self.status = f"live · {info['name']}"
            self.error = None
        except Exception as exc:
            self.status = "unavailable"
            self.error = f"{type(exc).__name__}: {exc} (check System Settings → Privacy & Security → Microphone)"
            log.warning("microphone unavailable: %s", exc)

    def stop(self) -> None:
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
        self.stream = None
        self.status = "stopped"

    def _device_index(self, sd):
        if not self.device:
            return None
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0 and d["name"] == self.device:
                return i
        return None

    @staticmethod
    def list_inputs() -> list[dict]:
        import sounddevice as sd
        try:
            default = sd.default.device[0]
            return [{"index": i, "name": d["name"], "default": i == default}
                    for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]
        except Exception:
            return []

    # ------------------------------------------------------------------ stream
    def _resample(self, x: np.ndarray) -> np.ndarray:
        if self.rate == SAMPLE_RATE:
            return x
        import soxr
        return soxr.resample(x, self.rate, SAMPLE_RATE).astype(np.float32)

    def _callback(self, indata, frames, time_info, status) -> None:
        x = self._resample(indata[:, 0].copy())
        level = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
        self.level = level
        speaking = self.is_speaking()
        if self.muted:
            state = "muted"
        elif speaking:
            state = "suppressed"   # half-duplex: ECHO is talking
            self.dropped_while_speaking += 1
        elif self._capture is not None:
            state = "recording"
        elif self.hands_free:
            state = "listening"
        else:
            state = "idle"
        now = time.monotonic()
        if now - self._last_emit > 0.05:
            self._last_emit = now
            self.on_level(level, state)
        if self.muted or speaking:
            with self._lock:
                if self._vad_buf is not None:
                    self._vad_buf = None
                self._vad_on = self._vad_silence = 0
            return
        with self._lock:
            self._ring.append(x)
            if self._capture is not None:
                self._capture.append(x)
                if time.monotonic() - self._capture_started > 15:
                    samples, self._capture = np.concatenate(self._capture), None
                    threading.Thread(target=self.on_utterance, args=(samples, "push-to-talk (15 s cap)"), daemon=True).start()
        if self.hands_free and self._capture is None:
            self._vad(x, level)

    def _vad(self, x: np.ndarray, level: float) -> None:
        if self._vad_buf is None:
            self._floor = 0.97 * self._floor + 0.03 * min(level, 0.05) if level < self._floor * 2.5 else self._floor
        thresh = max(0.01, self._floor * 3.0)
        if self._vad_buf is None:
            if level > thresh:
                self._vad_on += 1
                if self._vad_on * BLOCK / SAMPLE_RATE >= 0.12:
                    self._vad_buf = list(self._ring)[-8:]     # keep ~250 ms of pre-roll
                    self._vad_silence = 0
            else:
                self._vad_on = 0
            return
        self._vad_buf.append(x)
        self._vad_silence = self._vad_silence + 1 if level < thresh else 0
        dur = len(self._vad_buf) * BLOCK / SAMPLE_RATE
        if self._vad_silence * BLOCK / SAMPLE_RATE >= 0.7 or dur >= 12:
            samples, self._vad_buf, self._vad_on = np.concatenate(self._vad_buf), None, 0
            if dur >= 0.5:
                threading.Thread(target=self.on_utterance, args=(samples, "hands-free VAD"), daemon=True).start()

    # ------------------------------------------------------------------ push-to-talk
    def begin(self) -> bool:
        if self.stream is None or self.muted:
            return False
        with self._lock:
            self._capture = list(self._ring)[-4:]    # ~130 ms pre-roll so the first syllable is not clipped
            self._capture_started = time.monotonic()
        return True

    def end(self) -> np.ndarray | None:
        with self._lock:
            buf, self._capture = self._capture, None
        if not buf:
            return None
        samples = np.concatenate(buf)
        return samples if samples.size >= int(0.3 * SAMPLE_RATE) else None

    def cancel(self) -> None:
        with self._lock:
            self._capture = None

    def info(self) -> dict:
        return {"status": self.status, "error": self.error, "muted": self.muted, "hands_free": self.hands_free,
                "recording": self._capture is not None, "level": round(self.level, 4), "sample_rate_in": self.rate,
                "dropped_blocks_while_speaking": self.dropped_while_speaking, "stores_audio_on_disk": False}
