"""Speech recognition: Whistle first, an optional local Whisper fallback for Hinglish.

Measured in this project (see docs/EVALUATION_REPORT.md):
  * Whistle (16.9 MB, cactus-compute 4.3.1) is accurate and ~10 ms per short
    English command on the M4, but only supports en/de/fr/es/it/nl/pl: Hindi
    and Hinglish come out as phonetic English ("Ager Mira Vollet Ghai ...").
  * faster-whisper "small" (int8, CPU, ≈0.8 GB RAM while loaded) handles
    Hinglish far better but takes ~1–2 s per command, and with language="hi"
    can loop on short clips; generation is capped to prevent that.

Both run locally. Audio is never sent anywhere. The recogniser actually used
for each utterance is reported in the trace.
"""
from __future__ import annotations

import logging
import threading
import time

import numpy as np

from .. import config

log = logging.getLogger("echo.stt")
SAMPLE_RATE = 16000


class WhistleRecognizer:
    name = "whistle"
    label = "Whistle · Cactus (16.9 MB)"

    def __init__(self) -> None:
        self.model = None
        self.load_ms: float | None = None
        self.error: str | None = None

    def load(self) -> None:
        config.offline_environment()
        import cactus
        t0 = time.perf_counter()
        self.model = cactus.Whistle(weights=str(config.WHISTLE_WEIGHTS))
        self.load_ms = round((time.perf_counter() - t0) * 1000, 1)

    def transcribe(self, samples: np.ndarray, language: str | None = "en", keywords: list[str] | None = None) -> dict:
        if self.model is None:
            raise RuntimeError("Whistle not loaded")
        t0 = time.perf_counter()
        r = self.model.transcribe(np.ascontiguousarray(samples, np.float32), language=language or None,
                                  keywords=[k for k in (keywords or []) if k][:40] or None)
        return {"text": (r.get("text") or "").strip(), "language": r.get("language"), "model": self.name, "label": self.label,
                "ms": round((time.perf_counter() - t0) * 1000, 1), "ttft_ms": r.get("ttft_ms"), "decode_tps": r.get("decode_tps")}


class WhisperFallback:
    """faster-whisper small, loaded lazily on first use (keeps 0.8 GB out of memory until Hinglish is needed)."""
    name = "whisper-small"
    label = "Whisper small · faster-whisper int8 (fallback)"

    def __init__(self) -> None:
        self.model = None
        self.load_ms: float | None = None
        self.error: str | None = None
        self._lock = threading.Lock()

    @staticmethod
    def installed() -> bool:
        try:
            import importlib.util
            return importlib.util.find_spec("faster_whisper") is not None
        except Exception:
            return False

    def load(self) -> None:
        with self._lock:
            if self.model is not None:
                return
            import os
            os.environ["HF_HUB_OFFLINE"] = "1"     # use the local Hugging Face cache only; never download at runtime
            from faster_whisper import WhisperModel
            t0 = time.perf_counter()
            try:
                self.model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=config.THREADS)
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                raise
            self.load_ms = round((time.perf_counter() - t0) * 1000, 1)

    def transcribe(self, samples: np.ndarray, language: str | None = "hi", keywords: list[str] | None = None) -> dict:
        self.load()
        t0 = time.perf_counter()
        prompt = "Hinglish commands: mera wallet kidhar hai, gayab ho jaaye toh Discord pe bata dena, keys, headphones, " + \
                 ", ".join((keywords or [])[:12])
        segs, info = self.model.transcribe(np.ascontiguousarray(samples, np.float32), language=language, beam_size=1,
                                           temperature=0.0, condition_on_previous_text=False, without_timestamps=True,
                                           initial_prompt=prompt, max_new_tokens=64, vad_filter=False)
        text = " ".join(s.text.strip() for s in segs).strip()
        return {"text": text, "language": info.language, "model": self.name, "label": self.label,
                "ms": round((time.perf_counter() - t0) * 1000, 1)}


class SpeechRecognizer:
    """Facade: primary Whistle, optional fallback. Chooses nothing on its own; the orchestrator decides when to fall back."""

    def __init__(self) -> None:
        self.primary = WhistleRecognizer()
        self.fallback = WhisperFallback() if config.HINGLISH_FALLBACK == "whisper-small" and WhisperFallback.installed() else None

    def load(self) -> None:
        self.primary.load()

    def info(self) -> dict:
        return {"primary": {"name": self.primary.name, "label": self.primary.label, "loaded": self.primary.model is not None,
                            "load_ms": self.primary.load_ms, "languages": ["en", "de", "fr", "es", "it", "nl", "pl"]},
                "fallback": None if self.fallback is None else {
                    "name": self.fallback.name, "label": self.fallback.label, "loaded": self.fallback.model is not None,
                    "load_ms": self.fallback.load_ms, "error": self.fallback.error},
                "fallback_setting": config.HINGLISH_FALLBACK}
