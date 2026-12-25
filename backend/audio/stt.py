"""Speech recognition: Whisper small by default, Whistle as an optional low-latency mode (see docs/SPEECH.md).

ECHO_SPEECH=whisper-small (default): push-to-talk commands go to faster-whisper small when it is installed.
ECHO_SPEECH=whistle: Whistle first, Whisper small when its text does not parse, and Whisper small again to re-check
any watch-rule change Whistle heard (issue #2: Whistle can confidently hear "stop" as "start").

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


class WhisperMLXRecognizer:
    """OpenAI Whisper on the Apple GPU via MLX (mlx-whisper), EP.006. Optional: used only when a request names it
    (PHANTOM Fusion's ASR selector). Weights come from the local Hugging Face cache; nothing is downloaded at run
    time. One 30 s window, greedy decoding, no conditioning on earlier text: PHANTOM sends single commands.

    language "en|hi": Whisper's language detector, restricted to English and Hindi (short commands are otherwise
    sometimes detected as another language and returned in another script)."""

    def __init__(self, name: str, repo: str, label: str, weight_mb: float) -> None:
        self.name, self.repo, self.label, self.weight_mb = name, repo, label, weight_mb
        self.model = None
        self.load_ms: float | None = None
        self.error: str | None = None
        self._lock = threading.Lock()

    def installed(self) -> bool:
        try:
            import importlib.util
            if importlib.util.find_spec("mlx_whisper") is None:
                return False
            from huggingface_hub import try_to_load_from_cache
            return isinstance(try_to_load_from_cache(self.repo, "config.json"), str)
        except Exception:
            return False

    def load(self) -> None:
        with self._lock:
            if self.model is not None:
                return
            import os
            os.environ["HF_HUB_OFFLINE"] = "1"
            import mlx.core as mx
            from mlx_whisper.load_models import load_model
            t0 = time.perf_counter()
            try:
                self.model = load_model(self.repo, dtype=mx.float16)
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                raise
            self.load_ms = round((time.perf_counter() - t0) * 1000, 1)

    def unload(self) -> None:
        with self._lock:
            self.model = None
            try:
                import gc

                import mlx.core as mx
                gc.collect()
                (getattr(mx, "clear_cache", None) or mx.metal.clear_cache)()
            except Exception:
                pass

    def transcribe(self, samples: np.ndarray, language: str | None = "en|hi", keywords: list[str] | None = None) -> dict:
        self.load()
        import mlx.core as mx
        from mlx_whisper import audio as A
        from mlx_whisper.decoding import DecodingOptions, decode, detect_language
        t0 = time.perf_counter()
        with self._lock:
            mel = A.log_mel_spectrogram(np.ascontiguousarray(samples, np.float32), n_mels=self.model.dims.n_mels, padding=A.N_SAMPLES)
            seg = A.pad_or_trim(mel, A.N_FRAMES, axis=-2).astype(mx.float16)
            seg = self.model.encoder(seg[None])   # one encoder pass, reused by language ID and decoding
            lang, probs = language, None
            if language in (None, "en|hi"):
                _, p = detect_language(self.model, seg)
                p = p[0] if isinstance(p, list) else p
                lang = ("hi" if p.get("hi", 0) > p.get("en", 0) else "en") if language == "en|hi" else max(p, key=p.get)
                probs = {k: round(float(p.get(k, 0)), 3) for k in ("en", "hi")}
            cap = min(224, int(len(samples) / 16000 * 15) + 32)   # repetition loops otherwise run to 448 tokens
            r = decode(self.model, seg, DecodingOptions(language=lang, task="transcribe", temperature=0.0,
                                                        without_timestamps=True, fp16=True, sample_len=cap))
        r = r[0] if isinstance(r, list) else r
        text = r.text.strip()
        dropped = None
        if r.no_speech_prob > 0.6 and r.avg_logprob < -1.0:   # Whisper's own silence test (as in its transcribe())
            dropped, text = text, ""
        return {"text": text, "language": lang, "model": self.name, "label": self.label,
                "ms": round((time.perf_counter() - t0) * 1000, 1), "lang_probs": probs,
                "no_speech_prob": round(float(r.no_speech_prob), 3), "avg_logprob": round(float(r.avg_logprob), 3),
                "compression_ratio": round(float(r.compression_ratio), 2),
                **({"repetitive": True} if r.compression_ratio > 2.4 else {}),
                **({"dropped_as_no_speech": dropped} if dropped else {})}


class SpeechRecognizer:
    """Facade: primary Whistle, optional fallback. Chooses nothing on its own; the orchestrator decides when to fall back.
    ``get(name)`` returns any installed backend for requests that name one (PHANTOM Fusion)."""

    def __init__(self) -> None:
        self.primary = WhistleRecognizer()
        self.fallback = WhisperFallback() if config.HINGLISH_FALLBACK == "whisper-small" and WhisperFallback.installed() else None
        turbo = WhisperMLXRecognizer("whisper-turbo", "mlx-community/whisper-large-v3-turbo",
                                     "Whisper large-v3-turbo · MLX fp16 (1.6 GB, 809 M params)", 1614)
        self.optional = {b.name: b for b in (turbo,) if b.installed()}

    def default(self):
        """The recogniser for requests that do not name one (push-to-talk): ECHO_SPEECH, if it is installed."""
        if config.SPEECH == "whisper-small" and self.fallback is not None:
            return self.fallback
        return self.primary

    def get(self, name: str | None):
        if not name:
            return self.default()
        if name == "whistle":
            return self.primary
        if name == "whisper-small" and self.fallback is not None:
            return self.fallback
        return self.optional.get(name)

    def backends(self) -> list[dict]:
        out = [{"name": "whistle", "label": getattr(self.primary, "label", "Whistle"), "weight_mb": 16.9,
                "loaded": getattr(self.primary, "model", True) is not None,
                "languages": "en de fr es it nl pl"}]
        if self.fallback is not None:
            out.append({"name": "whisper-small", "label": self.fallback.label, "weight_mb": 461, "loaded": self.fallback.model is not None,
                        "languages": "multilingual (forced Hindi, as ECHO's fallback)"})
        for b in self.optional.values():
            out.append({"name": b.name, "label": b.label, "weight_mb": b.weight_mb, "loaded": b.model is not None,
                        "load_ms": b.load_ms, "error": b.error, "languages": "multilingual (detection limited to en/hi)"})
        return out

    def load(self) -> None:
        self.primary.load()

    def info(self) -> dict:
        return {"primary": {"name": self.primary.name, "label": self.primary.label, "loaded": self.primary.model is not None,
                            "load_ms": self.primary.load_ms, "languages": ["en", "de", "fr", "es", "it", "nl", "pl"]},
                "fallback": None if self.fallback is None else {
                    "name": self.fallback.name, "label": self.fallback.label, "loaded": self.fallback.model is not None,
                    "load_ms": self.fallback.load_ms, "error": self.fallback.error},
                "fallback_setting": config.HINGLISH_FALLBACK, "default": self.default().name, "speech_setting": config.SPEECH,
                "backends": self.backends()}
