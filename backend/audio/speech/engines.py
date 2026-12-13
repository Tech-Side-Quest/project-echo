"""Text-to-speech engines behind one interface.

Every engine turns *already normalized* text into float32 mono audio. Playback, queueing, cancellation, volume and
the microphone gate live in ``service.py``, so all engines behave the same way for the rest of ECHO.

    macos      macOS `say`            (baseline, always available, no download)
    hima_onnx  Hima TTS Nano Hindi    ONNX Runtime, CPU, int8   (models/tts/hima-onnx)
    hima_mlx   Hima TTS Nano Hindi    MLX, Apple GPU, 8-bit     (models/tts/hima-mlx; benchmark/optional)
    kokoro     Kokoro-82M v1.0        ONNX Runtime, CPU, int8   (models/tts/kokoro-onnx; phonemes from espeak-ng)
    indus      Indus Pocket TTS       ONNX Runtime, CPU, int8-weight community export (models/tts/indus-onnx; own driver)

Only the engine selected in settings is loaded during normal operation. The third-party Hima code is imported from
the pinned, reviewed model folder; Kokoro and Indus use the small drivers below, written from their published
model contracts. No engine opens a network connection.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TTS_DIR = ROOT / "models" / "tts"


def dir_size(paths: list[Path]) -> int:
    total = 0
    for p in paths:
        if p.is_file():
            total += p.stat().st_size
        elif p.is_dir():
            total += sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and ".cache" not in f.parts)
    return total


class EngineError(RuntimeError):
    pass


class TTSEngine:
    key = "base"
    label = "engine"
    backend = "CPU"
    sample_rate = 24000
    default_profile = "native_mixed"
    supports_speed = False      # native speaking-rate control (others are time-stretched by the service)
    streaming = False
    gender: dict[str, str] = {}

    def __init__(self) -> None:
        self.loaded = False
        self.init_ms: float | None = None
        self.error: str | None = None
        self.voices: list[str] = []
        self.default_voice: str | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------ lifecycle
    def assets(self) -> list[Path]:
        return []

    def available(self) -> tuple[bool, str]:
        missing = [str(p.relative_to(ROOT)) for p in self.assets() if not p.exists()]
        return (not missing, f"missing: {', '.join(missing)}" if missing else "")

    def load(self) -> None:
        t0 = time.perf_counter()
        try:
            self._load()
            self.loaded = True
            self.error = None
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self.init_ms = round((time.perf_counter() - t0) * 1000, 1)

    def _load(self) -> None:
        pass

    def warm(self) -> None:
        self.synth("ठीक है।" if self.default_profile != "roman" else "Okay.", self.default_voice)

    def close(self) -> None:
        self.loaded = False

    # ------------------------------------------------------------ synthesis
    def synth(self, text: str, voice: str | None = None, speed: float = 1.0, seed: int = 0) -> np.ndarray:
        raise NotImplementedError

    def stream(self, text: str, voice: str | None = None, speed: float = 1.0, seed: int = 0):
        """Chunks of audio as soon as they exist. Default: one chunk (non-streaming engines)."""
        yield self.synth(text, voice, speed, seed)

    def info(self) -> dict:
        ok, why = self.available()
        return {"key": self.key, "label": self.label, "backend": self.backend, "loaded": self.loaded, "available": ok, "why": why,
                "voices": self.voices, "voice": self.default_voice, "sample_rate": self.sample_rate, "profile": self.default_profile,
                "asset_bytes": dir_size(self.assets()), "init_ms": self.init_ms, "error": self.error, "streaming": self.streaming,
                "native_speed": self.supports_speed, "gender": self.gender}


# --------------------------------------------------------------------------------------------- macOS say
class MacSay(TTSEngine):
    key, label, backend = "macos", "macOS say", "CPU · macOS speech synthesizer"
    sample_rate = 22050
    supports_speed = True

    def __init__(self, voice: str | None = None) -> None:
        super().__init__()
        out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=10).stdout if shutil.which("say") else ""
        self.locales = {}
        for line in out.splitlines():
            m = re.match(r"^(.+?)\s{2,}([a-z]{2}_[A-Z]{2})\s+#", line)
            if m:
                self.locales[m.group(1).strip()] = m.group(2)
        self.voices = [v for v, loc in self.locales.items() if loc in ("hi_IN", "en_IN")] or list(self.locales)[:5]
        self.default_voice = voice if voice in self.locales else next((v for v in ("Rishi", "Aman", "Lekha") if v in self.locales), None)
        self.gender = {"Rishi": "male", "Aman": "male", "Lekha": "female", "Tara": "female"}

    def available(self):
        return (shutil.which("say") is not None, "" if shutil.which("say") else "say not found")

    def profile_for(self, voice: str | None) -> str:
        """hi_IN voices read Devanagari; en_IN voices need Roman Hinglish."""
        return "native_mixed" if self.locales.get(voice or "", "") == "hi_IN" else "roman"

    def synth(self, text, voice=None, speed=1.0, seed=0):
        voice = voice or self.default_voice
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "s.wav")
            cmd = ["say", "-r", str(int(185 * speed)), "-o", out, "--file-format=WAVE", f"--data-format=LEI16@{self.sample_rate}"]
            if voice:
                cmd += ["-v", voice]
            subprocess.run(cmd + ["--", text], check=True, timeout=60, capture_output=True)
            with wave.open(out) as w:
                return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


# --------------------------------------------------------------------------------------------- Hima (ONNX, CPU)
class HimaOnnx(TTSEngine):
    key, label, backend = "hima_onnx", "Hima TTS Nano Hindi · ONNX int8", "CPU · ONNX Runtime (int8)"
    folder = TTS_DIR / "hima-onnx"
    gender = {"Meera": "female", "Sneha": "female", "Nandini": "female", "Siddharth": "male", "Ishaan": "male", "Nikhil": "male"}

    def __init__(self, voice: str | None = None, threads: int = 2) -> None:
        super().__init__()
        self.threads = threads
        self.voices = list(self.gender)
        self.default_voice = voice if voice in self.gender else "Siddharth"

    def assets(self):
        f = self.folder
        return [f / "onnx/voices/step_int8.onnx", f / "onnx/voices/frame_int8.onnx", f / "onnx/decoder_int8.onnx", f / "prefix.safetensors",
                f / "tokenizer.model", f / "voices", f / "config.yaml", f / "hima_onnx", f / "text"]

    def _load(self):
        if str(self.folder) not in sys.path:
            sys.path.insert(0, str(self.folder))
        from hima_onnx import OnnxTTS          # pinned, reviewed model code (numpy + onnxruntime only)
        self.tts = OnnxTTS(str(self.folder), precision="int8", threads=self.threads)
        self.tts._graphs("voices")            # create the built-in-voice sessions now, not on first use

    def synth(self, text, voice=None, speed=1.0, seed=0):
        with self._lock:
            return self.tts.say(text, voice=voice or self.default_voice, seed=seed)


# --------------------------------------------------------------------------------------------- Hima (MLX, GPU)
class HimaMlx(HimaOnnx):
    key, label, backend = "hima_mlx", "Hima TTS Nano Hindi · MLX 8-bit", "GPU · MLX (Metal, 8-bit)"
    folder = TTS_DIR / "hima-mlx"

    def assets(self):
        f = self.folder
        return [f / "voices", f / "codec.safetensors", f / "tokenizer.model", f / "config.yaml", f / "mlx.json", f / "hima_mlx", f / "text"]

    # MLX streams belong to the thread that created them ("There is no Stream(cpu, 0) in current thread" otherwise).
    # ECHO loads engines on one thread and speaks from another (and Voice Lab synthesizes from a third), so every
    # MLX call runs on this engine's own single thread.
    def _mlx(self, fn, *args):
        if getattr(self, "_ex", None) is None:
            from concurrent.futures import ThreadPoolExecutor
            self._ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hima-mlx")
        return self._ex.submit(fn, *args).result()

    def _load(self):
        def load():
            if str(self.folder) not in sys.path:
                sys.path.insert(0, str(self.folder))
            from hima_mlx import MlxTTS
            self.tts = MlxTTS(str(self.folder))
            self.tts._model(True)
        self._mlx(load)

    def synth(self, text, voice=None, speed=1.0, seed=0):
        with self._lock:
            return self._mlx(lambda: np.asarray(self.tts.say(text, voice=voice or self.default_voice, seed=seed), np.float32))

    def close(self):
        super().close()
        ex, self._ex = getattr(self, "_ex", None), None
        if ex is not None:
            ex.submit(lambda: setattr(self, "tts", None))
            ex.shutdown(wait=True)


# --------------------------------------------------------------------------------------------- Kokoro (ONNX, CPU)
_E2M = [("d^ʒ", "ʤ"), ("t^ʃ", "ʧ"), ("t^s", "ʦ"), ("d^z", "ʣ"), ("a^ɪ", "I"), ("a^ʊ", "W"), ("e^ɪ", "A"), ("ɔ^ɪ", "Y"), ("o^ʊ", "O"), ("ə^ʊ", "O")]


class Kokoro(TTSEngine):
    key, label, backend = "kokoro", "Kokoro-82M v1.0 · ONNX int8", "CPU · ONNX Runtime (int8) + espeak-ng G2P"
    folder = TTS_DIR / "kokoro-onnx"
    supports_speed = True
    gender = {"hm_omega": "male", "hm_psi": "male", "hf_alpha": "female", "hf_beta": "female"}

    def __init__(self, voice: str | None = None, threads: int = 2) -> None:
        super().__init__()
        self.threads = threads
        self.voices = list(self.gender)
        self.default_voice = voice if voice in self.gender else "hm_psi"
        self.espeak = shutil.which("espeak-ng")

    def assets(self):
        f = self.folder
        return [f / "onnx/model_quantized.onnx", f / "tokenizer.json"] + [f / f"voices/{v}.bin" for v in self.gender]

    def available(self):
        ok, why = super().available()
        if not self.espeak:
            return False, "espeak-ng not installed (brew install espeak-ng)"
        return ok, why

    def _load(self):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = self.threads, 1
        self.sess = ort.InferenceSession(str(self.folder / "onnx/model_quantized.onnx"), so, providers=["CPUExecutionProvider"])
        self.vocab = json.loads((self.folder / "tokenizer.json").read_text())["model"]["vocab"]
        self.styles = {v: np.fromfile(self.folder / f"voices/{v}.bin", dtype=np.float32).reshape(-1, 1, 256) for v in self.gender}

    def phonemes(self, text: str) -> str:
        """espeak-ng Hindi G2P per clause (it switches to English for Latin words); punctuation re-attached."""
        out = []
        for chunk, punct in re.findall(r"([^,.!?;:।]+)([,.!?;:।]?)", text):
            if not chunk.strip():
                continue
            # text goes in on stdin, never as an argument: a chunk starting with "-" cannot become an espeak option
            ps = subprocess.run([self.espeak, "-v", "hi", "-q", "--ipa", "--tie=^", "--stdin"], input=chunk.strip() + "\n",
                                capture_output=True, text=True, timeout=10).stdout
            ps = re.sub(r"\(\^?[a-z]\^?[a-z]?\^?[a-z]?\)", "", ps)            # language-switch flags like (^e^n)
            ps = " ".join(ps.split())
            for a, b in _E2M:
                ps = ps.replace(a, b)
            ps = ps.replace("^", "")
            out.append(ps + {"।": ".", "": ""}.get(punct, punct))
        return " ".join(out).strip()

    def synth(self, text, voice=None, speed=1.0, seed=0):
        ps = self.phonemes(text)
        ids = [self.vocab[c] for c in ps if c in self.vocab][:510]
        style = self.styles[voice or self.default_voice][len(ids)]
        with self._lock:
            wav = self.sess.run(None, {"input_ids": np.array([[0, *ids, 0]], np.int64), "style": style.astype(np.float32),
                                       "speed": np.array([speed], np.float32)})[0]
        return np.asarray(wav, np.float32).reshape(-1)


# --------------------------------------------------------------------------------------------- Indus Pocket TTS (ONNX, CPU)
class Indus(TTSEngine):
    """Driver for the community INT8-weight ONNX export of Indus Pocket TTS, written from its INFERENCE.md contract."""
    key, label, backend = "indus", "Indus Pocket TTS · ONNX int8-weight (community export)", "CPU · ONNX Runtime (int8 weights, fp32 activations)"
    folder = TTS_DIR / "indus-onnx"
    streaming = True
    gender = {"Inaya": "female"}
    default_profile = "phonetic_devanagari"

    def __init__(self, voice: str | None = None, threads: int = 2) -> None:
        super().__init__()
        self.threads = threads
        self.voices, self.default_voice = ["Inaya"], "Inaya"

    def assets(self):
        f = self.folder
        return [f / n for n in ("flow_main_weight_int8.onnx", "flow_one_step.onnx", "mimi_decoder.onnx", "text_conditioner.onnx",
                                "inaya.safetensors", "tokenizer.model", "bundle.json")]

    def _load(self):
        import onnxruntime as ort
        import sentencepiece as spm
        from safetensors.numpy import load_file
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = self.threads, 1
        so.enable_mem_pattern = False
        mk = lambda n: ort.InferenceSession(str(self.folder / n), so, providers=["CPUExecutionProvider"])
        self.cond, self.main, self.flow, self.mimi = (mk("text_conditioner.onnx"), mk("flow_main_weight_int8.onnx"),
                                                      mk("flow_one_step.onnx"), mk("mimi_decoder.onnx"))
        self.sp = spm.SentencePieceProcessor(model_file=str(self.folder / "tokenizer.model"))
        v = load_file(str(self.folder / "inaya.safetensors"))
        self.voice_caches = [v[f"transformer.layers.{i}.self_attn/cache"].astype(np.float32) for i in range(6)]
        self.bundle = json.loads((self.folder / "bundle.json").read_text())
        self.mimi_state = [(s["input_name"], s["output_name"], s["shape"]) for s in self.bundle["mimi_state"]]

    def _chunks(self, text: str) -> list[list[int]]:
        out = []
        for sent in [s.strip() for s in re.split(r"(?<=[.!?।])\s+", text) if s.strip()]:
            cur: list[str] = []
            for w in sent.split():
                if cur and len(self.sp.encode(" ".join(cur + [w]))) > 32:
                    out.append(self.sp.encode(" ".join(cur)))
                    cur = []
                cur.append(w)
            if cur:
                out.append(self.sp.encode(" ".join(cur)))
        return out

    def stream(self, text, voice=None, speed=1.0, seed=0):
        if re.search(r"[0-9०-९]", text):
            raise EngineError("Indus export needs numbers written as words (normalize first)")
        rng = np.random.default_rng(seed)
        sd = np.float32(np.sqrt(0.3))
        with self._lock:
            for ids in self._chunks(text):
                T = len(ids)
                emb = self.cond.run(None, {"tokens": np.array([ids], np.int64)})[0]
                feed = {"sequence": np.zeros((1, 0, 32), np.float32), "text_embeddings": emb,
                        **{f"cache_{i}": c for i, c in enumerate(self.voice_caches)}}
                outs = self.main.run(None, feed)
                caches = outs[2:8]
                rng.standard_normal((1, 32))                                    # the unused draw after prefill
                states = {i: np.zeros(shape, np.float32) for i, _, shape in self.mimi_state}
                seq = np.full((1, 1, 32), np.nan, np.float32)
                empty_text = np.zeros((1, 0, 1024), np.float32)
                first_eos, budget = None, min(250, max(75, 8 * T + 50))
                for step in range(budget + 1):
                    if step == budget:
                        raise EngineError(f"chunk did not finish within {budget} steps")
                    outs = self.main.run(None, {"sequence": seq, "text_embeddings": empty_text,
                                                **{f"cache_{i}": c for i, c in enumerate(caches)}})
                    cond, eos, caches = outs[0], outs[1], outs[2:8]
                    latent = self.flow.run(None, {"conditioning": cond, "noise": (sd * rng.standard_normal((1, 32))).astype(np.float32)})[0]
                    if first_eos is None and float(eos.reshape(-1)[0]) > -4:
                        first_eos = step
                    if first_eos is not None and step >= first_eos + 3:
                        break
                    res = self.mimi.run(None, {"latent": latent.reshape(1, 1, 32), **states})
                    pcm = res[0].reshape(-1)
                    if not np.all(np.isfinite(pcm)):
                        raise EngineError("non-finite audio")
                    names = [o.name for o in self.mimi.get_outputs()]
                    out = dict(zip(names, res))
                    states = {i: out[o] for i, o, _ in self.mimi_state}
                    seq = latent.reshape(1, 1, 32)
                    yield pcm.astype(np.float32)

    def synth(self, text, voice=None, speed=1.0, seed=0):
        parts = list(self.stream(text, voice, speed, seed))
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)


ENGINES = {"macos": MacSay, "hima_onnx": HimaOnnx, "hima_mlx": HimaMlx, "kokoro": Kokoro, "indus": Indus}


def make(key: str, voice: str | None = None, **kw) -> TTSEngine:
    if key not in ENGINES:
        raise ValueError(f"unknown engine {key!r}; choose one of {list(ENGINES)}")
    return ENGINES[key](voice=voice, **kw) if key != "macos" else ENGINES[key](voice=voice)


def time_stretch(x: np.ndarray, rate: float, sr: int) -> np.ndarray:
    """Pitch-preserving speed change (WSOLA, 0.75..1.35). rate > 1 = faster. Used for engines without native speed."""
    if abs(rate - 1.0) < 0.02 or len(x) < sr // 10:
        return x
    rate = float(np.clip(rate, 0.75, 1.35))
    win = int(sr * 0.03)
    hop_out = win // 2
    hop_in = hop_out * rate
    tol = win // 4
    w = np.hanning(win).astype(np.float32)
    n_out = int(len(x) / rate) + win
    y = np.zeros(n_out + win, np.float32)
    norm = np.zeros_like(y)
    prev = None
    pos_in, pos_out = 0.0, 0
    while int(pos_in) + win + tol < len(x):
        c = int(pos_in)
        if prev is not None:
            lo, hi = max(0, c - tol), min(len(x) - win, c + tol)
            best, best_v = c, -np.inf
            target = prev[hop_out:hop_out + win - hop_out]
            for k in range(lo, hi, 2):
                seg = x[k:k + win - hop_out]
                v = float(np.dot(seg, target))
                if v > best_v:
                    best, best_v = k, v
            c = best
        frame = x[c:c + win]
        y[pos_out:pos_out + win] += frame * w
        norm[pos_out:pos_out + win] += w
        prev = x[c:c + win + hop_out] if c + win + hop_out <= len(x) else None
        pos_in += hop_in
        pos_out += hop_out
    norm[norm < 1e-3] = 1.0
    return (y / norm)[:pos_out]
