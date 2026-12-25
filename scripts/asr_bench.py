"""EP.006 speech-recognition study for PHANTOM-routed commands. Local only; nothing is uploaded.

    .venv/bin/python scripts/asr_bench.py corpus                       # build the synthetic command corpus
    .venv/bin/python scripts/asr_bench.py run BACKEND [--grid DIR]     # one backend, in its own process
    .venv/bin/python scripts/asr_bench.py all [--grid DIR] [--only a,b]
    .venv/bin/python scripts/asr_bench.py report

Inputs (all SYNTHETIC, labelled as such in every result):
  * commands: macOS TTS voices (Indian English: Aman, Rishi, Tara; US/UK: Samantha, Daniel; Hindi: Lekha),
    each clean, mixed with a competing command at 0 dB (the raw microphone case), and with the competitor at
    -6 / -12 dB (a stand-in for PHANTOM's residual leakage; NOT PHANTOM output)
  * negatives: silence, low noise, everyday speech without the wake word, and (only if ECHO_ESC50_DIR names a
    folder of ESC-50 WAVs) two non-speech clips
  * GRID (optional, --grid): PHANTOM's real extracted output for the same sentence spans, from
    PHANTOM's backend/benchmarks/ep006_asr_export.py (https://github.com/Tech-Side-Quest/phantom)

Needs macOS (the corpus uses the `say` voices) and ffmpeg. The optional MLX backends need `mlx-whisper`.

Scoring uses ECHO's real parser on each transcript: a trial succeeds only if the wake word is found and the
parsed tool and object equal the spoken command. A different tool/object that would execute is a WRONG ACTION.
"""
from __future__ import annotations

import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.io import wavfile


class sf:  # minimal soundfile stand-in (scipy is already a dependency here)
    @staticmethod
    def write(path, x, sr, subtype=None):
        wavfile.write(str(path), sr, np.asarray(x, np.float32))

    @staticmethod
    def read(path, dtype="float32"):
        sr, x = wavfile.read(str(path))
        if x.dtype.kind == "i":
            x = x.astype(np.float32) / np.iinfo(x.dtype).max
        return x.astype(np.float32), sr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data" / "asr_bench"
CORPUS = OUT / "corpus"
SR = 16000
LEVEL_RMS = 0.015      # rms of PHANTOM-extracted commands in the physical test (ECHO traces: 0.013-0.015)
OBJECTS = [("phone", []), ("spongebob", ["sponge bob"]), ("wallet", [])]
KEYWORDS = ["echo", "phone", "spongebob", "wallet"]

# (id, text to speak, reference text (romanised), expected tool, expected object, language group)
EN = [
    ("start_watch", "Echo, start watching my phone.", None, "create_watch_rule", "phone"),
    ("stop_watch", "Echo, stop watching my phone.", None, "delete_watch_rule", "phone"),
    ("eye_on", "Echo, keep an eye on my phone.", None, "create_watch_rule", "phone"),
    ("monitor", "Echo, monitor the phone.", None, "create_watch_rule", "phone"),
    ("stop_now", "Echo, you can stop monitoring now.", None, "delete_watch_rule", None),
    ("protect", "Echo, protect SpongeBob.", None, "create_watch_rule", "spongebob"),
    ("stop_protect", "Echo, stop protecting SpongeBob.", None, "delete_watch_rule", "spongebob"),
    ("track_wallet", "Echo, start tracking my wallet.", None, "create_watch_rule", "wallet"),
    ("where_wallet", "Echo, where is my wallet?", None, "find_object", "wallet"),
    ("natural_keep", "Echo, could you please keep watching my phone while I am away?", None, "create_watch_rule", "phone"),
    ("natural_stop", "Echo, I want you to stop watching the phone now.", None, "delete_watch_rule", "phone"),
    ("list", "Echo, what are you watching?", None, "list_watch_rules", None),
]
EN_VOICES = ["Aman", "Rishi", "Tara", "Samantha", "Daniel"]
HI = [  # Lekha reads Devanagari; reference is the romanised Hinglish a parser should see
    ("hg_dekhte", "इको, मेरा फ़ोन देखते रहो।", "echo mera phone dekhte raho", "create_watch_rule", "phone"),
    ("hg_nazar", "इको, फ़ोन पे नज़र रखो।", "echo phone pe nazar rakho", "create_watch_rule", "phone"),
    ("hg_band", "इको, फ़ोन देखना बंद करो।", "echo phone dekhna band karo", "delete_watch_rule", "phone"),
    ("hg_kidhar", "इको, मेरा वॉलेट किधर है?", "echo mera wallet kidhar hai", "find_object", "wallet"),
    ("hi_nigrani", "इको, मेरे फ़ोन की निगरानी शुरू करो।", "echo mere phone ki nigrani shuru karo", "create_watch_rule", "phone"),
    ("hi_nigrani_band", "इको, फ़ोन की निगरानी बंद करो।", "echo phone ki nigrani band karo", "delete_watch_rule", "phone"),
    ("hi_kahan", "इको, मेरा फ़ोन कहाँ है?", "echo mera phone kahan hai", "find_object", "phone"),
]
HG_ROMAN = [  # Indian English voices reading romanised Hinglish
    ("hg_dekhte", "Echo, mera phone dekhte raho.", None, "create_watch_rule", "phone"),
    ("hg_nazar", "Echo, phone pe nazar rakho.", None, "create_watch_rule", "phone"),
    ("hg_band", "Echo, phone dekhna band karo.", None, "delete_watch_rule", "phone"),
    ("hg_kidhar", "Echo, mera wallet kidhar hai?", None, "find_object", "wallet"),
]
OPPOSITE = {"start_watch": "stop_watch", "stop_watch": "start_watch", "eye_on": "stop_watch", "monitor": "stop_now",
            "stop_now": "monitor", "protect": "stop_protect", "stop_protect": "protect", "track_wallet": "where_wallet",
            "where_wallet": "track_wallet", "natural_keep": "natural_stop", "natural_stop": "natural_keep", "list": "start_watch",
            "hg_dekhte": "stop_watch", "hg_nazar": "stop_watch", "hg_band": "start_watch", "hg_kidhar": "start_watch",
            "hi_nigrani": "stop_watch", "hi_nigrani_band": "start_watch", "hi_kahan": "stop_watch"}
NEGATIVE_SPEECH = [
    ("Samantha", "I think dinner will be ready at eight."), ("Rishi", "Did you see the match last night?"),
    ("Tara", "The weather is really nice today, let's go for a walk."), ("Aman", "My friend said the echo in that hall was amazing."),
    ("Daniel", "Put the phone on the table and come here."), ("Lekha", "मेरा फ़ोन चार्ज हो रहा है।"),
    ("Aman", "Stop watching TV and finish your homework."),
]
CONDITIONS = {"clean": None, "leak12": -12.0, "leak6": -6.0, "mix0": 0.0}

BACKENDS = {
    # name: (kind, options). "current" = what ECHO runs today.
    "whistle": ("whistle", {}),
    "fw-small-hi-prompt": ("faster-whisper", {"language": "hi", "prompt": "fallback"}),   # ECHO's current fallback
    "fw-small-auto": ("faster-whisper", {"language": None}),
    "mlx-turbo-en": ("mlx", {"repo": "mlx-community/whisper-large-v3-turbo", "language": "en"}),
    "mlx-turbo-auto": ("mlx", {"repo": "mlx-community/whisper-large-v3-turbo", "language": None}),
    "mlx-turbo-enhi": ("mlx", {"repo": "mlx-community/whisper-large-v3-turbo", "language": "en|hi"}),
    "mlx-turbo-enhi-vocab": ("mlx", {"repo": "mlx-community/whisper-large-v3-turbo", "language": "en|hi", "prompt": "vocab"}),
}
VOCAB_PROMPT = "Echo. Phone, wallet, SpongeBob."   # names only: no command sentences, so silence cannot become a command
FALLBACK_PROMPT = "Hinglish commands: mera wallet kidhar hai, gayab ho jaaye toh Discord pe bata dena, keys, headphones, "


# ------------------------------------------------------------------ corpus
def tts(text: str, voice: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.aiff"
        subprocess.run(["say", "-v", voice, "-o", str(p), text], check=True)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-ar", str(SR), "-ac", "1", "-f", "f32le", "-"],
                             capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def at_rms(x: np.ndarray, rms: float) -> np.ndarray:
    r = float(np.sqrt(np.mean(x ** 2))) or 1.0
    return (x * (rms / r)).astype(np.float32)


def pad(x: np.ndarray, pre=0.5, post=0.3) -> np.ndarray:
    """Like PHANTOM's segmenter output: pre-roll before the first word, a short tail after the last."""
    return np.concatenate([np.zeros(int(pre * SR), np.float32), x, np.zeros(int(post * SR), np.float32)])


def build_corpus() -> dict:
    CORPUS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(6)
    speech: dict[tuple[str, str], np.ndarray] = {}
    items = []

    def say(cid, text, voice):
        k = (cid, voice)
        if k not in speech:
            speech[k] = at_rms(tts(text, voice), LEVEL_RMS)
        return speech[k]

    rows = [(c, v, "en") for c in EN for v in EN_VOICES] + [(c, "Lekha", "hi") for c in HI] + \
           [(c, v, "hinglish-roman") for c in HG_ROMAN for v in ("Aman", "Rishi")]
    by_id = {c[0]: c for c in EN}
    for (cid, text, ref, tool, obj), voice, group in rows:
        x = say(cid, text, voice)
        opp = by_id[OPPOSITE[cid]]
        comp_voice = [v for v in ("Samantha", "Daniel", "Rishi", "Tara") if v != voice][rng.integers(0, 3)]
        y = say(opp[0], opp[1], comp_voice)
        for cond, rel_db in CONDITIONS.items():
            sig = x.copy()
            if rel_db is not None:
                off = int(0.3 * SR)                       # the competitor starts 0.3 s later
                n = max(len(x), off + len(y))
                sig = np.zeros(n, np.float32)
                sig[:len(x)] += x
                sig[off:off + len(y)] += y * 10 ** (rel_db / 20)
            f = f"{cid}__{voice}__{cond}.wav"
            sf.write(CORPUS / f, pad(sig), SR, subtype="FLOAT")
            items.append({"file": f, "id": cid, "voice": voice, "group": group, "condition": cond,
                          "text": text, "reference": ref or text, "tool": tool, "object": obj,
                          "competitor": None if rel_db is None else {"id": opp[0], "voice": comp_voice, "rel_db": rel_db}})
    negs = [("silence", np.zeros(3 * SR, np.float32)),
            ("noise_-60dB", (rng.normal(0, 10 ** (-60 / 20), 3 * SR)).astype(np.float32))]
    # optional non-speech negatives: two ESC-50 clips (CC BY-NC 3.0, never redistributed). Point ECHO_ESC50_DIR at
    # a folder of ESC-50 WAVs (PHANTOM's scripts/fetch_benchmark_sources.py puts them in data/benchmark_sources/esc50)
    esc_dir = os.environ.get("ECHO_ESC50_DIR")
    for p in (sorted(Path(esc_dir).expanduser().glob("*.wav"))[:2] if esc_dir else []):
        a, r = sf.read(p, dtype="float32")
        a = a if a.ndim == 1 else a.mean(1)
        if r != SR:
            a = np.interp(np.arange(0, len(a), r / SR), np.arange(len(a)), a).astype(np.float32)
        negs.append((f"esc50_{p.stem}", at_rms(a[: 3 * SR], LEVEL_RMS)))
    for i, (v, t) in enumerate(NEGATIVE_SPEECH):
        negs.append((f"speech{i}_{v}", say(f"neg{i}", t, v)))
    for name, sig in negs:
        f = f"neg__{name}.wav"
        sf.write(CORPUS / f, pad(sig), SR, subtype="FLOAT")
        items.append({"file": f, "id": name, "group": "negative", "condition": "negative", "tool": None, "object": None,
                      "reference": "", "text": dict(NEGATIVE_SPEECH).get(name.split("_", 1)[-1], "")})
    man = {"classification": "SYNTHETIC (macOS TTS voices); levels set to the rms of extracted commands seen in the "
                             "2026-12-24 physical test; 'leak' conditions are simulated residual leakage, not PHANTOM output",
           "level_rms": LEVEL_RMS, "items": items}
    (CORPUS / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    return man


# ------------------------------------------------------------------ backends
class Backend:
    def __init__(self, name: str):
        self.name = name
        self.kind, self.opt = BACKENDS[name]
        t0 = time.perf_counter()
        if self.kind == "whistle":
            from backend import config
            config.offline_environment()
            import cactus
            self.m = cactus.Whistle(weights=str(config.WHISTLE_WEIGHTS))
        elif self.kind == "faster-whisper":
            os.environ["HF_HUB_OFFLINE"] = "1"
            from faster_whisper import WhisperModel
            self.m = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4)
        else:
            os.environ["HF_HUB_OFFLINE"] = "1"
            from mlx_whisper.load_models import load_model
            import mlx.core as mx
            self.mx = mx
            self.m = load_model(self.opt["repo"], dtype=mx.float16)
        self.load_ms = round((time.perf_counter() - t0) * 1000)

    def transcribe(self, x: np.ndarray) -> dict:
        x = np.ascontiguousarray(x, np.float32)
        if self.kind == "whistle":
            r = self.m.transcribe(x, language="en", keywords=KEYWORDS)
            return {"text": (r.get("text") or "").strip(), "language": r.get("language")}
        if self.kind == "faster-whisper":
            prompt = (FALLBACK_PROMPT + ", ".join(KEYWORDS[1:])) if self.opt.get("prompt") == "fallback" else None
            segs, info = self.m.transcribe(x, language=self.opt.get("language"), beam_size=1, temperature=0.0,
                                           condition_on_previous_text=False, without_timestamps=True,
                                           initial_prompt=prompt, max_new_tokens=64, vad_filter=False)
            return {"text": " ".join(s.text.strip() for s in segs).strip(), "language": info.language}
        return mlx_transcribe(self.m, x, self.opt.get("language"), VOCAB_PROMPT if self.opt.get("prompt") == "vocab" else None)


def mlx_transcribe(model, x: np.ndarray, language: str | None, prompt: str | None) -> dict:
    """Single 30 s window, greedy, no conditioning on earlier text (commands are short). language 'en|hi':
    detect, but choose only between English and Hindi (short commands are otherwise often detected as other
    languages and come back in another script)."""
    import mlx.core as mx
    from mlx_whisper import audio as A
    from mlx_whisper.decoding import DecodingOptions, decode, detect_language
    mel = A.log_mel_spectrogram(x, n_mels=model.dims.n_mels, padding=A.N_SAMPLES)
    seg = A.pad_or_trim(mel, A.N_FRAMES, axis=-2).astype(mx.float16)
    seg = model.encoder(seg[None])      # encode once; language ID and decoding reuse the features
    lang, probs = language, None
    if language in (None, "en|hi"):
        _, p = detect_language(model, seg)
        p = p[0] if isinstance(p, list) else p
        if language == "en|hi":
            lang = "hi" if p.get("hi", 0) > p.get("en", 0) else "en"
        else:
            lang = max(p, key=p.get)
        probs = {k: round(float(p.get(k, 0)), 3) for k in ("en", "hi")}
    # cap the output to what the audio can hold (repetition loops otherwise run to 448 tokens)
    cap = min(224, int(len(x) / 16000 * 15) + 32)
    opts = DecodingOptions(language=lang, task="transcribe", temperature=0.0, without_timestamps=True,
                           prompt=prompt, fp16=True, sample_len=cap)
    r = decode(model, seg, opts)
    r = r[0] if isinstance(r, list) else r
    text = r.text.strip()
    # Whisper's own no-speech estimate: report it, and drop text it is confident is not speech
    if r.no_speech_prob > 0.6 and r.avg_logprob < -1.0:
        text = ""
    return {"text": text, "language": lang, "lang_probs": probs, "no_speech_prob": round(float(r.no_speech_prob), 3),
            "avg_logprob": round(float(r.avg_logprob), 3), "compression_ratio": round(float(r.compression_ratio), 2)}


# ------------------------------------------------------------------ scoring
def norm_words(t: str) -> list[str]:
    t = (t or "").lower().replace("sponge bob", "spongebob").replace("i'm", "i am")
    return re.sub(r"[^a-z0-9\u0900-\u097f ]+", " ", t).split()


DIGITS = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}
LETTER_NAMES = {"eye": "i", "aye": "i", "bee": "b", "be": "b", "see": "c", "sea": "c", "dee": "d", "gee": "g", "jay": "j",
                "kay": "k", "el": "l", "em": "m", "en": "n", "oh": "o", "pee": "p", "queue": "q", "cue": "q", "are": "r",
                "ess": "s", "tee": "t", "tea": "t", "you": "u", "vee": "v", "ex": "x", "why": "y", "zed": "z", "zee": "z"}


def grid_words(t: str) -> list[str]:
    """GRID references are 'command colour preposition letter digit adverb' in words; Whisper writes 'L1', 'Q9'.
    Split letter-digit tokens, spell digits, map spoken letter names (same idea as PHANTOM's ep006_fusion.norm_words)."""
    t = re.sub(r"[^a-z0-9 ]+", " ", (t or "").lower())
    t = re.sub(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", " ", t)
    out = []
    for w in t.split():
        if w.isdigit():
            out.extend(DIGITS[c] for c in w)
        else:
            out.append(LETTER_NAMES.get(w, w))
    return out


def wer(ref: list[str], hyp: list[str]) -> tuple[int, int]:
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
            prev, d[j] = d[j], cur
    return d[len(hyp)], len(ref)


def score(item: dict, text: str) -> dict:
    from backend.agent.orchestrator import addressed_to_echo
    from backend.agent.parser import CommandParser, normalize, polarity
    p = CommandParser(OBJECTS)
    wake = addressed_to_echo(text) or bool(re.match(r"^\W*(इको|ईको|एको|इक्को)", text or ""))
    parsed = p.parse(text)
    got = (parsed.tool, parsed.args.get("object_name")) if parsed.ok else (None, None)
    exp = (item["tool"], item["object"])
    out = {"wake": wake, "parsed": got, "question": parsed.question}
    if item["group"] == "negative":
        out["acts"] = bool(wake and parsed.ok)
        out["nonempty"] = bool((text or "").strip())
        return out
    out["correct"] = bool(wake and got == exp)
    out["wrong_action"] = bool(wake and parsed.ok and got != exp)
    pol = polarity(normalize(text))
    want = "stop" if exp[0] == "delete_watch_rule" else "start" if exp[0] == "create_watch_rule" else None
    out["polarity"] = pol
    out["polarity_flip"] = bool(want and pol and pol != want and pol != "both")
    if item["group"] == "en":
        e, n = wer(norm_words(item["reference"]), norm_words(text))
        out["wer"] = (e, n)
    return out


# ------------------------------------------------------------------ runner
def run_backend(name: str, grid: Path | None, grid_only: bool = False) -> dict:
    be = Backend(name)
    man = json.loads((CORPUS / "manifest.json").read_text())
    if grid_only:
        man["items"] = man["items"][:1]
    warm = sf.read(CORPUS / man["items"][0]["file"], dtype="float32")[0]
    be.transcribe(warm)
    rows, lat = [], []
    for i, it in enumerate(man["items"]):
        if i % 50 == 0:
            print(f"[{name}] {i}/{len(man['items'])}", file=sys.stderr, flush=True)
        x = sf.read(CORPUS / it["file"], dtype="float32")[0]
        t0 = time.perf_counter()
        r = be.transcribe(x)
        ms = (time.perf_counter() - t0) * 1000
        lat.append(ms)
        rows.append({**{k: it[k] for k in ("file", "id", "group", "condition", "tool", "object")}, "voice": it.get("voice"),
                     "text": r["text"], "ms": round(ms, 1), **{k: r[k] for k in ("language", "lang_probs", "no_speech_prob") if k in r},
                     **score(it, r["text"])})
    grid_rows = []
    if grid and (grid / "manifest.json").is_file():
        gm = json.loads((grid / "manifest.json").read_text())
        for it in gm["items"]:
            for cond, f in it["files"].items():
                x = sf.read(grid / f, dtype="float32")[0]
                t0 = time.perf_counter()
                r = be.transcribe(x)
                ms = (time.perf_counter() - t0) * 1000
                e, n = wer(grid_words(it["reference"]), grid_words(r["text"]))
                grid_rows.append({"scenario": it["scenario"], "source": it["source"], "clip": it["clip"], "condition": cond,
                                  "text": r["text"], "reference": it["reference"], "edits": e, "words": n, "ms": round(ms, 1)})
    peak = {"rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)}
    if be.kind == "mlx":
        gp = getattr(be.mx, "get_peak_memory", None) or be.mx.metal.get_peak_memory
        peak["mlx_peak_mb"] = round(gp() / 2 ** 20)
    return {"backend": name, "kind": be.kind, "options": be.opt, "load_ms": be.load_ms, "peak": peak,
            "latency_ms": {"median": round(float(np.median(lat)), 1), "p95": round(float(np.percentile(lat, 95)), 1)},
            "rows": rows, "grid": grid_rows}


def summarise(res: dict) -> dict:
    rows = res["rows"]
    s = {"backend": res["backend"], "load_ms": res["load_ms"], "peak": res["peak"], "latency_ms": res["latency_ms"]}
    for grp in ("en", "hinglish-roman", "hi"):
        for cond in CONDITIONS:
            r = [x for x in rows if x["group"] == grp and x["condition"] == cond]
            if not r:
                continue
            k = f"{grp}/{cond}"
            s[k] = {"n": len(r), "correct": sum(x["correct"] for x in r), "wrong_action": sum(x["wrong_action"] for x in r),
                    "wake": sum(x["wake"] for x in r), "polarity_flip": sum(x["polarity_flip"] for x in r)}
            if grp == "en":
                e = sum(x["wer"][0] for x in r)
                n = sum(x["wer"][1] for x in r)
                s[k]["wer"] = round(e / max(1, n), 3)
    neg = [x for x in rows if x["group"] == "negative"]
    s["negative"] = {"n": len(neg), "acts": sum(x["acts"] for x in neg), "wake": sum(x["wake"] for x in neg),
                     "nonempty_on_silence_or_noise": sum(x["nonempty"] for x in neg if not x["id"].startswith("speech"))}
    if res["grid"]:
        g = {}
        for x in res["grid"]:
            g.setdefault(x["condition"], [0, 0])
            g[x["condition"]][0] += x["edits"]
            g[x["condition"]][1] += x["words"]
        s["grid_wer"] = {k: round(e / max(1, n), 3) for k, (e, n) in g.items()}
    return s


def main():
    a = sys.argv[1:]
    cmd = a[0] if a else "report"
    grid = Path(a[a.index("--grid") + 1]) if "--grid" in a else None
    OUT.mkdir(parents=True, exist_ok=True)
    if cmd == "corpus":
        m = build_corpus()
        print(f"{len(m['items'])} clips -> {CORPUS}")
    elif cmd == "run":
        go = "--grid-only" in a
        res = run_backend(a[1], grid, grid_only=go)
        tag = f"_grid_{grid.name}" if go and grid else ""
        (OUT / f"{'grid' if go else 'result'}_{a[1]}{tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(summarise(res), ensure_ascii=False))
    elif cmd == "all":
        only = a[a.index("--only") + 1].split(",") if "--only" in a else list(BACKENDS)
        for b in only:
            extra = ["--grid", str(grid)] if grid else []
            subprocess.run([sys.executable, __file__, "run", b, *extra], check=False)
    elif cmd == "rescore":  # re-apply the current parser to stored transcripts (no ASR rerun)
        man = {it["file"]: it for it in json.loads((CORPUS / "manifest.json").read_text())["items"]}
        for p in sorted([*OUT.glob("result_*.json"), *OUT.glob("grid_*.json")]):
            res = json.loads(p.read_text())
            res["rows"] = [{**x, **score(man[x["file"]], x["text"])} for x in res["rows"]]
            for g in res.get("grid") or []:
                g["edits"], g["words"] = wer(grid_words(g["reference"]), grid_words(g["text"]))
            p.write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print("rescored")
    elif cmd == "report":
        out = [summarise(json.loads(p.read_text())) for p in sorted(OUT.glob("result_*.json"))]
        (OUT / "summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
        print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
