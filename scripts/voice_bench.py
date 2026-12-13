"""Voice model benchmark for ECHO's Hinglish speech (docs/VOICE_MODEL_EVALUATION.md).

    .venv/bin/python scripts/voice_bench.py samples            # WAVs for every engine/voice/format -> output/voice_comparison/
    .venv/bin/python scripts/voice_bench.py asr                # ASR round trip (local Whisper small) -> intelligibility proxy
    .venv/bin/python scripts/voice_bench.py perf --engine hima_onnx      # one engine, isolated process
    .venv/bin/python scripts/voice_bench.py mirage --engine hima_onnx    # Mirage latency while that engine synthesizes
    .venv/bin/python scripts/voice_bench.py all                # everything above, each engine in its own process
    .venv/bin/python scripts/voice_bench.py page               # rebuild output/voice_comparison/index.html

Run with the live ECHO server stopped for clean latency numbers. Nothing here rates "naturalness": a listening page is
generated for a person to judge. The ASR score is a rough intelligibility proxy (Whisper small, Hindi), not a quality score.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "output" / "voice_comparison"
EVAL = ROOT / "docs" / "evaluation" / "voice_eval.json"

# ------------------------------------------------------------------------------------------ dataset
# B = mixed Devanagari + English, exactly as given in the brief. A = the same sentences in Roman Hinglish (written by hand).
SENTENCES = [
    ("भाई, कोक का कैन गायब है!", "Bhai, Coke ka can gayab hai!"),
    ("भाई, wallet गायब है। Last seen at eight thirty-five PM.", "Bhai, wallet gayab hai. Last seen at eight thirty-five PM."),
    ("भाई, वॉलेट वापस आ गया। Case closed.", "Bhai, wallet wapas aa gaya. Case closed."),
    ("ठीक है भाई, वॉलेट पे नज़र रख रहा हूँ।", "Theek hai bhai, wallet pe nazar rakh raha hoon."),
    ("भाई, कैमरा disconnect हो गया। अब मैं literally अंधा हूँ।", "Bhai, camera disconnect ho gaya. Ab main literally andha hoon."),
    ("भाई, headphones नहीं दिख रहे।", "Bhai, headphones nahi dikh rahe."),
    ("Last time तुम्हारा wallet laptop के पास था।", "Last time tumhara wallet laptop ke paas tha."),
    ("भाई, कोक का कैन नहीं दिख रहा। अब मैंने तो नहीं पिया।", "Bhai, Coke ka can nahi dikh raha. Ab maine toh nahi piya."),
    ("Discord ready है भाई। अब चुपचाप चुगली करूँगा।", "Discord ready hai bhai. Ab chupchap chugli karunga."),
    ("तुम्हारा wallet दो मिनट पहले तक desk पे था।", "Tumhara wallet do minute pehle tak desk pe tha."),
    ("Camera में wallet नहीं दिख रहा। शायद notebook के नीचे है।", "Camera mein wallet nahi dikh raha. Shayad notebook ke neeche hai."),
    ("सब अपनी जगह है भाई। आज कुछ interesting नहीं हुआ।", "Sab apni jagah hai bhai. Aaj kuch interesting nahi hua."),
    ("मैंने तुम्हारा wallet last seen at seven forty-two PM रिकॉर्ड किया था।", "Maine tumhara wallet last seen at seven forty-two PM record kiya tha."),
    ("भाई, अपनी चीज़ें एक जगह नहीं रख सकता क्या?", "Bhai, apni cheezein ek jagah nahi rakh sakta kya?"),
    ("Monitoring शुरू कर दी है। कुछ बदला तो बता दूँगा।", "Monitoring shuru kar di hai. Kuch badla toh bata doonga."),
]
FORMATS = {"A": "Roman-script Hinglish", "B": "Mixed Devanagari + English (as written)",
           "C": "Phonetically normalized Devanagari", "D": "Native mixed, normalized times + punctuation"}

# engine, voice, formats. Male voices get all four formats; extra voices are rendered in format D only.
MATRIX = [
    ("macos", "Lekha", "ABCD"), ("macos", "Rishi", "A"), ("macos", "Aman", "A"),
    ("hima_onnx", "Siddharth", "ABCD"), ("hima_onnx", "Ishaan", "D"), ("hima_onnx", "Nikhil", "D"),
    ("hima_mlx", "Siddharth", "D"),
    ("kokoro", "hm_omega", "ABCD"), ("kokoro", "hm_psi", "D"), ("kokoro", "hf_alpha", "D"), ("kokoro", "hf_beta", "D"),
    ("indus", "Inaya", "ABCD"),
]
SANITY = {"indus": "नमस्ते! आज का दिन बहुत अच्छा है।", "hima_onnx": "यार, आज office में इतना काम था कि lunch करने का भी time नहीं मिला।"}


def formats_for(i: int) -> dict[str, str]:
    from backend.audio.speech.normalize import normalize
    b, a = SENTENCES[i]
    return {"A": a, "B": b, "C": normalize(b, "phonetic_devanagari").text, "D": normalize(b, "native_mixed").text}


def save_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


def load16k(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        sr = w.getframerate()
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    n = int(len(a) * 16000 / sr)
    return np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a).astype(np.float32)


# ------------------------------------------------------------------------------------------ samples
def cmd_samples(only: str | None = None) -> None:
    from backend.audio.speech import engines as E
    manifest_p = OUT / "manifest.json"
    manifest = json.loads(manifest_p.read_text()) if manifest_p.exists() else {"clips": []}
    clips = [c for c in manifest["clips"] if only and c["engine"] != only]
    for key in dict.fromkeys(k for k, _, _ in MATRIX):
        if only and key != only:
            continue
        eng = E.make(key)
        ok, why = eng.available()
        if not ok:
            print(f"skip {key}: {why}")
            continue
        eng.load()
        for _, voice, fmts in [m for m in MATRIX if m[0] == key]:
            for i in range(len(SENTENCES)):
                texts = formats_for(i)
                for f in fmts:
                    rel = Path(key) / voice / f / f"{i + 1:02d}.wav"
                    t0 = time.perf_counter()
                    try:
                        audio = eng.synth(texts[f], voice, seed=i)
                        err = None
                    except Exception as exc:
                        audio, err = np.zeros(0, np.float32), f"{type(exc).__name__}: {exc}"
                    ms = round((time.perf_counter() - t0) * 1000, 1)
                    if len(audio):
                        save_wav(OUT / rel, audio, eng.sample_rate)
                    clips.append({"engine": key, "voice": voice, "format": f, "sentence": i + 1, "input": texts[f], "file": str(rel) if len(audio) else None,
                                  "synth_ms": ms, "audio_s": round(len(audio) / eng.sample_rate, 2), "error": err})
                    print(f"{key:9s} {voice:9s} {f} {i + 1:02d} {ms:7.1f} ms  {len(audio) / eng.sample_rate:5.2f} s {err or ''}")
            if key in SANITY:
                a = eng.synth(SANITY[key], voice, seed=0)
                save_wav(OUT / key / voice / "sanity_model_card_sentence.wav", a, eng.sample_rate)
        eng.close()
    manifest = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "formats": FORMATS,
                "sentences": [{"n": i + 1, "B": b, "A": a} for i, (b, a) in enumerate(SENTENCES)], "clips": clips}
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    cmd_page()


# ------------------------------------------------------------------------------------------ ASR intelligibility proxy
_DEV_CONS = {"क": "k", "ख": "k", "ग": "g", "घ": "g", "ङ": "n", "च": "c", "छ": "c", "ज": "j", "झ": "j", "ञ": "n", "ट": "t", "ठ": "t",
             "ड": "d", "ढ": "d", "ण": "n", "त": "t", "थ": "t", "द": "d", "ध": "d", "न": "n", "प": "p", "फ": "f", "ब": "b", "भ": "b",
             "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "s", "ष": "s", "स": "s", "ह": "h", "ड़": "r", "ढ़": "r", "क़": "k",
             "ख़": "k", "ग़": "g", "ज़": "z", "फ़": "f", "ळ": "l"}


def skeleton(text: str) -> str:
    """Script-independent consonant skeleton, so 'wallet', 'वॉलेट' and 'वालेट' compare equal (aspiration and vowels ignored)."""
    import unicodedata
    t = unicodedata.normalize("NFC", text.lower())
    out = []
    i = 0
    while i < len(t):
        ch = t[i]
        two = t[i:i + 2]
        if two in _DEV_CONS:
            out.append(_DEV_CONS[two]); i += 2; continue
        if ch in _DEV_CONS:
            out.append(_DEV_CONS[ch])
        elif "a" <= ch <= "z":
            out.append(ch)
        i += 1
    s = "".join(out)
    for a, b in (("ph", "f"), ("th", "t"), ("dh", "d"), ("bh", "b"), ("gh", "g"), ("kh", "k"), ("sh", "s"), ("ch", "c"), ("w", "v"),
                 ("q", "k"), ("x", "ks"), ("ck", "k"), ("z", "j")):
        s = s.replace(a, b)
    s = re.sub(r"[aeiouh]", "", s)
    s = s.replace("c", "k")
    return re.sub(r"(.)\1+", r"\1", s)


def lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cmd_asr() -> None:
    from faster_whisper import WhisperModel
    manifest = json.loads((OUT / "manifest.json").read_text())
    m = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=4)
    from backend.audio.speech.normalize import normalize
    for c in manifest["clips"]:
        if not c["file"]:
            continue
        segs, _ = m.transcribe(load16k(OUT / c["file"]), language="hi", beam_size=1, vad_filter=False, condition_on_previous_text=False)
        hyp = "".join(s.text for s in segs).strip()
        ref = normalize(SENTENCES[c["sentence"] - 1][0], "native_mixed").text
        rs, hs = skeleton(ref), skeleton(hyp)
        c["asr_text"], c["skeleton_cer"] = hyp, round(lev(rs, hs) / max(1, len(rs)), 3)
        print(f'{c["engine"]:9s} {c["voice"]:9s} {c["format"]} {c["sentence"]:02d} cer={c["skeleton_cer"]:.2f} | {hyp}')
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))


# ------------------------------------------------------------------------------------------ performance (isolated process)
def _rss() -> float:
    import psutil
    return psutil.Process().memory_info().rss / 1e6


def pkg_size(names: list[str]) -> int:
    import site
    total = 0
    for sp in site.getsitepackages():
        for n in names:
            p = Path(sp) / n
            if p.exists():
                total += sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    return total


RUNTIME_PKGS = {"macos": [], "hima_onnx": ["onnxruntime", "sentencepiece", "safetensors", "yaml"],
                "hima_mlx": ["mlx", "sentencepiece", "yaml"], "kokoro": ["onnxruntime"], "indus": ["onnxruntime", "sentencepiece", "safetensors"]}


def cmd_perf(key: str, voice: str | None) -> dict:
    import psutil
    from backend.audio.speech import engines as E
    from backend.audio.speech.normalize import normalize
    proc = psutil.Process()
    rss0 = _rss()
    eng = E.make(key, voice)
    t0 = time.perf_counter()
    eng.load()
    init_s = time.perf_counter() - t0
    rss_loaded = _rss()
    prof = eng.profile_for(eng.default_voice) if key == "macos" else eng.default_profile
    texts = [normalize(b, prof).text if prof != "roman" else normalize(a, "roman").text for b, a in SENTENCES]
    t0 = time.perf_counter()
    eng.synth(texts[0], seed=0)
    first_s = time.perf_counter() - t0
    rows = []
    for i, txt in enumerate(texts):
        first_sentence = re.split(r"(?<=[.!?।])\s+", txt)[0]
        c0, w0 = proc.cpu_times(), time.perf_counter()
        if eng.streaming:
            g = eng.stream(txt, seed=i)
            first = next(g)
            ttfa = time.perf_counter() - w0
            audio = np.concatenate([first, *g])
        else:
            a1 = eng.synth(first_sentence, seed=i)
            ttfa = time.perf_counter() - w0
            rest = txt[len(first_sentence):].strip()
            audio = np.concatenate([a1, eng.synth(rest, seed=i)]) if rest else a1
        wall = time.perf_counter() - w0
        c1 = proc.cpu_times()
        cpu = (c1.user - c0.user) + (c1.system - c0.system)
        dur = len(audio) / eng.sample_rate
        rows.append({"wall_s": wall, "ttfa_s": ttfa, "audio_s": dur, "rtf": wall / dur if dur else None, "cpu_pct": 100 * cpu / wall})
    gpu = None
    if key == "hima_mlx":
        import mlx.core as mx
        get_peak = getattr(mx, "get_peak_memory", None) or getattr(getattr(mx, "metal", None), "get_peak_memory", None)
        gpu = {"peak_gpu_memory_mb": round(get_peak() / 1e6, 1) if get_peak else None}
    med = lambda k: round(float(np.median([r[k] for r in rows if r[k] is not None])), 3)
    p95 = lambda k: round(float(np.percentile([r[k] for r in rows if r[k] is not None], 95)), 3)
    res = {"engine": key, "voice": eng.default_voice, "label": eng.label, "backend": eng.backend, "threads": getattr(eng, "threads", None),
           "asset_bytes": E.dir_size(eng.assets()), "runtime_dep_bytes": pkg_size(RUNTIME_PKGS.get(key, [])),
           "rss_before_mb": round(rss0, 1), "rss_loaded_mb": round(rss_loaded, 1), "rss_after_synth_mb": round(_rss(), 1),
           "incremental_rss_mb": round(_rss() - rss0, 1), "cold_init_s": round(init_s, 3), "first_synth_s": round(first_s, 3),
           "warm_total_s_median": med("wall_s"), "warm_total_s_p95": p95("wall_s"), "ttfa_s_median": med("ttfa_s"), "ttfa_s_p95": p95("ttfa_s"),
           "rtf_median": med("rtf"), "cpu_pct_median": med("cpu_pct"), "gpu": gpu, "n": len(rows),
           "ttfa_method": "first streamed 80 ms frame" if eng.streaming else "first sentence synthesized on its own (ECHO plays it while the rest is made)"}
    if key == "macos":
        res["note"] = "say renders to a file here; the speech synthesizer runs in a separate system process, so its CPU is not in cpu_pct"
    return res


# ------------------------------------------------------------------------------------------ Mirage impact
def _mirage_worker(seconds: float, out_path: str) -> None:
    import cv2
    from backend.perception.mirage import MirageEngine
    cap = cv2.VideoCapture(str(ROOT / "data/recordings/synthetic_desk.mp4"))
    cap.set(cv2.CAP_PROP_POS_MSEC, 15000)
    ok, frame = cap.read()
    m = MirageEngine()
    m.load()
    for _ in range(3):
        m.describe(frame)
    res = []
    end = time.time() + seconds
    while time.time() < end:
        t = time.time()
        r = m.describe(frame)
        res.append((t, r.model_ms))
    Path(out_path).write_text(json.dumps(res))


def cmd_mirage(key: str, seconds: float = 30.0) -> dict:
    """Mirage on a fixed frame in one process; the TTS engine synthesizing back-to-back in this one, for the middle third."""
    from backend.audio.speech import engines as E
    from backend.audio.speech.normalize import normalize
    tmp = OUT / f".mirage_{key}.json"
    p = subprocess.Popen([sys.executable, __file__, "_mirage_worker", "--seconds", str(seconds), "--out", str(tmp)], cwd=ROOT)
    eng = E.make(key)
    eng.load()
    prof = eng.profile_for(eng.default_voice) if key == "macos" else eng.default_profile
    texts = [normalize(b, prof).text if prof != "roman" else normalize(a, "roman").text for b, a in SENTENCES]
    eng.synth(texts[0])
    time.sleep(seconds / 3 + 6)          # Mirage load (~1 s) + baseline window
    t_on = time.time()
    n = 0
    while time.time() < t_on + seconds / 3:
        eng.synth(texts[n % len(texts)], seed=n)
        n += 1
    t_off = time.time()
    p.wait()
    rows = json.loads(tmp.read_text())
    tmp.unlink()
    base = [ms for t, ms in rows if t < t_on - 0.5 or t > t_off + 0.5]
    during = [ms for t, ms in rows if t_on <= t <= t_off]
    f = lambda v: {"n": len(v), "median_ms": round(float(np.median(v)), 1) if v else None, "p95_ms": round(float(np.percentile(v, 95)), 1) if v else None}
    return {"engine": key, "utterances_during": n, "mirage_without_tts": f(base), "mirage_during_tts": f(during)}


# ------------------------------------------------------------------------------------------ listening page
def cmd_page() -> None:
    manifest = json.loads((OUT / "manifest.json").read_text())
    configs = list(dict.fromkeys((c["engine"], c["voice"], c["format"]) for c in manifest["clips"]))
    by = {(c["engine"], c["voice"], c["format"], c["sentence"]): c for c in manifest["clips"]}
    rows = []
    for s in manifest["sentences"]:
        cells = []
        for e, v, f in configs:
            c = by.get((e, v, f, s["n"]))
            if c and c["file"]:
                tip = html.escape(c["input"]) + (f" | ASR: {html.escape(c.get('asr_text', ''))}" if c.get("asr_text") else "")
                cells.append(f'<td title="{tip}"><audio controls preload="none" src="{html.escape(c["file"])}"></audio>'
                             f'<label><input type="radio" name="r{s["n"]}_{e}_{v}_{f}" data-k="{e}|{v}|{f}|{s["n"]}">rate</label></td>')
            else:
                cells.append(f'<td class="na">{html.escape(c["error"]) if c and c.get("error") else "—"}</td>')
        rows.append(f'<tr><th><b>{s["n"]:02d}</b> {html.escape(s["B"])}<br><small>{html.escape(s["A"])}</small></th>{"".join(cells)}</tr>')
    head = "".join(f"<th>{html.escape(e)}<br>{html.escape(v)}<br><span class=f>{f} · {html.escape(FORMATS[f])}</span></th>" for e, v, f in configs)
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>ECHO voice comparison</title>
<style>
body{{font-family:-apple-system,Helvetica,sans-serif;background:#F5F3EB;color:#171717;margin:24px}}
h1{{font-weight:900;letter-spacing:-.02em;margin:0 0 6px}} p{{max-width:980px}}
.wrap{{overflow:auto;border:3px solid #171717;box-shadow:6px 6px 0 #171717;background:#fff}}
table{{border-collapse:collapse;font-size:12px}} th,td{{border:1px solid #171717;padding:6px;vertical-align:top}}
thead th{{position:sticky;top:0;background:#E5FA42;font-family:Menlo,monospace;font-size:11px;min-width:170px}}
tbody th{{text-align:left;min-width:320px;background:#F5F3EB;position:sticky;left:0}} small{{color:#555}}
.f{{font-weight:400}} audio{{width:160px;height:30px}} td.na{{color:#999}} label{{display:block;font-size:10px;color:#555}}
.key{{background:#B8B5F5;border:3px solid #171717;padding:8px 12px;display:inline-block;margin:8px 0}}
</style></head><body>
<h1>ECHO · VOICE COMPARISON</h1>
<p>Real audio generated on this Mac by <code>scripts/voice_bench.py samples</code>. Same 15 sentences, every engine and voice, in up to four input
formats (A Roman Hinglish · B mixed as written · C phonetic Devanagari · D native mixed, normalized). Hover a cell for the exact input text and
what local Whisper heard. Nothing here is rated automatically for naturalness: that is your call. Use the radio buttons to mark the best
take per sentence; your picks stay in this browser and can be exported.</p>
<div class="key">Listening checklist: Hindi pronunciation · English words · switching · same speaker · pauses · "eight thirty-five PM" · object names · robotic artefacts</div>
<button onclick="exportPicks()">Export my picks (JSON)</button>
<div class="wrap"><table><thead><tr><th>Sentence</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<script>
const K="echo-voice-picks";const picks=JSON.parse(localStorage.getItem(K)||"{{}}");
document.querySelectorAll("input[type=radio]").forEach(r=>{{const [e,v,f,n]=r.dataset.k.split("|");r.name="s"+n;
 if(picks[n]===r.dataset.k)r.checked=true;r.onchange=()=>{{picks[n]=r.dataset.k;localStorage.setItem(K,JSON.stringify(picks));}};}});
function exportPicks(){{const b=new Blob([JSON.stringify(picks,null,1)],{{type:"application/json"}});const a=document.createElement("a");
 a.href=URL.createObjectURL(b);a.download="echo-voice-picks.json";a.click();}}
document.addEventListener("play",e=>{{document.querySelectorAll("audio").forEach(a=>{{if(a!==e.target)a.pause();}});}},true);
</script></body></html>"""
    (OUT / "index.html").write_text(page)
    print(f"wrote {OUT / 'index.html'}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["samples", "asr", "perf", "mirage", "all", "page", "_mirage_worker"])
    ap.add_argument("--engine")
    ap.add_argument("--voice")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "_mirage_worker":
        _mirage_worker(a.seconds, a.out)
        return 0
    if a.cmd == "samples":
        cmd_samples(a.engine)
    elif a.cmd == "asr":
        cmd_asr()
    elif a.cmd == "page":
        cmd_page()
    elif a.cmd in ("perf", "mirage"):
        res = cmd_perf(a.engine, a.voice) if a.cmd == "perf" else cmd_mirage(a.engine, a.seconds)
        print(json.dumps(res, ensure_ascii=False))
    elif a.cmd == "all":
        data = json.loads(EVAL.read_text()) if EVAL.exists() else {}
        data.setdefault("perf", {}), data.setdefault("mirage", {})
        for key in ("macos", "hima_onnx", "hima_mlx", "kokoro", "indus"):
            for sub, store in (("perf", data["perf"]), ("mirage", data["mirage"])):
                r = subprocess.run([sys.executable, __file__, sub, "--engine", key, "--seconds", str(a.seconds)], cwd=ROOT,
                                   capture_output=True, text=True)
                line = (r.stdout.strip().splitlines() or ["{}"])[-1]
                try:
                    store[key] = json.loads(line)
                except json.JSONDecodeError:
                    store[key] = {"error": (r.stderr or r.stdout)[-600:]}
                print(sub, key, json.dumps(store[key], ensure_ascii=False)[:300])
        data["measured_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        EVAL.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
