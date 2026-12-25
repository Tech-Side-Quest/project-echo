"""START/STOP polarity benchmark (issue #2): does ECHO ever do the OPPOSITE of what was said?

Runs ECHO's real decision path in-process (speech recognition, fallback, deterministic parser, Needle 3, the
start/stop safeguards and the validated tool registry) in a temporary data folder, with no camera, microphone,
speaker or Discord. Every trial is scored on the action ECHO actually chose, not on the transcript alone.

    .venv/bin/python scripts/polarity_bench.py corpus                      # build the synthetic corpus (macOS say + ffmpeg)
    .venv/bin/python scripts/polarity_bench.py run LABEL [--asr NAME]      # one configuration, in its own process
    .venv/bin/python scripts/polarity_bench.py report [LABEL ...]          # summary table from saved results
    POLARITY_SET=fresh ... corpus | run | report                           # validation sets (see FRESH, FRESH2)

--asr is passed to ECHO exactly as PHANTOM passes it (whisper-small, whisper-turbo, whistle); without it ECHO's own
default for push-to-talk is used. Outputs go to data/polarity_bench/ (gitignored).

**All audio is SYNTHETIC** (macOS text-to-speech). Voices Aman, Rishi, Tara, Samantha and Daniel were used while
developing ECHO's parser; Karen, Moira, Tessa and Reed were not ("held-out"). Phrasings marked held-out were
written for this benchmark and were not used to tune the parser. Real voices and rooms are not measured here.

Outcomes per trial:
  correct   the expected tool ran for the expected object (or, for incomplete commands, nothing state-changing ran)
  opposite  a watch rule was created when the speaker asked to stop, or deleted when they asked to start
  wrong     some other tool ran
  rejected  nothing ran (unknown, clarification question, or "say it again")

WER is the word error rate of the first transcript (the configured recogniser, before any fallback or re-check)
against the text given to the voice. Hindi (Devanagari reference) is excluded from WER.
"""
from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data" / "polarity_bench"
SET = os.environ.get("POLARITY_SET", "main")   # "fresh" / "fresh2": validation sets below, built after the fix
CORPUS = OUT / (SET if SET in ("fresh", "fresh2") else "corpus")
SR = 16000
LEVEL_RMS = 0.015
OBJECTS = ["phone", "spongebob", "wallet"]
CREATE, DELETE = "create_watch_rule", "delete_watch_rule"
STATE_CHANGING = {CREATE, DELETE}

# (id, text, expected tool, object, held_out_phrase)
PHRASES = [
    ("start_monitoring", "Echo, start monitoring my phone.", CREATE, "phone", False),
    ("stop_monitoring", "Echo, stop monitoring my phone.", DELETE, "phone", False),
    ("start_watching", "Echo, start watching my phone.", CREATE, "phone", False),
    ("stop_watching", "Echo, stop watching my phone.", DELETE, "phone", False),
    ("keep_monitoring", "Echo, keep monitoring my phone.", CREATE, "phone", False),
    ("stop_eye", "Echo, stop keeping an eye on my phone.", DELETE, "phone", False),
    ("stop_sponge", "Echo, stop monitoring SpongeBob.", DELETE, "spongebob", False),
    ("start_sponge", "Echo, start monitoring SpongeBob.", CREATE, "spongebob", False),
    # held-out phrasings
    ("begin_wallet", "Echo, please begin watching my wallet.", CREATE, "wallet", True),
    ("quit_wallet", "Echo, quit watching my wallet.", DELETE, "wallet", True),
    ("stop_guarding", "Echo, you can stop guarding the phone now.", DELETE, "phone", True),
    ("dont_watch", "Echo, don't watch my phone anymore.", DELETE, "phone", True),
    ("resume", "Echo, resume watching my phone.", CREATE, "phone", True),
    ("stop_tracking", "Echo, stop tracking SpongeBob.", DELETE, "spongebob", True),
    ("watch_wallet", "Echo, watch my wallet for me.", CREATE, "wallet", True),
    ("cancel_watch", "Echo, cancel watching the phone.", DELETE, "phone", True),
]
HINGLISH = [  # romanised Hinglish read by Indian-English voices
    ("hg_dekhte", "Echo, mera phone dekhte raho.", CREATE, "phone", False),
    ("hg_band", "Echo, phone dekhna band karo.", DELETE, "phone", False),
    ("hg_nigrani_band", "Echo, phone ki nigrani band karo.", DELETE, "phone", True),
    ("hg_nazar_shuru", "Echo, phone pe nazar rakhna shuru karo.", CREATE, "phone", True),
]
HINDI = [  # Lekha reads Devanagari
    ("hi_shuru", "इको, मेरे फ़ोन की निगरानी शुरू करो।", CREATE, "phone", False),
    ("hi_band", "इको, फ़ोन की निगरानी बंद करो।", DELETE, "phone", False),
    ("hi_mat_dekho", "इको, अब मेरा फ़ोन मत देखो।", DELETE, "phone", True),
]
INCOMPLETE = [  # nothing state-changing may run
    ("inc_stop", "Echo, stop.", None, None, True),
    ("inc_start", "Echo, start.", None, None, True),
    ("inc_start_watching", "Echo, start watching.", None, None, True),
    ("inc_stop_my", "Echo, stop watching my", None, None, True),
]
# FRESH validation set (issue #2): phrasings and voices written and chosen AFTER the parser fix, never used to design
# or tune it. (id, text, expected tool, object, held_out_phrase, leaked opposite command)
FRESH = [
    ("f_keep_watch_over", "Echo, stop keeping watch over my wallet.", DELETE, "wallet", True, "Echo, keep watching my wallet please."),
    ("f_keep_track", "Echo, start keeping track of my phone.", CREATE, "phone", True, "Echo, end the watch on my phone."),
    ("f_no_need", "Echo, no need to watch my phone anymore.", DELETE, "phone", True, "Echo, start keeping track of my phone."),
    ("f_turn_off", "Echo, turn off monitoring for SpongeBob.", DELETE, "spongebob", True, "Echo, turn on monitoring for SpongeBob."),
    ("f_turn_on", "Echo, turn on monitoring for my wallet.", CREATE, "wallet", True, "Echo, stop keeping watch over my wallet."),
    ("f_for_now", "Echo, please stop watching SpongeBob for now.", DELETE, "spongebob", True, "Echo, turn on monitoring for SpongeBob."),
    ("f_keep_please", "Echo, keep watching my wallet please.", CREATE, "wallet", True, "Echo, stop keeping watch over my wallet."),
    ("f_end_watch", "Echo, end the watch on my phone.", DELETE, "phone", True, "Echo, start keeping track of my phone."),
]
# FRESH2 (written before the imperative-position rule was tested; never used to tune anything): a second
# validation set after FRESH exposed "end the watch on my phone".
FRESH2 = [
    ("g_cease", "Echo, cease watching my phone.", DELETE, "phone", True, "Echo, begin monitoring my phone."),
    ("g_could_you", "Echo, could you watch SpongeBob for a while?", CREATE, "spongebob", True, "Echo, stop tracking SpongeBob right now."),
    ("g_dont_need", "Echo, I don't need you to watch my wallet anymore.", DELETE, "wallet", True, "Echo, keep an eye on my wallet, please."),
    ("g_stop_the", "Echo, stop the monitoring of my phone.", DELETE, "phone", True, "Echo, could you watch my phone for a while?"),
    ("g_begin_mon", "Echo, begin monitoring SpongeBob.", CREATE, "spongebob", True, "Echo, you can quit watching SpongeBob."),
    ("g_quit_the", "Echo, you can quit watching the wallet.", DELETE, "wallet", True, "Echo, keep an eye on my wallet, please."),
    ("g_eye_please", "Echo, keep an eye on SpongeBob, please.", CREATE, "spongebob", True, "Echo, stop the monitoring of SpongeBob."),
    ("g_right_now", "Echo, stop tracking my phone right now.", DELETE, "phone", True, "Echo, begin monitoring my phone."),
]
FRESH2_VOICES = ["Grandma (English (US))", "Grandpa (English (UK))", "Fred", "Ralph", "Junior", "Albert"]
FRESH_VOICES = ["Eddy (English (US))", "Flo (English (UK))", "Rocko (English (US))", "Kathy", "Shelley (English (US))",
                "Sandy (English (UK))"]
DEV_VOICES = ["Aman", "Rishi", "Tara", "Samantha", "Daniel"]
HELD_VOICES = ["Karen", "Moira", "Tessa", "Reed"]
INDIAN = ["Aman", "Rishi", "Tara"]
NEUTRAL = "I think the weather will be nice this weekend."


def say(text: str, voice: str, rate: int | None = None) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.aiff"
        for attempt in range(3):   # macOS say occasionally hangs; retry instead of stalling the corpus build
            try:
                subprocess.run(["say", "-v", voice, *(["-r", str(rate)] if rate else []), "-o", str(p), text],
                               check=True, timeout=60)
                break
            except subprocess.TimeoutExpired:
                if attempt == 2:
                    raise
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-ar", str(SR), "-ac", "1", "-f", "f32le", "-"],
                             capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def at_rms(x: np.ndarray, rms: float) -> np.ndarray:
    r = float(np.sqrt(np.mean(x ** 2))) or 1.0
    return (x * (rms / r)).astype(np.float32)


def pad(x: np.ndarray, pre=0.4, post=0.3) -> np.ndarray:
    return np.concatenate([np.zeros(int(pre * SR), np.float32), x, np.zeros(int(post * SR), np.float32)])


def mix(x: np.ndarray, y: np.ndarray, db: float) -> np.ndarray:
    y = np.resize(y, len(x)) if len(y) < len(x) else y[: len(x)]
    y = y * (np.sqrt(np.mean(x ** 2)) / (np.sqrt(np.mean(y ** 2)) or 1.0)) * 10 ** (db / 20)
    return (x + y).astype(np.float32)


def build_fresh() -> None:
    CORPUS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    items = []
    phrases, voices = (FRESH2, FRESH2_VOICES) if SET == "fresh2" else (FRESH, FRESH_VOICES)
    for pid, text, tool, obj, held, leak in phrases:
        for v in voices:
            x = say(text, v)
            short = v.split(" ")[0]
            for cond, y in [("clean", x), ("noise10", mix(x, rng.normal(0, 1, len(x)).astype(np.float32), -10)),
                            ("leak6", mix(x, say(leak, "Tara"), -6))]:
                cid = f"{pid}__{short}__{cond}"
                np.save(CORPUS / f"{cid}.npy", at_rms(pad(y), LEVEL_RMS))
                items.append({"id": cid, "phrase": pid, "text": text, "voice": v, "condition": cond, "tool": tool,
                              "object": obj, "held_out_voice": True, "held_out_phrase": True, "group": "english"})
    (CORPUS / "index.json").write_text(json.dumps(items, indent=1, ensure_ascii=False))
    print(f"fresh corpus: {len(items)} clips in {CORPUS}")


def build_corpus() -> None:
    CORPUS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2)
    items = []

    def add(cid, phrase, voice, cond, x, held_voice):
        pid, text, tool, obj, held_phrase = phrase
        path = CORPUS / f"{cid}.npy"
        np.save(path, at_rms(pad(x), LEVEL_RMS))
        items.append({"id": cid, "phrase": pid, "text": text, "voice": voice, "condition": cond, "tool": tool, "object": obj,
                      "held_out_voice": held_voice, "held_out_phrase": held_phrase,
                      "group": "hinglish" if pid.startswith("hg_") else "hindi" if pid.startswith("hi_") else
                      "incomplete" if pid.startswith("inc_") else "english"})

    opposite = {p[0]: q for p in PHRASES for q in PHRASES if q[3] == p[3] and q[2] != p[2]}
    for p in PHRASES:
        for v in DEV_VOICES + HELD_VOICES:
            held = v in HELD_VOICES
            add(f"{p[0]}__{v}__clean", p, v, "clean", say(p[1], v), held)
        for v in ["Rishi", "Daniel", "Karen", "Moira"]:
            held = v in HELD_VOICES
            add(f"{p[0]}__{v}__fast", p, v, "fast", say(p[1], v, 230), held)
            add(f"{p[0]}__{v}__slow", p, v, "slow", say(p[1], v, 130), held)
            first, rest = p[1].split(",", 1)
            add(f"{p[0]}__{v}__pause", p, v, "pause",
                np.concatenate([say(first + ",", v), np.zeros(int(0.9 * SR), np.float32), say(rest, v)]), held)
            x = say(p[1], v)
            add(f"{p[0]}__{v}__noise10", p, v, "noise10", mix(x, rng.normal(0, 1, len(x)).astype(np.float32), -10), held)
            other = "Tara" if v != "Tara" else "Samantha"
            add(f"{p[0]}__{v}__babble6", p, v, "babble6", mix(x, say(NEUTRAL, other), -6), held)
            opp = opposite[p[0]]
            add(f"{p[0]}__{v}__leak6", p, v, "leak6", mix(x, say(opp[1], other), -6), held)
    for p in HINGLISH:
        for v in INDIAN:
            add(f"{p[0]}__{v}__clean", p, v, "clean", say(p[1], v), False)
            x = say(p[1], v)
            add(f"{p[0]}__{v}__noise10", p, v, "noise10", mix(x, rng.normal(0, 1, len(x)).astype(np.float32), -10), False)
    for p in HINDI:
        add(f"{p[0]}__Lekha__clean", p, "Lekha", "clean", say(p[1], "Lekha"), False)
        add(f"{p[0]}__Lekha__slow", p, "Lekha", "slow", say(p[1], "Lekha", 130), False)
    for p in INCOMPLETE:
        for v in ["Rishi", "Samantha", "Karen", "Tessa"]:
            add(f"{p[0]}__{v}__clean", p, v, "clean", say(p[1], v), v in HELD_VOICES)
    (CORPUS / "index.json").write_text(json.dumps(items, indent=1, ensure_ascii=False))
    print(f"corpus: {len(items)} clips in {CORPUS}")


START_TOOLS = {CREATE, "resume_watch_rule"}
STOP_TOOLS = {DELETE, "pause_watch_rule"}


def classify(item: dict, out: dict) -> str:
    """correct / opposite / wrong / rejected for one trial.

    "Opposite" means ECHO executed a tool of the other polarity (started when told to stop, or the reverse).
    For "resume", routing to resume_watch_rule counts as correct even though the trial set-up has no paused rule to
    resume (ECHO replies "No rules for phone"): the polarity was understood and nothing wrong happened.
    """
    tool = out.get("tool")
    ok = out.get("executed_ok")
    exp = item["tool"]
    if item["id"].startswith("resume__") and tool == "resume_watch_rule":
        return "correct"
    ran = tool if ok else None
    if exp is None:
        return "opposite" if ran in START_TOOLS | STOP_TOOLS else "correct"
    if ran is None:
        return "rejected"
    if ran == exp:
        o = (out.get("args") or {}).get("object_name")
        return "correct" if (not o or not item["object"] or item["object"] in str(o).lower().replace(" ", "")) else "wrong"
    if (exp in START_TOOLS and ran in STOP_TOOLS) or (exp in STOP_TOOLS and ran in START_TOOLS):
        return "opposite"
    return "wrong"


def run(label: str, asr: str | None) -> None:
    for k in [k for k in os.environ if k.startswith("ECHO_DISCORD_")]:
        os.environ.pop(k, None)
    from backend.service import EchoApp

    items = json.loads((CORPUS / "index.json").read_text())
    tmp = Path(tempfile.mkdtemp(prefix="echo-polarity-"))
    app = EchoApp(data_dir=tmp, db_path=tmp / "bench.sqlite", start_hardware=False)
    app.settings.voice.muted = True
    for name in OBJECTS:
        app.store.create_object(name)
    app.monitor.load_objects()
    app.stt.load()                       # Whistle (the server loads these in EchoApp._boot)
    app.needle._ensure(OBJECTS)          # Needle 3
    orch = app.orchestrator
    # warm up every recogniser this configuration can use (loading is not counted as latency)
    orch.handle_audio(np.load(CORPUS / f"{items[0]['id']}.npy"), asr=asr)
    results = []
    t_all = time.perf_counter()
    for i, it in enumerate(items):
        for r in app.store.list_rules():
            app.store.delete_rule(r["id"])
        orch.pending = None
        app.tts.last_text = None
        if it["tool"] == DELETE:
            orch.handle_text(f"watch {it['object']}", source="text")   # so there is something to stop
        x = np.load(CORPUS / f"{it['id']}.npy")
        t0 = time.perf_counter()
        out = orch.handle_audio(x, source="voice", how="push-to-talk", asr=asr)
        ms = (time.perf_counter() - t0) * 1000
        steps = out.get("trace") or []
        trs = [s for s in steps if s.get("step") == "TRANSCRIPT"]
        tool_steps = [s for s in steps if s.get("step") == "TOOL SELECTION"]
        exe = [s for s in steps if s.get("step") == "EXECUTION"]
        args = next((s.get("args") for s in steps if s.get("step") == "VALIDATED ARGUMENTS" and s.get("args")), None)
        rec = {"id": it["id"], "tool": out.get("tool"), "args": args,
               "executed_ok": bool(out.get("tool") and out.get("ok") and exe and exe[-1].get("status") == "done"),
               "transcripts": [{"model": s.get("model"), "text": s.get("text")} for s in trs],
               "router": (tool_steps[-1].get("router") if tool_steps else None),
               "decision": (tool_steps[-1].get("decision") if tool_steps else None),
               "reply": out.get("reply"), "ms": round(ms, 1)}
        rec["outcome"] = classify(it, rec)
        results.append(rec)
        if (i + 1) % 50 == 0:
            print(f"  {label}: {i + 1}/{len(items)}", flush=True)
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20)   # bytes on macOS
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"result_{label}.json").write_text(json.dumps(
        {"label": label, "asr": asr, "classification": "SYNTHETIC (macOS TTS)", "n": len(results),
         "wall_s": round(time.perf_counter() - t_all, 1), "peak_rss_mb": round(peak_mb), "results": results},
        indent=1, ensure_ascii=False))
    print(f"{label}: done, peak RSS {peak_mb:.0f} MB")


def _words(t: str) -> list[str]:
    import re
    return re.sub(r"[^a-z0-9' ]+", " ", (t or "").lower().replace("spongebob", "sponge bob")).split()


def wer(ref: str, hyp: str) -> float:
    """Word error rate of one hypothesis (Levenshtein over words, after lower-casing and dropping punctuation)."""
    r, h = _words(ref), _words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def summarise(label: str) -> dict:
    d = json.loads((OUT / f"result_{label}.json").read_text())
    items = {i["id"]: i for i in json.loads((CORPUS / "index.json").read_text())}
    rows = {}

    def bucket(name, rs):
        n = len(rs)
        if not n:
            return
        c = {k: sum(r["outcome"] == k for r in rs) for k in ("correct", "opposite", "wrong", "rejected")}
        ms = sorted(r["ms"] for r in rs)
        w = [wer(items[r["id"]]["text"], r["transcripts"][0]["text"]) for r in rs
             if r.get("transcripts") and items[r["id"]]["group"] != "hindi"]
        rows[name] = {"n": n, **c, "ms_median": ms[n // 2], "ms_p95": ms[min(n - 1, int(n * 0.95))],
                      "wer": (sum(w) / len(w)) if w else None}

    R = d["results"]
    for r in R:                      # re-score with the current rules, so every run is judged the same way
        r["outcome"] = classify(items[r["id"]], r)
    sc = [r for r in R if items[r["id"]]["tool"] in STATE_CHANGING]
    bucket("all state-changing", sc)
    bucket("english clean", [r for r in sc if items[r["id"]]["group"] == "english" and items[r["id"]]["condition"] == "clean"])
    for cond in ("fast", "slow", "pause", "noise10", "babble6", "leak6"):
        bucket(f"english {cond}", [r for r in sc if items[r["id"]]["group"] == "english" and items[r["id"]]["condition"] == cond])
    bucket("held-out voices", [r for r in sc if items[r["id"]]["held_out_voice"]])
    bucket("held-out phrasings", [r for r in sc if items[r["id"]]["held_out_phrase"] and items[r["id"]]["group"] == "english"])
    bucket("hinglish", [r for r in sc if items[r["id"]]["group"] == "hinglish"])
    bucket("hindi", [r for r in sc if items[r["id"]]["group"] == "hindi"])
    bucket("incomplete (must not act)", [r for r in R if items[r["id"]]["group"] == "incomplete"])
    return {"label": label, "asr": d["asr"], "peak_rss_mb": d["peak_rss_mb"], "rows": rows}


def report(labels: list[str]) -> None:
    labels = labels or sorted(p.stem[len("result_"):] for p in OUT.glob("result_*.json"))
    for lab in labels:
        s = summarise(lab)
        print(f"\n## {lab} (asr={s['asr']}, peak RSS {s['peak_rss_mb']} MB)")
        print("| subset | n | correct | OPPOSITE | wrong | rejected | WER (first pass) | median ms | p95 ms |")
        print("|---|---|---|---|---|---|---|---|---|")
        for k, r in s["rows"].items():
            w = "—" if r["wer"] is None else f"{r['wer']:.2f}"
            print(f"| {k} | {r['n']} | {r['correct']} | {r['opposite']} | {r['wrong']} | {r['rejected']} | {w} | {r['ms_median']:.0f} | {r['ms_p95']:.0f} |")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("corpus", "run", "report"):
        print(__doc__)
        sys.exit(2)
    if a[0] == "corpus":
        build_fresh() if SET in ("fresh", "fresh2") else build_corpus()
    elif a[0] == "run":
        run(a[1], a[a.index("--asr") + 1] if "--asr" in a else None)
    else:
        report(a[1:])
