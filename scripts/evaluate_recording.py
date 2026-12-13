"""Run ECHO's real perception pipeline offline over a recorded video and score it
against ground truth.

    Mirage (real inference) -> tracker -> hybrid matcher -> state machine -> rules

Nothing is simulated inside the pipeline: the only difference from live use is
that frames come from a file and time comes from the frame index. Works for
SYNTHETIC videos (scripts/synthetic_desk.py) and for real recordings labelled
with the same JSON format (scripts/label_recording.py writes a template).

    .venv/bin/python scripts/evaluate_recording.py data/recordings/synthetic_desk.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def truth_at(meta: dict, t: float) -> dict | None:
    for s in meta["segments"]:
        if s["start"] <= t < s["end"]:
            return s
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--truth")
    ap.add_argument("--idle", type=float, default=None, help="override idle interval (s)")
    ap.add_argument("--burst", type=float, default=None, help="override burst interval (s)")
    ap.add_argument("--no-background", action="store_true", help="do not capture a calibration background (ablation)")
    ap.add_argument("--backends", default=None, help="matcher cues to enable, e.g. histogram,orb,size (ablation)")
    ap.add_argument("--out")
    a = ap.parse_args()

    video = Path(a.video)
    meta = json.loads(Path(a.truth or video.with_suffix(".truth.json")).read_text())
    tmp = Path(tempfile.mkdtemp(prefix="echo-eval-"))
    os.environ["ECHO_DATA_DIR"] = str(tmp)

    import cv2
    from backend.perception.camera import Frame
    from backend.perception.monitor import TRANSITIONAL
    from backend.rules.schema import Channel, Condition, Rule
    from backend.service import EchoApp
    from backend.matching.matcher import HybridMatcher

    app = EchoApp(data_dir=tmp, db_path=tmp / "eval.sqlite", start_hardware=False)
    app.monitor.input_label = f"{meta.get('kind', 'RECORDED')} FILE · {video.name}"
    if a.backends:
        app.monitor.matcher = HybridMatcher(app.settings.matching, set(a.backends.split(",")))
    p = app.settings.perception
    idle = a.idle or p.idle_interval_s
    burst = a.burst or p.burst_interval_s
    app.mirage.load()

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or meta.get("fps", 10)
    base = time.time() - meta["duration_s"] - 5       # a real epoch; t = base + video time
    next_t, burst_until, idx = 0.0, -1.0, 0
    enrolled = calibrated = False
    rows, transitions, mirage_ms = [], [], []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        vt = idx / fps
        idx += 1
        if not calibrated and vt >= meta.get("background_t", 1.0):
            rel = app.monitor._save_image(img, "background", None, base + vt)
            prof = app.store.save_profile(app.monitor.camera_id, "eval", meta.get("desk_region"), img.shape[1], img.shape[0],
                                          None if a.no_background else rel)
            app.monitor.apply_profile(prof)
            app.monitor.scene.set_desk_region(meta.get("desk_region"), img.shape[:2])
            calibrated = True
        if not enrolled and vt >= meta["enroll"]["t"]:
            r = app.monitor.process(Frame(idx, base + vt, img), now=base + vt)
            res = app.monitor.enroll(meta["object"], img, meta["enroll"]["box"], app.monitor._label_for_box(meta["enroll"]["box"]), None,
                                     True, base + vt)
            oid = res["object_id"]
            app.rules.create(Rule(name="eval", target_type="object", target_id=oid, target_name=meta["object"],
                                  condition=Condition.object_missing, channels=[Channel.local], created_by="eval"))
            app.rules.create(Rule(name="eval-back", target_type="object", target_id=oid, target_name=meta["object"],
                                  condition=Condition.object_reappeared, channels=[Channel.local], created_by="eval"))
            enrolled = True
            next_t = vt + idle
            continue
        if vt + 1e-6 < next_t:
            continue
        r = app.monitor.process(Frame(idx, base + vt, img), now=base + vt)
        app.rules.tick(base + vt, app.monitor.object_state)
        mirage_ms.append(r["timings"]["mirage_ms"])
        if r["scene_quality"]["motion"] > p.motion_trigger or any(o.sm.state in TRANSITIONAL for o in app.monitor.objects.values()):
            burst_until = vt + p.burst_hold_s
        next_t = vt + (burst if vt < burst_until else idle)
        for x in r["transitions"]:
            transitions.append({"vt": round(x["t"] - base, 2), "from": x["from"], "to": x["to"], "reason": x["reason"]})
        if enrolled and r["objects"]:
            o = r["objects"][0]
            tr = truth_at(meta, vt)
            rows.append({"vt": round(vt, 2), "truth": tr["truth"] if tr else None, "status": o["match"]["status"] if o["match"] else None,
                         "method": o["match"]["method"] if o["match"] else None, "score": o["match"]["score"] if o["match"] else None,
                         "state": o["state"], "quality": r["scene_quality"]["quality"],
                         "cues": o["match"]["cues"] if o["match"] else None})

    # ---------------------------------------------------------------- scoring
    expect_res = []
    for ex in meta.get("expect", []):
        hit = next((x for x in transitions if x["to"] == ex["state"] and ex["t"] <= x["vt"] <= ex["t"] + 30), None)
        expect_res.append({"expected": ex["state"], "truth_change_at": ex["t"], "detected_at": hit and hit["vt"],
                           "latency_s": round(hit["vt"] - ex["t"], 2) if hit else None, "ok": hit is not None})
    violations = []
    for nv in meta.get("never", []):
        violations += [x for x in transitions if x["to"] == nv["state"] and nv["start"] <= x["vt"] < nv["end"]]
    agree = {"present": "found", "absent": "absent"}
    scored = [r for r in rows if r["truth"] in ("present", "absent")]
    correct = sum(1 for r in scored if r["status"] == agree[r["truth"]])
    wrong_found = sum(1 for r in scored if r["truth"] == "absent" and r["status"] == "found")
    wrong_absent = sum(1 for r in scored if r["truth"] == "present" and r["status"] == "absent")
    occl = [r for r in rows if r["truth"] == "occluded"]
    occl_ok = sum(1 for r in occl if r["status"] in ("occluded", "uncertain"))
    notes = app.store.notifications(limit=100)
    result = {
        "video": video.name, "kind": meta.get("kind"), "object_source": meta.get("object_source"), "background_source": meta.get("background_source"),
        "settings": {"idle_s": idle, "burst_s": burst, "background_reference": not a.no_background, "backends": a.backends or "all",
                     "state": app.settings.state.__dict__},
        "observations": len(rows), "mirage_ms_avg": round(sum(mirage_ms) / max(1, len(mirage_ms)), 1),
        "per_observation": {"scored": len(scored), "agree": correct, "accuracy": round(correct / max(1, len(scored)), 3),
                            "found_while_absent": wrong_found, "absent_while_present": wrong_absent,
                            "occluded_obs": len(occl), "occluded_not_called_absent_or_found": occl_ok},
        "expectations": expect_res, "false_confirmed_missing": violations,
        "alerts_enqueued": [{"title": n["title"], "status": n["status"], "episode": n["episode"]} for n in notes],
        "transitions": transitions,
    }
    out = Path(a.out) if a.out else None
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result | {"rows": rows}, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "transitions"}, indent=1))
    print("\ntransitions:")
    for x in transitions:
        print(f"  {x['vt']:6.1f}s  {x['from']:>18} -> {x['to']:<18} {x['reason'][:90]}")
    app.shutdown()
    shutil.rmtree(tmp, ignore_errors=True)
    return 0 if all(e["ok"] for e in expect_res) and not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
