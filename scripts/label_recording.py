"""Ground-truth helper for REAL desk recordings (the evaluation protocol in docs/EVALUATION_REPORT.md).

1. Record a clip with QuickTime or ffmpeg and save it under data/recordings/ (git-ignored).
2. Write a template next to it:
       .venv/bin/python scripts/label_recording.py data/recordings/desk1.mov --object wallet
3. Export frames to read box coordinates (normalised 0..1, [x1, y1, x2, y2]):
       .venv/bin/python scripts/label_recording.py data/recordings/desk1.mov --frames 5,12,40
4. Edit desk1.truth.json by hand: enroll time and box, segments, expect, never.
5. Check it:   .venv/bin/python scripts/label_recording.py data/recordings/desk1.mov --validate
6. Score it:   .venv/bin/python scripts/evaluate_recording.py data/recordings/desk1.mov

Labels are written by a person watching the clip. This script never guesses them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

STATES = {"CONFIRMED_MISSING", "REAPPEARED", "MOVED", "OCCLUSION_POSSIBLE", "MISSING_CANDIDATE", "PRESENT"}
TRUTHS = {"present", "absent", "occluded"}


def probe(video: Path) -> tuple[float, float, int, int]:
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, n / fps if fps else 0.0, w, h


def template(video: Path, obj: str) -> dict:
    fps, dur, w, h = probe(video)
    return {
        "kind": "REAL",
        "video": video.name,
        "fps": round(fps, 3),
        "duration_s": round(dur, 2),
        "frame_size": [w, h],
        "object": obj,
        "labelled_by": "FILL IN: who watched the clip and wrote these labels",
        "background_t": 1.0,
        "enroll": {"t": None, "box": None},
        "desk_region": None,
        "segments": [{"start": 0, "end": round(dur, 2), "truth": "FILL IN: present | absent | occluded", "box": None}],
        "expect": [],
        "never": [],
    }


def validate(meta: dict) -> list[str]:
    errs = []
    for k in ("fps", "duration_s", "object", "enroll", "segments"):
        if k not in meta:
            errs.append(f"missing key {k}")
    enr = meta.get("enroll") or {}
    if not isinstance(enr.get("t"), (int, float)):
        errs.append("enroll.t must be a number (seconds into the clip when the object is on the desk)")
    if not (isinstance(enr.get("box"), list) and len(enr["box"]) == 4 and all(0 <= v <= 1 for v in enr["box"])):
        errs.append("enroll.box must be [x1, y1, x2, y2] normalised to 0..1")
    prev_end = 0.0
    for i, s in enumerate(meta.get("segments", [])):
        if s.get("truth") not in TRUTHS:
            errs.append(f"segments[{i}].truth must be one of {sorted(TRUTHS)}")
        if abs(float(s.get("start", -1)) - prev_end) > 1e-6:
            errs.append(f"segments[{i}] starts at {s.get('start')} but the previous one ended at {prev_end}")
        prev_end = float(s.get("end", prev_end))
    if meta.get("segments") and abs(prev_end - float(meta.get("duration_s", prev_end))) > 1.0:
        errs.append(f"segments end at {prev_end} s but the clip lasts {meta.get('duration_s')} s")
    for i, e in enumerate(meta.get("expect", [])):
        if e.get("state") not in STATES or not isinstance(e.get("t"), (int, float)):
            errs.append(f"expect[{i}] needs t (s) and a state in {sorted(STATES)}")
    if str(meta.get("labelled_by", "")).startswith("FILL IN"):
        errs.append("labelled_by is still a placeholder")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--object", default="wallet")
    ap.add_argument("--frames", help="comma-separated seconds: export those frames as JPEGs with a 10%% grid")
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()
    video = Path(a.video)
    truth = video.with_suffix(".truth.json")

    if a.validate:
        errs = validate(json.loads(truth.read_text()))
        for e in errs:
            print("✗", e)
        print("ok" if not errs else f"{len(errs)} problem(s)")
        return 1 if errs else 0

    if a.frames:
        import cv2
        cap = cv2.VideoCapture(str(video))
        out_dir = video.with_suffix("").with_name(video.stem + "_frames")
        out_dir.mkdir(exist_ok=True)
        for s in a.frames.split(","):
            cap.set(cv2.CAP_PROP_POS_MSEC, float(s) * 1000)
            ok, img = cap.read()
            if not ok:
                print(f"no frame at {s} s")
                continue
            h, w = img.shape[:2]
            for k in range(1, 10):
                cv2.line(img, (w * k // 10, 0), (w * k // 10, h), (0, 255, 255), 1)
                cv2.line(img, (0, h * k // 10), (w, h * k // 10), (0, 255, 255), 1)
                cv2.putText(img, f"{k / 10:.1f}", (w * k // 10 + 3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.putText(img, f"{k / 10:.1f}", (3, h * k // 10 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            p = out_dir / f"t{float(s):07.2f}.jpg"
            cv2.imwrite(str(p), img)
            print(p)
        return 0

    if truth.exists():
        print(f"{truth} already exists; not overwriting")
        return 1
    truth.write_text(json.dumps(template(video, a.object), indent=1))
    print(f"wrote {truth}: fill in the FILL IN fields, then run with --validate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
