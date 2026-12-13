"""Generate a SYNTHETIC desk video with exact ground truth, for repeatable tests.

The video is composited: a desk background (a photo you pass with --background,
or a procedurally drawn desk), an object (a photo crop via --object, or a
procedurally drawn leather wallet), an occluding "arm", sensor noise and slight
exposure drift. Every frame carries a visible "SYNTHETIC" stamp, and the
ground-truth JSON says so too. Results on this video are integration-test
results, not real-world accuracy.

Timeline (seconds, default 10 fps):
   0 –  8   empty desk                         truth: absent (before enrollment)
   8 – 20   wallet at position A               present
  20 – 26   an arm covers the wallet           occluded
  26 – 34   wallet at A                        present
  34 – 52   wallet removed                     absent      (expect CONFIRMED_MISSING)
  52 – 62   wallet back, at position B         present     (expect REAPPEARED)
  62 – 72   wallet moved to position C         present     (expect MOVED)
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
W, H = 1280, 720


def procedural_desk(rng: np.random.Generator) -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    # wood-ish gradient with grain
    y = np.linspace(0, 1, H)[:, None]
    base = np.stack([150 + 30 * y, 175 + 25 * y, 200 + 20 * y], -1).repeat(W, 1)
    grain = (np.sin(np.linspace(0, 90, W))[None, :] * 6 + rng.normal(0, 3, (H, W)))[..., None]
    img = np.clip(base + grain, 0, 255).astype(np.uint8)
    # a laptop, a mug, a notebook (static props give Mirage something to describe)
    cv2.rectangle(img, (760, 90), (1180, 380), (60, 60, 64), -1)
    cv2.rectangle(img, (780, 110), (1160, 360), (120, 95, 70), -1)
    cv2.rectangle(img, (720, 380), (1220, 470), (175, 175, 180), -1)
    cv2.circle(img, (200, 170), 62, (235, 235, 240), -1)
    cv2.circle(img, (200, 170), 46, (40, 60, 90), -1)
    cv2.rectangle(img, (120, 470), (420, 680), (90, 160, 230), -1)
    for k in range(6):
        cv2.line(img, (140, 500 + 28 * k), (400, 500 + 28 * k), (230, 230, 235), 2)
    return img


def procedural_wallet(rng: np.random.Generator) -> np.ndarray:
    w, h = 190, 130
    obj = np.zeros((h, w, 4), np.uint8)
    leather = np.clip(np.array([28, 52, 92]) + rng.normal(0, 7, (h, w, 3)), 0, 255).astype(np.uint8)
    obj[..., :3] = leather
    mask = np.zeros((h, w), np.uint8)
    cv2.rectangle(mask, (6, 6), (w - 7, h - 7), 255, -1)
    mask = cv2.GaussianBlur(mask, (7, 7), 0)
    obj[..., 3] = mask
    for x in range(14, w - 14, 9):                                   # stitching
        cv2.line(obj, (x, 13), (x + 5, 13), (150, 190, 215, 255), 1)
        cv2.line(obj, (x, h - 14), (x + 5, h - 14), (150, 190, 215, 255), 1)
    cv2.line(obj, (w // 2 + 10, 16), (w // 2 + 10, h - 17), (18, 32, 60, 255), 2)   # fold
    cv2.rectangle(obj, (24, 34), (w // 2 - 6, 64), (40, 120, 180, 255), -1)         # a card edge
    return obj


def load_object(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SystemExit(f"cannot read {path}")
    if img.shape[2] == 3:
        img = np.dstack([img, np.full(img.shape[:2], 255, np.uint8)])
    s = 200 / max(img.shape[:2])
    return cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)


def paste(dst: np.ndarray, obj: np.ndarray, cx: int, cy: int, angle: float = 0.0) -> list[float]:
    if angle:
        M = cv2.getRotationMatrix2D((obj.shape[1] / 2, obj.shape[0] / 2), angle, 1.0)
        obj = cv2.warpAffine(obj, M, (obj.shape[1], obj.shape[0]), borderValue=(0, 0, 0, 0))
    h, w = obj.shape[:2]
    x1, y1 = cx - w // 2, cy - h // 2
    a = obj[..., 3:4].astype(np.float32) / 255
    roi = dst[y1:y1 + h, x1:x1 + w].astype(np.float32)
    # soft contact shadow
    sh = cv2.GaussianBlur(obj[..., 3], (21, 21), 0).astype(np.float32)[..., None] / 255 * 0.35
    roi = roi * (1 - sh)
    dst[y1:y1 + h, x1:x1 + w] = (roi * (1 - a) + obj[..., :3].astype(np.float32) * a).astype(np.uint8)
    ys, xs = np.where(obj[..., 3] > 40)
    return [round((x1 + xs.min()) / W, 4), round((y1 + ys.min()) / H, 4), round((x1 + xs.max()) / W, 4), round((y1 + ys.max()) / H, 4)]


def arm(dst: np.ndarray, tip: tuple[int, int], rng) -> None:
    skin = (120, 150, 200)
    pts = np.array([[tip[0] - 70, tip[1] - 40], [tip[0] + 90, tip[1] - 55], [W, tip[1] + 60], [W, tip[1] + 260],
                    [tip[0] + 60, tip[1] + 110], [tip[0] - 80, tip[1] + 70]], np.int32)
    cv2.fillPoly(dst, [pts], skin)
    cv2.fillPoly(dst, [pts[[0, 1, 5]]], (110, 138, 188))
    sleeve = np.array([[tip[0] + 260, tip[1] - 90], [W, tip[1] - 40], [W, tip[1] + 300], [tip[0] + 300, tip[1] + 200]], np.int32)
    cv2.fillPoly(dst, [sleeve], (70, 45, 35))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "recordings" / "synthetic_desk.mp4"))
    ap.add_argument("--background")
    ap.add_argument("--object")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    bg = cv2.resize(cv2.imread(a.background), (W, H)) if a.background else procedural_desk(rng)
    obj = load_object(a.object) if a.object else procedural_wallet(rng)
    A, B, C = (560, 560), (330, 330), (980, 600)
    segs = [(0, 8, "absent", None), (8, 20, "present", A), (20, 26, "occluded", A), (26, 34, "present", A),
            (34, 52, "absent", None), (52, 62, "present", B), (62, 72, "present", C)]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(a.fps),
                             "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(out)],
                            stdin=subprocess.PIPE)
    truth = []
    for seg in segs:
        start, end, state, pos = seg
        box = None
        for i in range(int(start * a.fps), int(end * a.fps)):
            f = bg.copy()
            if pos is not None:
                box = paste(f, obj, *pos, angle=4.0 if pos == C else 0.0)
            if state == "occluded":
                arm(f, (A[0] - 40, A[1] - 30), rng)
            gain = 1.0 + 0.03 * np.sin(i / 37)                                 # slow exposure drift
            f = np.clip(f.astype(np.float32) * gain + rng.normal(0, 2.2, f.shape), 0, 255).astype(np.uint8)
            cv2.rectangle(f, (W - 250, 8), (W - 10, 44), (23, 23, 23), -1)
            cv2.putText(f, "SYNTHETIC", (W - 238, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (66, 250, 229), 2)
            proc.stdin.write(f.tobytes())
        truth.append({"start": start, "end": end, "truth": state, "box": box})
    proc.stdin.close()
    proc.wait()
    meta = {"kind": "SYNTHETIC", "video": out.name, "fps": a.fps, "duration_s": segs[-1][1], "object": "wallet",
            "object_source": "photo: " + Path(a.object).name if a.object else "procedural",
            "background_source": "photo: " + Path(a.background).name if a.background else "procedural",
            "background_t": 2.0, "enroll": {"t": 10.0, "box": truth[1]["box"]}, "desk_region": [[0, 0.07], [0.8, 0.07], [1, 0.07], [1, 1], [0, 1]],
            "segments": truth,
            "expect": [{"t": 34.0, "state": "CONFIRMED_MISSING"}, {"t": 52.0, "state": "REAPPEARED"}, {"t": 62.0, "state": "MOVED"}],
            "never": [{"start": 8, "end": 34, "state": "CONFIRMED_MISSING", "why": "present or only occluded"}]}
    out.with_suffix(".truth.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out} and {out.with_suffix('.truth.json').name} (SYNTHETIC, {segs[-1][1]} s @ {a.fps} fps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
