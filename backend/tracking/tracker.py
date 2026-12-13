"""Lightweight multi-object tracker for the live overlay (generic objects).

Ported from the Traffic Monitor (Experiment 002) and generalised: predict each
track with a smoothed constant velocity, score (track, detection) pairs by IoU
with a same-label centre-distance fallback, reject pairs whose areas differ more
than 3x (prevents id switches onto neighbours), assign greedily, confirm a
track after ``min_hits`` matches, retire it after ``max_gap_s`` unseen.
Boxes are normalised [x1, y1, x2, y2].

Personal objects are NOT identified by this tracker; that is the matcher's job
(backend/matching). Track ids here only label generic detections on screen and
feed the "new object in a zone" rule.
"""
from __future__ import annotations

import math


def iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def diagonal(b) -> float:
    return math.hypot(b[2] - b[0], b[3] - b[1])


def area(b) -> float:
    return max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))


class Tracker:
    def __init__(self, iou_match: float = 0.2, center_gate: float = 0.6, max_size_ratio: float = 3.0,
                 max_gap_s: float = 3.0, min_hits: int = 2, smoothing: float = 0.5) -> None:
        self.iou_match, self.center_gate, self.max_size_ratio = iou_match, center_gate, max_size_ratio
        self.max_gap_s, self.min_hits, self.smoothing = max_gap_s, min_hits, smoothing
        self.tracks: list[dict] = []
        self.next_id = 1

    def _predict(self, tr, t):
        dt = t - tr["t"]
        vx, vy = tr["v"]
        b = tr["box"]
        return [b[0] + vx * dt, b[1] + vy * dt, b[2] + vx * dt, b[3] + vy * dt]

    def update(self, detections, t: float):
        """detections: objects with .box and .label; sets .track_id on matched ones. Returns live tracks."""
        pred = [self._predict(tr, t) for tr in self.tracks]
        pairs = []
        for ti, tr in enumerate(self.tracks):
            for di, d in enumerate(detections):
                ratio = max(area(tr["box"]), area(d.box)) / min(area(tr["box"]), area(d.box))
                if ratio > self.max_size_ratio:
                    continue
                ov = iou(pred[ti], d.box)
                (px, py), (dx, dy) = center(pred[ti]), center(d.box)
                near = math.hypot(px - dx, py - dy) < self.center_gate * min(diagonal(tr["box"]), diagonal(d.box)) and d.label == tr["label"]
                if ov >= self.iou_match or near:
                    pairs.append((ov + (0.01 if near else 0) + (0.05 if d.label == tr["label"] else 0), ti, di))
        pairs.sort(reverse=True)
        used_t, used_d = set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            tr, d = self.tracks[ti], detections[di]
            dt = t - tr["t"]
            if dt > 0:
                (cx, cy), (nx, ny), a = center(tr["box"]), center(d.box), self.smoothing
                tr["v"] = [a * (nx - cx) / dt + (1 - a) * tr["v"][0], a * (ny - cy) / dt + (1 - a) * tr["v"][1]]
            tr.update(box=list(d.box), t=t, hits=tr["hits"] + 1, label=d.label, score=d.score, matched=True)
            tr["confirmed"] = tr["confirmed"] or tr["hits"] >= self.min_hits
            d.track_id = tr["id"]
        for di, d in enumerate(detections):
            if di in used_d:
                continue
            tr = {"id": self.next_id, "box": list(d.box), "t": t, "first_t": t, "v": [0.0, 0.0], "hits": 1, "label": d.label,
                  "score": d.score, "confirmed": self.min_hits <= 1, "matched": True}
            self.next_id += 1
            self.tracks.append(tr)
            d.track_id = tr["id"]
        for tr in self.tracks:
            tr["matched"] = tr["t"] == t
        self.tracks = [tr for tr in self.tracks if t - tr["t"] <= self.max_gap_s]
        return self.tracks
