"""Mirage inference: one model instance for the whole process, with precise timing.

The official ``cactus.Mirage`` is created once and reused. Mirage, Whistle and
Needle share one native engine and one process-wide lock in the Cactus SDK, so
calls are serialized; measured in this project (cactus-compute 4.3.1, engine
4.2.2, M4): all three stay loaded together (``cactus_models()`` = 7) without
reloading, ~306 MB RSS total.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .. import config

log = logging.getLogger("echo.mirage")

PERSON_LABELS = {"person", "man", "woman", "boy", "girl", "child", "people", "hand", "hands", "arm", "finger", "fingers",
                 "face", "head", "human", "body", "leg", "shirt", "t-shirt", "sleeve"}
SURFACE_LABELS = {"desk", "table", "wooden table", "wooden surface", "surface", "floor", "wall", "tabletop", "table top",
                  "countertop", "workspace", "background", "room", "mat", "desk mat", "wood", "carpet", "rug"}


@dataclass
class Detection:
    index: int
    label: str
    score: float
    box: list[float]                 # normalised [x1, y1, x2, y2] in 0..1
    mask: list | None = None         # polygons on the 0..1000 grid (as Mirage returns them)
    entity: int | None = None
    description: dict | None = None
    position: str | None = None
    track_id: int | None = None

    @property
    def is_person(self) -> bool:
        return self.label.lower() in PERSON_LABELS

    @property
    def is_surface(self) -> bool:
        return self.label.lower() in SURFACE_LABELS

    @property
    def area(self) -> float:
        return max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1])

    def to_dict(self) -> dict:
        return {"i": self.index, "label": self.label, "score": round(self.score, 3), "box": [round(v, 4) for v in self.box],
                "mask": self.mask, "entity": self.entity, "track": self.track_id, "person": self.is_person}


@dataclass
class SceneResult:
    detections: list[Detection]
    relations: list[dict] = field(default_factory=list)
    scene: dict | None = None
    text: list = field(default_factory=list)
    raw: dict | None = None
    model_ms: float = 0.0
    prep_ms: float = 0.0
    width: int = 0
    height: int = 0


def parse_result(result: dict, min_score: float = 0.0) -> list[Detection]:
    out = []
    for i, o in enumerate((result or {}).get("objects") or []):
        bbox = o.get("bbox")
        if not (isinstance(bbox, list) and len(bbox) == 4):
            continue
        score = float(o.get("score") or 0.0)
        if score < min_score:
            continue
        x1, y1, x2, y2 = [max(0.0, min(1.0, float(v) / 1000.0)) for v in bbox]
        if x2 <= x1 or y2 <= y1:
            continue
        out.append(Detection(index=i, label=str(o.get("name") or "object").strip().lower(), score=score,
                             box=[x1, y1, x2, y2], mask=o.get("mask"), entity=o.get("id"),
                             description=o.get("description"), position=o.get("position")))
    return out


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_models() -> dict:
    """Check every model file against models/MANIFEST.json (written by scripts/fetch_models.py)."""
    if not config.MANIFEST_PATH.is_file():
        return {"verified": False, "error": "models/MANIFEST.json missing: run ./setup.sh"}
    manifest = json.loads(config.MANIFEST_PATH.read_text())
    report = {"verified": True, "files": {}}
    for entry in manifest.get("files", []):
        p = config.MODELS_DIR / entry["file"]
        ok = p.is_file() and p.stat().st_size == entry["bytes"] and sha256(p) == entry["sha256"]
        report["files"][entry["file"]] = {"ok": ok, "bytes": entry["bytes"], "revision": entry.get("revision"), "repo": entry.get("repo")}
        report["verified"] &= ok
    report["cactus_compute"] = manifest.get("cactus_compute")
    return report


class MirageEngine:
    """Owns the Mirage model. ``describe`` is safe to call from any thread."""

    OPTIONS = {"sections": ["objects", "relations"], "fields": ["bbox", "score", "mask"], "mask_format": "polygons",
               "max_objects": 40}

    def __init__(self, weights=None, threads: int | None = None) -> None:
        self.weights = str(weights or config.MIRAGE_WEIGHTS)
        self.threads = config.THREADS if threads is None else threads
        self.model = None
        self.init_ms: float | None = None
        self.first_ms: float | None = None
        self.calls = 0
        self.error: str | None = None
        self._lock = threading.Lock()

    def load(self) -> None:
        config.offline_environment()
        t0 = time.perf_counter()
        import cactus
        cactus.set_threads(self.threads)
        self.model = cactus.Mirage(weights=self.weights)
        self.init_ms = round((time.perf_counter() - t0) * 1000, 1)
        log.info("Mirage loaded in %.0f ms", self.init_ms)

    @property
    def ready(self) -> bool:
        return self.model is not None

    def describe(self, bgr: np.ndarray, max_side: int = 960, options: dict | None = None, min_score: float = 0.0,
                 keywords: str | None = None) -> SceneResult:
        if self.model is None:
            raise RuntimeError("Mirage is not loaded")
        t0 = time.perf_counter()
        h, w = bgr.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        img = cv2.resize(bgr, (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2), interpolation=cv2.INTER_AREA) if scale < 1 else bgr
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        prep = (time.perf_counter() - t0) * 1000
        opts = dict(self.OPTIONS if options is None else options)
        with self._lock:
            t1 = time.perf_counter()
            raw = self.model.describe(rgb.tobytes(), width=rgb.shape[1], height=rgb.shape[0], options=opts, keywords=keywords)
            ms = (time.perf_counter() - t1) * 1000
            self.calls += 1
            if self.first_ms is None:
                self.first_ms = round(ms, 1)
        return SceneResult(detections=parse_result(raw, min_score), relations=raw.get("relations") or [],
                           scene=raw.get("scene"), text=raw.get("text") or [], raw=raw, model_ms=round(ms, 2),
                           prep_ms=round(prep, 2), width=rgb.shape[1], height=rgb.shape[0])

    def info(self) -> dict:
        return {"ready": self.ready, "weights": "models/mirage.cact", "init_ms": self.init_ms, "first_inference_ms": self.first_ms,
                "calls": self.calls, "threads": self.threads, "options": self.OPTIONS, "error": self.error}
