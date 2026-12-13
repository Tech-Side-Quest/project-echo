"""Scene-quality signals measured on every observed frame.

These decide whether an observation can count as valid evidence of absence:

* ``dark``            mean brightness below a floor (lens covered, lights off)
* ``lighting_change`` brightness far from its recent median (lamp switched, sun)
* ``heavy_motion``    a large fraction of the desk changed since the previous
                      observation (a hand or person moving through the scene)
* ``camera_moved``    the whole image is shifted against the calibration
                      reference (phase correlation), so stored positions may no
                      longer line up with the desk

All measurements run on a 320 px grey thumbnail: a few milliseconds per frame.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

THUMB_W = 320


@dataclass
class SceneQuality:
    brightness: float
    motion: float                 # fraction of desk pixels changed since the previous observation
    shift_px: float | None        # global shift vs the calibration reference, thumbnail pixels
    shift_frac: float | None      # ... as a fraction of the thumbnail width
    flags: list[str]

    @property
    def quality(self) -> str:
        for f in ("dark", "camera_moved", "lighting_change", "heavy_motion"):
            if f in self.flags:
                return f
        return "ok"

    def to_dict(self) -> dict:
        return {"brightness": round(self.brightness, 1), "motion": round(self.motion, 4),
                "shift_px": None if self.shift_px is None else round(self.shift_px, 2),
                "shift_frac": None if self.shift_frac is None else round(self.shift_frac, 4),
                "flags": self.flags, "quality": self.quality}


def thumb(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    g = cv2.cvtColor(cv2.resize(bgr, (THUMB_W, max(1, int(h * THUMB_W / w))), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 0)


class SceneMonitor:
    def __init__(self, dark_floor: float = 14.0, light_change: float = 0.28, heavy_motion: float = 0.12,
                 moved_frac: float = 0.03, moved_hold: int = 3) -> None:
        self.dark_floor, self.light_change, self.heavy_motion = dark_floor, light_change, heavy_motion
        self.moved_frac, self.moved_hold = moved_frac, moved_hold
        self._prev: np.ndarray | None = None
        self._bright: deque[float] = deque(maxlen=30)
        self._ref: np.ndarray | None = None
        self._ref_window: np.ndarray | None = None
        self._moved_streak = 0
        self.desk_mask: np.ndarray | None = None   # thumbnail-sized uint8 mask (1 = desk), optional

    def set_reference(self, bgr: np.ndarray | None) -> None:
        """Calibration reference used for camera-moved detection (None disables the check)."""
        if bgr is None:
            self._ref = self._ref_window = None
            return
        self._ref = thumb(bgr).astype(np.float32)
        self._ref_window = cv2.createHanningWindow(self._ref.shape[::-1], cv2.CV_32F)
        self._moved_streak = 0

    def set_desk_region(self, polygon: list[list[float]] | None, shape: tuple[int, int]) -> None:
        if not polygon:
            self.desk_mask = None
            return
        h, w = shape
        tw, th = THUMB_W, max(1, int(h * THUMB_W / w))
        pts = np.array([[p[0] * tw, p[1] * th] for p in polygon], np.int32)
        m = np.zeros((th, tw), np.uint8)
        cv2.fillPoly(m, [pts], 1)
        self.desk_mask = m

    def reset_motion(self) -> None:
        self._prev = None

    def measure(self, bgr: np.ndarray) -> SceneQuality:
        g = thumb(bgr)
        flags = []
        brightness = float(g.mean())
        median = float(np.median(self._bright)) if len(self._bright) >= 5 else None
        self._bright.append(brightness)
        if brightness < self.dark_floor:
            flags.append("dark")
        elif median is not None and abs(brightness - median) / max(median, 20.0) > self.light_change:
            flags.append("lighting_change")

        motion = 0.0
        if self._prev is not None and self._prev.shape == g.shape:
            diff = cv2.absdiff(g, self._prev) > 25
            if self.desk_mask is not None and self.desk_mask.shape == diff.shape:
                denom = max(1, int(self.desk_mask.sum()))
                motion = float((diff & (self.desk_mask > 0)).sum()) / denom
            else:
                motion = float(diff.mean())
            if motion > self.heavy_motion and "lighting_change" not in flags:
                flags.append("heavy_motion")
        self._prev = g

        shift_px = shift_frac = None
        if self._ref is not None and self._ref.shape == g.shape and "dark" not in flags:
            (dx, dy), response = cv2.phaseCorrelate(self._ref, g.astype(np.float32), self._ref_window)
            shift_px = float(np.hypot(dx, dy))
            shift_frac = shift_px / g.shape[1]
            # only a sustained, confident global shift counts (a hand passing by is not a camera move)
            if shift_frac > self.moved_frac and response > 0.08 and "heavy_motion" not in flags:
                self._moved_streak += 1
            else:
                self._moved_streak = 0
            if self._moved_streak >= self.moved_hold:
                flags.append("camera_moved")
        return SceneQuality(brightness, motion, shift_px, shift_frac, flags)
