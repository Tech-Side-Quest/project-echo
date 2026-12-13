"""Shared fixtures. Unit tests never load a model, open the camera or the microphone, or speak.

Where a test needs detections it uses FakeMirage, which returns SYNTHETIC detections that are
explicitly labelled as such; those tests check logic, not recognition accuracy.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import backend.config  # noqa: E402,F401  (loads .env first, so the next lines win)

# Tests must never reach a real Discord server: drop every Discord setting .env may hold.
for k in [k for k in os.environ if k.startswith("ECHO_DISCORD_")]:
    os.environ.pop(k, None)

from backend.memory.db import Database  # noqa: E402
from backend.memory.store import MemoryStore  # noqa: E402
from backend.perception.mirage import Detection, SceneResult  # noqa: E402


@pytest.fixture
def store(tmp_path):
    return MemoryStore(Database(tmp_path / "t.sqlite"), tmp_path)


class FakeMirage:
    """SYNTHETIC detections for logic tests. Not a model; never used outside tests."""
    SYNTHETIC = True

    def __init__(self):
        self.ready = True
        self.next: list[Detection] = []
        self.calls = 0

    def describe(self, img, max_side=960, min_score=0.0, **kw):
        self.calls += 1
        return SceneResult(list(self.next), model_ms=1.0, prep_ms=0.1, width=img.shape[1], height=img.shape[0])

    def info(self):
        return {"ready": True, "synthetic": True}

    def load(self):
        pass


@pytest.fixture
def app(tmp_path, monkeypatch):
    from backend.service import EchoApp
    a = EchoApp(data_dir=tmp_path, db_path=tmp_path / "app.sqlite", start_hardware=False)
    a.settings.voice.muted = True             # never speak during tests
    a.needle = None                           # no model in unit tests
    fake = FakeMirage()
    a.mirage = fake
    a.monitor.mirage = fake
    yield a
    a.shutdown()


def desk_frame(seed=1, w=640, h=360):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (150, 170, 190), np.uint8)
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return img


def with_object(img, box, seed=3):
    """Paste a textured synthetic 'wallet' into a copy of img at normalised box."""
    rng = np.random.default_rng(seed)
    out = img.copy()
    h, w = img.shape[:2]
    x1, y1, x2, y2 = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
    patch = np.clip(np.array([30, 55, 95]) + rng.normal(0, 25, (y2 - y1, x2 - x1, 3)), 0, 255).astype(np.uint8)
    patch[::6, :, :] = (160, 200, 220)
    out[y1:y2, x1:x2] = patch
    return out
