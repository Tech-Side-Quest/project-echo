"""Integration: REAL Mirage inference + matcher + state machine + rules over a SYNTHETIC video with exact
ground truth (scripts/synthetic_desk.py). ~30-60 s. Skipped when models are missing or ECHO_FAST=1."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(os.environ.get("ECHO_FAST") == "1" or not (ROOT / "models" / "mirage.cact").is_file(),
                                reason="needs models/mirage.cact (run ./setup.sh); set ECHO_FAST=1 to skip")


def test_synthetic_video_end_to_end(tmp_path):
    video = tmp_path / "synthetic_desk.mp4"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "synthetic_desk.py"), "--out", str(video)], check=True, cwd=ROOT)
    out = tmp_path / "result.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_recording.py"), str(video), "--out", str(out)],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    res = json.loads(out.read_text())
    assert all(e["ok"] for e in res["expectations"]), res["expectations"]
    assert res["false_confirmed_missing"] == []
    assert res["per_observation"]["found_while_absent"] == 0
    assert r.returncode == 0
