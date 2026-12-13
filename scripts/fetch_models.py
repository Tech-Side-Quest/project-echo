"""Fetch (once) and verify ECHO's three Cactus models and the engine, then write
models/MANIFEST.json. After this, ECHO runs fully offline.

Uses the official downloader in ``cactus.agent.fetch``: Hugging Face revisions
are pinned in that module and every file is SHA-256 checked. Files already
present in models/ are verified and reused instead of downloaded again.

    Mirage   Cactus-Compute/mirage    vision       ~21.6 MB
    Whistle  Cactus-Compute/whistle   speech       ~16.9 MB
    Needle3  Cactus-Compute/needle3   tool calls   ~35.3 MB
    engine   Cactus-Compute/cactus    libcactus.dylib (macOS arm64)
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
os.environ["CACTUS_TELEMETRY"] = "0"
os.environ["DO_NOT_TRACK"] = "1"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    import cactus
    from cactus.agent import fetch

    MODELS.mkdir(exist_ok=True)
    (MODELS / "engine").mkdir(exist_ok=True)
    entries = []
    for key, fname in ((fetch.MIRAGE, "mirage.cact"), (fetch.WHISTLE, "whistle.cact"), (3, "needle3.cact")):
        dest = MODELS / fname
        want = fetch.MODEL_SHA256[key]
        if dest.is_file() and sha256(dest) == want:
            print(f"[models] {fname}: present, sha256 ok")
        else:
            print(f"[models] {fname}: fetching {fetch.MODEL_REPOS[key]} @ {fetch.MODEL_REVISIONS[key][:10]}")
            src = fetch.fetch_weights(key)
            shutil.copyfile(src, dest)
            if sha256(dest) != want:
                print(f"[models] {fname}: SHA-256 MISMATCH after download", file=sys.stderr)
                return 1
        entries.append({"file": fname, "repo": fetch.MODEL_REPOS[key], "revision": fetch.MODEL_REVISIONS[key],
                        "sha256": want, "bytes": dest.stat().st_size})
    eng = MODELS / "engine" / "libcactus.dylib"
    if not eng.is_file():
        print(f"[models] engine: fetching {fetch.ENGINE_REPO} {fetch.ENGINE_VERSION} @ {fetch.ENGINE_REVISION[:10]}")
        shutil.copyfile(fetch.fetch_library(), eng)
    entries.append({"file": "engine/libcactus.dylib", "repo": fetch.ENGINE_REPO, "revision": fetch.ENGINE_REVISION,
                    "version": fetch.ENGINE_VERSION, "sha256": sha256(eng), "bytes": eng.stat().st_size})
    manifest = {"written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "cactus_compute": getattr(cactus, "__version__", None),
                "files": entries,
                "note": "engine sha256 is recorded at install time (the official downloader verifies the wheel it came from)"}
    (MODELS / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    for e in entries:
        print(f"[verify] {e['file']:<24} {e['bytes']:>11,} B  {e['repo']}@{e['revision'][:10]}  sha256 {e['sha256'][:12]}…")
    print("[models] wrote models/MANIFEST.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
