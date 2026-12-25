"""Headless ECHO for PHANTOM integration tests (Tech Side Quest EP.006).

Runs the real ECHO pipeline that PHANTOM's bridge uses (Whistle speech recognition, the Hinglish fallback if
installed, the deterministic parser, Needle 3, the validated tool registry and the PHANTOM bridge) with:

* a fresh temporary data directory (your real ECHO memory, objects and rules are never touched),
* no camera, no microphone and no Discord (Discord settings are removed from the environment),
* muted speech (nothing is spoken), on 127.0.0.1 only.

Objects named with --objects are registered by name only (no images), so watch rules can refer to them.

    .venv/bin/python scripts/phantom_harness.py --port 8766 --objects "spongebob,wallet"
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
_args = sys.argv[1:]
# ECHO's host guard allows only its configured port: set it before the config module reads it
os.environ["ECHO_PORT"] = _args[_args.index("--port") + 1] if "--port" in _args else "8766"
import backend.config  # noqa: E402,F401  (loads .env; the next lines remove what must not be used)

for k in [k for k in os.environ if k.startswith("ECHO_DISCORD_")]:
    os.environ.pop(k, None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--objects", default="spongebob,wallet")
    a = ap.parse_args()
    import uvicorn

    from backend.app import create_app
    from backend.service import EchoApp

    tmp = Path(tempfile.mkdtemp(prefix="echo-phantom-harness-"))
    app = EchoApp(data_dir=tmp, db_path=tmp / "harness.sqlite", start_hardware=False)
    app.settings.voice.muted = True
    for name in [x.strip() for x in a.objects.split(",") if x.strip()]:
        app.store.create_object(name)
    app.monitor.load_objects()
    print(f"ECHO harness: data {tmp} · objects {a.objects} · no camera/mic/Discord · muted · http://127.0.0.1:{a.port}", flush=True)
    uvicorn.run(create_app(app, start=True), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
