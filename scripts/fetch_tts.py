"""Fetch (once) and verify the local TTS assets for one or more ECHO speech engines.

    .venv/bin/python scripts/fetch_tts.py kokoro                 # the engine ECHO uses (see docs/VOICE_MODEL_EVALUATION.md)
    .venv/bin/python scripts/fetch_tts.py hima_onnx indus hima_mlx  # the other benchmarked engines (optional)
    .venv/bin/python scripts/fetch_tts.py --verify               # re-hash whatever is present, download nothing
                                                                 # (exit 3 = no voice installed, which is fine)

Every file comes from the Hugging Face revision pinned in scripts/tts_assets.lock.json and is SHA-256 checked;
a mismatch deletes the file and fails. Only the listed files are downloaded, never the whole repository.
Python files inside a model folder (Hima's inference code) were read before they were pinned; a changed hash
means changed code, so it is refused. Runs nothing it downloads. After this, speech is fully offline.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK = json.loads((ROOT / "scripts" / "tts_assets.lock.json").read_text())


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(key: str, verify_only: bool = False, optional: bool = False) -> bool:
    spec = LOCK[key]
    dest = ROOT / spec["folder"]
    ok = True
    print(f"[tts] {key}: {spec['repo']} @ {spec['revision'][:10]} ({spec['license']}) -> {spec['folder']}")
    for f in spec["files"]:
        if not f["required"] and not optional:
            continue
        p = dest / f["path"]
        if p.is_file() and sha256(p) == f["sha256"]:
            continue
        if verify_only:
            print(f"[tts]   {f['path']}: {'MISSING' if not p.exists() else 'HASH MISMATCH'}")
            ok = False
            continue
        from huggingface_hub import hf_hub_download
        print(f"[tts]   {f['path']} ({f['bytes'] / 1e6:.1f} MB)")
        got = Path(hf_hub_download(spec["repo"], f["path"], revision=spec["revision"], local_dir=dest))
        if sha256(got) != f["sha256"]:
            got.unlink(missing_ok=True)
            print(f"[tts]   {f['path']}: SHA-256 MISMATCH, deleted", file=sys.stderr)
            ok = False
    need = spec["required_bytes"] if not optional else sum(f["bytes"] for f in spec["files"])
    print(f"[tts] {key}: {'ok' if ok else 'INCOMPLETE'} · {need / 1e6:.1f} MB")
    return ok


def main(argv: list[str]) -> int:
    verify = "--verify" in argv
    optional = "--with-optional" in argv
    keys = [a for a in argv if not a.startswith("--")] or (["kokoro"] if not verify else [k for k in LOCK if not k.startswith("_")])
    bad = [k for k in keys if k not in LOCK or k.startswith("_")]
    if bad:
        print(f"unknown engine(s): {bad}; choose from {[k for k in LOCK if not k.startswith('_')]}", file=sys.stderr)
        return 2
    present = [k for k in keys if verify is False or (ROOT / LOCK[k]["folder"]).exists()]
    if verify and not present:
        print("no neural voice installed (optional; ECHO speaks with macOS say)")
        return 3
    results = [fetch(k, verify, optional) for k in present]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
