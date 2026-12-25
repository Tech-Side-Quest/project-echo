"""ECHO web server: dashboard, REST API and a WebSocket stream. Loopback only.

Requests are accepted only with a loopback Host header, and state-changing
requests / WebSockets only from the dashboard's own origin, so another website
open in the browser cannot drive ECHO (DNS-rebinding / CSRF protection).
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import config
from .core import clock
from .perception import camera as camera_mod
from .service import EchoApp

ROOT_DIR = Path(__file__).resolve().parent.parent

log = logging.getLogger("echo.web")
LOOPBACK = {"127.0.0.1", "localhost", "[::1]"}


def allowed_hosts() -> set[str]:
    return {f"{h}:{config.PORT}" for h in LOOPBACK} | LOOPBACK


def allowed_origins() -> set[str]:
    return {f"http://{h}:{config.PORT}" for h in LOOPBACK}


def _note_shutdown_signals() -> None:
    """Ctrl-C / SIGTERM reach ffmpeg at the same moment as ECHO, and ffmpeg quits first. Record that ECHO is stopping
    so the camera does not report its own shutdown as a camera failure. The server's own handlers still run."""
    import signal
    import threading
    if threading.current_thread() is not threading.main_thread():
        return
    for sig in (signal.SIGINT, signal.SIGTERM):
        prev = signal.getsignal(sig)

        def handler(signum, frame, prev=prev):
            camera_mod.SHUTTING_DOWN.set()
            if callable(prev):
                prev(signum, frame)
            elif prev == signal.SIG_DFL:
                raise KeyboardInterrupt
        signal.signal(sig, handler)


def create_app(echo: EchoApp | None = None, start: bool = True) -> FastAPI:
    holder: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        e = echo or EchoApp()
        holder["echo"] = e
        app.state.echo = e
        if start:
            e.start()
            _note_shutdown_signals()
        yield
        e.shutdown()

    app = FastAPI(title="ECHO", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    def E() -> EchoApp:
        return holder["echo"]

    @app.middleware("http")
    async def guard(request: Request, call_next):
        host = request.headers.get("host", "")
        if host not in allowed_hosts():
            return JSONResponse({"error": "host not allowed"}, status_code=403)
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin is not None and origin not in allowed_origins():
                return JSONResponse({"error": "origin not allowed"}, status_code=403)
        resp = await call_next(request)
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        return resp

    # ------------------------------------------------------------------ pages
    @app.get("/")
    async def index():
        return FileResponse(config.FRONTEND_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=config.FRONTEND_DIR), name="static")

    # ------------------------------------------------------------------ state
    @app.get("/api/status")
    async def status():
        return await asyncio.to_thread(E().status)

    @app.get("/api/state")
    async def state():
        e = E()

        def build():
            r = e.monitor.last_result
            return {"status": e.status(), "settings": e.settings.to_dict(), "objects": objects_view(e),
                    "rules": [x.public() for x in e.rules.list()], "events": e.store.events(limit=40),
                    "notifications": [_pub(n) for n in e.store.notifications(limit=40)], "tool_calls": e.store.tool_calls(limit=20),
                    "perception": r, "enrollment": e.monitor.public_proposal(e.monitor.pending_enrollment),
                    "calibration": e.monitor.profile, "trace": e.orchestrator.last_trace}
        return JSONResponse(json.loads(json.dumps(await asyncio.to_thread(build), default=str)))

    @app.get("/api/metrics")
    async def metrics():
        return E().metrics_view()

    # ------------------------------------------------------------------ commands
    @app.post("/api/command")
    async def command(body: dict):
        text = str(body.get("text", "")).strip()[:300]
        if not text:
            raise HTTPException(400, "empty command")
        return await asyncio.to_thread(E().orchestrator.handle_text, text, "text")

    @app.post("/api/ptt/start")
    async def ptt_start():
        e = E()
        if e.settings.privacy.privacy_mode or e.settings.privacy.mic_muted:
            return {"ok": False, "error": "microphone muted / privacy mode"}
        if e.mic is None or e.mic.stream is None:
            return {"ok": False, "error": (e.mic.error if e.mic else "microphone not started")}
        e.tts.stop(barge_in=True)
        return {"ok": e.mic.begin()}

    @app.post("/api/ptt/stop")
    async def ptt_stop():
        e = E()
        if e.mic is None:
            return {"ok": False, "error": "microphone not started"}
        samples = e.mic.end()
        if samples is None:
            return {"ok": False, "error": "too short (hold the button while speaking)"}
        return await asyncio.to_thread(e.orchestrator.handle_audio, samples, "voice", "push-to-talk")

    # ------------------------------------------------------------------ PHANTOM bridge (EP.006)
    @app.post("/api/phantom/attention")
    async def phantom_attention(body: dict):
        try:
            return E().phantom.update(str(body["session"])[:64], int(body["epoch"]), body.get("track"),
                                      str(body.get("method") or "")[:20] or None, str(body.get("state") or "NONE")[:20])
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(400, f"bad attention update: {exc}")

    @app.post("/api/phantom/utterance")
    async def phantom_utterance(body: dict):
        try:
            return await asyncio.to_thread(E().phantom.utterance, body)
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(400, f"bad utterance: {exc}")

    @app.post("/api/phantom/transcribe")
    async def phantom_transcribe(body: dict):
        try:
            return await asyncio.to_thread(E().phantom.transcribe, body)
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(400, f"bad audio: {exc}")

    @app.post("/api/phantom/asr")
    async def phantom_asr(body: dict):
        return await asyncio.to_thread(E().phantom.select_asr, body)

    @app.post("/api/phantom/end")
    async def phantom_end(body: dict):
        return E().phantom.end(str(body.get("session", ""))[:64])

    @app.get("/api/phantom/state")
    async def phantom_state():
        return E().phantom.state()

    @app.post("/api/ptt/cancel")
    async def ptt_cancel():
        if E().mic:
            E().mic.cancel()
        return {"ok": True}

    # ------------------------------------------------------------------ voice lab
    _clips: dict[str, tuple[float, bytes]] = {}

    def _keep_clip(data: bytes) -> str:
        import uuid as _uuid
        for k in [k for k, (t, _) in _clips.items() if time.time() - t > 600] + list(_clips)[:-20]:
            _clips.pop(k, None)
        cid = _uuid.uuid4().hex[:12]
        _clips[cid] = (time.time(), data)
        return cid

    @app.get("/api/voice")
    async def voice_info():
        from .audio.speech import engines as SE
        from .notifications.personality import PERSONALITIES
        from .audio.speech.normalize import PROFILES
        e = E()
        engines = []
        for key in SE.ENGINES:
            if e.tts.engine_key == key and e.tts.engine:
                info = e.tts.engine.info()
            elif key == "macos":
                info = e.tts.fallback.info()
            else:
                info = SE.make(key).info()
            engines.append(info)
        return {"tts": e.tts.info(), "engines": engines, "personalities": list(PERSONALITIES), "profiles": ["auto", *PROFILES],
                "pronunciations": e.pronunciations(), "history": list(e.tts.history)[:12]}

    @app.post("/api/voice/preview")
    async def voice_preview(body: dict):
        text = str(body.get("text", "")).strip()[:400]
        return E().tts.preview(text, body.get("engine"), body.get("voice"))

    @app.post("/api/voice/test")
    async def voice_test(body: dict):
        """Speak a test phrase through ECHO's speakers (play=true) or synthesize it for the browser (play=false)."""
        e = E()
        text = str(body.get("text", "")).strip()[:400]
        if not text:
            raise HTTPException(400, "empty text")
        engine, voice = body.get("engine") or None, body.get("voice") or None
        if body.get("play", True):
            if e.settings.voice.muted:
                return {"error": "voice is muted"}
            done = {}
            def run():
                ok = e.tts.speak(text, wait=True, source="test", engine=engine, voice=voice)
                done["ok"] = ok
            await asyncio.to_thread(run)
            return {"ok": done.get("ok"), "result": e.tts.last}
        data, meta = await asyncio.to_thread(e.tts.synth_to_wav, text, engine or e.settings.voice.tts_engine, voice)
        return meta | {"clip": f"/api/voice/clip/{_keep_clip(data)}"}

    @app.post("/api/voice/compare")
    async def voice_compare(body: dict):
        """Same phrase through several engines, one at a time (each loaded and unloaded in turn)."""
        e = E()
        text = str(body.get("text", "")).strip()[:300]
        out = []
        for item in (body.get("engines") or [])[:6]:
            try:
                data, meta = await asyncio.to_thread(e.tts.synth_to_wav, text, str(item.get("engine")), item.get("voice"))
                out.append(meta | {"clip": f"/api/voice/clip/{_keep_clip(data)}"})
            except Exception as exc:
                out.append({"engine": item.get("engine"), "voice": item.get("voice"), "error": f"{type(exc).__name__}: {exc}"})
        return {"text": text, "results": out}

    @app.get("/api/voice/clip/{cid}")
    async def voice_clip(cid: str):
        item = _clips.get(cid)
        if not item:
            raise HTTPException(404, "clip expired")
        return Response(item[1], media_type="audio/wav")

    @app.get("/api/voice/pronunciations")
    async def pron_get():
        return E().pronunciations()

    @app.put("/api/voice/pronunciations")
    async def pron_put(body: dict):
        return E().set_pronunciations(body.get("entries") if isinstance(body.get("entries"), dict) else body)

    @app.post("/api/voice/cache/clear")
    async def voice_cache_clear():
        return {"removed": E().tts.cache.clear()}

    @app.get("/api/voice/samples")
    async def voice_samples():
        p = ROOT_DIR / "output" / "voice_comparison" / "manifest.json"
        if not p.exists():
            return {"clips": [], "sentences": [], "note": "run scripts/voice_bench.py samples"}
        m = json.loads(p.read_text())
        return {"sentences": m["sentences"], "formats": m["formats"],
                "clips": [{k: c.get(k) for k in ("engine", "voice", "format", "sentence", "file", "input", "skeleton_cer", "asr_text")} for c in m["clips"]]}

    @app.get("/api/voice/samples/{path:path}")
    async def voice_sample_file(path: str):
        base = (ROOT_DIR / "output" / "voice_comparison").resolve()
        f = (base / path).resolve()
        if base not in f.parents or f.suffix != ".wav" or not f.is_file():
            raise HTTPException(404, "not found")
        return Response(f.read_bytes(), media_type="audio/wav")

    @app.post("/api/speak/stop")
    async def speak_stop():
        E().tts.stop(barge_in=True)
        return {"ok": True}

    @app.post("/api/tools/{name}")
    async def run_tool(name: str, body: dict):
        """Dashboard buttons call tools through the same registry (validation + permissions) as voice."""
        from .agent.tools import Ctx
        e = E()
        out = await asyncio.to_thread(e.registry.execute, name, body or {}, Ctx(source="dashboard"))
        res = out.result if isinstance(out.result, dict) else {}
        e.store.log_tool_call({"t": clock.now(), "source": "dashboard", "instruction": f"button:{name}", "router": "dashboard", "selected": name,
                               "arguments": out.args, "result": {k: v for k, v in res.items() if k != "proposal"}, "ok": out.ok,
                               "error": out.error, "duration_ms": out.duration_ms})
        return {"ok": out.ok, "result": res, "error": out.error, "confirm_token": out.needs_confirmation}

    @app.post("/api/confirm/{token}")
    async def confirm(token: str):
        out = await asyncio.to_thread(E().registry.confirm, token, "dashboard")
        return {"ok": out.ok, "result": out.result, "error": out.error}

    # ------------------------------------------------------------------ enrollment
    @app.post("/api/enroll/propose")
    async def enroll_propose(body: dict):
        name = str(body.get("name", "")).strip().lower()[:40]
        if not name:
            raise HTTPException(400, "name required")
        existing = E().store.resolve_object(name, fuzzy=False)
        if existing and not body.get("reenroll"):
            return {"error": f"{name} is already registered", "can_reenroll": True}
        res = E().monitor.propose_enrollment(name, "dashboard", existing["id"] if existing else None)
        E().bus.publish("enrollment", res)
        return res

    @app.post("/api/enroll/confirm")
    async def enroll_confirm(body: dict):
        e = E()
        p = e.monitor.pending_enrollment
        if p is None:
            return {"error": "no pending enrollment"}
        res = await asyncio.to_thread(e.monitor.confirm_enrollment, str(body.get("id")), body.get("candidate"), body.get("box"),
                                      bool(body.get("on_desk", True)), e.settings.privacy.store_reference_images)
        e.orchestrator.refresh_vocabulary()
        e.bus.publish("enrollment", None)
        return res

    @app.post("/api/enroll/cancel")
    async def enroll_cancel():
        E().monitor.pending_enrollment = None
        E().bus.publish("enrollment", None)
        return {"ok": True}

    @app.get("/api/objects")
    async def objects():
        return objects_view(E())

    @app.get("/api/objects/{oid}/reference/{idx}")
    async def object_reference(oid: str, idx: int):
        obj = E().store.get_object(oid)
        if not obj or not (0 <= idx < len(obj["references"])):
            raise HTTPException(404)
        p = E().store.abs_path(obj["references"][idx]["path"])
        if not p:
            raise HTTPException(404)
        return FileResponse(p, media_type="image/jpeg")

    @app.delete("/api/objects/{oid}")
    async def delete_object(oid: str):
        e = E()
        obj = e.store.get_object(oid)
        if not obj:
            raise HTTPException(404)
        from .agent.tools import Ctx
        out = e.registry.execute("delete_object_memory", {"object_name": obj["name"]}, Ctx(source="dashboard", confirmed=True))
        e.orchestrator.refresh_vocabulary()
        return {"ok": out.ok, "result": out.result, "error": out.error}

    @app.get("/api/objects/{oid}/history")
    async def object_history(oid: str, hours: float = 24):
        e = E()
        since = clock.now() - hours * 3600
        return {"transitions": e.store.transitions(oid, since=since, limit=200), "events": e.store.events(since=since, oid=oid, limit=200),
                "observations": e.store.observations(oid, since=since, limit=300)}

    # ------------------------------------------------------------------ rules
    @app.get("/api/rules")
    async def rules():
        return [r.public() for r in E().rules.list()]

    @app.patch("/api/rules/{rid}")
    async def patch_rule(rid: str, body: dict):
        allowed = {"channels", "min_absence_s", "cooldown_s", "max_per_hour", "immediate_low_confidence", "include_evidence", "active", "schedule"}
        changes = {k: v for k, v in (body or {}).items() if k in allowed}
        try:
            r = E().rules.update(rid, "dashboard", **changes)
        except Exception as exc:
            return {"error": str(exc)}
        E().bus.publish("rules", None)
        return r.public() if r else {"error": "not found"}

    @app.post("/api/rules/{rid}/pause")
    async def pause_rule(rid: str, body: dict | None = None):
        r = E().rules.pause(rid, float((body or {}).get("minutes", 10)) * 60, "dashboard")
        E().bus.publish("rules", None)
        return r.public() if r else {"error": "not found"}

    @app.post("/api/rules/{rid}/resume")
    async def resume_rule(rid: str):
        r = E().rules.resume(rid, "dashboard")
        E().bus.publish("rules", None)
        return r.public() if r else {"error": "not found"}

    @app.delete("/api/rules/{rid}")
    async def delete_rule(rid: str):
        ok = E().rules.delete(rid, "dashboard")
        E().bus.publish("rules", None)
        return {"ok": ok}

    # ------------------------------------------------------------------ events / notifications / logs
    @app.get("/api/events")
    async def events(limit: int = 50, kind: str | None = None):
        return E().store.events(kind=kind, limit=min(limit, 500))

    @app.get("/api/notifications")
    async def notifications(limit: int = 50):
        return [_pub(n) for n in E().store.notifications(limit=min(limit, 500))]

    @app.get("/api/tool-calls")
    async def tool_calls(limit: int = 30):
        return E().store.tool_calls(limit=min(limit, 200))

    @app.get("/api/audit")
    async def audit(limit: int = 100):
        return E().store.audit_log(limit=min(limit, 500))

    @app.get("/api/snapshots/{sid}")
    async def snapshot(sid: int):
        s = E().store.get_snapshot(sid)
        if not s:
            raise HTTPException(404)
        p = E().store.abs_path(s.get("crop_path") or s.get("path"))
        if not p:
            raise HTTPException(404)
        return FileResponse(p, media_type="image/jpeg")

    @app.get("/api/frame.jpg")
    async def frame():
        e = E()
        if e.settings.privacy.privacy_mode or e.camera is None:
            raise HTTPException(404)
        f = e.camera.latest()
        if f is None:
            raise HTTPException(404)
        ok, buf = cv2.imencode(".jpg", f.image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return Response(buf.tobytes(), media_type="image/jpeg")

    # ------------------------------------------------------------------ settings / privacy
    @app.get("/api/settings")
    async def get_settings():
        return E().settings.to_dict()

    @app.patch("/api/settings")
    async def patch_settings(body: dict):
        e = E()
        if "privacy" in body and "privacy_mode" in body["privacy"]:
            e.set_privacy(bool(body["privacy"].pop("privacy_mode")), "dashboard")
        changed = e.patch_settings(body, "dashboard")
        return {"changed": changed, "settings": e.settings.to_dict()}

    @app.post("/api/privacy")
    async def privacy(body: dict):
        E().set_privacy(bool(body.get("enabled", True)), "dashboard")
        return E().settings.privacy.__dict__

    @app.post("/api/privacy/delete")
    async def privacy_delete(body: dict):
        e = E()
        what = body.get("what")
        if what == "snapshots":
            res = {"snapshots_deleted": e.store.delete_snapshots()}
        elif what == "events":
            res = e.store.delete_events()
        elif what == "all":
            if body.get("confirm") != "DELETE":
                return {"error": "type DELETE to confirm"}
            for oid in list(e.monitor.objects):
                e.monitor.forget(oid)
            res = e.store.clear_all()
            e.orchestrator.refresh_vocabulary()
        else:
            return {"error": "what must be snapshots | events | all"}
        e.store.audit("dashboard", f"privacy.delete.{what}", res)
        e.bus.publish("objects", None)
        return res

    @app.get("/api/export")
    async def export():
        e = E()
        data = {"exported_at": clock.iso(clock.now()), "objects": [{k: v for k, v in o.items()} for o in e.store.list_objects()],
                "rules": [r.public() for r in e.rules.list()], "events": e.store.events(limit=5000),
                "transitions": e.store.transitions(limit=5000), "notifications": [_pub(n) for n in e.store.notifications(limit=5000)],
                "note": "images are not included; they stay in data/"}
        return Response(json.dumps(data, indent=1, default=str), media_type="application/json",
                        headers={"Content-Disposition": "attachment; filename=echo-memory-export.json"})

    # ------------------------------------------------------------------ cameras / calibration
    @app.get("/api/cameras")
    async def cameras():
        devs = await asyncio.to_thread(camera_mod.list_devices)      # enumerated fresh every call: a newly plugged USB webcam appears
        e = E()
        p = e.settings.perception
        cur = e.camera.info() if e.camera else None
        names = {d["name"] for d in devs.get("video", [])}
        return {"devices": devs.get("video", []), "audio": devs.get("audio", []), "current": cur, "error": devs.get("error"),
                "current_connected": bool(cur and (cur["kind"] != "device" or cur["source"] in names)),
                "capture": {"width": p.capture_width, "height": p.capture_height, "fps": p.capture_fps},
                "calibrated": bool(e.monitor.profile), "monitoring": e.monitor.paused_reason or ("live" if e.camera and e.camera.healthy() else "waiting for frames"),
                "files": sorted(str(p.relative_to(config.ROOT)) for d in ("samples", "data/recordings") for p in (config.ROOT / d).glob("*.mp4"))}

    @app.post("/api/camera")
    async def set_camera(body: dict):
        def num(k):
            v = body.get(k)
            return None if v in (None, "") else v
        res = await asyncio.to_thread(E().start_camera, body.get("source"), body.get("kind", "device"), num("width"), num("height"),
                                      num("fps"), True)
        return res

    @app.get("/api/calibration")
    async def get_calibration():
        return E().monitor.profile

    @app.post("/api/calibration")
    async def save_calibration(body: dict):
        e = E()
        f = e.camera.latest() if e.camera else None
        if f is None:
            return {"error": "no camera frame"}
        region = body.get("desk_region")
        if region is not None:
            region = [[round(float(x), 4), round(float(y), 4)] for x, y in region][:20]
            if len(region) < 3:
                return {"error": "desk region needs at least 3 points"}
        bg_rel = None
        if body.get("capture_background"):
            rel = e.monitor._save_image(f.image, "background", None, f.t)
            bg_rel = rel
        prof = e.monitor.profile
        cam_id = e.monitor.camera_id
        prof = e.store.save_profile(cam_id, body.get("name") or "desk", region if region is not None else (prof or {}).get("desk_region"),
                                    f.image.shape[1], f.image.shape[0], bg_rel, profile_id=(prof or {}).get("id") if not body.get("new") else None)
        if "zones" in body:
            zones = []
            for z in body["zones"][:12]:
                rect = [max(0.0, min(1.0, float(v))) for v in z["rect"]]
                if rect[2] - rect[0] > 0.01 and rect[3] - rect[1] > 0.01:
                    zones.append({"name": str(z["name"])[:40], "kind": "exclusion" if z.get("kind") == "exclusion" else "zone", "rect": rect})
            e.store.set_zones(prof["id"], zones)
            prof = e.store.active_profile(cam_id)
        e.monitor.apply_profile(prof)
        e.monitor.scene.set_desk_region(prof.get("desk_region"), f.image.shape[:2])
        e.store.audit("dashboard", "calibration.save", {"profile_id": prof["id"], "zones": len(prof.get("zones", [])), "background": bool(bg_rel)})
        e.bus.publish("calibration", prof)
        return prof

    # ------------------------------------------------------------------ websocket
    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        host = sock.headers.get("host", "")
        origin = sock.headers.get("origin")
        if host not in allowed_hosts() or (origin is not None and origin not in allowed_origins()):
            await sock.close(code=4403)
            return
        await sock.accept()
        e = E()
        loop = asyncio.get_running_loop()
        q = e.bus.attach_queue(loop, maxsize=400)
        e.ws_clients += 1
        try:
            while True:
                topic, payload = await q.get()
                if topic == "perception" and payload:
                    payload = {k: v for k, v in payload.items() if k != "relations"}
                await sock.send_text(json.dumps({"topic": topic, "data": payload}, default=_json_default))
        except (WebSocketDisconnect, RuntimeError):
            pass
        except Exception:
            log.exception("websocket failed")
        finally:
            e.ws_clients -= 1
            e.bus.detach_queue(q)

    return app


def objects_view(e: EchoApp) -> list[dict]:
    out = []
    for o in e.store.list_objects():
        v = e.monitor.object_view(o["id"]) or {}
        last = e.store.last_found(o["id"])
        out.append({"id": o["id"], "name": o["name"], "state": v.get("state") or o["state"], "since": v.get("since") or o.get("state_since"),
                    "reason": v.get("reason"), "zone": v.get("zone") or o.get("last_zone"), "box": v.get("anchor") or o.get("last_box"),
                    "match": v.get("match"), "near": v.get("near"), "references": len(o["references"]),
                    "last_seen_at": last["t"] if last else None, "observations": e.store.observation_count(o["id"]),
                    "created_at": o["created_at"]})
    return out


def _pub(n: dict) -> dict:
    p = n.get("payload") or {}
    return {k: n.get(k) for k in ("id", "created_at", "channel", "title", "body", "status", "status_reason", "attempts", "delivered_at",
                                  "last_error", "object_id", "rule_id", "episode", "event_id", "expires_at")} | {
        "kind": p.get("kind"), "receipt": p.get("receipt"), "confidence": p.get("confidence"), "flavour": p.get("flavour")}


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def main() -> None:
    import uvicorn
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if config.HOST not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit(f"ECHO_HOST={config.HOST} refused: the dashboard is local-only (bind 127.0.0.1).")
    uvicorn.run(create_app(), host=config.HOST, port=config.PORT, log_level="warning", ws_ping_interval=20)


if __name__ == "__main__":
    main()
