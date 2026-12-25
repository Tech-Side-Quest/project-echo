"""The ECHO service container: builds every component and wires them together.

One process. Worker threads: camera reader (ffmpeg), vision loop, outbox,
rule ticker, preview encoder, microphone callback, Discord (own asyncio loop).
The web server runs on the main asyncio loop. Models are loaded once and
shared (Cactus serialises calls internally).
"""
from __future__ import annotations

import base64
import logging
import threading
import time

import cv2

from . import config
from .agent.handlers import Handlers
from .agent.needle import NeedleRouter
from .agent.orchestrator import Orchestrator
from .agent.tools import ToolRegistry
from .audio.capture import Microphone
from .audio.stt import SpeechRecognizer
from .audio.speech.service import SpeechService
from .automation.actions import Automation
from .config import Settings
from .core import clock
from .core.bus import EventBus
from .memory.db import Database
from .memory.store import MemoryStore
from .metrics.stats import Metrics
from .notifications.alerts import AlertService
from .notifications.channels import LocalDesktopChannel, VoiceChannel
from .notifications.discord_bot import DiscordBridge
from .notifications.outbox import Outbox
from .perception import camera as camera_mod
from .perception.camera import Camera
from .perception.mirage import MirageEngine, verify_models
from .perception.monitor import VisionMonitor
from .rules.engine import RuleEngine
from .rules.schema import Channel, Condition, Rule

log = logging.getLogger("echo")

SWITCH_MIN_FRAMES_WAIT = 5
PREFERRED_CAMERA_HINTS = ("usb", "webcam", "logitech", "c920", "c922", "brio", "elgato", "razer", "anker")


def pick_default_camera(devices: list[dict]) -> str | None:
    names = [d["name"] for d in devices]
    for n in names:                                   # an external USB webcam first
        if any(h in n.lower() for h in PREFERRED_CAMERA_HINTS):
            return n
    for n in names:                                   # then the built-in camera (stable, no phone involved)
        if "macbook" in n.lower() or "facetime" in n.lower() or "built-in" in n.lower():
            return n
    others = [n for n in names if "desk view" not in n.lower() and "iphone" not in n.lower()]
    return (others or names or [None])[0]


class EchoApp:
    def __init__(self, data_dir=None, db_path=None, start_hardware: bool = True) -> None:
        self.started_at = clock.now()
        self.start_hardware = start_hardware
        self.settings = Settings()
        self.db = Database(db_path or config.DB_PATH)
        self.store = MemoryStore(self.db, data_dir or config.DATA_DIR)
        saved = self.store.get_setting("settings")
        if saved:
            self.settings.apply(saved)
        self.bus = EventBus()
        self.metrics = Metrics()
        self.boot = {"phase": "starting", "steps": [], "errors": []}
        self.model_check: dict = {}

        # perception
        self.mirage = MirageEngine(threads=config.THREADS)
        self.camera: Camera | None = None
        self.monitor = VisionMonitor(self.settings, self.store, self.bus, self.metrics, self.mirage, on_event=self.on_event)

        # voice
        self.tts = SpeechService(self.settings.voice, self.store.data_dir,
                                 on_state=lambda speaking, text: self.bus.publish("speaking", {"speaking": speaking, "text": text}),
                                 pronunciations=self.pronunciations, player=None if start_hardware else (lambda audio, sr, cancel: None))
        self.stt = SpeechRecognizer()
        from .integrations.phantom import PhantomBridge
        self.phantom = PhantomBridge(self)
        self.needle: NeedleRouter | None = NeedleRouter()
        self.mic: Microphone | None = None

        # rules + notifications
        self.discord_cfg = config.discord_config()
        self.outbox = Outbox(self.store, self.settings.notifications.max_retries, self.settings.notifications.alert_max_age_s,
                             on_change=lambda item: self.bus.publish("notification", _public_notification(item)))
        self.alerts = AlertService(self.settings, self.store, self.outbox, discord_configured=lambda: self.discord_cfg.configured,
                                   object_state=self.monitor.object_state)
        self.outbox.is_stale = self.alerts.is_stale
        self.rules = RuleEngine(self.store, on_fire=self.alerts.on_fire)
        self.outbox.register(LocalDesktopChannel(enabled=lambda: self.settings.notifications.local_desktop))
        self.outbox.register(VoiceChannel(self.tts, enabled=lambda: self.settings.notifications.voice_alerts))

        # agent
        self.registry = ToolRegistry(privacy_on=lambda: self.settings.privacy.privacy_mode)
        self.handlers = Handlers(self)
        self.handlers.bind_all(self.registry)
        self.orchestrator = Orchestrator(self)
        self.automation = Automation(speak=lambda text: self.tts.speak(text), audit=self.store.audit)

        self.discord = DiscordBridge(self.discord_cfg, execute_tool=self.remote_tool, ask=self.remote_ask, audit=self.store.audit,
                                     on_status=lambda s, d: self.bus.publish("discord", self.discord.info()),
                                     evidence_allowed=lambda: self.settings.privacy.evidence_uploads,
                                     remote_snapshots_allowed=lambda: self.settings.privacy.remote_snapshots,
                                     read_file=self.read_data_file)
        self.outbox.register(self.discord)
        self._threads_stop = threading.Event()
        self.ws_clients = 0
        self._ensure_default_rules()

    # ------------------------------------------------------------------ boot
    def _step(self, name: str, ok: bool = True, detail: str = "", ms: float | None = None) -> None:
        self.boot["steps"].append({"name": name, "ok": ok, "detail": detail, "ms": ms, "t": clock.now()})
        if not ok:
            self.boot["errors"].append(f"{name}: {detail}")
        log.info("boot: %s %s %s", name, "ok" if ok else "FAILED", detail)
        self.bus.publish("boot", self.boot)

    def start(self) -> None:
        threading.Thread(target=self._boot, name="boot", daemon=True).start()

    def _boot(self) -> None:
        config.offline_environment()
        try:
            self.model_check = verify_models()
            files = self.model_check.get("files", {})
            self._step("model files", bool(self.model_check.get("verified")), self.model_check.get("error") or
                       ", ".join(f"{k} {'sha256 ok' if v['ok'] else 'MISMATCH'}" for k, v in files.items()))
        except Exception as exc:
            self._step("model files", False, str(exc))
        t0 = time.perf_counter()
        try:
            self.mirage.load()
            self._step("Mirage (vision)", True, "models/mirage.cact", round((time.perf_counter() - t0) * 1000))
        except Exception as exc:
            self._step("Mirage (vision)", False, f"{type(exc).__name__}: {exc}")
        self.monitor.load_objects()
        self.outbox.start()
        threading.Thread(target=self._ticker, name="rules-ticker", daemon=True).start()
        threading.Thread(target=self._preview_loop, name="preview", daemon=True).start()
        threading.Thread(target=self._metrics_loop, name="metrics", daemon=True).start()
        if self.start_hardware:
            self.start_camera(self.store.get_setting("camera_source"), self.store.get_setting("camera_kind") or "device")
        t0 = time.perf_counter()
        try:
            self.stt.load()
            self._step("Whistle (speech)", True, "models/whistle.cact", round((time.perf_counter() - t0) * 1000))
        except Exception as exc:
            self._step("Whistle (speech)", False, f"{type(exc).__name__}: {exc}")
        t0 = time.perf_counter()
        try:
            self.needle._ensure([o["name"] for o in self.store.list_objects()])
            self._step("Needle (tool calling)", True, "models/needle3.cact", round((time.perf_counter() - t0) * 1000))
        except Exception as exc:
            self._step("Needle (tool calling)", False, f"{type(exc).__name__}: {exc}")
            self.needle = None
        if self.start_hardware:
            self.start_mic()
            self.discord.start()
        self._load_voice()
        self.boot["phase"] = "ready"
        self._step("ready", True, f"dashboard on http://{config.HOST}:{config.PORT}")
        if self.stt.fallback is not None:
            # warm Whisper small in the background (the default recogniser, and Whistle mode's re-check)
            def warm():
                t0 = time.perf_counter()
                try:
                    self.stt.fallback.load()
                    self._step("Whisper small (speech)", True, "local Hugging Face cache, int8 CPU",
                               round((time.perf_counter() - t0) * 1000))
                except Exception as exc:
                    self._step("Whisper small (speech)", False, f"{type(exc).__name__}: {exc}")
            threading.Thread(target=warm, daemon=True).start()

    # ------------------------------------------------------------------ voice output
    def pronunciations(self) -> dict:
        """User pronunciation dictionary (word -> how to say it), stored in the settings table."""
        return dict(self.store.get_setting("pronunciations", {}) or {})

    def set_pronunciations(self, mapping: dict, actor: str = "dashboard") -> dict:
        clean = {str(k).strip()[:60]: str(v).strip()[:120] for k, v in (mapping or {}).items() if str(k).strip() and str(v).strip()}
        self.store.set_setting("pronunciations", dict(list(clean.items())[:300]))
        self.store.audit(actor, "voice.pronunciations", {"entries": len(clean)})
        return clean

    def _load_voice(self) -> None:
        """Load only the selected TTS engine; macOS say stays available as the fallback."""
        if self.settings.voice.tts_engine == "macos":
            self._step("Speech output", True, "macOS say (baseline)")
            return
        t0 = time.perf_counter()
        eng = self.tts.ensure_engine()
        if eng is not None:
            self._step(f"Speech output ({eng.label})", True, f"{eng.backend}, voice {eng.default_voice}", round((time.perf_counter() - t0) * 1000))
        elif "missing:" in (getattr(self.tts, "last_error", "") or ""):
            # an optional voice that was never downloaded (the default public install): not a failure
            self._step("Speech output", True, f"macOS say (the optional {self.settings.voice.tts_engine} voice is not installed; "
                                              f"see MODEL_LICENSES.md)")
        else:
            self._step("Speech output", False, f"{self.settings.voice.tts_engine} unavailable, using macOS say: {getattr(self.tts, 'last_error', '')}")

    def shutdown(self) -> None:
        self._threads_stop.set()
        self.monitor.stop()
        if self.camera:
            self.camera.on_status = lambda s, d: None          # stopping ECHO is not a camera failure
            self.camera.stop()
        if self.mic:
            self.mic.stop()
        self.outbox.stop()
        self.discord.stop()
        self.tts.shutdown()

    # ------------------------------------------------------------------ camera
    def start_camera(self, source: str | None = None, kind: str = "device", width: int | None = None, height: int | None = None,
                     fps: int | None = None, requested: bool = False) -> dict:
        """(Re)start capture without restarting ECHO or reloading any model.

        ``requested`` = the user picked this camera: if it is not connected the request fails; ECHO never silently opens a
        different camera. At boot the saved camera is opened even if it is unplugged right now (it is retried until it
        appears); only a first run with no saved choice picks one automatically.
        Switching: monitoring is suspended, the old camera released, the new one opened and given a short warm-up; the
        old view's boxes and tracks are dropped. A different camera means a different view, so every object must be
        reacquired before any absence is concluded (no false 'gone' alerts from the switch itself)."""
        p = self.settings.perception
        if any(v is not None for v in (width, height, fps)):
            patch = {k: v for k, v in (("capture_width", width), ("capture_height", height), ("capture_fps", fps)) if v is not None}
            try:
                patch = {k: int(v) for k, v in patch.items()}
            except (TypeError, ValueError):
                return {"error": "resolution and fps must be whole numbers"}
            if not (160 <= patch.get("capture_width", p.capture_width) <= 3840 and 120 <= patch.get("capture_height", p.capture_height) <= 2160
                    and 1 <= patch.get("capture_fps", p.capture_fps) <= 60):
                return {"error": "resolution must be 160x120..3840x2160 and fps 1..60"}
            self.patch_settings({"perception": patch}, "dashboard" if requested else "system")
        note = None
        if kind == "file":
            p_ = (config.ROOT / source).resolve() if source and not source.startswith("/") else (source and __import__("pathlib").Path(source).resolve())
            if not p_ or config.ROOT.resolve() not in p_.parents or not p_.is_file():
                return {"error": "file sources must be inside the project folder"}
            source = str(p_)
        else:
            devs = camera_mod.list_devices().get("video", [])
            names = [d["name"] for d in devs]
            if source and source not in names:
                if requested:
                    return {"error": f"camera '{source}' is not connected; refresh the camera list", "devices": names}
                note = f"saved camera '{source}' is not connected; waiting for it (choose another camera in CALIBRATE)"
            elif not source:
                source = pick_default_camera(devs)
            if not source:
                self._step("camera", False, "no camera found")
                self.monitor.camera_status("unavailable", "no camera found")
                return {"error": "no camera found"}
        cam_id = ("file:" if kind == "file" else "device:") + source
        old = self.camera
        old_id, old_size = self.monitor.camera_id, (old.req_w, old.req_h) if old else None
        self.monitor.stop()                                   # suspend monitoring first: no observation sees a half-switched camera
        if old:
            old.on_status = lambda s, d: None                 # a deliberate stop is not a camera failure
            old.stop()
        self.monitor.camera_outage = None
        cam = Camera(source, kind, p.capture_width, p.capture_height, p.capture_fps, loop=True, gap_s=self.settings.state.camera_gap_s,
                     on_status=lambda s, d: self.monitor.camera_status(s, d))
        self.camera = cam
        self.monitor.camera_id = cam_id
        self.monitor.input_label = "LIVE CAMERA" if kind == "device" else f"RECORDED FILE · {source.rsplit('/', 1)[-1]}"
        self.store.upsert_camera(cam_id, source.rsplit("/", 1)[-1], kind, source)
        self.store.set_setting("camera_source", source if kind == "device" else str(__import__("pathlib").Path(source).relative_to(config.ROOT.resolve())))
        self.store.set_setting("camera_kind", kind)
        self.monitor.clear_view()
        reacquired = 0
        if old is not None and old_id != cam_id:
            reacquired = self.monitor.reacquire_all(f"camera switched to {source.rsplit('/', 1)[-1]}: a different view, so the object "
                                                    "must be seen again before any absence is concluded")
        elif old is not None and old_size != (p.capture_width, p.capture_height):
            with self.monitor._lock:                          # same view, new resolution: only pixel-level anchors are stale
                for tr in self.monitor.objects.values():
                    tr.model.anchor_patch, tr.model.anchor_patch_box = None, None
        self.monitor.apply_profile(self.store.active_profile(cam_id))       # camera-specific calibration (persisted per camera)
        self.monitor.begin_warmup(0)
        cam.start()
        ok = self._wait_frames(cam, SWITCH_MIN_FRAMES_WAIT, timeout=8.0) if requested else None
        self.monitor.start(cam)
        if old is not None:
            self.store.audit("dashboard" if requested else "system", "camera.switch",
                             {"from": old_id, "to": cam_id, "reacquire": reacquired, "size": [p.capture_width, p.capture_height], "fps": p.capture_fps})
        self._step("camera", note is None, note or f"{kind}: {source}")
        self.bus.publish("camera", cam.info())
        res = {"ok": True, "source": source, "kind": kind, "camera": cam.info(), "reacquiring": reacquired,
               "calibrated": bool(self.monitor.profile)}
        if note:
            res["warning"] = note
        if requested and not ok:
            res["warning"] = "no frames from this camera yet; monitoring stays paused for it until frames arrive (it keeps retrying)"
        return res

    @staticmethod
    def _wait_frames(cam: Camera, n: int, timeout: float) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cam.frames_read >= n and cam.healthy():
                return True
            time.sleep(0.1)
        return False

    # ------------------------------------------------------------------ mic
    def start_mic(self) -> None:
        def on_level(level, state):
            self.bus.publish("level", {"level": round(level, 4), "state": state})

        def on_utterance(samples, how):
            if not self.settings.voice.hands_free or self.settings.privacy.mic_muted or self.settings.privacy.privacy_mode:
                return
            self.orchestrator.handle_audio(samples, "voice", how)

        try:
            self.mic = Microphone(is_speaking=lambda: self.tts.speaking, on_level=on_level, on_utterance=on_utterance,
                                  device=self.settings.voice.input_device)
            self.mic.hands_free = self.settings.voice.hands_free
            self.mic.muted = self.settings.privacy.mic_muted or self.settings.privacy.privacy_mode
            self.mic.start()
            self._step("microphone", self.mic.error is None, self.mic.error or self.mic.status)
        except Exception as exc:
            self._step("microphone", False, f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------ events
    def on_event(self, ev: dict) -> None:
        decisions = self.rules.on_event(ev)
        if decisions:
            self.bus.publish("rule_decisions", {"event_id": ev["id"], "decisions": decisions})

    def _ensure_default_rules(self) -> None:
        if self.store.get_setting("default_rules_v1"):
            return
        if not any(r.condition == Condition.camera_failure for r in self.rules.list()):
            self.rules.create(Rule(name="camera failure", target_type="system", target_name="camera", condition=Condition.camera_failure,
                                   channels=[Channel.local], cooldown_s=300, created_by="system"))
        self.store.set_setting("default_rules_v1", True)

    def _ticker(self) -> None:
        last_cleanup = 0.0
        while not self._threads_stop.wait(1.0):
            try:
                now = clock.now()
                res = self.rules.tick(now, self.monitor.object_state)
                if res:
                    self.bus.publish("rule_decisions", {"decisions": res})
                if now - last_cleanup > 3600:
                    last_cleanup = now
                    days = self.settings.privacy.snapshot_retention_days
                    n = self.store.delete_snapshots(older_than=now - days * 86400)
                    if n:
                        self.store.audit("retention", "snapshots.expired", {"deleted": n, "days": days})
            except Exception:
                log.exception("ticker failed")

    # ------------------------------------------------------------------ preview + metrics streams
    def _preview_loop(self) -> None:
        last_seq = -1
        while not self._threads_stop.is_set():
            p = self.settings.perception
            self._threads_stop.wait(1.0 / max(1.0, p.preview_fps))
            pv = self.settings.privacy
            if self.ws_clients <= 0 or self.camera is None or pv.privacy_mode or pv.camera_paused:
                continue
            f = self.camera.latest()
            if f is None or f.seq == last_seq:
                continue
            last_seq = f.seq
            img = f.image
            h, w = img.shape[:2]
            s = min(1.0, p.preview_max_side / max(h, w))
            if s < 1:
                img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 72])
            if ok:
                self.metrics.rate("preview").tick()
                self.bus.publish("frame", {"seq": f.seq, "t": f.t, "w": img.shape[1], "h": img.shape[0],
                                           "jpeg": base64.b64encode(buf.tobytes()).decode()})

    def _metrics_loop(self) -> None:
        last_frames, last_t = 0, time.monotonic()
        while not self._threads_stop.wait(1.0):
            try:
                cam = self.camera
                now = time.monotonic()
                frames = cam.frames_read if cam else 0
                self.capture_fps = round((frames - last_frames) / max(now - last_t, 1e-3), 1) if frames >= last_frames else 0.0
                last_frames, last_t = frames, now
                self.bus.publish("metrics", self.metrics_view())
            except Exception:
                log.exception("metrics failed")

    capture_fps = 0.0

    def metrics_view(self) -> dict:
        m = self.metrics.snapshot()
        lat = m["latency_ms"]
        return {"capture_fps": self.capture_fps, "inference_per_s": m["rates_per_s"].get("inference", 0.0),
                "preview_fps": m["rates_per_s"].get("preview", 0.0), "interval_s": self.monitor.interval(),
                "mode": "burst" if self.monitor.interval() < self.settings.perception.idle_interval_s else "idle",
                "latency_ms": lat, "counters": m["counters"], "process": m["process"],
                "observations": self.monitor.observations, "skipped_frames": self.monitor.skipped_frames,
                "outbox": self.store.notification_counts(), "disk": self.store.disk_usage(),
                "mirage_ms": (lat.get("mirage_ms") or {}).get("avg")}

    # ------------------------------------------------------------------ privacy / settings
    def save_settings(self) -> None:
        self.store.set_setting("settings", self.settings.to_dict())

    def patch_settings(self, patch: dict, actor: str = "dashboard") -> list[str]:
        changed = self.settings.apply(patch)
        if changed:
            self.save_settings()
            self.store.audit(actor, "settings.change", {"changed": changed})
            if self.mic:
                self.mic.hands_free = self.settings.voice.hands_free
                self.mic.muted = self.settings.privacy.mic_muted or self.settings.privacy.privacy_mode
            self.outbox.max_retries = self.settings.notifications.max_retries
            self.outbox.max_age_s = self.settings.notifications.alert_max_age_s
            if any(c in changed for c in ("voice.tts_engine", "voice.neural_voice")):
                threading.Thread(target=self._load_voice, daemon=True).start()
            if any(c.startswith("voice.") for c in changed):
                self.tts.fallback.default_voice = self.settings.voice.voice if self.settings.voice.voice in self.tts.fallback.locales else self.tts.fallback.default_voice
            self.bus.publish("settings", self.settings.to_dict())
        return changed

    def set_privacy(self, enabled: bool, actor: str = "dashboard") -> None:
        self.patch_settings({"privacy": {"privacy_mode": enabled}}, actor)
        if enabled:
            self.tts.stop()
            if self.mic:
                self.mic.cancel()
        self.store.add_event(t=clock.now(), kind="privacy_on" if enabled else "privacy_off", severity="info",
                             summary="Privacy mode on: camera and microphone paused" if enabled else "Privacy mode off: monitoring resumed",
                             details={"actor": actor})
        if not enabled:
            # nothing is known about the scene for the paused period: revalidate
            self.monitor.camera_down("privacy mode")
        self.bus.publish("privacy", self.settings.privacy.__dict__)

    def read_data_file(self, rel: str) -> bytes | None:
        p = self.store.abs_path(rel)
        return p.read_bytes() if p else None

    # ------------------------------------------------------------------ remote (Discord)
    def remote_tool(self, tool: str, args: dict, source: str, user_ref: str | None) -> dict:
        from .agent.tools import Ctx
        out = self.registry.execute(tool, args, Ctx(source=source, user_ref=user_ref))
        res = out.result if isinstance(out.result, dict) else {}
        try:
            self.store.log_tool_call({"t": clock.now(), "source": source, "user_ref": user_ref, "instruction": f"/{tool}", "router": "slash command",
                                      "selected": tool, "arguments": out.args, "result": {k: v for k, v in res.items() if k != "proposal"},
                                      "ok": out.ok, "error": out.error, "duration_ms": out.duration_ms})
        except Exception:
            log.exception("tool log failed")
        self.bus.publish("trace", {"id": f"discord-{int(time.time() * 1000)}", "source": source, "step": "EXECUTION", "status": "done" if out.ok else "failed",
                                   "tool": tool, "args": out.args, "reply": res.get("reply") or out.error})
        return {"ok": out.ok, "reply": res.get("reply") or out.error, "result": res, "error": out.error}

    def remote_ask(self, text: str, source: str, user_ref: str | None) -> dict:
        return self.orchestrator.handle_text(text, source, user_ref)

    # ------------------------------------------------------------------ status
    def status(self) -> dict:
        rules = self.rules.list()
        now = clock.now()
        return {
            "boot": self.boot, "started_at": self.started_at,
            "camera": (self.camera.info() | {"input": self.monitor.input_label}) if self.camera else {"status": "none"},
            "monitoring": {"paused_reason": self.monitor.paused_reason, "interval_s": self.monitor.interval(),
                           "observations": self.monitor.observations, "outage": self.monitor.camera_outage,
                           "calibrated": self.monitor.profile is not None,
                           "background_reference": self.monitor.background is not None},
            "objects": [self.monitor.object_view(oid) for oid in list(self.monitor.objects)],
            "rules": {"total": len(rules), "active": sum(1 for r in rules if r.active and not (r.paused_until and r.paused_until > now))},
            "discord": self.discord.info(),
            "privacy": dict(self.settings.privacy.__dict__),
            "models": {"mirage": self.mirage.info(), "speech": self.stt.info(), "needle": self.needle.info() if self.needle else None,
                       "tts": {k: v for k, v in self.tts.info().items() if k != "voices"}, "files": self.model_check},
            "mic": self.mic.info() if self.mic else None,
            "automation": self.automation.info(),
            "outbox": self.store.notification_counts(),
            "metrics": self.metrics_view(),
            "router": self.settings.agent.router,
            "display_tz": config.DISPLAY_TZ,
        }


def _public_notification(item: dict | None) -> dict | None:
    if not item:
        return None
    p = item.get("payload") or {}
    return {k: item.get(k) for k in ("id", "created_at", "channel", "title", "body", "status", "status_reason", "attempts", "delivered_at",
                                     "last_error", "object_id", "rule_id", "episode", "event_id")} | {
        "kind": p.get("kind"), "receipt": p.get("receipt"), "confidence": p.get("confidence")}
