"""Camera selection and switching with a MOCK camera and a MOCK device list (no physical webcam is opened here).
Physical USB webcam compatibility is NOT verified by these tests."""
import time

import pytest

from backend.perception import camera as camera_mod
from backend.perception.camera import Frame
from backend.rules.schema import Channel, Condition, Rule

from tests.conftest import desk_frame, with_object

BOX = [0.4, 0.5, 0.55, 0.7]
DEVICES = {"video": [{"index": 0, "name": "MOCK FaceTime HD Camera"}, {"index": 1, "name": "MOCK USB Webcam"}], "audio": []}


class MockCamera:
    """MOCK: stands in for the FFmpeg capture; produces synthetic frames only when told to."""
    instances = []

    def __init__(self, source, kind="device", width=1280, height=720, fps=15, loop=True, gap_s=3.0, on_status=None):
        self.source, self.kind, self.req_w, self.req_h, self.fps = source, kind, width, height, fps
        self.on_status, self.frames_read, self.status, self.started, self.stopped = on_status, 0, "stopped", False, False
        MockCamera.instances.append(self)

    def start(self):
        self.started, self.status = True, "live"
        self.frames_read = 10                                    # pretend the device delivered frames

    def stop(self):
        self.stopped, self.status = True, "stopped"

    def healthy(self):
        return self.status == "live"

    def latest(self):
        return None

    def wait_newer(self, seq, timeout=1.0):
        time.sleep(min(timeout, 0.05))
        return None

    def info(self):
        return {"source": self.source, "kind": self.kind, "status": self.status, "width": self.req_w, "height": self.req_h,
                "fps_requested": self.fps, "frames": self.frames_read, "healthy": self.healthy()}


@pytest.fixture
def cams(app, monkeypatch):
    import backend.service as svc
    MockCamera.instances = []
    devs = {"video": list(DEVICES["video"]), "audio": []}
    monkeypatch.setattr(camera_mod, "list_devices", lambda: devs)
    monkeypatch.setattr(svc, "Camera", MockCamera)
    return devs


def _present(app, oid):
    bg = desk_frame()
    scene = with_object(bg, BOX)
    t = 100.0
    for _ in range(4):
        app.mirage.next = []
        app.monitor.process(Frame(int(t * 10), t, scene), now=t)
        t += 0.5
    assert app.monitor.object_state(oid) == "PRESENT"
    return bg, t


def test_switching_camera_reacquires_objects_and_keeps_memory(app, cams):
    assert app.start_camera("MOCK FaceTime HD Camera", requested=True)["ok"]
    bg = desk_frame()
    oid = app.monitor.enroll("wallet", with_object(bg, BOX), BOX, None, None, True, 1.0)["object_id"]
    rid = app.rules.create(Rule(name="w", target_type="object", target_id=oid, target_name="wallet",
                                condition=Condition.object_missing, channels=[Channel.voice], cooldown_s=0)).id
    app.monitor.stop()
    bg, t = _present(app, oid)
    mirage_before = app.mirage
    res = app.start_camera("MOCK USB Webcam", requested=True)
    assert res["ok"] and res["reacquiring"] == 1 and res["source"] == "MOCK USB Webcam"
    old, new = MockCamera.instances[-2], MockCamera.instances[-1]
    assert old.stopped and new.started and app.camera is new
    assert app.monitor.object_state(oid) == "ENROLLED"                         # must be seen again on the new view
    assert app.monitor.last_result is None and app.monitor.objects[oid].model.anchor_patch is None
    assert app.mirage is mirage_before                                          # no model reload
    assert app.store.get_object(oid) and app.rules.get(rid)                     # objects and rules kept
    app.monitor.stop()
    for _ in range(40):                                                         # the new view does not show it: no alert
        app.mirage.next = []
        app.monitor.process(Frame(int(t * 10), t, bg), now=t)
        t += 0.5
    assert not app.store.events(kind="object_missing") and not app.store.notifications()
    assert app.store.get_setting("camera_source") == "MOCK USB Webcam"


def test_requested_camera_that_is_not_connected_is_refused_not_substituted(app, cams):
    assert app.start_camera("MOCK FaceTime HD Camera", requested=True)["ok"]
    res = app.start_camera("MOCK Unplugged Cam", requested=True)
    assert "not connected" in res["error"] and "MOCK USB Webcam" in res["devices"]
    assert app.camera.source == "MOCK FaceTime HD Camera" and len(MockCamera.instances) == 1


def test_saved_camera_missing_at_boot_is_waited_for_not_replaced(app, cams):
    res = app.start_camera("MOCK USB Webcam (unplugged)", requested=False)
    assert res["ok"] and "not connected" in res["warning"] and app.camera.source == "MOCK USB Webcam (unplugged)"


def test_resolution_and_fps_are_validated_and_applied(app, cams):
    assert "error" in app.start_camera("MOCK USB Webcam", width=99999, height=720, requested=True)
    assert "error" in app.start_camera("MOCK USB Webcam", fps=0, requested=True)
    assert "error" in app.start_camera("MOCK USB Webcam", width="abc", requested=True)
    res = app.start_camera("MOCK USB Webcam", width=640, height=480, fps=30, requested=True)
    assert res["ok"] and (app.camera.req_w, app.camera.req_h, app.camera.fps) == (640, 480, 30)
    p = app.settings.perception
    assert (p.capture_width, p.capture_height, p.capture_fps) == (640, 480, 30)


def test_calibration_is_per_camera(app, cams):
    app.start_camera("MOCK FaceTime HD Camera", requested=True)
    bg = desk_frame()
    rel = app.monitor._save_image(bg, "background", None, 1.0)
    app.monitor.apply_profile(app.store.save_profile(app.monitor.camera_id, "t", None, bg.shape[1], bg.shape[0], rel))
    assert app.start_camera("MOCK USB Webcam", requested=True)["calibrated"] is False     # old desk calibration not reused
    assert app.start_camera("MOCK FaceTime HD Camera", requested=True)["calibrated"] is True


def test_cameras_api_lists_devices_fresh_and_reports_current(app, cams):
    from fastapi.testclient import TestClient

    from backend.app import create_app
    app.start_camera("MOCK USB Webcam", requested=True)
    with TestClient(create_app(app, start=False), base_url="http://127.0.0.1:8765") as c:
        j = c.get("/api/cameras").json()
        assert [d["name"] for d in j["devices"]] == ["MOCK FaceTime HD Camera", "MOCK USB Webcam"]
        assert j["current"]["source"] == "MOCK USB Webcam" and j["current_connected"] is True
        assert set(j["capture"]) == {"width", "height", "fps"}
        cams["video"].append({"index": 2, "name": "MOCK Newly Plugged Cam"})                 # plugged in: appears on refresh
        cams["video"][:] = [d for d in cams["video"] if d["name"] != "MOCK USB Webcam"]       # and the current one unplugged
        j = c.get("/api/cameras").json()
        assert "MOCK Newly Plugged Cam" in [d["name"] for d in j["devices"]] and j["current_connected"] is False
        r = c.post("/api/camera", json={"kind": "device", "source": "MOCK USB Webcam"}).json()
        assert "not connected" in r["error"]
        r = c.post("/api/camera", json={"kind": "device", "source": "MOCK Newly Plugged Cam", "width": 1280, "height": 720}).json()
        assert r["ok"] and r["source"] == "MOCK Newly Plugged Cam"


def test_reenroll_adds_a_reference_to_the_same_object_and_reacquires(app, cams):
    from fastapi.testclient import TestClient

    from backend.app import create_app
    bg = desk_frame()
    scene = with_object(bg, BOX)
    oid = app.monitor.enroll("wallet", scene, BOX, None, None, True, 1.0)["object_id"]
    _present(app, oid)
    refs = len(app.store.get_object(oid)["references"])
    app.monitor.last_frame = Frame(5000, 200.0, scene)
    with TestClient(create_app(app, start=False), base_url="http://127.0.0.1:8765") as c:
        r = c.post("/api/enroll/propose", json={"name": "wallet"}).json()
        assert "already registered" in r["error"] and r["can_reenroll"]
        p = c.post("/api/enroll/propose", json={"name": "wallet", "reenroll": True}).json()
        assert p["id"] and p["reenroll_id"] == oid
        res = c.post("/api/enroll/confirm", json={"id": p["id"], "box": BOX, "on_desk": True}).json()
    assert res["object_id"] == oid and res["reenrolled"]
    assert len(app.store.get_object(oid)["references"]) == refs + 1
    assert len([o for o in app.store.list_objects() if o["name"] == "wallet"]) == 1
    assert app.monitor.object_state(oid) == "ENROLLED"


def _signal_test_camera(monkeypatch):
    import signal
    import subprocess
    monkeypatch.setattr(camera_mod.Camera, "_negotiate", lambda self: None)
    monkeypatch.setattr(camera_mod.Camera, "_cmd", lambda self: ["sleep", "30"])     # MOCK capture process: never sends frames
    statuses = []
    cam = camera_mod.Camera("MOCK cam", "device", 640, 480, 15, on_status=lambda s, d: statuses.append(s))
    cam.w, cam.h = 640, 480
    cam.start()
    deadline = time.monotonic() + 3
    while cam._proc is None and time.monotonic() < deadline:
        time.sleep(0.01)
    return cam, statuses, lambda: cam._proc.send_signal(signal.SIGTERM) if cam._proc else None


def test_quitting_echo_is_not_reported_as_a_camera_failure(monkeypatch):
    cam, statuses, kill = _signal_test_camera(monkeypatch)
    kill()                                       # Ctrl-C / TaskStop signals ffmpeg first ...
    time.sleep(0.3)
    cam.stop()                                   # ... then ECHO shuts down
    assert "unavailable" not in statuses


def test_a_signal_killed_capture_is_still_reported_if_echo_keeps_running(monkeypatch):
    monkeypatch.setattr(camera_mod, "SIGNAL_GRACE_S", 0.2)
    cam, statuses, kill = _signal_test_camera(monkeypatch)
    kill()
    deadline = time.monotonic() + 3
    while "unavailable" not in statuses and time.monotonic() < deadline:
        time.sleep(0.02)
    cam.stop()
    assert "unavailable" in statuses


@pytest.mark.parametrize("shutting_down", [True, False])
def test_ffmpeg_signal_exit_code_during_shutdown(monkeypatch, shutting_down):
    """ffmpeg traps SIGTERM and exits with 255; during ECHO's shutdown that is not a camera failure."""
    monkeypatch.setattr(camera_mod, "SIGNAL_GRACE_S", 0.3)
    monkeypatch.setattr(camera_mod.Camera, "_negotiate", lambda self: None)
    monkeypatch.setattr(camera_mod.Camera, "_cmd", lambda self: ["sh", "-c", "sleep 0.3; exit 255"])   # MOCK ffmpeg
    ev = camera_mod.threading.Event()
    if shutting_down:
        ev.set()
    monkeypatch.setattr(camera_mod, "SHUTTING_DOWN", ev)
    statuses = []
    cam = camera_mod.Camera("MOCK cam", "device", 640, 480, 15, on_status=lambda s, d: statuses.append(s))
    cam.w, cam.h = 640, 480
    cam.start()
    time.sleep(1.2)
    cam.stop()
    assert ("unavailable" in statuses) is (not shutting_down)
