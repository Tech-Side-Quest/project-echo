"""Camera capture, separated from inference.

Capture runs FFmpeg's AVFoundation input in a child process and reads raw BGR
frames from its stdout on a dedicated thread. Only the newest frame is kept (a
one-slot "latest frame" buffer): inference reads whatever is newest and never
queues stale frames. Devices are selected by *name*, so the list shown in the
dashboard and the device actually opened cannot disagree.

The same class plays recorded video files (``kind="file"``) in real time, which
makes live-like runs repeatable.

Health: if no frame arrives for ``gap_s`` the camera is reported unavailable and
FFmpeg is restarted with exponential backoff (USB unplug, sleep/wake, another
app grabbing the camera). Every frame gets a monotonically increasing sequence
id and a wall-clock timestamp taken when it was read.
"""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("echo.camera")
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"


@dataclass
class Frame:
    seq: int
    t: float              # wall clock epoch seconds when the frame was read
    image: np.ndarray     # BGR uint8, shape (h, w, 3)

    @property
    def w(self) -> int:
        return self.image.shape[1]

    @property
    def h(self) -> int:
        return self.image.shape[0]


def list_devices() -> dict:
    """AVFoundation video and audio devices, as FFmpeg sees them (names are the stable key)."""
    try:
        out = subprocess.run([FFMPEG, "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                             capture_output=True, text=True, timeout=10).stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"video": [], "audio": [], "error": str(exc)}
    video, audio, section = [], [], None
    for line in out.splitlines():
        if "video devices" in line:
            section = video
        elif "audio devices" in line:
            section = audio
        else:
            m = re.search(r"\[(\d+)\] (.+)$", line)
            if m and section is not None:
                name = m.group(2).strip()
                section.append({"index": int(m.group(1)), "name": name,
                                "is_screen": name.lower().startswith("capture screen"),
                                "is_desk_view": "desk view" in name.lower()})
    return {"video": [d for d in video if not d["is_screen"]], "audio": audio}


def supported_modes(name: str) -> list[dict]:
    """Ask the device for its modes by requesting an impossible frame rate (FFmpeg then lists them)."""
    try:
        err = subprocess.run([FFMPEG, "-hide_banner", "-f", "avfoundation", "-framerate", "1", "-i", f"{name}:none",
                              "-frames:v", "1", "-f", "null", "-"], capture_output=True, text=True, timeout=15).stderr
    except (OSError, subprocess.TimeoutExpired):
        return []
    modes = []
    for m in re.finditer(r"(\d+)x(\d+)@\[([\d.]+) ([\d.]+)\]fps", err):
        modes.append({"w": int(m.group(1)), "h": int(m.group(2)), "fps_min": float(m.group(3)), "fps_max": float(m.group(4))})
    return modes


def choose_mode(modes: list[dict], w: int, h: int, fps: int) -> tuple[int, int, int]:
    """Returns (width, height, device fps). The device is opened at its listed maximum rate because
    AVFoundation rejects other values that it lists as supported (e.g. "15" on a 15-30 fps MacBook
    camera); ffmpeg then drops frames down to the requested rate."""
    if not modes:
        return w, h, fps
    landscape = [m for m in modes if m["w"] >= m["h"]] or modes
    best = min(landscape, key=lambda m: (abs(m["w"] * m["h"] - w * h), -m["w"]))
    return best["w"], best["h"], int(round(best["fps_max"]))


SIGNAL_GRACE_S = 3.0      # see Camera._run: a signal-stopped ffmpeg is reported only if ECHO is not shutting down
SIGNAL_EXIT = 255         # ffmpeg's exit code after it received SIGINT/SIGTERM
SHUTTING_DOWN = threading.Event()     # set by the server's signal handler (backend/app.py)


class Camera:
    def __init__(self, source: str, kind: str = "device", width: int = 1280, height: int = 720, fps: int = 15,
                 loop: bool = True, gap_s: float = 3.0, on_status=None) -> None:
        self.source, self.kind = source, kind
        self.req_w, self.req_h, self.req_fps = width, height, fps
        self.loop, self.gap_s = loop, gap_s
        self.on_status = on_status or (lambda status, detail: None)
        self.w = self.h = 0
        self.fps = fps
        self.device_fps = fps
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest: Frame | None = None
        self.seq = 0
        self.frames_read = 0
        self.restarts = 0
        self.status = "stopped"          # stopped | starting | live | unavailable | ended
        self.status_detail = ""
        self.last_frame_mono: float | None = None
        self.opened_at: float | None = None
        self._stderr_tail: list[str] = []

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"camera:{self.source}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._kill()
        if self._thread:
            self._thread.join(timeout=3)
        self._set_status("stopped", "")

    def _set_status(self, status: str, detail: str) -> None:
        if status != self.status or detail != self.status_detail:
            self.status, self.status_detail = status, detail
            try:
                self.on_status(status, detail)
            except Exception:
                log.exception("camera status callback failed")

    def _cmd(self) -> list[str]:
        if self.kind == "file":
            cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-re"]
            if self.loop:
                cmd += ["-stream_loop", "-1"]
            return cmd + ["-i", self.source, "-an", "-vf", f"scale={self.w}:{self.h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        out_fps = min(self.req_fps, self.device_fps)
        return [FFMPEG, "-hide_banner", "-loglevel", "error", "-f", "avfoundation", "-pixel_format", "nv12",
                "-framerate", str(self.device_fps), "-video_size", f"{self.w}x{self.h}", "-i", f"{self.source}:none",
                "-an", "-vf", f"fps={out_fps}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]

    def _negotiate(self) -> None:
        if self.kind == "file":
            self.w, self.h = self._file_size()
            return
        modes = supported_modes(self.source)
        self.w, self.h, self.device_fps = choose_mode(modes, self.req_w, self.req_h, self.req_fps)
        self.fps = min(self.req_fps, self.device_fps)

    def _file_size(self) -> tuple[int, int]:
        try:
            import cv2
            cap = cv2.VideoCapture(self.source)
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
        except Exception:
            w, h = 0, 0
        if not w or not h:
            return self.req_w, self.req_h
        scale = min(1.0, self.req_w / max(w, h)) if max(w, h) > self.req_w else 1.0
        return int(w * scale) // 2 * 2, int(h * scale) // 2 * 2

    def _run(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            self._set_status("starting", f"opening {self.source}")
            try:
                self._negotiate()
                # own session: Ctrl-C / SIGTERM sent to ECHO's process group must not kill ffmpeg before ECHO has stopped it
                # (that looked like a camera failure on every quit). ECHO always stops it itself; if ECHO dies, ffmpeg's
                # next write fails (broken pipe) and it exits.
                self._proc = subprocess.Popen(self._cmd(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
                                              start_new_session=True)
            except OSError as exc:
                self._set_status("unavailable", f"cannot start ffmpeg: {exc}")
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 30)
                continue
            threading.Thread(target=self._drain_stderr, args=(self._proc,), daemon=True).start()
            self.opened_at = time.time()
            got_any = self._read_frames(self._proc)
            try:
                rc = self._proc.wait(timeout=0.5) if self._proc else None     # reap it: poll() can still be None right at EOF
            except subprocess.TimeoutExpired:
                rc = None
            self._kill()
            if rc is not None and (rc < 0 or rc == SIGNAL_EXIT) and not self._stop.is_set():
                # ffmpeg was stopped by a signal (Ctrl-C / SIGTERM to ECHO's processes while ECHO shuts down): give ECHO a
                # moment to stop us before calling it a camera failure, so quitting is not an alert
                end = time.monotonic() + SIGNAL_GRACE_S
                while time.monotonic() < end and not (self._stop.is_set() or SHUTTING_DOWN.is_set()):
                    self._stop.wait(0.1)
            if self._stop.is_set() or SHUTTING_DOWN.is_set():
                break
            if self.kind == "file" and not self.loop and got_any:
                self._set_status("ended", "end of file")
                break
            tail = " | ".join(self._stderr_tail[-2:])[:300]
            self._set_status("unavailable", tail or "camera stopped delivering frames")
            self.restarts += 1
            self._stop.wait(backoff)
            backoff = 1.0 if got_any else min(backoff * 2, 30)

    def _read_frames(self, proc: subprocess.Popen) -> bool:
        size = self.w * self.h * 3
        got_any = False
        watchdog = threading.Thread(target=self._watchdog, args=(proc,), daemon=True)
        self.last_frame_mono = time.monotonic()
        watchdog.start()
        while not self._stop.is_set():
            buf = _read_exact(proc.stdout, size)
            if buf is None:
                return got_any
            t = time.time()
            img = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)
            with self._cond:
                self.seq += 1
                self.frames_read += 1
                self._latest = Frame(self.seq, t, img)
                self.last_frame_mono = time.monotonic()
                self._cond.notify_all()
            if not got_any:
                got_any = True
                self._set_status("live", f"{self.w}x{self.h}@{self.fps}")
        return got_any

    def _watchdog(self, proc: subprocess.Popen) -> None:
        while proc.poll() is None and not self._stop.is_set():
            time.sleep(0.5)
            if self.last_frame_mono and time.monotonic() - self.last_frame_mono > self.gap_s:
                self._set_status("unavailable", f"no frame for {self.gap_s:.0f} s")
                self._kill()
                return

    def _drain_stderr(self, proc: subprocess.Popen) -> None:
        for raw in iter(proc.stderr.readline, b""):
            line = raw.decode("utf-8", "replace").strip()
            if line:
                self._stderr_tail = (self._stderr_tail + [line])[-5:]

    def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()

    # ------------------------------------------------------------ access
    def latest(self) -> Frame | None:
        with self._lock:
            return self._latest

    def wait_newer(self, seq: int, timeout: float) -> Frame | None:
        with self._cond:
            self._cond.wait_for(lambda: self._latest is not None and self._latest.seq > seq, timeout=timeout)
            return self._latest if self._latest is not None and self._latest.seq > seq else None

    def healthy(self) -> bool:
        return self.status == "live" and self.last_frame_mono is not None and time.monotonic() - self.last_frame_mono <= self.gap_s

    def info(self) -> dict:
        age = None if self.last_frame_mono is None else round(time.monotonic() - self.last_frame_mono, 2)
        return {"source": self.source, "kind": self.kind, "status": self.status, "detail": self.status_detail,
                "width": self.w, "height": self.h, "fps_requested": self.fps, "device_fps": self.device_fps, "frames": self.frames_read,
                "restarts": self.restarts, "last_frame_age_s": age, "healthy": self.healthy()}


def _read_exact(stream, size: int) -> bytes | None:
    chunks, remaining = [], size
    while remaining:
        try:
            chunk = stream.read(remaining)
        except (OSError, ValueError):
            return None
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)
