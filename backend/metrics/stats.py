"""Measured performance counters. Every number the dashboard shows comes from here.

Nothing is interpolated or smoothed for appearance: latency summaries are taken
over a bounded window of real measurements, rates count real events.
"""
from __future__ import annotations

import statistics
import subprocess
import threading
import time
from collections import deque

import psutil


class RollingStats:
    """Latency samples (ms) over the last ``window`` measurements."""

    def __init__(self, window: int = 300) -> None:
        self._d: deque[float] = deque(maxlen=window)
        self._lock = threading.Lock()
        self.count = 0
        self.last: float | None = None

    def add(self, value: float) -> None:
        with self._lock:
            self._d.append(float(value))
            self.count += 1
            self.last = float(value)

    def summary(self) -> dict:
        with self._lock:
            data = sorted(self._d)
        if not data:
            return {"n": 0, "total": self.count, "last": None, "avg": None, "median": None, "p95": None, "min": None, "max": None}
        p95 = data[min(len(data) - 1, max(0, int(round(0.95 * (len(data) - 1)))))]
        return {"n": len(data), "total": self.count, "last": round(self.last, 2), "avg": round(statistics.fmean(data), 2),
                "median": round(statistics.median(data), 2), "p95": round(p95, 2),
                "min": round(data[0], 2), "max": round(data[-1], 2)}


class RateCounter:
    """Events per second over a sliding time window."""

    def __init__(self, window_s: float = 5.0) -> None:
        self._t: deque[float] = deque()
        self._w = window_s
        self._lock = threading.Lock()
        self.total = 0

    def tick(self, t: float | None = None) -> None:
        t = time.monotonic() if t is None else t
        with self._lock:
            self._t.append(t)
            self.total += 1
            self._trim(t)

    def _trim(self, t: float) -> None:
        while self._t and t - self._t[0] > self._w:
            self._t.popleft()

    def rate(self) -> float:
        t = time.monotonic()
        with self._lock:
            self._trim(t)
            n = len(self._t)
            if n < 2:
                return 0.0
            span = max(t - self._t[0], 1e-6)
            return round(n / span if span >= 1.0 else n / self._w, 2)


class ProcessMonitor:
    """Process RSS / CPU and system memory, sampled on demand (cheap)."""

    def __init__(self) -> None:
        self.proc = psutil.Process()
        self.proc.cpu_percent(None)
        self._last = 0.0
        self._cache: dict = {}

    @staticmethod
    def _pressure_level() -> int | None:
        try:
            out = subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True, text=True, timeout=1)
            return int(out.stdout.strip())
        except Exception:
            return None

    def sample(self, min_interval_s: float = 1.0) -> dict:
        now = time.monotonic()
        if self._cache and now - self._last < min_interval_s:
            return self._cache
        vm = psutil.virtual_memory()
        level = self._pressure_level()
        self._cache = {
            "rss_mb": round(self.proc.memory_info().rss / 2**20, 1),
            "cpu_percent": round(self.proc.cpu_percent(None), 1),     # 100 = one full core
            "threads": self.proc.num_threads(),
            "system_mem_used_percent": vm.percent,
            "system_mem_available_mb": round(vm.available / 2**20),
            "memory_pressure": {1: "normal", 2: "warning", 4: "critical"}.get(level, "unknown") if level is not None else "unknown",
            "cpu_count": psutil.cpu_count(),
        }
        self._last = now
        return self._cache


class Metrics:
    """The registry of named latency stats and rates for the whole app."""

    def __init__(self) -> None:
        self.latency: dict[str, RollingStats] = {}
        self.rates: dict[str, RateCounter] = {}
        self.counters: dict[str, int] = {}
        self.process = ProcessMonitor()
        self._lock = threading.Lock()

    def lat(self, name: str) -> RollingStats:
        with self._lock:
            if name not in self.latency:
                self.latency[name] = RollingStats()
            return self.latency[name]

    def rate(self, name: str) -> RateCounter:
        with self._lock:
            if name not in self.rates:
                self.rates[name] = RateCounter()
            return self.rates[name]

    def inc(self, name: str, n: int = 1) -> None:
        with self._lock:
            self.counters[name] = self.counters.get(name, 0) + n

    def snapshot(self) -> dict:
        return {
            "latency_ms": {k: v.summary() for k, v in sorted(self.latency.items())},
            "rates_per_s": {k: v.rate() for k, v in sorted(self.rates.items())},
            "counters": dict(sorted(self.counters.items())),
            "process": self.process.sample(),
        }
