"""In-process event bus.

Producers run on worker threads (camera, perception, audio) or on the asyncio
loop (web, Discord). Subscribers are either synchronous callables (called on the
publisher's thread; keep them fast) or asyncio queues (WebSocket clients), fed
thread-safely through ``loop.call_soon_threadsafe``. Queues are bounded: a slow
client loses old messages instead of growing memory without limit.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from collections import defaultdict
from typing import Any, Callable

log = logging.getLogger("echo.bus")


class EventBus:
    def __init__(self) -> None:
        self._sync: dict[str, list[Callable[[str, Any], None]]] = defaultdict(list)
        self._queues: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue, frozenset[str] | None]] = []
        self._lock = threading.Lock()

    def subscribe(self, topic: str, fn: Callable[[str, Any], None]) -> None:
        with self._lock:
            self._sync[topic].append(fn)

    def attach_queue(self, loop: asyncio.AbstractEventLoop, maxsize: int = 256,
                     topics: set[str] | None = None) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        with self._lock:
            self._queues.append((loop, q, frozenset(topics) if topics else None))
        return q

    def detach_queue(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._queues = [entry for entry in self._queues if entry[1] is not q]

    def publish(self, topic: str, payload: Any = None) -> None:
        with self._lock:
            handlers = list(self._sync.get(topic, ())) + list(self._sync.get("*", ()))
            queues = list(self._queues)
        for fn in handlers:
            try:
                fn(topic, payload)
            except Exception:  # a broken subscriber must never break the producer
                log.exception("bus subscriber failed for %s", topic)
        for loop, q, topics in queues:
            if topics is not None and topic not in topics:
                continue
            try:
                loop.call_soon_threadsafe(_offer, q, (topic, payload))
            except RuntimeError:
                pass  # loop closed


def _offer(q: asyncio.Queue, item) -> None:
    if q.full():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
    q.put_nowait(item)
