"""Notification outbox: store first, deliver later.

Every notification is written to SQLite before any delivery is attempted, keyed
by a unique dedupe key (rule : episode : channel). A dispatcher thread delivers
due items per channel; failures are retried with bounded exponential backoff
(2 s, 4 s, 8 s ... capped at 5 min) up to ``max_retries``. Statuses:

    pending    waiting for (re)delivery          delivered  confirmed by the channel
    failed     gave up after max retries         suppressed never sent (policy decided not to)
    expired    no longer relevant (too old, or the situation changed: e.g. the
               "missing" alert of an object that has since reappeared)

Nothing is silently replayed: before each attempt the item is re-checked for
age and relevance. Discord being offline simply leaves items pending.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Protocol

from ..config import redact
from ..core import clock
from ..memory.store import MemoryStore

log = logging.getLogger("echo.outbox")

BACKOFF_BASE_S = 2.0
BACKOFF_MAX_S = 300.0


class DeliveryError(Exception):
    def __init__(self, message: str, retryable: bool = True, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after


class Channel(Protocol):
    name: str

    def available(self) -> tuple[bool, str]: ...
    def deliver(self, item: dict) -> dict | None: ...


def backoff(attempts: int) -> float:
    return min(BACKOFF_MAX_S, BACKOFF_BASE_S * (2 ** max(0, attempts - 1)))


class Outbox:
    def __init__(self, store: MemoryStore, max_retries: int = 8, max_age_s: float = 3600.0,
                 is_stale: Callable[[dict], str | None] | None = None, on_change=None) -> None:
        self.store = store
        self.channels: dict[str, Channel] = {}
        self.max_retries = max_retries
        self.max_age_s = max_age_s
        self.is_stale = is_stale or (lambda item: None)
        self.on_change = on_change or (lambda item: None)
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def register(self, channel: Channel) -> None:
        self.channels[channel.name] = channel

    # ------------------------------------------------------------------ enqueue
    def enqueue(self, *, channel: str, dedupe_key: str, title: str, body: str, payload: dict | None = None,
                event_id=None, rule_id=None, object_id=None, episode=None, suppressed_reason: str | None = None) -> dict | None:
        item = self.store.enqueue_notification(
            channel=channel, dedupe_key=dedupe_key, title=title, body=body, payload=payload, event_id=event_id, rule_id=rule_id,
            object_id=object_id, episode=episode, expires_at=clock.now() + self.max_age_s,
            status="suppressed" if suppressed_reason else "pending", status_reason=suppressed_reason)
        if item is None:
            log.info("duplicate notification ignored: %s", dedupe_key)
            return None
        self.on_change(item)
        self._wake.set()
        return item

    # ------------------------------------------------------------------ dispatch
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="outbox", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=3)

    def kick(self) -> None:
        self._wake.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.dispatch_once()
            except Exception:
                log.exception("outbox dispatch failed")
            self._wake.wait(1.0)
            self._wake.clear()

    def dispatch_once(self, now: float | None = None) -> list[dict]:
        now = clock.now() if now is None else now
        results = []
        for name, ch in self.channels.items():
            for item in self.store.due_notifications(name, now):
                results.append(self._attempt(ch, item, now))
        return results

    def _attempt(self, ch: Channel, item: dict, now: float) -> dict:
        nid = item["id"]
        if item.get("expires_at") and now >= item["expires_at"]:
            return self._set(nid, status="expired", status_reason="older than the maximum alert age; not replayed")
        stale = self.is_stale(item)
        if stale:
            return self._set(nid, status="expired", status_reason=stale)
        ok, why = ch.available()
        if not ok:
            # not an attempt: the channel is offline (no internet / bot not connected). Re-check shortly.
            self.store.update_notification(nid, next_attempt_at=now + 5.0, last_error=redact(why)[:300])
            return {"id": nid, "status": "pending", "reason": why}
        attempts = item["attempts"] + 1
        try:
            t0 = time.perf_counter()
            receipt = ch.deliver(item) or {}
            ms = round((time.perf_counter() - t0) * 1000, 1)
            payload = dict(item.get("payload") or {})
            payload["receipt"] = {**receipt, "delivery_ms": ms, "latency_from_creation_s": round(now - item["created_at"], 2)}
            return self._set(nid, status="delivered", attempts=attempts, delivered_at=clock.now(), last_error=None, payload=payload)
        except DeliveryError as exc:
            if not exc.retryable or attempts >= self.max_retries:
                return self._set(nid, status="failed", attempts=attempts, last_error=str(exc),
                                 status_reason="not retryable" if not exc.retryable else f"gave up after {attempts} attempts")
            wait = max(backoff(attempts), exc.retry_after or 0)
            return self._set(nid, attempts=attempts, last_error=str(exc), next_attempt_at=now + wait)
        except Exception as exc:  # unexpected: treat as retryable
            log.error("delivery via %s failed: %s", ch.name, type(exc).__name__)     # type only: a message could carry a URL
            err = f"{type(exc).__name__}: {redact(exc)}"
            if attempts >= self.max_retries:
                return self._set(nid, status="failed", attempts=attempts, last_error=err, status_reason=f"gave up after {attempts} attempts")
            return self._set(nid, attempts=attempts, last_error=err, next_attempt_at=now + backoff(attempts))

    def _set(self, nid: int, **fields) -> dict:
        for k in ("last_error", "status_reason"):              # errors are stored and shown: never with a secret in them
            if fields.get(k):
                fields[k] = redact(fields[k])[:300]
        self.store.update_notification(nid, **fields)
        item = self.store.get_notification(nid)
        self.on_change(item)
        return {"id": nid, "status": item["status"], "attempts": item["attempts"], "reason": item.get("status_reason") or item.get("last_error")}
