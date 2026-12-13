"""Time handling. Stored times are UTC (ISO 8601 with offset + epoch seconds);
display times are converted to the configured zone (Asia/Kolkata by default)."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from .. import config

_TZ = ZoneInfo(config.DISPLAY_TZ)


def now() -> float:
    """Wall-clock epoch seconds (UTC). Use for anything stored or displayed."""
    return time.time()


def monotonic() -> float:
    return time.monotonic()


def iso(ts: float | None) -> str | None:
    """Unambiguous storage form, e.g. 2026-12-12T13:45:01.123+00:00."""
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="milliseconds")


def local(ts: float | None, fmt: str = "%d %b %Y, %H:%M:%S") -> str | None:
    """Human display in the configured zone, e.g. 12 Dec 2026, 19:15:01 IST."""
    if ts is None:
        return None
    dt = datetime.fromtimestamp(ts, _TZ)
    return dt.strftime(fmt) + " " + (dt.tzname() or "")


def clock_12h(ts: float | None) -> str | None:
    """'8:35 PM' in the configured zone: the form the speech normalizer turns into 'eight thirty-five PM'."""
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, _TZ).strftime("%I:%M %p").lstrip("0")


def local_short(ts: float | None) -> str | None:
    return local(ts, "%H:%M:%S")


def ago(ts: float | None, ref: float | None = None) -> str | None:
    """Compact relative age: 12 s / 4 min / 2 h / 3 d."""
    if ts is None:
        return None
    s = max(0.0, (ref if ref is not None else now()) - ts)
    if s < 60:
        return f"{int(s)} s"
    if s < 3600:
        return f"{int(s // 60)} min"
    if s < 86400:
        return f"{s / 3600:.1f} h".replace(".0 h", " h")
    return f"{int(s // 86400)} d"


def start_of_local_day(ref: float | None = None) -> float:
    dt = datetime.fromtimestamp(ref if ref is not None else now(), _TZ)
    return dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def stamp(ts: float | None) -> dict | None:
    """Everything a client needs about one instant."""
    if ts is None:
        return None
    return {"epoch": round(ts, 3), "iso": iso(ts), "local": local(ts), "ago": ago(ts)}
