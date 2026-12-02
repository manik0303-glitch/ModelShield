"""
Timezone-aware UTC and local display timestamp utilities for the Semantic Security Firewall.

All persisted and exported JSON timestamps are stored as timezone-aware UTC ISO-8601
strings. UI display helpers convert UTC timestamps to the user's local timezone with
an explicit timezone label (e.g., IST).
"""

from __future__ import annotations

from datetime import datetime, timezone, tzinfo
from typing import Optional


def utc_now() -> datetime:
    """Returns the current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    """Returns the current timezone-aware UTC timestamp in ISO-8601 format."""
    return utc_now().isoformat()


def parse_utc_timestamp(ts: Optional[str]) -> datetime:
    """
    Parses an ISO-8601 timestamp string into a timezone-aware UTC datetime.
    Naive legacy timestamps are assumed to be UTC so naive and aware datetimes
    are never mixed.
    """
    if not ts or not str(ts).strip():
        return datetime.fromtimestamp(0, tz=timezone.utc)
    raw = str(ts).strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return datetime.fromtimestamp(0, tz=timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def get_local_timezone_label(local_tz: Optional[tzinfo] = None) -> str:
    """
    Returns a concise human-readable label for the local timezone (e.g. 'IST').
    """
    ref = datetime.now(timezone.utc).astimezone(local_tz)
    name = (ref.tzname() or "").strip()
    if name in ("India Standard Time", "IST"):
        return "IST"
    if name:
        # Abbreviate multi-word Windows timezone names if needed
        parts = name.split()
        if len(parts) > 1 and all(p[0].isalpha() for p in parts):
            abbr = "".join(p[0].upper() for p in parts)
            if len(abbr) >= 2:
                return abbr
        return name
    offset = ref.utcoffset()
    if offset is None:
        return "UTC"
    total_minutes = int(offset.total_seconds() // 60)
    sign = "+" if total_minutes >= 0 else "-"
    hours, mins = divmod(abs(total_minutes), 60)
    return f"UTC{sign}{hours:02d}:{mins:02d}"


def format_local_timestamp(ts: Optional[str], local_tz: Optional[tzinfo] = None) -> str:
    """
    Converts a UTC ISO timestamp string to the user's local timezone and formats
    it with an explicit timezone label, e.g. '2026-12-02 20:17:43 IST'.
    """
    if not ts or not str(ts).strip():
        return "—"
    utc_dt = parse_utc_timestamp(ts)
    local_dt = utc_dt.astimezone(local_tz)
    tz_label = get_local_timezone_label(local_tz or local_dt.tzinfo)
    return f"{local_dt.strftime('%Y-%m-%d %H:%M:%S')} {tz_label}"
