"""
Thread-safe log of last successful Yahoo Finance vs NSE data fetches.

- Internally keeps UTC timestamps as ISO 8601 strings (…Z).
- Formatting for humans uses IST (_display).
- Optional deque history for debugging (bounded length).
"""

from __future__ import annotations

import threading
from collections import deque
from datetime import datetime, timezone
from typing import Any

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover — Python < 3.9 not expected here
    ZoneInfo = None  # type: ignore[misc, assignment]

_LOCK = threading.RLock()

_IST_ID = "Asia/Kolkata"
_IST_TZ_AVAILABLE = False
try:
    _IST = ZoneInfo(_IST_ID) if ZoneInfo is not None else timezone.utc
    _IST_TZ_AVAILABLE = ZoneInfo is not None
except Exception:
    # Some Python installs ship without the bundled tzdata; fall back to UTC.
    _IST = timezone.utc
    _IST_TZ_AVAILABLE = False

_MAX_HISTORY_DEFAULT = 128
_history_max: int = _MAX_HISTORY_DEFAULT
_history: deque[dict[str, Any]] = deque(maxlen=_MAX_HISTORY_DEFAULT)

_last_yahoo_utc_iso: str | None = None
_last_nse_utc_iso: str | None = None


def _utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _normalize_source(source: str) -> str | None:
    s = source.strip().lower()
    if s in ("yahoo", "yfinance", "yf"):
        return "yahoo"
    if s in ("nse",):
        return "nse"
    return None


def utc_iso_to_ist_display(iso_utc: str | None) -> str:
    """Readable IST string from stored UTC ISO, or placeholder."""
    if not iso_utc:
        return "Not scanned yet"
    s = iso_utc.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return "Not scanned yet"
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    if _IST_TZ_AVAILABLE:
        return dt.astimezone(_IST).strftime("%Y-%m-%d %H:%M:%S IST")
    return dt.strftime("%Y-%m-%d %H:%M:%S UTC")


def record_yahoo_scan(hint: str | None = None) -> str:
    """
    Record a successful Yahoo Finance data fetch instant (UTC ISO).
    Returns the stored ISO timestamp.
    """
    global _last_yahoo_utc_iso
    iso = _utc_now_iso()
    ev = {"utc_iso": iso, "source": "yahoo"}
    if hint:
        ev["hint"] = hint
    with _LOCK:
        _last_yahoo_utc_iso = iso
        _history.append(ev)
    return iso


def record_nse_scan(hint: str | None = None) -> str:
    """
    Record a successful NSE-related data fetch instant (UTC ISO).
    Returns the stored ISO timestamp.
    """
    global _last_nse_utc_iso
    iso = _utc_now_iso()
    ev = {"utc_iso": iso, "source": "nse"}
    if hint:
        ev["hint"] = hint
    with _LOCK:
        _last_nse_utc_iso = iso
        _history.append(ev)
    return iso


def get_last_scan_time(source: str) -> str:
    """
    Last scan wall display for Yahoo or NSE in IST form, or 'Not scanned yet' / Unknown source.

    Accepts aliases: 'yahoo', 'yfinance', 'yf' → Yahoo; 'nse' → NSE.
    """
    norm = _normalize_source(source)
    if norm is None:
        return f"Unknown source: {source!r}"
    with _LOCK:
        iso = _last_yahoo_utc_iso if norm == "yahoo" else _last_nse_utc_iso
    return utc_iso_to_ist_display(iso)


def get_last_scan_iso_utc(source: str) -> str | None:
    """Stored UTC ISO (…Z), or None if never recorded for that feed."""
    norm = _normalize_source(source)
    if norm is None:
        return None
    with _LOCK:
        return _last_yahoo_utc_iso if norm == "yahoo" else _last_nse_utc_iso


def configure_history(maxlen: int | None = None) -> None:
    """Optionally tighten/expand debug history deque (caller must idle scans)."""
    global _history_max, _history
    with _LOCK:
        if maxlen is None or maxlen <= 0:
            return
        _history_max = maxlen
        _history = deque(_history, maxlen=maxlen)


def get_scan_history(limit: int | None = 50) -> list[dict[str, Any]]:
    """Most recent recorded events newest-last (deque order); copies under lock."""
    with _LOCK:
        items = list(_history)
    if limit is not None:
        items = items[-limit:]
    return items


def snapshot(include_history: bool = True, history_limit: int = 40) -> dict[str, Any]:
    """Structured state for APIs / dashboards."""
    with _LOCK:
        y_iso, n_iso = _last_yahoo_utc_iso, _last_nse_utc_iso
    out: dict[str, Any] = {
        "yahoo": {
            "utc_iso": y_iso,
            "display": utc_iso_to_ist_display(y_iso),
        },
        "nse": {
            "utc_iso": n_iso,
            "display": utc_iso_to_ist_display(n_iso),
        },
    }
    if include_history:
        out["recent_fetch_events"] = get_scan_history(limit=history_limit)
    return out
