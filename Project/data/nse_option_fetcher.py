from __future__ import annotations

import random
import threading
import time
from typing import Any

import requests

_HOME_URL = "https://www.nseindia.com"
_IDX_URL = "https://www.nseindia.com/api/option-chain-indices"
_EQ_URL = "https://www.nseindia.com/api/option-chain-equities"

INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"}

_SESSION: requests.Session | None = None
_SESSION_LOCK = threading.RLock()

_CACHE_TTL_SECONDS = 30.0
_CHAIN_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_LOCK = threading.RLock()


def _headers() -> dict[str, str]:
    return {
        "User-Agent": "Mozilla/5.0",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "Accept": "application/json,text/plain,*/*",
        "Referer": "https://www.nseindia.com/option-chain",
    }


def _get_session() -> requests.Session:
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is not None:
            return _SESSION
        s = requests.Session()
        s.headers.update(_headers())
        s.get(_HOME_URL, headers=_headers(), timeout=10)
        _SESSION = s
        return s


def _reset_session() -> None:
    global _SESSION
    with _SESSION_LOCK:
        _SESSION = None


def _norm_symbol(symbol: str) -> str:
    return str(symbol or "").strip().upper()


def _cache_get(symbol: str) -> dict[str, Any] | None:
    with _CACHE_LOCK:
        item = _CHAIN_CACHE.get(symbol)
        if not item:
            return None
        ts, payload = item
        if (time.time() - float(ts)) > _CACHE_TTL_SECONDS:
            return None
        return payload


def _cache_set(symbol: str, payload: dict[str, Any]) -> None:
    with _CACHE_LOCK:
        _CHAIN_CACHE[symbol] = (time.time(), payload)


def _fetch_chain(symbol: str, retries: int = 3, timeout: float = 10.0) -> dict[str, Any] | None:
    sym = _norm_symbol(symbol)
    if not sym:
        return None

    cached = _cache_get(sym)
    if cached is not None:
        return cached

    url = _IDX_URL if sym in INDEX_SYMBOLS else _EQ_URL
    for attempt in range(1, retries + 1):
        try:
            s = _get_session()
            r = s.get(url, params={"symbol": sym}, headers=_headers(), timeout=timeout)
            if r.status_code in (401, 403):
                _reset_session()
                raise RuntimeError(f"blocked_http_{r.status_code}")
            r.raise_for_status()
            payload = r.json()
            if not isinstance(payload, dict):
                raise RuntimeError("invalid_nse_payload")
            _cache_set(sym, payload)
            return payload
        except Exception as e:
            print(f"[NSE] fetch failed symbol={sym} attempt={attempt} err={e}")
            if attempt < retries:
                time.sleep((2 ** (attempt - 1)) + random.uniform(0.0, 0.3))
    return None


def fetch_nse_option_data(symbol: str, strike_price: int | float, signal: str) -> dict[str, Any] | None:
    sym = _norm_symbol(symbol)
    side = str(signal or "").strip().upper()
    option_key = "CE" if side == "CALL" else "PE" if side == "PUT" else None
    if option_key is None:
        return None
    try:
        strike_f = float(strike_price)
    except Exception:
        return None

    chain = _fetch_chain(sym)
    if not chain:
        return None

    records = chain.get("records") or {}
    filtered = chain.get("filtered") or {}
    rows_filtered = filtered.get("data") or []
    rows_records = records.get("data") or []
    rows = rows_filtered if isinstance(rows_filtered, list) and rows_filtered else rows_records
    expiries = filtered.get("expiryDates") or records.get("expiryDates") or []
    if not isinstance(rows, list) or not rows:
        return None

    weekly_expiry = expiries[0] if expiries else None
    monthly_expiry = expiries[-1] if expiries else None

    best_row: dict[str, Any] | None = None
    best_parent: dict[str, Any] | None = None
    best_dist: float | None = None
    best_strike: float | None = None
    for row in rows:
        if not isinstance(row, dict):
            continue
        sp = row.get("strikePrice")
        leg = row.get(option_key)
        if sp is None or not isinstance(leg, dict):
            continue
        try:
            s = float(sp)
        except Exception:
            continue
        dist = abs(s - strike_f)
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_row = leg
            best_parent = row
            best_strike = s

    if best_strike is None:
        return None

    premium_f = None
    iv = None
    oi = None
    vol = None
    lot = None
    if isinstance(best_row, dict):
        premium = best_row.get("lastPrice")
        if premium is None:
            premium = best_row.get("ltp")
        try:
            premium_f = float(premium) if premium is not None else None
        except Exception:
            premium_f = None

        iv = best_row.get("impliedVolatility")
        oi = best_row.get("openInterest")
        vol = best_row.get("totalTradedVolume")
        lot = best_row.get("lotSize")
        if lot is None:
            lot = best_row.get("marketLot")
        if vol is None:
            vol = best_row.get("volume")

    def _to_float(v: Any) -> float | None:
        try:
            return float(v) if v is not None else None
        except Exception:
            return None

    def _to_int(v: Any) -> int | None:
        try:
            return int(float(v)) if v is not None else None
        except Exception:
            return None

    out: dict[str, Any] = {
        "option_type": option_key,
        "strike_price": float(best_strike),
        "premium": premium_f,
        "iv": _to_float(iv),
        "oi": _to_int(oi),
        "option_volume": _to_int(vol),
        "lot_size": _to_int(lot),
        "expiry": (best_row.get("expiryDate") if isinstance(best_row, dict) else None)
        or (best_parent.get("expiryDate") if isinstance(best_parent, dict) else None)
        or weekly_expiry,
        "weekly_expiry": weekly_expiry,
        "monthly_expiry": monthly_expiry,
    }
    print(
        f"[NSE] {sym} signal={side} atm={strike_f} matched={best_strike} "
        f"premium={out.get('premium')} iv={out.get('iv')} oi={out.get('oi')}"
    )
    return out
