from __future__ import annotations

import csv
import io
import json
import logging
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

try:
    import yfinance as yf  # type: ignore
except Exception:  # pragma: no cover
    yf = None


@dataclass(frozen=True)
class FOFetchConfig:
    """
    Configuration for fetching and caching the NSE F&O equity universe.
    """

    nse_home_url: str = "https://www.nseindia.com/"
    primary_api_url: str = "https://www.nseindia.com/api/derivatives/equity-stock"
    fallback_csv_url: str = "https://www.nseindia.com/content/fo/fo_mktlots.csv"

    timeout_seconds: float = 8.0
    max_retries: int = 3
    retry_base_delay_seconds: float = 1.0

    cache_refresh_seconds: int = 86400  # once per day
    cache_json_path: Path = Path("data") / "fo_symbols_cache.json"
    output_csv_path: Path = Path("data") / "fo_symbols.csv"


def _utc_now_ts() -> float:
    return time.time()


def _default_headers(referer: str) -> dict[str, str]:
    # Keep headers realistic; NSE blocks generic requests.
    return {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json,text/plain,*/*",
        "Accept-Language": "en-US,en;q=0.9",
        "Connection": "keep-alive",
        "DNT": "1",
        "Referer": referer,
        "Origin": referer.rstrip("/"),
    }


def _project_root() -> Path:
    # This file lives at project root.
    return Path(__file__).resolve().parent


def _abs_path(p: Path) -> Path:
    return (_project_root() / p).resolve()


def _read_cache(path: Path) -> dict[str, Any] | None:
    try:
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        logging.warning(f"[fo] cache read failed: {e}")
        return None


def _write_cache(path: Path, payload: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    except Exception as e:
        logging.warning(f"[fo] cache write failed: {e}")


def _write_symbols_csv(path: Path, symbols: list[str]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["symbol"])
            for s in symbols:
                w.writerow([s])
    except Exception as e:
        logging.warning(f"[fo] csv write failed: {e}")


def _clean_symbols(values: list[Any]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for v in values:
        s = str(v).strip().upper()
        if not s or s == "NAN":
            continue
        if s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _new_session(cfg: FOFetchConfig) -> requests.Session:
    s = requests.Session()
    s.headers.update(_default_headers(cfg.nse_home_url))
    return s


def _prime_nse_cookies(sess: requests.Session, cfg: FOFetchConfig) -> None:
    # NSE often requires a homepage visit to set cookies/WAF tokens.
    try:
        sess.get(cfg.nse_home_url, timeout=cfg.timeout_seconds)
    except Exception as e:
        logging.info(f"[fo] NSE cookie prime failed (continuing): {e}")


def _fetch_primary_api(sess: requests.Session, cfg: FOFetchConfig) -> list[str]:
    r = sess.get(cfg.primary_api_url, timeout=cfg.timeout_seconds)
    # NSE/WAF may respond with 404/401/403 for blocked requests.
    if r.status_code in (401, 403, 404):
        raise RuntimeError(f"blocked_http_{r.status_code}")
    r.raise_for_status()
    js = r.json()
    if not isinstance(js, dict):
        raise RuntimeError("invalid_json_shape")
    data = js.get("data")
    if not isinstance(data, list):
        raise RuntimeError("missing_data_list")
    syms: list[Any] = []
    for row in data:
        if isinstance(row, dict):
            # Observed keys: "symbol"
            for k in ("symbol", "SYMBOL", "underlying"):
                if k in row and row.get(k):
                    syms.append(row.get(k))
                    break
    out = _clean_symbols(syms)
    if not out:
        raise RuntimeError("empty_api_symbols")
    return out


def _fetch_fallback_csv(sess: requests.Session, cfg: FOFetchConfig) -> list[str]:
    # CSV is typically like: SYMBOL,Underlying,Market Lot, ...
    r = sess.get(cfg.fallback_csv_url, timeout=cfg.timeout_seconds)
    if r.status_code in (401, 403, 404):
        raise RuntimeError(f"blocked_http_{r.status_code}")
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    if df is None or df.empty:
        return []
    col = None
    for c in ("SYMBOL", "Symbol", "symbol", "UNDERLYING", "Underlying", "underlying"):
        if c in df.columns:
            col = c
            break
    if not col:
        return []
    return _clean_symbols(df[col].dropna().astype(str).tolist())


def _fetch_symbols_from_nse(cfg: FOFetchConfig) -> tuple[list[str], dict[str, Any]]:
    sess = _new_session(cfg)
    _prime_nse_cookies(sess, cfg)

    last_err: str | None = None
    for attempt in range(1, int(cfg.max_retries) + 1):
        try:
            syms = _fetch_primary_api(sess, cfg)
            return syms, {"source": "nse_api", "attempt": attempt}
        except Exception as e:
            last_err = f"{type(e).__name__}:{e}"
            # Refresh cookies once on likely block.
            if "blocked_http_" in str(e).lower():
                _prime_nse_cookies(sess, cfg)
            # Backoff with jitter; NSE may temporarily block.
            if attempt < int(cfg.max_retries):
                delay = float(cfg.retry_base_delay_seconds) * (2 ** (attempt - 1))
                delay += random.uniform(0.0, 0.35)
                time.sleep(delay)
            continue

    logging.warning(f"[fo] primary API failed ({last_err}); trying fallback CSV")
    try:
        syms = _fetch_fallback_csv(sess, cfg)
        if syms:
            return syms, {"source": "nse_csv", "error": last_err}
    except Exception as e:
        logging.warning(f"[fo] fallback CSV failed: {e}")

    return [], {"source": "none", "error": last_err}


def get_fo_symbols(*, cfg: FOFetchConfig | None = None, force_refresh: bool = False) -> list[str]:
    """
    Returns cleaned list of NSE F&O equity symbols (e.g., RELIANCE, INFY).

    Reliability:
      - Uses NSE API with a realistic requests.Session + cookie priming
      - Falls back to NSE FO market lots CSV if API is blocked/unavailable
      - Caches results locally to avoid repeated NSE calls (daily refresh by default)
      - Never raises (returns [] on total failure)
    """
    cfg = cfg or FOFetchConfig()
    cache_path = _abs_path(cfg.cache_json_path)
    csv_path = _abs_path(cfg.output_csv_path)

    if not force_refresh:
        cached = _read_cache(cache_path)
        if isinstance(cached, dict):
            fetched_at = cached.get("fetched_at_ts")
            symbols = cached.get("symbols")
            if isinstance(fetched_at, (int, float)) and isinstance(symbols, list):
                age = _utc_now_ts() - float(fetched_at)
                if age < float(cfg.cache_refresh_seconds):
                    return _clean_symbols(symbols)

    try:
        symbols, meta = _fetch_symbols_from_nse(cfg)
        symbols = _clean_symbols(symbols)
        if not symbols:
            return []

        payload = {
            "symbols": symbols,
            "fetched_at_ts": _utc_now_ts(),
            "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "meta": meta,
        }
        _write_cache(cache_path, payload)
        _write_symbols_csv(csv_path, symbols)
        return symbols
    except Exception as e:
        logging.error(f"[fo] get_fo_symbols failed: {e}")
        return []


def to_yahoo_symbols(symbols: list[str]) -> list[str]:
    """
    Convert NSE symbols to Yahoo format (e.g., RELIANCE -> RELIANCE.NS).
    """
    out: list[str] = []
    for s in symbols or []:
        sym = (s or "").strip().upper()
        if not sym:
            continue
        if sym.startswith("^") or "." in sym:
            out.append(sym)
        else:
            out.append(f"{sym}.NS")
    return out


def validate_symbols(symbols: list[str]) -> list[str]:
    """
    Return only symbols that exist on Yahoo Finance.

    Notes:
      - Best-effort and network-dependent; failures are skipped gracefully.
      - If yfinance is not installed, returns the input (cleaned) list.
    """
    cleaned = _clean_symbols(symbols or [])
    if yf is None:
        return cleaned

    ok: list[str] = []
    for s in cleaned:
        try:
            t = yf.Ticker(to_yahoo_symbols([s])[0])
            # Fast path: fast_info exists and has a last_price in many cases.
            fi = getattr(t, "fast_info", None)
            if isinstance(fi, dict) and (fi.get("last_price") is not None or fi.get("lastPrice") is not None):
                ok.append(s)
                continue

            # Fallback: small history request
            df = t.history(period="5d", interval="1d")
            if df is not None and not df.empty:
                ok.append(s)
        except Exception:
            continue
    return ok

