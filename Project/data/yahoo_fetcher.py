from __future__ import annotations

import logging
import time
from typing import Any

import pandas as pd
import yfinance as yf

_HISTORICAL_52W_CACHE_TTL_SECONDS = 3600.0
_historical_52w_cache: dict[str, tuple[float, dict[str, float]]] = {}


_REVERSE_INDEX_MAP = {
    "NIFTY 50": "^NSEI",
    "NIFTY BANK": "^NSEBANK",
    "NIFTY FIN SERVICE": "NIFTY_FIN_SERVICE.NS",
    "NIFTY MID SELECT": "NIFTY_MIDCAP_SELECT.NS",
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
    "MIDCPNIFTY": "NIFTY_MIDCAP_SELECT.NS",
}

def _yahoo_symbol(symbol: str) -> str:
    s = (symbol or "").strip().upper()
    if not s:
        return s
        
    if s in _REVERSE_INDEX_MAP:
        return _REVERSE_INDEX_MAP[s]
        
    if "." in s or s.startswith("^"):
        return s
    return f"{s}.NS"


def yahoo_fallback(symbol: str) -> dict[str, Any] | None:
    """
    Yahoo fallback:
      - last price from 1m bars
      - last volume from 1m bars
    Returns None if unavailable.
    """
    sym = (symbol or "").strip().upper()
    if not sym:
        return None

    try:
        t = yf.Ticker(_yahoo_symbol(sym))
        df = t.history(period="1d", interval="1m")
        if df is None or df.empty:
            return None
        last = df.iloc[-1]
        price = float(last["Close"])
        vol = None
        if "Volume" in df.columns:
            try:
                vol = int(float(last["Volume"]))
            except Exception:
                vol = None
        return {"price": price, "volume": vol}
    except Exception as e:
        logging.warning(f"[Yahoo] fallback failed for {sym}: {e}")
        return None


def fetch_recent_daily_ohlc(symbol: str, *, period: str = "7d") -> pd.DataFrame | None:
    """
    Fetch recent daily OHLC directly from Yahoo Finance.
    Returns a normalized DataFrame with Open/Close columns.
    """
    sym = (symbol or "").strip().upper()
    if not sym:
        return None
    try:
        df = yf.download(_yahoo_symbol(sym), period=period, interval="1d", progress=False, auto_adjust=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            try:
                df = df.xs(_yahoo_symbol(sym), axis=1, level=-1, drop_level=True)
            except Exception:
                try:
                    df = df.droplevel(-1, axis=1)
                except Exception:
                    pass
        if "Open" not in df.columns or "Close" not in df.columns:
            return None
        out = pd.DataFrame()
        out["Open"] = pd.to_numeric(df["Open"], errors="coerce")
        out["Close"] = pd.to_numeric(df["Close"], errors="coerce")
        out = out.dropna(subset=["Open", "Close"])
        if out.empty:
            return None
        return out
    except Exception as e:
        logging.warning(f"[Yahoo] daily OHLC failed for {sym}: {e}")
        return None


def fetch_52_week_levels(symbol: str) -> dict[str, float] | None:
    """
    Fetch 52-week high/low from Yahoo with 1-hour cache.
    Returns {"high_52": float, "low_52": float} or None.
    """
    sym = (symbol or "").strip().upper()
    if not sym:
        return None
    now = time.time()
    cached = _historical_52w_cache.get(sym)
    if cached and (now - float(cached[0])) <= _HISTORICAL_52W_CACHE_TTL_SECONDS:
        return dict(cached[1])

    try:
        ticker = yf.Ticker(_yahoo_symbol(sym))
        hist = ticker.history(period="1y")
        if hist is None or hist.empty or "High" not in hist.columns or "Low" not in hist.columns:
            return None
        high_52 = pd.to_numeric(hist["High"], errors="coerce").max()
        low_52 = pd.to_numeric(hist["Low"], errors="coerce").min()
        if pd.isna(high_52) or pd.isna(low_52):
            return None
        payload = {"high_52": float(high_52), "low_52": float(low_52)}
        _historical_52w_cache[sym] = (now, payload)
        return dict(payload)
    except Exception as e:
        logging.warning(f"[Yahoo] 52-week fetch failed for {sym}: {e}")
        return None

