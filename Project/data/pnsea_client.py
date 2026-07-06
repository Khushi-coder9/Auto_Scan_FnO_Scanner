"""
pnsea client for live/real-time data fetching with retry logic and error handling.
Handles stock prices, index spot prices, F&O data, and option chains.
"""

import logging
import time
from typing import Any, Optional, Dict, List
from functools import wraps

# Fallback data source (only used when pnsea cannot provide required data)
import pandas as pd
import yfinance as yf

# Import pnsea library
try:
    import pnsea
except ImportError as e:
    logging.error(f"pnsea library not available: {e}")
    pnsea = None


def safe_pnsea_call(func, retries: int = 3, delay: float = 1.0, *args, **kwargs):
    """
    Safe wrapper for pnsea API calls with retry logic.
    
    Args:
        func: pnsea function to call
        retries: Number of retry attempts
        delay: Delay between retries
        *args: Arguments to pass to function
        **kwargs: Keyword arguments to pass to function
    
    Returns:
        Function result or None if all retries fail
    """
    if pnsea is None:
        logging.error("pnsea library not available")
        return None
    
    last_exception = None
    
    for attempt in range(retries):
        try:
            if attempt > 0:
                logging.info(f"pnsea retry {attempt + 1}/{retries}")
                time.sleep(delay * (attempt + 1))  # Exponential backoff
            
            result = func(*args, **kwargs)
            return result
            
        except Exception as e:
            last_exception = e
            error_msg = str(e).lower()
            
            # Log specific error types
            if "timeout" in error_msg:
                logging.warning(f"pnsea timeout (attempt {attempt + 1}/{retries}): {e}")
            elif "connection" in error_msg:
                logging.warning(f"pnsea connection error (attempt {attempt + 1}/{retries}): {e}")
            elif "rate" in error_msg or "limit" in error_msg:
                logging.warning(f"pnsea rate limit (attempt {attempt + 1}/{retries}): {e}")
                time.sleep(delay * 2)  # Longer delay for rate limits
            else:
                logging.warning(f"pnsea error (attempt {attempt + 1}/{retries}): {e}")
    
    logging.error(f"All {retries} pnsea attempts failed. Last error: {last_exception}")
    return None


def _first_callable_attr(obj: Any, names: list[str]) -> Any | None:
    for name in names:
        fn = getattr(obj, name, None)
        if callable(fn):
            return fn
    return None


def _yahoo_symbol_for_nse(symbol: str) -> str:
    s = (symbol or "").strip().upper()
    if not s:
        return s
    if "." in s or s.startswith("^"):
        return s
    return f"{s}.NS"


def _yahoo_live_data(symbol: str) -> Optional[Dict[str, Any]]:
    try:
        ysym = _yahoo_symbol_for_nse(symbol)
        # Mandatory fallback method: yf.Ticker(...).history(...)
        df = yf.Ticker(ysym).history(period="1d", interval="1m")
        if df is None or df.empty:
            return None
        last = df.iloc[-1]
        price = float(last["Close"])
        volume = None
        if "Volume" in df.columns and pd.notna(last.get("Volume")):
            try:
                volume = int(float(last["Volume"]))
            except Exception:
                volume = None
        logging.info("Using Yahoo fallback")
        return {"price": price, "volume": volume}
    except Exception as e:
        logging.warning(f"[live] {symbol}: Yahoo fallback failed: {e}")
        return None


def _pnsea_get_quote(symbol: str) -> Any | None:
    """
    Call an existing pnsea quote method (no assumptions).
    Returns raw pnsea response or None.
    """
    if pnsea is None:
        return None

    fn = _first_callable_attr(
        pnsea,
        [
            "get_quote",
            "getQuote",
            "quote",
            "get_stock_quote",
            "stock_quote",
            "getStockQuote",
        ],
    )
    if fn is None:
        return None

    try:
        return fn(symbol)
    except TypeError:
        try:
            return fn(symbol=symbol)
        except Exception:
            return None
    except Exception:
        return None


def get_live_stock_price(symbol: str) -> Optional[float]:
    """
    Get live stock price from pnsea.
    
    Args:
        symbol: Stock symbol (e.g., 'RELIANCE')
    
    Returns:
        Current price or None if failed
    """
    if pnsea is None:
        return None
    
    def _fetch_price():
        q = _pnsea_get_quote(symbol)
        if not isinstance(q, dict):
            return None
        px = q.get("lastPrice") or q.get("price") or q.get("ltp") or q.get("LTP") or q.get("Close")
        if px is None:
            return None
        try:
            return float(px)
        except Exception:
            return None
    
    return safe_pnsea_call(_fetch_price, retries=3, delay=1.0)


def get_live_data(symbol: str) -> Optional[Dict[str, Any]]:
    """
    Get live price + volume using pnsea.

    Returns:
        {"price": float, "volume": int | None}

    Stability:
        Returns None on any failure.
    """
    def _fetch_live():
        q = _pnsea_get_quote(symbol)
        if not isinstance(q, dict):
            return None

        px = q.get("lastPrice") or q.get("price") or q.get("ltp") or q.get("LTP")
        if px is None:
            return None
        try:
            price = float(px)
        except Exception:
            return None

        vol = q.get("totalTradedVolume") or q.get("volume") or q.get("Volume") or q.get("qty")
        volume: int | None = None
        if vol is not None:
            try:
                volume = int(float(vol))
            except Exception:
                volume = None

        logging.info("Using pnsea")
        return {"price": price, "volume": volume}

    out = safe_pnsea_call(_fetch_live, retries=3, delay=1.0)
    if out is not None:
        return out
    return _yahoo_live_data(symbol)


def get_live_ohlc(symbol: str, *, interval: str = "5m", lookback: int = 200) -> Optional[Any]:
    """
    Best-effort OHLC fetch from pnsea for indicator calculation.

    Returns:
        DataFrame-like object when available, else None.
    """
    if pnsea is None:
        try:
            ysym = _yahoo_symbol_for_nse(symbol)
            df = yf.Ticker(ysym).history(period="60d", interval=interval)
            if df is None or df.empty:
                return None
            logging.info(f"[ohlc] {symbol}: using Yahoo fallback (pnsea missing)")
            return df
        except Exception:
            return None

    def _fetch_ohlc():
        try:
            for attr, kwargs in (
                ("ohlc", {"symbol": symbol, "interval": interval, "lookback": lookback}),
                ("candles", {"symbol": symbol, "interval": interval, "lookback": lookback}),
                ("history", {"symbol": symbol, "interval": interval, "lookback": lookback}),
                ("get_ohlc", {"symbol": symbol, "interval": interval, "lookback": lookback}),
            ):
                fn = getattr(pnsea, attr, None)
                if callable(fn):
                    out = fn(**kwargs)
                    if out is not None:
                        logging.info(f"[ohlc] {symbol}: using pnsea ({attr})")
                        return out
            return None
        except Exception as e:
            logging.error(f"pnsea OHLC failed for {symbol}: {e}")
            return None

    out = safe_pnsea_call(_fetch_ohlc, retries=2, delay=0.5)
    if out is not None:
        return out
    try:
        ysym = _yahoo_symbol_for_nse(symbol)
        df = yf.Ticker(ysym).history(period="60d", interval=interval)
        if df is None or df.empty:
            return None
        logging.info(f"[ohlc] {symbol}: using Yahoo fallback (pnsea failed)")
        return df
    except Exception:
        return None

def get_live_index_price(symbol: str) -> Optional[float]:
    """
    Get live index price from pnsea.
    
    Args:
        symbol: Index symbol (e.g., 'NIFTY')
    
    Returns:
        Current index price or None if failed
    """
    if pnsea is None:
        return None
    
    def _fetch_index_price():
        if pnsea is None:
            return None

        fn = _first_callable_attr(
            pnsea,
            [
                "get_index_quote",
                "index_quote",
                "getIndexQuote",
                "get_quote",
                "getQuote",
            ],
        )
        if fn is None:
            return None

        try:
            q = fn(symbol)
        except TypeError:
            try:
                q = fn(symbol=symbol)
            except Exception:
                return None
        except Exception:
            return None

        if not isinstance(q, dict):
            return None
        px = q.get("lastPrice") or q.get("price") or q.get("ltp") or q.get("LTP") or q.get("Close")
        if px is None:
            return None
        try:
            return float(px)
        except Exception:
            return None
    
    return safe_pnsea_call(_fetch_index_price, retries=3, delay=1.0)


def throttle_pnsea_calls(delay: float = 0.5):
    """
    Decorator to add throttling to pnsea calls.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            time.sleep(delay)
            return func(*args, **kwargs)
        return wrapper
    return decorator


class PnseaFailureHandler:
    """Context manager for handling pnsea failures gracefully."""
    
    def __init__(self, symbol: str, operation: str):
        self.symbol = symbol
        self.operation = operation
        self.result = None
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            logging.error(f"pnsea {self.operation} failed for {self.symbol}: {exc_val}")
            self.result = None
        return True  # Suppress exceptions


def log_pnsea_failure(symbol: str, operation: str, error: Exception):
    """Log pnsea failure with consistent format."""
    error_type = type(error).__name__
    error_msg = str(error)
    
    logging.error(f"pnsea {operation} failure for {symbol}: {error_type} - {error_msg}")
    
    # Additional context for common errors
    if "timeout" in error_msg.lower():
        logging.warning(f"Timeout detected for {symbol} during {operation}")
    elif "connection" in error_msg.lower():
        logging.warning(f"Connection issue for {symbol} during {operation}")
    elif "rate" in error_msg.lower() or "limit" in error_msg.lower():
        logging.warning(f"Rate limit hit for {symbol} during {operation}")


# Check pnsea availability
def is_pnsea_available() -> bool:
    """Check if pnsea library is available and functional."""
    if pnsea is None:
        return False
    
    try:
        fn = _first_callable_attr(pnsea, ["get_quote", "getQuote", "quote", "get_index_quote", "index_quote"])
        return callable(fn)
    except Exception as e:
        logging.warning(f"pnsea availability test failed: {e}")
        return False
