"""
nselib client for structured/static data fetching with caching and error handling.
Handles index lists, index constituents, F&O stock universe, and market-wide datasets.
"""

import time
import logging
from typing import Any, Optional, Dict, List
from functools import wraps

# Simple in-memory cache for nselib results (they don't change frequently)
_nselib_cache: Dict[str, Any] = {}
_cache_timestamps: Dict[str, float] = {}
CACHE_TTL = 1800  # 30 minutes cache for static data

# Dedicated cache for FO symbols list (very frequently used)
_FO_SYMBOLS_CACHE: list[str] | None = None
_FO_SYMBOLS_CACHE_TS: float | None = None

# Import nselib library
try:
    import nselib
except ImportError as e:
    logging.error(f"nselib library not available: {e}")
    nselib = None

try:
    from nselib import capital_market as nse_cm  # type: ignore
except Exception:
    nse_cm = None

try:
    from nselib import derivatives as nse_deriv  # type: ignore
except Exception:
    nse_deriv = None

try:
    from nselib import indices as nse_idx  # type: ignore
except Exception:
    nse_idx = None


def _first_callable_attr(obj: Any, names: list[str]) -> Any | None:
    for name in names:
        fn = getattr(obj, name, None)
        if callable(fn):
            return fn
    return None


def safe_nselib_call(func, retries: int = 2, delay: float = 0.5, *args, **kwargs):
    """
    Safe wrapper for nselib API calls with retry logic.
    
    Args:
        func: nselib function to call
        retries: Number of retry attempts
        delay: Delay between retries
        *args: Arguments to pass to function
        **kwargs: Keyword arguments to pass to function
    
    Returns:
        Function result or None if all retries fail
    """
    if nselib is None:
        logging.error("nselib library not available")
        return None
    
    # Generate cache key
    cache_key = f"{func.__name__}_{str(args)}_{str(kwargs)}"
    
    # Check cache first (nselib data is static, so longer cache is fine)
    if cache_key in _nselib_cache:
        cache_time = _cache_timestamps.get(cache_key, 0)
        if time.time() - cache_time < CACHE_TTL:
            logging.debug(f"nselib cache hit for {cache_key}")
            return _nselib_cache[cache_key]
        else:
            # Expired cache entry
            _nselib_cache.pop(cache_key, None)
            _cache_timestamps.pop(cache_key, None)
    
    last_exception = None
    
    for attempt in range(retries):
        try:
            if attempt > 0:
                logging.info(f"nselib retry {attempt + 1}/{retries} for {cache_key}")
                time.sleep(delay * (attempt + 1))  # Exponential backoff
            
            result = func(*args, **kwargs)
            
            # Cache successful result
            _nselib_cache[cache_key] = result
            _cache_timestamps[cache_key] = time.time()
            logging.debug(f"Cached nselib result for {cache_key}")
            
            return result
            
        except Exception as e:
            last_exception = e
            error_msg = str(e).lower()
            
            # Log specific error types
            if "timeout" in error_msg:
                logging.warning(f"nselib timeout for {cache_key} (attempt {attempt + 1}/{retries}): {e}")
            elif "connection" in error_msg:
                logging.warning(f"nselib connection error for {cache_key} (attempt {attempt + 1}/{retries}): {e}")
            elif "rate" in error_msg or "limit" in error_msg:
                logging.warning(f"nselib rate limit for {cache_key} (attempt {attempt + 1}/{retries}): {e}")
                time.sleep(delay * 2)  # Longer delay for rate limits
            else:
                logging.warning(f"nselib error for {cache_key} (attempt {attempt + 1}/{retries}): {e}")
    
    logging.error(f"All {retries} nselib attempts failed for {cache_key}. Last error: {last_exception}")
    return None


def get_indices_list() -> Optional[List[str]]:
    """
    Get list of indices from nselib.
    
    Returns:
        List of index symbols or None if failed
    """
    if nselib is None:
        return None
    
    def _fetch_indices():
        try:
            fn = None
            if nse_idx is not None:
                fn = _first_callable_attr(nse_idx, ["index_list", "get_index_list", "getIndexList"])
            if fn is None and nselib is not None:
                fn = _first_callable_attr(nselib, ["index_list", "get_index_list", "getIndexList"])
            if fn is None:
                return None

            try:
                out = fn()
            except TypeError:
                # Don't guess required parameters beyond a minimal best-effort.
                out = fn(index_category="BroadMarketIndices")

            if isinstance(out, list):
                vals = [str(x).strip().upper() for x in out if str(x).strip()]
                return vals or None
            return None
        except Exception as e:
            logging.error(f"nselib indices fetch failed: {e}")
            return None
    
    return safe_nselib_call(_fetch_indices, retries=2, delay=0.5)


def get_fo_universe() -> Optional[Dict[str, Any]]:
    """
    Get F&O stock universe from nselib.
    
    Returns:
        Dictionary with F&O stocks or None if failed
    """
    if nselib is None:
        return None
    
    def _fetch_fo_universe():
        """
        Best-effort FO universe using available nselib APIs.
        Only calls functions that exist at runtime.
        """
        try:
            candidates: list[tuple[str, Any]] = []

            if nse_cm is not None:
                candidates += [
                    ("capital_market.fno_stock_list", getattr(nse_cm, "fno_stock_list", None)),
                    ("capital_market.fno_list", getattr(nse_cm, "fno_list", None)),
                    ("capital_market.fo_list", getattr(nse_cm, "fo_list", None)),
                ]
            if nse_deriv is not None:
                candidates += [
                    ("derivatives.fno_symbol_list", getattr(nse_deriv, "fno_symbol_list", None)),
                    ("derivatives.fno_symbols", getattr(nse_deriv, "fno_symbols", None)),
                ]
            if nselib is not None:
                candidates += [
                    ("nselib.fno_stock_list", getattr(nselib, "fno_stock_list", None)),
                    ("nselib.get_fno_stocks", getattr(nselib, "get_fno_stocks", None)),
                ]

            for label, fn in candidates:
                if not callable(fn):
                    continue
                try:
                    out = fn()
                except TypeError:
                    continue
                except Exception:
                    continue

                if out is None:
                    continue

                if isinstance(out, list):
                    equities = [str(x).strip().upper() for x in out if str(x).strip()]
                elif isinstance(out, dict):
                    equities = [str(k).strip().upper() for k in out.keys() if str(k).strip()]
                else:
                    equities = []

                equities = list(dict.fromkeys([s for s in equities if s and s != "NAN"]))
                if equities:
                    logging.info(f"[universe] using nselib via {label}")
                    return {
                        "equities": equities,
                        "meta": {
                            "source": "nselib",
                            "via": label,
                            "count": len(equities),
                            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        },
                    }

            return None
        except Exception as e:
            logging.error(f"nselib F&O universe fetch failed: {e}")
            return None
    
    return safe_nselib_call(_fetch_fo_universe, retries=2, delay=0.5)


def get_fo_symbols(*, cache_ttl_seconds: int = 3600) -> list[str]:
    """
    Returns list of F&O stocks (structure only) using nselib.

    Stability:
        - Returns [] on failure (never raises)
        - Caches results in-process (avoid repeated fetches)
    """
    global _FO_SYMBOLS_CACHE, _FO_SYMBOLS_CACHE_TS

    now = time.time()
    if _FO_SYMBOLS_CACHE is not None and _FO_SYMBOLS_CACHE_TS is not None:
        if now - float(_FO_SYMBOLS_CACHE_TS) < float(cache_ttl_seconds):
            return list(_FO_SYMBOLS_CACHE)

    try:
        uni = get_fo_universe()
        if isinstance(uni, dict):
            equities = uni.get("equities")
            if isinstance(equities, list):
                syms = [str(s).strip().upper() for s in equities if str(s).strip()]
            elif isinstance(equities, dict):
                # Some libs return symbol->meta maps
                syms = [str(k).strip().upper() for k in equities.keys() if str(k).strip()]
            else:
                syms = []
        else:
            syms = []

        # de-dupe + stable order
        out = list(dict.fromkeys([s for s in syms if s and s != "NAN"]))
        if not out:
            # NSE direct fetcher (API + CSV fallback + daily on-disk cache)
            try:
                from nse_fo_fetcher import get_fo_symbols as nse_get_fo_symbols  # type: ignore

                out = nse_get_fo_symbols()
                if out:
                    logging.info("[universe] using NSE FO fetcher fallback (api/csv + disk cache)")
            except Exception as e:
                logging.warning(f"[universe] NSE FO fetcher fallback failed: {e}")

        if not out:
            out = ["RELIANCE", "TCS", "INFY", "HDFCBANK"]
            logging.warning("[universe] nselib failed; using hardcoded fallback FO list")
        _FO_SYMBOLS_CACHE = out
        _FO_SYMBOLS_CACHE_TS = now
        return list(out)
    except Exception as e:
        logging.error(f"nselib get_fo_symbols failed: {e}")
        # Last resort: try NSE FO fetcher (best-effort), else hardcoded list.
        try:
            from nse_fo_fetcher import get_fo_symbols as nse_get_fo_symbols  # type: ignore

            out = nse_get_fo_symbols()
            if out:
                return out
        except Exception:
            pass
        logging.warning("[universe] using hardcoded fallback FO list")
        return ["RELIANCE", "TCS", "INFY", "HDFCBANK"]


def get_index_constituents(index: str) -> Optional[List[str]]:
    """
    Get constituents of a specific index from nselib.
    
    Args:
        index: Index symbol (e.g., 'NIFTY', 'BANKNIFTY')
    
    Returns:
        List of constituent symbols or None if failed
    """
    if nselib is None:
        return None
    
    def _fetch_constituents():
        try:
            fn = None
            if nse_idx is not None:
                fn = _first_callable_attr(nse_idx, ["constituent_stock_list", "get_index_constituents"])
            if fn is None and nselib is not None:
                fn = _first_callable_attr(nselib, ["get_index_constituents"])
            if fn is None:
                return None

            try:
                out = fn(index)
            except TypeError:
                return None

            if isinstance(out, list):
                vals = [str(x).strip().upper() for x in out if str(x).strip()]
                return vals or None
            return None
        except Exception as e:
            logging.error(f"nselib constituents fetch failed for {index}: {e}")
            return None
    
    return safe_nselib_call(_fetch_constituents, retries=2, delay=0.5)


def get_market_data(data_type: str) -> Optional[Dict[str, Any]]:
    """
    Get market-wide data from nselib.
    
    Args:
        data_type: Type of market data to fetch
    
    Returns:
        Market data dictionary or None if failed
    """
    if nselib is None:
        return None
    
    def _fetch_market_data():
        try:
            fn = None
            if nse_cm is not None:
                fn = _first_callable_attr(nse_cm, ["market_data", "get_market_data"])
            if fn is None and nselib is not None:
                fn = _first_callable_attr(nselib, ["get_market_data"])
            if fn is None:
                return None
            out = fn(data_type)
            if out:
                return {"data": out, "meta": {"source": "nselib", "type": data_type, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}}
            return None
        except Exception as e:
            logging.error(f"nselib market data fetch failed for {data_type}: {e}")
            return None
    
    return safe_nselib_call(_fetch_market_data, retries=2, delay=0.5)


def clear_nselib_cache():
    """Clear nselib cache (useful for testing or forced refresh)."""
    global _nselib_cache, _cache_timestamps
    _nselib_cache.clear()
    _cache_timestamps.clear()
    logging.info("nselib cache cleared")


def get_cache_stats() -> Dict[str, int]:
    """Get cache statistics for monitoring."""
    return {
        "cache_size": len(_nselib_cache),
        "cached_keys": len(_cache_timestamps)
    }


def is_nselib_available() -> bool:
    """Check if nselib library is available and functional."""
    if nselib is None:
        return False
    
    try:
        return nse_cm is not None or nse_deriv is not None or nse_idx is not None
    except Exception as e:
        logging.warning(f"nselib availability test failed: {e}")
        return False


def throttle_nselib_calls(delay: float = 0.5):
    """
    Decorator to add throttling to nselib calls.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            time.sleep(delay)
            return func(*args, **kwargs)
        return wrapper
    return decorator


class NselibFailureHandler:
    """Context manager for handling nselib failures gracefully."""
    
    def __init__(self, symbol: str, operation: str):
        self.symbol = symbol
        self.operation = operation
        self.result = None
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            logging.error(f"nselib {self.operation} failed for {self.symbol}: {exc_val}")
            self.result = None
        return True  # Suppress exceptions


def log_nselib_failure(symbol: str, operation: str, error: Exception):
    """Log nselib failure with consistent format."""
    error_type = type(error).__name__
    error_msg = str(error)
    
    logging.error(f"nselib {operation} failure for {symbol}: {error_type} - {error_msg}")
    
    # Additional context for common errors
    if "timeout" in error_msg.lower():
        logging.warning(f"Timeout detected for {symbol} during {operation}")
    elif "connection" in error_msg.lower():
        logging.warning(f"Connection issue for {symbol} during {operation}")
    elif "rate" in error_msg.lower() or "limit" in error_msg.lower():
        logging.warning(f"Rate limit hit for {symbol} during {operation}")
