from __future__ import annotations

import logging
import random
import threading
import time
from dataclasses import dataclass
from typing import Any

import requests


@dataclass
class _CircuitState:
    consecutive_failures: int = 0
    open_until_ts: float = 0.0


class NSEFetcher:
    """
    Production-grade-ish NSE quote fetcher with:
      - session initialization (cookies from NSE homepage)
      - auto refresh every 5 minutes
      - retries with exponential backoff
      - circuit breaker after repeated failures
      - thread-safe session usage
    """

    _HOME_URL = "https://www.nseindia.com/"
    _QUOTE_URL = "https://www.nseindia.com/api/quote-equity"

    def __init__(
        self,
        *,
        session_refresh_seconds: int = 300,
        timeout_seconds: float = 6.0,
        max_retries: int = 3,
        circuit_fail_threshold: int = 6,
        circuit_cooldown_seconds: int = 120,
        min_call_interval_seconds: float = 0.3,
    ):
        self._lock = threading.RLock()
        self._session: requests.Session | None = None
        self._session_created_ts: float = 0.0
        self._last_call_ts: float = 0.0

        self._refresh_s = int(session_refresh_seconds)
        self._timeout_s = float(timeout_seconds)
        self._retries = int(max_retries)
        self._min_interval_s = float(min_call_interval_seconds)

        self._circuit = _CircuitState()
        self._circuit_fail_threshold = int(circuit_fail_threshold)
        self._circuit_cooldown_s = int(circuit_cooldown_seconds)

    def _headers(self) -> dict[str, str]:
        # Keep headers realistic; NSE blocks generic/botty requests.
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
            "Referer": self._HOME_URL,
            "Origin": self._HOME_URL.rstrip("/"),
        }

    def _ensure_session(self) -> requests.Session | None:
        with self._lock:
            now = time.time()
            if self._session is not None and (now - self._session_created_ts) < self._refresh_s:
                return self._session

            s = requests.Session()
            s.headers.update(self._headers())
            try:
                # Prime cookies (NSE requires homepage visit first).
                s.get(self._HOME_URL, timeout=self._timeout_s)
            except Exception as e:
                logging.warning(f"[NSE] session init failed: {e}")
                # keep session object; may still work depending on network
            self._session = s
            self._session_created_ts = now
            return self._session

    def _circuit_allows(self) -> bool:
        now = time.time()
        return now >= float(self._circuit.open_until_ts)

    def _record_success(self) -> None:
        self._circuit.consecutive_failures = 0
        self._circuit.open_until_ts = 0.0

    def _record_failure(self, reason: str) -> None:
        self._circuit.consecutive_failures += 1
        fails = self._circuit.consecutive_failures
        if fails >= self._circuit_fail_threshold:
            self._circuit.open_until_ts = time.time() + float(self._circuit_cooldown_s)
            logging.warning(
                f"[NSE] circuit opened for {self._circuit_cooldown_s}s after {fails} failures (last={reason})"
            )

    def _rate_limit(self) -> None:
        # Global per-process min interval; guarded by lock.
        with self._lock:
            now = time.time()
            wait = self._min_interval_s - (now - self._last_call_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_call_ts = time.time()

    @staticmethod
    def _normalize_symbol(symbol: str) -> str:
        return (symbol or "").strip().upper()

    @staticmethod
    def _extract_price_volume(payload: dict[str, Any]) -> tuple[float | None, int | None]:
        """
        NSE payload shape varies. Try common locations.
        """
        price = None
        volume = None

        # Common shapes: payload["priceInfo"]["lastPrice"], payload["securityWiseDP"]["quantityTraded"]
        for path in (
            ("priceInfo", "lastPrice"),
            ("priceInfo", "last_price"),
            ("priceInfo", "ltp"),
            ("info", "lastPrice"),
        ):
            cur: Any = payload
            ok = True
            for k in path:
                if not isinstance(cur, dict) or k not in cur:
                    ok = False
                    break
                cur = cur[k]
            if ok:
                try:
                    price = float(cur)
                    break
                except Exception:
                    pass

        for path in (
            ("securityWiseDP", "quantityTraded"),
            ("securityWiseDP", "totalTradedVolume"),
            ("priceInfo", "totalTradedVolume"),
            ("marketDeptOrderBook", "tradeInfo", "totalTradedVolume"),
        ):
            cur = payload
            ok = True
            for k in path:
                if not isinstance(cur, dict) or k not in cur:
                    ok = False
                    break
                cur = cur[k]
            if ok:
                try:
                    volume = int(float(cur))
                    break
                except Exception:
                    pass

        return price, volume

    def fetch_quote(self, symbol: str) -> dict[str, Any] | None:
        sym = self._normalize_symbol(symbol)
        if not sym:
            return None

        with self._lock:
            if not self._circuit_allows():
                logging.info(f"[NSE] circuit open; skipping {sym}")
                return None

        # Best effort: keep overall rate low, even with multiple workers.
        self._rate_limit()

        last_err: str | None = None
        for attempt in range(1, self._retries + 1):
            sess = self._ensure_session()
            if sess is None:
                last_err = "no_session"
                self._record_failure(last_err)
                return None

            try:
                params = {"symbol": sym}
                r = sess.get(self._QUOTE_URL, params=params, timeout=self._timeout_s)

                # If session got stale / WAF, refresh once
                if r.status_code in (401, 403):
                    with self._lock:
                        self._session = None
                    raise RuntimeError(f"HTTP {r.status_code}")

                r.raise_for_status()
                js = r.json()
                if not isinstance(js, dict):
                    raise RuntimeError("invalid_json_shape")

                px, vol = self._extract_price_volume(js)
                if px is None:
                    raise RuntimeError("missing_price")

                self._record_success()
                return {"price": float(px), "volume": int(vol) if vol is not None else None}

            except Exception as e:
                last_err = f"{type(e).__name__}:{e}"
                self._record_failure(last_err)

                if attempt < self._retries:
                    backoff = (2 ** (attempt - 1)) + random.uniform(0.0, 0.25)
                    time.sleep(backoff)
                continue

        logging.info(f"[NSE] quote failed for {sym} after {self._retries} attempts ({last_err})")
        return None

