from __future__ import annotations

import logging
from typing import Any

from .nse_fetcher import NSEFetcher
from .yahoo_fetcher import yahoo_fallback


fetcher = NSEFetcher()


def get_live_data(symbol: str) -> dict[str, Any] | None:
    """
    Unified live data provider:
      NSE (primary) -> Yahoo (fallback)
    """
    sym = (symbol or "").strip().upper()
    if not sym:
        return None

    data = fetcher.fetch_quote(sym)
    if data:
        logging.info(f"NSE success -> {sym}")
        return data

    logging.info(f"NSE failed -> Yahoo fallback -> {sym}")
    return yahoo_fallback(sym)

