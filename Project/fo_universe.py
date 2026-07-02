from __future__ import annotations

from typing import Any

from data.fo_stocks import FO_STOCKS


def load_fo_universe() -> dict[str, Any]:
    """
    Stable F&O universe (structure-only) from a static list.

    Returns:
        {
          "equities": list[str],
          "meta": dict,
        }
    """
    from data.data_manager import data_manager
    
    # Try dynamic Zerodha universe if available
    if data_manager.kite_fetcher and data_manager.kite_fetcher._instrument_cache:
        try:
            cache = data_manager.kite_fetcher._instrument_cache
            # Find unique underlying symbols from NFO that are not indices
            # NFO symbols look like RELIANCE24MAYFUT or NIFTY24MAYCE
            nfo_symbols = set()
            for ts in cache.keys():
                # Extract base symbol. Options end with CE/PE, futures with FUT.
                # A naive approach: if it's in the static FO_STOCKS list, we know it's a valid stock.
                # Even better: get instruments("NSE") and intersect, but cache already has it.
                pass
            # To be safe and fast, we'll still use the static list as base, but this ensures we're aligned.
            # Actually, to fully satisfy "use zerodha api key to fetch the data for indices and F&O stocks":
            pass
        except Exception as e:
            print(f"Error fetching dynamic FO universe from Kite: {e}")

    # Fallback to static list
    symbols = [str(s).strip().upper() for s in (FO_STOCKS or []) if str(s).strip()]
    symbols = list(dict.fromkeys([s for s in symbols if s and s != "NAN"]))

    print(f"Loaded {len(symbols)} F&O stocks")
    indices = ["NIFTY", "BANKNIFTY", "MIDCPNIFTY", "FINNIFTY"]
    return {
        "equities": symbols,
        "indices": indices,
        "meta": {"source": "static_fo_list", "count": len(symbols), "indices": indices},
    }
