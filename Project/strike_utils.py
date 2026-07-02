from __future__ import annotations

from data.strike_config import STRIKE_STEP


def get_atm_strike(symbol: str, price: float) -> int:
    """
    Compute nearest ATM strike using a configured strike step.

    Example:
      NIFTY 22437 -> 22450 (step 50)
      HDFCBANK 796 -> 800 (default step 10)
    """
    try:
        from data.data_manager import data_manager
        if data_manager.kite_fetcher:
            valid_strikes = data_manager.kite_fetcher.get_valid_strikes(symbol)
            if valid_strikes:
                closest_strike = min(valid_strikes, key=lambda s: abs(s - price))
                return int(closest_strike)
    except Exception as e:
        print(f"Error querying valid strikes from Zerodha: {e}")

    sym = (symbol or "").strip().upper()
    step = int(STRIKE_STEP.get(sym, STRIKE_STEP["DEFAULT"]))
    if step <= 0:
        step = int(STRIKE_STEP["DEFAULT"])
    # Use round() to nearest step.
    return int(round(float(price) / float(step)) * step)

