from __future__ import annotations

# Strike step sizes for nearest ATM rounding.
# For equities not listed here, DEFAULT is used.

STRIKE_STEP: dict[str, int] = {
    "NIFTY": 50,
    "BANKNIFTY": 100,
    "FINNIFTY": 50,
    "MIDCPNIFTY": 25,
    # Stocks (default)
    "DEFAULT": 10,
}

