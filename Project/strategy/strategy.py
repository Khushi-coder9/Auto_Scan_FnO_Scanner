def opportunity_rank_score(df, signal: str, include_macd: bool = True) -> float:
    """
    Heuristic ranking (higher = stronger setup under this strategy).
    Not a profit forecast — uses latest-bar RSI / EMA structure; optional scaled MACD term.
    """
    last = df.iloc[-1]

    def _scalar(x):
        try:
            if hasattr(x, "iloc"):
                return float(x.iloc[0])
        except Exception:
            pass
        return float(x)

    price = _scalar(last["Close"])
    ema20 = _scalar(last["EMA20"])
    ema50 = _scalar(last["EMA50"])
    rsi = _scalar(last["RSI"])
    macd = _scalar(last["MACD"])
    eps = 1e-9

    macd_scaled = macd / max(abs(float(ema50)), eps)
    macd_term = (abs(macd_scaled) * 800.0) if include_macd else 0.0

    if signal == "BUY CALL":
        stack = max(0.0, (ema20 - ema50) / max(abs(ema50), eps)) * 100.0
        rsi_push = max(0.0, rsi - 50.0)
        stretch = max(0.0, (price - ema20) / max(abs(ema20), eps)) * 100.0
        return rsi_push + 1.5 * stack + stretch + macd_term

    if signal == "BUY PUT":
        stack = max(0.0, (ema50 - ema20) / max(abs(ema50), eps)) * 100.0
        rsi_push = max(0.0, 50.0 - rsi)
        stretch = max(0.0, (ema20 - price) / max(abs(ema20), eps)) * 100.0
        return rsi_push + 1.5 * stack + stretch + macd_term

    return float("-inf")


from config_manager import config_manager


def _ema_crossed_recently(df, lookback: int = 3) -> tuple[bool, bool]:
    """
    Check if EMA20 crossed ABOVE or BELOW EMA50 within the last `lookback` candles.

    Returns:
        (crossed_above, crossed_below)
        crossed_above = True  → fresh BULLISH crossover (BUY CALL)
        crossed_below = True  → fresh BEARISH crossover (BUY PUT)

    Logic:
        For each of the last `lookback` candles we check whether the candle
        BEFORE it had the opposite EMA relationship.  That is the exact
        moment the crossover happened.
    """
    if len(df) < lookback + 1:
        return False, False

    crossed_above = False
    crossed_below = False

    def _s(x):
        try:
            return float(x.iloc[0]) if hasattr(x, "iloc") else float(x)
        except Exception:
            return float("nan")

    for i in range(1, lookback + 1):
        curr = df.iloc[-i]
        prev = df.iloc[-i - 1]
        curr_20 = _s(curr["EMA20"])
        curr_50 = _s(curr["EMA50"])
        prev_20 = _s(prev["EMA20"])
        prev_50 = _s(prev["EMA50"])

        # Bullish crossover: prev had EMA20 <= EMA50, now EMA20 > EMA50
        if prev_20 <= prev_50 and curr_20 > curr_50:
            crossed_above = True

        # Bearish crossover: prev had EMA20 >= EMA50, now EMA20 < EMA50
        if prev_20 >= prev_50 and curr_20 < curr_50:
            crossed_below = True

    return crossed_above, crossed_below


def generate_signal(df, apply_macd_filter=True, volume=None, config=None):
    # take ONLY latest candle
    last = df.iloc[-1]
    if config is None:
        config = config_manager.get_config()

    def _scalar(x):
        # yfinance/pandas can sometimes give a single-element Series here
        try:
            if hasattr(x, "iloc"):
                return float(x.iloc[0])
        except Exception:
            pass
        return float(x)

    price = _scalar(last["Close"])
    ema20 = _scalar(last["EMA20"])
    ema50 = _scalar(last["EMA50"])
    rsi = _scalar(last["RSI"])
    macd = _scalar(last["MACD"])

    # Apply volume filter if enabled
    if config["volume"]["enabled"]:
        if volume is None and "Volume" in df.columns:
            volume = _scalar(last["Volume"])
        
        if volume is None or (volume > 0 and volume < config["volume"]["min_volume"]):
            return "NO TRADE"

    macd_ok_call = macd > 0 if apply_macd_filter else True
    macd_ok_put = macd < 0 if apply_macd_filter else True

    # Check EMA trend condition if enabled
    trend_ok_call = True
    trend_ok_put = True
    # -----------------------------------------------------------------------
    # CROSSOVER FRESHNESS CHECK
    # We require BOTH:
    #   (a) the current EMA alignment is correct (price > EMA20 > EMA50)
    #   (b) the crossover happened within the last 3 candles
    # This prevents stale signals being fired hours after the actual event.
    # -----------------------------------------------------------------------
    if config["ema"]["enabled"]:
        current_call_aligned = price > ema20 > ema50
        current_put_aligned  = price < ema20 < ema50

        crossed_above, crossed_below = _ema_crossed_recently(df, lookback=1)

        trend_ok_call = current_call_aligned and crossed_above
        trend_ok_put  = current_put_aligned  and crossed_below

    # Check RSI condition if enabled
    rsi_ok_call = True
    rsi_ok_put = True
    if config["rsi"]["enabled"]:
        rsi_ok_call = rsi > config["rsi"]["call_threshold"]
        rsi_ok_put = rsi < config["rsi"]["put_threshold"]

    # Check overall trend condition if enabled
    overall_trend_ok = True
    if config["trend"]["enabled"]:
        # Basic trend check - can be enhanced
        overall_trend_ok = macd_ok_call or macd_ok_put

    if trend_ok_call and rsi_ok_call and overall_trend_ok and macd_ok_call:
        return "BUY CALL"
    elif trend_ok_put and rsi_ok_put and overall_trend_ok and macd_ok_put:
        return "BUY PUT"

    return "NO TRADE"