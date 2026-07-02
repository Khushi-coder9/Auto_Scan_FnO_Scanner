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
    if config["ema"]["enabled"]:
        trend_ok_call = price > ema20 > ema50
        trend_ok_put = price < ema20 < ema50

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