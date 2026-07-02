from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any

import pandas as pd
import logging
import yfinance as yf

from data.data_manager import data_manager
from indicators.indicators import calculate_indicators
from strike_utils import get_atm_strike
from config_manager import config_manager

INDEX_UNDERLYINGS: tuple[str, ...] = ("NIFTY", "BANKNIFTY", "MIDCPNIFTY", "FINNIFTY")

# Zerodha index symbol mapping
INDEX_SYMBOL_MAP: dict[str, str] = {
    "NIFTY": "NIFTY 50",
    "BANKNIFTY": "NIFTY BANK",
    "FINNIFTY": "NIFTY FIN SERVICE",
    "MIDCPNIFTY": "NIFTY MID SELECT",
}


def _normalize_confidence(scores: list[float]) -> list[float]:
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi <= lo:
        return [1.0 for _ in scores]
    return [round((s - lo) / (hi - lo), 4) for s in scores]


def _signal_to_side(signal: str) -> str | None:
    if signal == "BUY CALL":
        return "CALL"
    if signal == "BUY PUT":
        return "PUT"
    return None


def _coerce_ohlc_df(raw: Any) -> pd.DataFrame | None:
    """
    Convert OHLC output into a DataFrame with at least:
      Open, High, Low, Close, Volume
    """
    if raw is None:
        return None
    if isinstance(raw, pd.DataFrame):
        df = raw.copy()
    else:
        try:
            df = pd.DataFrame(raw)
        except Exception:
            return None
    if df is None or df.empty:
        return None

    col_map = {str(c).strip().lower(): c for c in df.columns}

    def _pick(*names: str) -> str | None:
        for n in names:
            c = col_map.get(n.lower())
            if c is not None:
                return str(c)
        return None

    c_open = _pick("open", "o")
    c_high = _pick("high", "h")
    c_low = _pick("low", "l")
    c_close = _pick("close", "c", "price", "ltp")
    c_vol = _pick("volume", "v", "vol")

    if not c_close:
        return None

    out = pd.DataFrame()
    out["Close"] = pd.to_numeric(df[c_close], errors="coerce")
    out["Open"] = pd.to_numeric(df[c_open], errors="coerce") if c_open else out["Close"]
    out["High"] = pd.to_numeric(df[c_high], errors="coerce") if c_high else out["Close"]
    out["Low"] = pd.to_numeric(df[c_low], errors="coerce") if c_low else out["Close"]
    out["Volume"] = pd.to_numeric(df[c_vol], errors="coerce") if c_vol else pd.NA
    out = out.dropna(subset=["Close"])
    if out.empty:
        return None
    return out


def _passes_gap_continuation(
    daily_df: pd.DataFrame | None,
    side: str,
    lookback_days: int,
) -> bool:
    if daily_df is None or daily_df.empty:
        return False
    days = max(1, min(4, int(lookback_days)))
    if len(daily_df.index) < (days + 1):
        return False
    try:
        for i in range(days):
            curr = daily_df.iloc[-1 - i]
            prev = daily_df.iloc[-2 - i]
            curr_open = float(curr["Open"])
            prev_open = float(prev["Open"])
            prev_close = float(prev["Close"])
            if side == "CALL":
                if not (curr_open > prev_close and prev_close > prev_open):
                    return False
            elif side == "PUT":
                if not (curr_open < prev_close and prev_close < prev_open):
                    return False
            else:
                return False
        return True
    except Exception:
        return False



def _latest_float(df: pd.DataFrame, col: str) -> float | None:
    try:
        if col not in df.columns or df.empty:
            return None
        v = df[col].iloc[-1]
        try:
            if hasattr(v, "iloc"):
                v = v.iloc[0]
        except Exception:
            pass
        return float(v)
    except Exception:
        return None


def _extract_gap_ohlc(df: pd.DataFrame | None) -> tuple[float | None, float | None, float | None]:
    if df is None or df.empty or len(df.index) < 2:
        return None, None, None
    try:
        yesterday = df.iloc[-2]
        today = df.iloc[-1]
        today_open = float(today["Open"])
        yesterday_open = float(yesterday["Open"])
        yesterday_close = float(yesterday["Close"])
        return today_open, yesterday_open, yesterday_close
    except Exception:
        return None, None, None


def _scan_one_index(
    index_symbol: str,
    mapped_symbol: str,
    *,
    ohlc_interval: str,
    ohlc_lookback: int,
    rsi_enabled: bool,
    rsi_call_threshold: float,
    rsi_put_threshold: float,
    ema_enabled: bool,
    ema_short: int,
    ema_long: int,
    gap_enabled: bool,
    gap_lookback_days: int,
    ftw_enabled: bool,
    ftw_threshold_pct: float,
) -> dict[str, Any] | None:
    data = data_manager.get_live_data(mapped_symbol)
    if not data:
        return None

    raw_ohlc = data_manager.get_live_ohlc(mapped_symbol, interval=ohlc_interval, lookback=ohlc_lookback)
    df = _coerce_ohlc_df(raw_ohlc)
    if df is None:
        return None

    df = calculate_indicators(df)
    daily_df = data_manager.get_recent_daily_ohlc(mapped_symbol, period="7d")
    levels_52w = data_manager.get_52_week_levels(mapped_symbol)
    yahoo_fetch_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    today_open, yesterday_open, yesterday_close = _extract_gap_ohlc(daily_df)
    print(f"{index_symbol}: TO={today_open}, YO={yesterday_open}, YC={yesterday_close}")

    price = None
    try:
        if data.get("price") is not None:
            price = float(data["price"])
    except Exception:
        price = None
    if price is None:
        price = _latest_float(df, "Close")
    if price is None:
        return None

    if ema_short == 20:
        ema_s = _latest_float(df, "EMA20")
    else:
        try:
            ema_s = float(df["Close"].ewm(span=ema_short).mean().iloc[-1])
        except Exception:
            ema_s = None

    if ema_long == 50:
        ema_l = _latest_float(df, "EMA50")
    else:
        try:
            ema_l = float(df["Close"].ewm(span=ema_long).mean().iloc[-1])
        except Exception:
            ema_l = None

    rsi = _latest_float(df, "RSI")
    if (ema_s is None or ema_l is None) and ema_enabled:
        return None
    if rsi is None and rsi_enabled:
        return None

    side: str | None = None
    trend_ok_call = (not ema_enabled) or (price > float(ema_s) > float(ema_l))
    trend_ok_put = (not ema_enabled) or (price < float(ema_s) < float(ema_l))

    rsi_ok_call = (not rsi_enabled) or (float(rsi) > float(rsi_call_threshold))
    rsi_ok_put = (not rsi_enabled) or (float(rsi) < float(rsi_put_threshold))

    if trend_ok_call and rsi_ok_call:
        side = "CALL"
    elif trend_ok_put and rsi_ok_put:
        side = "PUT"
    if side is None:
        return None
    if gap_enabled:
        if today_open is None or yesterday_open is None or yesterday_close is None:
            return None
        if not _passes_gap_continuation(daily_df, side, gap_lookback_days):
            return None

    high_52 = None
    low_52 = None
    pct_from_high = None
    pct_from_low = None
    if levels_52w:
        high_52 = levels_52w.get("high_52")
        low_52 = levels_52w.get("low_52")
    if high_52 is not None and float(high_52) > 0:
        pct_from_high = ((float(high_52) - float(price)) / float(high_52)) * 100.0
    if low_52 is not None and float(low_52) > 0:
        pct_from_low = ((float(price) - float(low_52)) / float(low_52)) * 100.0
    print(f"{index_symbol}: 52WH={high_52}, 52WL={low_52}, CMP={float(price)}")

    if ftw_enabled:
        if high_52 is None or low_52 is None:
            return None
        near_high = float(price) >= (float(high_52) * (1.0 - float(ftw_threshold_pct) / 100.0))
        near_low = float(price) <= (float(low_52) * (1.0 + float(ftw_threshold_pct) / 100.0))
        if side == "CALL" and not near_high:
            return None
        if side == "PUT" and not near_low:
            return None

    atm = get_atm_strike(index_symbol, float(price))
    print(f"{index_symbol} -> Price: {float(price)} -> ATM: {atm}")

    # Calculate RSI-based score_raw and confidence for index
    rsi_val = rsi if rsi is not None else 50.0
    score_raw = 0.0
    if side == "CALL":
        score_raw = float(rsi_val) - 50.0
    elif side == "PUT":
        score_raw = 50.0 - float(rsi_val)

    # Fetch live option data from Zerodha for the identified signal
    opt_data = None
    try:
        opt_data = data_manager.get_option_data(index_symbol, side, float(price))
        if opt_data:
            print(f"{index_symbol}: option data fetched -> {opt_data.get('symbol')} Premium={opt_data.get('premium')}")
    except Exception as oe:
        print(f"{index_symbol}: option data fetch failed: {oe}")

    underlying_details = None
    try:
        underlying_details = data_manager.get_instrument_details(index_symbol)
    except Exception as e:
        print(f"Failed to get underlying details for {index_symbol}: {e}")

    return {
        "symbol": index_symbol,
        "segment": "index",
        "signal": side,
        "spot_price": float(price),
        "price": float(price),
        "strike_price": int(opt_data["strike"]) if opt_data and opt_data.get("strike") else int(atm),
        "rsi": float(rsi_val),
        "ema20": float(ema_s) if ema_s is not None else None,
        "ema50": float(ema_l) if ema_l is not None else None,
        "score_raw": float(score_raw),
        # Option data from Zerodha
        "option_symbol": opt_data.get("symbol") if opt_data else None,
        "premium": opt_data.get("premium") if opt_data else None,
        "lot_size": opt_data.get("lot_size") if opt_data else None,
        "iv": opt_data.get("iv") if opt_data else None,
        "oi": opt_data.get("oi") if opt_data else None,
        "option_volume": opt_data.get("volume") if opt_data else None,
        "weekly_expiry": opt_data.get("weekly_expiry") if opt_data else None,
        "monthly_expiry": opt_data.get("monthly_expiry") if opt_data else None,
        "type": "CE" if side == "CALL" else "PE" if side == "PUT" else None,
        "expiry": opt_data.get("weekly_expiry") if opt_data else None,
        "option_instrument_token": opt_data.get("instrument_token") if opt_data else None,
        "option_exchange": opt_data.get("exchange") if opt_data else None,
        "underlying_instrument_token": underlying_details.get("instrument_token") if underlying_details else None,
        "underlying_exchange": underlying_details.get("exchange") if underlying_details else None,
        "underlying_tradingsymbol": underlying_details.get("tradingsymbol") if underlying_details else None,
        "mapped_symbol": mapped_symbol,
        "today_open": today_open,
        "yesterday_open": yesterday_open,
        "yesterday_close": yesterday_close,
        "yahoo_fetch_time": yahoo_fetch_time,
        "high_52": high_52,
        "low_52": low_52,
        "pct_from_high": pct_from_high,
        "pct_from_low": pct_from_low,
    }


def scan_indices(
    indices: list[str] | None,
    *,
    max_workers: int = 2,
    ohlc_interval: str = "5m",
    ohlc_lookback: int = 1500,
    rsi_enabled: bool | None = None,
    rsi_call_threshold: float | None = None,
    rsi_put_threshold: float | None = None,
    ema_enabled: bool | None = None,
    ema_short: int | None = None,
    ema_long: int | None = None,
    gap_lookback_days: int | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()

    requested = [str(s).strip().upper() for s in (indices or []) if str(s).strip()]
    requested = list(dict.fromkeys(requested))
    if not requested:
        requested = list(INDEX_UNDERLYINGS)

    print("Scanning indices:", requested)

    cfg = config_manager.get_config()
    rsi_enabled_v = bool(cfg.get("rsi", {}).get("enabled", True)) if rsi_enabled is None else bool(rsi_enabled)
    rsi_call_th = float(cfg.get("rsi", {}).get("call_threshold", 65)) if rsi_call_threshold is None else float(rsi_call_threshold)
    rsi_put_th = float(cfg.get("rsi", {}).get("put_threshold", 35)) if rsi_put_threshold is None else float(rsi_put_threshold)

    ema_enabled_v = bool(cfg.get("ema", {}).get("enabled", True)) if ema_enabled is None else bool(ema_enabled)
    ema_short_v = int(cfg.get("ema", {}).get("short", 20)) if ema_short is None else int(ema_short)
    ema_long_v = int(cfg.get("ema", {}).get("long", 50)) if ema_long is None else int(ema_long)
    gap_enabled_v = bool(cfg.get("gap_filter", {}).get("enabled", True))
    gap_lookback_days_v = (
        max(1, min(4, int(cfg.get("gap_filter", {}).get("lookback_days", 1))))
        if gap_lookback_days is None
        else max(1, min(4, int(gap_lookback_days)))
    )
    ftw_enabled_v = bool(cfg.get("fifty_two_week_filter", {}).get("enabled", True))
    ftw_threshold_pct_v = float(cfg.get("fifty_two_week_filter", {}).get("threshold_pct", 2))

    workers = max(1, min(int(max_workers), 3))
    results: list[dict[str, Any]] = []

    def _job(sym: str) -> dict[str, Any] | None:
        mapped = INDEX_SYMBOL_MAP.get(sym, sym)
        return _scan_one_index(
            sym,
            mapped,
            ohlc_interval=ohlc_interval,
            ohlc_lookback=ohlc_lookback,
            rsi_enabled=rsi_enabled_v,
            rsi_call_threshold=rsi_call_th,
            rsi_put_threshold=rsi_put_th,
            ema_enabled=ema_enabled_v,
            ema_short=ema_short_v,
            ema_long=ema_long_v,
            gap_enabled=gap_enabled_v,
            gap_lookback_days=gap_lookback_days_v,
            ftw_enabled=ftw_enabled_v,
            ftw_threshold_pct=ftw_threshold_pct_v,
        )

    if workers == 1:
        for sym in requested:
            row = _job(sym)
            if row:
                results.append(row)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_job, sym): sym for sym in requested}
            for fut in as_completed(futs):
                sym = futs[fut]
                try:
                    row = fut.result()
                except Exception as e:
                    logging.exception(f"Index worker failed for {sym}: {e}")
                    continue
                if row:
                    results.append(row)

    print("Index results:", results)

    meta = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "indices_requested": requested,
        "indices_scanned": len(requested),
        "opportunities_found": len(results),
        "index_symbol_map": INDEX_SYMBOL_MAP,
    }
    return {"results": results, "meta": meta}

