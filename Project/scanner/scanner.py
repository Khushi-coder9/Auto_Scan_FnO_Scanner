from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any

import pandas as pd

from config_manager import config_manager
from data.data_manager import data_manager
from indicators.indicators import calculate_indicators
from fo_universe import load_fo_universe
from ranking import get_top_opportunities
from strategy.strategy import generate_signal, opportunity_rank_score
from scanner.index_scanner import scan_indices
from strike_utils import get_atm_strike
from data.nse_option_fetcher import fetch_nse_option_data


def _signal_to_side(signal: str) -> str | None:
    if signal == "BUY CALL":
        return "CALL"
    if signal == "BUY PUT":
        return "PUT"
    return None


def _normalize_confidence(scores: list[float]) -> list[float]:
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi <= lo:
        return [1.0 for _ in scores]
    return [round((s - lo) / (hi - lo), 4) for s in scores]


def _coerce_ohlc_df(raw: Any) -> pd.DataFrame | None:
    """
    Convert pnsea OHLC output into a DataFrame with at least:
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

    # Normalize column casing/aliases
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


def scan_fo_universe(
    universe: dict[str, Any] | None = None,
    *,
    max_workers: int = 3,
    ohlc_interval: str = "5m",
    ohlc_lookback: int = 1500,
    macd_filter: bool = False,
    include_macd_in_score: bool = False,
    per_symbol_delay_seconds: float = 0.3,
) -> dict[str, Any]:
    """
    Stable scan:
      - nselib provides F&O symbol list
      - pnsea provides live data + OHLC for indicators
      - per-symbol failures never crash the scan
      - no option chain / PCR
    """
    scan_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    t0 = time.perf_counter()
    uni = universe if universe is not None else load_fo_universe()
    symbols: list[str] = [str(s).strip().upper() for s in (uni.get("equities") or []) if str(s).strip()]
    indices: list[str] = [str(s).strip().upper() for s in (uni.get("indices") or []) if str(s).strip()]

    if not symbols:
        return {"results": [], "meta": {"error": "empty_universe", "elapsed_seconds": 0.0}, "scan_meta": {"scan_time": scan_time}}

    # Frontend-configurable strategy settings
    cfg = config_manager.get_config()
    rsi_enabled = bool(cfg.get("rsi", {}).get("enabled", True))
    rsi_call_th = float(cfg.get("rsi", {}).get("call_threshold", 65))
    rsi_put_th = float(cfg.get("rsi", {}).get("put_threshold", 35))

    ema_enabled = bool(cfg.get("ema", {}).get("enabled", True))
    ema_short = int(cfg.get("ema", {}).get("short", 20))
    ema_long = int(cfg.get("ema", {}).get("long", 50))

    vol_enabled = bool(cfg.get("volume", {}).get("enabled", True))
    vol_min = int(cfg.get("volume", {}).get("min_volume", 100000))
    iv_cfg = cfg.get("iv_filter", {}) or {}
    iv_enabled = bool(iv_cfg.get("enabled", True))
    iv_min = float(iv_cfg.get("min_iv", 50))
    gap_cfg = cfg.get("gap_filter", {}) or {}
    gap_enabled = bool(gap_cfg.get("enabled", True))
    gap_lookback_days = max(1, min(4, int(gap_cfg.get("lookback_days", 1))))
    ftw_cfg = cfg.get("fifty_two_week_filter", {}) or {}
    ftw_enabled = bool(ftw_cfg.get("enabled", True))
    ftw_threshold_pct = float(ftw_cfg.get("threshold_pct", 2))

    # Index scanning (separate, lightweight)
    index_out = scan_indices(
        indices,
        max_workers=2,
        gap_lookback_days=gap_lookback_days,
        ohlc_interval=ohlc_interval,
        ohlc_lookback=ohlc_lookback,
        rsi_enabled=rsi_enabled,
        rsi_call_threshold=rsi_call_th,
        rsi_put_threshold=rsi_put_th,
        ema_enabled=ema_enabled,
        ema_short=ema_short,
        ema_long=ema_long
    )
    index_results = index_out.get("results") or []
    for r in index_results:
        if isinstance(r, dict):
            r["scan_time"] = scan_time

    workers = max(1, min(int(max_workers), 3))
    scanned = 0
    skipped_no_live = 0
    skipped_no_ohlc = 0
    errors = 0
    opportunities: list[dict[str, Any]] = []

    def _latest_scalar(df: pd.DataFrame, col: str) -> float | None:
        try:
            if col not in df.columns or df.empty:
                return None
            v = df[col].iloc[-1]
            try:
                # Some pipelines produce 1-element Series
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

    def _make_opportunity(
        sym: str,
        *,
        side: str,
        price: float,
        volume: int,
        rsi: float,
        ema20: float,
        ema50: float,
        today_open: float | None,
        yesterday_open: float | None,
        yesterday_close: float | None,
        yahoo_fetch_time: str | None,
        high_52: float | None,
        low_52: float | None,
        pct_from_high: float | None,
        pct_from_low: float | None,
        opt_data: dict = None
    ) -> dict:
        scan_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        score_raw = 0.0
        if side == "CALL":
            score_raw += (rsi - 65.0)
            score_raw += (price - ema20)
        elif side == "PUT":
            score_raw += (35.0 - rsi)
            score_raw += (ema20 - price)
        
        atm = get_atm_strike(sym, float(price))
        if opt_data and "strike" in opt_data:
            atm = opt_data["strike"]
            
        underlying_details = None
        try:
            underlying_details = data_manager.get_instrument_details(sym)
        except Exception as e:
            logging.warning(f"Failed to get underlying details for {sym}: {e}")
            
        print(f"{sym} -> Price: {float(price)} -> ATM: {atm}")
        
        return {
            "symbol": sym,
            "signal": side,
            "price": float(price),
            "volume": int(volume),
            "rsi": float(rsi),
            "ema20": float(ema20),
            "ema50": float(ema50),
            "score_raw": float(score_raw),
            "scan_time": scan_time,
            "iv": opt_data.get("iv") if opt_data else None,
            "oi": opt_data.get("oi") if opt_data else None,
            "option_volume": opt_data.get("volume") if opt_data else None,
            "expiry": opt_data.get("weekly_expiry") if opt_data else None,
            "weekly_expiry": opt_data.get("weekly_expiry") if opt_data else None,
            "monthly_expiry": opt_data.get("monthly_expiry") if opt_data else None,
            "type": "CE" if side == "CALL" else "PE" if side == "PUT" else None,
            "option_symbol": opt_data.get("symbol") if opt_data else None,
            "premium": opt_data.get("premium") if opt_data else None,
            "lot_size": opt_data.get("lot_size") if opt_data else None,
            "option_instrument_token": opt_data.get("instrument_token") if opt_data else None,
            "option_exchange": opt_data.get("exchange") if opt_data else None,
            "underlying_instrument_token": underlying_details.get("instrument_token") if underlying_details else None,
            "underlying_exchange": underlying_details.get("exchange") if underlying_details else None,
            "underlying_tradingsymbol": underlying_details.get("tradingsymbol") if underlying_details else None,
            "today_open": today_open,
            "yesterday_open": yesterday_open,
            "yesterday_close": yesterday_close,
            "yahoo_fetch_time": yahoo_fetch_time,
            "high_52": high_52,
            "low_52": low_52,
            "pct_from_high": pct_from_high,
            "pct_from_low": pct_from_low,
            # Keep legacy fields so existing frontend doesn't break.
            "segment": "equity",
            "spot_price": float(price),
            "strike_price": int(atm),
        }

    def _job(sym: str) -> dict[str, Any] | None:
        nonlocal scanned, skipped_no_live, skipped_no_ohlc, errors
        try:
            # Throttle network/WAF load; with 2-3 workers this stays stable.
            if per_symbol_delay_seconds and per_symbol_delay_seconds > 0:
                time.sleep(float(per_symbol_delay_seconds))

            data = data_manager.get_live_data(sym)
            if not data:
                print(f"REJECTED {sym}: No live data from any source.")
                skipped_no_live += 1
                return None

            raw_ohlc = data_manager.get_live_ohlc(sym, interval=ohlc_interval, lookback=ohlc_lookback)
            df = _coerce_ohlc_df(raw_ohlc)
            if df is None:
                print(f"REJECTED {sym}: Failed to coerce OHLC data or empty dataframe.")
                skipped_no_ohlc += 1
                return None
            daily_df = data_manager.get_recent_daily_ohlc(sym, period="7d")
            yahoo_fetch_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            today_open, yesterday_open, yesterday_close = _extract_gap_ohlc(daily_df)
            print(f"{sym}: TO={today_open}, YO={yesterday_open}, YC={yesterday_close}")
            levels_52w = data_manager.get_52_week_levels(sym)

            df = calculate_indicators(df)
            price = None
            try:
                if data.get("price") is not None:
                    price = float(data["price"])
            except Exception:
                price = None
            if price is None:
                price = _latest_scalar(df, "Close")
            if price is None:
                print(f"REJECTED {sym}: Could not determine current price.")
                scanned += 1
                return None

            volume_val = data.get("volume")
            if volume_val is None and "Volume" in df.columns and not df["Volume"].dropna().empty:
                try:
                    volume_val = int(float(df["Volume"].iloc[-1]))
                except Exception:
                    volume_val = None
            try:
                volume_int = int(volume_val) if volume_val is not None else 0
            except Exception:
                volume_int = 0

            # Required strategy conditions (fixed, not config-driven)
            # EMA spans are configurable via frontend config. If different from 20/50,
            # compute on the fly from Close.
            if ema_short == 20:
                ema_s = _latest_scalar(df, "EMA20")
            else:
                try:
                    ema_s = float(df["Close"].ewm(span=ema_short).mean().iloc[-1])
                except Exception:
                    ema_s = None

            if ema_long == 50:
                ema_l = _latest_scalar(df, "EMA50")
            else:
                try:
                    ema_l = float(df["Close"].ewm(span=ema_long).mean().iloc[-1])
                except Exception:
                    ema_l = None

            rsi = _latest_scalar(df, "RSI")
            if (ema_s is None or ema_l is None) and ema_enabled:
                print(f"REJECTED {sym}: EMA enabled but calculation failed (s={ema_s}, l={ema_l}).")
                scanned += 1
                return None
            if rsi is None and rsi_enabled:
                print(f"REJECTED {sym}: RSI enabled but calculation failed.")
                scanned += 1
                return None

            if vol_enabled and volume_int < vol_min:
                print(f"REJECTED {sym}: Volume too low ({volume_int} < {vol_min}).")
                scanned += 1
                return None

            side: str | None = None
            trend_ok_call = (not ema_enabled) or (price > float(ema_s) > float(ema_l))
            trend_ok_put = (not ema_enabled) or (price < float(ema_s) < float(ema_l))

            rsi_ok_call = (not rsi_enabled) or (float(rsi) > float(rsi_call_th))
            rsi_ok_put = (not rsi_enabled) or (float(rsi) < float(rsi_put_th))

            if trend_ok_call and rsi_ok_call:
                side = "CALL"
            elif trend_ok_put and rsi_ok_put:
                side = "PUT"

            if side is None:
                print(f"REJECTED {sym}: Trend/RSI conditions not met. (Price={price}, EMA20={ema_s}, EMA50={ema_l}, RSI={rsi})")
                scanned += 1
                return None
            if gap_enabled:
                if today_open is None or yesterday_open is None or yesterday_close is None:
                    print(f"REJECTED {sym}: Gap filter enabled but missing daily OHLC values.")
                    scanned += 1
                    return None
                if not _passes_gap_continuation(daily_df, side, gap_lookback_days):
                    print(f"REJECTED {sym}: Failed gap continuation filter (side={side}).")
                    scanned += 1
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
            print(f"{sym}: 52WH={high_52}, 52WL={low_52}, CMP={float(price)}")

            if ftw_enabled:
                if high_52 is None or low_52 is None:
                    print(f"REJECTED {sym}: 52W filter enabled but missing 52W high/low.")
                    scanned += 1
                    return None
                near_high = float(price) >= (float(high_52) * (1.0 - float(ftw_threshold_pct) / 100.0))
                near_low = float(price) <= (float(low_52) * (1.0 + float(ftw_threshold_pct) / 100.0))
                if side == "CALL" and not near_high:
                    print(f"REJECTED {sym}: Not near 52W high for CALL ({price} vs {high_52}).")
                    scanned += 1
                    return None
                if side == "PUT" and not near_low:
                    print(f"REJECTED {sym}: Not near 52W low for PUT ({price} vs {low_52}).")
                    scanned += 1
                    return None

            pcr_cfg = cfg.get("pcr", {})
            pcr_enabled = bool(pcr_cfg.get("enabled", False))
            if pcr_enabled:
                if hasattr(data_manager, "kite_fetcher") and data_manager.kite_fetcher:
                    pcr_data = data_manager.kite_fetcher.get_pcr(sym)
                    if pcr_data:
                        opcr = pcr_data.get("overall_pcr", 1.0)
                        ipcr = pcr_data.get("intraday_pcr", 1.0)
                        
                        min_call = float(pcr_cfg.get("min_call_pcr", 0.8))
                        max_put = float(pcr_cfg.get("max_put_pcr", 1.2))
                        
                        if side == "CALL":
                            if opcr < min_call and ipcr < min_call:
                                print(f"REJECTED {sym}: PCR {opcr:.2f}/{ipcr:.2f} below call threshold {min_call}")
                                scanned += 1
                                return None
                        elif side == "PUT":
                            if opcr > max_put and ipcr > max_put:
                                print(f"REJECTED {sym}: PCR {opcr:.2f}/{ipcr:.2f} above put threshold {max_put}")
                                scanned += 1
                                return None

            scanned += 1
            
            opt_data = None
            try:
                opt_data = data_manager.get_option_data(sym, side, float(price))
            except Exception as oe:
                logging.warning(f"Failed to fetch option data for {sym}: {oe}")
                
            if not opt_data or not opt_data.get("symbol"):
                print(f"REJECTED {sym}: No option data available.")
                scanned += 1
                return None
                
            return _make_opportunity(
                sym,
                side=side,
                price=float(price),
                volume=int(volume_int),
                rsi=float(rsi),
                ema20=float(ema_s if ema_s is not None else _latest_scalar(df, "EMA20") or 0.0),
                ema50=float(ema_l if ema_l is not None else _latest_scalar(df, "EMA50") or 0.0),
                today_open=today_open,
                yesterday_open=yesterday_open,
                yesterday_close=yesterday_close,
                yahoo_fetch_time=yahoo_fetch_time,
                high_52=high_52,
                low_52=low_52,
                pct_from_high=pct_from_high,
                pct_from_low=pct_from_low,
                opt_data=opt_data,
            )
        except Exception as e:
            errors += 1
            logging.exception(f"scan_symbol failed for {sym}: {e}")
            return None

    if workers == 1:
        for sym in symbols:
            row = _job(sym)
            if row:
                opportunities.append(row)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_job, sym): sym for sym in symbols}
            for fut in as_completed(futs):
                sym = futs[fut]
                try:
                    row = fut.result()
                except Exception as e:
                    errors += 1
                    logging.exception(f"worker crash for {sym}: {e}")
                    continue
                if row:
                    opportunities.append(row)

    # Normalize score to 0..1 for stable frontend ranking, but keep score_raw for debugging.
    raw_scores = [float(r.get("score_raw") or 0.0) for r in opportunities]
    norm_scores = _normalize_confidence(raw_scores)
    for r, s in zip(opportunities, norm_scores):
        r["score"] = float(s)

    opportunities.sort(key=lambda r: float(r.get("score") or 0.0), reverse=True)
    top_opportunities = opportunities[:10]

    # --- Combine STOCK + INDEX into top10 opportunities (frontend table) ---
    def compute_score(row: dict[str, Any]) -> float:
        """
        Simple ranking score (higher = better), per user spec.
        Uses RSI if present, else defaults to 50.
        """
        try:
            signal = str(row.get("signal") or "").upper()
            rsi = row.get("rsi", 50)
            try:
                rsi_f = float(rsi)
            except Exception:
                rsi_f = 50.0

            score = 0.0
            if signal == "CALL":
                score += (rsi_f - 50.0)
            elif signal == "PUT":
                score += (50.0 - rsi_f)
            return float(score)
        except Exception:
            return 0.0

    stock_rows: list[dict[str, Any]] = list(top_opportunities)
    index_rows: list[dict[str, Any]] = list(index_results)

    for r in stock_rows:
        r["opportunity_type"] = "STOCK"
        if r.get("confidence") is None:
            # Prefer the already-computed normalized score when available.
            r["confidence"] = float(r.get("score") or 0.0)

    for r in index_rows:
        r["opportunity_type"] = "INDEX"
        if r.get("confidence") is None:
            # Use score_raw if already computed in index_scanner, else fallback
            raw = r.get("score_raw")
            if raw is not None:
                r["confidence"] = max(0.0, round(float(raw) / 50.0, 4))
            else:
                r["confidence"] = compute_score(r)

    # Enrich with NSE option snapshot (ATM CE/PE), with per-symbol chain cache in fetcher.
    for r in (stock_rows + index_rows):
        # Skip if already enriched by Zerodha option data (premium already set)
        if r.get("premium") is not None:
            continue
        try:
            sym = str(r.get("symbol") or "").strip().upper()
            strike = r.get("strike_price")
            sig = str(r.get("signal") or "").strip().upper()
            if not sym or strike is None or sig not in ("CALL", "PUT"):
                continue
            premium_data = fetch_nse_option_data(sym, strike, sig)
            if not premium_data:
                continue

            # Keep legacy premium_price field so existing frontend paths still work.
            r.update(premium_data)
            r["premium_price"] = premium_data.get("premium")
            r["option_type"] = premium_data.get("option_type") or ("CE" if sig == "CALL" else "PE")
            r["type"] = r["option_type"]
        except Exception:
            continue

    if iv_enabled:
        filtered_stock_rows: list[dict[str, Any]] = []
        filtered_index_rows: list[dict[str, Any]] = []
        for row in stock_rows:
            sym = str(row.get("symbol") or "")
            iv = row.get("iv")
            if iv is None:
                print(f"IV unavailable (NSE) for {sym}; keeping row")
                filtered_stock_rows.append(row)
                continue
            iv_f = float(iv)
            if iv_f <= iv_min:
                print(f"Filtered by IV: {sym}")
                continue
            filtered_stock_rows.append(row)
        for row in index_rows:
            sym = str(row.get("symbol") or "")
            iv = row.get("iv")
            if iv is None:
                print(f"IV unavailable (NSE) for {sym}; keeping row")
                filtered_index_rows.append(row)
                continue
            iv_f = float(iv)
            if iv_f <= iv_min:
                print(f"Filtered by IV: {sym}")
                continue
            filtered_index_rows.append(row)
        stock_rows = filtered_stock_rows
        index_rows = filtered_index_rows

    all_opportunities = stock_rows + index_rows
    all_opportunities.sort(key=lambda x: float(x.get("confidence") or 0.0), reverse=True)
    top10 = all_opportunities[:10]

    print("Total opportunities:", len(all_opportunities))
    print("Top 10:", top10)
    print("TOP10 GENERATED:", top10)

    elapsed = time.perf_counter() - t0
    meta = {
        "elapsed_seconds": round(elapsed, 2),
        "equity_universe_size": len(symbols),
        "index_universe_size": len(indices),
        "symbols_scanned": scanned,
        "symbols_skipped_no_live": skipped_no_live,
        "symbols_skipped_no_ohlc": skipped_no_ohlc,
        "symbol_errors": errors,
        "parallel_workers": workers,
        "active_conditions": config_manager.get_active_conditions_summary(),
        "strategy_config": config_manager.get_config(),
        "data_layer": {"live": "pnsea", "universe": "nselib+nse_fallback"},
        "scan_throttle_seconds": float(per_symbol_delay_seconds),
        "index_scan": index_out.get("meta"),
    }

    print(f"Scan completed at {scan_time}")
    return {
        "index_opportunities": index_rows,
        "stock_opportunities": stock_rows,
        "top10": top10,
        "meta": meta,
        "scan_meta": {"scan_time": scan_time},
    }


def scan_market(symbols, is_index: bool = False) -> dict[str, Any]:
    """
    Backwards-compatible wrapper.

    In the new architecture, scanning is equity-only and uses pnsea+nselib.
    """
    if isinstance(symbols, dict):
        equities = list(symbols.keys())
    elif isinstance(symbols, (list, tuple, set)):
        equities = list(symbols)
    else:
        equities = []
    return scan_fo_universe({"equities": equities, "meta": {"source": "scan_market"}})
