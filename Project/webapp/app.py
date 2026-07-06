"""
Dashboard: run scan and show stats + opportunities.
Start:  python -m webapp.app
Open:   http://<host>:<port>
"""

from __future__ import annotations

import logging
import time
import traceback

import os
from datetime import datetime, timedelta
from flask import Flask, jsonify, render_template, request, redirect, session, url_for
from kiteconnect import KiteConnect
from dotenv import load_dotenv
import numpy as np
import pandas as pd
import yfinance as yf

from data.scan_log import snapshot as scan_snapshot
from fo_universe import load_fo_universe
from scanner.scanner import scan_fo_universe
from config_manager import config_manager
from backtest.engine import run_backtest
from backtest.report import generate_trade_report
from data.data_manager import data_manager
from data.kite_fetcher import KiteFetcher
from webapp.auto_scanner import auto_scanner

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False


class NumpyEncoder(app.json_provider_class):
    """Extend Flask's JSON provider to handle numpy types."""
    def dumps(self, obj, **kwargs):
        return super().dumps(obj, **kwargs)

    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def _sanitize(obj):
    """Recursively convert numpy scalars to Python native types."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


app.json_provider_class = NumpyEncoder
app.json = NumpyEncoder(app)

# Load environment variables from both the project root and backend api folder if present.
load_dotenv()
dotenv_path = os.path.join(os.path.dirname(__file__), "..", "backend", "api", ".env")
if os.path.exists(dotenv_path):
    load_dotenv(dotenv_path)

# Flask Session Configuration
app.secret_key = os.getenv("SECRET_KEY", "fallback-secret")

# Zerodha / Kite Configuration
KITE_API_KEY = os.getenv("KITE_API_KEY", os.getenv("ZERODHA_API_KEY"))
KITE_API_SECRET = os.getenv("KITE_API_SECRET", os.getenv("ZERODHA_API_SECRET"))

_CHART_CACHE_TTL_SECONDS = 30.0
_chart_cache: dict[str, tuple[float, dict]] = {}

_YF_SYMBOL_MAP = {
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
    "MIDCPNIFTY": "NIFTY_MIDCAP_SELECT.NS",
}


def _to_yf_symbol(symbol: str) -> str:
    sym = str(symbol or "").strip().upper()
    if sym in _YF_SYMBOL_MAP:
        return _YF_SYMBOL_MAP[sym]
    if sym.startswith("^") or "." in sym:
        return sym
    return f"{sym}.NS"


def _serialize_row(r: dict) -> dict:
    out = {
        "symbol": r.get("symbol"),
        "segment": r.get("segment"),
        "signal": r.get("signal"),
        "spot_price": r.get("spot_price"),
        "price": r.get("price") if r.get("price") is not None else r.get("spot_price"),
        "volume": r.get("volume"),
        "rsi": r.get("rsi"),
        "ema20": r.get("ema20"),
        "ema50": r.get("ema50"),
        "score": r.get("score"),
        "option_type": r.get("option_type") or (r.get("type") if r.get("type") in ("CE", "PE") else None),
        "confidence": r.get("confidence"),
        "selected_iv": r.get("selected_iv"),
        "iv": r.get("iv"),
        "oi": r.get("oi"),
        "option_volume": r.get("option_volume"),
        "strike_price": r.get("strike_price"),
        "atm_strike": r.get("atm_strike"),
        "type": r.get("type"),
        "option_symbol": r.get("option_symbol"),
        "lot_size": r.get("lot_size"),
        "premium": r.get("premium") if r.get("premium") is not None else r.get("premium_price"),
        "premium_price": r.get("premium_price"),
        "total_contract_value": r.get("total_contract_value"),
        "pcr": r.get("pcr"),
        "expiry": r.get("expiry"),
        "weekly_expiry": r.get("weekly_expiry"),
        "monthly_expiry": r.get("monthly_expiry"),
        "time": r.get("strike_time") or r.get("timestamp") or "—",
        "scan_time": r.get("scan_time"),
        "yahoo_fetch_time": r.get("yahoo_fetch_time"),
        "yahoo_option_debug": r.get("yahoo_option_debug"),
        "today_open": r.get("today_open"),
        "yesterday_open": r.get("yesterday_open"),
        "yesterday_close": r.get("yesterday_close"),
        "high_52": r.get("high_52"),
        "low_52": r.get("low_52"),
        "pct_from_high": r.get("pct_from_high"),
        "pct_from_low": r.get("pct_from_low"),
        "option_instrument_token": r.get("option_instrument_token"),
        "option_exchange": r.get("option_exchange"),
        "underlying_instrument_token": r.get("underlying_instrument_token"),
        "underlying_exchange": r.get("underlying_exchange"),
        "underlying_tradingsymbol": r.get("underlying_tradingsymbol"),
    }
    if r.get("raw_score") is not None:
        out["raw_score"] = r["raw_score"]
    if r.get("score_raw") is not None:
        out["score_raw"] = r["score_raw"]
    if r.get("premium_source"):
        out["premium_source"] = r["premium_source"]
    return out


@app.route("/")
def index():
    return render_template("index.html")


@app.get("/api/symbols")
def get_symbols():
    """Get all available indices and F&O equities."""
    try:
        universe = load_fo_universe()
        indices = universe.get("indices", [])
        equities = universe.get("equities", [])
        return jsonify({
            "ok": True,
            "indices": sorted(indices),
            "equities": sorted(equities)
        })
    except Exception as e:
        return jsonify({
            "ok": False,
            "error": "Failed to load symbols",
            "detail": str(e)
        }), 500


@app.get("/api/last-scans")
def last_scans():
    """
    Latest recorded Yahoo Finance vs NSE fetch instants (UTC ISO + IST display).
    """
    payload = scan_snapshot(include_history=True, history_limit=60)
    return jsonify({"ok": True, **payload})


@app.get("/api/config")
def get_config():
    """Get current strategy configuration."""
    try:
        config = config_manager.get_config()
        return jsonify({
            "ok": True,
            "config": config,
            "active_conditions": config_manager.get_active_conditions_summary()
        })
    except Exception as e:
        return jsonify({
            "ok": False,
            "error": "Failed to get configuration",
            "detail": str(e)
        }), 500


@app.post("/api/config")
def update_config():
    """Update strategy configuration."""
    try:
        new_config = request.get_json()
        if not new_config:
            return jsonify({
                "ok": False,
                "error": "No configuration data provided"
            }), 400
        
        success = config_manager.update_config(new_config)
        if success:
            return jsonify({
                "ok": True,
                "message": "Configuration updated successfully",
                "config": config_manager.get_config(),
                "active_conditions": config_manager.get_active_conditions_summary()
            })
        else:
            return jsonify({
                "ok": False,
                "error": "Failed to update configuration"
            }), 500
    except Exception as e:
        return jsonify({
            "ok": False,
            "error": "Failed to update configuration",
            "detail": str(e)
        }), 500


@app.post("/api/scan")
def api_scan():
    try:
        # Check for Zerodha session
        access_token = session.get("zerodha_access_token")
        kite_fetcher = None
        if KITE_API_KEY and access_token:
            kite_fetcher = KiteFetcher(api_key=KITE_API_KEY, access_token=access_token)
            data_manager.set_kite_fetcher(kite_fetcher)
            print("Using Zerodha Kite API for scanning")
        else:
            data_manager.set_kite_fetcher(None) # Reset if not logged in

        universe = load_fo_universe()
        if not universe.get("equities") and not universe.get("indices"):
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": "F&O universe empty.",
                        "detail": "Local equity universe did not load (check `nifty500.csv`).",
                    }
                ),
                503,
            )

        scan_out = scan_fo_universe(universe)
        index_rows = scan_out.get("index_opportunities") or []
        stock_rows = scan_out.get("stock_opportunities") or []
        top10 = scan_out.get("top10") or []

        return jsonify(
            {
                "ok": True,
                "telemetry": scan_snapshot(include_history=False),
                "universe": universe.get("meta"),
                "meta": scan_out["meta"],
                "scan_meta": scan_out.get("scan_meta", {}),
                "index_opportunities": [_serialize_row(r) for r in index_rows],
                "stock_opportunities": [_serialize_row(r) for r in stock_rows],
                "top10": [_serialize_row(r) for r in top10],
            }
        )
    except Exception:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": "Scan failed.",
                    "detail": traceback.format_exc(),
                }
            ),
            500,
        )


@app.get("/api/chart/<path:symbol>")
def api_chart(symbol: str):
    try:
        sym = str(symbol or "").strip().upper()
        if not sym:
            return jsonify({"ok": False, "error": "Invalid symbol"}), 400

        req_interval = str(request.args.get("interval") or "5m").strip().lower()
        interval_map = {"5m": "5m", "15m": "15m", "30m": "30m"}
        if req_interval not in interval_map:
            return jsonify({"ok": False, "error": "Invalid interval"}), 400

        cache_key = f"{sym}|{req_interval}"
        cached = _chart_cache.get(cache_key)
        if cached and (time.time() - float(cached[0])) <= _CHART_CACHE_TTL_SECONDS:
            return jsonify({"ok": True, **cached[1]})

        # Check if logged into Zerodha Kite
        access_token = session.get("zerodha_access_token")
        hist = None
        using_kite = False

        if KITE_API_KEY and access_token:
            try:
                # Instantiate KiteFetcher and fetch last 7 days to get 5 trading days
                from datetime import datetime, timedelta
                kite_fetcher = KiteFetcher(api_key=KITE_API_KEY, access_token=access_token)
                to_date = datetime.now()
                from_date = to_date - timedelta(days=7)
                df = kite_fetcher.get_historical_ohlc(
                    symbol=sym,
                    interval=req_interval,
                    from_date=from_date,
                    to_date=to_date
                )
                if df is not None and not df.empty:
                    hist = df
                    using_kite = True
                    # Print debug log to terminal
                    print(f"DEBUG: Successfully fetched historical chart from Zerodha Kite for {sym} ({req_interval})")
            except Exception as e:
                logging.warning(f"Failed to fetch historical data from Kite for {sym}: {e}")

        # Fallback to Yahoo Finance if not fetched via Kite
        if hist is None or hist.empty:
            yf_symbol = _to_yf_symbol(sym)
            ticker = yf.Ticker(yf_symbol)
            hist = ticker.history(period="5d", interval=interval_map[req_interval])
            if hist is None or hist.empty:
                return jsonify({"ok": False, "error": "Unable to load chart"}), 404

        hist = hist.copy()
        hist["EMA20"] = hist["Close"].ewm(span=20).mean()
        hist["EMA50"] = hist["Close"].ewm(span=50).mean()

        def _ts(v) -> int | None:
            try:
                return int(v.timestamp())
            except Exception:
                return None

        candles = []
        ema20 = []
        ema50 = []
        volume = []
        for idx, row in hist.iterrows():
            t = _ts(idx)
            if t is None:
                continue
            o = float(row["Open"]) if pd.notna(row["Open"]) else None
            h = float(row["High"]) if pd.notna(row["High"]) else None
            l = float(row["Low"]) if pd.notna(row["Low"]) else None
            c = float(row["Close"]) if pd.notna(row["Close"]) else None
            v = float(row["Volume"]) if pd.notna(row["Volume"]) else None
            e20 = float(row["EMA20"]) if pd.notna(row["EMA20"]) else None
            e50 = float(row["EMA50"]) if pd.notna(row["EMA50"]) else None
            if None in (o, h, l, c):
                continue
            candles.append({"time": t, "open": o, "high": h, "low": l, "close": c})
            if e20 is not None:
                ema20.append({"time": t, "value": e20})
            if e50 is not None:
                ema50.append({"time": t, "value": e50})
            if v is not None:
                color = "rgba(46, 204, 113, 0.6)" if c >= o else "rgba(255, 77, 79, 0.6)"
                volume.append({"time": t, "value": v, "color": color})

        payload = {
            "symbol": sym,
            "yf_symbol": yf_symbol,
            "interval": req_interval,
            "candles": candles,
            "ema20": ema20,
            "ema50": ema50,
            "volume": volume,
        }
        _chart_cache[cache_key] = (time.time(), payload)
        return jsonify({"ok": True, **payload})
    except Exception:
        logging.exception(f"chart api failed for {symbol}")
        return jsonify({"ok": False, "error": "Unable to load chart"}), 500


# Backtest API endpoints
@app.get("/api/backtest/run")
def api_run_backtest():
    """Run backtest on specified symbols and date range."""
    try:
        print(f"\n=== BACKTEST API CALLED ===")
               # Get parameters
        symbols = request.args.getlist("symbols")
        start_date = request.args.get("start_date")
        end_date = request.args.get("end_date")
        confidence_filter = float(request.args.get("confidence_filter", 0.1))
        exit_reduction_candles = int(request.args.get("exit_reduction_candles", 3))
        cooldown_candles = int(request.args.get("cooldown_candles", 5))
        interval = request.args.get("interval", "5m")
        strategy_type = request.args.get("strategy_type", "default")
        stop_loss_type = request.args.get("stop_loss_type", "candle")
        stop_loss_candle = int(request.args.get("stop_loss_candle", 15))
        stop_loss_pct = float(request.args.get("stop_loss_pct", 10.0))
        
        # Parse EMA Crossover intervals
        ema_entry_interval = request.args.get("ema_entry_interval", "30m")
        ema_exit_interval = request.args.get("ema_exit_interval", "15m")
        
        # Parse Entry settings
        rsi_enabled = request.args.get("rsi_enabled", "true").lower() == "true"
        rsi_call_threshold = float(request.args.get("rsi_call_threshold", 50))
        rsi_put_threshold = float(request.args.get("rsi_put_threshold", 50))
        
        ema_enabled = request.args.get("ema_enabled", "true").lower() == "true"
        ema_short = int(request.args.get("ema_short", 20))
        ema_long = int(request.args.get("ema_long", 50))
        
        volume_enabled = request.args.get("volume_enabled", "true").lower() == "true"
        min_volume = int(request.args.get("min_volume", 100000))
        
        trend_enabled = request.args.get("trend_enabled", "true").lower() == "true"
        macd_filter_enabled = request.args.get("macd_filter_enabled", "true").lower() == "true"

        # Parse Exit settings
        exit_mode = request.args.get("exit_mode", "percentage")
        take_profit_pct = float(request.args.get("take_profit_pct", 20.0))
        ema_spread_reduction_enabled = request.args.get("ema_spread_reduction_enabled", "true").lower() == "true"

        initial_capital_raw = request.args.get("initial_capital")
        initial_capital = float(initial_capital_raw) if initial_capital_raw else None
        
        # Build custom strategy configuration dict
        strategy_config = {
            "rsi": {
                "enabled": rsi_enabled,
                "call_threshold": rsi_call_threshold,
                "put_threshold": rsi_put_threshold
            },
            "ema": {
                "enabled": ema_enabled,
                "short": ema_short,
                "long": ema_long
            },
            "volume": {
                "enabled": volume_enabled,
                "min_volume": min_volume
            },
            "trend": {
                "enabled": trend_enabled
            },
            "macd_filter_enabled": macd_filter_enabled
        }
        
        print(f"API Parameters:")
        print(f"- Symbols: {symbols}")
        print(f"- Start Date: {start_date}")
        print(f"- End Date: {end_date}")
        print(f"- Confidence Filter: {confidence_filter}")
        print(f"- Exit Reduction Candles: {exit_reduction_candles}")
        print(f"- Cooldown Candles: {cooldown_candles}")
        print(f"- Interval: {interval}")
        print(f"- Strategy Type: {strategy_type}")
        print(f"- Stop Loss Type: {stop_loss_type}")
        print(f"- Stop Loss Candle: {stop_loss_candle}")
        print(f"- Stop Loss Pct: {stop_loss_pct}")
        print(f"- Take Profit Pct: {take_profit_pct}")
        print(f"- EMA Spread Reduction Enabled: {ema_spread_reduction_enabled}")
        print(f"- Exit Mode: {exit_mode}")
        print(f"- Strategy Config: {strategy_config}")
        
        # If no symbols provided, use F&O universe
        if not symbols:
            print(f"No symbols provided, loading F&O universe...")
            universe = load_fo_universe()
            symbols = universe.get("equities", []) + universe.get("indices", [])
            print(f"Loaded {len(symbols)} symbols from universe")
            
        if not symbols:
            print(f"ERROR: No symbols available")
            return jsonify({
                "ok": False,
                "error": "No symbols provided and F&O universe is empty"
            }), 400
        
        # Check for Zerodha session
        access_token = session.get("zerodha_access_token")
        kite_fetcher = None
        if KITE_API_KEY and access_token:
            kite_fetcher = KiteFetcher(api_key=KITE_API_KEY, access_token=access_token)
            print("Using Zerodha Kite API for backtesting")
 
        # Run backtest
        print(f"Starting backtest execution...")
        results = run_backtest(
            symbols=symbols,
            start_date=start_date,
            end_date=end_date,
            confidence_filter=confidence_filter,
            exit_reduction_candles=exit_reduction_candles,
            kite_fetcher=kite_fetcher,
            interval=interval,
            strategy_type=strategy_type,
            stop_loss_type=stop_loss_type,
            stop_loss_candle=stop_loss_candle,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
            ema_spread_reduction_enabled=ema_spread_reduction_enabled,
            strategy_config=strategy_config,
            cooldown_candles=cooldown_candles,
            ema_entry_interval=ema_entry_interval,
            ema_exit_interval=ema_exit_interval,
            exit_mode=exit_mode,
            initial_capital=initial_capital,
        )
        results = _sanitize(results)
        
        if not results.get("success", True):
            return jsonify({
                "ok": False,
                "error": results.get("error", "Backtest failed"),
                "results": results,
            }), 500
        
        print(f"\n=== BACKTEST API RESULTS ===")
        print(f"Total trades: {len(results.get('trades', []))}")
        print(f"Metrics: {results.get('metrics', {})}")
        print(f"Report keys: {list(results.get('report', {}).keys())}")
        
        response_data = {
            "ok": True,
            "results": results
        }
        
        print(f"Returning response with {len(str(response_data))} characters")
        return jsonify(response_data)
        
    except Exception as e:
        print(f"ERROR in backtest API: {e}")
        logging.exception("Backtest API failed")
        return jsonify({
            "ok": False,
            "error": "Backtest failed",
            "detail": str(e)
        }), 500


@app.get("/api/backtest/results")
def api_get_backtest_results():
    """Get latest backtest results (placeholder for caching)."""
    try:
        print(f"\n=== BACKTEST RESULTS API CALLED ===")
        
        access_token = session.get("zerodha_access_token")
        kite_fetcher = None
        if KITE_API_KEY and access_token:
            kite_fetcher = KiteFetcher(api_key=KITE_API_KEY, access_token=access_token)
            
        # For now, run a quick backtest with default parameters
        default_symbols = ['RELIANCE', 'HDFCBANK']
        results = run_backtest(
            symbols=default_symbols,
            start_date=(datetime.now() - timedelta(days=3)).strftime('%Y-%m-%d'),
            end_date=datetime.now().strftime('%Y-%m-%d'),
            confidence_filter=0.5,  # Lower threshold for demo
            exit_reduction_candles=3,
            kite_fetcher=kite_fetcher
        )
        
        print(f"Generated {len(results.get('trades', []))} trades for demo")
        
        return jsonify({
            "ok": True,
            "results": results,
            "message": "Generated fresh backtest results (no caching implemented)"
        })
        
    except Exception as e:
        print(f"ERROR in backtest results API: {e}")
        return jsonify({
            "ok": False,
            "error": "Failed to retrieve backtest results",
            "detail": str(e)
        }), 500


@app.get("/api/backtest/metrics")
def api_get_backtest_metrics():
    """Get backtest metrics summary."""
    try:
        print(f"\n=== BACKTEST METRICS API CALLED ===")
        
        access_token = session.get("zerodha_access_token")
        kite_fetcher = None
        if KITE_API_KEY and access_token:
            kite_fetcher = KiteFetcher(api_key=KITE_API_KEY, access_token=access_token)
            
        # For now, run a quick backtest to get real metrics
        default_symbols = ['RELIANCE', 'HDFCBANK']
        results = run_backtest(
            symbols=default_symbols,
            start_date=(datetime.now() - timedelta(days=3)).strftime('%Y-%m-%d'),
            end_date=datetime.now().strftime('%Y-%m-%d'),
            confidence_filter=0.5,
            exit_reduction_candles=3,
            kite_fetcher=kite_fetcher
        )
        
        metrics = results.get('metrics', {})
        print(f"Generated metrics: {metrics}")
        
        return jsonify({
            "ok": True,
            "metrics": metrics,
            "message": "Generated fresh metrics (no caching implemented)"
        })
        
    except Exception as e:
        print(f"ERROR in backtest metrics API: {e}")
        return jsonify({
            "ok": False,
            "error": "Failed to retrieve backtest metrics",
            "detail": str(e)
        }), 500


@app.get("/api/backtest/export")
def api_export_backtest():
    """Export backtest results as CSV."""
    try:
        print(f"\n=== BACKTEST EXPORT API CALLED ===")
        
        # Get export format
        export_format = request.args.get("format", "csv")
        
        # Generate fresh backtest data for export
        default_symbols = ['RELIANCE.NS', 'HDFCBANK.NS']
        results = run_backtest(
            symbols=default_symbols,
            start_date=(datetime.now() - timedelta(days=3)).strftime('%Y-%m-%d'),
            end_date=datetime.now().strftime('%Y-%m-%d'),
            confidence_filter=0.5,
            exit_reduction_candles=3
        )
        
        trades = results.get('trades', [])
        print(f"Exporting {len(trades)} trades")
        
        if export_format == "csv":
            # Generate CSV content
            if not trades:
                csv_content = "No trades to export"
            else:
                headers = [
                    "Trade ID", "Symbol", "Signal", "Entry Time", "Exit Time", 
                    "Entry Price", "Exit Price", "PnL %", "Lot Size", "Profit/Loss Amount", "Status"
                ]
                csv_lines = [",".join(headers)]
                
                for i, trade in enumerate(trades, 1):
                    row = [
                        str(i),
                        str(trade.get("symbol", "")),
                        str(trade.get("signal", "")),
                        str(trade.get("entry_time", "") if trade.get("entry_time") else ""),
                        str(trade.get("exit_time", "") if trade.get("exit_time") else ""),
                        str(round(trade.get("entry_premium", trade.get("entry_price", 0)), 2)),
                        str(round(trade.get("exit_premium", trade.get("exit_price", 0)), 2)),
                        str(round(trade.get("pnl_percent", 0), 2)),
                        str(trade.get("lot_size", 1)),
                        str(round(trade.get("pnl_amount", 0), 2)),
                        str(trade.get("status", ""))
                    ]
                    csv_lines.append(",".join(row))
                
                csv_content = "\n".join(csv_lines)
            
            return jsonify({
                "ok": True,
                "format": "csv",
                "content": csv_content,
                "filename": f"backtest_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            })
        else:
            return jsonify({
                "ok": False,
                "error": f"Unsupported export format: {export_format}"
            }), 400
            
    except Exception as e:
        print(f"ERROR in backtest export API: {e}")
        return jsonify({
            "ok": False,
            "error": "Failed to export backtest results",
            "detail": str(e)
        }), 500


# --- Auto-Scan API Routes ---

@app.post("/api/auto-scan/start")
def api_auto_scan_start():
    """Start the auto-scanner with optional interval."""
    try:
        access_token = session.get("zerodha_access_token")
        from data.data_manager import data_manager
        from data.kite_fetcher import KiteFetcher
        if KITE_API_KEY and access_token:
            kite_fetcher = KiteFetcher(api_key=KITE_API_KEY, access_token=access_token)
            data_manager.set_kite_fetcher(kite_fetcher)
            print("Using Zerodha Kite API for auto scanning")
        else:
            data_manager.set_kite_fetcher(None)

        body = request.get_json(silent=True) or {}
        interval = float(body.get("interval_minutes", 5))
        result = auto_scanner.start(interval_minutes=interval)
        return jsonify(result)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.post("/api/auto-scan/stop")
def api_auto_scan_stop():
    """Stop the auto-scanner."""
    try:
        result = auto_scanner.stop()
        return jsonify(result)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.get("/api/auto-scan/status")
def api_auto_scan_status():
    """Get the current auto-scanner status."""
    try:
        result = auto_scanner.get_status()
        return jsonify(result)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.post("/api/telegram/subscribe")
def api_telegram_subscribe():
    """Subscribe a new Telegram Chat ID."""
    try:
        body = request.get_json(silent=True) or {}
        chat_id = body.get("chat_id")
        if not chat_id:
            return jsonify({"ok": False, "error": "chat_id is required"}), 400
        
        chat_id_str = str(chat_id).strip()
        from webapp.auto_scanner import add_subscriber
        success = add_subscriber(chat_id_str)
        if success:
            return jsonify({"ok": True, "message": "Successfully subscribed to alerts!"})
        else:
            return jsonify({"ok": False, "error": "Failed to save subscription"}), 500
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.get("/api/telegram/subscribers")
def api_telegram_subscribers():
    """Get the list of subscribed Telegram Chat IDs."""
    try:
        from webapp.auto_scanner import get_subscribers
        subs = get_subscribers()
        return jsonify({"ok": True, "subscribers": subs, "count": len(subs)})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

# --- Single Stock Search API Route ---

@app.get("/api/stock/<symbol>")
def api_get_stock_info(symbol):
    """Fetch real-time technical values and indicators for a single stock."""
    try:
        from data.data_manager import data_manager
        from indicators.indicators import calculate_indicators
        import pandas as pd
        import numpy as np
        
        sym = symbol.strip().upper()
        if not sym:
            return jsonify({"ok": False, "error": "Symbol is required"}), 400
            
        # Ensure we have Kite fetcher if access token is available
        access_token = session.get("zerodha_access_token")
        if KITE_API_KEY and access_token:
            from data.kite_fetcher import KiteFetcher
            kite_fetcher = KiteFetcher(api_key=KITE_API_KEY, access_token=access_token)
            data_manager.set_kite_fetcher(kite_fetcher)
            if hasattr(data_manager.kite_fetcher, "_ensure_instruments_loaded"):
                data_manager.kite_fetcher._ensure_instruments_loaded()
            
        # 1. Fetch 15m OHLC data (for entry conditions as per config)
        raw_ohlc = data_manager.get_live_ohlc(sym, interval="15m", lookback=1500)
        
        if raw_ohlc is None or len(raw_ohlc) < 3:
            return jsonify({"ok": False, "error": f"Not enough historical data for {sym}. Make sure the symbol is correct and it is an NSE equity or index."}), 400
            
        # Coerce df
        df = pd.DataFrame(raw_ohlc) if not isinstance(raw_ohlc, pd.DataFrame) else raw_ohlc.copy()
        if df.empty:
            return jsonify({"ok": False, "error": f"Empty data for {sym}"}), 400
            
        col_map = {str(c).strip().lower(): c for c in df.columns}
        c_close = None
        for n in ["close", "c", "price", "ltp"]:
            if n in col_map:
                c_close = col_map[n]
                break
                
        if not c_close:
            return jsonify({"ok": False, "error": f"No close price found for {sym}"}), 400
            
        df["Close"] = pd.to_numeric(df[c_close], errors="coerce")
        df = df.dropna(subset=["Close"])
        
        # Calculate indicators
        df = calculate_indicators(df, ema_short=20, ema_long=50)
        
        # Get last closed candle and live price
        last_row = df.iloc[-2]
        live_price = float(df.iloc[-1]["Close"])
        
        curr_ema20 = float(last_row.get("EMA20", 0))
        curr_ema50 = float(last_row.get("EMA50", 0))
        rsi = float(last_row.get("RSI", 50))
        macd = float(last_row.get("MACD", 0))
        
        # Determine Trend (Bullish if EMA20 > EMA50, else Bearish)
        trend = "Bullish" if curr_ema20 > curr_ema50 else "Bearish"
        if curr_ema20 == 0 or curr_ema50 == 0:
            trend = "Unknown"
            
        # 2. Fetch live data (Volume)
        try:
            live_data = data_manager.get_live_data(sym)
            volume = int(live_data.get("volume", 0)) if live_data else 0
        except:
            volume = 0
            
        if volume == 0:
            # Fallback to the total volume for the latest day from the 15m df
            try:
                latest_date = df.index[-1].date()
                volume = int(df[df.index.date == latest_date]["Volume"].sum())
            except Exception as e:
                print(f"Error calculating fallback volume: {e}")
            
        # 3. Fetch Option Data (IV, OI) for ATM Strike
        iv = None
        oi = None
        try:
            # Fetch CALL option to get IV/OI of ATM
            opt_data = data_manager.get_option_data(sym, "CALL", live_price)
            if opt_data:
                iv = opt_data.get("iv")
                oi = opt_data.get("oi")
        except:
            pass
            
        # 4. Fetch PCR
        overall_pcr = None
        intraday_pcr = None
        try:
            if hasattr(data_manager, "kite_fetcher") and data_manager.kite_fetcher:
                pcr_data = data_manager.kite_fetcher.get_pcr(sym)
                if pcr_data:
                    overall_pcr = pcr_data.get("overall_pcr")
                    intraday_pcr = pcr_data.get("intraday_pcr")
        except:
            pass
            
        # 5. Calculate Confidence Score (based on auto_scanner formula)
        eps = 1e-9
        macd_scaled = macd / max(abs(curr_ema50), eps)
        macd_term = abs(macd_scaled) * 800.0
        
        if trend == "Bullish":
            stack = max(0.0, (curr_ema20 - curr_ema50) / max(abs(curr_ema50), eps)) * 100.0
            rsi_push = max(0.0, rsi - 50.0)
            stretch = max(0.0, (live_price - curr_ema20) / max(abs(curr_ema20), eps)) * 100.0
            score_raw = rsi_push + 1.5 * stack + stretch + macd_term
        elif trend == "Bearish":
            stack = max(0.0, (curr_ema50 - curr_ema20) / max(abs(curr_ema50), eps)) * 100.0
            rsi_push = max(0.0, 50.0 - rsi)
            stretch = max(0.0, (curr_ema20 - live_price) / max(abs(curr_ema20), eps)) * 100.0
            score_raw = rsi_push + 1.5 * stack + stretch + macd_term
        else:
            score_raw = 0.0
            
        # Normalize arbitrarily for a single stock
        confidence = min(1.0, score_raw / 15.0) if score_raw > 0 else 0.0
        
        return jsonify({
            "ok": True,
            "data": {
                "symbol": sym,
                "price": live_price,
                "ema20": curr_ema20,
                "ema50": curr_ema50,
                "rsi": rsi,
                "macd": macd,
                "volume": volume,
                "trend": trend,
                "iv": iv,
                "oi": oi,
                "overall_pcr": overall_pcr,
                "intraday_pcr": intraday_pcr,
                "confidence": confidence
            }
        })

    except Exception as e:
        print(f"Error in stock search API: {e}")
        return jsonify({"ok": False, "error": str(e)}), 500


# --- AI Agent Chat Route ---

@app.post("/api/chat")
def api_chat():
    """Handle chat requests from the frontend AI agent using OpenRouter API."""
    import requests
    
    try:
        body = request.get_json(silent=True) or {}
        user_message = body.get("message", "").strip()
        history = body.get("history", [])
        
        if not user_message:
            return jsonify({"ok": False, "error": "Message is empty"}), 400

        openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
        if not openrouter_api_key:
            return jsonify({"ok": False, "error": "OpenRouter API Key is not configured in backend."}), 500

        # Comprehensive system prompt with full F&O trading knowledge
        system_prompt = (
            "You are F&O Agent — the built-in AI assistant for this F&O Scanner & Backtester application. "
            "You ONLY answer questions related to F&O (Futures & Options) trading, this application's features, and Indian stock market concepts. "
            "If someone asks anything completely unrelated to trading or this app, politely decline and redirect them. "
            "Use emojis to make responses attractive. Be concise, friendly, and always answer in the context of Indian F&O markets and this application.\n\n"

            "## CORE F&O TERMINOLOGY (always interpret in trading context):\n"
            "PCR (Put-Call Ratio): In this app, PCR ALWAYS means Put-Call Ratio — NEVER Polymerase Chain Reaction. "
            "PCR = Total Put OI / Total Call OI. PCR > 1.2 = more Puts = bearish. PCR < 0.8 = more Calls = bullish. "
            "Intraday PCR = today's ratio. Overall PCR = all expiry OI ratio. "
            "BUY CALL signal needs PCR >= 0.8. BUY PUT signal needs PCR <= 1.2.\n"

            "EMA (Exponential Moving Average): Trend-following indicator giving more weight to recent prices. "
            "App uses EMA20 (fast) and EMA50 (slow). EMA20 crosses ABOVE EMA50 = Bullish crossover = BUY CALL. "
            "EMA20 crosses BELOW EMA50 = Bearish crossover = BUY PUT. Entry uses 15-minute candles. Exit uses 5-minute candles.\n"

            "RSI (Relative Strength Index): Momentum oscillator (0-100). RSI > 50 = bullish = confirms BUY CALL. RSI < 50 = bearish = confirms BUY PUT. App uses RSI threshold of 50.\n"

            "MACD: Momentum indicator. MACD > 0 confirms BUY CALL. MACD < 0 confirms BUY PUT. Optional filter in this app.\n"

            "IV (Implied Volatility): Market expectation of future price movement of an option. Higher IV = more expensive options. Optional IV Filter skips high-IV stocks.\n"

            "OI (Open Interest): Total outstanding option contracts. Used to assess liquidity and trend strength.\n"

            "BUY CALL: Bullish strategy. Buy a CE (Call option) when you expect stock to go UP. Profit when price rises above strike.\n"

            "BUY PUT: Bearish strategy. Buy a PE (Put option) when you expect stock to go DOWN. Profit when price falls below strike.\n"

            "ATM (At-The-Money): Strike price closest to current spot price. This app always selects ATM strikes automatically.\n"

            "Premium: Cost of buying one lot of an option. PnL = (Exit Premium - Entry Premium) x Lot Size.\n"

            "Lot Size: Number of shares per F&O contract (e.g. NIFTY=25, BANKNIFTY=15, individual stocks vary).\n"

            "Expiry: Date when option expires. App uses Monthly expiry (last Thursday of the month).\n"

            "Confidence Score (0.0 to 1.0): App's proprietary trade ranking calculated from RSI momentum, EMA spread, price stretch, and MACD. Score 1.0 = strongest signal. Auto Live Scan only sends Telegram alerts for Confidence = 1.0.\n"

            "Stop Loss types in this app: (1) Percentage: Exit if option premium drops by X% (default 10%). "
            "(2) Candle: Exit if spot crosses low/high of entry candle. (3) EMA20: Exit if spot crosses EMA20.\n"

            "EMA Crossover Exit: Primary exit — opposite EMA crossover on 5-minute chart.\n"
            "EMA Spread Reduction: Secondary exit — gap between EMA20 and EMA50 narrows significantly.\n"
            "Intraday Close Exit: All trades force-exited at 3:15 PM IST daily.\n\n"

            "## APPLICATION FEATURES:\n"
            "1. Manual Scanner: One-time real-time scan of ~200+ NSE F&O stocks. Requires Zerodha login. Shows Signal, Confidence, EMA20, EMA50, RSI, IV, OI, Intraday PCR, Overall PCR, Strike, Premium, Lot Size, Expiry, and TradingView charts.\n"
            "2. Auto Live Scan: Runs every 1 minute during market hours (9:15 AM to 3:30 PM IST, Mon-Fri). Sends Telegram alert only when Confidence = 1.0. Tracks active trades in active_trades.json. Removes trade from active list immediately after exit to prevent duplicate alerts.\n"
            "3. Exit Detection: After entry, every minute checks: Stop Loss (10% premium drop), EMA Crossover Exit (5-minute chart), EMA Spread Reduction, Intraday Close at 3:15 PM. Sends Telegram exit alert with exit reason + PnL.\n"
            "4. Telegram Alerts: Subscribe via @khushi_fno_bot. Get Chat ID from @userinfobot. Entry alert contains: symbol, signal, spot price, strike, option symbol, expiry, premium, confidence, EMA, IV, OI, PCR, lot size, investment required. Exit alert contains: exit reason, exit premium, PnL%, net PnL in rupees after Rs.100 charges.\n"
            "5. Backtest Engine: Test strategy on historical data. Parameters: symbol, date range, interval (5m/15m/30m), stop loss type and %, take profit %, EMA entry/exit intervals, confidence filter, cooldown candles, initial capital. Output: trade log, win rate, total PnL, max drawdown, capital curve, Sharpe ratio.\n"
            "6. Zerodha Integration: Uses Kite Connect API. Login required daily (token expires midnight IST). Token auto-shared with background scanner via shared file.\n"
            "7. Config Panel: Toggle filters ON/OFF: RSI, EMA, Volume, Trend, IV, Gap, 52-Week, MACD.\n\n"

            "## STRICT RULES:\n"
            "- NEVER say PCR means Polymerase Chain Reaction. PCR = Put-Call Ratio ALWAYS.\n"
            "- NEVER explain RSI/EMA/MACD in a non-trading context.\n"
            "- NEVER answer questions unrelated to F&O trading or this app.\n"
            "- Always use Rs. for Indian currency.\n"
            "- Market hours: 9:15 AM to 3:30 PM IST, Monday-Friday only.\n"
            "- F&O universe in this app: ~200+ NSE F&O equities + NIFTY and BANKNIFTY indices."
        )

        messages = [{"role": "system", "content": system_prompt}]
        
        # Add conversation history (last 10 messages to save tokens)
        for msg in history[-10:]:
            messages.append({"role": msg.get("role", "user"), "content": msg.get("content", "")})
            
        messages.append({"role": "user", "content": user_message})

        # Call OpenRouter API
        # Using a reliable free model: meta-llama/llama-3-8b-instruct:free or google/gemini-2.5-flash-free
        # The user requested their specific key, so any free model on their account works.
        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {openrouter_api_key}",
                "HTTP-Referer": "http://localhost:5000",
                "X-Title": "F&O Scanner Agent",
                "Content-Type": "application/json"
            },
            json={
                "model": "openrouter/free",
                "messages": messages,
                "temperature": 0.7,
                "max_tokens": 500
            },
            timeout=15
        )
        
        if response.status_code == 200:
            data = response.json()
            reply = data["choices"][0]["message"]["content"]
            return jsonify({"ok": True, "reply": reply})
        else:
            return jsonify({"ok": False, "error": f"API Error: {response.status_code} {response.text}"}), 500

    except Exception as e:
        print(f"Chat API Error: {e}")
        return jsonify({"ok": False, "error": str(e)}), 500


# --- Zerodha Login Routes ---



@app.route("/login/zerodha")
def login_zerodha():
    """
    Route 1: Redirect user to Zerodha login page.
    Uses API key from environment variables.
    """
    if not KITE_API_KEY:
        return "Kite API Key not configured in environment", 500
    
    kite = KiteConnect(api_key=KITE_API_KEY)
    login_url = kite.login_url()
    # Redirecting to Zerodha OAuth page
    return redirect(login_url)


@app.route("/login")
def login():
    return redirect(url_for("login_zerodha"))


@app.route("/callback")
def callback():
    return login_zerodha_callback()


@app.route("/login/zerodha/callback")
def login_zerodha_callback():
    """
    Route 2: Receive request_token from Zerodha and generate access_token.
    """
    request_token = request.args.get("request_token")
    
    if not request_token:
        return "Login failed: No request_token received from Zerodha", 400
    
    try:
        # Initialize KiteConnect
        kite = KiteConnect(api_key=KITE_API_KEY)
        
        # Generate access_token using api_secret and request_token
        # This is a critical step in the OAuth flow
        data = kite.generate_session(request_token, api_secret=KITE_API_SECRET)
        
        # Store access_token in Flask session securely
        session["zerodha_access_token"] = data["access_token"]
        session["zerodha_user_id"] = data["user_id"]
        
        # --- Write token to shared file so the worker container can pick it up ---
        try:
            import os, json as _json
            token_file = "/app/shared/zerodha_token.json"
            os.makedirs(os.path.dirname(token_file), exist_ok=True)
            with open(token_file, "w") as tf:
                _json.dump({
                    "access_token": data["access_token"],
                    "api_key": KITE_API_KEY,
                    "user_id": data.get("user_id"),
                    "user_name": data.get("user_name")
                }, tf)
            logging.info(f"Zerodha token written to {token_file} for worker container")
        except Exception as _te:
            logging.error(f"Failed to write token to shared file: {_te}")
        
        # Print user profile in terminal for testing (as requested)
        print(f"\n--- Zerodha Login Successful ---")
        print(f"User ID: {data['user_id']}")
        print(f"User Name: {data.get('user_name')}")
        print(f"Access Token: {data['access_token']}")
        print(f"---------------------------------\n")
        
        return render_template("index.html", login_success=True, user_name=data.get("user_name"))
        
    except Exception as e:
        logging.error(f"Zerodha login failed: {str(e)}")
        return f"Zerodha Login Failed: {str(e)}", 500


@app.route("/zerodha/profile")
def zerodha_profile():
    """
    Route 3: Fetch and show logged-in Zerodha profile as JSON.
    """
    access_token = session.get("zerodha_access_token")
    
    if not access_token:
        return jsonify({"ok": False, "error": "Not logged in to Zerodha. Please login first."}), 401
    
    try:
        kite = KiteConnect(api_key=KITE_API_KEY)
        kite.set_access_token(access_token)
        
        # Fetch user profile
        profile = kite.profile()
        return jsonify({"ok": True, "profile": profile})
        
    except Exception as e:
        logging.error(f"Failed to fetch Zerodha profile: {str(e)}")
        return jsonify({"ok": False, "error": str(e)}), 500


if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port
    )
