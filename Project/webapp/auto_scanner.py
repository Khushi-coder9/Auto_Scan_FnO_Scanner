"""
Auto Scanner – background service that runs F&O scans at configurable intervals
and sends WhatsApp/Telegram alerts for entry and exit based on strict backtest conditions.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from fo_universe import load_fo_universe
from config_manager import config_manager
from data.data_manager import data_manager
from indicators.indicators import calculate_indicators
from strike_utils import get_atm_strike

logger = logging.getLogger(__name__)

# Fixed auto-scan config matching the screenshot strictly
AUTO_SCAN_CONFIG = {
    "strategy_type": "ema_crossover",
    "rsi": {"enabled": True, "call_threshold": 50.0, "put_threshold": 50.0},
    "ema": {"enabled": True, "short": 20, "long": 50},
    "volume": {"enabled": True, "min_volume": 100000},
    "trend": {"enabled": True},
    "macd_filter": {"enabled": True},
    "iv_filter": {"enabled": False, "min_iv": 50},
    "gap_filter": {"enabled": False, "lookback_days": 1},
    "fifty_two_week_filter": {"enabled": False, "threshold_pct": 2},
    "pcr": {"enabled": True, "min_call_pcr": 0.8, "max_put_pcr": 1.2},
    
    "ema_entry_interval": "15m",
    "min_confidence": 1.0,
    "trade_cooldown_candles": 1,
    
    "exit_mode": "ema_crossover",
    "exit_confirmation_candles": 1,
    "ema_exit_interval": "5m",
    "ema_spread_reduction_enabled": True,
    
    "stop_loss_mode": "percentage",
    "stop_loss_pct": 10.0,
}

TELEGRAM_BOT_TOKEN = "8977057897:AAE_P3mZ_PA73e392KN5mOzrMQDgf7gJmpE"
DEFAULT_CHAT_ID = "6147558567"

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
# Use the shared volume so both web and worker containers see the same files
SHARED_DIR = "/app/shared"
SUBSCRIBERS_FILE = os.path.join(SHARED_DIR, "telegram_subscribers.json")
ACTIVE_TRADES_FILE = os.path.join(SHARED_DIR, "active_trades.json")


def get_subscribers() -> list[str]:
    """Load the list of subscribed Telegram Chat IDs."""
    if not os.path.exists(SUBSCRIBERS_FILE):
        return [DEFAULT_CHAT_ID]
    try:
        with open(SUBSCRIBERS_FILE, "r") as f:
            data = json.load(f)
            return data.get("subscribers", [DEFAULT_CHAT_ID])
    except Exception:
        return [DEFAULT_CHAT_ID]

def add_subscriber(chat_id: str) -> bool:
    """Add a new Telegram Chat ID to the subscribers list."""
    subs = get_subscribers()
    if chat_id not in subs:
        subs.append(chat_id)
        try:
            with open(SUBSCRIBERS_FILE, "w") as f:
                json.dump({"subscribers": subs}, f)
            return True
        except Exception as e:
            logger.error(f"Failed to save subscriber: {e}")
            return False
    return True

# Market hours (IST): 9:15 AM to 3:30 PM
MARKET_OPEN_HOUR, MARKET_OPEN_MIN = 9, 15
MARKET_CLOSE_HOUR, MARKET_CLOSE_MIN = 15, 30

def _is_market_hours() -> bool:
    """Check if current IST time is within market hours."""
    try:
        from datetime import timezone
        ist = timezone(timedelta(hours=5, minutes=30))
        now = datetime.now(ist)
        market_open = now.replace(hour=MARKET_OPEN_HOUR, minute=MARKET_OPEN_MIN, second=0, microsecond=0)
        market_close = now.replace(hour=MARKET_CLOSE_HOUR, minute=MARKET_CLOSE_MIN, second=0, microsecond=0)
        if now.weekday() >= 5:  # Sat, Sun
            return False
        return market_open <= now <= market_close
    except Exception:
        return True

def _format_telegram_message(trade: dict[str, Any], is_exit: bool = False, exit_reason: str = "") -> str:
    """Format a trade opportunity into a Telegram-friendly message."""
    symbol = trade.get("symbol", "—")
    signal = trade.get("signal", "—")
    price = trade.get("price") or trade.get("spot_price") or trade.get("entry_spot")
    strike = trade.get("strike_price") or trade.get("strike", "—")
    option_sym = trade.get("option_symbol", "—")
    expiry_date = trade.get("expiry", "")
    premium = trade.get("premium") or trade.get("premium_price") or trade.get("entry_premium")
    confidence = trade.get("confidence", 1.0)
    
    ema20 = trade.get("ema20")
    ema50 = trade.get("ema50")
    iv = trade.get("iv")
    oi = trade.get("oi")
    intraday_pcr = trade.get("intraday_pcr")
    overall_pcr = trade.get("overall_pcr")
    lot_size = trade.get("lot_size")

    price_str = f"₹{float(price):,.2f}" if price is not None else "—"
    prem_str = f"₹{float(premium):,.2f}" if premium is not None else "—"
    ema20_str = f"{float(ema20):.2f}" if ema20 is not None else "—"
    ema50_str = f"{float(ema50):.2f}" if ema50 is not None else "—"
    iv_str = f"{float(iv):.2f}%" if iv is not None else "—"
    oi_str = f"{int(oi):,}" if oi is not None else "—"
    ipcr_str = f"{float(intraday_pcr):.2f}" if intraday_pcr is not None else "—"
    opcr_str = f"{float(overall_pcr):.2f}" if overall_pcr is not None else "—"
    lot_str = f"{int(lot_size)}" if lot_size is not None else "—"
    
    inv_req_str = "—"
    if premium is not None and lot_size is not None:
        inv_req_str = f"₹{(float(premium) * int(lot_size)):,.2f}"

    sig_upper = str(signal).upper()
    if "CALL" in sig_upper:
        action = "BUY CALL"
        signal_emoji = "📈🟢"
    elif "PUT" in sig_upper:
        action = "BUY PUT"
        signal_emoji = "📉🔴"
    else:
        action = f"BUY {signal}"
        signal_emoji = "⚡"

    if is_exit:
        exit_premium = trade.get("exit_premium")
        exit_prem_str = f"₹{float(exit_premium):,.2f}" if exit_premium is not None else "—"
        pnl = 0
        if exit_premium is not None and premium is not None:
            pnl = ((exit_premium - premium) / premium) * 100
        pnl_emoji = "🟩" if pnl > 0 else "🟥"

        # Net P&L in rupees: (exit - entry) × lot_size − ₹100 charges
        BROKERAGE_CHARGE = 100.0
        net_pnl_str = "—"
        net_pnl_emoji = "💰"
        if exit_premium is not None and premium is not None and lot_size is not None:
            gross_pnl_rs = (float(exit_premium) - float(premium)) * int(lot_size)
            net_pnl_rs = gross_pnl_rs - BROKERAGE_CHARGE
            sign = "+" if net_pnl_rs >= 0 else ""
            net_pnl_emoji = "🟢" if net_pnl_rs >= 0 else "🔴"
            net_pnl_str = f"{net_pnl_emoji} {sign}₹{net_pnl_rs:,.2f} (after ₹100 charges)"

        msg = (
            f"🚨 *EXIT ALERT* 🚨\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🎯 *{action}* — `{symbol}`\n"
            f"🛑 *Reason:* {exit_reason}\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🎯 *Strike:* {strike}\n"
            f"📋 *Option:* `{option_sym}`" + (f" (Exp: {expiry_date})\n" if expiry_date else "\n") +
            f"💰 *Entry Premium:* {prem_str}\n"
            f"💸 *Exit Premium:* {exit_prem_str}\n"
            f"📊 *PnL:* {pnl_emoji} {pnl:.2f}%\n"
            f"💵 *Net P&L:* {net_pnl_str}\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"📈 *Live EMA20:* {ema20_str} | 📉 *Live EMA50:* {ema50_str}\n"
            f"⚡ *Live IV:* {iv_str} | 📊 *Live OI:* {oi_str}\n"
            f"🔄 *Live IPCR:* {ipcr_str} | 🌍 *Live OPCR:* {opcr_str}\n"
            f"📦 *Lot Size:* {lot_str}\n"
            f"💳 *Initial Investment:* {inv_req_str}\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
        )

    else:
        msg = (
            f"{signal_emoji} *F&O ENTRY ALERT* {signal_emoji}\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🎯 *{action}* — `{symbol}`\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"💵 *Spot Price:* {price_str}\n"
            f"🎯 *Strike:* {strike}\n"
            f"📋 *Option:* `{option_sym}`" + (f" (Exp: {expiry_date})\n" if expiry_date else "\n") +
            f"💰 *Premium:* {prem_str}\n"
            f"🔥 *Confidence:* {float(confidence):.2f}\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"📈 *EMA20:* {ema20_str} | 📉 *EMA50:* {ema50_str}\n"
            f"⚡ *IV:* {iv_str} | 📊 *OI:* {oi_str}\n"
            f"🔄 *Intraday PCR:* {ipcr_str} | 🌍 *Overall PCR:* {opcr_str}\n"
            f"📦 *Lot Size:* {lot_str}\n"
            f"💳 *Investment Req:* {inv_req_str}\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"_🚨 Powered by F&O Auto Scanner_"
        )
    return msg

def _send_telegram(message: str) -> bool:
    """Send a Telegram message to all subscribers."""
    try:
        import requests
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        subscribers = get_subscribers()
        all_success = True
        for chat_id in subscribers:
            payload = {"chat_id": chat_id, "text": message, "parse_mode": "Markdown"}
            response = requests.post(url, json=payload, timeout=10)
            if response.status_code == 200:
                logger.info(f"Telegram message sent to {chat_id}")
            else:
                logger.error(f"Failed to send to {chat_id}: {response.text}")
                all_success = False
        return all_success
    except Exception as e:
        logger.error(f"Failed to send Telegram messages: {e}")
        return False

class AutoScanner:
    """Background auto-scanner with stateful Entry/Exit tracking."""

    def __init__(self):
        self._running = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._interval_minutes: float = 5.0
        self._last_scan_time: str | None = None
        self._alerts_sent: int = 0
        self._scans_completed: int = 0
        self._recent_alerts: list[dict[str, Any]] = []
        self._max_recent_alerts = 20
        self._lock = threading.Lock()
        self._last_error: str | None = None
        self._active_trades: dict[str, dict] = self._load_active_trades()

    def _load_active_trades(self):
        """Load open trades from disk to resume monitoring."""
        if os.path.exists(ACTIVE_TRADES_FILE):
            try:
                with open(ACTIVE_TRADES_FILE, 'r') as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _save_active_trades(self):
        """Persist open trades to disk."""
        try:
            with open(ACTIVE_TRADES_FILE, 'w') as f:
                json.dump(self._active_trades, f)
        except Exception as e:
            logger.error(f"Failed to save active trades: {e}")

    def start(self, interval_minutes: float = 5.0) -> dict[str, Any]:
        """Start the auto-scanner background thread."""
        with self._lock:
            if self._running:
                return {"ok": False, "error": "Auto-scanner is already running"}
            self._interval_minutes = max(1.0, min(60.0, float(interval_minutes)))
            self._stop_event.clear()
            self._running = True
            self._last_error = None
            self._thread = threading.Thread(target=self._scan_loop, name="auto-scanner", daemon=True)
            self._thread.start()
            print(f"[AUTO-SCAN] STARTED (interval: {self._interval_minutes} min)")
            return {"ok": True, "message": f"Auto-scanner started (interval: {self._interval_minutes} min)"}

    def stop(self) -> dict[str, Any]:
        """Stop the auto-scanner."""
        with self._lock:
            if not self._running:
                return {"ok": False, "error": "Auto-scanner is not running"}
            self._stop_event.set()
            self._running = False
            print(f"\n[AUTO-SCAN] STOPPED")
            return {"ok": True, "message": "Auto-scanner stopped"}

    def get_status(self) -> dict[str, Any]:
        """Get current status of the auto-scanner."""
        with self._lock:
            return {
                "ok": True,
                "running": self._running,
                "interval_minutes": self._interval_minutes,
                "last_scan_time": self._last_scan_time,
                "alerts_sent": self._alerts_sent,
                "scans_completed": self._scans_completed,
                "active_trades": list(self._active_trades.keys()),
                "recent_alerts": list(self._recent_alerts),
                "last_error": self._last_error,
            }

    def _scan_loop(self):
        """Main loop: check exits → check new entries → sleep."""
        print(f"[AUTO-SCAN] Loop started, interval={self._interval_minutes}min")
        while not self._stop_event.is_set():
            try:
                if not _is_market_hours():
                    print(f"[AUTO-SCAN] Outside market hours, waiting...")
                    self._stop_event.wait(timeout=60)
                    continue

                self._evaluate_exits()
                self._run_single_scan()

            except Exception as e:
                self._last_error = str(e)
                logger.exception(f"[AUTO-SCAN] Error in scan loop: {e}")
                print(f"[AUTO-SCAN] ERROR: {e}")

            sleep_seconds = self._interval_minutes * 60
            self._stop_event.wait(timeout=sleep_seconds)

        print(f"[AUTO-SCAN] Loop ended")
        with self._lock:
            self._running = False

    def _coerce_ohlc_df(self, raw: Any) -> pd.DataFrame | None:
        """Convert live OHLC data into DataFrame."""
        if raw is None: return None
        df = pd.DataFrame(raw) if not isinstance(raw, pd.DataFrame) else raw.copy()
        if df.empty: return None
        col_map = {str(c).strip().lower(): c for c in df.columns}
        def _pick(*names):
            for n in names:
                if n.lower() in col_map: return str(col_map[n.lower()])
            return None
        c_open, c_high, c_low, c_close = _pick("open", "o"), _pick("high", "h"), _pick("low", "l"), _pick("close", "c", "price", "ltp")
        if not c_close: return None
        out = pd.DataFrame()
        out["Close"] = pd.to_numeric(df[c_close], errors="coerce")
        out["Open"] = pd.to_numeric(df[c_open], errors="coerce") if c_open else out["Close"]
        out["High"] = pd.to_numeric(df[c_high], errors="coerce") if c_high else out["Close"]
        out["Low"] = pd.to_numeric(df[c_low], errors="coerce") if c_low else out["Close"]
        return out.dropna(subset=["Close"])

    def _evaluate_exits(self):
        """Evaluate exit conditions for all active trades."""
        from datetime import timezone
        ist = timezone(timedelta(hours=5, minutes=30))
        now = datetime.now(ist)
        
        exits_to_process = []

        with self._lock:
            for trade_id, trade in list(self._active_trades.items()):
                sym = trade["symbol"]
                option_sym = trade.get("option_symbol")
                entry_premium = trade.get("entry_premium", 0)
                signal = trade.get("signal")

                # --- Validate stored option symbol before using it ---
                if option_sym and hasattr(data_manager, "kite_fetcher") and data_manager.kite_fetcher:
                    is_valid, exp_date = data_manager.kite_fetcher.validate_option_symbol(option_sym)
                    if not is_valid:
                        logger.warning(
                            f"[AUTO-SCAN] EXPIRED option {option_sym} in trade {trade_id}. "
                            f"Rolling over to next monthly expiry..."
                        )
                        strike = trade.get("strike") or trade.get("strike_price", 0)
                        ot = "CALL" if "CALL" in str(signal).upper() else "PUT"
                        refreshed = data_manager.kite_fetcher.refresh_option_symbol(sym, float(strike), ot)
                        if refreshed:
                            old_sym = option_sym
                            trade["option_symbol"] = refreshed["symbol"]
                            trade["expiry"] = refreshed.get("expiry")
                            trade["lot_size"] = refreshed.get("lot_size")
                            option_sym = refreshed["symbol"]
                            print(
                                f"[AUTO-SCAN] ROLLOVER: {old_sym} -> {refreshed['symbol']} "
                                f"(expiry={refreshed.get('expiry')})"
                            )
                        else:
                            logger.error(f"[AUTO-SCAN] Could not refresh expired option for {trade_id}")
                
                # Check Intraday EOD Exit
                if now.hour == 15 and now.minute >= 15:
                    exits_to_process.append((trade_id, trade, "INTRADAY_CLOSE"))
                    continue

                # Fetch 5m OHLC for Exit Evaluation (per backtest config)
                raw_ohlc = data_manager.get_live_ohlc(sym, interval=AUTO_SCAN_CONFIG["ema_exit_interval"], lookback=1500)
                df = self._coerce_ohlc_df(raw_ohlc)
                if df is None or len(df) < 3:
                    continue
                
                df = calculate_indicators(df, ema_short=AUTO_SCAN_CONFIG["ema"]["short"], ema_long=AUTO_SCAN_CONFIG["ema"]["long"])
                
                # Use the last CLOSED candle for indicators to avoid repainting
                last_row = df.iloc[-2]
                prev_row = df.iloc[-3]
                live_price = float(df.iloc[-1]["Close"])

                opt_data = None
                try:
                    opt_data = data_manager.get_option_data(sym, "CALL" if "CALL" in signal else "PUT", live_price)
                except Exception:
                    pass

                current_premium = None
                if opt_data and opt_data.get("premium"):
                    current_premium = float(opt_data["premium"])
                
                # Update trade with LIVE values for exit alerts
                trade["ema20"] = float(last_row.get("EMA20", 0))
                trade["ema50"] = float(last_row.get("EMA50", 0))
                if opt_data:
                    trade["iv"] = opt_data.get("iv")
                    trade["oi"] = opt_data.get("oi")
                    trade["lot_size"] = opt_data.get("lot_size")
                
                # Fetch LIVE PCR values for exit alert
                try:
                    if hasattr(data_manager, "kite_fetcher") and data_manager.kite_fetcher:
                        pcr_data = data_manager.kite_fetcher.get_pcr(sym)
                        if pcr_data:
                            trade["intraday_pcr"] = pcr_data.get("intraday_pcr")
                            trade["overall_pcr"] = pcr_data.get("overall_pcr")
                        else:
                            trade["intraday_pcr"] = None
                            trade["overall_pcr"] = None
                    else:
                        trade["intraday_pcr"] = None
                        trade["overall_pcr"] = None
                except Exception as _pcr_err:
                    logger.debug(f"PCR fetch for exit alert failed ({sym}): {_pcr_err}")
                    trade["intraday_pcr"] = None
                    trade["overall_pcr"] = None
                
                # Check Stop Loss (Percentage-Based Premium Drop)
                if current_premium and entry_premium:
                    drop_pct = ((entry_premium - current_premium) / entry_premium) * 100
                    if drop_pct >= AUTO_SCAN_CONFIG["stop_loss_pct"]:
                        trade["exit_premium"] = current_premium
                        exits_to_process.append((trade_id, trade, f"STOP LOSS HIT (-{drop_pct:.1f}%)"))
                        continue
                
                # Check EMA Crossover Exit
                prev_ema20 = float(prev_row.get("EMA20", 0))
                prev_ema50 = float(prev_row.get("EMA50", 0))
                curr_ema20 = float(last_row.get("EMA20", 0))
                curr_ema50 = float(last_row.get("EMA50", 0))

                is_call = "CALL" in signal
                if is_call:
                    # Exit Call if 20 crosses below 50
                    if prev_ema20 >= prev_ema50 and curr_ema20 < curr_ema50:
                        trade["exit_premium"] = current_premium
                        exits_to_process.append((trade_id, trade, "EMA CROSSOVER EXIT (5M)"))
                        continue
                else:
                    # Exit Put if 20 crosses above 50
                    if prev_ema20 <= prev_ema50 and curr_ema20 > curr_ema50:
                        trade["exit_premium"] = current_premium
                        exits_to_process.append((trade_id, trade, "EMA CROSSOVER EXIT (5M)"))
                        continue
                
                # Check EMA Spread Reduction Exit
                if AUTO_SCAN_CONFIG["ema_spread_reduction_enabled"]:
                    prev_spread = abs(prev_ema20 - prev_ema50)
                    curr_spread = abs(curr_ema20 - curr_ema50)
                    if curr_spread < prev_spread * 0.9:  # Shrinking spread heuristic
                        trade["exit_premium"] = current_premium
                        exits_to_process.append((trade_id, trade, "EMA SPREAD REDUCTION EXIT"))
                        continue

            for trade_id, trade, reason in exits_to_process:
                print(f"[AUTO-SCAN] EXIT TRIGGERED: {trade_id} - {reason}")
                msg = _format_telegram_message(trade, is_exit=True, exit_reason=reason)
                _send_telegram(msg)
                del self._active_trades[trade_id]
            
            if exits_to_process:
                self._save_active_trades()


    def _run_single_scan(self):
        """Execute a single scan cycle for new entries."""
        from datetime import timezone
        ist = timezone(timedelta(hours=5, minutes=30))
        scan_start = datetime.now(ist).strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n[AUTO-SCAN] Running ENTRY scan at {scan_start}...")

        # Ensure instruments are fresh for today (auto-refreshes once per new calendar day)
        if hasattr(data_manager, "kite_fetcher") and data_manager.kite_fetcher:
            data_manager.kite_fetcher._ensure_instruments_loaded()

        universe = load_fo_universe()
        if not universe.get("equities") and not universe.get("indices"):
            print(f"[AUTO-SCAN] WARNING: Empty universe, skipping")
            return

        symbols = [str(s).strip().upper() for s in (universe.get("equities") or []) if str(s).strip()]
        
        new_trades = []

        for sym in symbols:
            try:
                # Use 15m OHLC for Entry
                raw_ohlc = data_manager.get_live_ohlc(sym, interval=AUTO_SCAN_CONFIG["ema_entry_interval"], lookback=1500)
                df = self._coerce_ohlc_df(raw_ohlc)
                if df is None or len(df) < 3:
                    continue
                
                df = calculate_indicators(df, ema_short=AUTO_SCAN_CONFIG["ema"]["short"], ema_long=AUTO_SCAN_CONFIG["ema"]["long"])
                
                # Check conditions on the LAST FULLY CLOSED candle to avoid repainting
                last_row = df.iloc[-2]
                prev_row = df.iloc[-3]
                
                # Live price is used for calculating entry spot and option premium
                price = float(df.iloc[-1]["Close"])
                
                prev_ema20 = float(prev_row.get("EMA20", 0))
                prev_ema50 = float(prev_row.get("EMA50", 0))
                curr_ema20 = float(last_row.get("EMA20", 0))
                curr_ema50 = float(last_row.get("EMA50", 0))
                rsi = float(last_row.get("RSI", 50))
                macd = float(last_row.get("MACD", 0))
                
                if prev_ema20 <= 0 or prev_ema50 <= 0:
                    continue

                try:
                    data = data_manager.get_live_data(sym)
                    volume_int = int(data.get("volume", 0)) if data else 0
                except Exception:
                    volume_int = 0

                if volume_int < AUTO_SCAN_CONFIG["volume"]["min_volume"]:
                    continue

                signal = None
                
                # Check Bullish Crossover: EMA20 crosses above EMA50 on last closed candle
                # Entry conditions (ALL must be true):
                #   1. EMA crossover: EMA20 > EMA50 (prev: EMA20 <= EMA50)
                #   2. Price alignment: spot_price > EMA20 > EMA50
                #   3. RSI > call threshold (bullish momentum)
                #   4. MACD > 0 (bullish momentum)
                if prev_ema20 <= prev_ema50 and curr_ema20 > curr_ema50:
                    if price > curr_ema20 > curr_ema50 and rsi > AUTO_SCAN_CONFIG["rsi"]["call_threshold"] and macd > 0:
                        signal = "BUY CALL"
                
                # Check Bearish Crossover: EMA20 crosses below EMA50 on last closed candle
                # Entry conditions (ALL must be true):
                #   1. EMA crossover: EMA20 < EMA50 (prev: EMA20 >= EMA50)
                #   2. Price alignment: spot_price < EMA20 < EMA50
                #   3. RSI < put threshold (bearish momentum)
                #   4. MACD < 0 (bearish momentum)
                if prev_ema20 >= prev_ema50 and curr_ema20 < curr_ema50:
                    if price < curr_ema20 < curr_ema50 and rsi < AUTO_SCAN_CONFIG["rsi"]["put_threshold"] and macd < 0:
                        signal = "BUY PUT"

                if not signal:
                    continue

                trade_id = f"{sym}_{signal}"
                
                with self._lock:
                    if trade_id in self._active_trades:
                        continue
                
                # PCR Condition Check
                overall_pcr = None
                intraday_pcr = None
                if AUTO_SCAN_CONFIG.get("pcr", {}).get("enabled"):
                    pcr_data = None
                    if hasattr(data_manager, "kite_fetcher") and data_manager.kite_fetcher:
                        pcr_data = data_manager.kite_fetcher.get_pcr(sym)
                    if pcr_data:
                        overall_pcr = pcr_data.get("overall_pcr", 0)
                        intraday_pcr = pcr_data.get("intraday_pcr", 0)
                        
                        if signal == "BUY CALL":
                            min_pcr = AUTO_SCAN_CONFIG["pcr"].get("min_call_pcr", 0.8)
                            # Absolute threshold: at least one of them should meet min_pcr
                            if overall_pcr < min_pcr and intraday_pcr < min_pcr:
                                continue
                            # Relative condition: intraday PCR must be > overall PCR (bullish intraday flow)
                            if intraday_pcr is not None and overall_pcr is not None:
                                if intraday_pcr <= overall_pcr:
                                    continue
                        elif signal == "BUY PUT":
                            max_pcr = AUTO_SCAN_CONFIG["pcr"].get("max_put_pcr", 1.2)
                            # Absolute threshold: at least one of them should meet max_pcr
                            if overall_pcr > max_pcr and intraday_pcr > max_pcr:
                                continue
                            # Relative condition: intraday PCR must be < overall PCR (bearish intraday flow)
                            if intraday_pcr is not None and overall_pcr is not None:
                                if intraday_pcr >= overall_pcr:
                                    continue
                
                opt_data = None
                try:
                    opt_data = data_manager.get_option_data(sym, "CALL" if signal == "BUY CALL" else "PUT", price)
                except Exception as e:
                    logger.debug(f"Option fetch error for {sym}: {e}")

                if not opt_data or not opt_data.get("symbol"):
                    logger.debug(f"[AUTO-SCAN] Skipping {sym}: No option data available")
                    continue

                # Calculate raw score for ranking
                score_raw = 0.0
                eps = 1e-9
                macd_scaled = macd / max(abs(curr_ema50), eps)
                macd_term = abs(macd_scaled) * 800.0
                
                if signal == "BUY CALL":
                    stack = max(0.0, (curr_ema20 - curr_ema50) / max(abs(curr_ema50), eps)) * 100.0
                    rsi_push = max(0.0, rsi - 50.0)
                    stretch = max(0.0, (price - curr_ema20) / max(abs(curr_ema20), eps)) * 100.0
                    score_raw = rsi_push + 1.5 * stack + stretch + macd_term
                elif signal == "BUY PUT":
                    stack = max(0.0, (curr_ema50 - curr_ema20) / max(abs(curr_ema50), eps)) * 100.0
                    rsi_push = max(0.0, 50.0 - rsi)
                    stretch = max(0.0, (curr_ema20 - price) / max(abs(curr_ema20), eps)) * 100.0
                    score_raw = rsi_push + 1.5 * stack + stretch + macd_term

                trade = {
                    "symbol": sym,
                    "signal": signal,
                    "score_raw": score_raw,
                    "entry_spot": price,
                    "entry_premium": float(opt_data.get("premium")) if opt_data and opt_data.get("premium") else None,
                    "strike": opt_data.get("strike") if opt_data else get_atm_strike(sym, price),
                    "option_symbol": opt_data.get("symbol") if opt_data else None,
                    "expiry": opt_data.get("monthly_expiry") if opt_data else None,
                    "lot_size": opt_data.get("lot_size") if opt_data else None,
                    "time": scan_start,
                    "ema20": curr_ema20,
                    "ema50": curr_ema50,
                    "iv": opt_data.get("iv") if opt_data else None,
                    "oi": opt_data.get("oi") if opt_data else None,
                    "intraday_pcr": intraday_pcr,
                    "overall_pcr": overall_pcr
                }
                new_trades.append((trade_id, trade))
            except Exception as e:
                logger.debug(f"[AUTO-SCAN] Error scanning {sym}: {e}")

        if new_trades:
            # Normalize confidence scores among all triggers
            raw_scores = [t[1]["score_raw"] for t in new_trades]
            min_s, max_s = min(raw_scores), max(raw_scores)
            
            for tid, t in new_trades:
                if max_s > min_s:
                    t["confidence"] = (t["score_raw"] - min_s) / (max_s - min_s)
                else:
                    t["confidence"] = 1.0

        with self._lock:
            for trade_id, trade in new_trades:
                if trade["confidence"] < AUTO_SCAN_CONFIG["min_confidence"]:
                    continue

                self._active_trades[trade_id] = trade
                print(f"[AUTO-SCAN] Sending Telegram ENTRY alert for {trade_id}...")
                msg = _format_telegram_message(trade)
                success = _send_telegram(msg)
                if success:
                    self._alerts_sent += 1
                self._recent_alerts.insert(0, trade)
                if len(self._recent_alerts) > self._max_recent_alerts:
                    self._recent_alerts = self._recent_alerts[:self._max_recent_alerts]
            
            if new_trades:
                self._save_active_trades()
            self._scans_completed += 1
            self._last_scan_time = scan_start

auto_scanner = AutoScanner()
