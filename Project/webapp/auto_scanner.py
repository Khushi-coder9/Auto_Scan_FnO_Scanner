"""
Auto Scanner – background service that runs F&O scans at configurable intervals
and sends WhatsApp alerts for high-confidence (confidence == 1.0) trades.

Usage (from app.py):
    from webapp.auto_scanner import auto_scanner
    auto_scanner.start(interval_minutes=5)
    auto_scanner.stop()
    auto_scanner.get_status()
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timedelta
from typing import Any




from fo_universe import load_fo_universe
from config_manager import config_manager

logger = logging.getLogger(__name__)

# Fixed auto-scan config matching the screenshot conditions
AUTO_SCAN_CONFIG = {
    "rsi": {"enabled": True, "call_threshold": 50.0, "put_threshold": 50.0},
    "ema": {"enabled": True, "short": 20, "long": 50},
    "volume": {"enabled": True, "min_volume": 100000},
    "trend": {"enabled": True},
    "iv_filter": {"enabled": False, "min_iv": 50},
    "gap_filter": {"enabled": False, "lookback_days": 1},
    "fifty_two_week_filter": {"enabled": False, "threshold_pct": 2},
}

TELEGRAM_BOT_TOKEN = "8977057897:AAE_P3mZ_PA73e392KN5mOzrMQDgf7gJmpE"
DEFAULT_CHAT_ID = "6147558567"



# Resolve subscribers file relative to the project root (one level up from webapp/)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_THIS_DIR)
SUBSCRIBERS_FILE = os.path.join(_PROJECT_ROOT, "telegram_subscribers.json")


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
        # Use IST offset (+5:30)
        from datetime import timezone
        ist = timezone(timedelta(hours=5, minutes=30))
        now = datetime.now(ist)
        market_open = now.replace(hour=MARKET_OPEN_HOUR, minute=MARKET_OPEN_MIN, second=0, microsecond=0)
        market_close = now.replace(hour=MARKET_CLOSE_HOUR, minute=MARKET_CLOSE_MIN, second=0, microsecond=0)
        # Also check it's a weekday (Mon-Fri)
        if now.weekday() >= 5:  # Saturday=5, Sunday=6
            return False
        return market_open <= now <= market_close
    except Exception:
        return True  # If timezone check fails, allow scanning


def _format_telegram_message(trade: dict[str, Any]) -> str:
    """Format a trade opportunity into a Telegram-friendly message."""
    symbol = trade.get("symbol", "—")
    signal = trade.get("signal", "—")
    price = trade.get("price") or trade.get("spot_price")
    strike = trade.get("strike_price", "—")
    option_sym = trade.get("option_symbol", "—")
    premium = trade.get("premium") or trade.get("premium_price")
    lot_size = trade.get("lot_size", "—")
    rsi = trade.get("rsi")
    ema20 = trade.get("ema20")
    ema50 = trade.get("ema50")
    confidence = trade.get("confidence")
    scan_time = trade.get("scan_time", "—")
    opp_type = trade.get("opportunity_type", "—")
    iv = trade.get("iv")
    oi = trade.get("oi")
    expiry = trade.get("weekly_expiry") or trade.get("expiry", "—")

    price_str = f"₹{float(price):,.2f}" if price is not None else "—"
    prem_str = f"₹{float(premium):,.2f}" if premium is not None else "—"
    rsi_str = f"{float(rsi):.1f}" if rsi is not None else "—"
    ema20_str = f"{float(ema20):,.2f}" if ema20 is not None else "—"
    ema50_str = f"{float(ema50):,.2f}" if ema50 is not None else "—"
    conf_str = f"{float(confidence):.2f}" if confidence is not None else "—"
    iv_str = f"{float(iv):.2f}" if iv is not None else "—"
    oi_str = f"{int(oi):,}" if oi is not None else "—"

    # Signal emoji: green rocket for CALL, red bear for PUT
    sig_upper = str(signal).upper()
    if "CALL" in sig_upper:
        signal_emoji = "📈🟢"
        action = "BUY CALL"
    elif "PUT" in sig_upper:
        signal_emoji = "📉🔴"
        action = "BUY PUT"
    else:
        signal_emoji = "⚡"
        action = f"BUY {signal}"

    # Confidence stars
    conf_val = float(confidence) if confidence is not None else 0.0
    if conf_val >= 1.0:
        conf_stars = "⭐⭐⭐ VERY HIGH"
    elif conf_val >= 0.8:
        conf_stars = "⭐⭐ HIGH"
    elif conf_val >= 0.6:
        conf_stars = "⭐ MEDIUM"
    else:
        conf_stars = "LOW"

    msg = (
        f"{signal_emoji} *F&O SCANNER ALERT* {signal_emoji}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🎯 *{action}* — `{symbol}`\n"
        f"📊 Type: {opp_type}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"💵 *Spot Price:* {price_str}\n"
        f"🎯 *Strike:* {strike}\n"
        f"📋 *Option:* `{option_sym}`\n"
        f"💰 *Premium:* {prem_str}\n"
        f"📦 *Lot Size:* {lot_size}\n"
        f"📅 *Expiry:* {expiry}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📉 *RSI:* {rsi_str}\n"
        f"📈 *EMA20:* {ema20_str}  |  *EMA50:* {ema50_str}\n"
        f"🌡 *IV:* {iv_str}  |  📊 *OI:* {oi_str}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🔥 *Confidence:* {conf_str} — {conf_stars}\n"
        f"⏰ *Scanned At:* {scan_time}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"_⚡ Powered by F&O Auto Scanner_\n"
        f"_🚨 Alerts fire only at Confidence = 1.0_"
    )
    return msg


def _send_telegram(message: str) -> bool:
    """Send a Telegram message using requests to all subscribers."""
    try:
        import requests
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        subscribers = get_subscribers()
        all_success = True
        
        for chat_id in subscribers:
            payload = {
                "chat_id": chat_id,
                "text": message,
                "parse_mode": "Markdown"
            }
            response = requests.post(url, json=payload, timeout=10)
            if response.status_code == 200:
                logger.info(f"Telegram message sent to {chat_id}")
            else:
                logger.error(f"Failed to send to {chat_id}: {response.text}")
                print(f"[AUTO-SCAN] Telegram send failed for {chat_id}: {response.text}")
                all_success = False
                
        return all_success
    except Exception as e:
        logger.error(f"Failed to send Telegram messages: {e}")
        print(f"[AUTO-SCAN] Telegram send failed: {e}")
        return False


class AutoScanner:
    """Background auto-scanner with WhatsApp alert capability."""

    def __init__(self):
        self._running = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._interval_minutes: float = 5.0
        self._last_scan_time: str | None = None
        self._alerts_sent: int = 0
        self._scans_completed: int = 0
        self._alerted_symbols: set[str] = set()  # Track alerted symbols to avoid duplicates
        self._recent_alerts: list[dict[str, Any]] = []  # Last N alerts for UI display
        self._max_recent_alerts = 20
        self._lock = threading.Lock()
        self._last_error: str | None = None

    def start(self, interval_minutes: float = 5.0) -> dict[str, Any]:
        """Start the auto-scanner background thread."""
        with self._lock:
            if self._running:
                return {"ok": False, "error": "Auto-scanner is already running"}

            self._interval_minutes = max(1.0, min(60.0, float(interval_minutes)))
            self._stop_event.clear()
            self._running = True
            self._last_error = None
            self._alerted_symbols.clear()  # Reset on new session

            self._thread = threading.Thread(
                target=self._scan_loop,
                name="auto-scanner",
                daemon=True,
            )
            self._thread.start()

            print(f"[AUTO-SCAN] STARTED (interval: {self._interval_minutes} min)")
            return {
                "ok": True,
                "message": f"Auto-scanner started (interval: {self._interval_minutes} min)",
            }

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
                "alerted_symbols": list(self._alerted_symbols),
                "recent_alerts": list(self._recent_alerts),
                "last_error": self._last_error,
            }

    def _scan_loop(self):
        """Main loop: scan → filter → alert → sleep → repeat."""
        print(f"[AUTO-SCAN] Loop started, interval={self._interval_minutes}min")

        while not self._stop_event.is_set():
            try:
                # Check market hours
                if not _is_market_hours():
                    print(f"[AUTO-SCAN] Outside market hours, waiting...")
                    # Wait and check again every 60 seconds
                    self._stop_event.wait(timeout=60)
                    continue

                self._run_single_scan()

            except Exception as e:
                self._last_error = str(e)
                logger.exception(f"[AUTO-SCAN] Error in scan loop: {e}")
                print(f"[AUTO-SCAN] ERROR: {e}")

            # Sleep for the configured interval (interruptible)
            sleep_seconds = self._interval_minutes * 60
            self._stop_event.wait(timeout=sleep_seconds)

        print(f"[AUTO-SCAN] Loop ended")
        with self._lock:
            self._running = False

    def _run_single_scan(self):
        """Execute a single scan cycle."""
        from datetime import timezone
        ist = timezone(timedelta(hours=5, minutes=30))
        scan_start = datetime.now(ist).strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n[AUTO-SCAN] Running scan at {scan_start}...")

        # Temporarily apply the auto-scan config
        original_config = config_manager.get_config()
        try:
            config_manager.update_config(AUTO_SCAN_CONFIG)

            universe = load_fo_universe()
            if not universe.get("equities") and not universe.get("indices"):
                print(f"[AUTO-SCAN] WARNING: Empty universe, skipping")
                self._last_error = "Empty F&O universe"
                return

            from scanner.scanner import scan_fo_universe
            scan_out = scan_fo_universe(universe)

        finally:
            # Restore original config
            config_manager.update_config(original_config)

        with self._lock:
            self._scans_completed += 1
            self._last_scan_time = scan_start

        # Collect all opportunities
        all_opps = (scan_out.get("top10") or []) + (scan_out.get("index_opportunities") or []) + (scan_out.get("stock_opportunities") or [])

        # Deduplicate by symbol
        seen = set()
        unique_opps = []
        for opp in all_opps:
            sym = opp.get("symbol")
            if sym and sym not in seen:
                seen.add(sym)
                unique_opps.append(opp)

        # Filter for confidence == 1.0
        high_conf = [
            opp for opp in unique_opps
            if opp.get("confidence") is not None and float(opp["confidence"]) >= 1.0
        ]

        print(f"[AUTO-SCAN] Found {len(unique_opps)} opportunities, {len(high_conf)} with confidence=1.0")

        if not high_conf:
            print(f"[AUTO-SCAN] No confidence=1.0 trades found this cycle")
            return

        # Send alerts for new high-confidence trades
        for trade in high_conf:
            sym = trade.get("symbol", "UNKNOWN")
            signal = trade.get("signal", "")
            alert_key = f"{sym}_{signal}"

            # Skip if already alerted in this auto-scan session
            if alert_key in self._alerted_symbols:
                print(f"[AUTO-SCAN] Already alerted: {alert_key}")
                continue

            # Format and send Telegram message
            msg = _format_telegram_message(trade)
            print(f"[AUTO-SCAN] Sending Telegram alert for {alert_key}...")
            success = _send_telegram(msg)

            with self._lock:
                self._alerted_symbols.add(alert_key)
                if success:
                    self._alerts_sent += 1

                # Record in recent alerts
                alert_record = {
                    "symbol": sym,
                    "signal": signal,
                    "confidence": float(trade.get("confidence", 0)),
                    "price": trade.get("price") or trade.get("spot_price"),
                    "premium": trade.get("premium"),
                    "strike": trade.get("strike_price"),
                    "time": scan_start,
                    "telegram_sent": success,
                    "opportunity_type": trade.get("opportunity_type", "—"),
                }
                self._recent_alerts.insert(0, alert_record)
                if len(self._recent_alerts) > self._max_recent_alerts:
                    self._recent_alerts = self._recent_alerts[:self._max_recent_alerts]

            # Small delay between messages to avoid WhatsApp rate limits
            if success:
                time.sleep(5)


# Global singleton instance
auto_scanner = AutoScanner()
