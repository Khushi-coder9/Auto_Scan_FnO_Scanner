import time
import json
import logging
import os
from datetime import datetime, timedelta, timezone

from data.data_manager import data_manager
from data.kite_fetcher import KiteFetcher
from webapp.auto_scanner import auto_scanner

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("StandaloneScanner")

# Path to the shared token file written by the web app on Zerodha login
TOKEN_FILE = "/app/shared/zerodha_token.json"
# How often to re-check the token file for a fresh token (seconds)
TOKEN_CHECK_INTERVAL = 60


def load_zerodha_token() -> dict | None:
    """Load Zerodha access token from the shared file."""
    if not os.path.exists(TOKEN_FILE):
        return None
    try:
        with open(TOKEN_FILE, "r") as f:
            data = json.load(f)
        access_token = data.get("access_token")
        api_key = data.get("api_key")
        if access_token and api_key:
            return data
        return None
    except Exception as e:
        logger.warning(f"Failed to read token file: {e}")
        return None


def setup_kite_fetcher():
    """Read shared token file and initialise KiteFetcher for the data_manager."""
    token_data = load_zerodha_token()
    if token_data:
        try:
            kf = KiteFetcher(
                api_key=token_data["api_key"],
                access_token=token_data["access_token"]
            )
            data_manager.set_kite_fetcher(kf)
            logger.info(
                f"[SCANNER] Zerodha KiteFetcher initialised for user: {token_data.get('user_id')}"
            )
            return True
        except Exception as e:
            logger.error(f"[SCANNER] Failed to initialise KiteFetcher: {e}")
    else:
        data_manager.set_kite_fetcher(None)
        logger.warning(
            "[SCANNER] No Zerodha token found. "
            "Please log in to your dashboard at https://fnoscanner.duckdns.org "
            "to enable live Zerodha data. Waiting..."
        )
    return False


if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("F&O Auto-Scanner Background Worker Starting...")
    logger.info("=" * 60)

    # --- Wait for a valid Zerodha token before starting ---
    logger.info(f"Looking for Zerodha token at: {TOKEN_FILE}")
    while not setup_kite_fetcher():
        logger.info("Retrying token check in 60 seconds...")
        time.sleep(TOKEN_CHECK_INTERVAL)

    logger.info("[SCANNER] Token found! Starting scanner with 5-minute interval...")

    # Start the scanner (runs in its own daemon thread inside this process)
    # 5-minute interval ensures we catch 15-min EMA crossovers within ~5 min of candle close
    auto_scanner.start(interval_minutes=5)

    last_token_check = time.time()

    try:
        while True:
            time.sleep(60)

            # Re-check the token file every TOKEN_CHECK_INTERVAL seconds
            # This handles the case where the user re-logs in with a fresh daily token
            if time.time() - last_token_check >= TOKEN_CHECK_INTERVAL:
                setup_kite_fetcher()
                last_token_check = time.time()

    except KeyboardInterrupt:
        logger.info("Received stop signal. Shutting down scanner...")
        auto_scanner.stop()
        logger.info("Scanner stopped gracefully.")
