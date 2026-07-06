"""
Data manager to orchestrate both pnsea and nselib data sources with clear separation of responsibilities.
Handles unified data access for the scanner while maintaining stability and performance.
"""

import time
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Dict, List
import pandas as pd
from .data_provider import get_live_data as unified_get_live_data
from .pnsea_client import (
    get_live_stock_price, get_live_index_price,
    get_live_data as pnsea_get_live_data,
    get_live_ohlc as pnsea_get_live_ohlc,
    is_pnsea_available
)
from .yahoo_fetcher import fetch_52_week_levels, fetch_recent_daily_ohlc
from .nselib_client import (
    get_indices_list, get_fo_universe, get_index_constituents, get_market_data,
    get_fo_symbols as nselib_get_fo_symbols,
    is_nselib_available
)
from .kite_fetcher import KiteFetcher


class DataManager:
    """
    Unified data manager that provides clean separation between live data (pnsea)
    and structured data (nselib) while handling failures gracefully.
    """
    
    def __init__(self):
        self.pnsea_available = is_pnsea_available()
        self.nselib_available = is_nselib_available()
        self.kite_fetcher: Optional[KiteFetcher] = None
        
        if self.pnsea_available:
            logging.info("pnsea library available for live data")
        if self.nselib_available:
            logging.info("nselib library available for structured data")
        
        if not self.pnsea_available and not self.nselib_available:
            logging.error("Neither pnsea nor nselib available - data layer will not function")

    def set_kite_fetcher(self, kite_fetcher: KiteFetcher):
        """Set Zerodha Kite fetcher for premium data access."""
        self.kite_fetcher = kite_fetcher
        print("DEBUG: Zerodha KiteFetcher integrated into DataManager")
    
    def get_universe(self) -> Optional[Dict[str, Any]]:
        """
        Get F&O universe using nselib (preferred for structure).
        
        Returns:
            Universe dictionary with equities, indices, and metadata
        """
        if not self.nselib_available:
            logging.error("nselib not available for universe data")
            return None
        
        return get_fo_universe()
    
    def get_indices_list(self) -> Optional[List[str]]:
        """
        Get list of indices using nselib.
        
        Returns:
            List of index symbols or None if failed
        """
        if not self.nselib_available:
            logging.error("nselib not available for indices list")
            return None
        
        return get_indices_list()
    
    def get_live_price(self, symbol: str, is_index: bool = False) -> Optional[float]:
        """
        Get live price using pnsea (real-time data).
        
        Args:
            symbol: Stock or index symbol
            is_index: Whether symbol is an index
        
        Returns:
            Current price or None if failed
        """
        if not self.pnsea_available:
            logging.warning(f"pnsea not available for live price of {symbol}")
            return None
        
        if is_index:
            return get_live_index_price(symbol)
        else:
            return get_live_stock_price(symbol)

    def get_live_data(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Unified live data:
          - NSEFetcher primary
          - Yahoo fallback

        Never raises; returns None on failure.
        """
        try:
            # Prefer Zerodha Kite data if available
            if self.kite_fetcher:
                kite_data = self.kite_fetcher.get_live_data(symbol)
                if kite_data:
                    logging.info(f"DATA SOURCE: Zerodha Kite live data for {symbol}")
                    return kite_data

            logging.info(f"DATA SOURCE: Yahoo/NSE fallback live data for {symbol}")
            return unified_get_live_data(symbol)
        except Exception as e:
            logging.exception(f"Unified live data failed for {symbol}: {e}")
            return None

    def get_52_week_levels(self, symbol: str) -> Optional[Dict[str, float]]:
        """
        Fetch 52-week high/low levels.
        """
        try:
            # We currently use Yahoo for this as Zerodha doesn't provide a direct 52w API
            # but we route it through here so we can change it later.
            return fetch_52_week_levels(symbol)
        except Exception as e:
            logging.exception(f"Failed to fetch 52-week levels for {symbol}: {e}")
            return None

    def get_recent_daily_ohlc(self, symbol: str, period: str = "7d") -> Optional[pd.DataFrame]:
        """
        Fetch recent daily OHLC data.
        """
        try:
            if self.kite_fetcher:
                # Calculate dates for Zerodha
                days = int(period.replace("d", ""))
                now_ist = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=5, minutes=30)
                from_date = now_ist - timedelta(days=days + 5) # Buffer for weekends
                to_date = now_ist
                kite_df = self.kite_fetcher.get_historical_ohlc(symbol, "1d", from_date, to_date)
                if kite_df is not None and not kite_df.empty:
                    logging.info(f"DATA SOURCE: Zerodha Kite 1d OHLC for {symbol}")
                    return kite_df
            
            logging.info(f"DATA SOURCE: Yahoo fallback 1d OHLC for {symbol}")
            return fetch_recent_daily_ohlc(symbol, period=period)
        except Exception as e:
            logging.exception(f"Failed to fetch recent daily OHLC for {symbol}: {e}")
            return None

    def get_live_ohlc(self, symbol: str, *, interval: str = "5m", lookback: int = 200) -> Optional[Any]:
        """
        pnsea-only OHLC/candles for indicator calculation.
        Returns None on any failure.
        """
        # Even if pnsea is missing, pnsea_client.get_live_ohlc() contains Yahoo fallback.
        try:
            # Prefer Zerodha Kite data if available
            if self.kite_fetcher:
                # Estimate days needed based on interval and lookback
                minutes_per_candle = 5
                if "m" in interval:
                    try: minutes_per_candle = int(interval.replace("m", ""))
                    except Exception: minutes_per_candle = 5
                elif "d" in interval: minutes_per_candle = 1440
                
                # Buffer for weekends and non-trading hours
                total_minutes = minutes_per_candle * lookback * 3
                days_needed = (total_minutes // 1440) + 2
                
                now_ist = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=5, minutes=30)
                from_date = now_ist - timedelta(days=days_needed)
                to_date = now_ist
                kite_df = self.kite_fetcher.get_historical_ohlc(symbol, interval, from_date, to_date)
                if kite_df is not None and not kite_df.empty:
                    logging.info(f"DATA SOURCE: Zerodha Kite {interval} OHLC for {symbol}")
                    return kite_df

            logging.info(f"DATA SOURCE: Yahoo/NSE fallback {interval} OHLC for {symbol}")
            return pnsea_get_live_ohlc(symbol, interval=interval, lookback=lookback)
        except Exception as e:
            logging.exception(f"Live OHLC failed for {symbol}: {e}")
            return None

    def get_fo_symbols(self) -> List[str]:
        """nselib-only: cached list of F&O symbols."""
        if not self.nselib_available:
            logging.error("nselib not available for F&O symbols")
            return []
        return nselib_get_fo_symbols()
    
    def get_index_constituents(self, index: str) -> Optional[List[str]]:
        """
        Get constituents of a specific index using nselib.
        
        Args:
            index: Index symbol
        
        Returns:
            List of constituent symbols or None if failed
        """
        if not self.nselib_available:
            logging.error(f"nselib not available for constituents of {index}")
            return None
        
        return get_index_constituents(index)
    
    def get_market_data(self, data_type: str) -> Optional[Dict[str, Any]]:
        """
        Get market-wide data using nselib.
        
        Args:
            data_type: Type of market data to fetch
        
        Returns:
            Market data dictionary or None if failed
        """
        if not self.nselib_available:
            logging.error(f"nselib not available for market data {data_type}")
            return None
        
        return get_market_data(data_type)
    
    def get_data_availability(self) -> Dict[str, bool]:
        """
        Get availability status of both data sources.
        
        Returns:
            Dictionary with availability flags
        """
        return {
            "pnsea_available": self.pnsea_available,
            "nselib_available": self.nselib_available
        }
    
    def clear_caches(self):
        """Clear all data caches."""
        from .nselib_client import clear_nselib_cache
        clear_nselib_cache()
        logging.info("All data caches cleared")

    def get_option_data(self, symbol: str, option_type: str, spot_price: float) -> Optional[Dict[str, Any]]:
        """Fetch closest option details and live premium."""
        if self.kite_fetcher:
            try:
                return self.kite_fetcher.get_option_data(symbol, option_type, spot_price)
            except Exception as e:
                logging.warning(f"DataManager: Option data fetch failed for {symbol}: {e}")
        return None

    def get_instrument_details(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get instrument token and exchange for an underlying symbol."""
        if self.kite_fetcher:
            try:
                return self.kite_fetcher.get_instrument_details(symbol)
            except Exception as e:
                logging.warning(f"DataManager: Instrument details fetch failed for {symbol}: {e}")
        return None


# Global instance for easy access
data_manager = DataManager()
