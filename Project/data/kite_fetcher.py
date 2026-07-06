import logging
from typing import Any, Dict, List, Optional, Tuple
from kiteconnect import KiteConnect
import pandas as pd
from datetime import datetime
import time
import threading

_IST = "Asia/Kolkata"


def _to_ist_naive_index(idx: Any) -> pd.DatetimeIndex:
    """Convert candle timestamps to naive IST (matches NSE / Sensibull)."""
    dt_idx = pd.to_datetime(idx)
    if getattr(dt_idx, "tz", None) is not None:
        return dt_idx.tz_convert(_IST).tz_localize(None)
    return dt_idx

class KiteFetcher:
    _instrument_cache: Dict[str, int] = {}
    _nfo_instruments_cache: List[Dict[str, Any]] = []
    _last_instrument_fetch: Optional[datetime] = None
    _history_lock = threading.Lock()
    _last_history_time = 0.0
    _quote_lock = threading.Lock()
    _last_quote_time = 0.0

    
    # Mapping for common indices/symbols to Zerodha format
    SYMBOL_MAP = {
        "^NSEI": "NIFTY 50",
        "^NSEBANK": "NIFTY BANK",
        "NIFTY_FIN_SERVICE.NS": "NIFTY FIN SERVICE",
        "NIFTY_MIDCAP_SELECT.NS": "NIFTY MID SELECT",
        "NIFTY": "NIFTY 50",
        "BANKNIFTY": "NIFTY BANK",
        "FINNIFTY": "NIFTY FIN SERVICE",
        "MIDCPNIFTY": "NIFTY MID SELECT"
    }

    def __init__(self, api_key: str, access_token: str):
        self.kite = KiteConnect(api_key=api_key)
        self.kite.set_access_token(access_token)
        self.logger = logging.getLogger(__name__)
        self._ensure_instruments_loaded()

    def _ensure_instruments_loaded(self):
        """Load and cache instrument tokens from Zerodha."""
        now = datetime.now()
        # Refresh cache once a day
        if not KiteFetcher._instrument_cache or not KiteFetcher._last_instrument_fetch or (now - KiteFetcher._last_instrument_fetch).days >= 1:
            try:
                print("DEBUG: Loading Zerodha instruments...")
                instruments = self.kite.instruments("NSE")
                for inst in instruments:
                    KiteFetcher._instrument_cache[inst["tradingsymbol"]] = inst["instrument_token"]
                
                # Also load NFO for indices and F&O stocks
                nfo_instruments = self.kite.instruments("NFO")
                KiteFetcher._nfo_instruments_cache = nfo_instruments
                for inst in nfo_instruments:
                    KiteFetcher._instrument_cache[inst["tradingsymbol"]] = inst["instrument_token"]
                
                KiteFetcher._last_instrument_fetch = now
                print(f"DEBUG: Loaded {len(KiteFetcher._instrument_cache)} Zerodha instruments.")
            except Exception as e:
                print(f"ERROR: Failed to load Zerodha instruments: {e}")

    def get_live_data(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Fetch live price and volume for a symbol."""
        try:
            # Map symbol to Zerodha format if needed
            base_symbol = symbol.replace(".NS", "")
            z_symbol = KiteFetcher.SYMBOL_MAP.get(symbol, KiteFetcher.SYMBOL_MAP.get(base_symbol, base_symbol))
            
            # For indices, they are usually in NSE exchange but have special symbols
            kite_symbol = f"NSE:{z_symbol}"
            
            with KiteFetcher._quote_lock:
                now = time.time()
                elapsed = now - KiteFetcher._last_quote_time
                if elapsed < 0.15: # ~6 reqs/sec (limit is 10)
                    time.sleep(0.15 - elapsed)
                KiteFetcher._last_quote_time = time.time()
            
            # print(f"DEBUG: Fetching Kite quote for {kite_symbol}")
            quote = self.kite.quote(kite_symbol)
            if kite_symbol in quote:
                data = quote[kite_symbol]
                return {
                    "price": data.get("last_price", 0.0),
                    "volume": data.get("volume", 0),  # Safe extraction with default 0
                    "ohlc": data.get("ohlc"),
                    "timestamp": data.get("timestamp")
                }
            
            # Fallback for F&O if NSE quote fails (optional but good for robustness)
            kite_symbol_nfo = f"NFO:{z_symbol}"
            
            with KiteFetcher._quote_lock:
                now = time.time()
                elapsed = now - KiteFetcher._last_quote_time
                if elapsed < 0.15:
                    time.sleep(0.15 - elapsed)
                KiteFetcher._last_quote_time = time.time()
                
            quote_nfo = self.kite.quote(kite_symbol_nfo)
            if kite_symbol_nfo in quote_nfo:
                data = quote_nfo[kite_symbol_nfo]
                return {
                    "price": data.get("last_price", 0.0),
                    "volume": data.get("volume", 0),
                    "ohlc": data.get("ohlc"),
                    "timestamp": data.get("timestamp")
                }
                
            return None
        except Exception as e:
            self.logger.error(f"Kite live data failed for {symbol}: {e}")
            return None

    def get_lot_size(self, symbol: str) -> Optional[int]:
        """
        Get the actual lot size for a symbol from Zerodha NFO instruments.
        """
        if not KiteFetcher._nfo_instruments_cache:
            self._ensure_instruments_loaded()
            
        if not KiteFetcher._nfo_instruments_cache:
            return None
            
        clean_name = symbol.replace(".NS", "").strip().upper()
        
        nfo_name_map = {
            "NIFTY 50": "NIFTY",
            "NIFTY BANK": "BANKNIFTY",
            "NIFTY FIN SERVICE": "FINNIFTY",
            "NIFTY MID SELECT": "MIDCPNIFTY",
            "^NSEI": "NIFTY",
            "^NSEBANK": "BANKNIFTY"
        }
        nfo_name = nfo_name_map.get(clean_name, clean_name)
        
        for i in KiteFetcher._nfo_instruments_cache:
            if i["name"] == nfo_name:
                try:
                    return int(i["lot_size"])
                except (TypeError, ValueError):
                    continue
        return None

    def get_valid_strikes(self, underlying_symbol: str) -> List[float]:
        """
        Get a sorted list of all existing strike prices for a symbol from Zerodha NFO instruments.
        """
        if not KiteFetcher._nfo_instruments_cache:
            return []
            
        clean_name = underlying_symbol.replace(".NS", "").strip().upper()
        
        nfo_name_map = {
            "NIFTY 50": "NIFTY",
            "NIFTY BANK": "BANKNIFTY",
            "NIFTY FIN SERVICE": "FINNIFTY",
            "NIFTY MID SELECT": "MIDCPNIFTY",
            "^NSEI": "NIFTY",
            "^NSEBANK": "BANKNIFTY"
        }
        nfo_name = nfo_name_map.get(clean_name, clean_name)
        
        opts = [
            float(i["strike"])
            for i in KiteFetcher._nfo_instruments_cache
            if i["name"] == nfo_name and i["instrument_type"] in ("CE", "PE")
        ]
        
        return sorted(list(set(opts)))

    def get_option_data(self, underlying_symbol: str, option_type: str, spot_price: float) -> Optional[Dict[str, Any]]:
        """Fetch closest option details and live premium."""
        try:
            # Indices mapping back to NFO names
            nfo_name_map = {
                "NIFTY 50": "NIFTY",
                "NIFTY BANK": "BANKNIFTY",
                "NIFTY FIN SERVICE": "FINNIFTY",
                "NIFTY MID SELECT": "MIDCPNIFTY",
                "^NSEI": "NIFTY",
                "^NSEBANK": "BANKNIFTY"
            }
            nfo_name = nfo_name_map.get(underlying_symbol, underlying_symbol)
            
            if option_type == "CALL":
                option_type = "CE"
            elif option_type == "PUT":
                option_type = "PE"
                
            if option_type not in ["CE", "PE"]:
                return None
            
            opts = [i for i in KiteFetcher._nfo_instruments_cache if i["name"] == nfo_name and i["instrument_type"] == option_type]
            if not opts:
                return None
                
            # Expiries
            expiries = sorted(list(set(i["expiry"] for i in opts)))
            if not expiries:
                return None
                
            nearest_exp = expiries[0]
            monthly_exp = max([e for e in expiries if e.year == nearest_exp.year and e.month == nearest_exp.month])
            
            nearest_opts = [i for i in opts if i["expiry"] == nearest_exp]
            if not nearest_opts:
                return None
                
            closest_opt = min(nearest_opts, key=lambda x: abs(x["strike"] - spot_price))
            opt_symbol = closest_opt["tradingsymbol"]
            
            # Fetch Live Quote for the Option
            kite_symbol = f"NFO:{opt_symbol}"
            with KiteFetcher._quote_lock:
                now = time.time()
                elapsed = now - KiteFetcher._last_quote_time
                if elapsed < 0.15:
                    time.sleep(0.15 - elapsed)
                KiteFetcher._last_quote_time = time.time()
                
            quote = self.kite.quote(kite_symbol)
            if kite_symbol in quote:
                data = quote[kite_symbol]
                
                # Calculate IV
                iv = None
                try:
                    premium = float(data.get("last_price", 0.0))
                    if premium <= 0:
                        premium = float(data.get("ohlc", {}).get("close", 0.0))
                        
                    if premium > 0:
                        import math
                        
                        def norm_cdf(x):
                            return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

                        def norm_pdf(x):
                            return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
                            
                        K = float(closest_opt["strike"])
                        S = spot_price
                        r = 0.07 # Assume 7% risk-free rate for India
                        
                        # Calculate time to expiry in years
                        expiry_dt = datetime.combine(nearest_exp, datetime.min.time())
                        # Expiry typically happens at 15:30 IST
                        expiry_dt = expiry_dt.replace(hour=15, minute=30)
                        time_to_expiry = (expiry_dt - datetime.now()).total_seconds() / (365.25 * 24 * 3600)
                        
                        if time_to_expiry <= 0:
                            time_to_expiry = 1e-5
                            
                        sigma = 0.5
                        for _ in range(100):
                            d1 = (math.log(S / K) + (r + sigma ** 2 / 2.0) * time_to_expiry) / (sigma * math.sqrt(time_to_expiry))
                            d2 = d1 - sigma * math.sqrt(time_to_expiry)
                            
                            if option_type == 'CE':
                                price = S * norm_cdf(d1) - K * math.exp(-r * time_to_expiry) * norm_cdf(d2)
                            else:
                                price = K * math.exp(-r * time_to_expiry) * norm_cdf(-d2) - S * norm_cdf(-d1)
                                
                            diff = premium - price
                            if abs(diff) < 1e-5:
                                break
                                
                            vega = S * norm_pdf(d1) * math.sqrt(time_to_expiry)
                            if vega < 1e-8:
                                break
                                
                            sigma = sigma + diff / vega
                            if sigma <= 0:
                                sigma = 0.01
                                
                        iv = round(sigma * 100, 2)
                except Exception as iv_e:
                    self.logger.warning(f"IV calculation failed: {iv_e}")

                return {
                    "symbol": opt_symbol,
                    "instrument_token": closest_opt["instrument_token"],
                    "exchange": closest_opt.get("exchange", "NFO"),
                    "strike": float(closest_opt["strike"]),
                    "lot_size": int(closest_opt["lot_size"]),
                    "weekly_expiry": nearest_exp.strftime("%Y-%m-%d"),
                    "monthly_expiry": monthly_exp.strftime("%Y-%m-%d"),
                    "premium": float(data.get("last_price", 0.0)),
                    "volume": int(data.get("volume", 0)),
                    "oi": data.get("oi", 0)
                }
            return None
        except Exception as e:
            self.logger.error(f"Option data fetch failed for {underlying_symbol}: {e}")
            return None

    def get_pcr(self, underlying_symbol: str) -> Optional[Dict[str, float]]:
        """Calculate Intraday PCR (Volume) and Overall PCR (OI) for nearest valid expiry."""
        try:
            if not KiteFetcher._nfo_instruments_cache:
                self._ensure_instruments_loaded()
                
            clean_name = underlying_symbol.replace(".NS", "").strip().upper()
            nfo_name_map = {
                "NIFTY 50": "NIFTY",
                "NIFTY BANK": "BANKNIFTY",
                "NIFTY FIN SERVICE": "FINNIFTY",
                "NIFTY MID SELECT": "MIDCPNIFTY",
                "^NSEI": "NIFTY",
                "^NSEBANK": "BANKNIFTY",
            }
            nfo_name = nfo_name_map.get(clean_name, clean_name)
            
            opts = [i for i in KiteFetcher._nfo_instruments_cache if i["name"] == nfo_name]
            if not opts:
                return None

            from datetime import date
            today = date.today()
            def to_date_obj(d):
                if isinstance(d, (datetime, pd.Timestamp)):
                    return d.date()
                if isinstance(d, date):
                    return d
                return pd.to_datetime(d).date()
                
            all_expiries = list(set(i["expiry"] for i in opts))
            valid_expiries = sorted([to_date_obj(e) for e in all_expiries if to_date_obj(e) >= today])
            if not valid_expiries:
                return None

            nearest_exp = valid_expiries[0]
            nearest_opts = [i for i in opts if to_date_obj(i["expiry"]) == nearest_exp]
            
            kite_symbols = [f"NFO:{i['tradingsymbol']}" for i in nearest_opts][:500]
            if not kite_symbols:
                return None
                
            with KiteFetcher._quote_lock:
                now = time.time()
                elapsed = now - KiteFetcher._last_quote_time
                if elapsed < 0.15:
                    time.sleep(0.15 - elapsed)
                KiteFetcher._last_quote_time = time.time()
                
            quotes = self.kite.quote(kite_symbols)
            
            put_oi = 0
            call_oi = 0
            put_vol = 0
            call_vol = 0
            
            for k, v in quotes.items():
                if k.endswith("PE"):
                    put_oi += v.get("oi", 0)
                    put_vol += v.get("volume", 0)
                elif k.endswith("CE"):
                    call_oi += v.get("oi", 0)
                    call_vol += v.get("volume", 0)
                    
            overall_pcr = put_oi / call_oi if call_oi > 0 else 0.0
            intraday_pcr = put_vol / call_vol if call_vol > 0 else None
            
            # If total volume is 0 (e.g. outside market hours, volume resets to 0), we can't calculate IPCR
            if put_vol + call_vol == 0:
                intraday_pcr = None
                    
            return {
                "overall_pcr": overall_pcr,
                "intraday_pcr": intraday_pcr
            }
        except Exception as e:
            self.logger.warning(f"Failed to calculate PCR for {underlying_symbol}: {e}")
            return None

    def get_instrument_details(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Get instrument token and exchange for an underlying symbol."""
        if not KiteFetcher._instrument_cache:
            return None
        base_symbol = str(symbol).replace(".NS", "").strip().upper()
        z_symbol = KiteFetcher.SYMBOL_MAP.get(symbol, KiteFetcher.SYMBOL_MAP.get(base_symbol, base_symbol))
        token = KiteFetcher._instrument_cache.get(z_symbol)
        if token:
            return {
                "instrument_token": token,
                "exchange": "NSE",
                "tradingsymbol": z_symbol
            }
        return None

    def validate_option_symbol(self, tradingsymbol: str):
        """
        Check if a stored NFO tradingsymbol is still valid (i.e., not expired).
        Returns (is_valid: bool, expiry_date: date | None).
        """
        try:
            if not KiteFetcher._nfo_instruments_cache:
                self._ensure_instruments_loaded()
            from datetime import date
            today = date.today()
            for inst in KiteFetcher._nfo_instruments_cache:
                if inst.get("tradingsymbol") == tradingsymbol:
                    expiry = inst.get("expiry")
                    if expiry is None:
                        return False, None
                    exp_date = expiry if isinstance(expiry, date) else pd.to_datetime(expiry).date()
                    return exp_date >= today, exp_date
            # Not found in instruments — likely expired and removed
            return False, None
        except Exception as e:
            self.logger.warning(f"validate_option_symbol failed for {tradingsymbol}: {e}")
            return False, None

    def refresh_option_symbol(self, underlying_symbol: str, strike: float, option_type: str) -> Optional[Dict[str, Any]]:
        """
        Find the next valid (non-expired) ATM option contract for the given underlying,
        strike, and option type. Used to roll over expired options in active trades.
        Returns a dict with symbol, expiry, lot_size or None on failure.
        """
        try:
            if not KiteFetcher._nfo_instruments_cache:
                self._ensure_instruments_loaded()

            from datetime import date
            today = date.today()

            clean_name = underlying_symbol.replace(".NS", "").strip().upper()
            nfo_name_map = {
                "NIFTY 50": "NIFTY", "NIFTY BANK": "BANKNIFTY",
                "NIFTY FIN SERVICE": "FINNIFTY", "NIFTY MID SELECT": "MIDCPNIFTY",
                "^NSEI": "NIFTY", "^NSEBANK": "BANKNIFTY",
            }
            nfo_name = nfo_name_map.get(clean_name, clean_name)

            ot = "CE" if option_type.upper() in ("CALL", "CE") else "PE"

            def to_date_obj(d):
                if isinstance(d, date):
                    return d
                return pd.to_datetime(d).date()

            # Filter to matching symbol, option type, non-expired, closest strike
            candidates = [
                i for i in KiteFetcher._nfo_instruments_cache
                if i.get("name") == nfo_name
                and i.get("instrument_type") == ot
                and to_date_obj(i["expiry"]) >= today
            ]
            if not candidates:
                return None

            # Pick closest strike, then nearest expiry
            closest_strike_candidates = sorted(candidates, key=lambda x: abs(float(x["strike"]) - strike))
            best_strike = float(closest_strike_candidates[0]["strike"])
            same_strike = [c for c in candidates if abs(float(c["strike"]) - best_strike) < 0.1]
            nearest = sorted(same_strike, key=lambda x: to_date_obj(x["expiry"]))[0]

            return {
                "symbol": nearest["tradingsymbol"],
                "expiry": str(to_date_obj(nearest["expiry"])),
                "lot_size": nearest.get("lot_size")
            }
        except Exception as e:
            self.logger.warning(f"refresh_option_symbol failed for {underlying_symbol}: {e}")
            return None

    def get_historical_ohlc(
        self,
        symbol: str,
        interval: str,
        from_date: datetime,
        to_date: datetime,
        instrument_token: Optional[int] = None,
    ) -> Optional[pd.DataFrame]:
        """Fetch historical OHLC data."""
        try:
            # Map intervals to Kite intervals
            # Kite supports: minute, day, 3minute, 5minute, 10minute, 15minute, 30minute, 60minute
            interval_map = {
                "5m": "5minute",
                "15m": "15minute",
                "30m": "30minute",
                "1d": "day",
                "1m": "minute"
            }
            kite_interval = interval_map.get(interval, "5minute")

            if instrument_token is None:
                instrument_token = self._get_instrument_token(symbol)
            if not instrument_token:
                self.logger.warning(f"No instrument token for {symbol}")
                return None
            
            with KiteFetcher._history_lock:
                now = time.time()
                elapsed = now - KiteFetcher._last_history_time
                # Limit to ~2.8 reqs/sec (limit is 3)
                if elapsed < 0.35:
                    time.sleep(0.35 - elapsed)
                KiteFetcher._last_history_time = time.time()
                
            records = self.kite.historical_data(instrument_token, from_date, to_date, kite_interval)
            if not records:
                self.logger.warning(f"Kite returned no historical data for {symbol} (token: {instrument_token})")
                return None
            
            df = pd.DataFrame(records)
            df.set_index("date", inplace=True)
            df.index = _to_ist_naive_index(df.index)
            # Rename columns to match existing logic (Open, High, Low, Close, Volume)
            df.rename(columns={
                "open": "Open",
                "high": "High",
                "low": "Low",
                "close": "Close",
                "volume": "Volume"
            }, inplace=True)
            self.logger.info(f"Kite historical data fetched for {symbol}: {len(df)} candles")
            return df
        except Exception as e:
            self.logger.error(f"Kite historical data failed for {symbol}: {e}")
            return None

    def resolve_option_contract(
        self,
        underlying_symbol: str,
        strike: float,
        option_type: str,
        from_date: Any,
    ) -> Tuple[Optional[str], Optional[int]]:
        """Resolve NFO tradingsymbol and instrument_token for a strike (no OHLC fetch)."""
        try:
            if not KiteFetcher._nfo_instruments_cache:
                self._ensure_instruments_loaded()

            clean_name = underlying_symbol.replace(".NS", "").strip().upper()
            nfo_name_map = {
                "NIFTY 50": "NIFTY",
                "NIFTY BANK": "BANKNIFTY",
                "NIFTY FIN SERVICE": "FINNIFTY",
                "NIFTY MID SELECT": "MIDCPNIFTY",
                "^NSEI": "NIFTY",
                "^NSEBANK": "BANKNIFTY",
            }
            nfo_name = nfo_name_map.get(clean_name, clean_name)

            if option_type == "CALL":
                option_type = "CE"
            elif option_type == "PUT":
                option_type = "PE"
            if option_type not in ("CE", "PE"):
                return None, None

            def to_date_obj(d):
                if isinstance(d, (datetime, pd.Timestamp)):
                    return d.date()
                from datetime import date
                if isinstance(d, date):
                    return d
                return pd.to_datetime(d).date()

            target_date = to_date_obj(from_date)
            opts = []
            for i in KiteFetcher._nfo_instruments_cache:
                if i["name"] == nfo_name and i["instrument_type"] == option_type:
                    try:
                        if abs(float(i["strike"]) - float(strike)) < 0.1:
                            if to_date_obj(i["expiry"]) >= target_date:
                                opts.append(i)
                    except (ValueError, TypeError):
                        continue

            if not opts:
                return None, None

            closest = sorted(opts, key=lambda x: to_date_obj(x["expiry"]))[0]
            token = closest.get("instrument_token")
            return closest["tradingsymbol"], int(token) if token else None
        except Exception as e:
            self.logger.error(f"Failed to resolve option contract: {e}")
            return None, None

    def get_historical_option_ohlc(
        self,
        underlying_symbol: str,
        strike: float,
        option_type: str,
        from_date: Any,
        to_date: Any,
        interval: str = "5m"
    ) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        """
        Fetch historical option OHLC data for a given underlying symbol, strike, and option type.

        Returns:
            (ohlc_dataframe, tradingsymbol) — tradingsymbol is None when lookup fails.
        """
        try:
            if not KiteFetcher._nfo_instruments_cache:
                self._ensure_instruments_loaded()

            opt_symbol, instrument_token = self.resolve_option_contract(
                underlying_symbol, strike, option_type, from_date
            )
            if not opt_symbol:
                self.logger.warning(
                    f"No option instruments found for {underlying_symbol} strike={strike} type={option_type}"
                )
                return None, None

            self.logger.info(
                f"Kite resolved option: {opt_symbol} for {underlying_symbol} strike={strike} type={option_type}"
            )
            df = self.get_historical_ohlc(
                opt_symbol,
                interval,
                from_date,
                to_date,
                instrument_token=instrument_token,
            )
            return df, opt_symbol
        except Exception as e:
            self.logger.error(f"Failed to fetch historical option OHLC: {e}")
            return None, None

    def _get_instrument_token(self, symbol: str) -> Optional[int]:
        """Lookup instrument token for a symbol."""
        sym = str(symbol or "").strip()
        if not sym:
            return None

        for candidate in (sym, sym.replace(".NS", "")):
            token = KiteFetcher._instrument_cache.get(candidate)
            if token:
                return int(token)

        base_symbol = sym.replace(".NS", "")
        z_symbol = KiteFetcher.SYMBOL_MAP.get(sym, KiteFetcher.SYMBOL_MAP.get(base_symbol, base_symbol))
        token = KiteFetcher._instrument_cache.get(z_symbol)
        if token:
            return int(token)

        for inst in KiteFetcher._nfo_instruments_cache:
            ts = inst.get("tradingsymbol")
            if ts in (sym, base_symbol, z_symbol):
                try:
                    return int(inst["instrument_token"])
                except (TypeError, ValueError):
                    continue
        return None
