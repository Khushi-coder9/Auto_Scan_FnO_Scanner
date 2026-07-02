import logging
from typing import Any, Dict, List, Optional, Tuple
from kiteconnect import KiteConnect
import pandas as pd
from datetime import datetime, date, timedelta
from collections import defaultdict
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
    _last_instrument_fetch_date: Optional[date] = None  # Track by calendar date
    _history_lock = threading.Lock()
    _last_history_time = 0.0
    _quote_lock = threading.Lock()
    _last_quote_time = 0.0

    # DRY: NFO name mapping used across all methods
    _NFO_NAME_MAP = {
        "NIFTY 50": "NIFTY",
        "NIFTY BANK": "BANKNIFTY",
        "NIFTY FIN SERVICE": "FINNIFTY",
        "NIFTY MID SELECT": "MIDCPNIFTY",
        "^NSEI": "NIFTY",
        "^NSEBANK": "BANKNIFTY",
    }

    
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

    @classmethod
    def _nfo_name(cls, symbol: str) -> str:
        """Map any symbol variant to its NFO name."""
        clean = symbol.replace(".NS", "").strip().upper()
        return cls._NFO_NAME_MAP.get(clean, clean)

    def _ensure_instruments_loaded(self, force: bool = False):
        """Load and cache instrument tokens from Zerodha.
        
        Refreshes once per calendar day, or immediately when force=True.
        Expired NFO instruments (expiry < today) are pruned on load.
        """
        today = date.today()
        needs_refresh = (
            force
            or not KiteFetcher._instrument_cache
            or KiteFetcher._last_instrument_fetch_date is None
            or KiteFetcher._last_instrument_fetch_date < today
        )
        if not needs_refresh:
            return

        try:
            print(f"[INSTRUMENTS] Loading Zerodha instruments (today={today}) ...")
            instruments = self.kite.instruments("NSE")
            new_cache: Dict[str, int] = {}
            for inst in instruments:
                new_cache[inst["tradingsymbol"]] = inst["instrument_token"]

            # Load NFO and prune expired instruments
            nfo_instruments = self.kite.instruments("NFO")
            valid_nfo: List[Dict[str, Any]] = []
            expired_count = 0
            for inst in nfo_instruments:
                exp = inst.get("expiry")
                if exp is not None:
                    exp_date = exp if isinstance(exp, date) else pd.to_datetime(exp).date()
                    if exp_date < today:
                        expired_count += 1
                        continue  # Skip expired instruments
                valid_nfo.append(inst)
                new_cache[inst["tradingsymbol"]] = inst["instrument_token"]

            KiteFetcher._instrument_cache = new_cache
            KiteFetcher._nfo_instruments_cache = valid_nfo
            KiteFetcher._last_instrument_fetch_date = today
            print(f"[INSTRUMENTS] Loaded {len(new_cache)} instruments, "
                  f"{len(valid_nfo)} valid NFO, {expired_count} expired pruned.")
        except Exception as e:
            print(f"ERROR: Failed to load Zerodha instruments: {e}")

    @staticmethod
    def _to_date(d: Any) -> date:
        """Coerce any date-like value to a date object."""
        if isinstance(d, date) and not isinstance(d, datetime):
            return d
        if isinstance(d, datetime):
            return d.date()
        if isinstance(d, pd.Timestamp):
            return d.date()
        return pd.to_datetime(d).date()

    @staticmethod
    def _select_monthly_expiry(
        expiries: List[Any],
        today: Optional[date] = None,
    ) -> Optional[date]:
        """Select the nearest valid MONTHLY expiry from a list.

        Rules
        -----
        1. Filter out any expiry that is already expired (< today).
        2. Identify monthly expiries: the *last* expiry within each calendar month.
        3. Return the nearest monthly expiry.
        4. Fallback: if no monthly expiry exists, return the nearest valid expiry.
        5. Never hardcode any specific date.

        The monthly-detection heuristic (last-in-month) matches how NSE/Zerodha
        instrument masters work — the monthly expiry is always the last Thursday
        (or last trading day) of the month, which is the max-date expiry for
        that month.
        """
        if today is None:
            today = date.today()

        # Coerce and filter
        valid: List[date] = []
        for e in expiries:
            d = KiteFetcher._to_date(e)
            if d >= today:
                valid.append(d)

        if not valid:
            return None

        valid.sort()

        # Group by (year, month) → max date in each group is the monthly expiry
        month_groups: Dict[Tuple[int, int], date] = {}
        for d in valid:
            key = (d.year, d.month)
            if key not in month_groups or d > month_groups[key]:
                month_groups[key] = d

        monthly_expiries = sorted(month_groups.values())

        if monthly_expiries:
            selected = monthly_expiries[0]  # nearest monthly
            logging.info(
                f"[EXPIRY] Available valid: {valid}, "
                f"Monthly candidates: {monthly_expiries}, Selected: {selected}"
            )
            return selected

        # Fallback: nearest valid expiry (should not normally happen)
        selected = valid[0]
        logging.warning(f"[EXPIRY] No monthly expiry found, falling back to nearest: {selected}")
        return selected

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

        nfo_name = self._nfo_name(symbol)
        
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

        nfo_name = self._nfo_name(underlying_symbol)
        
        opts = [
            float(i["strike"])
            for i in KiteFetcher._nfo_instruments_cache
            if i["name"] == nfo_name and i["instrument_type"] in ("CE", "PE")
        ]
        
        return sorted(list(set(opts)))

    def get_option_data(self, underlying_symbol: str, option_type: str, spot_price: float) -> Optional[Dict[str, Any]]:
        """Fetch closest option details and live premium.

        Uses the nearest valid MONTHLY expiry from the instrument master.
        Never returns an expired contract.
        """
        try:
            nfo_name = self._nfo_name(underlying_symbol)
            
            if option_type == "CALL":
                option_type = "CE"
            elif option_type == "PUT":
                option_type = "PE"
                
            if option_type not in ["CE", "PE"]:
                return None
            
            opts = [i for i in KiteFetcher._nfo_instruments_cache
                    if i["name"] == nfo_name and i["instrument_type"] == option_type]
            if not opts:
                return None
                
            # Collect all expiries and select the nearest valid MONTHLY one
            all_expiries = list(set(i["expiry"] for i in opts))
            today = date.today()
            monthly_exp = self._select_monthly_expiry(all_expiries, today)
            if monthly_exp is None:
                self.logger.warning(f"No valid expiry for {underlying_symbol} {option_type}")
                return None

            # Also find the nearest valid weekly expiry for reference
            valid_expiries = sorted([self._to_date(e) for e in all_expiries if self._to_date(e) >= today])
            weekly_exp = valid_expiries[0] if valid_expiries else monthly_exp

            # Select instruments matching the monthly expiry
            monthly_opts = [i for i in opts if self._to_date(i["expiry"]) == monthly_exp]
            if not monthly_opts:
                return None
                
            closest_opt = min(monthly_opts, key=lambda x: abs(x["strike"] - spot_price))
            opt_symbol = closest_opt["tradingsymbol"]

            self.logger.info(
                f"[OPTION] {underlying_symbol}: strike={closest_opt['strike']}, "
                f"symbol={opt_symbol}, expiry={monthly_exp}, "
                f"token={closest_opt['instrument_token']}"
            )
            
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
                    if premium > 0:
                        import math
                        
                        def norm_cdf(x):
                            return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

                        def norm_pdf(x):
                            return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
                            
                        K = float(closest_opt["strike"])
                        S = spot_price
                        r = 0.07 # Assume 7% risk-free rate for India
                        
                        # Calculate time to expiry in years — use selected monthly expiry
                        expiry_dt = datetime.combine(monthly_exp, datetime.min.time())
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
                    "weekly_expiry": weekly_exp.strftime("%Y-%m-%d"),
                    "monthly_expiry": monthly_exp.strftime("%Y-%m-%d"),
                    "premium": float(data.get("last_price", 0.0)),
                    "volume": int(data.get("volume", 0)),
                    "oi": int(data.get("oi", 0)),
                    "iv": iv
                }
            return None
        except Exception as e:
            self.logger.warning(f"Failed to fetch option data for {underlying_symbol}: {e}")
            return None

    def get_pcr(self, underlying_symbol: str) -> Optional[Dict[str, float]]:
        """Calculate Intraday PCR (Volume) and Overall PCR (OI) for nearest valid expiry."""
        try:
            nfo_name = self._nfo_name(underlying_symbol)
            
            opts = [i for i in KiteFetcher._nfo_instruments_cache if i["name"] == nfo_name]
            if not opts:
                return None

            # Filter to nearest valid (non-expired) expiry
            today = date.today()
            all_expiries = list(set(i["expiry"] for i in opts))
            valid_expiries = sorted([self._to_date(e) for e in all_expiries if self._to_date(e) >= today])
            if not valid_expiries:
                return None

            nearest_exp = valid_expiries[0]
            nearest_opts = [i for i in opts if self._to_date(i["expiry"]) == nearest_exp]
            
            kite_symbols = [f"NFO:{i['tradingsymbol']}" for i in nearest_opts]
            kite_symbols = kite_symbols[:500]
            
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
                    
            return {
                "overall_pcr": put_oi / call_oi if call_oi > 0 else 0.0,
                "intraday_pcr": put_vol / call_vol if call_vol > 0 else 0.0
            }
        except Exception as e:
            self.logger.warning(f"Failed to calculate PCR for {underlying_symbol}: {e}")
            return None

    def validate_option_symbol(self, option_symbol: str) -> Tuple[bool, Optional[date]]:
        """Check if a stored option symbol is still valid (not expired).

        Returns:
            (is_valid, expiry_date) — is_valid is False if the contract has expired.
        """
        if not option_symbol:
            return False, None

        for inst in KiteFetcher._nfo_instruments_cache:
            if inst["tradingsymbol"] == option_symbol:
                exp = self._to_date(inst["expiry"])
                return exp >= date.today(), exp

        # Symbol not found in cache → likely already expired and pruned
        return False, None

    def refresh_option_symbol(
        self, underlying: str, strike: float, option_type: str
    ) -> Optional[Dict[str, Any]]:
        """Get a fresh, valid option contract for an underlying + strike + type.

        Used to replace an expired symbol in an active trade with the
        current monthly-expiry equivalent.
        """
        nfo_name = self._nfo_name(underlying)
        ot = option_type
        if ot == "CALL":
            ot = "CE"
        elif ot == "PUT":
            ot = "PE"
        if ot not in ("CE", "PE"):
            return None

        opts = [
            i for i in KiteFetcher._nfo_instruments_cache
            if i["name"] == nfo_name
            and i["instrument_type"] == ot
            and abs(float(i["strike"]) - strike) < 0.1
        ]
        if not opts:
            return None

        all_expiries = list(set(i["expiry"] for i in opts))
        monthly_exp = self._select_monthly_expiry(all_expiries)
        if monthly_exp is None:
            return None

        match = [i for i in opts if self._to_date(i["expiry"]) == monthly_exp]
        if not match:
            return None

        inst = match[0]
        self.logger.info(
            f"[REFRESH] {underlying} strike={strike} {ot}: "
            f"new symbol={inst['tradingsymbol']} expiry={monthly_exp}"
        )
        return {
            "symbol": inst["tradingsymbol"],
            "instrument_token": inst["instrument_token"],
            "exchange": inst.get("exchange", "NFO"),
            "strike": float(inst["strike"]),
            "lot_size": int(inst["lot_size"]),
            "expiry": monthly_exp.strftime("%Y-%m-%d"),
        }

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

    def force_refresh_instruments(self):
        """Force a fresh download of the instrument master. Call before market open."""
        self._ensure_instruments_loaded(force=True)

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

            nfo_name = self._nfo_name(underlying_symbol)

            if option_type == "CALL":
                option_type = "CE"
            elif option_type == "PUT":
                option_type = "PE"
            if option_type not in ("CE", "PE"):
                return None, None

            target_date = self._to_date(from_date)
            opts = []
            for i in KiteFetcher._nfo_instruments_cache:
                if i["name"] == nfo_name and i["instrument_type"] == option_type:
                    try:
                        if abs(float(i["strike"]) - float(strike)) < 0.1:
                            if self._to_date(i["expiry"]) >= target_date:
                                opts.append(i)
                    except (ValueError, TypeError):
                        continue

            if not opts:
                return None, None

            closest = sorted(opts, key=lambda x: self._to_date(x["expiry"]))[0]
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
