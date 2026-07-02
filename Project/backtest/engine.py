"""
Backtesting engine for F&O scanner system.
Runs historical strategy simulations using Yahoo Finance data.
"""

import logging
import math
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any

import pandas as pd
import yfinance as yf

from indicators.indicators import calculate_indicators
from .constants import TRADE_CHARGE_PER_TRADE
from .strategy_adapter import StrategyAdapter
from .metrics import BacktestMetrics
from .report import BacktestReport

# =========================
# CONFIG
# =========================

BACKTEST_LOOKBACK_DAYS = 7
MIN_CONFIDENCE = 0.1
EXIT_REDUCTION_CANDLES = 1   # 'at the instant' it starts reducing
MAX_HOLDING_CANDLES = 288    # ~1 full trading day in 5-min candles
STOP_LOSS_PCT = 10.0         # 10% stop loss
TAKE_PROFIT_PCT = 20.0       # 20% take profit
BACKTEST_DEBUG = True
OPTION_DELTA = 0.40          # near-OTM delta approximation
OPTION_PREMIUM_PCT = 0.008   # entry premium ≈ 0.8% of spot for near-OTM
YF_5M_MAX_DAYS = 59          # yfinance 5m limit


class BacktestEngine:
    """
    Main backtesting engine.
    """

    def __init__(
        self, 
        kite_fetcher: Optional[Any] = None,
        stop_loss_type: str = "candle",
        stop_loss_candle: int = 15,
        stop_loss_pct: float = 10.0,
        take_profit_pct: float = 20.0,
        ema_spread_reduction_enabled: bool = True,
        strategy_config: Optional[Dict[str, Any]] = None,
        cooldown_candles: int = 5,
        ema_entry_interval: str = "30m",
        ema_exit_interval: str = "15m",
        exit_mode: str = "percentage"
    ):
        self.kite_fetcher = kite_fetcher
        self._option_ohlc_cache = {}
        self.stop_loss_type = stop_loss_type
        self.stop_loss_candle = stop_loss_candle
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.ema_spread_reduction_enabled = ema_spread_reduction_enabled
        self.cooldown_candles = cooldown_candles
        self.ema_entry_interval = ema_entry_interval
        self.ema_exit_interval = ema_exit_interval
        self.exit_mode = exit_mode
        from config_manager import config_manager
        self.strategy_config = strategy_config or config_manager.get_config()

        from options_chain import load_fo_lot_sizes
        try:
            self.lot_map, _ = load_fo_lot_sizes()
        except Exception:
            self.lot_map = {}

        self.logger = logging.getLogger(__name__)

        self.strategy_adapter = StrategyAdapter()

        self.metrics_calculator = BacktestMetrics()

        self.report_generator = BacktestReport()
        self._last_candle_by_symbol: Dict[str, pd.Series] = {}

    # =====================================================
    # MAIN BACKTEST
    # =====================================================

    def run_backtest(
        self,
        symbols: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        confidence_filter: float = MIN_CONFIDENCE,
        exit_reduction_candles: int = EXIT_REDUCTION_CANDLES,
        interval: str = "5m",
        strategy_type: str = "default",
        cooldown_candles: Optional[int] = None,
        initial_capital: Optional[float] = None,
    ) -> Dict[str, Any]:

        self.interval = interval
        run_cooldown_candles = cooldown_candles if cooldown_candles is not None else getattr(self, "cooldown_candles", 5)
        try:

            if end_date is None:
                end_date = datetime.now().strftime("%Y-%m-%d")

            if start_date is None:
                start_date = (
                    datetime.now() -
                    timedelta(days=BACKTEST_LOOKBACK_DAYS)
                ).strftime("%Y-%m-%d")

            all_trades = []

            processing_errors = []
            self._last_candle_by_symbol = {}

            print("\n========== BACKTEST START ==========")

            for symbol in symbols:

                try:

                    print(f"\nProcessing Symbol: {symbol}")

                    symbol_trades = self._backtest_symbol(
                        symbol=symbol,
                        start_date=start_date,
                        end_date=end_date,
                        confidence_filter=confidence_filter,
                        exit_reduction_candles=exit_reduction_candles,
                        interval=interval,
                        strategy_type=strategy_type,
                        cooldown_candles=run_cooldown_candles
                    )

                    print(
                        f"Trades generated for {symbol}: "
                        f"{len(symbol_trades)}"
                    )

                    all_trades.extend(symbol_trades)

                except Exception as e:
                    import traceback

                    traceback.print_exc()

                    processing_errors.append({
                        "symbol": symbol,
                        "error": str(e)
                    })

            # =========================
            # FINALIZE — force-close any remaining open positions
            # =========================
            all_trades = self._finalize_backtest_trades(all_trades, end_date)

            # =========================
            # METRICS
            # =========================

            metrics = self.metrics_calculator.calculate_metrics(
                all_trades,
                initial_capital=initial_capital,
            )

            report = self.report_generator.generate_report(
                all_trades,
                metrics,
                {
                    "start_date": start_date,
                    "end_date": end_date,
                    "symbols": symbols,
                    "confidence_filter": confidence_filter,
                    "processing_errors": processing_errors,
                    "interval": interval,
                    "strategy_type": strategy_type
                }
            )

            print("\n========== BACKTEST COMPLETE ==========")
            print(f"TOTAL TRADES GENERATED: {len(all_trades)}")
            
            if len(all_trades) > 0:
                print("SAMPLE TRADE:")
                print(all_trades[0])

            return {
                "success": True,
                "trades": all_trades,
                "metrics": metrics,
                "report": report,
                "equity_curve": report.get("equity_curve_data", []),
                "config": {
                    "start_date": start_date,
                    "end_date": end_date,
                    "symbols": symbols,
                    "confidence_filter": confidence_filter,
                    "exit_reduction_candles": exit_reduction_candles,
                    "interval": interval,
                    "strategy_type": strategy_type
                }
            }

        except Exception as e:

            import traceback

            traceback.print_exc()

            return {
                "success": False,
                "error": str(e),
                "trades": all_trades if "all_trades" in locals() else [],
                "metrics": {},
                "report": {}
            }

    def _interval_to_minutes(self, interval: str) -> int:
        try:
            if "m" in interval:
                return int(interval.replace("m", ""))
            if "h" in interval:
                return int(interval.replace("h", "")) * 60
        except Exception:
            pass
        return 5

    def _to_naive_timestamp(self, ts: Any) -> pd.Timestamp:
        t = pd.to_datetime(ts)
        if getattr(t, "tzinfo", None) is not None:
            return t.tz_convert("Asia/Kolkata").tz_localize(None)
        return t

    def _to_naive_index(self, idx: pd.Index) -> pd.DatetimeIndex:
        dt_idx = pd.to_datetime(idx)
        if getattr(dt_idx, "tz", None) is not None:
            return dt_idx.tz_convert("Asia/Kolkata").tz_localize(None)
        return dt_idx

    def _option_cache_key(self, opt_symbol: str, interval: str) -> str:
        return f"{opt_symbol}|{interval}"

    def _get_option_premium_interval(self) -> str:
        """Timeframe for option OHLC — use entry TF for EMA crossover (matches Sensibull chart)."""
        if getattr(self, "_active_strategy_type", None) == "ema_crossover":
            return getattr(self, "ema_entry_interval", "30m")
        return getattr(self, "interval", "5m")

    def _snap_to_nse_candle_open(self, ts: Any, interval_minutes: int) -> pd.Timestamp:
        """Align a timestamp to the NSE session candle open (09:15 origin)."""
        t = self._to_naive_timestamp(ts)
        day_open = t.normalize() + pd.Timedelta(hours=9, minutes=15)
        if t < day_open:
            return t
        elapsed_min = int((t - day_open).total_seconds() // 60)
        snapped_min = (elapsed_min // interval_minutes) * interval_minutes
        return day_open + pd.Timedelta(minutes=snapped_min)

    def _fetch_and_cache_option_ohlc(
        self,
        symbol: str,
        strike: float,
        option_type: str,
        from_date: Any,
        to_date: Any,
        interval: Optional[str] = None,
    ) -> tuple[Optional[str], Optional[pd.DataFrame]]:
        """Fetch option OHLC from Kite and cache keyed by (tradingsymbol, interval)."""
        if not self.kite_fetcher:
            return None, None

        interval = interval or self._get_option_premium_interval()

        opt_symbol, instrument_token = self.kite_fetcher.resolve_option_contract(
            symbol, strike, option_type, from_date
        )
        if not opt_symbol:
            return None, None

        cache_key = self._option_cache_key(opt_symbol, interval)
        cached = self._option_ohlc_cache.get(cache_key)
        if cached is not None and not cached.empty:
            return opt_symbol, cached

        opt_df = self.kite_fetcher.get_historical_ohlc(
            opt_symbol,
            interval,
            from_date,
            to_date,
            instrument_token=instrument_token,
        )
        if opt_df is None or opt_df.empty:
            return opt_symbol, None

        opt_df = opt_df.copy()
        opt_df.index = self._to_naive_index(opt_df.index)
        opt_df = opt_df.sort_index()
        self._option_ohlc_cache[cache_key] = opt_df
        print(f"DEBUG: Cached {len(opt_df)} option candles for {opt_symbol} @ {interval}")
        return opt_symbol, opt_df

    def _resample_nse_ohlc(self, df: pd.DataFrame, interval_minutes: int) -> pd.DataFrame:
        """Resample to NSE session bars (09:15, 09:45, 10:15, ...) like Sensibull/TradingView."""
        rule = f"{interval_minutes}min"
        return df.resample(rule, origin="start_day", offset="15min").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }).dropna()

    def _is_valid_ema_crossover(
        self,
        prev_ema20: float,
        prev_ema50: float,
        curr_ema20: float,
        curr_ema50: float,
        *,
        bullish: bool,
    ) -> bool:
        """True only when EMA20 and EMA50 actually cross (strict, no equal/touch)."""
        if min(prev_ema20, prev_ema50, curr_ema20, curr_ema50) <= 0:
            return False
        if bullish:
            return (prev_ema20 < prev_ema50) and (curr_ema20 > curr_ema50)
        return (prev_ema20 > prev_ema50) and (curr_ema20 < curr_ema50)

    # =====================================================
    # SYMBOL BACKTEST
    # =====================================================

    def _backtest_symbol(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        confidence_filter: float,
        exit_reduction_candles: int,
        interval: str = "5m",
        strategy_type: str = "default",
        cooldown_candles: int = 5
    ) -> List[Dict[str, Any]]:

        yf_symbol = self._to_yf_symbol(symbol)
        self._active_strategy_type = strategy_type

        entry_crossovers: Dict[Any, Dict[str, Any]] = {}
        exit_crossovers: Dict[Any, Dict[str, Any]] = {}

        if strategy_type == "ema_crossover":
            entry_interval = getattr(self, "ema_entry_interval", "30m")
            exit_interval = getattr(self, "ema_exit_interval", "15m")
            
            entry_min = self._interval_to_minutes(entry_interval)
            exit_min = self._interval_to_minutes(exit_interval)
            
            # Base interval is the minimum of the two timeframes
            base_interval = entry_interval if entry_min < exit_min else exit_interval
            base_min = min(entry_min, exit_min)
            self.interval = base_interval
            
            print(f"EMA Crossover Strategy: Entry Timeframe={entry_interval}, Exit Timeframe={exit_interval}")
            print(f"Downloading base data at timeframe: {base_interval}")
            
            df = self._download_historical_data(
                yf_symbol,
                start_date,
                end_date,
                interval=base_interval
            )
            
            if df is None or df.empty:
                print(f"Missing base data ({base_interval}) for multi-timeframe backtest of {symbol}")
                return []
                
            # Strip timezone from index to avoid timezone mismatch
            df.index = self._to_naive_index(df.index)
            df = df.sort_index()

            # Resample base data to entry timeframe (e.g. 30m), NSE 09:15 aligned
            if entry_min > base_min:
                df_entry = self._resample_nse_ohlc(df, entry_min)
            else:
                df_entry = df.copy()
            
            ema_short = self.strategy_config.get("ema", {}).get("short", 20)
            ema_long = self.strategy_config.get("ema", {}).get("long", 50)
            df_entry = calculate_indicators(df_entry, ema_short=ema_short, ema_long=ema_long)

            # Exit timeframe indicators MUST be computed on exit timeframe candles (e.g. 15m).
            df_exit = df.copy()
            df_exit = calculate_indicators(df_exit, ema_short=ema_short, ema_long=ema_long)

            # Pre-calculate ENTRY crossover signals (30m ONLY).
            # Confirm crossover on CLOSED 30m candle (curr). Enter at NEXT candle open.
            # NOTE: With open-time indexing, "next candle open" is curr.name + entry_min.
            for j in range(1, len(df_entry)):
                curr_row = df_entry.iloc[j]
                prev_row = df_entry.iloc[j - 1]

                curr_ema20 = float(curr_row.get(f"EMA{ema_short}", curr_row.get("EMA20", 0)))
                curr_ema50 = float(curr_row.get(f"EMA{ema_long}", curr_row.get("EMA50", 0)))
                prev_ema20 = float(prev_row.get(f"EMA{ema_short}", prev_row.get("EMA20", 0)))
                prev_ema50 = float(prev_row.get(f"EMA{ema_long}", prev_row.get("EMA50", 0)))

                entry_time = curr_row.name + timedelta(minutes=entry_min)  # next candle open (no lookahead)

                bullish = self._is_valid_ema_crossover(
                    prev_ema20, prev_ema50, curr_ema20, curr_ema50, bullish=True
                )
                bearish = self._is_valid_ema_crossover(
                    prev_ema20, prev_ema50, curr_ema20, curr_ema50, bullish=False
                )

                if bullish or bearish:
                    entry_crossovers[entry_time] = {
                        "timeframe": entry_interval,
                        "direction": "BULLISH" if bullish else "BEARISH",
                        "signal": "BUY CALL" if bullish else "BUY PUT",
                        "crossover_candle_open": curr_row.name,
                        "crossover_candle_close": curr_row.name + timedelta(minutes=entry_min),
                        "prev_ema20": prev_ema20,
                        "prev_ema50": prev_ema50,
                        "curr_ema20": curr_ema20,
                        "curr_ema50": curr_ema50,
                    }

            # Pre-calculate EXIT crossover signals (15m ONLY).
            # Confirm crossover on CLOSED 15m candle (curr). Exit at NEXT candle open.
            for j in range(1, len(df_exit)):
                curr_row = df_exit.iloc[j]
                prev_row = df_exit.iloc[j - 1]

                curr_ema20 = float(curr_row.get(f"EMA{ema_short}", curr_row.get("EMA20", 0)))
                curr_ema50 = float(curr_row.get(f"EMA{ema_long}", curr_row.get("EMA50", 0)))
                prev_ema20 = float(prev_row.get(f"EMA{ema_short}", prev_row.get("EMA20", 0)))
                prev_ema50 = float(prev_row.get(f"EMA{ema_long}", prev_row.get("EMA50", 0)))

                exit_time = curr_row.name + timedelta(minutes=exit_min)  # next candle open (no lookahead)

                bearish = self._is_valid_ema_crossover(
                    prev_ema20, prev_ema50, curr_ema20, curr_ema50, bullish=False
                )
                bullish = self._is_valid_ema_crossover(
                    prev_ema20, prev_ema50, curr_ema20, curr_ema50, bullish=True
                )

                if bullish or bearish:
                    exit_crossovers[exit_time] = {
                        "timeframe": exit_interval,
                        "direction": "BULLISH" if bullish else "BEARISH",
                        "crossover_candle_open": curr_row.name,
                        "crossover_candle_close": curr_row.name + timedelta(minutes=exit_min),
                        "prev_ema20": prev_ema20,
                        "prev_ema50": prev_ema50,
                        "curr_ema20": curr_ema20,
                        "curr_ema50": curr_ema50,
                    }
        else:
            print(f"Downloading {interval} data for {yf_symbol}")
            df = self._download_historical_data(
                yf_symbol,
                start_date,
                end_date,
                interval=interval
            )

            if df is None or df.empty:
                print(f"No data for {symbol}")
                return []

        # =========================
        # SAFE DATETIME INDEX
        # =========================

        df.index = self._to_naive_index(df.index)

        df = df.sort_index()

        print(f"Downloaded candles: {len(df)}")

        # =========================
        # INDICATORS
        # =========================

        ema_short = self.strategy_config.get("ema", {}).get("short", 20)
        ema_long = self.strategy_config.get("ema", {}).get("long", 50)
        df = calculate_indicators(df, ema_short=ema_short, ema_long=ema_long)
        self._last_candle_by_symbol[symbol] = df.iloc[-1]

        # =========================
        # SIGNALS
        # =========================

        if strategy_type == "ema_crossover":
            signals = []
            confidence_scores = []
            for k in range(len(df)):
                current_time = df.index[k]
                x = entry_crossovers.get(current_time)
                if x:
                    signals.append(x["signal"])
                    confidence_scores.append(1.0)
                    print(
                        f"[EMA_XOVER] crossover detected | tf={x['timeframe']} | "
                        f"dir={x['direction']} | entry_at={current_time} | "
                        f"prev(EMA20={x['prev_ema20']:.2f},EMA50={x['prev_ema50']:.2f}) -> "
                        f"curr(EMA20={x['curr_ema20']:.2f},EMA50={x['curr_ema50']:.2f})"
                    )
                else:
                    signals.append("NO TRADE")
                    confidence_scores.append(0.0)
            df["signal"] = signals
            df["confidence"] = confidence_scores
            
            print(f"Mapped crossover signals onto {self.interval} timeframe:")
            print(f"Signal counts: {df['signal'].value_counts().to_dict()}")
        else:
            df = self.strategy_adapter.generate_signals_with_confidence(
                df, 
                strategy_type=strategy_type, 
                config=self.strategy_config
            )

        if "MA9" not in df.columns:
            df["MA9"] = df["EMA20"]

        trades = []

        active_trade = None
        pending_entry = None
        last_closed_idx = -100

        # =================================================
        # MAIN LOOP
        # =================================================

        for i in range(20, len(df) - 2):

            current_row = df.iloc[i]
            signal = current_row.get("signal")
            confidence = current_row.get("confidence", 0)

            # =============================================
            # ENTRY
            # =============================================

            if active_trade is None:
                if strategy_type != "ema_crossover":
                    if confidence < confidence_filter:
                        continue

                if signal not in ["BUY CALL", "BUY PUT"]:
                    # For strict EMA strategy, keep waiting for option confirmation after equity crossover.
                    if strategy_type == "ema_crossover" and pending_entry is not None:
                        current_time = current_row.name
                        option_sig = pending_entry.get("option_signal_times", {}).get(current_time)
                        if option_sig is None:
                            continue
                        if pending_entry.get("signal") == "BUY CALL" and option_sig.get("direction") != "BULLISH":
                            continue
                        if pending_entry.get("signal") == "BUY PUT" and option_sig.get("direction") != "BEARISH":
                            continue

                        entry_idx = i
                        entry_row = df.iloc[entry_idx]
                        synthetic_signal_row = current_row.copy()
                        synthetic_signal_row["signal"] = pending_entry["signal"]
                        synthetic_signal_row["confidence"] = 1.0

                        active_trade = self._open_trade(
                            symbol=symbol,
                            signal_row=synthetic_signal_row,
                            entry_price=float(entry_row["Open"]),
                            entry_candle=entry_row,
                            entry_position=entry_idx,
                            df=df,
                            forced_strike=float(pending_entry["strike"])
                        )
                        if active_trade is None:
                            pending_entry = None
                            continue
                        active_trade["entry_signal_time"] = self._format_ts(current_time)

                        active_trade.update({
                            "entry_reason": "EMA_CROSSOVER_EQUITY_THEN_OPTION",
                            "entry_tf": pending_entry.get("entry_tf"),
                            "entry_equity_crossover_time": str(pending_entry.get("equity_crossover_time")),
                            "entry_equity_signal_time": str(pending_entry.get("equity_signal_time")),
                            "entry_option_signal_time": str(current_time),
                            "entry_option_ema20": float(option_sig.get("curr_ema20", 0)),
                            "entry_option_ema50": float(option_sig.get("curr_ema50", 0)),
                            "entry_option_prev_ema20": float(option_sig.get("prev_ema20", 0)),
                            "entry_option_prev_ema50": float(option_sig.get("prev_ema50", 0)),
                        })
                        print(
                            f"[EMA_XOVER] option crossover confirmed | tf={pending_entry.get('entry_tf')} | "
                            f"symbol={symbol} | strike={pending_entry.get('strike')} | "
                            f"signal={pending_entry.get('signal')} | entry_time={current_time} | "
                            f"opt_prev(EMA20={float(option_sig.get('prev_ema20', 0)):.2f},EMA50={float(option_sig.get('prev_ema50', 0)):.2f}) -> "
                            f"opt_curr(EMA20={float(option_sig.get('curr_ema20', 0)):.2f},EMA50={float(option_sig.get('curr_ema50', 0)):.2f})"
                        )
                        print(f"TRADE OPENED: {active_trade}")
                        pending_entry = None
                    continue

                if strategy_type == "ema_crossover":
                    # Stage-1: equity crossover occurred. Stage-2: wait for option strike crossover.
                    if pending_entry is None:
                        eq_x = entry_crossovers.get(current_row.name)
                        entry_idx = i
                        entry_row = df.iloc[entry_idx]
                        spot_for_strike = float(entry_row["Open"])
                        option_type = "CE" if signal == "BUY CALL" else "PE"
                        strike = self._get_nearest_otm_strike(symbol, spot_for_strike, option_type)
                        option_signal_times = self._build_option_crossover_signals(
                            symbol=symbol,
                            strike=float(strike),
                            option_type=option_type,
                            start_time=current_row.name,
                            end_time=df.index[-1],
                            interval=getattr(self, "ema_entry_interval", "30m"),
                            ema_short=self.strategy_config.get("ema", {}).get("short", 20),
                            ema_long=self.strategy_config.get("ema", {}).get("long", 50),
                        )

                        # Options-only: skip when option confirmation data is unavailable.
                        if not option_signal_times:
                            print(
                                f"[EMA_XOVER] option confirmation unavailable — entry skipped (options only) | "
                                f"symbol={symbol} | strike={strike} | signal={signal} | "
                                f"equity_signal_time={current_row.name}"
                            )
                            continue

                        pending_entry = {
                            "signal": signal,
                            "strike": float(strike),
                            "entry_tf": getattr(self, "ema_entry_interval", "30m"),
                            "equity_signal_time": current_row.name,
                            "equity_crossover_time": eq_x.get("crossover_candle_close") if eq_x else current_row.name,
                            "option_signal_times": option_signal_times,
                        }
                        print(
                            f"[EMA_XOVER] equity crossover armed | tf={pending_entry['entry_tf']} | "
                            f"symbol={symbol} | strike={strike} | signal={signal} | "
                            f"equity_signal_time={current_row.name} | option_crossovers_loaded={len(option_signal_times)}"
                        )

                    continue

                # consecutive trade cooldown filter
                if strategy_type != "ema_crossover":
                    if i - last_closed_idx < cooldown_candles:
                        continue

                if strategy_type == "ema_crossover":
                    # We never directly enter for strict EMA crossover now.
                    # Entry is handled only after option strike confirmation.
                    continue
                else:
                    entry_idx = i + 1
 
                if entry_idx >= len(df):
                    continue

                entry_row = df.iloc[entry_idx]

                active_trade = self._open_trade(
                    symbol=symbol,
                    signal_row=current_row,
                    entry_price=float(entry_row["Open"]),
                    entry_candle=entry_row,
                    entry_position=entry_idx,
                    df=df
                )
                if active_trade is None:
                    continue
                active_trade["entry_signal_time"] = self._format_ts(current_row.name)

                if strategy_type == "ema_crossover":
                    entry_time = entry_row.name
                    x = entry_crossovers.get(entry_time)
                    if x:
                        active_trade.update({
                            "entry_reason": "EMA_CROSSOVER_30M",
                            "entry_tf": x.get("timeframe"),
                            "entry_crossover_candle_open": str(x.get("crossover_candle_open")),
                            "entry_ema20": float(x.get("curr_ema20", 0)),
                            "entry_ema50": float(x.get("curr_ema50", 0)),
                            "entry_prev_ema20": float(x.get("prev_ema20", 0)),
                            "entry_prev_ema50": float(x.get("prev_ema50", 0)),
                        })
                        print(
                            f"[EMA_XOVER] trade entered | tf={x.get('timeframe')} | "
                            f"signal={x.get('signal')} | entry_time={entry_time} | "
                            f"EMA20={float(x.get('curr_ema20', 0)):.2f} EMA50={float(x.get('curr_ema50', 0)):.2f}"
                        )

                print(f"TRADE OPENED: {active_trade}")

                continue

            # =============================================
            # EXIT
            # =============================================

            should_exit = False
            exit_reason = None

            if active_trade is not None:
                entry_spot = active_trade.get('entry_spot', 0)
                entry_premium = active_trade.get('entry_premium', 0)
                option_type = active_trade.get('option_type', 'CE')
                
                # SL level only — no fixed TP, EMA reduction handles profit exits
                stop_premium = active_trade.get('stop_loss_premium', entry_premium * (1 - self.stop_loss_pct/100))

                current_spot_row = df.iloc[i]
                current_spot = float(current_spot_row.get('Close', current_spot_row.get('Low', entry_spot)))
                current_time = current_spot_row.name

                # Get current option premium (actual from cache or estimated via delta)
                estimated_premium = self._get_current_premium(
                    active_trade, current_spot, current_time
                )

                # 1. STOP LOSS Exit Checking
                stop_loss_type = getattr(self, "stop_loss_type", "candle")
                if stop_loss_type == "candle":
                    stop_spot = active_trade.get("stop_loss_spot")
                    if stop_spot is not None:
                        if option_type == "CE" and current_spot <= stop_spot:
                            should_exit = True
                            exit_reason = 'STOP_LOSS'
                            print(f"CANDLE STOP LOSS HIT for CE: spot={current_spot:.2f} <= stop={stop_spot:.2f}")
                        elif option_type == "PE" and current_spot >= stop_spot:
                            should_exit = True
                            exit_reason = 'STOP_LOSS'
                            print(f"CANDLE STOP LOSS HIT for PE: spot={current_spot:.2f} >= stop={stop_spot:.2f}")
                elif stop_loss_type == "percentage":
                    stop_premium = active_trade.get("stop_loss_premium")
                    if stop_premium is not None and estimated_premium <= stop_premium:
                        should_exit = True
                        exit_reason = 'STOP_LOSS'
                        print(f"PERCENTAGE STOP LOSS HIT: est_premium={estimated_premium:.2f} <= stop={stop_premium:.2f}")
                elif stop_loss_type == "ema20":
                    ema20 = float(current_spot_row.get("EMA20", 0))
                    if ema20 > 0:
                        if option_type == "CE" and current_spot < ema20:
                            should_exit = True
                            exit_reason = 'STOP_LOSS'
                            print(f"EMA20 STOP LOSS HIT for CE: spot={current_spot:.2f} < EMA20={ema20:.2f}")
                        elif option_type == "PE" and current_spot > ema20:
                            should_exit = True
                            exit_reason = 'STOP_LOSS'
                            print(f"EMA20 STOP LOSS HIT for PE: spot={current_spot:.2f} > EMA20={ema20:.2f}")

                # 2. Strategy-specific EXIT (prioritized)
                if not should_exit and strategy_type == "ema_crossover":
                    # Exit happens immediately after opposite crossover on EXIT timeframe ONLY (e.g. 15m).
                    # We place the exit signal on the NEXT candle open time already, so exit at CURRENT open.
                    x = exit_crossovers.get(current_time)
                    if x:
                        if option_type == "CE" and x["direction"] == "BEARISH":
                            should_exit = True
                            exit_reason = "EMA_CROSSOVER"
                        elif option_type == "PE" and x["direction"] == "BULLISH":
                            should_exit = True
                            exit_reason = "EMA_CROSSOVER"

                        if should_exit:
                            print(
                                f"[EMA_XOVER] trade exit signal | tf={x['timeframe']} | opt={option_type} | "
                                f"exit_at={current_time} | dir={x['direction']} | "
                                f"prev(EMA20={x['prev_ema20']:.2f},EMA50={x['prev_ema50']:.2f}) -> "
                                f"curr(EMA20={x['curr_ema20']:.2f},EMA50={x['curr_ema50']:.2f})"
                            )

                # 3. SAME DAY EXIT — force close at EOD (intraday rule)
                if not should_exit and strategy_type != 'ema_crossover':
                    is_last_candle = False
                    if interval == "30m":
                        is_last_candle = (current_time.hour == 15 and current_time.minute >= 15)
                    elif interval == "15m":
                        is_last_candle = (current_time.hour == 15 and current_time.minute >= 15)
                    else:  # 5m or default
                        is_last_candle = (current_time.hour == 15 and current_time.minute >= 25)

                    if current_time.hour == 15 and is_last_candle:
                        should_exit = True
                        exit_reason = 'INTRADAY_CLOSE'
                        print(f"INTRADAY EXIT (EOD): {current_time}")

                # 0. Take Profit (Percentage) Exit Checking (disabled for strict EMA crossover strategy)
                if not should_exit and strategy_type != "ema_crossover" and getattr(self, "exit_mode", "percentage") == "percentage":
                    target_premium = active_trade.get("target_premium")
                    if target_premium is not None and estimated_premium >= target_premium:
                        should_exit = True
                        exit_reason = 'TAKE_PROFIT'
                        print(f"TAKE PROFIT HIT: est_premium={estimated_premium:.2f} >= target={target_premium:.2f}")

                # 4. Strategic exit
                if not should_exit and strategy_type != "ema_crossover":
                    exit_mode = getattr(self, "exit_mode", "percentage")
                    if exit_mode == "ema_crossover" or strategy_type == 'ema_crossover':
                        if i > 0:
                            ema_short = self.strategy_config.get("ema", {}).get("short", 20)
                            ema_long = self.strategy_config.get("ema", {}).get("long", 50)
                            curr_ema_short = float(current_spot_row.get(f"EMA{ema_short}", current_spot_row.get("EMA20", 0)))
                            curr_ema_long = float(current_spot_row.get(f"EMA{ema_long}", current_spot_row.get("EMA50", 0)))
                            
                            prev_spot_row = df.iloc[i - 1]
                            prev_ema_short = float(prev_spot_row.get(f"EMA{ema_short}", prev_spot_row.get("EMA20", 0)))
                            prev_ema_long = float(prev_spot_row.get(f"EMA{ema_long}", prev_spot_row.get("EMA50", 0)))
                            
                            if curr_ema_short > 0 and curr_ema_long > 0 and prev_ema_short > 0 and prev_ema_long > 0:
                                if option_type == 'CE' and (prev_ema_short >= prev_ema_long) and (curr_ema_short < curr_ema_long):
                                    should_exit = True
                                    exit_reason = 'EMA_CROSSOVER'
                                elif option_type == 'PE' and (prev_ema_short <= prev_ema_long) and (curr_ema_short > curr_ema_long):
                                    should_exit = True
                                    exit_reason = 'EMA_CROSSOVER'
                    
                    if should_exit and exit_reason == 'EMA_CROSSOVER':
                        print(f"EMA crossover exit for {symbol} | {option_type} | est_premium={estimated_premium:.2f}")
                    else:
                        if self.ema_spread_reduction_enabled and self._check_ema_spread_reduction(df, i, exit_reduction_candles):
                            should_exit = True
                            exit_reason = 'EMA_REDUCTION'
                            print(f"EMA spread reduction exit for {symbol} | est_premium={estimated_premium:.2f} | entry={entry_premium:.2f}")
            
            if should_exit:
                exit_signal_time = self._format_ts(current_row.name)

                if exit_reason == "INTRADAY_CLOSE":
                    exit_idx = i
                elif strategy_type == "ema_crossover" and exit_reason == "EMA_CROSSOVER":
                    exit_idx = i
                else:
                    # Signal on closed candle i → execute at next candle open (i+1)
                    exit_idx = i + 1

                if exit_idx >= len(df):
                    break

                exit_row = df.iloc[exit_idx]
                if exit_reason == "INTRADAY_CLOSE":
                    exit_spot = float(exit_row["Close"])
                else:
                    exit_spot = float(exit_row["Open"])

                closed_trade = self._close_trade(
                    trade=active_trade,
                    exit_spot=exit_spot,
                    exit_candle=exit_row,
                    exit_reason=exit_reason
                )
                closed_trade["exit_signal_time"] = exit_signal_time

                if strategy_type == "ema_crossover" and exit_reason == "EMA_CROSSOVER":
                    exit_time = exit_row.name
                    x = exit_crossovers.get(exit_time)
                    if x:
                        closed_trade.update({
                            "exit_tf": x.get("timeframe"),
                            "exit_ema20": float(x.get("curr_ema20", closed_trade.get("exit_ema20", 0))),
                            "exit_ema50": float(x.get("curr_ema50", 0)),
                            "exit_prev_ema20": float(x.get("prev_ema20", 0)),
                            "exit_prev_ema50": float(x.get("prev_ema50", 0)),
                        })
                        print(
                            f"[EMA_XOVER] trade exited | tf={x.get('timeframe')} | opt={option_type} | "
                            f"exit_time={exit_time} | EMA20={float(x.get('curr_ema20', 0)):.2f} EMA50={float(x.get('curr_ema50', 0)):.2f}"
                        )

                trades.append(closed_trade)

                print(f"TRADE CLOSED: {closed_trade}")

                active_trade = None
                last_closed_idx = exit_idx

        # =============================================
        # FORCE CLOSE REMAINING TRADE
        # =============================================

        if active_trade is not None:
            final_row = df.iloc[-1]
            print(
                f"\n[FORCE CLOSE] {symbol} | trade still open at end of backtest | "
                f"exit at last candle {final_row.name} | close={float(final_row['Close']):.2f}"
            )
            closed_trade = self._close_trade(
                trade=active_trade,
                exit_spot=float(final_row["Close"]),
                exit_candle=final_row,
                exit_reason="FORCED_EXIT_END_OF_BACKTEST",
            )
            capital_released = closed_trade.get("capital_deployed", 0)
            print(
                f"[FORCE CLOSE] {symbol} | capital released={capital_released:.2f} | "
                f"gross_pnl={closed_trade.get('gross_pnl_amount', 0):.2f} | "
                f"status={closed_trade.get('status')}"
            )
            trades.append(closed_trade)

        print(f"FINAL TRADE COUNT FOR {symbol}: {len(trades)}")

        return trades

    # =====================================================
    # OPEN TRADE
    # =====================================================

    def _open_trade(
        self,
        symbol: str,
        signal_row: pd.Series,
        entry_price: float,
        entry_candle: pd.Series,
        entry_position: int,
        df: pd.DataFrame,
        forced_strike: Optional[float] = None
    ) -> Optional[Dict[str, Any]]:

        signal = signal_row.get("signal", "")
        option_type = "CE" if signal == "BUY CALL" else "PE"
        entry_spot = entry_price

        # Nearest OTM strike
        strike = float(forced_strike) if forced_strike is not None else self._get_nearest_otm_strike(symbol, entry_spot, option_type)

        # Estimate entry option premium (≈ 0.8% of spot for near-OTM)
        entry_premium = self._estimate_entry_premium(entry_spot, strike)
        option_price_source = "estimated"

        opt_symbol = None
        option_ohlc_interval = self._get_option_premium_interval()
        if self.kite_fetcher:
            try:
                entry_ts = self._to_naive_timestamp(entry_candle.name)
                exit_ts = self._to_naive_timestamp(df.index[-1])
                from_date = entry_ts.replace(hour=0, minute=0, second=0, microsecond=0)
                to_date = exit_ts.replace(hour=23, minute=59, second=59, microsecond=0)

                opt_symbol, opt_df = self._fetch_and_cache_option_ohlc(
                    symbol=symbol,
                    strike=strike,
                    option_type=option_type,
                    from_date=from_date,
                    to_date=to_date,
                    interval=option_ohlc_interval,
                )

                temp_trade = {
                    "opt_symbol": opt_symbol,
                    "option_ohlc_interval": option_ohlc_interval,
                }
                actual_entry = self._lookup_option_premium(
                    temp_trade, entry_candle.name, price_field="Open"
                )
                if actual_entry is not None:
                    entry_premium = actual_entry
                    option_price_source = "actual"
                    print(
                        f"DEBUG: Entry premium for {opt_symbol} at {entry_candle.name} "
                        f"({option_ohlc_interval}): {entry_premium:.2f} (Open)"
                    )
                elif opt_symbol:
                    print(
                        f"WARN: No option candle match for {opt_symbol} at {entry_candle.name} "
                        f"({option_ohlc_interval}) — using estimated premium {entry_premium:.2f}"
                    )
            except Exception as e:
                import traceback
                print(f"Error fetching option OHLC from Kite for {symbol}: {e}")
                traceback.print_exc()

        # Fetch actual lot size from Zerodha API or fallback
        lot_size = None
        if self.kite_fetcher:
            try:
                lot_size = self.kite_fetcher.get_lot_size(symbol)
            except Exception as e:
                print(f"Error fetching lot size from Kite for {symbol}: {e}")
        
        if lot_size is None:
            # Fallback to local lot map loaded at startup
            lot_size = self.lot_map.get(symbol.replace(".NS", "").strip().upper())
            
        if lot_size is None:
            # Absolute default fallbacks for index options only
            sym_upper = symbol.replace(".NS", "").strip().upper()
            if "NIFTY" in sym_upper:
                if "BANK" in sym_upper:
                    lot_size = 15
                elif "FIN" in sym_upper:
                    lot_size = 25
                elif "MID" in sym_upper:
                    lot_size = 75
                else:
                    lot_size = 75

        # --- Options-only gate: never simulate equity / estimated-premium trades ---
        skip_reason = self._option_trade_skip_reason(
            opt_symbol=opt_symbol,
            option_price_source=option_price_source,
            lot_size=lot_size,
            entry_premium=entry_premium,
        )
        if skip_reason:
            print(f"[OPTIONS ONLY] Skipped {symbol} {option_type} strike={strike}: {skip_reason}")
            return None

        underlying = symbol.replace(".NS", "").strip().upper()
        instrument_symbol = opt_symbol or f"{underlying}{int(strike) if strike == int(strike) else strike}{option_type}"

        # Stop loss calculation
        stop_loss_type = getattr(self, "stop_loss_type", "candle")
        stop_loss_pct = getattr(self, "stop_loss_pct", 10.0)
        stop_loss_candle = getattr(self, "stop_loss_candle", 15)

        stop_loss_spot = None
        stop_loss_premium = None

        if stop_loss_type == "candle":
            interval_str = getattr(self, "interval", "5m")
            try:
                if "m" in interval_str:
                    interval_minutes = int(interval_str.replace("m", ""))
                elif "h" in interval_str:
                    interval_minutes = int(interval_str.replace("h", "")) * 60
                else:
                    interval_minutes = 5
            except Exception:
                interval_minutes = 5

            lookback_candles = max(1, stop_loss_candle // interval_minutes)
            start_idx = max(0, entry_position - lookback_candles)
            lookback_slice = df.iloc[start_idx:entry_position]
            
            if not lookback_slice.empty:
                if option_type == "CE":
                    lowest_low = float(lookback_slice["Low"].min())
                    # Use a very subtle buffer (0.05%) below the swing low
                    stop_loss_spot = lowest_low * 0.9995
                else:
                    highest_high = float(lookback_slice["High"].max())
                    # Use a very subtle buffer (0.05%) above the swing high
                    stop_loss_spot = highest_high * 1.0005
            else:
                stop_loss_spot = float(df.iloc[0]["Open"])
                
            stop_loss_premium = self._estimate_entry_premium(stop_loss_spot, strike)
        elif stop_loss_type == "percentage":
            stop_loss_premium = round(entry_premium * (1 - stop_loss_pct/100), 2)
            
        take_profit_pct = getattr(self, "take_profit_pct", 20.0)
        target_premium = round(entry_premium * (1 + take_profit_pct/100), 2)

        sl_display = f"SL Spot={stop_loss_spot:.2f}" if stop_loss_type == "candle" else f"SL Premium={stop_loss_premium:.2f}" if stop_loss_premium else "SL Disabled"
        print(f"  Option: {option_type} Strike={strike} | Premium={entry_premium:.2f} | {sl_display} | TP={target_premium:.2f} | Lot Size={lot_size}")

        return {
            "symbol": underlying,
            "underlying": underlying,
            "instrument_symbol": instrument_symbol,
            "signal": signal,
            "option_type": option_type,
            "entry_spot": entry_spot,
            "entry_strike": strike,
            "entry_premium": entry_premium,
            "entry_price": entry_premium,
            "entry_spot_price": entry_spot,
            "option_price_source": option_price_source,
            "stop_loss_premium": stop_loss_premium,
            "stop_loss_spot": stop_loss_spot,
            "target_premium": target_premium,
            "stop_loss": stop_loss_premium if stop_loss_premium else 0.0,
            "confidence_level": signal_row.get("confidence", 0),
            "entry_time": self._format_ts(entry_candle.name),
            "entry_exec_time": self._format_ts(entry_candle.name),
            "entry_position": entry_position,
            "lot_size": lot_size,
            "status": "OPEN",
            "opt_symbol": opt_symbol,
            "option_ohlc_interval": option_ohlc_interval,
        }

    def _option_trade_skip_reason(
        self,
        *,
        opt_symbol: Optional[str],
        option_price_source: str,
        lot_size: Optional[int],
        entry_premium: float,
    ) -> Optional[str]:
        """Return a reason string if this entry must not be opened (options-only mode)."""
        if not self.kite_fetcher:
            return "Zerodha login required — cannot fetch option premiums"
        if not opt_symbol:
            return "option contract not resolved"
        if option_price_source != "actual":
            return "actual option OHLC premium unavailable (would use spot estimate)"
        if not lot_size or int(lot_size) <= 1:
            return f"invalid F&O lot size ({lot_size})"
        if entry_premium <= 0:
            return "invalid entry premium"
        return None

    def _build_option_crossover_signals(
        self,
        symbol: str,
        strike: float,
        option_type: str,
        start_time: Any,
        end_time: Any,
        interval: str,
        ema_short: int,
        ema_long: int,
    ) -> Dict[Any, Dict[str, Any]]:
        """
        Build strike-option crossover map keyed by NEXT candle open timestamp.
        Used to confirm option crossover after underlying crossover.
        """
        signals: Dict[Any, Dict[str, Any]] = {}
        if not self.kite_fetcher:
            print(f"[EMA_XOVER] option confirmation unavailable (no kite session) for {symbol} {strike} {option_type}")
            return signals

        try:
            from_dt = self._to_naive_timestamp(start_time)
            to_dt = self._to_naive_timestamp(end_time)
            opt_symbol, opt_df = self._fetch_and_cache_option_ohlc(
                symbol=symbol,
                strike=strike,
                option_type=option_type,
                from_date=from_dt,
                to_date=to_dt,
                interval=interval,
            )
            if opt_df is None or opt_df.empty:
                print(f"[EMA_XOVER] no option candles for {symbol} {strike} {option_type} in {interval}")
                return signals

            opt_df = opt_df.copy()
            opt_df = opt_df.sort_index().dropna()
            opt_df = calculate_indicators(opt_df, ema_short=ema_short, ema_long=ema_long)

            interval_minutes = 5
            if "m" in interval:
                interval_minutes = int(interval.replace("m", ""))
            elif "h" in interval:
                interval_minutes = int(interval.replace("h", "")) * 60

            for j in range(1, len(opt_df)):
                prev_row = opt_df.iloc[j - 1]
                curr_row = opt_df.iloc[j]
                prev_ema20 = float(prev_row.get(f"EMA{ema_short}", prev_row.get("EMA20", 0)))
                prev_ema50 = float(prev_row.get(f"EMA{ema_long}", prev_row.get("EMA50", 0)))
                curr_ema20 = float(curr_row.get(f"EMA{ema_short}", curr_row.get("EMA20", 0)))
                curr_ema50 = float(curr_row.get(f"EMA{ema_long}", curr_row.get("EMA50", 0)))

                bullish = self._is_valid_ema_crossover(
                    prev_ema20, prev_ema50, curr_ema20, curr_ema50, bullish=True
                )
                bearish = self._is_valid_ema_crossover(
                    prev_ema20, prev_ema50, curr_ema20, curr_ema50, bullish=False
                )
                if not (bullish or bearish):
                    continue

                entry_time = curr_row.name + timedelta(minutes=interval_minutes)
                if entry_time < from_dt:
                    continue

                signals[entry_time] = {
                    "direction": "BULLISH" if bullish else "BEARISH",
                    "prev_ema20": prev_ema20,
                    "prev_ema50": prev_ema50,
                    "curr_ema20": curr_ema20,
                    "curr_ema50": curr_ema50,
                    "option_crossover_candle_open": curr_row.name,
                    "option_crossover_candle_close": curr_row.name + timedelta(minutes=interval_minutes),
                }

            return signals
        except Exception as e:
            print(f"[EMA_XOVER] option confirmation error for {symbol} {strike} {option_type}: {e}")
            return signals

    # =====================================================
    # EXIT CONDITION
    # =====================================================

    def _check_exit_condition(
        self,
        df: pd.DataFrame,
        current_idx: int,
        trade: Dict[str, Any],
        exit_reduction_candles: int
    ) -> bool:

        try:

            if current_idx < exit_reduction_candles:
                return False

            spreads = []

            start_idx = (
                current_idx -
                exit_reduction_candles +
                1
            )

            for i in range(start_idx, current_idx + 1):

                row = df.iloc[i]

                ma9 = float(
                    row.get("MA9", 0)
                )

                ema20 = float(
                    row.get("EMA20", 0)
                )

                spread = abs(ma9 - ema20)

                spreads.append(spread)

            reducing = True

            for i in range(1, len(spreads)):

                if spreads[i] >= spreads[i - 1]:

                    reducing = False

                    break

            # =========================================
            # MAX HOLDING FALLBACK
            # =========================================

            entry_position = trade.get(
                "entry_position",
                current_idx
            )

            candles_held = (
                current_idx -
                entry_position
            )

            if candles_held >= MAX_HOLDING_CANDLES:

                print(
                    f"FORCED EXIT: "
                    f"Held {candles_held} candles"
                )

                return True

            return reducing

        except Exception as e:

            print(f"EXIT CONDITION ERROR: {e}")

            return False

    def _check_ema_spread_reduction(self, df: pd.DataFrame, current_idx: int, exit_reduction_candles: int) -> bool:
        """
        Check if EMA spread is reducing.
        If exit_reduction_candles=1, it checks if current spread < previous spread.
        """
        try:
            if current_idx < 1:
                return False
            
            curr_row = df.iloc[current_idx]
            prev_row = df.iloc[current_idx - 1]
            
            curr_spread = abs(float(curr_row.get('MA9', 0)) - float(curr_row.get('EMA20', 0)))
            prev_spread = abs(float(prev_row.get('MA9', 0)) - float(prev_row.get('EMA20', 0)))
            
            # If we need more than 1 candle of confirmation
            if exit_reduction_candles > 1:
                spreads = []
                start_idx = max(0, current_idx - exit_reduction_candles)
                for i in range(start_idx, current_idx + 1):
                    row = df.iloc[i]
                    spreads.append(abs(float(row.get('MA9', 0)) - float(row.get('EMA20', 0))))
                
                for i in range(1, len(spreads)):
                    if spreads[i] >= spreads[i-1]:
                        return False
                return True
            
            return curr_spread < prev_spread
        except Exception as e:
            print(f"EMA SPREAD REDUCTION ERROR: {e}")
            return False

    def _format_ts(self, ts: Any) -> str:
        """Normalize timestamp to naive string for storage/display."""
        return self._to_naive_timestamp(ts).strftime("%Y-%m-%d %H:%M:%S")

    def _lookup_option_premium(
        self,
        trade: Dict[str, Any],
        timestamp: Any,
        price_field: str = "Open",
        max_diff_seconds: Optional[int] = None,
    ) -> Optional[float]:
        """Look up actual option premium from cached OHLC at a candle timestamp."""
        opt_symbol = trade.get("opt_symbol")
        interval = trade.get("option_ohlc_interval") or self._get_option_premium_interval()
        if not opt_symbol:
            return None

        cache_key = self._option_cache_key(opt_symbol, interval)
        if cache_key not in self._option_ohlc_cache:
            return None

        opt_data = self._option_ohlc_cache[cache_key]
        interval_min = self._interval_to_minutes(interval)
        if max_diff_seconds is None:
            max_diff_seconds = interval_min * 60

        try:
            time_ts = self._snap_to_nse_candle_open(timestamp, interval_min)
            opt_data = opt_data.copy()
            opt_data.index = self._to_naive_index(opt_data.index)

            fields_to_try = [price_field]
            if price_field != "Close":
                fields_to_try.append("Close")

            for field in fields_to_try:
                if time_ts in opt_data.index:
                    val = opt_data.loc[time_ts][field]
                    premium = float(val.iloc[0]) if isinstance(val, pd.Series) else float(val)
                    if premium > 0:
                        return premium

                closest_idx = opt_data.index.get_indexer([time_ts], method="nearest")[0]
                if closest_idx != -1:
                    time_diff = abs((opt_data.index[closest_idx] - time_ts).total_seconds())
                    if time_diff <= max_diff_seconds:
                        val = opt_data.iloc[closest_idx][field]
                        premium = float(val.iloc[0]) if isinstance(val, pd.Series) else float(val)
                        if premium > 0:
                            return premium
        except Exception as e:
            print(f"Option premium lookup error for {opt_symbol}: {e}")
        return None

    def _get_current_premium(
        self,
        trade: Dict[str, Any],
        current_spot: float,
        current_time: Any,
        price_field: str = "Close",
    ) -> float:
        """
        Premium for exit-condition checks on the current (signal) candle.
        Uses option Close when available; otherwise delta estimate from spot move.
        """
        actual = self._lookup_option_premium(trade, current_time, price_field=price_field)
        if actual is not None:
            return actual

        entry_premium = trade.get("entry_premium", 0)
        entry_spot = trade.get("entry_spot", 0)
        option_type = trade.get("option_type", "CE")
        return self._estimate_exit_premium(entry_premium, entry_spot, current_spot, option_type)

    # =====================================================
    # OPTION PREMIUM HELPERS
    # =====================================================

    def _get_nearest_otm_strike(self, symbol: str, spot: float, option_type: str) -> float:
        """
        Returns the nearest OTM strike price.
        CE -> first strike ABOVE spot
        PE -> first strike BELOW spot
        If Zerodha Kite fetcher is available, it fetches actual existing strikes.
        Otherwise, falls back to mathematical estimation.
        """
        valid_strikes = []
        if self.kite_fetcher:
            try:
                valid_strikes = self.kite_fetcher.get_valid_strikes(symbol)
            except Exception as e:
                print(f"Error fetching valid strikes from Kite for {symbol}: {e}")

        if valid_strikes:
            if option_type == "CE":
                above_strikes = [s for s in valid_strikes if s > spot]
                if above_strikes:
                    return float(min(above_strikes))
                return float(min(valid_strikes, key=lambda s: abs(s - spot)))
            else:
                below_strikes = [s for s in valid_strikes if s < spot]
                if below_strikes:
                    return float(max(below_strikes))
                return float(min(valid_strikes, key=lambda s: abs(s - spot)))

        # Fallback to mathematical estimation
        if spot >= 20000:     # NIFTY / BANKNIFTY range
            step = 100 if spot >= 40000 else 50
        elif spot >= 5000:
            step = 25
        elif spot >= 1000:
            step = 10
        else:
            step = 5

        if option_type == "CE":
            strike = math.ceil(spot / step) * step
            if strike <= spot:   # already at grid boundary
                strike += step
        else:
            strike = math.floor(spot / step) * step
            if strike >= spot:
                strike -= step

        return float(strike)

    def _estimate_entry_premium(self, spot: float, strike: float) -> float:
        """
        Estimate entry option premium for a near-OTM option.
        Approximation: premium ≈ OPTION_PREMIUM_PCT × spot
        Adjusted slightly for how far OTM we are.
        """
        moneyness_pct = abs(spot - strike) / spot
        # Reduce premium if further OTM
        adj = max(0.3, 1.0 - moneyness_pct * 8)
        premium = spot * OPTION_PREMIUM_PCT * adj
        return max(1.0, round(premium, 2))

    def _estimate_exit_premium(
        self,
        entry_premium: float,
        entry_spot: float,
        exit_spot: float,
        option_type: str
    ) -> float:
        """
        Estimate exit option premium using delta approximation.
        delta ≈ 0.40 for near-OTM options.
        For CE: premium rises when spot rises.
        For PE: premium rises when spot falls.
        """
        spot_move = exit_spot - entry_spot
        if option_type == "CE":
            premium_change = OPTION_DELTA * spot_move
        else:
            premium_change = -OPTION_DELTA * spot_move
        exit_premium = entry_premium + premium_change
        return max(0.01, round(exit_premium, 2))

    # =====================================================
    # CLOSE TRADE
    # =====================================================

    def _close_trade(
        self,
        trade: Dict[str, Any],
        exit_spot: float,
        exit_candle: pd.Series,
        exit_reason: str = "UNKNOWN"
    ) -> Dict[str, Any]:

        entry_spot    = float(trade.get("entry_spot") or 0)
        entry_premium = float(trade.get("entry_premium") or trade.get("entry_price") or 0)
        option_type   = trade.get("option_type", "CE")

        # Execution fill at exit candle open (or close for forced EOD exit)
        price_field = "Close" if exit_reason in ("INTRADAY_CLOSE", "FORCED_EXIT_END_OF_BACKTEST") else "Open"
        actual_exit_premium = self._lookup_option_premium(trade, exit_candle.name, price_field=price_field)
        exit_price_source = "actual" if actual_exit_premium is not None else "estimated"

        if actual_exit_premium is not None:
            exit_premium = actual_exit_premium
        else:
            exit_premium = self._estimate_exit_premium(
                entry_premium, entry_spot, exit_spot, option_type
            )

        stop_loss_premium = trade.get("stop_loss_premium")
        target_premium    = trade.get("target_premium")

        if exit_reason == "STOP_LOSS" and getattr(self, "stop_loss_type", "candle") == "percentage" and stop_loss_premium is not None:
            exit_premium = max(float(stop_loss_premium), exit_premium)

        if exit_reason == "TAKE_PROFIT" and target_premium is not None:
            exit_premium = min(float(target_premium), exit_premium)

        exit_premium = max(0.01, round(exit_premium, 2))

        # P&L on option premium
        pnl_points  = round(exit_premium - entry_premium, 2)
        pnl_percent = round((pnl_points / entry_premium) * 100, 2)

        # Hard-cap pnl_percent for STOP_LOSS to eliminate floating-point drift
        if exit_reason == "STOP_LOSS" and getattr(self, "stop_loss_type", "candle") == "percentage":
            pnl_percent = max(pnl_percent, -getattr(self, "stop_loss_pct", 10.0))

        # Calculate cash profit/loss in rupees (after trade charges)
        lot_size = int(trade.get("lot_size", 1))
        capital_deployed = round(entry_premium * lot_size, 2)
        gross_pnl_amount = round(pnl_points * lot_size, 2)
        trade_charge = TRADE_CHARGE_PER_TRADE
        net_pnl_amount = round(gross_pnl_amount - trade_charge, 2)
        pnl_percent_rupees = (
            round((net_pnl_amount / capital_deployed) * 100, 2)
            if capital_deployed > 0 else 0.0
        )

        exit_time = self._format_ts(exit_candle.name)
        try:
            td = pd.to_datetime(exit_time) - pd.to_datetime(trade["entry_time"])
            holding_time_hours = round(td.total_seconds() / 3600.0, 2)
        except Exception:
            holding_time_hours = 0.0

        trade.update({
            "exit_time":          exit_time,
            "exit_exec_time":     exit_time,
            "exit_spot":          float(exit_spot),
            "exit_price":         float(exit_premium),
            "exit_premium":       float(exit_premium),
            "exit_price_source":  exit_price_source,
            "pnl_points":         pnl_points,
            "pnl_percent":        pnl_percent,
            "lot_size":           lot_size,
            "capital_deployed":   capital_deployed,
            "gross_pnl_amount":   gross_pnl_amount,
            "trade_charge":       trade_charge,
            "pnl_amount":         net_pnl_amount,
            "pnl_percent_rupees": pnl_percent_rupees,
            "holding_time":       holding_time_hours,
            "status": (
                "FORCED_EXIT_END_OF_BACKTEST"
                if exit_reason == "FORCED_EXIT_END_OF_BACKTEST"
                else "CLOSED"
            ),
            "exit_ma9":      float(exit_candle.get("MA9",  exit_candle.get("EMA20", 0))),
            "exit_ema20":    float(exit_candle.get("EMA20", 0)),
            "exit_reason":   exit_reason,
        })
        return trade

    def _finalize_backtest_trades(
        self,
        trades: List[Dict[str, Any]],
        end_date: str,
    ) -> List[Dict[str, Any]]:
        """Force-close any trades still marked OPEN before final statistics."""
        open_trades = [t for t in trades if t.get("status") == "OPEN"]
        if not open_trades:
            return trades

        print(f"\n========== FINALIZING {len(open_trades)} OPEN TRADE(S) ==========")
        closed = [t for t in trades if t.get("status") != "OPEN"]

        for trade in open_trades:
            symbol = trade.get("symbol", "")
            last_row = self._last_candle_by_symbol.get(symbol)
            if last_row is None:
                yf_symbol = self._to_yf_symbol(symbol)
                hist = self._download_historical_data(
                    yf_symbol,
                    start_date=end_date,
                    end_date=end_date,
                    interval=getattr(self, "interval", "5m"),
                )
                if hist is not None and not hist.empty:
                    last_row = hist.sort_index().iloc[-1]
                    self._last_candle_by_symbol[symbol] = last_row

            if last_row is None:
                print(f"[FORCE CLOSE] WARNING: no market data for {symbol}; skipping open trade")
                continue

            print(
                f"[FORCE CLOSE] {symbol} | trade_id={trade.get('trade_id', '?')} | "
                f"last candle={last_row.name} | close={float(last_row['Close']):.2f}"
            )
            finalized = self._close_trade(
                trade=trade,
                exit_spot=float(last_row["Close"]),
                exit_candle=last_row,
                exit_reason="FORCED_EXIT_END_OF_BACKTEST",
            )
            print(
                f"[FORCE CLOSE] capital released={finalized.get('capital_deployed', 0):.2f} | "
                f"gross_pnl={finalized.get('gross_pnl_amount', 0):.2f} | "
                f"available after release (simulated): entry capital + gross P&L"
            )
            closed.append(finalized)

        return closed

    # =====================================================
    # DOWNLOAD DATA
    # =====================================================

    def _download_historical_data(
        self,
        yf_symbol: str,
        start_date: str,
        end_date: str,
        interval: str = "5m"
    ) -> Optional[pd.DataFrame]:
        """
        Download OHLCV data from Yahoo Finance.
        yfinance restricts intraday data to the last ~60 days.
        If the requested range exceeds this, we clip the start date and warn.
        """
        try:
            # Prefer Zerodha Kite historical data if available
            if self.kite_fetcher:
                # Use raw symbol for Kite
                kite_sym = yf_symbol.replace(".NS", "")
                from_dt = datetime.strptime(start_date, "%Y-%m-%d")
                to_dt = datetime.strptime(end_date, "%Y-%m-%d")
                
                # Check if from_dt is after to_dt (sanity check)
                if from_dt <= to_dt:
                    hist = self.kite_fetcher.get_historical_ohlc(kite_sym, interval, from_dt, to_dt)
                    if hist is not None and not hist.empty:
                        print(f"  Fetched {len(hist)} candles via Zerodha Kite API for {kite_sym}")
                        return hist

            # Fallback to Yahoo: apply 60-day limitation for intraday data
            yf_start_date = start_date
            if interval in ["5m", "15m", "30m"]:
                today = datetime.now()
                max_start_dt = today - timedelta(days=YF_5M_MAX_DAYS)
                req_start = datetime.strptime(start_date, "%Y-%m-%d")
                
                if req_start < max_start_dt:
                    adj_start = max_start_dt.strftime("%Y-%m-%d")
                    print(f"WARNING: Yahoo {interval} data only available for last {YF_5M_MAX_DAYS} days. "
                          f"Adjusting start from {start_date} -> {adj_start}")
                    yf_start_date = adj_start
                    
                req_end = datetime.strptime(end_date, "%Y-%m-%d")
                if req_end < max_start_dt:
                     print(f"  Trying Yahoo fallback for {yf_symbol}... Skipping because end_date {end_date} is older than 60 days.")
                     return None

            print(f"  Trying Yahoo fallback for {yf_symbol}...")
            ticker = yf.Ticker(yf_symbol)
            hist = ticker.history(
                start=yf_start_date,
                end=end_date,
                interval=interval
            )

            if hist is None or hist.empty:
                print(f"No {interval} data for {yf_symbol}. Trying daily fallback...")
                hist = ticker.history(
                    start=start_date,
                    end=end_date,
                    interval="1d"
                )

            if hist is None or hist.empty:
                print(f"No historical data for {yf_symbol}")
                return None

            hist = hist.dropna()
            print(f"  Interval used: {interval if len(hist) > 50 else '1d'}, candles={len(hist)}")
            return hist

        except Exception as e:
            print(f"DOWNLOAD ERROR: {e}")
            return None

    # =====================================================
    # SYMBOL CONVERSION
    # =====================================================

    def _to_yf_symbol(self, symbol: str) -> str:

        symbol = str(symbol).strip().upper()

        yf_map = {
            "NIFTY": "^NSEI",
            "BANKNIFTY": "^NSEBANK",
            "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
            "MIDCPNIFTY": "NIFTY_MIDCAP_SELECT.NS"
        }

        if symbol in yf_map:
            return yf_map[symbol]

        if symbol.startswith("^"):
            return symbol

        if ".NS" in symbol:
            return symbol

        return f"{symbol}.NS"


# =========================================================
# CONVENIENCE FUNCTION
# =========================================================

def run_backtest(
    symbols: List[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    confidence_filter: float = MIN_CONFIDENCE,
    exit_reduction_candles: int = EXIT_REDUCTION_CANDLES,
    kite_fetcher: Optional[Any] = None,
    interval: str = "5m",
    strategy_type: str = "default",
    stop_loss_type: str = "candle",
    stop_loss_candle: int = 15,
    stop_loss_pct: float = 10.0,
    take_profit_pct: float = 20.0,
    ema_spread_reduction_enabled: bool = True,
    strategy_config: Optional[Dict[str, Any]] = None,
    cooldown_candles: int = 5,
    ema_entry_interval: str = "30m",
    ema_exit_interval: str = "15m",
    exit_mode: str = "percentage",
    initial_capital: Optional[float] = None,
) -> Dict[str, Any]:

    engine = BacktestEngine(
        kite_fetcher=kite_fetcher,
        stop_loss_type=stop_loss_type,
        stop_loss_candle=stop_loss_candle,
        stop_loss_pct=stop_loss_pct,
        take_profit_pct=take_profit_pct,
        ema_spread_reduction_enabled=ema_spread_reduction_enabled,
        strategy_config=strategy_config,
        cooldown_candles=cooldown_candles,
        ema_entry_interval=ema_entry_interval,
        ema_exit_interval=ema_exit_interval,
        exit_mode=exit_mode
    )

    return engine.run_backtest(
        symbols=symbols,
        start_date=start_date,
        end_date=end_date,
        confidence_filter=confidence_filter,
        exit_reduction_candles=exit_reduction_candles,
        interval=interval,
        strategy_type=strategy_type,
        cooldown_candles=cooldown_candles,
        initial_capital=initial_capital,
    )
