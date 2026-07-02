"""
Strategy adapter for backtesting.
Adapts existing scanner strategy logic for historical backtesting.
"""

import pandas as pd
from typing import Dict, Any

from config_manager import config_manager
from indicators.indicators import calculate_indicators
from strategy.strategy import generate_signal, opportunity_rank_score


class StrategyAdapter:
    """
    Adapter that bridges existing scanner strategy with backtesting requirements.
    Reuses existing strategy logic while adding confidence scoring.
    """
    
    def __init__(self):
        self.config = config_manager.get_config()
    
    def generate_signals_with_confidence(self, df: pd.DataFrame, strategy_type: str = "default", config: Dict[str, Any] = None) -> pd.DataFrame:
        """
        Generate signals with confidence scores for backtesting.
        
        Args:
            df: DataFrame with OHLCV data and indicators
            strategy_type: The strategy to execute ("default" or "ema_crossover")
            
        Returns:
            DataFrame with added 'signal' and 'confidence' columns
        """
        df = df.copy()
        
        print(f"\n=== STRATEGY ADAPTER DEBUG ===")
        print(f"Processing {len(df)} candles for signal generation | Strategy Type: {strategy_type}")
        
        # Generate signals using existing strategy logic
        signals = []
        confidence_scores = []
        
        print(f"\n=== DETAILED SIGNAL GENERATION DEBUG ===")
        print(f"Total candles to process: {len(df)}")
        
        for i in range(len(df)):
            # Get slice of data up to current candle (no look-ahead bias)
            historical_slice = df.iloc[:i+1]
            
            if len(historical_slice) < 20:  # Reduced requirement for daily data
                signals.append("NO TRADE")
                confidence_scores.append(0.0)
                continue
            
            if strategy_type == "ema_crossover":
                curr_row = historical_slice.iloc[-1]
                prev_row = historical_slice.iloc[-2]
                curr_ema20 = float(curr_row.get("EMA20", 0))
                curr_ema50 = float(curr_row.get("EMA50", 0))
                prev_ema20 = float(prev_row.get("EMA20", 0))
                prev_ema50 = float(prev_row.get("EMA50", 0))
                
                # Strict EMA crossover (must actually cross, not touch)
                if prev_ema20 < prev_ema50 and curr_ema20 > curr_ema50:
                    signal = "BUY CALL"
                    confidence = 1.0
                elif prev_ema20 > prev_ema50 and curr_ema20 < curr_ema50:
                    signal = "BUY PUT"
                    confidence = 1.0
                else:
                    signal = "NO TRADE"
                    confidence = 0.0
                
                signals.append(signal)
                confidence_scores.append(confidence)
                
                if signal in ["BUY CALL", "BUY PUT"]:
                    print(f"\n--- Crossover Signal #{len([s for s in signals if s in ['BUY CALL', 'BUY PUT']])} at index {i} ---")
                    print(f"Signal: {signal}, Confidence: {confidence}")
                    print(f"Price: {curr_row.get('Close', 'N/A')}")
                    print(f"EMA20: {curr_ema20:.2f}, EMA50: {curr_ema50:.2f} | Prev EMA20: {prev_ema20:.2f}, Prev EMA50: {prev_ema50:.2f}")
            else:
                # Generate signal using existing strategy
                run_config = config if config is not None else self.config
                apply_macd = run_config.get("macd_filter_enabled", True)
                signal = generate_signal(historical_slice, apply_macd_filter=apply_macd, config=run_config)
                signals.append(signal)
                
                # Calculate confidence score
                if signal in ["BUY CALL", "BUY PUT"]:
                    confidence = self._calculate_confidence(historical_slice, signal)
                    confidence_scores.append(confidence)
                    
                    # Debug ALL trading signals (not just first 5)
                    print(f"\n--- Trading Signal #{len([s for s in signals if s in ['BUY CALL', 'BUY PUT']])} at index {i} ---")
                    print(f"Signal: {signal}, Confidence: {confidence}")
                    last_row = historical_slice.iloc[-1]
                    print(f"Price: {last_row.get('Close', 'N/A')}")
                    print(f"EMA20: {last_row.get('EMA20', 'N/A')}, EMA50: {last_row.get('EMA50', 'N/A')}")
                    print(f"RSI: {last_row.get('RSI', 'N/A')}, MACD: {last_row.get('MACD', 'N/A')}")
                    print(f"Volume: {last_row.get('Volume', 'N/A')}")
                else:
                    confidence_scores.append(0.0)
        
        df['signal'] = signals
        df['confidence'] = confidence_scores
        
        # Add EMA9 for exit logic (reuse EMA20 calculation with different span)
        df['EMA9'] = df['Close'].ewm(span=9).mean()
        
        # Final signal statistics
        signal_counts = df['signal'].value_counts().to_dict()
        trading_signals = len([s for s in signals if s in ["BUY CALL", "BUY PUT"]])
        print(f"\n--- Signal Generation Summary ---")
        print(f"Total candles: {len(df)}")
        print(f"Signal distribution: {signal_counts}")
        print(f"Trading signals (BUY CALL/PUT): {trading_signals}")
        print(f"Confidence range: {df['confidence'].min():.3f} to {df['confidence'].max():.3f}")
        
        return df
    
    def _calculate_confidence(self, df: pd.DataFrame, signal: str) -> float:
        """
        Calculate confidence score for a signal.
        
        Args:
            df: Historical data up to current candle
            signal: Generated signal (BUY CALL or BUY PUT)
            
        Returns:
            Confidence score between 0 and 1
        """
        try:
            # Use existing opportunity ranking logic
            score = opportunity_rank_score(df, signal, include_macd=True)
            
            print(f"Confidence calculation for {signal}: raw score = {score}")
            
            # Normalize score to 0-1 range
            # This is a simplified normalization - can be enhanced
            if score > 0:
                # Normalize by 50.0 instead of 100.0 to make 0.8 more achievable
                normalized_score = min(score / 50.0, 1.0)
                confidence = round(normalized_score, 2)
                print(f"Normalized confidence: {confidence}")
                return confidence
            else:
                print(f"Negative score, returning 0 confidence")
                return 0.0
                
        except Exception as e:
            print(f"ERROR in confidence calculation: {e}")
            return 0.0
    
    def get_strategy_config(self) -> Dict[str, Any]:
        """Get current strategy configuration."""
        return self.config.copy()
    
    def update_strategy_config(self, new_config: Dict[str, Any]) -> bool:
        """Update strategy configuration."""
        try:
            success = config_manager.update_config(new_config)
            if success:
                self.config = config_manager.get_config()
            return success
        except Exception:
            return False
