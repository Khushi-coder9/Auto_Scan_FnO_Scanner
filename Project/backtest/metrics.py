"""
Backtesting metrics calculation.
Provides comprehensive performance metrics for backtest results.
"""

import pandas as pd
from typing import List, Dict, Any, Optional
import numpy as np

from .constants import TRADE_CHARGE_PER_TRADE
from .capital_utilization import calculate_minimum_fund_requirement
from .fund_tracker import track_funds, COMPLETED_TRADE_STATUSES


class BacktestMetrics:
    """
    Calculates various performance metrics for backtest results.
    """

    def calculate_metrics(
        self,
        trades: List[Dict[str, Any]],
        initial_capital: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Calculate comprehensive metrics for backtest results.

        Args:
            trades: List of completed trades

        Returns:
            Dictionary containing all calculated metrics
        """
        if not trades:
            return self._empty_metrics(initial_capital)

        completed_trades = [
            t for t in trades
            if t.get("status") in COMPLETED_TRADE_STATUSES
        ]

        if not completed_trades:
            return self._empty_metrics(initial_capital)

        pnl_rupees_list = [t.get("pnl_amount", 0) for t in completed_trades]
        pnl_pct_rupees_list = [t.get("pnl_percent_rupees", 0) for t in completed_trades]
        pnl_list = [t.get("pnl_percent", 0) for t in completed_trades]
        pnl_points_list = [t.get("pnl_points", 0) for t in completed_trades]
        holding_times = [t.get("holding_time", 0) for t in completed_trades]
        total_trades = len(completed_trades)

        capital_analysis = calculate_minimum_fund_requirement(completed_trades)
        fund_requirement = capital_analysis["minimum_fund_requirement"]
        max_trade_capital = capital_analysis["max_single_trade_value"]

        # Run step-by-step cash simulation for "all trades taken" (force_all_trades=True)
        capital_analysis["fund_tracking"] = track_funds(
            completed_trades,
            initial_capital=float(fund_requirement),
            force_all_trades=True
        )

        if initial_capital is None or initial_capital <= 0:
            initial_capital = fund_requirement if fund_requirement > 0 else max_trade_capital

        fund_tracking = track_funds(completed_trades, initial_capital=float(initial_capital))
        final_report = fund_tracking.get("final_report", {})
        executed_trades = final_report.get("total_trades", total_trades)

        gross_pnls = [
            float(t.get("gross_pnl_amount", t.get("pnl_amount", 0) + TRADE_CHARGE_PER_TRADE))
            for t in completed_trades
        ]
        total_gross_pnl = round(sum(gross_pnls), 2)
        total_return_points = round(sum(pnl_points_list), 2)
        total_return = sum(pnl_list)

        total_pnl_rupees = round(total_gross_pnl - total_trades * TRADE_CHARGE_PER_TRADE, 2)
        total_trade_charges = round(total_trades * TRADE_CHARGE_PER_TRADE, 2)
        winning_trades = len([p for p in gross_pnls if p > 0])
        losing_trades = total_trades - winning_trades
        win_rate = (winning_trades / total_trades) * 100 if total_trades > 0 else 0
        total_return_rupees_pct = (
            round((total_pnl_rupees / fund_requirement) * 100, 2)
            if fund_requirement > 0 else 0.0
        )

        avg_profit = np.mean([pnl for pnl in pnl_rupees_list if pnl > 0]) if winning_trades > 0 else 0
        avg_loss = np.mean([pnl for pnl in pnl_rupees_list if pnl < 0]) if losing_trades > 0 else 0
        best_trade = max(pnl_rupees_list) if pnl_rupees_list else 0
        worst_trade = min(pnl_rupees_list) if pnl_rupees_list else 0

        profit_factor = self._calculate_profit_factor(pnl_rupees_list)
        max_drawdown = self._calculate_max_drawdown_rupees(pnl_rupees_list, fund_requirement)
        sharpe_ratio = self._calculate_sharpe_ratio(pnl_pct_rupees_list)
        avg_holding_time = np.mean(holding_times) if holding_times else 0

        symbol_metrics = self._calculate_symbol_metrics(completed_trades)
        signal_metrics = self._calculate_signal_metrics(completed_trades)

        return {
            "total_trades": total_trades,
            "winning_trades": winning_trades,
            "losing_trades": losing_trades,
            "win_rate": round(win_rate, 2),
            "total_return_pct": round(total_return, 2),
            "total_return_points": round(total_return_points, 2),
            "total_pnl_rupees": total_pnl_rupees,
            "total_return_rupees_pct": total_return_rupees_pct,
            "total_trade_charges": total_trade_charges,
            "fund_requirement": round(fund_requirement, 2),
            "max_trade_capital": round(max_trade_capital, 2),
            "capital_utilization": capital_analysis,
            "fund_tracking": fund_tracking,
            "final_report": final_report,
            "executed_trades": executed_trades,
            "initial_capital": round(float(initial_capital), 2),
            "gross_profit": final_report.get("gross_profit", 0),
            "gross_loss": final_report.get("gross_loss", 0),
            "net_pnl_before_charges": final_report.get("net_pnl_before_charges", total_gross_pnl),
            "net_pnl_after_charges": final_report.get("net_pnl_after_charges", total_pnl_rupees),
            "final_available_funds": final_report.get("final_available_funds"),
            "final_blocked_funds": final_report.get("final_blocked_funds", 0),
            "final_equity": final_report.get("final_equity"),
            "trade_charge_per_trade": TRADE_CHARGE_PER_TRADE,
            "avg_profit_rupees": round(avg_profit, 2),
            "avg_loss_rupees": round(avg_loss, 2),
            "best_trade_rupees": round(best_trade, 2),
            "worst_trade_rupees": round(worst_trade, 2),
            "avg_profit_pct": round(np.mean([p for p in pnl_list if p > 0]) if winning_trades > 0 else 0, 2),
            "avg_loss_pct": round(np.mean([p for p in pnl_list if p < 0]) if losing_trades > 0 else 0, 2),
            "best_trade_pct": round(max(pnl_list) if pnl_list else 0, 2),
            "worst_trade_pct": round(min(pnl_list) if pnl_list else 0, 2),
            "profit_factor": round(profit_factor, 2),
            "max_drawdown_pct": round(max_drawdown, 2),
            "sharpe_ratio": round(sharpe_ratio, 2),
            "avg_holding_time_hours": round(avg_holding_time, 2),
            "symbol_breakdown": symbol_metrics,
            "signal_breakdown": signal_metrics,
            "monthly_returns": self._calculate_monthly_returns(completed_trades),
            "daily_returns": self._calculate_daily_returns(completed_trades)
        }

    def _empty_metrics(self, initial_capital: Optional[float] = None) -> Dict[str, Any]:
        """Return empty metrics structure."""
        cap = float(initial_capital) if initial_capital and initial_capital > 0 else 0.0
        cap_util = calculate_minimum_fund_requirement([])
        cap_util["fund_tracking"] = track_funds([], initial_capital=0.0, force_all_trades=True)

        return {
            "total_trades": 0,
            "winning_trades": 0,
            "losing_trades": 0,
            "win_rate": 0.0,
            "total_return_pct": 0.0,
            "total_return_points": 0.0,
            "total_pnl_rupees": 0.0,
            "total_return_rupees_pct": 0.0,
            "total_trade_charges": 0.0,
            "fund_requirement": 0.0,
            "max_trade_capital": 0.0,
            "capital_utilization": cap_util,
            "fund_tracking": track_funds([], initial_capital=cap),
            "final_report": {},
            "initial_capital": round(cap, 2),
            "gross_profit": 0.0,
            "gross_loss": 0.0,
            "net_pnl_before_charges": 0.0,
            "net_pnl_after_charges": 0.0,
            "final_available_funds": round(cap, 2),
            "final_blocked_funds": 0.0,
            "final_equity": round(cap, 2),
            "trade_charge_per_trade": TRADE_CHARGE_PER_TRADE,
            "avg_profit_rupees": 0.0,
            "avg_loss_rupees": 0.0,
            "best_trade_rupees": 0.0,
            "worst_trade_rupees": 0.0,
            "avg_profit_pct": 0.0,
            "avg_loss_pct": 0.0,
            "best_trade_pct": 0.0,
            "worst_trade_pct": 0.0,
            "profit_factor": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe_ratio": 0.0,
            "avg_holding_time_hours": 0.0,
            "symbol_breakdown": {},
            "signal_breakdown": {},
            "monthly_returns": {},
            "daily_returns": []
        }

    def _calculate_profit_factor(self, pnl_list: List[float]) -> float:
        """Calculate profit factor (gross profits / gross losses)."""
        if not pnl_list:
            return 0.0

        gross_profit = sum(pnl for pnl in pnl_list if pnl > 0)
        gross_loss = abs(sum(pnl for pnl in pnl_list if pnl < 0))

        return gross_profit / gross_loss if gross_loss > 0 else float('inf') if gross_profit > 0 else 0.0

    def _calculate_max_drawdown_rupees(
        self,
        pnl_rupees_list: List[float],
        fund_requirement: float
    ) -> float:
        """Calculate max drawdown as % of fund requirement from cumulative rupee P&L."""
        if not pnl_rupees_list or fund_requirement <= 0:
            return 0.0

        cumulative = np.cumsum(pnl_rupees_list)
        peak = np.maximum.accumulate(cumulative)
        drawdown = (peak - cumulative) / fund_requirement * 100

        return float(np.max(drawdown)) if len(drawdown) > 0 else 0.0

    def _calculate_sharpe_ratio(self, pnl_list: List[float], risk_free_rate: float = 0.0) -> float:
        """Calculate Sharpe ratio."""
        if len(pnl_list) < 2:
            return 0.0

        returns = np.array(pnl_list)
        excess_returns = returns - risk_free_rate

        if np.std(excess_returns) == 0:
            return 0.0

        return np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)

    def _calculate_symbol_metrics(self, trades: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate metrics per symbol."""
        symbol_data = {}

        for trade in trades:
            symbol = trade.get('symbol', 'UNKNOWN')
            pnl = trade.get('pnl_amount', 0)

            if symbol not in symbol_data:
                symbol_data[symbol] = {
                    'trades': 0,
                    'total_pnl': 0.0,
                    'winning_trades': 0
                }

            symbol_data[symbol]['trades'] += 1
            symbol_data[symbol]['total_pnl'] += pnl
            if pnl > 0:
                symbol_data[symbol]['winning_trades'] += 1

        for symbol, data in symbol_data.items():
            data['avg_pnl'] = data['total_pnl'] / data['trades'] if data['trades'] > 0 else 0
            data['win_rate'] = (data['winning_trades'] / data['trades'] * 100) if data['trades'] > 0 else 0
            data['total_pnl'] = round(data['total_pnl'], 2)
            data['avg_pnl'] = round(data['avg_pnl'], 2)
            data['win_rate'] = round(data['win_rate'], 2)

        return symbol_data

    def _calculate_signal_metrics(self, trades: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate metrics per signal type (CALL/PUT)."""
        signal_data = {}

        for trade in trades:
            signal = trade.get('signal', 'UNKNOWN')
            pnl = trade.get('pnl_amount', 0)

            if signal not in signal_data:
                signal_data[signal] = {
                    'trades': 0,
                    'total_pnl': 0.0,
                    'winning_trades': 0
                }

            signal_data[signal]['trades'] += 1
            signal_data[signal]['total_pnl'] += pnl
            if pnl > 0:
                signal_data[signal]['winning_trades'] += 1

        for signal, data in signal_data.items():
            data['avg_pnl'] = data['total_pnl'] / data['trades'] if data['trades'] > 0 else 0
            data['win_rate'] = (data['winning_trades'] / data['trades'] * 100) if data['trades'] > 0 else 0
            data['total_pnl'] = round(data['total_pnl'], 2)
            data['avg_pnl'] = round(data['avg_pnl'], 2)
            data['win_rate'] = round(data['win_rate'], 2)

        return signal_data

    def _calculate_monthly_returns(self, trades: List[Dict[str, Any]]) -> Dict[str, float]:
        """Calculate monthly rupee returns."""
        monthly_data = {}

        for trade in trades:
            if trade.get('status') not in ('CLOSED', 'FORCED_EXIT_END_OF_BACKTEST'):
                continue

            exit_time_str = trade.get('exit_time')
            pnl = trade.get('pnl_amount', 0)

            if exit_time_str:
                exit_time = pd.to_datetime(exit_time_str)
                month_key = exit_time.strftime('%Y-%m')
                if month_key not in monthly_data:
                    monthly_data[month_key] = 0.0
                monthly_data[month_key] += pnl

        return {k: round(v, 2) for k, v in monthly_data.items()}

    def _calculate_daily_returns(self, trades: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Calculate daily rupee returns for equity curve."""
        daily_data = {}

        for trade in trades:
            if trade.get('status') not in ('CLOSED', 'FORCED_EXIT_END_OF_BACKTEST'):
                continue

            exit_time_str = trade.get('exit_time')
            pnl = trade.get('pnl_amount', 0)

            if exit_time_str:
                exit_time = pd.to_datetime(exit_time_str)
                date_key = exit_time.date()
                if date_key not in daily_data:
                    daily_data[date_key] = 0.0
                daily_data[date_key] += pnl

        daily_returns = []
        cumulative_pnl = 0.0

        for date in sorted(daily_data.keys()):
            cumulative_pnl += daily_data[date]
            daily_returns.append({
                'date': date.strftime('%Y-%m-%d'),
                'daily_return': round(daily_data[date], 2),
                'cumulative_return': round(cumulative_pnl, 2)
            })

        return daily_returns
