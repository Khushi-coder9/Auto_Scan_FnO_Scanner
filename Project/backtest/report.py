"""
Backtest report generation.
Creates comprehensive reports and visualizations for backtest results.
"""

import pandas as pd
from typing import List, Dict, Any
import json
from datetime import datetime


class BacktestReport:
    """
    Generates comprehensive backtest reports.
    """
    
    def generate_report(
        self,
        trades: List[Dict[str, Any]],
        metrics: Dict[str, Any],
        config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Generate comprehensive backtest report.
        
        Args:
            trades: List of all trades
            metrics: Calculated metrics
            config: Backtest configuration
            
        Returns:
            Dictionary containing report data
        """
        report = {
            "summary": self._generate_summary(trades, metrics, config),
            "trade_details": self._generate_trade_details(trades),
            "performance_analysis": self._generate_performance_analysis(metrics),
            "risk_analysis": self._generate_risk_analysis(metrics),
            "recommendations": self._generate_recommendations(metrics),
            "equity_curve_data": self._generate_equity_curve_data(trades),
            "export_data": self._generate_export_data(trades, metrics, config)
        }
        
        return report
    
    def _generate_summary(
        self,
        trades: List[Dict[str, Any]],
        metrics: Dict[str, Any],
        config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate executive summary."""
        return {
            "backtest_period": {
                "start_date": config.get("start_date"),
                "end_date": config.get("end_date"),
                "duration_days": config.get("symbols_tested", 0)
            },
            "test_configuration": {
                "symbols_tested": config.get("symbols_tested", 0),
                "confidence_filter": config.get("confidence_filter", 1),
                "exit_reduction_candles": config.get("exit_reduction_candles", 3)
            },
            "key_metrics": {
                "total_trades": metrics.get("total_trades", 0),
                "win_rate": metrics.get("win_rate", 0),
                "total_return_pct": metrics.get("total_return_pct", 0),
                "max_drawdown_pct": metrics.get("max_drawdown_pct", 0),
                "sharpe_ratio": metrics.get("sharpe_ratio", 0),
                "profit_factor": metrics.get("profit_factor", 0)
            },
            "performance_grade": self._calculate_performance_grade(metrics),
            "generated_at": datetime.now().isoformat()
        }
    
    def _generate_trade_details(self, trades: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Generate detailed trade information."""
        trade_details = []
        
        for i, trade in enumerate(trades, 1):
            detail = {
                "trade_id": i,
                "symbol": trade.get("symbol"),
                "underlying": trade.get("underlying", trade.get("symbol")),
                "instrument_symbol": trade.get("instrument_symbol") or trade.get("opt_symbol"),
                "opt_symbol": trade.get("opt_symbol"),
                "entry_strike": trade.get("entry_strike"),
                "signal": trade.get("signal"),
                "option_type": trade.get("option_type"),
                "confidence_level": trade.get("confidence_level"),
                "entry_time": trade.get("entry_time").isoformat() if hasattr(trade.get("entry_time"), 'isoformat') else trade.get("entry_time"),
                "exit_time": trade.get("exit_time").isoformat() if hasattr(trade.get("exit_time"), 'isoformat') else trade.get("exit_time"),
                "entry_price": round(trade.get("entry_price", 0), 2),
                "exit_price": round(trade.get("exit_price", 0), 2),
                "entry_premium": round(trade.get("entry_premium", trade.get("entry_price", 0)), 2),
                "exit_premium": round(trade.get("exit_premium", trade.get("exit_price", 0)), 2),
                "option_price_source": trade.get("option_price_source"),
                "pnl_percent": round(trade.get("pnl_percent", 0), 2),
                "pnl_percent_rupees": round(trade.get("pnl_percent_rupees", 0), 2),
                "lot_size": trade.get("lot_size"),
                "capital_deployed": round(trade.get("capital_deployed", 0), 2),
                "trade_charge": trade.get("trade_charge", 0),
                "pnl_amount": round(trade.get("pnl_amount", 0), 2),
                "holding_time_hours": round(trade.get("holding_time", 0), 2),
                "status": trade.get("status"),
                "entry_ema_spread": round(trade.get("entry_ema9", 0) - trade.get("entry_ema20", 0), 4),
                "exit_ema_spread": round(trade.get("exit_ema9", 0) - trade.get("exit_ema20", 0), 4)
            }
            trade_details.append(detail)
        
        return trade_details
    
    def _generate_performance_analysis(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Generate performance analysis."""
        return {
            "profitability": {
                "total_trades": metrics.get("total_trades", 0),
                "winning_trades": metrics.get("winning_trades", 0),
                "losing_trades": metrics.get("losing_trades", 0),
                "win_rate": metrics.get("win_rate", 0),
                "total_return_pct": metrics.get("total_return_pct", 0),
                "avg_profit_pct": metrics.get("avg_profit_pct", 0),
                "avg_loss_pct": metrics.get("avg_loss_pct", 0),
                "best_trade_pct": metrics.get("best_trade_pct", 0),
                "worst_trade_pct": metrics.get("worst_trade_pct", 0)
            },
            "risk_metrics": {
                "profit_factor": metrics.get("profit_factor", 0),
                "max_drawdown_pct": metrics.get("max_drawdown_pct", 0),
                "sharpe_ratio": metrics.get("sharpe_ratio", 0),
                "avg_holding_time_hours": metrics.get("avg_holding_time_hours", 0)
            },
            "consistency": {
                "monthly_returns": metrics.get("monthly_returns", {}),
                "daily_returns": metrics.get("daily_returns", [])
            }
        }
    
    def _generate_risk_analysis(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Generate risk analysis."""
        return {
            "drawdown_analysis": {
                "max_drawdown_pct": metrics.get("max_drawdown_pct", 0),
                "risk_level": self._assess_risk_level(metrics.get("max_drawdown_pct", 0))
            },
            "volatility_analysis": {
                "sharpe_ratio": metrics.get("sharpe_ratio", 0),
                "risk_adjusted_return": self._assess_risk_adjusted_return(metrics.get("sharpe_ratio", 0))
            },
            "concentration_risk": {
                "symbol_breakdown": metrics.get("symbol_breakdown", {}),
                "signal_breakdown": metrics.get("signal_breakdown", {})
            }
        }
    
    def _generate_recommendations(self, metrics: Dict[str, Any]) -> List[str]:
        """Generate actionable recommendations."""
        recommendations = []
        
        win_rate = metrics.get("win_rate", 0)
        total_return = metrics.get("total_return_pct", 0)
        max_drawdown = metrics.get("max_drawdown_pct", 0)
        sharpe_ratio = metrics.get("sharpe_ratio", 0)
        profit_factor = metrics.get("profit_factor", 0)
        
        if win_rate < 40:
            recommendations.append("Low win rate detected. Consider tightening entry conditions or improving signal quality.")
        
        if max_drawdown > 20:
            recommendations.append("High drawdown detected. Consider implementing stricter risk management.")
        
        if sharpe_ratio < 1:
            recommendations.append("Low risk-adjusted returns. Strategy may need optimization for better consistency.")
        
        if profit_factor < 1.5:
            recommendations.append("Low profit factor. Winners should significantly outpace losers for sustainable performance.")
        
        if total_return < 0:
            recommendations.append("Negative returns. Strategy needs fundamental review before deployment.")
        
        if not recommendations:
            recommendations.append("Strategy shows promising performance. Consider forward testing before live deployment.")
        
        return recommendations
    
    def _generate_equity_curve_data(self, trades: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate data for equity curve visualization."""
        daily_returns = []
        cumulative_returns = []
        dates = []
        
        # Sort trades by exit time
        closed_trades = [
            t for t in trades
            if t.get('status') in ('CLOSED', 'FORCED_EXIT_END_OF_BACKTEST')
        ]
        closed_trades.sort(key=lambda x: pd.to_datetime(x.get('exit_time')) if x.get('exit_time') else pd.Timestamp.min)
        
        cumulative_pnl = 0.0
        daily_pnl_map = {}
        
        for trade in closed_trades:
            exit_time_str = trade.get('exit_time')
            pnl = trade.get('pnl_amount', 0)

            if exit_time_str:
                exit_time = pd.to_datetime(exit_time_str)
                date_key = exit_time.date()
                if date_key not in daily_pnl_map:
                    daily_pnl_map[date_key] = 0.0
                daily_pnl_map[date_key] += pnl
        
        for date in sorted(daily_pnl_map.keys()):
            daily_pnl = daily_pnl_map[date]
            cumulative_pnl += daily_pnl
            
            # Handle both datetime and timestamp objects
            if hasattr(date, 'strftime'):
                dates.append(date.strftime('%Y-%m-%d'))
            else:
                dates.append(str(date))
            
            daily_returns.append(round(daily_pnl, 2))
            cumulative_returns.append(round(cumulative_pnl, 2))
        
        return {
            "dates": dates,
            "daily_returns": daily_returns,
            "cumulative_returns": cumulative_returns,
            "unit": "rupees"
        }
    
    def _generate_export_data(
        self,
        trades: List[Dict[str, Any]],
        metrics: Dict[str, Any],
        config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate data for export functionality."""
        return {
            "trades_csv": self._generate_trades_csv(trades),
            "metrics_json": json.dumps(metrics, indent=2, default=str),
            "config_json": json.dumps(config, indent=2, default=str),
            "summary_json": json.dumps(self._generate_summary(trades, metrics, config), indent=2, default=str)
        }
    
    def _generate_trades_csv(self, trades: List[Dict[str, Any]]) -> str:
        """Generate CSV format of trades."""
        if not trades:
            return "No trades to export"
        
        headers = [
            "Trade ID", "Symbol", "Signal", "Option Type", "Confidence",
            "Entry Time", "Exit Time", "Entry Price", "Exit Price",
            "PnL %", "Lot Size", "Profit/Loss Amount", "Holding Time (Hours)", "Status"
        ]
        
        csv_lines = [",".join(headers)]
        
        for i, trade in enumerate(trades, 1):
            row = [
                str(i),
                str(trade.get("symbol", "")),
                str(trade.get("signal", "")),
                str(trade.get("option_type", "")),
                str(trade.get("confidence_level", "")),
                str(trade.get("entry_time", "") if trade.get("entry_time") else ""),
                str(trade.get("exit_time", "") if trade.get("exit_time") else ""),
                str(round(trade.get("entry_price", 0), 2)),
                str(round(trade.get("exit_price", 0), 2)),
                str(round(trade.get("pnl_percent", 0), 2)),
                str(trade.get("lot_size", 1)),
                str(round(trade.get("pnl_amount", 0), 2)),
                str(round(trade.get("holding_time", 0), 2)),
                str(trade.get("status", ""))
            ]
            csv_lines.append(",".join(row))
        
        return "\n".join(csv_lines)
    
    def _calculate_performance_grade(self, metrics: Dict[str, Any]) -> str:
        """Calculate overall performance grade."""
        score = 0
        
        win_rate = metrics.get("win_rate", 0)
        total_return = metrics.get("total_return_pct", 0)
        max_drawdown = metrics.get("max_drawdown_pct", 0)
        sharpe_ratio = metrics.get("sharpe_ratio", 0)
        profit_factor = metrics.get("profit_factor", 0)
        
        # Win rate scoring
        if win_rate >= 60:
            score += 25
        elif win_rate >= 50:
            score += 20
        elif win_rate >= 40:
            score += 15
        elif win_rate >= 30:
            score += 10
        
        # Return scoring
        if total_return >= 20:
            score += 25
        elif total_return >= 10:
            score += 20
        elif total_return >= 5:
            score += 15
        elif total_return >= 0:
            score += 10
        
        # Drawdown scoring
        if max_drawdown <= 5:
            score += 25
        elif max_drawdown <= 10:
            score += 20
        elif max_drawdown <= 15:
            score += 15
        elif max_drawdown <= 20:
            score += 10
        
        # Risk-adjusted return scoring
        if sharpe_ratio >= 2:
            score += 25
        elif sharpe_ratio >= 1.5:
            score += 20
        elif sharpe_ratio >= 1:
            score += 15
        elif sharpe_ratio >= 0.5:
            score += 10
        
        if score >= 90:
            return "A+"
        elif score >= 80:
            return "A"
        elif score >= 70:
            return "B+"
        elif score >= 60:
            return "B"
        elif score >= 50:
            return "C+"
        elif score >= 40:
            return "C"
        elif score >= 30:
            return "D"
        else:
            return "F"
    
    def _assess_risk_level(self, max_drawdown: float) -> str:
        """Assess risk level based on drawdown."""
        if max_drawdown <= 5:
            return "Low"
        elif max_drawdown <= 10:
            return "Moderate"
        elif max_drawdown <= 20:
            return "High"
        else:
            return "Very High"
    
    def _assess_risk_adjusted_return(self, sharpe_ratio: float) -> str:
        """Assess risk-adjusted return quality."""
        if sharpe_ratio >= 2:
            return "Excellent"
        elif sharpe_ratio >= 1.5:
            return "Good"
        elif sharpe_ratio >= 1:
            return "Average"
        elif sharpe_ratio >= 0.5:
            return "Below Average"
        else:
            return "Poor"


def generate_trade_report(trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Convenience function to generate trade report.
    
    Args:
        trades: List of trades
        
    Returns:
        Trade report dictionary
    """
    from .metrics import BacktestMetrics
    
    metrics_calculator = BacktestMetrics()
    metrics = metrics_calculator.calculate_metrics(trades)
    
    report_generator = BacktestReport()
    return report_generator.generate_report(trades, metrics, {})
