"""
Minimum fund requirement via peak capital utilization.

Uses an event-sweep algorithm: O(n log n) where n = number of trades.
At each entry/exit timestamp we track capital blocked by open positions.
Capital released on exit is immediately reusable (exits processed before
entries at the same timestamp).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


@dataclass
class TradeCapital:
    trade_id: int
    symbol: str
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    quantity: int
    trade_value: float
    signal: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


def trade_value(entry_price: float, quantity: int) -> float:
    return round(float(entry_price) * int(quantity), 2)


def normalize_trade(trade: Dict[str, Any], trade_id: int) -> Optional[TradeCapital]:
    """Map a backtest trade dict to TradeCapital."""
    entry_time = trade.get("entry_time")
    exit_time = trade.get("exit_time")
    if not entry_time or not exit_time:
        return None

    entry_ts = pd.to_datetime(entry_time)
    exit_ts = pd.to_datetime(exit_time)
    if exit_ts < entry_ts:
        return None

    if trade.get("capital_deployed") is not None:
        value = float(trade["capital_deployed"])
        entry_price = float(trade.get("entry_premium", trade.get("entry_price", 0)))
        quantity = int(trade.get("lot_size", 1))
    else:
        entry_price = float(trade.get("entry_premium", trade.get("entry_price", 0)))
        quantity = int(trade.get("lot_size", 1))
        value = trade_value(entry_price, quantity)

    return TradeCapital(
        trade_id=trade_id,
        symbol=str(
            trade.get("instrument_symbol")
            or trade.get("opt_symbol")
            or trade.get("symbol", "")
        ),
        entry_time=entry_ts,
        exit_time=exit_ts,
        entry_price=entry_price,
        quantity=quantity,
        trade_value=value,
        signal=str(trade.get("signal", "")),
        extra={
            "pnl_amount": trade.get("pnl_amount"),
            "gross_pnl_amount": trade.get("gross_pnl_amount"),
        },
    )


def calculate_minimum_fund_requirement(
    trades: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Compute minimum capital needed to execute all trades without overlap shortfall.

    Returns:
        minimum_fund_requirement: peak simultaneous capital blocked
        peak_timestamp: when peak utilization occurred
        peak_open_trades: trades open at the peak moment
        timeline: chronological utilization changes
        open_trades_at_peak: detailed trade list at peak
    """
    normalized: List[TradeCapital] = []
    for i, trade in enumerate(trades, start=1):
        status = trade.get("status")
        if status and status not in ("CLOSED", "FORCED_EXIT_END_OF_BACKTEST"):
            continue
        tc = normalize_trade(trade, trade_id=i)
        if tc is not None:
            normalized.append(tc)

    if not normalized:
        return _empty_result()

    # Event: (timestamp, order, trade_id, delta, trade_value)
    # order=0 exit, order=1 entry — exits before entries at same timestamp
    events: List[Tuple[pd.Timestamp, int, int, int, float]] = []
    trade_map: Dict[int, TradeCapital] = {}

    for tc in normalized:
        trade_map[tc.trade_id] = tc
        events.append((tc.entry_time, 1, tc.trade_id, +1, tc.trade_value))
        events.append((tc.exit_time, 0, tc.trade_id, -1, tc.trade_value))

    events.sort(key=lambda e: (e[0], e[1]))

    open_trades: Dict[int, float] = {}
    current_utilization = 0.0
    peak_utilization = 0.0
    peak_timestamp: Optional[pd.Timestamp] = None
    peak_open_ids: List[int] = []
    timeline: List[Dict[str, Any]] = []
    pre_entry_snapshots: List[Dict[str, Any]] = []

    for ts, _order, tid, delta, value in events:
        tc = trade_map[tid]
        if delta > 0:
            fund_used_before = round(current_utilization, 2)
            pre_entry_snapshots.append({
                "trade_id": tid,
                "symbol": tc.symbol,
                "signal": tc.signal,
                "entry_time": ts.isoformat(),
                "entry_price": tc.entry_price,
                "quantity": tc.quantity,
                "trade_value": tc.trade_value,
                "fund_used_before": fund_used_before,
            })
            open_trades[tid] = value
            current_utilization = round(current_utilization + value, 2)
            action = "ENTRY"
        else:
            released = open_trades.pop(tid, value)
            current_utilization = round(current_utilization - released, 2)
            action = "EXIT"

        timeline.append({
            "timestamp": ts.isoformat(),
            "action": action,
            "trade_id": tid,
            "symbol": tc.symbol,
            "signal": tc.signal,
            "entry_price": tc.entry_price,
            "quantity": tc.quantity,
            "trade_value": tc.trade_value,
            "capital_utilization": current_utilization,
            "open_trades_count": len(open_trades),
            "open_trade_ids": sorted(open_trades.keys()),
            "pnl_amount": tc.extra.get("pnl_amount") if action == "EXIT" else None,
        })

        if current_utilization > peak_utilization:
            peak_utilization = current_utilization
            peak_timestamp = ts
            peak_open_ids = sorted(open_trades.keys())

    peak_trades = [_trade_detail(trade_map[tid]) for tid in peak_open_ids]
    total_fund_pool = round(peak_utilization, 2)

    pre_entry_fund_status = []
    for snap in pre_entry_snapshots:
        fund_used = snap["fund_used_before"]
        fund_remaining = round(max(total_fund_pool - fund_used, 0.0), 2)
        pre_entry_fund_status.append({
            **snap,
            "total_fund_pool": total_fund_pool,
            "fund_remaining_before": fund_remaining,
            "fund_used_after": round(fund_used + snap["trade_value"], 2),
            "fund_remaining_after": round(max(total_fund_pool - fund_used - snap["trade_value"], 0.0), 2),
        })

    return {
        "minimum_fund_requirement": total_fund_pool,
        "peak_timestamp": peak_timestamp.isoformat() if peak_timestamp is not None else None,
        "peak_open_trades": peak_trades,
        "peak_utilization_breakdown": {
            "total_blocked": total_fund_pool,
            "trade_count": len(peak_open_ids),
            "trades": peak_trades,
        },
        "pre_entry_fund_status": pre_entry_fund_status,
        "timeline": timeline,
        "total_trades_analyzed": len(normalized),
        "max_single_trade_value": round(max(t.trade_value for t in normalized), 2),
    }


def _trade_detail(tc: TradeCapital) -> Dict[str, Any]:
    return {
        "trade_id": tc.trade_id,
        "symbol": tc.symbol,
        "signal": tc.signal,
        "entry_time": tc.entry_time.isoformat(),
        "exit_time": tc.exit_time.isoformat(),
        "entry_price": tc.entry_price,
        "quantity": tc.quantity,
        "trade_value": tc.trade_value,
    }


def _empty_result() -> Dict[str, Any]:
    return {
        "minimum_fund_requirement": 0.0,
        "peak_timestamp": None,
        "peak_open_trades": [],
        "peak_utilization_breakdown": {
            "total_blocked": 0.0,
            "trade_count": 0,
            "trades": [],
        },
        "timeline": [],
        "pre_entry_fund_status": [],
        "total_trades_analyzed": 0,
        "max_single_trade_value": 0.0,
    }
