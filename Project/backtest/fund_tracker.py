"""
Fund tracking for backtesting with user-provided initial capital.

Simulates cash at every entry/exit. At the end of the simulation any remaining
blocked capital is force-released (FORCED_EXIT_END_OF_BACKTEST) so that
final_blocked_funds is always zero before the report is generated.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

import pandas as pd

from .capital_utilization import normalize_trade, trade_value
from .constants import TRADE_CHARGE_PER_TRADE

logger = logging.getLogger(__name__)

EventType = Literal["ENTRY", "EXIT", "FORCED_EXIT"]
TradeStatus = Literal[
    "EXECUTED", "REJECTED", "CLOSED", "SKIPPED_EXIT", "FORCED_EXIT_END_OF_BACKTEST"
]

COMPLETED_TRADE_STATUSES = frozenset({"CLOSED", "FORCED_EXIT_END_OF_BACKTEST"})


@dataclass
class _PendingEvent:
    timestamp: pd.Timestamp
    order: int  # 0=EXIT, 1=ENTRY
    event_type: EventType
    trade_id: int
    trade_value: float
    gross_pnl: float


def _round_money(value: float) -> float:
    return round(float(value), 2)


def _is_completed_trade(trade: Dict[str, Any]) -> bool:
    status = trade.get("status")
    if not status:
        return True
    return status in COMPLETED_TRADE_STATUSES


def _trade_gross_pnl(trade: Dict[str, Any], tc: Any) -> float:
    gross = trade.get("gross_pnl_amount")
    if gross is not None:
        return _round_money(float(gross))
    pts = float(trade.get("pnl_points", 0))
    lot = int(trade.get("lot_size", getattr(tc, "quantity", 1)))
    return _round_money(pts * lot)


def _normalize_trades(trades: List[Dict[str, Any]]) -> Tuple[List[Any], Dict[int, Dict[str, Any]]]:
    normalized = []
    meta: Dict[int, Dict[str, Any]] = {}
    for i, trade in enumerate(trades, start=1):
        if not _is_completed_trade(trade):
            continue
        tc = normalize_trade(trade, trade_id=i)
        if tc is None:
            continue
        normalized.append(tc)
        meta[i] = trade
    return normalized, meta


def _build_events(normalized: List[Any], meta: Dict[int, Dict[str, Any]]) -> List[_PendingEvent]:
    events: List[_PendingEvent] = []
    for tc in normalized:
        trade = meta[tc.trade_id]
        gross_pnl = _trade_gross_pnl(trade, tc)
        events.append(_PendingEvent(
            timestamp=tc.entry_time,
            order=1,
            event_type="ENTRY",
            trade_id=tc.trade_id,
            trade_value=tc.trade_value,
            gross_pnl=0.0,
        ))
        events.append(_PendingEvent(
            timestamp=tc.exit_time,
            order=0,
            event_type="EXIT",
            trade_id=tc.trade_id,
            trade_value=tc.trade_value,
            gross_pnl=gross_pnl,
        ))
    events.sort(key=lambda e: (e.timestamp, e.order))
    return events


def _latest_timestamp(events: List[_PendingEvent], meta: Dict[int, Dict[str, Any]]) -> pd.Timestamp:
    candidates: List[pd.Timestamp] = [e.timestamp for e in events]
    for trade in meta.values():
        for key in ("exit_time", "entry_time"):
            if trade.get(key):
                candidates.append(pd.to_datetime(trade[key]))
    if not candidates:
        return pd.Timestamp.now()
    return max(candidates)


def _force_close_remaining_positions(
    executed: Set[int],
    tc_map: Dict[int, Any],
    meta: Dict[int, Dict[str, Any]],
    available: float,
    blocked: float,
    force_timestamp: pd.Timestamp,
    event_log: List[Dict[str, Any]],
    force_closed_log: List[Dict[str, Any]],
    gross_pnls: List[float],
) -> Tuple[float, float]:
    """
    Release blocked capital from any positions still open at end of backtest.

    Example: if a trade entry was executed but its exit event was missing,
    capital is released here at the last known timestamp with realized gross P&L.
    """
    for tid in sorted(executed):
        tc = tc_map[tid]
        trade = meta[tid]
        tv = tc.trade_value
        gross_pnl = _trade_gross_pnl(trade, tc)

        avail_before = available
        blocked_before = blocked

        blocked = _round_money(blocked - tv)
        available = _round_money(available + tv + gross_pnl)
        gross_pnls.append(gross_pnl)

        logger.info(
            "[FUND TRACKER FORCE CLOSE] trade_id=%s symbol=%s | capital released=%.2f | "
            "gross_pnl=%.2f | available %.2f -> %.2f",
            tid, tc.symbol, tv, gross_pnl, avail_before, available,
        )

        force_closed_log.append({
            "trade_id": tid,
            "symbol": tc.symbol,
            "timestamp": force_timestamp.isoformat(),
            "capital_released": tv,
            "gross_pnl": gross_pnl,
            "available_funds_after": available,
        })

        event_log.append({
            "timestamp": force_timestamp.isoformat(),
            "event_type": "FORCED_EXIT",
            "trade_id": tid,
            "symbol": tc.symbol,
            "trade_value": tv,
            "available_funds_before": avail_before,
            "available_funds_after": available,
            "blocked_funds_before": blocked_before,
            "blocked_funds_after": blocked,
            "realized_pnl": gross_pnl,
            "equity": _round_money(available + blocked),
            "trade_status": "FORCED_EXIT_END_OF_BACKTEST",
        })

    executed.clear()
    return available, blocked


def _build_final_report(
    initial_capital: float,
    available: float,
    blocked: float,
    gross_pnls: List[float],
    completed_trades_count: int,
    rejected_count: int,
    executed_entry_count: int,
) -> Dict[str, Any]:
    gross_profit = _round_money(sum(p for p in gross_pnls if p > 0))
    gross_loss = _round_money(abs(sum(p for p in gross_pnls if p < 0)))
    net_pnl_before_charges = _round_money(sum(gross_pnls))
    total_charges = _round_money(completed_trades_count * TRADE_CHARGE_PER_TRADE)
    net_pnl_after_charges = _round_money(net_pnl_before_charges - total_charges)

    winning = len([p for p in gross_pnls if p > 0])
    losing = len([p for p in gross_pnls if p < 0])
    win_rate = round((winning / completed_trades_count) * 100, 2) if completed_trades_count else 0.0

    final_available = _round_money(initial_capital + net_pnl_after_charges)
    final_equity = _round_money(final_available + blocked)

    return {
        "initial_capital": initial_capital,
        "final_available_funds": final_available,
        "final_blocked_funds": _round_money(blocked),
        "final_equity": final_equity,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "net_pnl_before_charges": net_pnl_before_charges,
        "total_charges": total_charges,
        "net_pnl_after_charges": net_pnl_after_charges,
        "total_trades": completed_trades_count,
        "winning_trades": winning,
        "losing_trades": losing,
        "win_rate_pct": win_rate,
        "rejected_trades_count": rejected_count,
        "executed_trades_count": executed_entry_count,
        "trade_charge_per_trade": TRADE_CHARGE_PER_TRADE,
    }


def track_funds(
    trades: List[Dict[str, Any]],
    initial_capital: float,
    force_all_trades: bool = False,
) -> Dict[str, Any]:
    """
    Simulate fund availability across all trade events and produce a final report
    with zero blocked capital.
    """
    initial_capital = _round_money(max(float(initial_capital), 0.0))
    normalized, meta = _normalize_trades(trades)

    if not normalized:
        empty = _empty_result(initial_capital)
        empty["final_report"] = _build_final_report(
            initial_capital, initial_capital, 0.0, [], 0, 0, 0
        )
        return empty

    tc_map = {tc.trade_id: tc for tc in normalized}
    events = _build_events(normalized, meta)

    available = initial_capital
    blocked = 0.0
    max_capital_utilized = 0.0
    min_available_reached = initial_capital

    executed: Set[int] = set()
    rejected_trades: List[Dict[str, Any]] = []
    event_log: List[Dict[str, Any]] = []
    force_closed_log: List[Dict[str, Any]] = []
    gross_pnls: List[float] = []
    completed_exits = 0

    for ev in events:
        tc = tc_map[ev.trade_id]
        symbol = tc.symbol

        avail_before = available
        blocked_before = blocked
        realized_pnl = 0.0
        trade_status: str = "EXECUTED"

        if ev.event_type == "ENTRY":
            if force_all_trades or available >= ev.trade_value:
                available = _round_money(available - ev.trade_value)
                blocked = _round_money(blocked + ev.trade_value)
                executed.add(ev.trade_id)
                trade_status = "EXECUTED"
            else:
                shortfall = _round_money(ev.trade_value - available)
                trade_status = "REJECTED"
                rejected_trades.append({
                    "trade_id": ev.trade_id,
                    "symbol": symbol,
                    "entry_time": ev.timestamp.isoformat(),
                    "required_funds": ev.trade_value,
                    "available_funds": avail_before,
                    "shortfall": shortfall,
                    "trade_value": ev.trade_value,
                })

        else:  # EXIT
            if ev.trade_id not in executed:
                trade_status = "SKIPPED_EXIT"
            else:
                blocked = _round_money(blocked - ev.trade_value)
                available = _round_money(available + ev.trade_value + ev.gross_pnl)
                realized_pnl = ev.gross_pnl
                gross_pnls.append(ev.gross_pnl)
                completed_exits += 1
                executed.discard(ev.trade_id)
                trade_status = "CLOSED"

        avail_after = available
        blocked_after = blocked
        equity = _round_money(avail_after + blocked_after)

        max_capital_utilized = max(max_capital_utilized, blocked_after)
        min_available_reached = min(min_available_reached, avail_after)

        event_log.append({
            "timestamp": ev.timestamp.isoformat(),
            "event_type": ev.event_type,
            "trade_id": ev.trade_id,
            "symbol": symbol,
            "trade_value": ev.trade_value,
            "available_funds_before": avail_before,
            "available_funds_after": avail_after,
            "blocked_funds_before": blocked_before,
            "blocked_funds_after": blocked_after,
            "realized_pnl": realized_pnl,
            "equity": equity,
            "trade_status": trade_status,
        })

    # Force-close any positions still blocking capital
    if executed:
        force_ts = _latest_timestamp(events, meta)
        logger.info(
            "Force-closing %d open position(s) at end of backtest (%s)",
            len(executed), force_ts,
        )
        available, blocked = _force_close_remaining_positions(
            executed, tc_map, meta, available, blocked,
            force_ts, event_log, force_closed_log, gross_pnls,
        )
        completed_exits += len(force_closed_log)

    if abs(blocked) > 0.001:
        raise RuntimeError(
            f"Backtest ended with blocked capital remaining: {blocked:.2f}"
        )

    executed_entries = len([
        e for e in event_log
        if e["event_type"] == "ENTRY" and e["trade_status"] == "EXECUTED"
    ])

    final_report = _build_final_report(
        initial_capital=initial_capital,
        available=available,
        blocked=blocked,
        gross_pnls=gross_pnls,
        completed_trades_count=completed_exits,
        rejected_count=len(rejected_trades),
        executed_entry_count=executed_entries,
    )

    # Align simulated cash with charge-adjusted final balance
    available = final_report["final_available_funds"]
    blocked = 0.0

    event_log_df = pd.DataFrame(event_log)

    return {
        "summary": {
            **final_report,
            "total_realized_pnl": final_report["net_pnl_before_charges"],
            "maximum_capital_utilized": _round_money(max_capital_utilized),
            "minimum_available_funds_reached": _round_money(min_available_reached),
        },
        "final_report": final_report,
        "force_closed_trades": force_closed_log,
        "rejected_trades": rejected_trades,
        "event_log": event_log,
        "event_log_columns": list(event_log_df.columns) if not event_log_df.empty else _empty_columns(),
        "event_log_records": event_log_df.to_dict(orient="records"),
        "timeline": event_log,
    }


def _empty_columns() -> List[str]:
    return [
        "timestamp", "event_type", "trade_id", "symbol", "trade_value",
        "available_funds_before", "available_funds_after",
        "blocked_funds_before", "blocked_funds_after",
        "realized_pnl", "equity", "trade_status",
    ]


def _empty_result(initial_capital: float) -> Dict[str, Any]:
    report = _build_final_report(initial_capital, initial_capital, 0.0, [], 0, 0, 0)
    return {
        "summary": {
            **report,
            "total_realized_pnl": 0.0,
            "maximum_capital_utilized": 0.0,
            "minimum_available_funds_reached": _round_money(initial_capital),
        },
        "final_report": report,
        "force_closed_trades": [],
        "rejected_trades": [],
        "event_log": [],
        "event_log_columns": _empty_columns(),
        "event_log_records": [],
        "timeline": [],
    }


def demonstrate_fund_reuse() -> Dict[str, Any]:
    """Example: capital consumed, released on exit, reused for later trades."""
    trades = [
        {
            "status": "CLOSED", "symbol": "A",
            "entry_time": "2026-01-01 09:00", "exit_time": "2026-01-01 10:00",
            "entry_premium": 100, "lot_size": 500, "gross_pnl_amount": 2000,
        },
        {
            "status": "CLOSED", "symbol": "C",
            "entry_time": "2026-01-01 09:30", "exit_time": "2026-01-01 10:30",
            "entry_premium": 80, "lot_size": 500, "gross_pnl_amount": -1000,
        },
        {
            "status": "CLOSED", "symbol": "B",
            "entry_time": "2026-01-01 10:30", "exit_time": "2026-01-01 11:00",
            "entry_premium": 60, "lot_size": 500, "gross_pnl_amount": 500,
        },
    ]
    return track_funds(trades, initial_capital=100_000)
