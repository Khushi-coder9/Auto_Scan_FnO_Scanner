"""
F&O option-chain helpers: ATM strike quote, lot sizes, premiums.

Lot sizes are loaded from the latest available NSE F&O bhavcopy (CM-UDiFF format),
which includes ``NewBrdLotQty`` per contract — authoritative vs static tables.

Premiums are taken from the same NSE option-chain snapshot already used for strikes
(``lastPrice``, with bid/ask midpoint fallback).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent
_LOT_OVERRIDE_CSV = _PROJECT_ROOT / "data" / "fno_lot_overrides.csv"

# --- Lot sizes -----------------------------------------------------------------


def _try_fno_bhav_for_date(trade_date_dd_mm_yyyy: str) -> pd.DataFrame | None:
    try:
        from nselib import derivatives as nse_deriv  # type: ignore
    except Exception:
        return None
    try:
        df = nse_deriv.fno_bhav_copy(trade_date=trade_date_dd_mm_yyyy)
    except Exception:
        return None
    if df is None or getattr(df, "empty", True):
        return None
    if "TckrSymb" not in df.columns or "NewBrdLotQty" not in df.columns:
        return None
    return df


def _merge_csv_lot_overrides(lot_map: dict[str, int]) -> dict[str, int]:
    """Optional ``data/fno_lot_overrides.csv`` with columns ``symbol``, ``lot_size`` (overrides bhav)."""
    if not _LOT_OVERRIDE_CSV.is_file():
        return lot_map
    try:
        odf = pd.read_csv(_LOT_OVERRIDE_CSV)
    except Exception:
        return lot_map
    col_sym = next((c for c in odf.columns if str(c).strip().lower() in ("symbol", "ticker", "underlying")), None)
    col_lot = next((c for c in odf.columns if str(c).strip().lower() in ("lot_size", "lot", "newbrdlotqty")), None)
    if not col_sym or not col_lot:
        return lot_map
    out = dict(lot_map)
    for _, r in odf.iterrows():
        sym = str(r[col_sym]).strip().upper()
        if not sym or sym == "NAN":
            continue
        try:
            out[sym] = int(pd.to_numeric(r[col_lot], errors="coerce"))
        except (TypeError, ValueError):
            continue
    return out


def load_fo_lot_sizes(max_calendar_days_back: int = 14) -> tuple[dict[str, int], str | None]:
    """
    Build ``underlying_symbol (upper) -> market lot`` from the most recent
    bhav file that returns data.

    Returns:
        (lot_map, bhav_trade_date as DD-MM-YYYY or None)
    """
    t = datetime.now().date()
    for i in range(max_calendar_days_back):
        d = t - timedelta(days=i)
        label = d.strftime("%d-%m-%Y")
        df = _try_fno_bhav_for_date(label)
        if df is None or df.empty:
            continue
        sub = df[["TckrSymb", "NewBrdLotQty"]].dropna()
        if sub.empty:
            continue
        sub = sub.copy()
        sub["TckrSymb"] = sub["TckrSymb"].astype(str).str.strip().str.upper()
        sub["NewBrdLotQty"] = pd.to_numeric(sub["NewBrdLotQty"], errors="coerce")
        sub = sub.dropna(subset=["NewBrdLotQty"])
        if sub.empty:
            continue
        lot_map: dict[str, int] = {}
        for sym, grp in sub.groupby("TckrSymb"):
            v = int(grp["NewBrdLotQty"].iloc[0])
            if v > 0:
                lot_map[str(sym).upper()] = v
        if lot_map:
            return _merge_csv_lot_overrides(lot_map), label
    return _merge_csv_lot_overrides({}), None


def lookup_lot_size(symbol: str, lot_map: dict[str, int]) -> int | None:
    if not symbol or not lot_map:
        return None
    return lot_map.get(symbol.strip().upper())


# --- Premium from chain --------------------------------------------------------


def _strike_match(a: float, b: float, eps: float = 0.01) -> bool:
    return abs(float(a) - float(b)) <= eps


def _coerce_float(x: Any) -> float | None:
    if x is None or x == "" or x == "-":
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if v < 0:
        return None
    return v


def _premium_from_quote(opt: dict[str, Any]) -> tuple[float | None, str | None]:
    """
    Best-effort premium from NSE CE/PE quote object.
    Returns (price, source_tag).
    """
    if not isinstance(opt, dict):
        return None, None

    for key in ("lastPrice", "lastTradedPrice", "ltp", "LTP"):
        if key in opt:
            v = _coerce_float(opt.get(key))
            if v is not None:
                return v, key

    bid = _coerce_float(opt.get("bidprice") or opt.get("bidPrice") or opt.get("bid"))
    ask = _coerce_float(opt.get("askPrice") or opt.get("askprice") or opt.get("ask"))
    if bid is not None and ask is not None:
        return (bid + ask) / 2.0, "mid(bid,ask)"

    for key in ("closePrice", "previousClose", "pClose"):
        if key in opt:
            v = _coerce_float(opt.get(key))
            if v is not None:
                return v, key

    return None, None


def premium_from_chain_rows(
    rows: list[dict[str, Any]] | None,
    strike: float,
    opt_type: str,
    expiry: str | None,
) -> tuple[float | None, str | None]:
    """NSE ``records.data`` style rows."""
    if not rows:
        return None, None
    side = "CE" if opt_type.upper() == "CE" else "PE"
    for row in rows:
        if expiry and row.get("expiryDate") != expiry:
            continue
        sp = row.get("strikePrice")
        if sp is None:
            continue
        if not _strike_match(float(sp), float(strike)):
            continue
        leg = row.get(side)
        if not isinstance(leg, dict):
            continue
        px, src = _premium_from_quote(leg)
        if px is not None:
            return px, src
    return None, None


def _premium_from_pnsea_df_row(row: pd.Series, opt_type: str) -> tuple[float | None, str | None]:
    side = opt_type.upper()
    candidates: list[str] = [
        f"{side}_lastPrice",
        f"{side}_lastTradedPrice",
        f"{side}_ltp",
        f"{side}_close",
        f"{side}_closePrice",
        "lastPrice",
    ]
    lower_map = {str(c).lower(): c for c in row.index}
    for pat in candidates:
        lc = pat.lower()
        col = lower_map.get(lc)
        if col is None:
            continue
        v = _coerce_float(row.get(col))
        if v is not None:
            return v, str(col)
    return None, None


def premium_from_bundle_df(
    df: pd.DataFrame | None,
    strike: float,
    opt_type: str,
) -> tuple[float | None, str | None]:
    if df is None or df.empty:
        return None, None

    strike_col = None
    for c in ("strikePrice", "StrikePrice", "strike", "STRIKE", "StrkPric"):
        if c in df.columns:
            strike_col = c
            break
    if strike_col is None:
        return None, None

    tmp = df.copy()
    tmp["_dist"] = (pd.to_numeric(tmp[strike_col], errors="coerce") - float(strike)).abs()
    tmp = tmp.sort_values("_dist")
    if tmp.empty or float(tmp.iloc[0]["_dist"]) > 0.05:
        return None, None
    return _premium_from_pnsea_df_row(tmp.iloc[0], opt_type)


def premium_from_bundle(
    bundle: dict[str, Any],
    strike: float,
    opt_type: str,
    expiry: str | None,
) -> tuple[float | None, str | None]:
    """Use raw chain rows and/or pnsea dataframe embedded in bundle."""
    px, src = premium_from_bundle_df(bundle.get("df"), strike, opt_type)
    if px is not None:
        return px, src
    return premium_from_chain_rows(bundle.get("data"), strike, opt_type, expiry)


def _iv_from_quote(opt: dict[str, Any]) -> float | None:
    if not isinstance(opt, dict):
        return None
    for key in ("impliedVolatility", "iv", "IV"):
        if key in opt:
            v = _coerce_float(opt.get(key))
            if v is not None:
                return v
    return None


def _iv_from_pnsea_df_row(row: pd.Series, opt_type: str) -> float | None:
    side = opt_type.upper()
    candidates = [
        f"{side}_impliedVolatility",
        f"{side}_iv",
        f"{side}_IV",
        "impliedVolatility",
    ]
    lower_map = {str(c).lower(): c for c in row.index}
    for pat in candidates:
        col = lower_map.get(pat.lower())
        if col is None:
            continue
        v = _coerce_float(row.get(col))
        if v is not None:
            return v
    return None


def select_strike_with_iv_threshold(
    bundle: dict[str, Any],
    spot: float,
    signal: str,
    iv_threshold: float = 50.0,
) -> tuple[float, str, str | None, float] | None:
    """
    Pick nearest-to-spot strike where side IV >= threshold.
    Returns (strike, opt_type, quote_time, iv).
    """
    opt_type = "CE" if signal == "BUY CALL" else "PE"
    expiry = bundle.get("expiry")

    rows = bundle.get("data") or []
    candidates: list[tuple[float, float, str | None, float]] = []
    for row in rows:
        if expiry and row.get("expiryDate") != expiry:
            continue
        leg = row.get(opt_type)
        if not isinstance(leg, dict):
            continue
        iv = _iv_from_quote(leg)
        if iv is None or iv < iv_threshold:
            continue
        sp = row.get("strikePrice")
        if sp is None:
            continue
        strike = float(sp)
        qtime = leg.get("lastUpdateTime") or leg.get("updatedAt")
        dist = abs(strike - float(spot))
        candidates.append((dist, strike, qtime, iv))

    if candidates:
        candidates.sort(key=lambda x: x[0])
        _, strike, qtime, iv = candidates[0]
        return strike, opt_type, (str(qtime) if qtime is not None else None), float(iv)

    df = bundle.get("df")
    if df is None or getattr(df, "empty", True):
        return None
    strike_col = next((c for c in ("strikePrice", "StrikePrice", "strike", "STRIKE", "StrkPric") if c in df.columns), None)
    if strike_col is None:
        return None

    tmp = df.copy()
    tmp[strike_col] = pd.to_numeric(tmp[strike_col], errors="coerce")
    tmp = tmp.dropna(subset=[strike_col])
    if tmp.empty:
        return None

    tmp["_iv"] = tmp.apply(lambda r: _iv_from_pnsea_df_row(r, opt_type), axis=1)
    tmp = tmp[tmp["_iv"].notna() & (tmp["_iv"] >= float(iv_threshold))].copy()
    if tmp.empty:
        return None
    tmp["_dist"] = (tmp[strike_col].astype(float) - float(spot)).abs()
    tmp = tmp.sort_values("_dist")
    row = tmp.iloc[0]
    strike = float(row[strike_col])
    iv = float(row["_iv"])
    time_col = next((c for c in ("lastUpdateTime", f"{opt_type}_lastUpdateTime", "timestamp", "LastUpdateTime") if c in row.index), None)
    strike_time = str(row[time_col]) if time_col and row.get(time_col) is not None else None
    return strike, opt_type, strike_time, iv


def contract_premium_and_value(
    bundle: dict[str, Any],
    underlying: str,
    strike: float,
    opt_type: str,
    expiry: str | None,
    lot_map: dict[str, int],
) -> dict[str, Any]:
    """
    Assemble strike / lot / premium / notional for one leg (per user schema).

    ``total_contract_value`` = premium × lot (per-contract rupee exposure at LTP).
    """
    sym = underlying.strip().upper()
    lot = lookup_lot_size(sym, lot_map)
    prem, prem_source = premium_from_bundle(bundle, strike, opt_type, expiry)
    total = None
    if prem is not None and lot is not None:
        total = round(float(prem) * int(lot), 4)

    out: dict[str, Any] = {
        "strike_price": float(strike),
        "lot_size": lot,
        "premium_price": round(float(prem), 4) if prem is not None else None,
        "premium_source": prem_source,
        "total_contract_value": total,
    }
    return out
