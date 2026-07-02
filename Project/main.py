from data.scan_log import get_last_scan_time
from fo_universe import load_fo_universe
from scanner.scanner import scan_fo_universe


def _print_ranked(title, rows, empty_message, limit=None):
    print("\n" + "=" * 44)
    print(title)
    print("=" * 44)
    if not rows:
        print(empty_message)
        return
    show = rows if limit is None else rows[:limit]
    for r in show:
        conf = r.get("confidence")
        seg = r.get("segment") or "-"
        conf_s = f"{conf:.2f}" if conf is not None else "-"
        strike_time = r.get("strike_time") or r.get("timestamp") or "NA"
        lot = r.get("lot_size")
        prem = r.get("premium_price")
        tcv = r.get("total_contract_value")
        iv = r.get("selected_iv")
        lot_s = str(lot) if lot is not None else "-"
        prem_s = f"{prem:.2f}" if prem is not None else "-"
        tcv_s = f"{tcv:.2f}" if tcv is not None else "-"
        iv_s = f"{iv:.2f}" if iv is not None else "-"
        print(
            f"{r['symbol']} ({seg}) | {r['signal']} | conf={conf_s} | "
            f"K={r.get('strike_price')} {r.get('type')} | IV={iv_s} | lot={lot_s} | prem={prem_s} | "
            f"1-lot~{tcv_s} | PCR={r.get('pcr')} | Expiry={r.get('expiry')} | Time={strike_time}"
        )


def main():
    universe = load_fo_universe()
    if not universe.get("equities"):
        print("Universe is empty.")
        return

    out = scan_fo_universe(universe)
    stock_rows = out.get("stock_opportunities") or []
    results = out["results"] or []
    meta = out["meta"] or {}

    print(
        f"\nF&O universe: {meta.get('equity_universe_size', 0)} equities | "
        f"Scanned: {meta.get('symbols_scanned', 0)} | "
        f"Skipped(no live): {meta.get('symbols_skipped_no_live', 0)} | "
        f"Skipped(no ohlc): {meta.get('symbols_skipped_no_ohlc', 0)} | "
        f"Errors: {meta.get('symbol_errors', 0)} | "
        f"Workers={meta.get('parallel_workers')} | "
        f"Elapsed {meta.get('elapsed_seconds')}s"
    )
    
    # Display active conditions
    active_conditions = meta.get('active_conditions', 'N/A')
    print(f"Active Conditions: {active_conditions}")
    if meta.get("data_layer"):
        dl = meta["data_layer"]
        print(f"Data layer: live={dl.get('live')} universe={dl.get('universe')}")

    _print_ranked(
        "STOCK OPPORTUNITIES",
        stock_rows,
        "(no stock opportunities this run)",
        limit=25,
    )

    _print_ranked(
        "RANKED OPPORTUNITIES",
        results,
        "(no opportunities this run)",
        limit=25,
    )

    print("\nLast scan log:", get_last_scan_time("yahoo"))


if __name__ == "__main__":
    main()
