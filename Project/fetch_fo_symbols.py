from __future__ import annotations

from nse_fo_fetcher import get_fo_symbols


def main() -> None:
    symbols = get_fo_symbols(force_refresh=True)
    print(f"Fetched {len(symbols)} F&O symbols.")
    if symbols:
        print("First 10:", symbols[:10])


if __name__ == "__main__":
    main()

