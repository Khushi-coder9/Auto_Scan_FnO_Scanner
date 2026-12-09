# Auto Scan F&O Scanner

Live scanner and backtester for NSE Futures & Options. It watches the F&O equity universe plus NIFTY, BANKNIFTY, FINNIFTY, and MIDCPNIFTY, ranks call and put setups, and can replay the same rules on historical candles.

The dashboard is a Flask app with two tabs:

- **Scanner** — manual scan, auto live scan, strategy toggles, index and stock tables, and Telegram alerts
- **Backtest** — historical runs with entry, exit, and stop-loss controls, plus performance tables

## Strategy

A symbol is a **BUY CALL** or **BUY PUT** only when the enabled filters all agree on the latest candle. Defaults live in `strategy_config.json` and can be changed from the dashboard.

| Filter | Default | What it checks |
| --- | --- | --- |
| EMA | 20 / 50, on | Price stacked with EMA20 and EMA50, and the crossover happened on the latest candle |
| RSI | 50 / 50, on | RSI above the call threshold, or below the put threshold |
| Volume | 100,000, on | Latest bar volume is at least the minimum |
| Trend / MACD | on | MACD agrees with the side of the trade |

Optional filters (off by default): implied volatility, gap, and distance from the 52-week high or low.

Matching names are ranked by RSI, EMA stack, and MACD, then paired with an option strike, expiry, lot size, premium, and PCR when that data is available. Auto-scan Telegram alerts are sent for the strongest setups (confidence 1.0) during NSE market hours (09:15–15:30 IST, weekdays).

## Backtest

The backtest replays the scanner rules on historical candles (Yahoo Finance, or Zerodha Kite when you are logged in). You can set:

- Symbols and date range
- Candle interval, plus separate EMA entry and exit intervals
- Confidence filter and cooldown
- Exit mode: percentage take-profit, EMA-spread reduction, or a candle-based stop
- Stop-loss and take-profit percentages
- Starting capital

Results include the trade list, win rate, P&L after charges, and capital used. Each results table has a control at the top to download the full table as `.xlsx`.

## Data sources

- **Zerodha Kite** — live quotes, instruments, and history after you log in from the dashboard
- **Yahoo Finance** — charts and historical candles used by the scanner and backtest
- **NSE** — option chain fields (OI, IV, PCR, premiums) when a public fetch succeeds

The equity list is the static NSE F&O snapshot in `data/fo_stocks.py`. Index symbols are NIFTY, BANKNIFTY, FINNIFTY, and MIDCPNIFTY.

## Requirements

- Python 3.10+
- A Zerodha Kite Connect app (API key and secret) if you want live Kite data and login
- Optional: an OpenRouter API key for the in-dashboard chat

## Setup

```bash
git clone https://github.com/Khushi-coder9/Auto_Scan_FnO_Scanner.git
cd Auto_Scan_FnO_Scanner
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Copy the variables below into a `.env` file in the project root. Do not commit that file.

```env
KITE_API_KEY=your_kite_api_key
KITE_API_SECRET=your_kite_api_secret
SECRET_KEY=a-long-random-string
OPENROUTER_API_KEY=
PORT=5000
```

`KITE_API_KEY` / `KITE_API_SECRET` are also read if you set `ZERODHA_API_KEY` / `ZERODHA_API_SECRET`. Set the Kite redirect URL to `http://localhost:5000/login/zerodha/callback` (or the public URL you deploy on).

## Run

**Dashboard**

```bash
python -m webapp.app
```

Open `http://localhost:5000`. Use **Login with Zerodha** before a live scan if you want Kite data. **Manual Scan** runs one pass. **Auto Live Scan** repeats on the interval you pick and can send Telegram alerts to chat IDs saved in `telegram_subscribers.json`.

**One-shot CLI scan**

```bash
python main.py
```

Prints the universe size, active filters, and the top stock and ranked opportunities.

**Background worker**

`run_scanner.py` is meant to run beside the web app (see Docker below). It waits for a Zerodha access token, then scans about once a minute and sends Telegram alerts.

## Docker

`docker-compose.yml` starts two containers that share a volume for the Zerodha token:

- `web` — Gunicorn on port **8080**
- `scanner` — `python run_scanner.py`

```bash
docker compose up --build
```

The dashboard is at `http://localhost:8080`. Log in once in the browser so the worker can read the token and start scanning.

`render.yaml` is a Render blueprint that installs `requirements.txt` and starts `gunicorn webapp.app:app`.

## Project layout

```text
main.py                 CLI scan
run_scanner.py          Background auto-scanner worker
webapp/                 Flask dashboard, auto-scan, Telegram
scanner/                Universe scan and index scan
strategy/               Signal rules and ranking score
indicators/             EMA, RSI, MACD
backtest/               Engine, metrics, capital, report
data/                   Kite, Yahoo, NSE fetchers and F&O symbol list
config_manager.py       Reads and writes strategy_config.json
strategy_config.json    Saved filter settings
docker-compose.yml      Web + scanner
```


