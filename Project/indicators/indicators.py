import pandas as pd


def calculate_indicators(df, ema_short=20, ema_long=50):
    df["MA9"] = df["Close"].rolling(window=9).mean()
    df["EMA20"] = df["Close"].ewm(span=ema_short).mean()
    df["EMA50"] = df["Close"].ewm(span=ema_long).mean()

    delta = df["Close"].diff()

    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()

    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = df["Close"].ewm(span=12).mean()
    ema26 = df["Close"].ewm(span=26).mean()
    df["MACD"] = ema12 - ema26

    return df