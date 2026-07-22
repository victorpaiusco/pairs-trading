import numpy as np
import pandas as pd
import yfinance as yf

tickers = [
    "V", "MA",
    "HD", "LOW",
    "KO", "PEP",
    "PG", "CL",
    "MO", "PM",
    "UPS", "FDX",
    "GS", "MS",
    "CVX", "XOM",
]

training = ["2015-01-01", "2020-12-31"]
testing = ["2021-01-01", "2025-12-31"]


def stock_prices(tickernames, start_date, end_date):
    raw = yf.download(tickernames, start=start_date, end=end_date)
    return raw["Close"]


def clean(prices, min_coverage=0.99):
    current_cov = prices.notna().mean()
    kept_tickers = current_cov[current_cov >= min_coverage].index
    dropped_tickers = [i for i in prices.columns if i not in kept_tickers]
    if dropped_tickers:
        print(
            f"Dropping {len(dropped_tickers)} tickers due to insufficient coverage: {dropped_tickers}")
    prices = prices[kept_tickers].ffill().dropna()
    return prices


def build():
    prices = stock_prices(tickers, training[0], testing[1])
    prices = clean(prices)
    logp = np.log(prices)

    train_prices = logp.loc[training[0]:training[1]]
    trade_prices = logp.loc[testing[0]:testing[1]]
    return train_prices, trade_prices


build()

if __name__ == "__main__":
    train_prices, trade_prices = build()
    train_prices.to_csv("prices_training.csv")
    trade_prices.to_csv("prices_trading.csv")
    print(train_prices.shape, trade_prices.shape)
