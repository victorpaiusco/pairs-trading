# Pairs Trading with Cointegration Testing

A statistical-arbitrage backtest on economically-linked equity pairs. The pipeline
screens candidate pairs for cointegration on a training window, fits a hedge ratio,
and trades a z-score mean-reversion strategy out-of-sample on a held-out period.
Then evaluates whether the edge survives transaction costs.

## Key finding

The strategy is **profitable gross but unprofitable net of transaction costs**: a
classic result for daily-rebalanced stat-arb. The spread mean-reverts and the gross
Sharpe is positive, but the round-trip cost of trading the pair consumes the edge.
The interesting question is therefore not "does it work?" but "below what per-trade
cost does it work?" — which the backtest quantifies via a cost sweep.

Gross Sharpe (annualised), 0.41
Net Sharpe (1% cost/trade), -0.62 
Max drawdown (cum. log P&L), -0.134
Win rate, 0.497

*(Net figures are highly sensitive to the assumed cost per trade — see the sweep in `backtest.py`.)*

## Method

1. **Universe** — eight sector-matched candidate pairs with a plausible economic link
   (e.g. V/MA, KO/PEP, GS/MS, CVX/XOM).
2. **Cointegration** — Engle–Granger test (`statsmodels.coint`) on log prices over the
   training window (2015–2020); pairs ranked by p-value.
3. **Hedge ratio** — OLS of one log-price on the other gives β (hedge ratio) and α, defining the
   spread `s = log(A) − β·log(B) − α`.
4. **Signal** — a 60-day trailing z-score of the spread; enter at |z| > 2, exit on
   mean reversion (z crossing zero).
5. **Backtest** — traded out-of-sample (2021–2025), evaluating gross/net Sharpe,
   maximum drawdown and win rate, with a sensitivity sweep over per-trade cost.

## Repository structure

`data_cleanup.py` - Downloads prices via `yfinance`, cleans, splits into train/trade, saves as log prices |
`cointegration.py` - Ranks candidate pairs by cointegration p-value; fits and plots the chosen spread |
`backtest.py` - Runs the z-score strategy on the held-out period and reports performance metrics |
`prices_training.csv` - Cached log prices, 2015–2020 (training) |
`prices_trading.csv` - Cached log prices, 2021–2025 (out-of-sample) |

## Notes & limitations

- Cost model is a simple per-unit-turnover charge; results are sensitive to it.
- Fixed z-score thresholds (±2) and a fixed 60-day window — not optimised, to avoid
  overfitting on the trade window.
- Single chosen pair (V/MA); the framework generalises to the full candidate set.
