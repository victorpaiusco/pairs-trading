import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

train_prices = pd.read_csv("prices_training.csv",
                           index_col=0, parse_dates=True)
model = sm.OLS(train_prices["V"], sm.add_constant(train_prices["MA"])).fit()
alpha, beta = model.params["const"], model.params["MA"]

trade_prices = pd.read_csv("prices_trading.csv", index_col=0, parse_dates=True)

spread = (trade_prices["V"]) - beta * (trade_prices["MA"]) - alpha

trail_mean = spread.rolling(60, closed='left').mean()
trail_std = spread.rolling(60, closed='left').std()
z_scores = (spread - trail_mean) / trail_std

position = 0
positions = []
for z in z_scores:
    if pd.isna(z):
        positions.append(0)
        continue
    if position != 0:
        if position == 1 and z > 0:
            position = 0
        elif position == -1 and z < 0:
            position = 0
    elif z < -2:
        position = 1
    elif z > 2:
        position = -1
    positions.append(position)
positions = pd.Series(positions, index=z_scores.index)

print(positions.value_counts())

spread_change = spread.diff()
pnl = positions.shift(1) * spread_change

cum_pnl = pnl.cumsum()

costs = positions.diff().abs() * 0.01
print("Costs =", costs.sum())

sharpe_ratio = pnl.mean() / pnl.std() * np.sqrt(252)
print("Gross Sharpe ratio =", sharpe_ratio)

pnl_net = pnl - costs.reindex(pnl.index).fillna(0)
sharpe_net = pnl_net.mean() / pnl_net.std() * np.sqrt(252)
print("Sharpe ratio (net of costs) =", sharpe_net)

drawdown = cum_pnl - cum_pnl.cummax()
max_drawdown = drawdown.min()
print("Maximum drawdown =", max_drawdown)

active = pnl[pnl != 0]
win_rate = (active > 0).mean()
print("Win rate =", win_rate)

for c in [0.0, 0.001, 0.002, 0.005, 0.01]:
    cost_c = positions.diff().abs() * c
    net = pnl - cost_c.reindex(pnl.index).fillna(0)
    s = net.mean() / net.std() * np.sqrt(252)
    print(f"cost {c}: net Sharpe {s:.3f}")

cum_pnl.plot()
plt.title("V/MA strategy — cumulative log P&L")
plt.axhline(0, color="grey", lw=0.5)
plt.show()
