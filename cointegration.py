from itertools import combinations
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import coint

train_prices = pd.read_csv("prices_training.csv",
                           index_col=0, parse_dates=True)

candidate_pairs = [
    ("V", "MA"), ("HD", "LOW"), ("KO", "PEP"), ("PG", "CL"),
    ("MO", "PM"), ("UPS", "FDX"), ("GS", "MS"), ("CVX", "XOM"),
]

results = []
for a, b in candidate_pairs:
    stat, pvalue, _ = coint(train_prices[a], train_prices[b])
    results.append((a, b, pvalue))

results = pd.DataFrame(results, columns=["stock1", "stock2", "pvalue"])
results = results.sort_values("pvalue").reset_index(drop=True)

print(results.head(15).to_string(index=False))

PAIR = ("V", "MA")

y = train_prices[PAIR[0]]
x = train_prices[PAIR[1]]

model = sm.OLS(y, sm.add_constant(x)).fit()
alpha = model.params["const"]
beta = model.params[PAIR[1]]
spread = y - beta * x - alpha

print(f"\n{PAIR[0]}/{PAIR[1]}:  beta = {beta:.4f}   alpha = {alpha:.4f}")
print(f"spread mean = {spread.mean():.4f}   sd = {spread.std():.4f}")

crossings = (np.sign(spread - spread.mean()).diff() != 0).sum()
print(f"mean crossings = {crossings}")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(x, y, s=4, alpha=0.3)
xs = np.linspace(x.min(), x.max(), 100)
axes[0].plot(xs, alpha + beta * xs, color="red", lw=2)
axes[0].set_xlabel(f"log {PAIR[1]}")
axes[0].set_ylabel(f"log {PAIR[0]}")
axes[0].set_title(f"{PAIR[0]} vs {PAIR[1]}, log prices (β={beta:.3f})")

axes[1].plot(spread.index, spread, lw=1)
axes[1].axhline(spread.mean(), color="red", lw=1)
axes[1].axhline(spread.mean() + 2 * spread.std(), color="grey", ls="--", lw=1)
axes[1].axhline(spread.mean() - 2 * spread.std(), color="grey", ls="--", lw=1)
axes[1].set_ylabel(f"log {PAIR[0]} − β·log {PAIR[1]}")
axes[1].set_title("spread, training window")

plt.tight_layout()
plt.show()
