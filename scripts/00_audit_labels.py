"""How close is the interpreted pore-pressure label to a sonic Eaton estimate?

For each well, find the Eaton exponent n that best reproduces the label and
report the R^2 it reaches, plus R^2 with the textbook n = 3.
Writes results/label_audit.csv
"""
import numpy as np
import pandas as pd

from common import RESULTS_DIR, WELLS_CSV


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def eaton(d, n):
    return d.ob - (d.ob - d.hp) * (d.dt_nct / d.dt) ** n


df = pd.read_csv(WELLS_CSV)
grid = np.arange(0.2, 4.01, 0.05)
rows = []
for w, d in df.groupby("well"):
    scores = [r2(d.ppp, eaton(d, n)) for n in grid]
    k = int(np.argmax(scores))
    rows.append((w, len(d), round(grid[k], 2), scores[k], r2(d.ppp, eaton(d, 3.0)),
                 float((d.ppp < d.hp).mean() * 100)))
out = pd.DataFrame(rows, columns=["well", "n", "best_n", "r2_best_n", "r2_n3", "pct_below_hydrostatic"])
out.round(3).to_csv(RESULTS_DIR / "label_audit.csv", index=False)
print(out.round(3).to_string(index=False))
print("\nmedian best n:", out.best_n.median(), " wells with best-n R2 < 0.5:", int((out.r2_best_n < 0.5).sum()))
