"""Compare predictions with the only measured pressures in the data set.

Qazian-1X has four drill-stem-test (DST) pressures. Under LOWO, Qazian-1X is
held out, so the models predicting it never saw its labels. For each DST depth
we take the nearest 0.5 m sample and report the interpreted label and the
seed-averaged, bounded predictions.

Writes results/dst_check.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import RAW_DIR, RESULTS_DIR, WELLS_CSV

WELL = "QAZIAN -1X"
ML = ["rf", "xgb", "mlp", "cnn"]


def predictions(fset):
    ob = pd.read_csv(WELLS_CSV, usecols=["well", "tvd", "ob"])
    frames = []
    for s in range(3):
        t = pd.read_csv(RESULTS_DIR / f"preds_lowo_{fset}_tree_s{s}.csv.gz")
        n = pd.read_csv(RESULTS_DIR / f"preds_lowo_{fset}_nn_s{s}.csv.gz")
        t[["mlp", "cnn"]] = n[["mlp", "cnn"]].values
        t = t[t.well == WELL].merge(ob, on=["well", "tvd"])
        for m in ML:                       # same bound as 03_metrics.py
            t[m] = t[m].clip(lower=0, upper=t.ob)
        t["avg"] = t[ML].mean(axis=1)
        frames.append(t)
    cols = ["ppp", "eaton", "xgb", "cnn", "avg"] + (["eaton_g"] if fset == "nointerp" else [])
    return pd.concat(frames).groupby("tvd", as_index=False)[cols].mean()


def main():
    raw = pd.read_csv(RAW_DIR / f"{WELL}.csv", encoding="utf-8-sig")
    raw.columns = raw.columns.str.strip().str.lower()
    dst = raw.replace([-999.25, -999], np.nan).dropna(subset=["dst"])[["tvd", "dst", "hp", "ob"]]

    rows = []
    for fset in ["all", "nointerp"]:
        p = predictions(fset)
        for _, r in dst.iterrows():
            k = int(np.argmin(np.abs(p.tvd - r.tvd)))
            q = p.iloc[k]
            row = dict(features=fset, tvd=round(r.tvd, 1), grid_tvd=round(q.tvd, 2), dst=r.dst,
                       dst_over_hp=r.dst / r.hp, label=q.ppp, eaton=q.eaton, xgb=q.xgb,
                       cnn=q.cnn, avg=q.avg)
            if fset == "nointerp":
                row["eaton_g"] = q.eaton_g
            rows.append(row)
    out = pd.DataFrame(rows)
    out.round(1).to_csv(RESULTS_DIR / "dst_check.csv", index=False)
    for fset, g in out.groupby("features"):
        cols = [c for c in ["label", "eaton", "eaton_g", "xgb", "cnn", "avg"] if c in g and g[c].notna().all()]
        print(fset, "mean (prediction - DST), psi:", {c: round(float((g[c] - g.dst).mean())) for c in cols})
    print(out.round(0).to_string(index=False))


if __name__ == "__main__":
    main()
