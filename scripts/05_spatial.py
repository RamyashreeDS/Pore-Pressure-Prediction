"""Does geographic or feature-space distance predict how well a held-out well is predicted?

Uses LOWO per-well scores from 03_metrics.py.
Writes results/spatial_per_well.csv and results/spatial_correlations.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

from common import ALL_FEATURES, RESULTS_DIR, TARGET, WELLS_CSV, haversine_km

MODELS = ["eaton", "rf", "xgb", "mlp", "cnn", "avg"]


def js_shift(a: pd.DataFrame, b: pd.DataFrame, bins=30) -> float:
    """Mean Jensen-Shannon divergence over input features (base 2, in [0, 1])."""
    vals = []
    for f in ALL_FEATURES:
        lo, hi = np.percentile(np.r_[a[f], b[f]], [0.5, 99.5])
        ha, _ = np.histogram(a[f].clip(lo, hi), bins=bins, range=(lo, hi))
        hb, _ = np.histogram(b[f].clip(lo, hi), bins=bins, range=(lo, hi))
        vals.append(jensenshannon(ha + 1e-9, hb + 1e-9, base=2) ** 2)
    return float(np.mean(vals))


def main():
    df = pd.read_csv(WELLS_CSV)
    xy = df.groupby("well")[["lat", "lon", "group"]].first()
    pw = pd.read_csv(RESULTS_DIR / "table_per_well.csv")
    pw = pw[(pw.protocol == "lowo") & (pw.features == "all")]
    r2 = pw.pivot(index="well", columns="model", values="r2")

    rows = []
    for w in xy.index:
        others = xy.drop(index=w)
        d = [haversine_km(xy.lat[w], xy.lon[w], others.lat[o], others.lon[o]) for o in others.index]
        a, b = df[df.well == w], df[df.well != w]
        rows.append(dict(
            well=w, nearest_km=float(np.min(d)), mean_km=float(np.mean(d)),
            n_within_10km=int(np.sum(np.array(d) < 10)),
            js_shift=js_shift(a, b),
            pp_mean_shift=float(abs(a[TARGET].mean() - b[TARGET].mean())),
            depth_mid=float(a.tvd.median())))
    sp = pd.DataFrame(rows).set_index("well").join(r2[MODELS].add_prefix("r2_"))
    sp.round(4).to_csv(RESULTS_DIR / "spatial_per_well.csv")

    cors = []
    for x in ["nearest_km", "mean_km", "n_within_10km", "js_shift", "pp_mean_shift", "depth_mid"]:
        for m in MODELS:
            rho, p = stats.spearmanr(sp[x], sp[f"r2_{m}"])
            cors.append((x, m, float(rho), float(p)))
    cors = pd.DataFrame(cors, columns=["predictor", "model", "spearman_rho", "p"])
    cors.round(4).to_csv(RESULTS_DIR / "spatial_correlations.csv", index=False)
    print(sp.round(3).to_string())
    print(cors.pivot(index="predictor", columns="model", values="spearman_rho").round(2))
    print(cors.pivot(index="predictor", columns="model", values="p").round(3))


if __name__ == "__main__":
    main()
