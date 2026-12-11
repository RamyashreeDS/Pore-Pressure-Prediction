"""Clean the 21 raw well files and put them on a common 0.5 m depth grid.

Output: data/processed/wells_0p5m.csv and results/well_summary.csv
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from common import (BIN_M, BLIND_WELLS, COORD_NAME, MURREE_CUTS, PROC_DIR, RAW_DIR,
                    RESULTS_DIR, WELLS_CSV, ensure_dirs, haversine_km)

KEEP = ["depth", "tvd", "dt", "dt_nct", "gr", "sphi", "hp", "ob", "rhob_combined",
        "res_deep", "ppp"]


def load_well(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "")
    df = df.replace([-999.25, -999.0, -999], np.nan)
    name = os.path.basename(path)[:-4]
    if name in MURREE_CUTS:
        lo, hi = MURREE_CUTS[name]
        df = df[(df["depth"] >= lo) & (df["depth"] <= hi)]
    df = df[KEEP].dropna()
    df = df[(df.ppp > 100) & (df.ppp < 30000) & (df.hp > 100) & (df.ob > df.hp)
            & (df.tvd > 0) & (df.dt > 0) & (df.dt_nct > 0) & (df.res_deep > 0)]
    df = df.rename(columns={"rhob_combined": "rhob"})
    df["log_res"] = np.log10(df.pop("res_deep"))
    n_raw = len(df)

    # Block-average onto a 0.5 m TVD grid so that finely sampled wells
    # (PINDORI-1/2 are logged ~3x denser) do not dominate training.
    df["bin"] = np.floor(df.tvd / BIN_M).astype(int)
    df = df.groupby("bin", as_index=False).mean(numeric_only=True).drop(columns="bin")
    df["well"] = name
    df["n_raw"] = n_raw
    return df


def add_physics(df: pd.DataFrame) -> pd.DataFrame:
    tvd_ft = df.tvd * 3.28084
    df["eaton_ratio"] = (df.dt / df.dt_nct) ** 3
    df["hp_gradient"] = df.hp / tvd_ft
    df["ob_gradient"] = df.ob / tvd_ft
    ratio = df.ppp / df.hp
    df["regime"] = pd.cut(ratio, [0, 0.9, 1.1, 1.5, np.inf],
                          labels=["under", "normal", "over", "severe"]).astype(str)
    return df


def spatial_clusters(coords: pd.DataFrame, km: float) -> dict:
    """Single-linkage groups: wells closer than `km` share a group."""
    names = list(coords.index)
    parent = {n: n for n in names}

    def find(a):
        while parent[a] != a:
            a = parent[a]
        return a

    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = haversine_km(coords.lat[a], coords.lon[a], coords.lat[b], coords.lon[b])
            if d < km:
                parent[find(a)] = find(b)
    roots = sorted({find(n) for n in names})
    return {n: roots.index(find(n)) for n in names}


def main():
    ensure_dirs()
    files = sorted(glob.glob(str(RAW_DIR / "*.csv")))
    wells = [add_physics(load_well(f)) for f in files]
    data = pd.concat(wells, ignore_index=True)

    xy = pd.read_excel(RAW_DIR / "Lat Longs Potwar.xlsx")
    xy["well"] = xy["Well Name"].map(COORD_NAME)
    xy = xy.dropna(subset=["well"]).set_index("well")
    xy = xy.rename(columns={"Latitude": "lat", "Longitude": "lon"})[["lat", "lon"]]
    missing = set(data.well) - set(xy.index)
    assert not missing, f"no coordinates for {missing}"

    groups = spatial_clusters(xy.loc[sorted(data.well.unique())], km=5.0)
    data = data.join(xy, on="well")
    data["group"] = data.well.map(groups)
    data["blind"] = data.well.isin(BLIND_WELLS)
    data.to_csv(WELLS_CSV, index=False)

    summ = data.groupby("well").agg(
        n_raw=("n_raw", "first"), n=("ppp", "size"), group=("group", "first"),
        tvd_min=("tvd", "min"), tvd_max=("tvd", "max"),
        pp_mean=("ppp", "mean"), pp_std=("ppp", "std"),
        lat=("lat", "first"), lon=("lon", "first"), blind=("blind", "first"))
    regime = pd.crosstab(data.well, data.regime, normalize="index").mul(100).round(1)
    summ = summ.join(regime)
    summ.to_csv(RESULTS_DIR / "well_summary.csv")
    print(summ.round(1).to_string())
    print(f"\n{data.well.nunique()} wells, {len(data)} samples on {BIN_M} m grid "
          f"({int(summ.n_raw.sum())} before binning), {data.group.nunique()} spatial groups")


if __name__ == "__main__":
    main()
