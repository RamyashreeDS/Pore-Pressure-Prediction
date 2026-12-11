"""Train and score every model under every evaluation protocol.

Protocols
  random  5-fold split over depth samples (the usual, leaky setup)
  lowo    leave-one-well-out over all 21 wells
  logo    leave-one-spatial-group-out (wells < 5 km apart held out together)
  blind   train on 17 development wells, test once on the 4 blind wells

Nothing that is fitted (scalers, Eaton exponent, early stopping) ever sees the
held-out wells. For the spatial protocols, early stopping uses whole training
wells held back as a validation set.

Tree models and torch models run in separate processes (--group tree|nn)
because xgboost and torch clash over OpenMP on macOS.

Writes results/preds_<protocol>_<featureset>_<group>_s<seed>.csv.gz
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from common import (ALL_FEATURES, DEPTH_FEATURES, DEPTHSTRESS_FEATURES, NOINTERP_FEATURES,
                    RAW_FEATURES, RESULTS_DIR, TARGET, WELLS_CSV, ensure_dirs)

WINDOW = 32          # samples (16 m on the 0.5 m grid)
VAL_FRAC = 0.15


def window_index(df: pd.DataFrame, w: int) -> np.ndarray:
    """For each row, the row indices of a depth window inside the same well."""
    out = np.empty((len(df), w), dtype=np.int64)
    half = w // 2
    for _, idx in df.groupby("well", sort=False).indices.items():
        idx = np.sort(idx)
        n = len(idx)
        pos = np.arange(n)[:, None] + np.arange(-half, w - half)[None, :]
        out[idx] = idx[np.clip(pos, 0, n - 1)]
    return out


def folds(df: pd.DataFrame, protocol: str, seed: int):
    if protocol == "random":
        kf = KFold(5, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(kf.split(df)):
            yield f"r{k}", tr, te
    elif protocol == "lowo":
        for w in sorted(df.well.unique()):
            yield w, np.where(df.well != w)[0], np.where(df.well == w)[0]
    elif protocol == "logo":
        for g in sorted(df.group.unique()):
            yield f"g{g}", np.where(df.group != g)[0], np.where(df.group == g)[0]
    elif protocol == "blind":
        yield "blind", np.where(~df.blind)[0], np.where(df.blind)[0]


def split_val(df, tr, protocol, rng):
    """Hold back part of the training data for early stopping."""
    if protocol == "random":
        m = rng.random(len(tr)) < VAL_FRAC
        return tr[~m], tr[m]
    wells = np.array(sorted(df.well.iloc[tr].unique()))
    n_val = max(2, int(round(VAL_FRAC * len(wells))))
    val_wells = rng.choice(wells, n_val, replace=False)
    m = df.well.iloc[tr].isin(val_wells).to_numpy()
    return tr[~m], tr[m]


# treewin: XGBoost given the same 16 m window as the CNN (window flattened into features)
GROUPS = {"tree": ["mean", "eaton", "ridge", "rf", "xgb"], "nn": ["mlp", "cnn"], "treewin": ["xgbwin"]}


def run(protocol, fset, group, seed):
    models = list(GROUPS[group])
    if group in ("tree", "treewin"):
        from models_tree import (EatonGlobalTrendModel, EatonModel, MeanModel, RFModel,
                                 RidgeModel, XGBModel)
        if fset == "nointerp":
            models.append("eaton_g")
    else:
        from models_nn import TorchModel
    df = pd.read_csv(WELLS_CSV).sort_values(["well", "tvd"]).reset_index(drop=True)
    feats = {"all": ALL_FEATURES, "raw": RAW_FEATURES, "nointerp": NOINTERP_FEATURES,
             "depth": DEPTH_FEATURES, "depthstress": DEPTHSTRESS_FEATURES}[fset]
    X = df[feats].to_numpy(np.float32)
    y = df[TARGET].to_numpy(np.float32)
    win = window_index(df, WINDOW) if ("cnn" in models or "xgbwin" in models) else None
    Xw = X[win].reshape(len(df), -1) if "xgbwin" in models else None
    rng = np.random.default_rng(seed)

    pred = {m: np.full(len(df), np.nan) for m in models}
    fold_of = np.empty(len(df), dtype=object)
    log = []
    for name, tr, te in folds(df, protocol, seed):
        t0 = time.time()
        fit_idx, val_idx = split_val(df, tr, protocol, rng)
        fold_of[te] = name
        for m in models:
            if m == "mean":
                p = MeanModel().fit(X[tr], y[tr]).predict(X[te])
            elif m == "eaton":
                p = EatonModel().fit(df.iloc[tr], y[tr]).predict(df.iloc[te])
            elif m == "eaton_g":
                p = EatonGlobalTrendModel().fit(df.iloc[tr], y[tr]).predict(df.iloc[te])
            elif m == "ridge":
                p = RidgeModel().fit(X[tr], y[tr]).predict(X[te])
            elif m == "rf":
                p = RFModel(seed).fit(X[tr], y[tr]).predict(X[te])
            elif m == "xgb":
                p = XGBModel(seed).fit(X[fit_idx], y[fit_idx], X[val_idx], y[val_idx]).predict(X[te])
            elif m == "xgbwin":
                p = XGBModel(seed).fit(Xw[fit_idx], y[fit_idx], Xw[val_idx], y[val_idx]).predict(Xw[te])
            elif m == "mlp":
                p = TorchModel("mlp", seed).fit(X[fit_idx], y[fit_idx], X[val_idx], y[val_idx]).predict(X[te])
            elif m == "cnn":
                p = TorchModel("cnn", seed).fit(X[win[fit_idx]], y[fit_idx],
                                                X[win[val_idx]], y[val_idx]).predict(X[win[te]])
            pred[m][te] = p
        log.append((name, len(tr), len(te), round(time.time() - t0, 1)))
        print(f"  [{protocol}/{fset}/{group}/s{seed}] {name:<18} train={len(tr):6d} test={len(te):6d} "
              f"{time.time() - t0:5.1f}s", flush=True)

    out = df[["well", "group", "tvd", "regime", "blind", TARGET]].copy()
    out["fold"] = fold_of
    for m in models:
        out[m] = pred[m]
    out["protocol"], out["features"], out["seed"] = protocol, fset, seed
    tested = out["fold"].notna()
    out[tested].to_csv(RESULTS_DIR / f"preds_{protocol}_{fset}_{group}_s{seed}.csv.gz", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocols", default="random,lowo,logo,blind")
    ap.add_argument("--features", default="all,raw")
    ap.add_argument("--group", default="tree", choices=list(GROUPS))
    ap.add_argument("--seeds", default="0")
    a = ap.parse_args()
    ensure_dirs()
    for seed in map(int, a.seeds.split(",")):
        for fset in a.features.split(","):
            for p in a.protocols.split(","):
                run(p, fset, a.group, seed)


if __name__ == "__main__":
    main()
