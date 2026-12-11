"""Turn saved predictions into the paper's tables.

Every number in the paper should come from a file this script writes.
"""
from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd
from scipy import stats

from common import RESULTS_DIR, TARGET, WELLS_CSV

MODELS = ["mean", "eaton", "eaton_g", "ridge", "rf", "xgb", "xgbwin", "mlp", "cnn", "avg", "mlp_raw", "cnn_raw", "avg_raw"]
BOUNDED = ["ridge", "rf", "xgb", "xgbwin", "mlp", "cnn"]
ML = ["rf", "xgb", "mlp", "cnn"]
PROTOCOLS = ["random", "logo", "lowo", "blind"]


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - np.mean(y)) ** 2)


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def load():
    """Merge tree and nn predictions. Learned models' outputs are clipped to
    [0, overburden]: pore pressure cannot exceed overburden stress. This bound
    was added after we saw the unbounded CNN produce values above overburden on
    one well; it uses no label information. Unbounded scores are kept as *_raw."""
    ob = pd.read_csv(WELLS_CSV, usecols=["well", "tvd", "ob"])
    frames = []
    for f in sorted(glob.glob(str(RESULTS_DIR / "preds_*_tree_s*.csv.gz"))):
        t = pd.read_csv(f)
        n = pd.read_csv(f.replace("_tree_", "_nn_"))
        assert (t.well.values == n.well.values).all() and np.allclose(t.tvd, n.tvd)
        t[["mlp", "cnn"]] = n[["mlp", "cnn"]].values
        if "eaton_g" not in t:          # only run for the no-interpretation feature set
            t["eaton_g"] = np.nan
        wf = f.replace("_tree_", "_treewin_")   # XGBoost on the 16 m window (optional)
        if glob.glob(wf):
            w = pd.read_csv(wf)
            assert (w.well.values == t.well.values).all()
            t["xgbwin"] = w.xgbwin.values
        else:
            t["xgbwin"] = np.nan
        k = len(t)
        t = t.merge(ob, on=["well", "tvd"], how="left", validate="one_to_one")
        assert len(t) == k and t.ob.notna().all()
        t["mlp_raw"], t["cnn_raw"] = t.mlp, t.cnn
        t["avg_raw"] = t[ML].mean(axis=1)
        for m in BOUNDED:
            t[m] = t[m].clip(lower=0, upper=t.ob)
        t["avg"] = t[ML].mean(axis=1)
        t["n_above_ob_cnn"] = (t.cnn_raw > t.ob).astype(int)
        t["n_above_ob_mlp"] = (t.mlp_raw > t.ob).astype(int)
        frames.append(t)
    return pd.concat(frames, ignore_index=True)


def seed_mean(d):
    """Average predictions over seeds -> one prediction per sample."""
    keys = ["protocol", "features", "well", "tvd"]
    return d.groupby(keys, as_index=False).agg(
        {**{m: "mean" for m in MODELS}, TARGET: "first", "regime": "first",
         "group": "first", "blind": "first", "fold": "first"})


def holm(p):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def paired(lw, a_key, b_key, label, family):
    diff = (lw.loc[a_key[0], a_key[1]] - lw.loc[b_key[0], b_key[1]]).values
    return (family, label, float(np.mean(diff)), *bootstrap_ci(diff),
            float(stats.wilcoxon(diff).pvalue), int((diff < 0).sum()), len(diff))


def extra_tests(t):
    """Comparisons asked for in review: uncapped models vs Eaton (E), whether the CNN's
    advantage comes from the window or the architecture (F), and depth-only ablations (G)."""
    out = []
    have = lambda f, m: f in t.index.get_level_values(0) and m in t.columns and t.loc[f, m].notna().all()
    for m in ["mlp_raw", "cnn_raw", "avg_raw"]:
        if have("all", m):
            out.append(paired(t, ("all", m), ("all", "eaton"), f"{m} - eaton", "E: uncapped vs Eaton"))
    if have("all", "xgbwin"):
        out.append(paired(t, ("all", "xgbwin"), ("all", "eaton"), "xgbwin - eaton", "F: window"))
        out.append(paired(t, ("all", "xgbwin"), ("all", "xgb"), "xgbwin - xgb", "F: window"))
        out.append(paired(t, ("all", "xgbwin"), ("all", "cnn"), "xgbwin - cnn", "F: window"))
    for f in ["depth", "depthstress"]:
        for m in ["rf", "xgb", "mlp", "cnn", "avg"]:
            if have(f, m) and have("all", m):
                out.append(paired(t, ("all", m), (f, m), f"{m}: all - {f}", f"G: all - {f}"))
    return out


def bootstrap_ci(x, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    b = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    d = load()
    out = {}

    # --- Table A: pooled scores by protocol (mean +- sd over seeds)
    rows = []
    for (p, f, s), g in d.groupby(["protocol", "features", "seed"]):
        for m in MODELS:
            if g[m].notna().all():
                rows.append((p, f, s, m, r2(g[TARGET], g[m]), rmse(g[TARGET], g[m])))
    pooled = pd.DataFrame(rows, columns=["protocol", "features", "seed", "model", "r2", "rmse"])
    tab_a = pooled.groupby(["features", "protocol", "model"]).agg(
        r2=("r2", "mean"), r2_sd=("r2", "std"), rmse=("rmse", "mean"), rmse_sd=("rmse", "std"))
    tab_a.round(4).to_csv(RESULTS_DIR / "table_pooled.csv")

    # --- per-well scores on seed-averaged predictions
    dm = seed_mean(d)
    pw = []
    for (p, f, w), g in dm.groupby(["protocol", "features", "well"]):
        for m in MODELS:
            if g[m].isna().any():
                continue
            pw.append((p, f, w, m, r2(g[TARGET], g[m]), rmse(g[TARGET], g[m]),
                       float(np.mean(np.abs(g[TARGET] - g[m]))), len(g)))
    pw = pd.DataFrame(pw, columns=["protocol", "features", "well", "model", "r2", "rmse", "mae", "n"])
    pw.round(4).to_csv(RESULTS_DIR / "table_per_well.csv", index=False)

    summ = pw.groupby(["features", "protocol", "model"]).agg(
        r2_mean=("r2", "mean"), r2_median=("r2", "median"), rmse_mean=("rmse", "mean"),
        n_wells=("well", "nunique"), wells_r2_below_0=("r2", lambda x: int((x < 0).sum())))
    summ.round(4).to_csv(RESULTS_DIR / "table_per_well_summary.csv")

    # --- paired tests over wells (LOWO). Each family gets its own Holm correction.
    tests = []
    lw = pw[pw.protocol == "lowo"].pivot_table(index=["features", "well"], columns="model", values="rmse")
    learned = ["ridge", "rf", "xgb", "mlp", "cnn", "avg"]
    for m in learned:   # primary: learned model vs Eaton (interpreter's trend), physics features
        tests.append(paired(lw, ("all", m), ("all", "eaton"), f"{m} - eaton", "A: vs Eaton"))
    for m in learned:   # physics features vs raw features
        tests.append(paired(lw, ("all", m), ("raw", m), m, "B: physics - raw"))
    if "nointerp" in lw.index.get_level_values(0):
        for m in learned:   # without DT_NCT, against Eaton with a trend fitted on training wells
            tests.append(paired(lw, ("nointerp", m), ("nointerp", "eaton_g"), f"{m} - eaton_g",
                                "C: no-interp vs Eaton (global trend)"))
        for m in learned:   # how much the interpreter's trend line is worth to each model
            tests.append(paired(lw, ("all", m), ("nointerp", m), m, "D: all - no-interp"))
    tests += extra_tests(lw)
    tests = pd.DataFrame(tests, columns=["family", "comparison", "mean_rmse_diff", "ci_lo", "ci_hi",
                                         "wilcoxon_p", "wells_improved", "n_wells"])
    tests["holm_p"] = tests.groupby("family").wilcoxon_p.transform(holm)
    tests.round(4).to_csv(RESULTS_DIR / "table_paired_tests.csv", index=False)

    # --- same tests with spatial groups as the unit: per-well RMSE averaged within each
    # of the 10 groups, so wells less than 5 km apart are not counted as independent.
    grp = pw[pw.protocol == "lowo"].merge(
        pd.read_csv(WELLS_CSV, usecols=["well", "group"]).drop_duplicates(), on="well")
    lg = grp.groupby(["features", "group", "model"]).rmse.mean().unstack("model")
    gt = []
    for m in learned:
        gt.append(paired(lg, ("all", m), ("all", "eaton"), f"{m} - eaton", "A: vs Eaton"))
    for m in learned:
        gt.append(paired(lg, ("all", m), ("raw", m), m, "B: physics - raw"))
    if "nointerp" in lg.index.get_level_values(0):
        for m in learned:
            gt.append(paired(lg, ("nointerp", m), ("nointerp", "eaton_g"), f"{m} - eaton_g",
                             "C: no-interp vs Eaton (global trend)"))
        for m in learned:
            gt.append(paired(lg, ("all", m), ("nointerp", m), m, "D: all - no-interp"))
    gt += extra_tests(lg)
    gt = pd.DataFrame(gt, columns=tests.columns[:-1])
    gt["holm_p"] = gt.groupby("family").wilcoxon_p.transform(holm)
    gt.round(4).to_csv(RESULTS_DIR / "table_paired_tests_groups.csv", index=False)
    print("Group-level tests:\n", gt.round(3).to_string(index=False))

    # --- sensitivity of the CNN / ensemble to where the upper bound is placed (LOWO, all)
    sens = []
    h = d[(d.protocol == "lowo") & (d.features == "all")].copy()
    for c in [None, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2]:
        cap = np.inf if c is None else c * h.ob
        h["cnn_c"] = h.cnn_raw.clip(lower=0, upper=cap)
        h["mlp_c"] = h.mlp_raw.clip(lower=0, upper=cap)
        h["avg_c"] = h[["rf", "xgb", "mlp_c", "cnn_c"]].mean(axis=1)
        for m in ["cnn_c", "avg_c"]:
            pooled_r2 = np.mean([r2(g[TARGET], g[m]) for _, g in h.groupby("seed")])
            sm = h.groupby(["well", "tvd"]).agg(y=(TARGET, "first"), p=(m, "mean")).reset_index()
            per = sm.groupby("well").apply(lambda q: r2(q.y, q.p), include_groups=False)
            sens.append(("none" if c is None else c, m[:-2], pooled_r2, float(per.median()),
                         float(per.min())))
    sens = pd.DataFrame(sens, columns=["cap_x_ob", "model", "pooled_r2", "median_well_r2", "worst_well_r2"])
    sens.round(4).to_csv(RESULTS_DIR / "table_bound_sensitivity.csv", index=False)
    print("Bound sensitivity:\n", sens.round(3).to_string(index=False))

    w = pd.read_csv(WELLS_CSV, usecols=["well", "ppp", "ob"])
    out["labels_above_ob"] = int((w.ppp > w.ob).sum())
    out["labels_above_ob_max_ratio"] = float((w.ppp / w.ob).max())
    out["labels_above_ob_wells"] = sorted(w[w.ppp > w.ob].well.unique().tolist())

    # --- error by depth band and by pressure regime (LOWO, all features)
    g = dm[(dm.protocol == "lowo") & (dm.features == "all")].copy()
    g["depth_band"] = pd.cut(g.tvd, [0, 1500, 2500, 5000], labels=["<1500 m", "1500-2500 m", ">2500 m"])
    band = []
    for col in ["depth_band", "regime"]:
        for k, h in g.groupby(col, observed=True):
            band.append((col, str(k), len(h), *[rmse(h[TARGET], h[m]) for m in MODELS]))
    band = pd.DataFrame(band, columns=["by", "level", "n", *MODELS])
    band.round(1).to_csv(RESULTS_DIR / "table_by_depth_regime.csv", index=False)

    # --- inflation: random split vs spatial protocols
    infl = tab_a.loc["all"]["r2"].unstack("protocol")[PROTOCOLS]
    infl.round(4).to_csv(RESULTS_DIR / "table_protocol_gap.csv")

    act = d.groupby(["protocol", "features"])[["n_above_ob_cnn", "n_above_ob_mlp"]].mean().mul(100)
    act.round(3).to_csv(RESULTS_DIR / "table_bound_active_pct.csv")
    print("Percent of predictions above overburden before clipping:\n", act.round(3))
    out["n_samples"] = int(dm[(dm.protocol == "lowo") & (dm.features == "all")].shape[0])
    out["seeds"] = sorted(d.seed.unique().tolist())
    (RESULTS_DIR / "metrics_meta.json").write_text(json.dumps(out, indent=2))

    pd.set_option("display.width", 200)
    print("Pooled R2 by protocol (all features):\n", infl.round(3))
    print("\nPer-well summary (all features):\n",
          summ.loc["all"].round(3).to_string())
    print("\nPaired tests:\n", tests.round(4).to_string())
    print("\nRMSE by depth band / regime (LOWO):\n", band.round(0).to_string())


if __name__ == "__main__":
    main()
