"""SHAP explanations for XGBoost under leave-one-well-out.

For each of the 21 folds the model is refitted exactly as in 02_run_cv.py
(seed 0, same validation wells), its held-out predictions are checked against
the saved ones, and SHAP values are computed on the held-out well only.

Outputs
  results/shap_fold_importance.csv   mean |SHAP| per feature per fold
  results/shap_group_importance.csv  same, with correlated features grouped
  results/shap_rank_stability.json   Kendall tau of feature rankings across folds
  results/shap_samples.csv.gz        per-sample SHAP values (subsample) for plots
"""
from __future__ import annotations

import importlib.util
import itertools
import json

import numpy as np
import pandas as pd
import shap
from scipy import stats

from common import ALL_FEATURES, RESULTS_DIR, ROOT, TARGET, WELLS_CSV
from models_tree import RFModel, XGBModel

spec = importlib.util.spec_from_file_location("runcv", ROOT / "scripts" / "02_run_cv.py")
runcv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runcv)

GROUPS = {
    "compaction (dt, dt_nct, sphi, eaton_ratio)": ["dt", "dt_nct", "sphi", "eaton_ratio"],
    "depth & stress (tvd, hp, ob, gradients)": ["tvd", "hp", "ob", "hp_gradient", "ob_gradient"],
    "lithology (gr, rhob, log_res)": ["gr", "rhob", "log_res"],
}
MAX_PER_WELL = {"xgb": 1500, "rf": 500}   # RF TreeSHAP is slower (deeper trees)


def main(model="xgb", seed=0):
    suffix = "" if model == "xgb" else f"_{model}"
    df = pd.read_csv(WELLS_CSV).sort_values(["well", "tvd"]).reset_index(drop=True)
    X = df[ALL_FEATURES].to_numpy(np.float32)
    y = df[TARGET].to_numpy(np.float32)
    saved = pd.read_csv(RESULTS_DIR / f"preds_lowo_all_tree_s{seed}.csv.gz")
    rng = np.random.default_rng(seed)
    pick = np.random.default_rng(123)

    imp, gimp, samples, checks = [], [], [], []
    for name, tr, te in runcv.folds(df, "lowo", seed):
        fit_idx, val_idx = runcv.split_val(df, tr, "lowo", rng)
        if model == "xgb":
            m = XGBModel(seed).fit(X[fit_idx], y[fit_idx], X[val_idx], y[val_idx])
        else:
            m = RFModel(seed).fit(X[tr], y[tr])
        p = m.predict(X[te])
        ref = saved.loc[saved.well == name, model].to_numpy()
        checks.append(float(np.max(np.abs(p - ref))))

        cap = MAX_PER_WELL[model]
        sub = te if len(te) <= cap else np.sort(pick.choice(te, cap, replace=False))
        sv = shap.TreeExplainer(m.m).shap_values(X[sub], check_additivity=False)
        imp.append(pd.Series(np.abs(sv).mean(0), index=ALL_FEATURES, name=name))
        gsv = {g: sv[:, [ALL_FEATURES.index(f) for f in fs]].sum(1) for g, fs in GROUPS.items()}
        gimp.append(pd.Series({g: np.abs(v).mean() for g, v in gsv.items()}, name=name))

        s = pd.DataFrame(sv, columns=[f"shap_{f}" for f in ALL_FEATURES])
        s[ALL_FEATURES] = X[sub]
        s["well"], s["tvd"], s[TARGET], s["pred"] = name, df.tvd.values[sub], y[sub], m.predict(X[sub])
        samples.append(s)
        print(f"  {name:<18} max |pred - saved| = {checks[-1]:.3f} psi", flush=True)

    imp = pd.DataFrame(imp)
    gimp = pd.DataFrame(gimp)
    imp.round(2).to_csv(RESULTS_DIR / f"shap_fold_importance{suffix}.csv")
    gimp.round(2).to_csv(RESULTS_DIR / f"shap_group_importance{suffix}.csv")
    pd.concat(samples).to_csv(RESULTS_DIR / f"shap_samples{suffix}.csv.gz", index=False)

    ranks = imp.rank(axis=1, ascending=False)
    taus = [stats.kendalltau(ranks.loc[a], ranks.loc[b]).statistic
            for a, b in itertools.combinations(ranks.index, 2)]
    top = imp.idxmax(axis=1).value_counts().to_dict()
    res = {
        "kendall_tau_mean": float(np.mean(taus)), "kendall_tau_min": float(np.min(taus)),
        "kendall_tau_max": float(np.max(taus)), "n_pairs": len(taus),
        "top_feature_counts": {k: int(v) for k, v in top.items()},
        "mean_rank": ranks.mean().sort_values().round(2).to_dict(),
        "max_abs_pred_mismatch_psi": float(np.max(checks)),
    }
    (RESULTS_DIR / f"shap_rank_stability{suffix}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print("\nGroup share of mean |SHAP| per fold:\n",
          gimp.div(gimp.sum(1), axis=0).round(2).to_string())


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "xgb")
