"""Figures for the paper, drawn only from files in results/."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIG_DIR, RESULTS_DIR, TARGET, WELLS_CSV

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8,
                     "axes.labelsize": 8, "legend.fontsize": 7, "figure.dpi": 200,
                     "savefig.bbox": "tight", "axes.spines.top": False,
                     "axes.spines.right": False})
COL = {"eaton": "#7f7f7f", "ridge": "#bcbd22", "rf": "#2ca02c", "xgb": "#1f77b4",
       "mlp": "#ff7f0e", "cnn": "#d62728", "avg": "#9467bd", "mean": "#c7c7c7"}
NAME = {"mean": "Mean", "eaton": "Eaton (fitted n)", "ridge": "Ridge", "rf": "RF",
        "xgb": "XGBoost", "mlp": "MLP", "cnn": "Depth-window CNN", "avg": "Average (4 ML)"}
W1, W2 = 3.4, 7.0   # IEEE column / page width in inches


def save(fig, name):
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / "png" / f"{name}.png", dpi=300)
    plt.close(fig)


def fig_map():
    df = pd.read_csv(WELLS_CSV).groupby("well")[["lat", "lon", "group", "blind"]].first()
    df["field"] = [w.replace("-", " ").split()[0].title() for w in df.index]
    df.loc[df.field == "Missa", "field"] = "Missa Keswal"
    fig, ax = plt.subplots(figsize=(W1, 1.95))
    cmap = plt.get_cmap("tab10")
    for w, r in df.iterrows():
        ax.scatter(r.lon, r.lat, s=55 if r.blind else 16, marker="*" if r.blind else "o",
                   color=cmap(int(r.group) % 10), edgecolor="k", linewidth=0.3, zorder=3)
    for g, d in df.groupby("group"):
        fields = " / ".join(dict.fromkeys(d.field))
        ax.annotate(f"{fields} ({len(d)})", (d.lon.mean(), d.lat.max()), fontsize=5.5,
                    xytext=(0, 4), textcoords="offset points", ha="center")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_xlim(df.lon.min() - 0.08, df.lon.max() + 0.08)
    ax.set_ylim(df.lat.min() - 0.03, df.lat.max() + 0.05)
    ax.set_aspect(1 / np.cos(np.radians(33.1)))
    save(fig, "fig_map")


def fig_protocol_gap():
    t = pd.read_csv(RESULTS_DIR / "table_pooled.csv")
    t = t[t.features == "all"]
    models = ["eaton", "ridge", "rf", "xgb", "mlp", "cnn", "avg"]
    prots = [("random", "Random 5-fold"), ("logo", "Leave-group-out"),
             ("lowo", "LOWO"), ("blind", "Fixed holdout")]
    fig, ax = plt.subplots(figsize=(W1, 2.0))
    x = np.arange(len(models))
    for i, (p, lab) in enumerate(prots):
        s = t[t.protocol == p].set_index("model").loc[models]
        ax.bar(x + (i - 1.5) * 0.2, s.r2, 0.2, yerr=s.r2_sd.fillna(0),
               label=lab, error_kw={"lw": 0.5})
    ax.set_xticks(x, [NAME[m].replace(" (fitted n)", "").replace("Depth-window ", "")
                      .replace(" (4 ML)", "") for m in models], rotation=30, ha="right")
    ax.set_ylabel("Pooled $R^2$")
    ax.set_ylim(0.7, 1.0)
    ax.legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              fontsize=6, handlelength=1, columnspacing=0.8)
    save(fig, "fig_protocol_gap")


def fig_per_well():
    pw = pd.read_csv(RESULTS_DIR / "table_per_well.csv")
    pw = pw[(pw.protocol == "lowo") & (pw.features == "all")]
    models = ["eaton", "rf", "xgb", "mlp", "cnn", "avg"]
    order = pw[pw.model == "avg"].sort_values("r2").well.tolist()
    fig, ax = plt.subplots(figsize=(W1, 3.0))
    for j, m in enumerate(models):
        s = pw[pw.model == m].set_index("well").loc[order]
        ax.scatter(s.r2.clip(lower=-1.5), np.arange(len(order)) + (j - 2.5) * 0.1, s=8,
                   color=COL[m], label=NAME[m], zorder=3)
    ax.set_yticks(np.arange(len(order)), [w.title() for w in order], fontsize=5.5)
    ax.axvline(0, color="k", lw=0.4)
    ax.set_xlabel("Per-well $R^2$ under LOWO (clipped at −1.5)")
    ax.legend(frameon=False, fontsize=5.5, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3)
    save(fig, "fig_per_well")


def fig_shap():
    imp = pd.read_csv(RESULTS_DIR / "shap_fold_importance.csv", index_col=0)
    grp = pd.read_csv(RESULTS_DIR / "shap_group_importance.csv", index_col=0)
    pw = pd.read_csv(RESULTS_DIR / "table_per_well.csv")
    r2 = pw[(pw.protocol == "lowo") & (pw.features == "all") & (pw.model == "xgb")].set_index("well").r2
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.15))
    order = imp.mean().sort_values().index
    axs[0].boxplot([imp[c] for c in order], orientation="horizontal", widths=0.6,
                   flierprops={"markersize": 2})
    axs[0].set_yticks(range(1, len(order) + 1), order)
    axs[0].set_xlabel("Mean |SHAP| on held-out well (psi), 21 LOWO folds")
    share = grp.div(grp.sum(axis=1), axis=0)
    share.columns = [c.split(" (")[0] for c in share.columns]
    rows = r2.sort_values().index
    left = np.zeros(len(rows))
    for c, col in zip(share.columns, ["#1f77b4", "#7f7f7f", "#2ca02c"]):
        v = share.loc[rows, c].to_numpy()
        axs[1].barh(np.arange(len(rows)), v, left=left, color=col, label=c, height=0.75)
        left += v
    axs[1].set_yticks(np.arange(len(rows)),
                      [f"{w.title()} ({r2[w]:.2f})" for w in rows], fontsize=5.5)
    axs[1].set_xlabel("Share of mean |SHAP| by input group")
    axs[1].set_xlim(0, 1)
    axs[1].legend(frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save(fig, "fig_shap")


def fig_spatial():
    sp = pd.read_csv(RESULTS_DIR / "spatial_per_well.csv", index_col=0)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.2), sharey=True)
    for ax, x, lab in [(axs[0], "nearest_km", "Distance to nearest other well (km)"),
                       (axs[1], "js_shift", "Input distribution shift (mean JS divergence)")]:
        ax.scatter(sp[x], sp.r2_avg.clip(lower=-1.5), s=12, color=COL["avg"])
        ax.set_xlabel(lab)
    axs[0].set_ylabel("Ensemble per-well $R^2$ (LOWO)")
    save(fig, "fig_spatial")


def fig_profiles():
    d = pd.read_csv(RESULTS_DIR / "table_per_well.csv")
    d = d[(d.protocol == "lowo") & (d.features == "all") & (d.model == "avg")].sort_values("r2")
    wells = [d.well.iloc[-1], d.well.iloc[len(d) // 2], d.well.iloc[0]]
    t = pd.read_csv(RESULTS_DIR / "preds_lowo_all_tree_s0.csv.gz")
    n = pd.read_csv(RESULTS_DIR / "preds_lowo_all_nn_s0.csv.gz")
    t[["mlp", "cnn"]] = n[["mlp", "cnn"]].values
    ob = pd.read_csv(WELLS_CSV, usecols=["well", "tvd", "ob"])
    t = t.merge(ob, on=["well", "tvd"], how="left")
    for m in ["xgb", "cnn"]:
        t[m] = t[m].clip(lower=0, upper=t.ob)   # same bound as 03_metrics.py
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.05))
    for ax, w in zip(axs, wells):
        g = t[t.well == w]
        ax.plot(g[TARGET], g.tvd, color="k", lw=0.8, label="Interpreted label")
        ax.plot(g.eaton, g.tvd, color=COL["eaton"], lw=0.6, label=NAME["eaton"])
        ax.plot(g.xgb, g.tvd, color=COL["xgb"], lw=0.6, label="XGBoost")
        ax.plot(g.cnn, g.tvd, color=COL["cnn"], lw=0.6, label="Depth-window CNN")
        ax.invert_yaxis()
        ax.set_title(w.title())
        ax.set_xlabel("Pore pressure (psi)")
    axs[0].set_ylabel("TVD (m)")
    axs[0].legend(frameon=False, fontsize=5.5)
    save(fig, "fig_profiles")


def fig_shap_col():
    """XGBoost and random forest SHAP, stacked, one column wide."""
    fig, axs = plt.subplots(2, 1, figsize=(W1, 3.6), sharex=True)
    for ax, (suf, title) in zip(axs, [("", "XGBoost"), ("_rf", "Random forest")]):
        imp = pd.read_csv(RESULTS_DIR / f"shap_fold_importance{suf}.csv", index_col=0)
        order = pd.read_csv(RESULTS_DIR / "shap_fold_importance.csv", index_col=0).mean().sort_values().index
        ax.boxplot([imp[c] for c in order], orientation="horizontal", widths=0.6,
                   flierprops={"markersize": 2})
        ax.set_yticks(range(1, len(order) + 1), order, fontsize=6)
        ax.set_title(title, fontsize=7, loc="left")
    axs[1].set_xlabel("Mean |SHAP| on held-out well (psi), 21 LOWO folds")
    fig.tight_layout()
    save(fig, "fig_shap_col")


def fig_profiles_col():
    d = pd.read_csv(RESULTS_DIR / "table_per_well.csv")
    d = d[(d.protocol == "lowo") & (d.features == "all") & (d.model == "avg")].sort_values("r2")
    wells = [d.well.iloc[-1], d.well.iloc[len(d) // 2], d.well.iloc[0]]
    t = pd.read_csv(RESULTS_DIR / "preds_lowo_all_tree_s0.csv.gz")
    n = pd.read_csv(RESULTS_DIR / "preds_lowo_all_nn_s0.csv.gz")
    t[["mlp", "cnn"]] = n[["mlp", "cnn"]].values
    ob = pd.read_csv(WELLS_CSV, usecols=["well", "tvd", "ob"])
    t = t.merge(ob, on=["well", "tvd"], how="left")
    for m in ["xgb", "cnn"]:
        t[m] = t[m].clip(lower=0, upper=t.ob)
    fig, axs = plt.subplots(1, 3, figsize=(W1, 2.9))
    for ax, w in zip(axs, wells):
        g = t[t.well == w]
        ax.plot(g[TARGET], g.tvd, color="k", lw=0.7, label="Label")
        ax.plot(g.eaton, g.tvd, color=COL["eaton"], lw=0.5, label="Eaton")
        ax.plot(g.xgb, g.tvd, color=COL["xgb"], lw=0.5, label="XGBoost")
        ax.plot(g.cnn, g.tvd, color=COL["cnn"], lw=0.5, label="CNN")
        ax.invert_yaxis()
        ax.set_title(w.title(), fontsize=6.5)
        ax.tick_params(labelsize=5.5)
        ax.set_xlabel("psi", fontsize=6)
    axs[0].set_ylabel("TVD (m)", fontsize=6.5)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
               fontsize=6, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig_profiles_col")


if __name__ == "__main__":
    (FIG_DIR / "png").mkdir(parents=True, exist_ok=True)
    for f in (fig_map, fig_protocol_gap, fig_per_well, fig_shap, fig_spatial, fig_profiles, fig_shap_col, fig_profiles_col):
        try:
            f()
            print("ok", f.__name__)
        except FileNotFoundError as e:
            print("skip", f.__name__, e)
