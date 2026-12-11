"""Write LaTeX tables and a numbers file for the paper from results/.

The paper never types a result by hand: every number in the text is a macro
defined in paper/generated/numbers.tex, and every table is a generated file.
Re-running this script after new experiments updates the paper.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import RESULTS_DIR, ROOT

GEN = ROOT / "paper" / "generated"
NAME = {"mean": "Training mean", "eaton": "Eaton, fitted $n$", "ridge": "Ridge regression",
        "rf": "Random forest", "xgb": "XGBoost", "mlp": "MLP", "cnn": "Depth-window CNN",
        "avg": "Average of 4 ML models"}
PROT = {"random": "Random 5-fold", "logo": "Leave-group-out", "lowo": "LOWO", "blind": "Fixed holdout"}
macros: dict[str, str] = {}


def mac(name: str, value, fmt="{:.3f}"):
    macros[name] = fmt.format(value) if not isinstance(value, str) else value


def pfmt(p):
    """For tables (text mode)."""
    return r"$<$0.001" if p < 0.001 else f"{p:.3f}"


def prel(p):
    """For use inside math after the symbol, e.g. $p\\vseatonprelcnn$ -> p = 0.005 or p < 0.001."""
    return "<0.001" if p < 0.001 else f"={p:.3f}"


def f3(x):
    return "--" if pd.isna(x) else f"{x:.3f}".replace("-0.000", "0.000")


def table_protocols():
    t = pd.read_csv(RESULTS_DIR / "table_pooled.csv")
    s = pd.read_csv(RESULTS_DIR / "table_per_well_summary.csv")
    t, s = t[t.features == "all"], s[s.features == "all"]
    models = ["mean", "eaton", "ridge", "rf", "xgb", "mlp", "cnn", "avg"]
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & Random & \multicolumn{2}{c}{LOWO (21 wells)} & Group-out & \multicolumn{2}{c}{Holdout (4 wells)}\\",
             r"\cmidrule(lr){2-2}\cmidrule(lr){3-4}\cmidrule(lr){5-5}\cmidrule(lr){6-7}",
             r"Model & pooled $R^2$ & pooled $R^2$ & median well $R^2$ & pooled $R^2$ & pooled $R^2$ & RMSE (psi)\\",
             r"\midrule"]
    for m in models:
        g = lambda p, c: t[(t.protocol == p) & (t.model == m)][c].iloc[0]
        med = s[(s.protocol == "lowo") & (s.model == m)].r2_median.iloc[0]
        lines.append(f"{NAME[m]} & {f3(g('random','r2'))} & {f3(g('lowo','r2'))} & {f3(med)} & "
                     f"{f3(g('logo','r2'))} & {f3(g('blind','r2'))} & {g('blind','rmse'):.0f}\\\\")
        for p in PROT:
            mac(f"rtwo{p}{m}", g(p, "r2"))
            mac(f"rmse{p}{m}", g(p, "rmse"), "{:.0f}")
        for p in PROT:
            mac(f"med{p}{m}", s[(s.protocol == p) & (s.model == m)].r2_median.iloc[0])
        mac(f"negwells{m}", s[(s.protocol == "lowo") & (s.model == m)].wells_r2_below_0.iloc[0], "{:d}")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_protocols.tex").write_text("\n".join(lines) + "\n")


def table_per_well():
    pw = pd.read_csv(RESULTS_DIR / "table_per_well.csv")
    pw = pw[(pw.protocol == "lowo") & (pw.features == "all")]
    r2 = pw.pivot(index="well", columns="model", values="r2")
    rm = pw.pivot(index="well", columns="model", values="rmse")
    summ = pd.read_csv(RESULTS_DIR / "well_summary.csv", index_col=0)
    order = r2.sort_values("avg").index
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r"Well & Samples & Eaton & RF & XGB & MLP & CNN & Avg.\\", r"\midrule"]
    for w in order:
        cells = " & ".join(f"{r2.loc[w, m]:.2f}" if r2.loc[w, m] > -10 else r"$<\!-10$"
                           for m in ["eaton", "rf", "xgb", "mlp", "cnn", "avg"])
        star = r"$^\ast$" if summ.loc[w, "blind"] else ""
        lines.append(f"{w.title()}{star} & {int(summ.loc[w, 'n'])} & {cells}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_per_well.tex").write_text("\n".join(lines) + "\n")
    best = r2["avg"].idxmax()
    worst = r2["avg"].idxmin()
    mac("bestwell", best.title(), "{}")
    mac("bestwellrtwo", r2.loc[best, "avg"])
    mac("worstwell", worst.title(), "{}")
    mac("worstwellrtwo", r2.loc[worst, "avg"])
    mac("nwellsavgbelowhalf", int((r2["avg"] < 0.5).sum()), "{:d}")
    mac("nwellscnnbeatseaton", int((rm["cnn"] < rm["eaton"]).sum()), "{:d}")
    mac("nwellsxgbbeatseaton", int((rm["xgb"] < rm["eaton"]).sum()), "{:d}")
    mac("nwellsavgbeatseaton", int((rm["avg"] < rm["eaton"]).sum()), "{:d}")


def table_tests():
    t = pd.read_csv(RESULTS_DIR / "table_paired_tests.csv")
    short = {"ridge": "Ridge", "rf": "RF", "xgb": "XGBoost", "mlp": "MLP", "cnn": "CNN",
             "avg": "Average"}
    head = {"A": r"\emph{(A) Learned model vs.\ Eaton baseline}",
            "B": r"\emph{(B) Physics vs.\ raw feature set}",
            "C": r"\emph{(C) DT\textsubscript{NCT}-free inputs vs.\ Eaton with fitted trend}",
            "D": r"\emph{(D) With vs.\ without DT\textsubscript{NCT} inputs}"}
    prefix = {"A": "vseaton", "B": "ablation", "C": "nointvs", "D": "nctgain"}
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Model & $\Delta$RMSE & 95\% CI & $p$ & $p_\mathrm{Holm}$ & Better\\"]
    for fam, g in t.groupby(t.family.str[0], sort=True):
        if fam not in head:
            continue
        if fam != "B":   # family B (physics vs raw) is reported in the text only, to save space
            lines += [r"\midrule", rf"\multicolumn{{6}}{{l}}{{{head[fam]}}}\\"]
        for _, r in g.iterrows():
            m = r.comparison.split(" - ")[0]
            k = prefix[fam]
            mac(f"{k}{m}", r.mean_rmse_diff, "{:.0f}")
            mac(f"{k}abs{m}", abs(r.mean_rmse_diff), "{:.0f}")
            mac(f"{k}p{m}", pfmt(r.wilcoxon_p), "{}")
            mac(f"{k}prel{m}", prel(r.wilcoxon_p), "{}")
            mac(f"{k}holm{m}", pfmt(r.holm_p), "{}")
            mac(f"{k}holmrel{m}", prel(r.holm_p), "{}")
            mac(f"{k}wells{m}", int(r.wells_improved), "{:d}")
            mac(f"{k}lo{m}", r.ci_lo, "{:.0f}")
            mac(f"{k}hi{m}", r.ci_hi, "{:.0f}")
            if fam == "B":
                continue
            lines.append(f"{short[m]} & {r.mean_rmse_diff:.0f} & [{r.ci_lo:.0f}, {r.ci_hi:.0f}] & "
                         f"{pfmt(r.wilcoxon_p)} & {pfmt(r.holm_p)} & "
                         f"{int(r.wells_improved)}/{int(r.n_wells)}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_tests.tex").write_text("\n".join(lines) + "\n")


SHORT = {"ridge": "Ridge", "rf": "RF", "xgb": "XGBoost", "mlp": "MLP", "cnn": "CNN", "avg": "Average"}
FAMHEAD = {"A": "(A) Learned model vs.\\ Eaton baseline",
           "B": "(B) Physics vs.\\ raw feature set",
           "C": "(C) DT\\textsubscript{NCT}-free inputs vs.\\ Eaton with fitted trend",
           "D": "(D) With vs.\\ without DT\\textsubscript{NCT} inputs"}


def full_tests_table(csv, out, unit, prefix):
    t = pd.read_csv(RESULTS_DIR / csv)
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             rf"Model & $\Delta$RMSE & 95\% CI & $p$ & $p_\mathrm{{Holm}}$ & Better ({unit})\\"]
    for fam, g in t.groupby(t.family.str[0], sort=True):
        if fam not in FAMHEAD:
            continue
        lines += [r"\midrule", rf"\multicolumn{{6}}{{l}}{{\emph{{{FAMHEAD[fam]}}}}}\\"]
        for _, r in g.iterrows():
            m = r.comparison.split(" - ")[0]
            if prefix:
                k = prefix + {"A": "vseaton", "B": "ablation", "C": "nointvs", "D": "nctgain"}[fam]
                mac(f"{k}{m}", r.mean_rmse_diff, "{:.0f}")
                mac(f"{k}p{m}", pfmt(r.wilcoxon_p), "{}")
                mac(f"{k}prel{m}", prel(r.wilcoxon_p), "{}")
                mac(f"{k}holm{m}", pfmt(r.holm_p), "{}")
                mac(f"{k}holmrel{m}", prel(r.holm_p), "{}")
                mac(f"{k}wells{m}", int(r.wells_improved), "{:d}")
                mac(f"{k}lo{m}", r.ci_lo, "{:.0f}")
                mac(f"{k}hi{m}", r.ci_hi, "{:.0f}")
            lines.append(f"{SHORT[m]} & {r.mean_rmse_diff:.0f} & [{r.ci_lo:.0f}, {r.ci_hi:.0f}] & "
                         f"{pfmt(r.wilcoxon_p)} & {pfmt(r.holm_p)} & "
                         f"{int(r.wells_improved)}/{int(r.n_wells)}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / out).write_text("\n".join(lines) + "\n")


def supplement_tables():
    full_tests_table("table_paired_tests.csv", "supp_tests_wells.tex", "wells", "")
    full_tests_table("table_paired_tests_groups.csv", "supp_tests_groups.tex", "groups", "grp")
    mac("ngroupstested", int(pd.read_csv(RESULTS_DIR / "table_paired_tests_groups.csv").n_wells.iloc[0]), "{:d}")

    d = pd.read_csv(RESULTS_DIR / "dst_check.csv")
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r"Inputs & TVD (m) & DST & DST/HP & Label & Eaton & XGBoost & CNN\\", r"\midrule"]
    for _, r in d.iterrows():
        eat = r.eaton_g if r.features == "nointerp" else r.eaton
        lines.append(f"{'no NCT' if r.features == 'nointerp' else 'physics'} & {r.tvd:.0f} & {r.dst:.0f} & "
                     f"{r.dst_over_hp:.2f} & {r.label:.0f} & {eat:.0f} & {r.xgb:.0f} & {r.cnn:.0f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "supp_dst.tex").write_text("\n".join(lines) + "\n")
    a = d[d.features == "all"]
    off = lambda c: float((a[c] - a.dst).mean())
    for c in ["label", "eaton", "xgb", "cnn", "avg"]:
        mac(f"dstoff{c}", abs(off(c)), "{:.0f}")
    mac("dstratiomin", a.dst_over_hp.min(), "{:.2f}")
    mac("dstratiomax", a.dst_over_hp.max(), "{:.2f}")
    mac("ndst", len(a), "{:d}")

    b = pd.read_csv(RESULTS_DIR / "table_bound_sensitivity.csv")
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Cap ($\times$OB) & Model & Pooled $R^2$ & Median well $R^2$ & Worst well $R^2$\\", r"\midrule"]
    for _, r in b.iterrows():
        lines.append(f"{r.cap_x_ob} & {SHORT.get(r.model, r.model)} & {r.pooled_r2:.3f} & {r.median_well_r2:.3f} & {r.worst_well_r2:.2f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "supp_bound.tex").write_text("\n".join(lines) + "\n")

    t = pd.read_csv(RESULTS_DIR / "table_pooled.csv")
    sm = pd.read_csv(RESULTS_DIR / "table_per_well_summary.csv")
    t, sm = t[t.features == "nointerp"], sm[sm.features == "nointerp"]
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Model & Random & LOWO & LOWO median & Group-out & Holdout\\", r"\midrule"]
    for m, nm in [("mean", "Training mean"), ("eaton", "Eaton, interpreter's trend"),
                  ("eaton_g", "Eaton, fitted trend"), ("ridge", "Ridge"), ("rf", "RF"), ("xgb", "XGBoost"),
                  ("mlp", "MLP"), ("cnn", "CNN"), ("avg", "Average")]:
        g = lambda p: t[(t.protocol == p) & (t.model == m)].r2.iloc[0]
        med = sm[(sm.protocol == "lowo") & (sm.model == m)].r2_median.iloc[0]
        lines.append(f"{nm} & {f3(g('random'))} & {f3(g('lowo'))} & {f3(med)} & {f3(g('logo'))} & {f3(g('blind'))}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "supp_nointerp.tex").write_text("\n".join(lines) + "\n")


def bound_numbers():
    b = pd.read_csv(RESULTS_DIR / "table_bound_sensitivity.csv")
    b["cap_x_ob"] = b.cap_x_ob.astype(str)
    c = b[b.model == "cnn"].set_index("cap_x_ob")
    capped = c.drop(index="none")
    mac("capsensmedmin", capped.median_well_r2.min(), "{:.3f}")
    mac("capsensmedmax", capped.median_well_r2.max(), "{:.3f}")
    mac("capsenspooledmin", capped.pooled_r2.min(), "{:.3f}")
    mac("capsenspooledmax", capped.pooled_r2.max(), "{:.3f}")
    mac("capnonemed", c.loc["none", "median_well_r2"], "{:.3f}")
    meta = json.loads((RESULTS_DIR / "metrics_meta.json").read_text())
    mac("labelsaboveob", meta["labels_above_ob"], "{:d}")
    mac("labelsaboveobmax", meta["labels_above_ob_max_ratio"], "{:.2f}")
    mac("labelsaboveobnwells", len(meta["labels_above_ob_wells"]), "{:d}")


def nointerp_numbers():
    t = pd.read_csv(RESULTS_DIR / "table_pooled.csv")
    s = pd.read_csv(RESULTS_DIR / "table_per_well_summary.csv")
    if "nointerp" not in set(t.features):
        return
    for m in ["eaton_g", "rf", "xgb", "mlp", "cnn", "avg"]:
        key = m.replace("_g", "g")
        for p in ["lowo", "blind"]:
            mac(f"ni{p}{key}", t[(t.features == "nointerp") & (t.protocol == p) & (t.model == m)].r2.iloc[0])
            mac(f"nimed{p}{key}", s[(s.features == "nointerp") & (s.protocol == p) & (s.model == m)].r2_median.iloc[0])


def table_bands():
    b = pd.read_csv(RESULTS_DIR / "table_by_depth_regime.csv")
    models = ["eaton", "rf", "xgb", "mlp", "cnn", "avg"]
    lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r" & Subset & Samples & Eaton & RF & XGB & MLP & CNN & Avg.\\", r"\midrule"]
    label = {"depth_band": "Depth", "regime": "Regime"}
    for _, r in b.iterrows():
        cells = " & ".join(f"{r[m]:.0f}" for m in models)
        lines.append(f"{label[r.by]} & {r.level} & {int(r.n)} & {cells}\\\\")
        key = {"<1500 m": "shallow", "1500-2500 m": "mid", ">2500 m": "deep"}.get(r.level, r.level)
        for m in models:
            mac(f"band{key}{m}", r[m], "{:.0f}")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_bands.tex").write_text("\n".join(lines) + "\n")


def shap_numbers():
    j = json.loads((RESULTS_DIR / "shap_rank_stability.json").read_text())
    mac("shaptau", j["kendall_tau_mean"], "{:.2f}")
    mac("shaptaumin", j["kendall_tau_min"], "{:.2f}")
    mac("shaptaumax", j["kendall_tau_max"], "{:.2f}")
    mac("shaphptop", j["top_feature_counts"].get("hp", 0), "{:d}")
    g = pd.read_csv(RESULTS_DIR / "shap_group_importance.csv", index_col=0)
    share = g.div(g.sum(1), axis=0)
    cols = {c.split(" ")[0]: c for c in share.columns}
    for k, c in cols.items():
        key = {"compaction": "comp", "depth": "depth", "lithology": "lith"}[k]
        mac(f"shapshare{key}", 100 * share[c].mean(), "{:.0f}")
        mac(f"shapshare{key}min", 100 * share[c].min(), "{:.0f}")
        mac(f"shapshare{key}max", 100 * share[c].max(), "{:.0f}")
    imp = pd.read_csv(RESULTS_DIR / "shap_fold_importance.csv", index_col=0)
    rank = imp.rank(axis=1, ascending=False)
    mac("shapeatonrank", rank["eaton_ratio"].mean(), "{:.1f}")
    mac("shapeatonsecond", int((rank["eaton_ratio"] <= 2).sum()), "{:d}")
    mac("shapmismatch", j["max_abs_pred_mismatch_psi"], "{:.3f}")


def spatial_numbers():
    c = pd.read_csv(RESULTS_DIR / "spatial_correlations.csv")
    for _, r in c[c.model.isin(["avg", "xgb", "eaton"])].iterrows():
        key = r.predictor.replace("_", "").replace("10", "ten")
        mac(f"rho{key}{r.model}", r.spearman_rho, "{:.2f}")
        mac(f"p{key}{r.model}", r.p, "{:.3f}")
    sp = pd.read_csv(RESULTS_DIR / "spatial_per_well.csv", index_col=0)
    mac("nearestkmmin", sp.nearest_km.min(), "{:.1f}")
    mac("nearestkmmax", sp.nearest_km.max(), "{:.1f}")


def data_numbers():
    s = pd.read_csv(RESULTS_DIR / "well_summary.csv", index_col=0)
    mac("nwells", len(s), "{:d}")
    mac("nsamples", int(s.n.sum()), "{:,d}")
    mac("nsamplesraw", int(s.n_raw.sum()), "{:,d}")
    mac("ngroups", s.group.nunique(), "{:d}")
    mac("tvdmin", s.tvd_min.min(), "{:.0f}")
    mac("tvdmax", s.tvd_max.max(), "{:.0f}")
    mac("ndev", int((~s.blind).sum()), "{:d}")
    mac("ndevsamples", int(s[~s.blind].n.sum()), "{:,d}")
    mac("nblindsamples", int(s[s.blind].n.sum()), "{:,d}")
    meta = json.loads((RESULTS_DIR / "metrics_meta.json").read_text())
    mac("nseeds", len(meta["seeds"]), "{:d}")
    w = pd.read_csv(ROOT / "data" / "processed" / "wells_0p5m.csv")
    mac("hpgradmin", w.hp_gradient.quantile(0.01), "{:.3f}")
    mac("hpgradmax", w.hp_gradient.quantile(0.99), "{:.3f}")
    q, res = [], []
    for _, d in w.groupby("well"):
        c = np.polyfit(d.tvd, d.dt_nct, 2)
        e = d.dt_nct - np.polyval(c, d.tvd)
        q.append(1 - np.sum(e ** 2) / np.sum((d.dt_nct - d.dt_nct.mean()) ** 2))
        res.append(float(np.max(np.abs(e))))
    mac("nctquadmin", min(q), "{:.4f}")
    mac("nctresmax", max(res), "{:.3f}")
    mac("nctrange", float((w.groupby("well").dt_nct.max() - w.groupby("well").dt_nct.min()).min()), "{:.0f}")


def raw_numbers():
    t = pd.read_csv(RESULTS_DIR / "table_pooled.csv")
    t = t[t.features == "all"].set_index(["protocol", "model"])
    for p in ["lowo", "logo"]:
        for m in ["cnn", "mlp", "avg"]:
            mac(f"rtwo{p}{m}unbounded", t.loc[(p, f"{m}_raw"), "r2"])
    pw = pd.read_csv(RESULTS_DIR / "table_per_well.csv")
    pw = pw[(pw.protocol == "lowo") & (pw.features == "all")]
    raw = pw[pw.model == "cnn_raw"].set_index("well").r2
    mac("cnnrawworstwell", raw.idxmin().title(), "{}")
    mac("cnnrawworstrtwo", raw.min(), "{:.1f}")
    bnd = pw[pw.model == "cnn"].set_index("well").r2
    mac("cnnboundworstrtwo", bnd[raw.idxmin()], "{:.2f}")
    a = pd.read_csv(RESULTS_DIR / "table_bound_active_pct.csv").set_index(["protocol", "features"])
    mac("boundpctcnnlowo", a.loc[("lowo", "all"), "n_above_ob_cnn"], "{:.2f}")
    mac("boundpctmlplowo", a.loc[("lowo", "all"), "n_above_ob_mlp"], "{:.2f}")


def label_numbers():
    a = pd.read_csv(RESULTS_DIR / "label_audit.csv")
    mac("labelnmin", a.best_n.min(), "{:.2f}")
    mac("labelnmax", a.best_n.max(), "{:.2f}")
    mac("labelnmedian", a.best_n.median(), "{:.2f}")
    mac("labelnpoor", int((a.r2_best_n < 0.5).sum()), "{:d}")
    mac("labelnthreepos", int((a.r2_n3 > 0).sum()), "{:d}")
    mac("labelbelowhpmax", a.pct_below_hydrostatic.max(), "{:.0f}")
    mac("labelbelowhpwells", int((a.pct_below_hydrostatic > 30).sum()), "{:d}")
    a = a.set_index("well")
    mac("labelrtwomkb", a.loc["MISSA KESWAL-02", "r2_best_n"], "{:.2f}")
    mac("labelrtwomkc", a.loc["MISSA KESWAL-03", "r2_best_n"], "{:.2f}")


def write_macros():
    out = ["% Generated by scripts/07_tables.py. Do not edit by hand."]
    for k, v in sorted(macros.items()):
        assert k.isalpha(), k
        out.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (GEN / "numbers.tex").write_text("\n".join(out) + "\n")
    print(f"wrote {len(macros)} macros and tables to {GEN}")


if __name__ == "__main__":
    GEN.mkdir(parents=True, exist_ok=True)
    for f in (supplement_tables, bound_numbers, nointerp_numbers, raw_numbers, label_numbers, data_numbers, table_protocols, table_per_well, table_tests, table_bands,
              shap_numbers, spatial_numbers):
        f()
    write_macros()
