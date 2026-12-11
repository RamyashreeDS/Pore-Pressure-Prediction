"""Methodological framework diagram (one column wide)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common import FIG_DIR

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 6.0})

STEPS = [
    ("1. Data", "21 wells, Potwar Basin; Murree interval kept where required\n0.5 m depth grid, 57,705 samples; 10 spatial groups"),
    ("2. Feature sets", "raw (9 inputs) · physics (raw + 3 derived) · DT$_\\mathrm{NCT}$-free (8)\ndepth only · depth + stress"),
    ("3. Evaluation splits", "random 5-fold · leave-one-well-out (LOWO)\nleave-one-group-out · fixed four-well holdout"),
    ("4. Models (fitted on training wells only)", "Eaton (one exponent) · Eaton with fitted trend · ridge · RF\nXGBoost · XGBoost on 16 m window · MLP · CNN on 16 m window"),
    ("5. Output cap", "predictions limited to [0, overburden]\nscores reported with and without the cap"),
    ("6. Scoring", "pooled and per-well R², RMSE; paired tests over wells\nand over spatial groups (Wilcoxon, bootstrap CI, Holm)"),
    ("7. Analysis", "feature ablations · SHAP for XGBoost and RF\ndistance and input shift · measured DST pressures"),
]


def main():
    fig, ax = plt.subplots(figsize=(3.4, 4.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    n = len(STEPS)
    h, gap, top = 0.105, 0.035, 0.985
    for i, (head, body) in enumerate(STEPS):
        y = top - i * (h + gap) - h
        box = FancyBboxPatch((0.02, y), 0.96, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                             fc="#f2f5fa" if i % 2 == 0 else "#ffffff", ec="#3b5b8c", lw=0.8)
        ax.add_patch(box)
        ax.text(0.04, y + h - 0.018, head, weight="bold", va="top", ha="left")
        ax.text(0.04, y + h - 0.045, body, va="top", ha="left", linespacing=1.25)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((0.5, y - 0.002), (0.5, y - gap + 0.002),
                                         arrowstyle="-|>", mutation_scale=7, color="#3b5b8c", lw=0.8))
    FIG_DIR.mkdir(exist_ok=True)
    (FIG_DIR / "png").mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "fig_framework.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "png" / "fig_framework.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("ok")


if __name__ == "__main__":
    main()
