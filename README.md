# Pore pressure prediction on unseen wells

Code for evaluating machine learning models and Eaton's equation for pore pressure prediction on 21 wells from the Potwar Basin, Pakistan, when whole wells are held out. The pipeline covers data preparation, four evaluation splits, seven model types, paired statistical tests, feature ablations, SHAP explanations and a spatial analysis. Every reported number is written by these scripts.

## Data

The well logs belong to the Directorate General of Petroleum Concessions (DGPC), Pakistan, and are **not included** in this repository. They are available from DGPC on request. To reproduce the results, place the 21 well CSV files and `Lat Longs Potwar.xlsx` in `data/raw/`.

Per-sample outputs (predictions and per-sample SHAP values) are also left out, because they contain the interpreted pore-pressure labels. The summary tables in `results/` (per-well scores, paired tests, SHAP summaries) and the figures are included.

## Run everything

```bash
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt   # exact versions used
cd scripts
../.venv/bin/python 01_prepare.py              # clean wells -> data/processed/wells_0p5m.csv
../.venv/bin/python 00_audit_labels.py         # how close the label is to Eaton's equation
../.venv/bin/python 02_run_cv.py --group tree --seeds 0,1,2                                        # baselines, ridge, RF, XGBoost
../.venv/bin/python 02_run_cv.py --group nn   --seeds 0,1,2                                        # MLP and CNN (Apple GPU if available)
../.venv/bin/python 02_run_cv.py --group treewin --features all --protocols lowo,blind,logo --seeds 0,1,2   # XGBoost on the 16 m window
../.venv/bin/python 02_run_cv.py --group tree --features nointerp --seeds 0,1,2                    # without the interpreter's trend line
../.venv/bin/python 02_run_cv.py --group nn   --features nointerp --seeds 0,1,2
../.venv/bin/python 02_run_cv.py --group tree --features depth,depthstress --protocols lowo,blind --seeds 0,1,2   # depth ablations
../.venv/bin/python 02_run_cv.py --group nn   --features depth,depthstress --protocols lowo,blind --seeds 0,1,2
../.venv/bin/python 03_metrics.py              # scores, paired tests (wells and spatial groups), cap sensitivity
../.venv/bin/python 04_shap.py                 # SHAP for XGBoost per LOWO fold (checks predictions match)
../.venv/bin/python 04_shap.py rf              # SHAP for the random forest
../.venv/bin/python 05_spatial.py              # distance and input shift vs per-well R²
../.venv/bin/python 06_figures.py
../.venv/bin/python 08_dst.py                  # comparison with the measured DST pressures
../.venv/bin/python 09_framework_fig.py        # methodology diagram
```

Tree models and torch models run in separate processes: on macOS, xgboost and torch load different OpenMP runtimes and crash if imported together.

## Layout

```
scripts/     pipeline, run in the order above
results/     summary tables (CSV/JSON)
figures/     figures (PDF and png/)
requirements.txt
```

## Design choices

- **Depth is in metres.** The raw files label depth in feet, but the supplied hydrostatic pressure only fits metres.
- **0.5 m block averaging**, so the two densely logged wells do not dominate training.
- **Murree interval only** for Missa Keswal-01/02/03 and Qazian-1X.
- **Spatial groups:** wells less than 5 km apart (single linkage), giving 10 groups.
- **Splits:** random 5-fold, leave-one-well-out, leave-one-group-out, and a fixed four-well holdout (Rajian-03A, Pindori-2, Turkwal Deep X-2, Balkassar POL-01).
- **No leakage from the test well:** scalers, the Eaton exponent and early stopping use training wells only; early stopping uses whole training wells as validation.
- **Output cap:** machine learning predictions are clipped to [0, overburden] in `03_metrics.py`. The cap was added after the uncapped CNN failed on one well, so uncapped scores are reported too (`*_raw` columns).
- **DT_NCT-free runs** (`--features nointerp`) drop the interpreter's normal-compaction trend and the Eaton ratio; their Eaton baseline (`eaton_g`) fits one trend on the training wells.
- **Windowed XGBoost** (`--group treewin`) receives the same 32-sample (16 m) window as the CNN, to separate the effect of vertical context from the effect of the architecture.
- **Tests:** Wilcoxon signed-rank over wells (and over spatial groups), bootstrap confidence intervals, Holm correction within each family of comparisons.
- **No hyperparameter tuning** on held-out or holdout wells.

## Reproducibility

- Python 3.13.5 on macOS (Apple M4); package versions in `requirements.txt`. The CNN trains on the Apple GPU (MPS) when available; neural-network results may differ in the last digits on other hardware.
- Seeds 0, 1 and 2 for every model. Validation wells for early stopping are drawn with `numpy.random.default_rng(seed)` (see `split_val` in `02_run_cv.py`).
- All preprocessing is in `01_prepare.py`.
