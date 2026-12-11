"""Shared paths, well metadata and feature definitions."""
from __future__ import annotations

import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

WELLS_CSV = PROC_DIR / "wells_0p5m.csv"

TARGET = "ppp"
DEPTH = "tvd"          # metres (the raw files label it ft, but HP/TVD only fits metres)
BIN_M = 0.5            # common depth grid

RAW_FEATURES = ["tvd", "dt", "dt_nct", "gr", "sphi", "hp", "ob", "rhob", "log_res"]
PHYSICS_FEATURES = ["eaton_ratio", "hp_gradient", "ob_gradient"]
ALL_FEATURES = RAW_FEATURES + PHYSICS_FEATURES
# Inputs that do not depend on the interpreter's per-well normal-compaction trend.
# DT_NCT is an exact quadratic in TVD in every well, i.e. a hand-drawn trend line,
# and may have been adjusted using that well's pressure data.
NOINTERP_FEATURES = ["tvd", "dt", "gr", "sphi", "hp", "ob", "rhob", "log_res"]
# Ablations: is the model mostly learning a depth trend?
DEPTH_FEATURES = ["tvd"]
DEPTHSTRESS_FEATURES = ["tvd", "hp", "ob", "hp_gradient", "ob_gradient"]

# Same four blind wells as the group's other papers on this data.
BLIND_WELLS = ["RAJIAN-03A", "PINDORI-2", "TURKWAL DEEP X 2", "Balkassar POL 01"]

# Murree-only intervals used in the original preprocessing (depth column, m).
MURREE_CUTS = {
    "MISSA KESWAL-01": (1136.8, 1802.3),
    "MISSA KESWAL-02": (1115.0, 1792.9),
    "MISSA KESWAL-03": (1124.8, 1870.9),
    "QAZIAN -1X": (1198.8, 2062.9),
}

# Coordinate-file names -> data-file names
COORD_NAME = {
    "Amirpur-01": "AMIRPUR-01", "Balkassar OXY 01": "Balkassar OXY 01",
    "Balkassar OXY 02": "Balkassar OXY 02", "Balkassar POL 01": "Balkassar POL 01",
    "Bhangali-01": "BHANGALI-01", "Joyamair-04": "JOYAMAIR-4", "Kal-01": "KAL-01",
    "Minwal-02": "MINWAL-2", "Minwal-X-1": "MINWAL-X-1",
    "Missa Keswal-01": "MISSA KESWAL-01", "Missa Keswal-02": "MISSA KESWAL-02",
    "Missa Keswal-03": "MISSA KESWAL-03", "Pindori-01": "PINDORI-1",
    "Pindori-02": "PINDORI-2", "Pindori-03": "PINDORI-3", "Qazian-1X": "QAZIAN -1X",
    "Rajian-01": "RAJIAN-01", "Rajian-03A": "RAJIAN-03A", "Shahab-1A": "SHAHAB 1A",
    "Turkwal Deep-01": "TURKWAL DEEP 01", "Turkwal Deep-X-2": "TURKWAL DEEP X 2",
}


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def ensure_dirs():
    for d in (PROC_DIR, RESULTS_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
