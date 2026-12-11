"""Baselines and tree models. Every fit() sees training wells only.

Kept apart from the torch models: on macOS, xgboost and torch ship different
OpenMP runtimes and crash when loaded in the same process."""
from __future__ import annotations

import numpy as np
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler



# ---------------------------------------------------------------- baselines
class MeanModel:
    def fit(self, X, y, **_):
        self.mu = float(np.mean(y))
        return self

    def predict(self, X, **_):
        return np.full(len(X), self.mu)


class EatonModel:
    """p = OB - (OB - HP) * (DT_NCT / DT)^n with one n fitted on the training wells."""
    needs_frame = True

    def fit(self, df, y, **_):
        grid = np.arange(0.2, 4.01, 0.05)
        sse = [np.sum((y - self._pred(df, n)) ** 2) for n in grid]
        self.n = float(grid[int(np.argmin(sse))])
        return self

    @staticmethod
    def _pred(df, n):
        return df.ob - (df.ob - df.hp) * (df.dt_nct / df.dt) ** n

    def predict(self, df, **_):
        return self._pred(df, self.n).to_numpy()


class EatonGlobalTrendModel:
    """Eaton's equation without the interpreter's per-well trend line.

    The normal-compaction trend is fitted on the training wells only, as
    log(DT) linear in TVD over training samples whose label is within 10% of
    hydrostatic. The exponent n is then fitted as in EatonModel.
    """
    needs_frame = True

    def fit(self, df, y, **_):
        ratio = y / df.hp.to_numpy()
        normal = (ratio > 0.9) & (ratio < 1.1)
        self.coef = np.polyfit(df.tvd[normal], np.log(df.dt[normal]), 1)
        grid = np.arange(0.2, 4.01, 0.05)
        sse = [np.sum((y - self._pred(df, n)) ** 2) for n in grid]
        self.n = float(grid[int(np.argmin(sse))])
        return self

    def _pred(self, df, n):
        dt_nct = np.exp(np.polyval(self.coef, df.tvd))
        return df.ob - (df.ob - df.hp) * (dt_nct / df.dt) ** n

    def predict(self, df, **_):
        return self._pred(df, self.n).to_numpy()


class RidgeModel:
    def fit(self, X, y, **_):
        self.sx = StandardScaler().fit(X)
        self.m = Ridge(alpha=1.0).fit(self.sx.transform(X), y)
        return self

    def predict(self, X, **_):
        return self.m.predict(self.sx.transform(X))


# ---------------------------------------------------------------- trees
class RFModel:
    def __init__(self, seed=0):
        self.m = RandomForestRegressor(
            n_estimators=300, max_depth=12, min_samples_leaf=20, max_features=0.5,
            max_samples=0.6, n_jobs=-1, random_state=seed)

    def fit(self, X, y, **_):
        self.m.fit(X, y)
        return self

    def predict(self, X, **_):
        return self.m.predict(X)


class XGBModel:
    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, y, X_val=None, y_val=None, **_):
        self.m = XGBRegressor(
            n_estimators=2000, learning_rate=0.03, max_depth=5, subsample=0.7,
            colsample_bytree=0.7, min_child_weight=10, reg_lambda=3.0,
            early_stopping_rounds=50, eval_metric="rmse", n_jobs=8,
            random_state=self.seed)
        self.m.fit(X, y, eval_set=[(X_val, y_val)], verbose=False)
        return self

    def predict(self, X, **_):
        return self.m.predict(X)
