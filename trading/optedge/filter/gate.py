"""The learned filter: is today a good day to own calls?

Five models vote. Each is retrained every 1 January on everything since 1990 up to 16 days earlier (a trade opened later
would still have been open, so its result would leak). They learn the profit of a one-week 30-delta call, sold once it is up 25%.
The score is a percentile: 0.80 means today looks better than 80% of the last three years.
"""
from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..backtest.fast import Tape, barriers
from .tape import History, features

SYMS = ("SPY", "QQQ")
KINDS = ("gbm", "gbm_small", "trees", "ridge", "logit")
NAMES = {"gbm": "Boosted trees", "gbm_small": "Small boosted trees", "trees": "Random trees", "ridge": "Ridge regression", "logit": "Logistic regression"}
STATES = ("panic", "dip", "up", "stale", "down")
FIRST, PURGE = 1994, 16
RANK, LEAST = 750, 250                                              # sessions the percentile looks back, and the fewest it needs


def labels(t: Tape) -> np.ndarray:
    """Profit per dollar of premium of a 30-delta call with 5-11 days left: sold at the close once up 25%, or after 5 sessions."""
    V, E, ML, _, _ = t.paths([(1, 1, .30, 1)], 7); R, _ = barriers(V, -E, np.array([.25]), np.array([99.]), np.array([5]), np.array([1]), .02, np.array([1])); return R[:, 0] / ML


def table(h: History, T: dict[str, Tape]) -> pd.DataFrame:
    """One row per ETF and day: features, then the label `y`."""
    out = []
    for s in T: f = features(s, h).reindex(T[s].dates); f["y"] = labels(T[s]); f["sym"] = s; out.append(f)
    D = pd.concat(out).rename_axis("date").reset_index().sort_values(["date", "sym"]).reset_index(drop=True); D["is_qqq"] = (D.sym == "QQQ") * 1.; D["is_iwm"] = (D.sym == "IWM") * 1.
    for s in STATES: D["st_" + s] = (D.state == s) * 1.
    D["term"] = D.term.fillna(-.1); D["skew"] = D["skew"].fillna(120); return D


def columns(D: pd.DataFrame) -> list[str]: return [c for c in D.columns if c not in ("date", "state", "sym", "y", "score", *KINDS)]


def _model(kind: str, seed: int = 0):
    if kind == "gbm": return lgb.LGBMRegressor(n_estimators=150, learning_rate=.02, num_leaves=8, min_child_samples=300, subsample=.6, subsample_freq=1, colsample_bytree=.4, reg_lambda=50, verbose=-1, n_jobs=1, random_state=seed)
    if kind == "gbm_small": return lgb.LGBMRegressor(n_estimators=80, learning_rate=.03, num_leaves=4, min_child_samples=600, subsample=.5, subsample_freq=1, colsample_bytree=.3, reg_lambda=100, verbose=-1, n_jobs=1, random_state=seed)
    if kind == "trees": return ExtraTreesRegressor(150, max_depth=6, min_samples_leaf=150, max_features=.3, n_jobs=1, random_state=seed)
    if kind == "ridge": return make_pipeline(StandardScaler(), RidgeCV(np.logspace(2, 6, 9)))
    return make_pipeline(StandardScaler(), LogisticRegression(C=.003, max_iter=300))


@dataclass
class Year:
    """The five models that are in charge for one calendar year."""
    year: int
    median: pd.Series
    models: dict = field(default_factory=dict)
    rows: int = 0
    last: str = ""

    def fill(self, X: pd.DataFrame) -> pd.DataFrame: return X.astype(float).fillna(self.median).fillna(0)

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        X = self.fill(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); return pd.DataFrame({k: m.predict_proba(X)[:, 1] if k == "logit" else m.predict(X) for k, m in self.models.items()}, index=X.index)


def train(D: pd.DataFrame, year: int) -> Year:
    X = D[columns(D)].astype(float); v = D.y.to_numpy(float); tr = np.flatnonzero((D.date < pd.Timestamp(year, 1, 1) - pd.Timedelta(days=PURGE)).to_numpy() & np.isfinite(v)); z = np.clip(v[tr], *np.nanpercentile(v[tr], [1, 99])); Y = Year(year, X.iloc[tr].median(), rows=len(tr), last=str(D.date.iloc[tr[-1]].date())); A = Y.fill(X.iloc[tr])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in KINDS: Y.models[k] = _model(k).fit(A, z > np.median(z) if k == "logit" else z)
    return Y


def walk(D: pd.DataFrame, years, workers: int = 6) -> tuple[pd.DataFrame, dict[int, Year]]:
    """Raw votes for every day of `years`, each made by models that had not seen that year."""
    P = pd.DataFrame(np.nan, D.index, list(KINDS)); yr = D.date.dt.year; X = D[columns(D)]
    with ThreadPoolExecutor(workers) as ex: got = dict(zip(years, ex.map(lambda y: train(D, y), years)))
    for y, m in got.items():
        k = (yr == y).to_numpy()
        if k.any(): P.loc[k] = m.predict(X[k]).to_numpy()
    return P, got


def rank(D: pd.DataFrame, P: pd.DataFrame) -> pd.DataFrame:
    """Percentile of each vote within the last 750 sessions of the same ETF, and the percentile of their average: the score."""
    r = lambda s: s.rolling(RANK, min_periods=LEAST).rank(pct=True); out = pd.DataFrame(np.nan, D.index, [*KINDS, "score"])
    for s in D.sym.unique(): k = (D.sym == s).to_numpy(); q = P[k].apply(r); out.loc[k, list(KINDS)] = q.to_numpy(); out.loc[k, "score"] = r(q.mean(axis=1)).to_numpy()
    return out


def explain(Y: Year, D: pd.DataFrame, P: pd.DataFrame, rows) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """What pushed the vote on each of `rows` (positions in D, one ETF): replace one input by its usual value (median of the last 750 sessions) and see how far each
    model's vote moves, in standard deviations of that model's votes. Returns (inputs, value, usual, push[row, input, model]); positive = towards calls."""
    cols = columns(D); rows = np.asarray(rows); same = np.flatnonzero((D.sym == D.sym.iloc[rows[0]]).to_numpy()); at = np.searchsorted(same, rows); X = Y.fill(D[cols].iloc[same]).to_numpy(); V = P.iloc[same].to_numpy(float); x = X[at]; usual = np.array([np.median(X[max(a + 1 - RANK, 0) : a + 1], axis=0) for a in at]); sd = np.array([np.nanstd(V[max(a + 1 - RANK, 0) : a + 1], axis=0, ddof=1) for a in at])
    n, k = x.shape; grid = np.repeat(x[None], k + 1, 0)
    for i in range(k): grid[i + 1, :, i] = usual[:, i]
    v = Y.predict(pd.DataFrame(grid.reshape(-1, k), columns=cols)).to_numpy().reshape(k + 1, n, -1); return cols, x, usual, np.nan_to_num((v[0] - v[1:]).transpose(1, 0, 2) / np.where(sd > 0, sd, np.nan)[:, None, :])
