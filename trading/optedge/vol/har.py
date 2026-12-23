"""HAR realised-variance forecasts (Corsi, 2009), with implied vol and leverage terms, walk-forward."""
from __future__ import annotations

import numpy as np
import pandas as pd


def har_features(dv: pd.Series, r: pd.Series, iv: pd.Series | None = None) -> pd.DataFrame:
    x = pd.DataFrame({"d": np.log(dv), "w": np.log(dv.rolling(5).mean()), "m": np.log(dv.rolling(22).mean()),
                      "q": np.log(dv.rolling(63).mean()), "lev1": r.clip(upper=0), "lev5": r.rolling(5).sum().clip(upper=0)})
    if iv is not None:
        x["iv"] = np.log(iv ** 2 / 252)
    return x


def walk_forward(dv: pd.Series, r: pd.Series, iv=None, horizon=5, min_train=500, refit=21, ridge=1e-3) -> pd.Series:
    """Annualised vol forecast for the next `horizon` days. Each fit only sees targets that have already matured."""
    X = har_features(dv, r, iv)
    y = np.log(dv.rolling(horizon).mean().shift(-horizon))
    A = np.column_stack([np.ones(len(X)), X.to_numpy()])
    ok = np.isfinite(A).all(1)
    out, beta, s2 = np.full(len(X), np.nan), None, 0.0
    yv = y.to_numpy()
    for t in range(len(X)):
        if t % refit == 0:
            m = ok.copy(); m[max(t - horizon, 0):] = False
            m &= np.isfinite(yv)
            if m.sum() >= min_train:
                G = A[m].T @ A[m] + ridge * m.sum() * np.diag([0] + [1] * (A.shape[1] - 1)) * 1e-2
                beta = np.linalg.solve(G, A[m].T @ yv[m])
                s2 = float(np.var(yv[m] - A[m] @ beta))
        if beta is not None and ok[t]:
            out[t] = np.exp(A[t] @ beta + 0.5 * s2)
    return pd.Series(np.sqrt(out * 252), index=dv.index)
