"""Purged, expanding walk-forward prediction with a small ensemble.

Every prediction for year Y comes from models trained only on samples whose outcome was fully
known before Y began (`purge` calendar days). Features are rank-gaussianised on training data.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="X does not have valid feature names")


class RankGauss:
    """Map each feature to normal scores using training quantiles; missing -> 0."""

    def fit(self, X):
        self.q = [np.sort(c[np.isfinite(c)]) for c in X.T]
        return self

    def transform(self, X):
        from scipy.special import ndtri
        out = np.zeros_like(X)
        for j, q in enumerate(self.q):
            if q.size < 20:
                continue
            ok = np.isfinite(X[:, j])
            p = (np.searchsorted(q, X[ok, j], "left") + np.searchsorted(q, X[ok, j], "right")) / 2 / q.size
            out[ok, j] = ndtri(np.clip(p, .005, .995))
        return out


def fit_ridge(X, y, w, seed=0):
    from sklearn.linear_model import Ridge
    m = Ridge(alpha=len(y) * 0.3).fit(X, y, sample_weight=w)
    return m.predict


def fit_gbm(X, y, w, seed=0):
    import lightgbm as lgb
    ms = [lgb.LGBMRegressor(n_estimators=250, learning_rate=.02, max_depth=3, num_leaves=7, min_child_samples=max(len(y) // 60, 40),
                            subsample=.6, subsample_freq=1, colsample_bytree=.3, reg_lambda=20, random_state=seed + k, n_jobs=1, verbose=-1).fit(X, y, sample_weight=w)
          for k in range(4)]
    return lambda Z: np.mean([m.predict(Z) for m in ms], axis=0)


def fit_mlp(X, y, w, seed=0, width=32, n_nets=5, steps=2500):
    """Averaged small nets, trained for a fixed number of steps so cost does not grow with the sample."""
    import torch
    torch.set_num_threads(1)
    Xt, yt, wt = (torch.tensor(np.asarray(a, np.float32)) for a in (X, y, w))
    mu, sd = yt.mean(), yt.std() + 1e-9
    n, bs = len(yt), 512 if len(yt) < 50_000 else 1024
    steps = min(steps, 40 * (n // bs + 1))
    nets = []
    for k in range(n_nets):
        torch.manual_seed(seed + k)
        net = torch.nn.Sequential(torch.nn.Dropout(.1), torch.nn.Linear(X.shape[1], width), torch.nn.SiLU(), torch.nn.Dropout(.3),
                                  torch.nn.Linear(width, width // 2), torch.nn.SiLU(), torch.nn.Dropout(.3), torch.nn.Linear(width // 2, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=.05)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for _ in range(steps):
            ix = torch.randint(0, n, (bs,))
            opt.zero_grad()
            loss = (wt[ix] * torch.nn.functional.huber_loss(net(Xt[ix])[:, 0], (yt[ix] - mu) / sd, reduction="none", delta=1.5)).mean()
            loss.backward(); opt.step(); sch.step()
        nets.append(net.eval())
    def pred(Z):
        with torch.no_grad():
            z = torch.tensor(np.asarray(Z, np.float32))
            return (torch.stack([n(z)[:, 0] for n in nets]).mean(0) * sd + mu).numpy()
    return pred


MODELS = {"ridge": fit_ridge, "gbm": fit_gbm, "mlp": fit_mlp}


def _task(model, A, Y, W, tr, te, seed, max_train):
    """Runs in a worker; A, Y, W are shared read-only memory maps."""
    if tr.size > max_train:                                    # keep the most recent half, thin the older half
        old, new = tr[: -max_train // 2], tr[-max_train // 2:]
        tr = np.concatenate([np.sort(np.random.default_rng(seed).choice(old, max_train - new.size, replace=False)), new])
    y = np.asarray(Y[tr], float)
    y = np.clip(y, *np.quantile(y, [.01, .99]))
    Z = np.asarray(A[tr], float)
    g = RankGauss().fit(Z)
    Xa = g.transform(Z)
    f = MODELS[model](Xa, y, np.asarray(W[tr], float), seed)
    pt = f(Xa[:: max(len(Xa) // 20000, 1)])
    return f(g.transform(np.asarray(A[te], float))), float(pt.mean()), float(pt.std())


def walk_forward(X: pd.DataFrame, y: pd.Series, dates, first_year: int, last_year: int, models=("ridge", "gbm", "mlp"),
                 purge=12, weights=None, months=12, seed=0, n_jobs=14, max_train=200_000) -> pd.DataFrame:
    """Out-of-sample predictions per model, plus their z-scored average `ens` (scaled on training predictions)."""
    from joblib import Parallel, delayed
    from joblib.externals.loky import get_reusable_executor
    dates = pd.DatetimeIndex(dates)
    A, Y = X.to_numpy(np.float32), y.to_numpy(np.float32)
    W = np.ones(len(Y), np.float32) if weights is None else np.asarray(weights, np.float32)
    P = pd.DataFrame(np.nan, index=X.index, columns=list(models) + ["ens"])
    folds = {}
    for t0 in pd.date_range(f"{first_year}-01-01", f"{last_year}-12-31", freq=f"{months}MS"):
        tr = np.where((dates < t0 - pd.Timedelta(days=purge)) & np.isfinite(Y))[0]
        te = np.where((dates >= t0) & (dates < t0 + pd.DateOffset(months=months)))[0]
        if tr.size >= 500 and te.size:
            folds[t0] = (tr[np.argsort(dates[tr], kind="stable")], te)
    zs = {k: [] for k in folds}
    for m in models:      # one model family per worker pool: LightGBM and PyTorch deadlock if they share a process on macOS
        res = Parallel(n_jobs=min(n_jobs, len(folds)), batch_size=1, max_nbytes="1M")(
            delayed(_task)(m, A, Y, W, tr, te, seed, max_train) for tr, te in folds.values())
        get_reusable_executor().shutdown(wait=True)
        for (k, (_, te)), (pe, mu, sd) in zip(folds.items(), res):
            P.iloc[te, P.columns.get_loc(m)] = pe
            zs[k].append((pe - mu) / (sd + 1e-12))
    for k, (_, te) in folds.items():
        P.iloc[te, P.columns.get_loc("ens")] = np.mean(zs[k], axis=0)
    return P
