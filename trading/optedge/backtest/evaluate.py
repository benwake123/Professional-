"""Trade statistics that respect overlapping holds and same-day clustering."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def nw_t(x: np.ndarray, lags: int = 5) -> float:
    """Newey-West t-stat of the mean."""
    x = np.asarray(x, float)
    n = x.size
    if n < 8:
        return np.nan
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return x.mean() / math.sqrt(max(s, 1e-18) / n)


def summarize(ret: pd.Series, dates: pd.Series, lags: int = 5) -> dict:
    """ret = return on capital at risk per trade. t uses one averaged observation per entry day."""
    g = ret.groupby(np.asarray(dates)).mean()
    w, l = ret[ret > 0], ret[ret <= 0]
    yrs = max((g.index[-1] - g.index[0]).days / 365.25, .5) if len(g) > 1 else np.nan
    return {"n": len(ret), "days": len(g), "per_yr": len(g) / yrs, "mean": ret.mean(), "sd": ret.std(), "t": nw_t(g.to_numpy(), lags),
            "win": (ret > 0).mean(), "avg_win": w.mean(), "avg_loss": l.mean(),
            "pf": w.sum() / -l.sum() if l.sum() < 0 else np.inf, "p05": ret.quantile(.05)}


def deflated_sharpe(sr: float, n: int, skew: float, kurt: float, trials: int, sr_var: float) -> float:
    """Bailey & Lopez de Prado (2014): P(true per-period Sharpe > 0) after `trials` attempts.

    sr and sr_var are per-period (not annualised); kurt is non-excess.
    """
    g = 0.5772156649
    z = stats.norm.ppf
    sr0 = math.sqrt(sr_var) * ((1 - g) * z(1 - 1 / trials) + g * z(1 - 1 / (trials * math.e))) if trials > 1 else 0.0
    den = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr * sr, 1e-9))
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(n - 1) / den))


def pbo(M: np.ndarray, blocks: int = 12) -> float:
    """Probability of backtest overfitting by CSCV (Bailey et al., 2017). M = periods x variants."""
    from itertools import combinations
    T, N = M.shape
    ix = np.array_split(np.arange(T), blocks)
    lam = []
    sr = lambda A: A.mean(0) / (A.std(0) + 1e-12)
    for c in combinations(range(blocks), blocks // 2):
        ins = np.concatenate([ix[i] for i in c])
        oos = np.concatenate([ix[i] for i in range(blocks) if i not in c])
        best = int(np.argmax(sr(M[ins])))
        rank = stats.rankdata(sr(M[oos]))[best] / (N + 1)
        lam.append(math.log(rank / (1 - rank)))
    return float(np.mean(np.array(lam) <= 0))


def load_panel(syms=None, tag: str = "", until: str | None = None) -> pd.DataFrame:
    """Structure P&L for several ETFs with a unique index (concat alone would duplicate labels)."""
    from .. import config
    P = pd.concat([pd.read_parquet(config.DATA / f"panel_{s}{tag}.parquet") for s in syms or config.ETFS], ignore_index=True)
    return P if until is None else P[P.date <= until].reset_index(drop=True)


def cell(g: pd.DataFrame, h: int, min_n: int = 40) -> str:
    """'mean% (t)' of the h-day return on risk for display tables."""
    if len(g) < min_n:
        return "-"
    r = (g[f"pnl{h}"] / g.maxloss).clip(-1.5, 8)
    ok = r.notna().to_numpy()
    k = summarize(r[ok].reset_index(drop=True), g.date[ok].reset_index(drop=True))
    return f"{100 * k['mean']:+.1f} ({k['t']:.1f})"
