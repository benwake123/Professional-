"""Tune the analogue engine's two knobs on 1990-2007 only, then look once at 2008-2022. Leave-one-year-out. Index level, no option costs."""
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from optedge.models.analog import build_library
L = build_library(); y = L.U[:, 4]; yr = L.dates.astype("datetime64[Y]").astype(int) + 1970; n = len(y) ; half = np.r_[np.zeros((np.diff(L.dates) < np.timedelta64(0, "D")).argmax() + 1), np.ones(n)][:n]
def pred(Y, bw, k0):
    ex = (L.dates > np.datetime64(f"{Y}-01-01") - np.timedelta64(15, "D")) & (L.dates < np.datetime64(f"{Y}-12-31") + np.timedelta64(15, "D")); idx = np.flatnonzero(yr == Y); m, s = np.empty(len(idx)), np.empty(len(idx))
    for j, i in enumerate(idx): w, _ = L.weights(L.X[i] * L.sd + L.mu, ex, bw, k0); m[j] = w @ y; s[j] = np.sqrt(w @ (y - m[j]) ** 2)
    return idx, m, s
grid = [(b, k) for b in (.5, .75, 1., 1.5) for k in (10, 30, 100)] + [(1., 1e9)]
J = Parallel(n_jobs=15)(delayed(pred)(Y, b, k) for b, k in grid for Y in range(1990, 2023)); rows = []; sr = lambda x: x.mean() / x.std() * np.sqrt(50.4)
for g, (b, k) in enumerate(grid):
    m, s = np.zeros(n), np.ones(n)
    for idx, a, c in J[g * 33:(g + 1) * 33]: m[idx], s[idx] = a, c
    w = np.clip(m / s ** 2, 0, None); o = {"bandwidth": b, "k0": k}
    for nm, lo, hi in (("90-07", 1990, 2007), ("08-18", 2008, 2018), ("19-22", 2019, 2022)):
        q = (yr >= lo) & (yr <= hi); o[f"SPX {nm}"], o[f"NDX {nm}"] = sr((w * y)[q & (half == 0)]), sr((w * y)[q & (half == 1)]); o[f"grow {nm}"] = 100 * 50.4 * np.log(np.maximum(1 + .5 * (w * y)[q] * .02 / .02 * .14, 1e-3)).mean()
    rows.append(o)
T = pd.DataFrame(rows); T["tune score"] = T[["SPX 90-07", "NDX 90-07"]].mean(axis=1); print(T.round(2).to_string(index=False))
