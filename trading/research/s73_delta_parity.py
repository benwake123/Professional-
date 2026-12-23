"""Do our own Black-Scholes deltas pick the same contracts as the archive's deltas? Development years only (2021-2022, today-like chains)."""
import numpy as np, pandas as pd
from optedge import config
from optedge.data import chains
from optedge.models.smiles import SLOTS, fit_all
from optedge.pricing.black_scholes import greeks, implied_vol
from optedge.backtest.structures import select_expiry
for s in ("SPY", "QQQ"):
    ch = chains.load(s, since="2021-01-01"); B = pd.read_parquet("data/bars.parquet"); spot = B[B.sym == s].set_index("date").close.reindex(ch.dates).to_numpy(); ex = select_expiry(ch, "w2"); c = ch.c; out = []
    Z = fit_all(c["e"].astype(np.int64), c["k"].astype(float), c["cp"].astype(np.int64), c["bid"].astype(float), c["ask"].astype(float), c["delta"].astype(float), ch.start.astype(np.int64), ch.days.astype(np.int64), np.full(len(ch.days), .01), np.array(SLOTS, np.int64))
    for i in range(0, len(ch.days), 3):
        if ex[i] < 0 or not np.isfinite(Z[i, 2, 2]): continue
        q = ch.day_slice(i); m = c["e"][q] == ex[i]; k, cp, bid, ask, dl = (c[n][q][m].astype(float) for n in ("k", "cp", "bid", "ask", "delta")); T = (ex[i] - ch.days[i]) / 365; F = Z[i, 2, 1]; mid = .5 * (bid + ask); iv = implied_vol(mid, F, k, T, 0., 0., cp); mine = greeks(F, k, T, 0., 0., iv, cp)["delta"]; x = np.clip(np.log(k / F) / (Z[i, 2, 2] * np.sqrt(T)), -4, 4); sm = Z[i, 2, 2] * np.clip(1 + Z[i, 2, 3] * x + Z[i, 2, 4] * x * x, .5, 3); smooth = greeks(F, k, T, 0., 0., sm, cp)["delta"]
        for right, tgt in ((1, .25), (1, .35), (-1, .35), (-1, .30), (-1, .10)):
            ok = (cp == right) & (bid > 0)
            if not ok.any(): continue
            pick = lambda d: k[ok][np.nanargmin(np.abs(np.abs(d[ok]) - tgt))]
            a, b, e = pick(dl), pick(np.nan_to_num(mine, nan=9)), pick(smooth); out.append((right, tgt, a == b, abs(a - b) / spot[i] * 100, a == e, abs(a - e) / spot[i] * 100))
    d = pd.DataFrame(out, columns=["right", "target", "same strike (own iv)", "gap % of price", "same strike (smile)", "gap % (smile)"]); print(s, d.groupby(["right", "target"]).mean().round(3).to_string())
