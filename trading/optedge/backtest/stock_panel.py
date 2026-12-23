"""Realised P&L of single-stock option structures between snapshots 3-7 calendar days apart.

For every entry snapshot, name and expiry bucket the engine re-quotes the SAME contracts at each
later snapshot. If a strike has left the snapshot window by exit (which happens after big moves,
i.e. exactly when it matters) the leg is marked from the same expiry's remaining smile rather than
dropped, because silently dropping it would delete the largest winners and losers.

Gross P&L and spread cost are stored separately: net(x) = gross - x * (hs_in + hs_out) - fees.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from numba import njit, prange

from ..pricing.black_scholes import implied_vol_one, price_one

# (side, right, |delta|); up to four legs, padded with side 0
STRUCTS = {
    "call50": [(1, 1, .50)], "put50": [(1, -1, .50)], "call30": [(1, 1, .30)], "put30": [(1, -1, .30)],
    "straddle": [(1, 1, .50), (1, -1, .50)], "strangle": [(1, 1, .28), (1, -1, .28)],
    "cdebit": [(1, 1, .55), (-1, 1, .28)], "pdebit": [(1, -1, .55), (-1, -1, .28)],
    "pcredit": [(-1, -1, .32), (1, -1, .15)], "ccredit": [(-1, 1, .32), (1, 1, .15)],
    "ironfly": [(-1, 1, .50), (-1, -1, .50), (1, 1, .18), (1, -1, .18)],
    "condor": [(-1, 1, .28), (-1, -1, .28), (1, 1, .12), (1, -1, .12)],
}
BUCKETS = ((9, 20), (21, 34), (35, 66))     # calendar DTE at entry
HOLDS = (3, 4, 5, 7)                         # calendar days between snapshots


def _legs():
    n = len(STRUCTS)
    A = np.zeros((n, 4, 3))
    for i, l in enumerate(STRUCTS.values()):
        for j, x in enumerate(l):
            A[i, j] = x
    return A


@njit(cache=True)
def _spot(k, cp, bid, ask, a, b):
    """Parity-implied spot from the two strikes where call and put mids are closest."""
    best1, best2, s1, s2 = 1e18, 1e18, np.nan, np.nan
    for i in range(a, b - 1):
        if k[i] == k[i + 1] and cp[i] < 0 and cp[i + 1] > 0 and bid[i] > 0 and bid[i + 1] > 0:
            p, c = 0.5 * (bid[i] + ask[i]), 0.5 * (bid[i + 1] + ask[i + 1])
            g, s = abs(c - p), k[i] + c - p
            if g < best1:
                best2, s2, best1, s1 = best1, s1, g, s
            elif g < best2:
                best2, s2 = g, s
    return s1 if not np.isfinite(s2) else 0.5 * (s1 + s2)


@njit(cache=True)
def _mark(k, cp, bid, ask, a, b, K, right, S, T):
    """(mid, half-spread, synthetic?) for a contract at exit; from the expiry's own smile if unquoted."""
    for i in range(a, b):
        if k[i] == K and cp[i] == right:
            return 0.5 * (bid[i] + ask[i]), 0.5 * (ask[i] - bid[i]), 0.0
    if not np.isfinite(S) or b <= a:
        return np.nan, np.nan, 1.0
    # nearest quoted OTM strike's implied vol, flat extrapolation
    bd, iv, hs = 1e18, np.nan, 0.0
    for i in range(a, b):
        if bid[i] <= 0 or cp[i] * (k[i] - S) < 0:
            continue
        d = abs(math.log(k[i] / K))
        if d < bd:
            v = implied_vol_one(0.5 * (bid[i] + ask[i]), S, k[i], T, 0.0, 0.0, cp[i])
            if np.isfinite(v):
                bd, iv, hs = d, v, 0.5 * (ask[i] - bid[i])
    if not np.isfinite(iv):
        return np.nan, np.nan, 1.0
    return price_one(S, K, T, 0.0, 0.0, iv, right), hs, 1.0


@njit(parallel=True, cache=True)
def _run(gd, gs, start, e, k, cp, bid, ask, delta, iv, legs, blo, bhi, holds):
    G, NB, NS, NH = gd.size, blo.size, legs.shape[0], holds.size
    key = gd.astype(np.int64) * 100000 + gs
    meta = np.full((G, NB, 7), np.nan)              # expiry, spot0, atm iv, atm rel spread, n strikes, parity gap, skew
    ent = np.full((G, NB, NS, 5), np.nan)            # mid cash, hs_in, maxloss_mid, maxgain_mid, net delta
    ex = np.full((G, NB, NS, NH, 3), np.nan)         # gross pnl, hs_out, synthetic share
    spot1 = np.full((G, NH), np.nan)
    for g in prange(G):
        a, b = start[g], start[g + 1]
        g1 = np.full(NH, -1, np.int64)
        for h in range(NH):
            j = np.searchsorted(key, (gd[g] + holds[h]) * 100000 + gs[g])
            if j < G and key[j] == (gd[g] + holds[h]) * 100000 + gs[g]:
                g1[h] = j
                q = start[j]
                r = q
                while r < start[j + 1] and e[r] == e[q]:
                    r += 1
                spot1[g, h] = _spot(k, cp, bid, ask, q, r)
        for w in range(NB):
            # expiry in the bucket with the most quoted rows
            i, bi, bn, be = a, -1, 0, -1
            while i < b:
                j = i
                while j < b and e[j] == e[i]:
                    j += 1
                dte = e[i] - gd[g]
                if blo[w] <= dte <= bhi[w] and j - i > bn:
                    bi, bn, be = i, j - i, j
                i = j
            if bi < 0 or bn < 6:
                continue
            S = _spot(k, cp, bid, ask, bi, be)
            if not np.isfinite(S):
                continue
            E = e[bi]
            meta[g, w, 0], meta[g, w, 1], meta[g, w, 4] = E, S, bn
            c50 = p50 = c25 = p25 = -1
            for tgt, right, slot in ((.5, 1, 0), (.5, -1, 1), (.25, 1, 2), (.25, -1, 3)):
                bd, bj = .1, -1
                for q in range(bi, be):
                    if cp[q] == right and bid[q] > 0 and abs(abs(delta[q]) - tgt) < bd:
                        bd, bj = abs(abs(delta[q]) - tgt), q
                if slot == 0: c50 = bj
                elif slot == 1: p50 = bj
                elif slot == 2: c25 = bj
                else: p25 = bj
            if c50 < 0 or p50 < 0:
                continue
            meta[g, w, 2] = 0.5 * (iv[c50] + iv[p50])
            meta[g, w, 3] = 0.5 * ((ask[c50] - bid[c50]) / (0.5 * (ask[c50] + bid[c50])) + (ask[p50] - bid[p50]) / (0.5 * (ask[p50] + bid[p50])))
            meta[g, w, 5] = iv[c50] - iv[p50]
            if c25 >= 0 and p25 >= 0:
                meta[g, w, 6] = (iv[p25] - iv[c25]) / max(meta[g, w, 2], 1e-6)
            for s in range(NS):
                ix = np.full(4, -1, np.int64)
                ok, n = True, 0
                for l in range(4):
                    if legs[s, l, 0] == 0:
                        break
                    bd, bj = .11, -1
                    for q in range(bi, be):
                        if cp[q] == legs[s, l, 1] and bid[q] > 0 and abs(abs(delta[q]) - legs[s, l, 2]) < bd:
                            bd, bj = abs(abs(delta[q]) - legs[s, l, 2]), q
                    for p in range(l):
                        ok = ok and ix[p] != bj
                    ok = ok and bj >= 0
                    if not ok:
                        break
                    ix[l] = bj
                    n += 1
                if not ok:
                    continue
                mid0 = hs0 = dl = 0.0
                for l in range(n):
                    q = ix[l]
                    mid0 += legs[s, l, 0] * 0.5 * (bid[q] + ask[q])
                    hs0 += 0.5 * (ask[q] - bid[q])
                    dl += legs[s, l, 0] * delta[q]
                lo, hi = 1e18, -1e18
                for z in range(n + 2):
                    x = 0.0 if z == n else (S * 10.0 if z == n + 1 else k[ix[z]])
                    pay = 0.0
                    for l in range(n):
                        pay += legs[s, l, 0] * max(cp[ix[l]] * (x - k[ix[l]]), 0.0)
                    lo, hi = min(lo, pay), max(hi, pay)
                ent[g, w, s, 0], ent[g, w, s, 1], ent[g, w, s, 4] = -mid0, hs0, dl
                ent[g, w, s, 2], ent[g, w, s, 3] = mid0 - lo, hi - mid0
                for h in range(NH):
                    if g1[h] < 0:
                        continue
                    q0, q1 = start[g1[h]], start[g1[h] + 1]
                    u = q0
                    while u < q1 and e[u] != E:
                        u += 1
                    v = u
                    while v < q1 and e[v] == E:
                        v += 1
                    if v - u < 4:
                        continue
                    S1 = _spot(k, cp, bid, ask, u, v)
                    T1 = (E - gd[g] - holds[h]) / 365.0
                    tot = hs1 = syn = 0.0
                    for l in range(n):
                        m, hh, sy = _mark(k, cp, bid, ask, u, v, k[ix[l]], cp[ix[l]], S1, T1)
                        tot += legs[s, l, 0] * m
                        hs1 += hh
                        syn += sy / n
                    ex[g, w, s, h, 0], ex[g, w, s, h, 1], ex[g, w, s, h, 2] = tot - mid0, hs1, syn
    return meta, ent, ex, spot1


def build(c: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (meta: one row per name-snapshot-bucket, trades: one row per structure)."""
    d, s = c["d"].astype(np.int64), c["sid"].astype(np.int64)
    gk = d * 100000 + s
    u, start = np.unique(gk, return_index=True)
    start = np.append(start, gk.size)
    gd, gs = u // 100000, u % 100000
    f = {n: np.asarray(c[n], np.float64) for n in ("k", "bid", "ask", "delta", "iv")}
    meta, ent, ex, sp1 = _run(gd, gs, start, c["e"].astype(np.int64), f["k"], c["cp"].astype(np.int64), f["bid"], f["ask"], f["delta"], f["iv"],
                              _legs(), np.array([b[0] for b in BUCKETS]), np.array([b[1] for b in BUCKETS]), np.array(HOLDS))
    G, NB, NS, NH = ex.shape[:4]
    date = pd.Timestamp("1970-01-01") + pd.to_timedelta(gd, "D")
    m = pd.DataFrame(meta.reshape(-1, 7), columns=["e", "spot", "iv", "rs", "nk", "pcp", "skew"])
    m.insert(0, "date", np.repeat(date, NB)); m.insert(1, "sid", np.repeat(gs, NB)); m.insert(2, "b", np.tile(np.arange(NB), G))
    m["dte"] = m.e - np.repeat(gd, NB)
    for h, H in enumerate(HOLDS):
        m[f"s{H}"] = np.repeat(sp1[:, h], NB)
    m = m[m.spot.notna()].reset_index(drop=True)
    ok = np.isfinite(ent[..., 0]) & np.isfinite(ex[..., 0]).any(-1)
    gi, bi, si = np.where(ok)
    t = pd.DataFrame({"date": date[gi], "sid": gs[gi].astype(np.int32), "b": bi.astype(np.int8), "st": pd.Categorical.from_codes(si, list(STRUCTS)),
                      "cash": ent[gi, bi, si, 0], "hs0": ent[gi, bi, si, 1], "ml": ent[gi, bi, si, 2], "mg": ent[gi, bi, si, 3], "nd": ent[gi, bi, si, 4],
                      "nleg": np.array([len(v) for v in STRUCTS.values()])[si]})
    for h, H in enumerate(HOLDS):
        t[f"g{H}"], t[f"hs{H}"], t[f"syn{H}"] = (ex[gi, bi, si, h, j] for j in range(3))
    return m, t


def net_return(t: pd.DataFrame, H: int, x: float = 1.0, fee: float = .007) -> pd.Series:
    """Return on capital at risk with a fraction x of every half-spread paid at entry and exit."""
    risk = t.ml + x * t.hs0 + fee * t.nleg
    return (t[f"g{H}"] - x * (t.hs0 + t[f"hs{H}"]) - 2 * fee * t.nleg) / risk.where(risk > .05)
