"""Option structures and their realised, cost-inclusive P&L paths.

`build_panel` answers one question for every date, structure and expiry bucket: had this trade
been opened on this day's quotes, what would closing it have paid on each of the next days?
Strategies are then just rules for choosing rows, which keeps selection logic and P&L separate
and makes look-ahead mistakes easy to spot.

Fills: buys at mid + x*half-spread, sells at mid - x*half-spread, for entry AND exit, plus
per-contract commission each way. x = 1 is the worst case (buy the ask, sell the bid).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from numba import njit

from .. import config
from ..data.chains import Chain, key

# name -> list of (side, right, target |delta|, quantity[, slot]). side +1 = buy; slot 1 = the far expiry.
STRUCTURES: dict[str, list[tuple[int, int, float, int]]] = {
    "long_call_50": [(1, 1, .50, 1)],
    "long_call_35": [(1, 1, .35, 1)],
    "long_call_25": [(1, 1, .25, 1)],
    "long_call_70": [(1, 1, .70, 1)],
    "long_put_50": [(1, -1, .50, 1)],
    "long_put_35": [(1, -1, .35, 1)],
    "long_put_25": [(1, -1, .25, 1)],
    "straddle": [(1, 1, .50, 1), (1, -1, .50, 1)],
    "strangle_25": [(1, 1, .25, 1), (1, -1, .25, 1)],
    "call_debit_60_30": [(1, 1, .60, 1), (-1, 1, .30, 1)],
    "call_debit_50_25": [(1, 1, .50, 1), (-1, 1, .25, 1)],
    "call_debit_35_15": [(1, 1, .35, 1), (-1, 1, .15, 1)],
    "put_debit_60_30": [(1, -1, .60, 1), (-1, -1, .30, 1)],
    "put_debit_50_25": [(1, -1, .50, 1), (-1, -1, .25, 1)],
    "put_debit_35_15": [(1, -1, .35, 1), (-1, -1, .15, 1)],
    "put_credit_50_25": [(-1, -1, .50, 1), (1, -1, .25, 1)],
    "put_credit_40_20": [(-1, -1, .40, 1), (1, -1, .20, 1)],
    "put_credit_30_15": [(-1, -1, .30, 1), (1, -1, .15, 1)],
    "put_credit_20_10": [(-1, -1, .20, 1), (1, -1, .10, 1)],
    "call_credit_40_20": [(-1, 1, .40, 1), (1, 1, .20, 1)],
    "call_credit_30_15": [(-1, 1, .30, 1), (1, 1, .15, 1)],
    "iron_condor_30_15": [(-1, -1, .30, 1), (1, -1, .15, 1), (-1, 1, .30, 1), (1, 1, .15, 1)],
    "iron_condor_20_10": [(-1, -1, .20, 1), (1, -1, .10, 1), (-1, 1, .20, 1), (1, 1, .10, 1)],
    "iron_fly_50_20": [(-1, -1, .50, 1), (1, -1, .20, 1), (-1, 1, .50, 1), (1, 1, .20, 1)],
    "put_bwb_40_25_08": [(1, -1, .40, 1), (-1, -1, .25, 2), (1, -1, .08, 1)],
    "put_fly_45_30_18": [(1, -1, .45, 1), (-1, -1, .30, 2), (1, -1, .18, 1)],
    "call_calendar_50": [(-1, 1, .50, 1, 0), (1, 1, -1.0, 1, 1)],
    "put_calendar_50": [(-1, -1, .50, 1, 0), (1, -1, -1.0, 1, 1)],
    "put_calendar_30": [(-1, -1, .30, 1, 0), (1, -1, -1.0, 1, 1)],
    "call_diagonal_60_30": [(-1, 1, .30, 1, 0), (1, 1, .60, 1, 1)],
    # bullish risk reversals: buy a call, pay for it by selling a put, cap the crash loss with a far put
    "bull_rr_25_30_10": [(1, 1, .25, 1), (-1, -1, .30, 1), (1, -1, .10, 1)],
    "bull_rr_35_35_10": [(1, 1, .35, 1), (-1, -1, .35, 1), (1, -1, .10, 1)],
    "put_credit_35_10": [(-1, -1, .35, 1), (1, -1, .10, 1)],
}
FAR = {"w1": "m1", "w2": "m1", "m1": "m2", "x": "w2"}     # far expiry paired with each near bucket
# target calendar DTE and allowed window; every window outlives a 7-calendar-day hold
BUCKETS = {"w1": (8, 7, 11), "w2": (14, 11, 20), "w3": (21, 17, 26), "m1": (32, 24, 46), "m2": (62, 50, 90)}
MAX_HOLD = 7   # trading days of marks stored (the strategy uses 3-5)


@njit(cache=True)
def _pick(e, k, cp, bid, ask, delta, a, b, exp, right, target):
    """Row of the contract nearest the target |delta| with a live two-sided quote, else -1."""
    best, bi = 1e9, -1
    for i in range(a, b):
        if e[i] != exp or cp[i] != right or bid[i] <= 0.0:
            continue
        x = abs(abs(delta[i]) - target)
        if x < best:
            best, bi = x, i
    return bi if best < 0.08 else -1


@njit(cache=True)
def _at_strike(e, k, cp, bid, a, b, exp, right, strike):
    for i in range(a, b):
        if e[i] == exp and cp[i] == right and k[i] == strike and bid[i] > 0.0:
            return i
    return -1


@njit(cache=True)
def _find(keys, a, b, k):
    j = a + np.searchsorted(keys[a:b], k)
    return j if j < b and keys[j] == k else -1


@njit(cache=True)
def _walk(e, k, cp, bid, ask, delta, keys, start, days, expsel, spot, side, right, target, qty, slot, cross, fee, H, max_gap):
    n = expsel.shape[0]
    L = side.size
    legs = np.full((n, L), -1, np.int64)
    entry, mid0 = np.full(n, np.nan), np.full(n, np.nan)
    maxloss, maxgain = np.full(n, np.nan), np.full(n, np.nan)
    val = np.full((n, H), np.nan)
    stale = np.zeros((n, H), np.bool_)
    for i in range(n):
        if expsel[i, 0] < 0:
            continue
        a, b = start[i], start[i + 1]
        ok, cash, m0 = True, 0.0, 0.0
        for l in range(L):
            if expsel[i, slot[l]] < 0:
                ok = False
                break
            if target[l] < 0:          # calendar: same strike as the previous leg, other expiry
                j = _at_strike(e, k, cp, bid, a, b, expsel[i, slot[l]], right[l], k[legs[i, l - 1]])
            else:
                j = _pick(e, k, cp, bid, ask, delta, a, b, expsel[i, slot[l]], right[l], target[l])
            if j < 0:
                ok = False
                break
            for p in range(l):
                if legs[i, p] == j:
                    ok = False
            legs[i, l] = j
            mid, hs = 0.5 * (bid[j] + ask[j]), 0.5 * (ask[j] - bid[j])
            cash -= side[l] * qty[l] * (mid + side[l] * cross * hs)
            m0 += side[l] * qty[l] * mid
        if not ok:
            legs[i, :] = -1
            continue
        cash -= fee * qty.sum()
        # worst / best expiry payoff over all kinks and both tails
        ks = np.array([k[legs[i, l]] for l in range(L)])
        lo, hi = 1e18, -1e18
        for x in np.concatenate((np.array([0.0]), ks, np.array([ks.max() * 10.0]))):
            pay = 0.0
            for l in range(L):
                pay += side[l] * qty[l] * max(cp[legs[i, l]] * (x - ks[l]), 0.0)
            lo, hi = min(lo, pay), max(hi, pay)
        entry[i], mid0[i] = cash, m0
        maxloss[i], maxgain[i] = -(cash + lo), cash + hi
        if slot.max() > 0:             # two expiries: the debit is the risk (long leg outlives the short)
            maxloss[i], maxgain[i] = -cash, np.nan
        last = np.array([0.5 * (bid[legs[i, l]] + ask[legs[i, l]]) for l in range(L)])
        for h in range(H):
            t = i + h + 1
            if t >= days.size or days[t] - days[i] > (h + 1) + max_gap:
                break
            tot = 0.0
            for l in range(L):
                j0 = legs[i, l]
                if days[t] >= e[j0]:              # expired: cash settle at intrinsic on expiry close
                    tx = i + np.searchsorted(days[i:], e[j0])
                    sx = spot[tx] if tx < days.size and days[tx] == e[j0] else np.nan
                    tot += side[l] * qty[l] * max(cp[j0] * (sx - k[j0]), 0.0)
                    continue
                j = _find(keys, start[t], start[t + 1], keys[j0])
                if j < 0:                          # contract missing that day: carry last mid, flag it
                    stale[i, h] = True
                    tot += side[l] * qty[l] * last[l]
                    continue
                mid, hs = 0.5 * (bid[j] + ask[j]), 0.5 * (ask[j] - bid[j])
                last[l] = mid
                tot += side[l] * qty[l] * (mid - side[l] * cross * hs)
                tot -= fee * qty[l]
            val[i, h] = cash + tot
    return legs, entry, mid0, maxloss, maxgain, val, stale


def select_expiry(ch: Chain, bucket: str) -> np.ndarray:
    """Per day, the listed expiry nearest the bucket target (needs 6+ quoted strikes)."""
    tgt, lo, hi = BUCKETS[bucket]
    out = np.full(ch.days.size, -1, np.int64)
    e = ch.c["e"]
    for i, d in enumerate(ch.days):
        ex, cnt = np.unique(e[ch.day_slice(i)], return_counts=True)
        ex = ex[(ex - d >= lo) & (ex - d <= hi) & (cnt >= 6)]
        if ex.size:
            out[i] = ex[np.argmin(np.abs(ex - d - tgt))]
    return out


def build_panel(ch: Chain, spot: pd.Series, structures=None, buckets=None, cross=config.SPREAD_CROSS,
                commission=config.COMMISSION, fees=config.FEES, H=MAX_HOLD, max_gap=4) -> pd.DataFrame:
    """Long table: one row per (date, structure, bucket) with P&L per share after h = 1..H trading days."""
    c = ch.c
    sp = spot.reindex(ch.dates).to_numpy(float)
    fee = (commission + fees) / 100.0
    fl = {n: c[n].astype(np.float64) for n in ("bid", "ask", "delta", "k")}
    e, cp = c["e"].astype(np.int64), c["cp"].astype(np.int64)
    out = []
    for bk in buckets or ("w1", "w2", "m1"):
        ex = select_expiry(ch, bk)
        for name in structures or STRUCTURES:
            legs = STRUCTURES[name]
            s, r, t, q = (np.array(x) for x in zip(*[l[:4] for l in legs]))
            slot = np.array([l[4] if len(l) > 4 else 0 for l in legs], np.int64)
            if slot.any() and bk not in FAR:
                continue
            exs = np.column_stack([ex, select_expiry(ch, FAR[bk]) if slot.any() else ex])
            L, entry, mid0, ml, mg, val, stale = _walk(
                e, fl["k"], cp, fl["bid"], fl["ask"], fl["delta"], ch.key, ch.start, ch.days.astype(np.int64), exs, sp,
                s.astype(np.int64), r.astype(np.int64), t.astype(np.float64), q.astype(np.int64), slot, cross, fee, H, max_gap)
            ok = np.isfinite(entry) & (ml > 0.02)
            d = pd.DataFrame({"date": ch.dates[ok], "sym": ch.sym, "struct": name, "bucket": bk,
                              "dte": (ex - ch.days)[ok], "spot": sp[ok], "entry": entry[ok], "mid0": mid0[ok],
                              "maxloss": ml[ok], "maxgain": mg[ok]})
            for h in range(H):
                d[f"pnl{h + 1}"] = val[ok, h]
            d["stale"] = stale[ok][:, :5].any(1)
            for l in range(4):
                d[f"k{l + 1}"] = fl["k"][L[ok, l]] if l < len(legs) else np.nan
            d["delta0"] = sum(s[l] * q[l] * fl["delta"][L[ok, l]] for l in range(len(legs)))
            out.append(d)
    return pd.concat(out, ignore_index=True)
