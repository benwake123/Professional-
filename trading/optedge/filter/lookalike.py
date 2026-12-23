"""What happened to this exact trade after days that looked like today?

Every past day since the mid 1990s gets a weight for how much it resembled today. What the market did next is replayed from today's price,
in units of implied volatility, and today's contracts are re-priced at each close with the same model the backtest uses, starting from
their real quotes. The strategy's own target, stop and time limit then decide how each replay ends.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit, prange

from ..backtest.costs import DELTA_EDGES, DTE_EDGES
from ..backtest.fast import Tape, _iv, _leg, _n, _smile

LOOK = {"score": 2.0, "vix": 1.0, "vix_63ma": 1.0, "vrp": 1.0, "z5": 1.0, "z21": 1.0, "trend": 1.0}      # what makes two days alike, and how much it counts
NEAR = 1000                                                        # days that get any weight; fewer make the odds jump around for no reason (checked on 2000-2022)
SHOWN = 180                                                        # paths handed to the picture
FEE = .0005                                                        # $0.05 per contract, per share


@njit(cache=True)
def _value(S, T, r, atm, b, c, co, sp, de, te, K, side, right, qty, off):
    """What closing the trade pays per share: every leg crosses its spread. `off` = today's quoted volatility minus the model's, kept for the whole life of the trade."""
    tot = 0.
    for l in range(K.size):
        if T <= 0: tot += side[l] * qty[l] * max(right[l] * (S - K[l]), 0.); continue
        F = S * math.exp((r - co[3, 4]) * T); iv = max(_iv(K[l], F, T, atm, b, c, co) + off[l], .02); s = iv * math.sqrt(T); d1 = (math.log(F / K[l]) + .5 * s * s) / s; cp = right[l]
        mid = max(math.exp(-r * T) * cp * (F * _n(cp * d1) - K[l] * _n(cp * (d1 - s))), 1e-4); _, hs = _leg(S, K[l], T, r, iv, 0., 0., co, cp, sp, de, te); tot += side[l] * qty[l] * (mid - side[l] * min(hs, .5 * mid)) - FEE * qty[l]
    return tot


@njit(parallel=True, cache=True)
def _replay(t, js, P, LV, HT, GAP, M5, TR, sk, r, co, sp, de, te, S0, K, side, right, qty, off, left, entry):
    """P&L per share and price path of the trade after each past day js, at the closes of the next `left.size` sessions. left = days to expiry at each of them."""
    H = left.size; V = np.full((js.size, H), np.nan); X = np.full((js.size, H), np.nan)
    for a in prange(js.size):
        j = js[a]; k = min(max(math.exp(LV[t, 3] - LV[j, 3]), .3), 3.3)
        for h in range(H):
            i = j + h + 1; S = S0 * math.exp(k * math.log(P[i, 3] / P[j, 3])); lv = LV[t, 3] + LV[i, 3] - LV[j, 3]; m5 = M5[t] + M5[i] - M5[j]; T = left[h] / 365
            atm, b, c = _smile(co, lv, HT[t, 3] + HT[i, 3] - HT[j, 3], min(max(GAP[t] + GAP[i] - GAP[j], -2.), 1.5), lv - m5, sk, min(max(TR[t] + TR[i] - TR[j], -2.5), 2.5), max(T, 1 / 730)); X[a, h] = S; V[a, h] = entry + _value(S, T, r, atm, b, c, co, sp, de, te, K, side, right, qty, off)
    return V, X


@njit(cache=True)
def _sheet(t, LV, HT, GAP, M5, TR, sk, r, co, sp, de, te, S0, K, side, right, qty, off, left, entry, moves, resp):
    """P&L per share on a grid of price moves and sessions ahead, with volatility moving the way it did in the replays (resp = level, slope, bend per session)."""
    H = left.size; out = np.full((H, moves.size), np.nan)
    for h in range(H):
        T = left[h] / 365
        for m in range(moves.size):
            d = min(max(resp[h, 0] + resp[h, 1] * moves[m] + resp[h, 2] * moves[m] ** 2, -.6), 1.2); lv = LV[t, 3] + d; atm, b, c = _smile(co, lv, HT[t, 3] + d, GAP[t], lv - M5[t] - .35 * d * min(h, 5) / 5, sk, TR[t], max(T, 1 / 730)); out[h, m] = entry + _value(S0 * math.exp(moves[m]), T, r, atm, b, c, co, sp, de, te, K, side, right, qty, off)
    return out


def alike(look: pd.DataFrame, t: int, H: int, near: int = NEAR) -> tuple[np.ndarray, np.ndarray]:
    """(past days, weights) for row t: standardised distance, weight falling to zero at the `near`-th closest day. Only days whose next H sessions had happened by then."""
    Z = look.to_numpy(float); Z = (Z - Z[t]) / np.nanstd(Z[: t + 1], axis=0) * np.array([LOOK[c] for c in look]); d = np.sqrt(np.nanmean(Z[: max(t - H, 0)] ** 2, axis=1)); ok = np.isfinite(Z[: max(t - H, 0)]).all(1); d[~ok] = np.inf; k = min(near, int(ok.sum()))
    if k < 60: raise ValueError("Not enough history to compare today with.")
    j = np.argpartition(d, k - 1)[:k]; j = j[np.argsort(d[j])]; w = (1 - (d[j] / max(d[j[-1]] * 1.0001, 1e-9)) ** 3) ** 3; return j, w / w.sum()


def finish(V: np.ndarray, unit: float, target: float, stop: float, sessions: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the exit rules at each close: (outcome 1 target, -1 stop, 0 time, session it ended, result as a share of `unit`)."""
    s = V / unit; H = min(sessions, s.shape[1]); up, dn = s[:, :H] >= target, s[:, :H] <= -stop; hit = up | dn; end = np.where(hit.any(1), hit.argmax(1), H - 1); a = np.arange(len(s)); return np.where(up[a, end], 1, np.where(dn[a, end], -1, 0)), end + 1, s[a, end]


@dataclass
class Trade:
    """The trade to replay, per share: legs with strike, right, side, qty and iv (from the live quotes), entry cash flow and the unit its target and stop are measured in."""
    legs: list[dict]
    entry: float
    unit: float
    target: float
    stop: float
    left: np.ndarray                     # calendar days to expiry at the next closes, one per session it may still be held
    now: float = 0.                      # result so far, share of unit


def forecast(tape: Tape, look: pd.DataFrame, t: int, spot: float, tr: Trade, shown: int = SHOWN, grid: int = 57) -> dict:
    """Odds and paths for one trade from row t of the tape onwards."""
    H = len(tr.left); js, w = alike(look, t, H); good = np.isfinite(tape.LV[js, 3]) & np.isfinite(tape.LV[js + H, 3]) & np.isfinite(tape.GAP[js + H]) & np.isfinite(tape.GAP[js]) & np.isfinite(tape.M5[js]); js, w = js[good], w[good] / w[good].sum()
    K, side, right, qty = (np.array([float(g[k]) for g in tr.legs]) for k in ("strike", "side", "right", "qty")); r, sk, co, sp = float(tape.r[t]), float(tape.SK[t]), tape.co, tape.sp; de, te = DELTA_EDGES, DTE_EDGES.astype(float); T0 = max(tr.legs[0]["days"], .5) / 365
    atm, b, c = _smile(co, tape.LV[t, 3], tape.HT[t, 3], tape.GAP[t], tape.LV[t, 3] - tape.M5[t], sk, tape.TR[t], T0); F = spot * math.exp((r - co[3, 4]) * T0); off = np.array([np.clip(g["iv"] - _iv(g["strike"], F, T0, atm, b, c, co), -.15, .15) if np.isfinite(g.get("iv", np.nan)) else 0. for g in tr.legs]); left = np.asarray(tr.left, float)
    V, X = _replay(t, js, tape.P, tape.LV, tape.HT, tape.GAP, tape.M5, tape.TR, sk, r, co, sp, de, te, spot, K, side, right, qty, off, left, tr.entry); out, end, res = finish(V, tr.unit, tr.target, tr.stop, H); mean = lambda x: float((w * x).sum())
    move = np.log(X / spot); lv = tape.LV[js[:, None] + np.arange(1, H + 1), 3] - tape.LV[js, 3][:, None]; resp = np.zeros((H, 3))
    for h in range(H): A = np.column_stack([np.ones(len(js)), move[:, h], move[:, h] ** 2]); resp[h] = np.linalg.solve(A.T @ (A * w[:, None]) + 1e-10 * np.eye(3), A.T @ (w * lv[:, h]))
    wide = float(np.sqrt((w * move[:, -1] ** 2).sum())); x = np.linspace(-3.0 * wide, 3.0 * wide, grid); S = _sheet(t, tape.LV, tape.HT, tape.GAP, tape.M5, tape.TR, sk, r, co, sp, de, te, spot, K, side, right, qty, off, np.r_[tr.legs[0]["days"], left], tr.entry, x, np.vstack([np.zeros(3), resp])) / tr.unit
    o = np.concatenate([(k := np.flatnonzero(out == v))[np.argsort(-w[k])][: int(round(shown * mean(out == v)))] for v in (1, -1, 0)]); fan = []       # the closest days of each kind of ending, in the proportions of the odds
    for h in range(H): held = np.where(end <= h + 1, res, V[:, h] / tr.unit); i = np.argsort(held); q = np.cumsum(w[i]); fan.append([round(float(held[i][min(np.searchsorted(q, p), len(i) - 1)]), 4) for p in (.05, .25, .5, .75, .95)])
    return {"days": int(len(js)), "since": str(tape.dates[js.min()].date()), "p_target": mean(out == 1), "p_stop": mean(out == -1), "p_time": mean(out == 0), "p_win": mean(res > 0), "expected": mean(res), "held": mean(end), "fan": fan, "spot": float(spot), "now": tr.now, "target": tr.target, "stop": tr.stop,
            "grid": {"price": np.round(spot * np.exp(x), 2).tolist(), "value": np.round(np.clip(S, -12, 12), 4).tolist()}, "paths": [{"day": str(tape.dates[js[i]].date()), "price": np.round(X[i, : end[i]], 2).tolist(), "value": np.round(np.clip(V[i, : end[i]] / tr.unit, -12, 12), 4).tolist(), "end": int(end[i]), "out": int(out[i]), "result": round(float(res[i]), 4)} for i in o]}
