"""The challenger: version 2 plus the parts of version 3 that passed their own locked test (reports/PROTOCOL.md). Calls on any day as in version 2, but sized by the hunger of 60/40 funds instead of by score, and small
month-end trades in bonds. This script fixes its sizes so that it carries the same risk as version 2, and shows both side by side in every year. All years were seen by now: this is no test, only live practice trading is one."""
import time; from s176_all_years import *
LV4 = {"careful": (.0055, .05, .25, .03, .012), "standard": (.0105, .08, .4, .06, .024), "aggressive": (.017, .1, .5, .09, .036)}      # call per unit, margin per spread, cap of all spreads, bond calls, bond puts
def both(w, real, level, v, a, z, lv=None):
    """(daily account values, trades, use) of version 2 or 4 from day a to z."""
    if v == 2: call, spread, cap, _ = LV[2][level]; T, P = w.standard(real)
    else:
        call, spread, cap, up, down = (lv or LV4)[level]; t, p = w.bonds(); ex = [(t.assign(units=t.units * np.where(t.right > 0, up, down) / (call / .0075)).drop(columns=["right", "strike", "expiry", "iv"], errors="ignore"), p)]; T, P = w.standard(real, call_units=w.size, steps=(), extra=ex)
    i0, i1 = w.D.searchsorted(a), min(w.D.searchsorted(z, "right") + 12, len(w.D)); m = ((T.day0 >= i0) & (T.day0 < w.D.searchsorted(z, "right")) & (T.day1 < i1)).to_numpy(); t = T[m].copy(); t["day0"] -= i0; t["day1"] -= i0; return simulate(t.reset_index(drop=True), P[m], w.D[i0:i1], start=1e5, call_share=call, spread_share=spread, cap_premium=.45, cap_spread=cap, cap_total=.95, stretch=3.)
SPAN = {"model": ("dev", False, "2004-02-02", "2010-12-31"), "design": ("dev", True, "2011-01-03", "2022-12-23"), "unseen": ("2023", True, "2023-01-03", "2025-12-23"), "y2026": ("2026", True, "2026-01-02", "2026-12-21")}
def row(W, level, v, lv=None):
    o = {"level": level, "version": v}; R = []
    for k, (w, real, a, z) in SPAN.items(): e, X, _ = both(W[w], real, level, v, a, z, lv); s = stats(e, X); o |= {f"CAGR {k}": 100 * s["CAGR"], f"SR {k}": s["Sharpe"], f"fall {k}": 100 * s["maxdd"]}; R.append(e.pct_change().fillna(0)) if k != "model" else None
    r = pd.concat(R); q = (1 + r).cumprod(); return o | {"vol 11-26": 100 * r.std() * 252 ** .5, "SR 11-26": r.mean() / r.std() * 252 ** .5, "CAGR 11-26": 100 * (q.iloc[-1] ** (252 / len(q)) - 1), "fall 11-26": 100 * (q / q.cummax() - 1).min()}
if __name__ == "__main__":
    t0 = time.time(); W = worlds(); show([row(W, lv, v) for lv in LV4 for v in (2, 4)]); print(f"{time.time() - t0:.0f}s")
    for v in (2, 4):
        y = {}
        for k, (w, real, a, z) in SPAN.items(): e, X, _ = both(W[w], real, "standard", v, a, z); q = e.resample("YE").last(); y |= {d.year: round(100 * (x / p - 1)) for d, x, p in zip(q.index, q, np.r_[1e5, q.to_numpy()[:-1]]) if d.year <= int(z[:4])}
        print("version", v, y)
