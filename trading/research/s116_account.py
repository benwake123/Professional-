"""Which spread, how much margin? Whole-account results for every spread type and cap. Score 1997-2010 on model quotes, 2011-2022 on real quotes. Writes data/score_final.pkl (gate with SKEW lagged one day)."""
import sys, time, itertools, numpy as np, pandas as pd
sys.path.insert(0, "research")
from v2 import *; import s109_gate_variants as g
from joblib import Parallel, delayed
pd.set_option("display.width", 240); FIVE = ("gbm", "gbm_small", "trees", "ridge", "logit")
def score_all(until="2022-12-31", syms=("SPY", "QQQ")):
    T, _, D = g.data(syms, until); W = g.walk(D, "call", FIVE, years=range(1994, int(until[:4]) + 1)); D["s"] = np.nan
    for s in syms: k = D.sym == s; w = W[k]; D.loc[k, "s"] = pd.concat([w[c].rolling(750, min_periods=250).rank(pct=True) for c in w], axis=1).mean(axis=1).rolling(750, min_periods=250).rank(pct=True)
    return D
PER = ((False, "1997-01-02", "2010-12-31"), (True, "2011-01-03", "2022-12-23"))
def one(B, R, sc, tr, k):
    out = {}
    for real, a, b in PER:
        T, P = trades(B, sc, real, panel=R, first=a, last=b, **tr); D = B.dates; i0, i1 = D.searchsorted(a), D.searchsorted(b, "right"); T["day0"] -= i0; T["day1"] -= i0; e, X, U = simulate(T, P, D[i0:i1 + 12], start=100_000., **k); s = stats(e, X); t = " R" if real else " M"; out |= {"CAGR" + t: 100 * s["CAGR"], "SR" + t: s["Sharpe"], "fall" + t: 100 * s["maxdd"], "day" + t: 100 * s["worst_day"], "win" + t: 100 * s["win"], "lose yrs" + t: s["losing years"], ">=100" + t: s["years>=100%"]}
    return out
if __name__ == "__main__":
    t0 = time.time(); B = Book(); D = score_all(); sc = scores(D, "s", B.dates); pd.to_pickle((sc, B.dates), "data/score_final.pkl"); R = panels(dates=B.dates); print(f"gate {time.time() - t0:.0f}s"); rows = []
    for (ab, dte, bk), ex in itertools.product((((10, 3), 7, "w1"), ((12, 4), 7, "w1"), ((15, 5), 7, "w1"), ((15, 5), 14, "w2"), ((20, 5), 7, "w1"), ((20, 5), 14, "w2"), ((20, 5), 21, "w3"), ((25, 10), 14, "w2")), ((.9, 2., 10, 1), (.9, INF, 10, 1), (.5, 2., 10, 1), (.75, 1.5, 10, 1))): rows.append({"spread": f"{ab[0]}/{ab[1]} {dte}d", "target": ex[0], "stop": ex[1], **one(B, R, sc, dict(spread=(ab, dte, bk), spread_exit=ex), dict(call_share=.0075, spread_share=.06, cap_spread=.4))})
    A = pd.DataFrame(rows); print("Calls 0.75% per unit + one spread type, 6% margin each, at most 40% in spreads. M = model 1997-2010, R = real 2011-2022"); print(A.round(2).to_string(index=False)); print(f"{time.time() - t0:.0f}s")
    rows = [{"calls": c, "each": s, "cap": k, **one(B, R, sc, {}, dict(call_share=c, spread_share=s, cap_spread=k))} for c in (.005, .0075, .01) for s, k in ((.05, .3), (.05, .4), (.08, .4), (.08, .5), (.1, .6))]; print("\n10/3 7-day spread: size and cap"); print(pd.DataFrame(rows).round(2).to_string(index=False)); print(f"{time.time() - t0:.0f}s")
