"""Tries to break the two-engine strategy before it is frozen: costs, late entry, neighbouring settings, one ETF at a time, and a filter whose dates are scrambled (luck test)."""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "research")
from s116_account import *
from optedge.data import chains
K = dict(call_share=.0075, spread_share=.08, cap_spread=.4); LEGS = {"call_20": CALL_LEG(20), "ps_10_3": SPREAD_LEGS(10, 3)}
def shifted(sc, n): return {s: np.r_[np.full(n, -1.), v[:-n]] for s, v in sc.items()}
def scramble(sc, rng, lo):
    n = len(next(iter(sc.values()))); k = int(rng.integers(300, n - lo - 300)); return {s: np.r_[v[:lo], np.roll(v[lo:], k)] for s, v in sc.items()}
if __name__ == "__main__":
    t0 = time.time(); B = Book(); sc, d = pd.read_pickle("data/score_final.pkl"); R = panels(dates=B.dates); rows = []
    def add(nm, sc=sc, tr={}, k=K, R=R): rows.append({"test": nm, **one(B, R, sc, tr, k)})
    add("base"); add("signal one day late", shifted(sc, 1)); add("signal two days late", shifted(sc, 2))
    for c in (.4, .6): add(f"cut {c}", tr=dict(cut=c))
    add("no conviction sizing (calls x1.7 flat)", tr=dict(steps=()), k={**K, "call_share": .013})
    for dd in (15, 25, 30): add(f"calls {dd}-delta", tr=dict(call=(dd, 21, "w3")))
    add("calls 14 days", tr=dict(call=(20, 14, "w2"))); add("calls 7 days", tr=dict(call=(20, 7, "w1")))
    for ex in ((.25, .6, 5, 1), (1., .6, 5, 1), (.5, INF, 5, 1), (.5, .35, 5, 1), (.5, .6, 8, 1), (.5, .6, 5, 2), (.5, .6, 5, 3)): add(f"call exit {ex}", tr=dict(call_exit=ex))
    for s in ("SPY", "QQQ"): add(f"{s} only", tr=dict(syms=(s,)), k={**K, "call_share": .015, "spread_share": .1})
    P2 = pd.read_parquet("data/real_grid.parquet"); P2 = P2[((P2.struct == "call_20") & (P2.bucket == "w3")) | ((P2.struct == "ps_10_3") & (P2.bucket == "w1"))]
    # double costs on real quotes: take the half-spread at entry once more and the same again at every later close
    half = (P2.mid0 + P2.entry).abs(); Q2 = P2.copy(); Q2["maxloss"] += half; Q2["entry"] -= half
    for h in range(1, H + 1): Q2[f"pnl{h}"] -= 2 * half
    R2 = {k: q.drop_duplicates("date").set_index("date").reindex(B.dates) for k, q in Q2.groupby(["sym", "struct", "bucket"])}; add("double bid-ask costs", tr=dict(cost_mult=2.), R=R2); print(pd.DataFrame(rows).round(2).to_string(index=False)); print(f"{time.time() - t0:.0f}s")
    rng = np.random.default_rng(1); lo = B.dates.searchsorted("1997-01-02"); L = pd.DataFrame([one(B, R, scramble(sc, rng, lo), {}, K) for _ in range(200)]); b = rows[0]; print("\nLuck test: filter dates scrambled 200 times (same ups and downs, wrong dates)"); print(pd.DataFrame({"scrambled median": L.median(), "scrambled 95%": L.quantile(.95), "scrambled best": L.max(), "strategy": pd.Series(b)}).loc[["CAGR M", "SR M", "fall M", "CAGR R", "SR R", "fall R"]].round(2).to_string()); print("share of scrambled runs as good:", {c: float((L[c] >= b[c]).mean()) for c in ("SR M", "SR R", "CAGR M", "CAGR R")}, f"{time.time() - t0:.0f}s"); L.to_parquet("data/luck_v2.parquet")
