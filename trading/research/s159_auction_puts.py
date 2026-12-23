"""TLT puts bought a few sessions before the monthly 10-year auction and sold around it (the 30-year auction usually comes a day later). Option prices as in s146, volatility 5% of the index above the 2026 calibration. 2004-2022, nothing later.
Also the same windows in 30-year bonds from yields, 1980-2003."""
import sys, numpy as np, pandas as pd; from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "research")
from s146_tlt_calls import Tlt, line, ERAS; from s158_auctions import auctions
pd.set_option("display.width", 230)
def events(D, until="2022-12-31"):
    """Session number of every 10-year auction, and of the 30-year auction of the same week if there is one."""
    A = auctions(); A = A[(A.inflation_index_security != "Yes") & (A.auction_date <= until)]; t = A.security_term.str.extract(r"(\d+)-Year(?:\s+(\d+)-Month)?").astype(float).fillna(0); y = t[0] + t[1] / 12; g = lambda m: pd.DatetimeIndex(A[m].auction_date.drop_duplicates().sort_values()); ten, thirty = g((y > 9) & (y <= 10.1)), g(y >= 28)
    f = lambda x: np.unique(D.searchsorted(x[(x >= D[0]) & (x <= D[-1])])); return f(ten), f(thirty)
T = None
def one(a):
    global T
    nm, ev, i, j, k, lift, half = a; T = Tlt(lift=lift, half=half)
    r = pd.Series({T.D[e]: T.trade(e + i, e + j, **k) for e in ev if e + i >= 0 and e + j < len(T.D)}).dropna(); return {"what": nm, **line(r)}
if __name__ == "__main__":
    X = Tlt(); ten, thirty = events(X.D); P = dict(delta=.5, want=16, right=-1); H = .015 / 88; J = []
    for i in (-7, -6, -5, -4, -3): J += [(f"put, 10y auction, {-i} before to {'the day before' if j == -1 else 'auction day' if j == 0 else 'the day after'}", ten, i, j, P, .05, H) for j in (-1, 0, 1)]
    for i in (-6, -5, -4): J += [(f"put, 30y auction, {-i} before to auction day", thirty, i, 0, P, .05, H)]
    J += [(f"5 before to auction day, delta {d}, {w} days", ten, -5, 0, dict(delta=d, want=w, right=-1), .05, H) for d in (.35, .5, .65) for w in (9, 16, 25)]
    J += [("  same .5/16, volatility +10%, double spread", ten, -5, 0, P, .10, 2 * H), ("  same, target 100%", ten, -5, 0, P | dict(target=1.), .05, H), ("  same, stop 50%", ten, -5, 0, P | dict(stop=.5), .05, H)]
    J += [(f"PLACEBO put, {k} sessions earlier" if k < 0 else f"PLACEBO put, {k} sessions later", ten, -5 + k, k, P, .05, H) for k in (-10, -7, 7)]
    J += [(f"CALL from auction day to {j} after", ten, 0, j, dict(delta=.5, want=16), .05, H) for j in (3, 5, 7)] + [(f"CALL from the 30y auction day to {j} after", thirty, 0, j, dict(delta=.5, want=16), .05, H) for j in (3, 5)]
    with ProcessPoolExecutor(12) as ex: R = pd.DataFrame(list(ex.map(one, J)))
    print(R.round(2).to_string(index=False))
    Y = pd.read_parquet("data/r3_yields.parquet"); y = Y.DGS30.dropna()["1980":"2003"]; q = (-1e4 * (y.diff() / 100) * (1 - (1 + y.shift() / 200) ** -60) / (y.shift() / 100)).dropna(); a, b = events(q.index, "2003-12-31")
    for nm, ev in (("10-year", a), ("30-year", b)):
        for i, j in ((-6, 0), (-5, 0), (-5, -1), (-4, 0), (-3, 0)): v = np.array([q.iloc[e + i + 1:e + j + 1].sum() for e in ev if e + i >= 0]); print(f"30-year bond from yields 1980-2003, {nm} auctions, {-i} before to {j}: n={len(v)} {v.mean():+.0f} bp, t {v.mean() / v.std() * len(v) ** .5:+.1f}")
