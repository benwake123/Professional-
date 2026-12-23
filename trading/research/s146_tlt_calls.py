"""TLT calls into month-end, with option prices. Volatility = VXTLT times a smile calibrated on January-February 2026 (s145); bought at the ask, sold at the bid (1.5 cents either side of the middle on a 88-dollar ETF).
Moves are total returns, so the monthly dividend is not mistaken for a loss. 2004-2022."""
import sys, numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, "research")
from s145_tlt_smile import vol_index
pd.set_option("display.width", 230); HALF = .015 / 88; ERAS = (("04-10", 2004, 2010), ("11-16", 2011, 2016), ("17-22", 2017, 2022))
def smile(z, days, lift=0.): return .80 + .035 * np.clip(np.log(np.maximum(days, 3) / 6) / np.log(4), 0, 1.3) - .012 * z + .085 * z * z + lift
class Tlt:
    def __init__(self, until="2022-12-31", lift=0., half=HALF):
        A = pd.read_parquet("data/r3_assets.parquet"); a = A[(A.sym == "TLT") & (A.date <= until)].set_index("date"); self.adj = a.adj_close.astype(float); self.D = D = a.index; self.v = (vol_index("VXTLT").reindex(D).ffill(limit=5) / 100).to_numpy(); self.S = self.adj.to_numpy(); self.lift, self.half = lift, half; self.last = np.r_[D.month[1:] != D.month[:-1], False]; self.fri = [pd.Timestamp(x) for x in pd.date_range(D[0], D[-1] + pd.Timedelta(days=90), freq="W-FRI")]
    def price(self, i, K, exp, right=1):
        """Middle price of an option with strike K at the close of session i."""
        S = self.S[i]; T = max((exp - self.D[i]).days, 0) / 365
        if T <= 0: return max(right * (S - K), 0.)
        z = np.log(K / S) / (self.v[i] * np.sqrt(T)); v = self.v[i] * smile(z, T * 365, self.lift); d = np.log(S / K) / (v * np.sqrt(T)) + .5 * v * np.sqrt(T); return right * (S * norm.cdf(right * d) - K * norm.cdf(right * (d - v * np.sqrt(T))))
    def strike(self, i, exp, delta, right=1):
        S = self.S[i]; T = (exp - self.D[i]).days / 365; x = np.linspace(-3, 3, 241); v = self.v[i] * smile(x, T * 365, self.lift); K = S * np.exp(x * self.v[i] * np.sqrt(T)); d = np.log(S / K) / (v * np.sqrt(T)) + .5 * v * np.sqrt(T); dl = norm.cdf(d) if right == 1 else norm.cdf(-d); return K[np.argmin(np.abs(dl - delta))]
    def trade(self, i, j, delta, want, right=1, wing=None, target=None, stop=None):
        """Percent of the premium, bought at the close of session i, sold at session j (or earlier at target / stop, checked at each close). wing: also sell an option of this delta."""
        if not np.isfinite(self.v[i]): return np.nan
        lo = (self.D[j] - self.D[i]).days + 3; f = [x for x in self.fri if lo <= (x - self.D[i]).days]; exp = min(f, key=lambda x: abs((x - self.D[i]).days - want)); K = self.strike(i, exp, delta, right); K2 = self.strike(i, exp, wing, right) if wing else None
        val = lambda t: self.price(t, K, exp, right) - (self.price(t, K2, exp, right) if wing else 0.); h = self.half * self.S[i] * (2 if wing else 1); cost = val(i) + h
        for t in range(i + 1, j + 1):
            r = max(val(t) - h, 0.) / cost - 1
            if (target and r >= target) or (stop and r <= -stop): return r
        return r
    def months(self, enter, leave, **k): e = np.flatnonzero(self.last); return pd.Series({self.D[i]: self.trade(i - enter, i - leave, **k) for i in e if i - enter >= 0 and i - leave < len(self.D)}).dropna()
def line(r): return {"n": len(r), "avg%": 100 * r.mean(), "win%": 100 * (r > 0).mean(), "sd%": 100 * r.std(), "t": r.mean() / r.std() * np.sqrt(len(r)), "Sharpe/yr": r.mean() / r.std() * 12 ** .5, **{n: 100 * r[(r.index.year >= a) & (r.index.year <= b)].mean() for n, a, b in ERAS}}
if __name__ == "__main__":
    T = Tlt(); rv = pd.Series(np.log(T.S), T.D).diff().rolling(21).std() * 252 ** .5; g = rv.shift(-21) / T.v; print("realized volatility of the next month / VXTLT, median by era:", {n: round(float(g[(g.index.year >= a) & (g.index.year <= b)].median()), 3) for n, a, b in ERAS}); rows = []
    for n in (3, 4, 5, 7, 10):
        for dl in (.5, .35, .25):
            for w in (9, 16, 25): rows.append({"in, sessions before": n, "delta": dl, "days to expiry": w, **line(T.months(n, 0, delta=dl, want=w))})
    print("\nTLT calls, sold at the last close of the month"); print(pd.DataFrame(rows).round(2).to_string(index=False)); rows = []
    for w, wing in ((16, .25), (16, .15), (25, .25)): rows.append({"what": f"call spread 50/{int(100 * wing)}, {w} days, 5 before", **line(T.months(5, 0, delta=.5, want=w, wing=wing))})
    for dl, w in ((.5, 16), (.35, 16), (.5, 25)):
        for a, b in ((0, -5), (0, -8)): rows.append({"what": f"PUT {dl}, {w} days, month-end to {-b} after", **line(T.months(a, b, delta=dl, want=w, right=-1))})
    for tg, sp in ((.5, .6), (1., .6), (None, .6), (.5, None)): rows.append({"what": f"call .35, 16 days, 5 before, target {tg} stop {sp}", **line(T.months(5, 0, delta=.35, want=16, target=tg, stop=sp))})
    for m in (6, 9, 12, 15): rows.append({"what": f"PLACEBO: call .35, 16 days, 5 sessions ending {m} before month-end", **line(T.months(m + 5, m, delta=.35, want=16))})
    for lf in (-.04, .05, .1): rows.append({"what": f"call .35, 16 days, 5 before, volatility {lf:+.2f} x index", **line(Tlt(lift=lf).months(5, 0, delta=.35, want=16))})
    rows.append({"what": "call .35, 16 days, 5 before, double spread", **line(Tlt(half=2 * HALF).months(5, 0, delta=.35, want=16))}); print(); print(pd.DataFrame(rows).round(2).to_string(index=False))
