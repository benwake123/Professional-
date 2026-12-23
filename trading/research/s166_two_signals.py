"""Two published index signals that were not tested yet, built exactly as described and with the published sign: (A) the earnings cycle, where returns of earnings-season months lead later months with a sign that depends on
the place in the quarter, and (B) the pressure of 60/40 funds that rebalance once their mix has drifted too far. First on the index alone, then as a tilt of the call size in the whole account. Nothing after 2022."""
import time; from v3 import *; from s144_bond_cycle import dur
def closes(until="2022-12-31"):
    X = pd.read_parquet("data/index_long.parquet"); X = X[X.date <= until]; Y = pd.read_parquet("data/r3_yields.parquet")[:until]; s = X[X.sym == "SPX"].set_index("date").close; y = Y.DGS10.dropna(); b = (-dur(y.shift(), 10) * y.diff() / 100 + y.shift() / 100 / 252).reindex(s.index).fillna(0); return s, b
def earnings_cycle(s):
    """(fast, slow) known at each close, for the next five sessions."""
    m = s.resample("ME").last().pct_change(); m.index = m.index.to_period("M"); ex = m - m.expanding(24).mean().shift(); D = s.index; per = D.to_period("M"); k = pd.Series(1, D).groupby(per).cumcount().to_numpy(); left = pd.Series(1, D).groupby(per).cumcount(ascending=False).to_numpy(); fast, slow = np.zeros(len(D)), np.zeros(len(D)); news = ex[ex.index.month.isin([1, 4, 7, 10])]
    for i, p in enumerate(per):
        q, place = (p, k[i]) if left[i] >= 3 else (p + 1, -1)          # the month in which most of the next five sessions fall
        r = q.month % 3
        if r == 2: fast[i] = ex.get(q - 1, np.nan) if place >= 0 else np.nan      # month m-1 must be over
        if r == 1 and place >= 5: fast[i] = -ex.get(q - 2, np.nan)
        n = news[news.index < q].iloc[-4:]; v = n.sum() if len(n) == 4 else np.nan
        slow[i] = v if r != 1 else (-v if place >= 5 else 0.)
    return pd.Series(fast, D).fillna(0), pd.Series(slow, D)
def rebalancing(s, b, deltas=np.arange(0, .0251, .001)):
    r = s.pct_change().fillna(0).to_numpy(); q = b.to_numpy(); out = np.zeros(len(r))
    for d in deltas:
        w = .6
        for i in range(len(r)):
            a, c = w * (1 + r[i]), (1 - w) * (1 + q[i]); w = a / (a + c); g = w - .6; out[i] += g
            if abs(g) >= d: w = .6
    rel = np.log1p(pd.Series(r, s.index)).cumsum() - np.log1p(pd.Series(q, s.index)).cumsum(); mom = sum(np.sign(rel.shift(a) - rel.shift(a + n)) for a, n in ((10, 10), (0, 21), (0, 42), (0, 63), (0, 126), (0, 252))) / 6; return -pd.Series(out / len(deltas), s.index), mom
def rank(x, n=750): return x.rolling(n, min_periods=250).rank(pct=True)
if __name__ == "__main__":
    t0 = time.time(); s, b_ = closes(); f, sl = earnings_cycle(s); th, mom = rebalancing(s, b_); F = {h: 1e4 * np.log(s.shift(-h) / s) for h in (1, 3, 5)}; Z = {"earnings cycle, fast": f, "earnings cycle, slow": sl, "earnings cycle, both": f / f.std() + sl / sl.std(), "rebalancing gap (low = stocks light)": th, "stocks against bonds, trend": mom, "rebalancing gap and trend": th / th.rolling(2500, min_periods=500).std() + mom}
    rows = []
    for nm, x in Z.items():
        for era, (a, z) in {"1965-97": ("1965", "1997"), "1998-2010": ("1998", "2010"), "2011-22": ("2011", "2022")}.items():
            v = x[a:z]; v = (v - v.mean()) / v.std(); o = {"signal": nm, "years": era}
            for h in F: y = F[h][a:z]; m = v.notna() & y.notna(); c = np.polyfit(v[m], y[m], 1)[0]; nn = m.sum() / h; o[f"next {h}: bp per sd"] = c; o[f"t{h}"] = np.corrcoef(v[m], y[m])[0, 1] * np.sqrt(nn)
            rows.append(o)
    print(pd.DataFrame(rows).round(1).to_string(index=False)); print(f"{time.time() - t0:.0f}s")
    # as a tilt of the call size: half size when the signal is in its worst third of the last three years, one and a half times in its best third
    w = World("dev"); n = len(w.D); i, left = week(w.D); on = lambda z, d: (z >= .5) & (i < 2) & (left >= 1); h3 = np.maximum(np.minimum(left, 3), 1); t, p = w.bonds(); ex = [(t.assign(units=t.units * .08 / (.0125 / .0075)), p)]; ERA["M"] = (False, "1998-01-02", "2010-12-31")
    rows = [w.row("version 3", lambda real: w.standard(real, call_on=on, call=dict(hold=h3), call_units=np.full(n, 1.667), extra=ex))]
    for nm, x in Z.items():
        k = rank(x.replace(0, np.nan) if "fast" in nm else x).reindex(w.D).to_numpy(); tilt = np.where(k > .667, 1.5, np.where(k < .333, .5, 1.)); rows.append(w.row(f"tilt by {nm}", lambda real: w.standard(real, call_on=on, call=dict(hold=h3), call_units=1.667 * tilt, extra=ex)))
        T, P = w.standard(True, call_on=on, call=dict(hold=h3)); m = ((T.kind == CALL) & (T.day0 >= w.D.searchsorted("2011"))).to_numpy(); q = P[np.arange(len(T)), (T.day1 - T.day0).to_numpy() - 1][m] / T.cost.to_numpy()[m]; g = tilt[T.day0.to_numpy()[m]]; rows[-1] |= {f"calls R at {c:g}x": 100 * q[g == c].mean() for c in (.5, 1., 1.5)}
    show(rows); print(f"{time.time() - t0:.0f}s")
