"""The bond engine next to the two stock engines. TLT calls bought in thirds 5, 4 and 3 sessions before the last close of the month and sold there; TLT puts bought at that close and sold five sessions later.
Model prices with the volatility 5% of the index higher than measured in 2026, to be on the careful side. Account at equal risk, 2004-2010 and 2011-2022."""
import time; from bench import *; from s146_tlt_calls import Tlt
def bond_trades(b, call=(5, 4, 3), put=(0,), share=.04, put_share=None, delta=.5, want=16, lift=.05, half=.015 / 88, leave=5, stop=None, until="2022-12-31", tgt=None):
    """Trades in the bench's format. share: part of the account per month and side, split over the entry days."""
    T = Tlt(until, lift=lift, half=half); D = b.D; pos = D.get_indexer(T.D); rows, paths = [], []; put_share = share if put_share is None else put_share
    for e in np.flatnonzero(T.last):
        for right, ins, out, sh in ((1, [e - n for n in call], e, share / max(len(call), 1)), (-1, [e + n for n in put], e + leave, put_share / max(len(put), 1))):
            for i in ins:
                if sh <= 0 or i < 0 or out >= len(T.D) or not np.isfinite(T.v[i]) or pos[i] < 0 or pos[out] < 0: continue
                lo = (T.D[out] - T.D[i]).days + 3; f = [x for x in T.fri if lo <= (x - T.D[i]).days]; exp = min(f, key=lambda x: abs((x - T.D[i]).days - want)); K = T.strike(i, exp, delta, right); h = half * T.S[i]; cost = T.price(i, K, exp, right) + h; p = np.array([max(T.price(t, K, exp, right) - h, 0.) - cost for t in range(i + 1, out + 1)]); n = len(p)
                if stop or tgt:
                    k = np.flatnonzero((p <= -(stop or 9) * cost) | (p >= (tgt or 99) * cost)); n = k[0] + 1 if len(k) else n; p = p[:n]
                x = 88. / T.S[i]; rows.append({"day0": pos[i], "day1": pos[i] + n, "sym": "TLT", "kind": CALL, "units": sh / .0075, "score": 2., "cost": 100 * cost * x, "credit": 100 * cost * x, "side": right}); paths.append(np.r_[100 * p * x, np.zeros(H - n)] if n < H else 100 * p[:H] * x)
    return pd.DataFrame(rows), np.array(paths)
if __name__ == "__main__":
    t0 = time.time(); T = Tlt(lift=.05); m = T.D[np.flatnonzero(T.last)].month; r = T.months(5, 0, delta=.5, want=16); x = pd.Series(np.log(T.S), T.D); e = np.flatnonzero(T.last); mv = pd.Series({T.D[i]: 1e4 * (x.iloc[i] - x.iloc[i - 3]) for i in e if i > 3}); fw = pd.Series({T.D[i]: 1e4 * (x.iloc[i + 5] - x.iloc[i]) for i in e if i + 5 < len(x)}); ref = lambda s: s.index.month.isin([2, 5, 8, 11])
    print("months with new 10- and 30-year bonds (Feb May Aug Nov) against the others:"); print(f"  last 3 sessions, bp: {mv[ref(mv)].mean():.0f} against {mv[~ref(mv)].mean():.0f};  first 5 sessions: {fw[ref(fw)].mean():.0f} against {fw[~ref(fw)].mean():.0f};  calls: {100 * r[ref(r)].mean():.0f}% against {100 * r[~ref(r)].mean():.0f}%")
    b = Bench(); ERA["M"] = (False, "2004-02-02", "2010-12-31"); early = lambda z, w: (z >= .5) & (w < 2); z = np.full(len(b.D), 1.)
    X = {"none": None, "calls 4%": dict(put=(), share=.04), "puts 4%": dict(call=(), share=.04), "calls 4% puts 4%": dict(share=.04), "calls 6% puts 3%": dict(share=.06, put_share=.03), "calls 6% puts 6%": dict(share=.06), "calls 9% puts 4.5%": dict(share=.09, put_share=.045), "calls 9% puts 9%": dict(share=.09), "calls 12% puts 6%": dict(share=.12, put_share=.06)}
    for nm, base in (("AS TRADED NOW", {}), ("WITH THE WEEKDAY RULE", dict(call_on=early, call_units=1.5 * z))):
        rows = []
        for k, v in X.items(): ex = [bond_trades(b, **v)] if v else []; rows.append(b.row(k, lambda real: b.standard(real, extra=[(t.drop(columns="side"), p) for t, p in ex], **base)))
        print(f"\n{nm} + bond engine (M = 2004-2010 model, R = 2011-2022)"); show(rows)
    # the bond engine alone, and how it moves with the stock engines
    ex = bond_trades(b, share=.06); t = ex[0].drop(columns="side"); o = b.row("bonds alone", lambda real: merge([(t, ex[1])])); show([o]); eA = b.account(*b.standard(True, call_on=early), "R")[0].pct_change().fillna(0); eB = b.account(*merge([(t, ex[1])]), "R")[0].pct_change().fillna(0); print("correlation of daily results, bonds against stock engines:", round(np.corrcoef(eA, eB)[0, 1], 2), "| monthly:", round(np.corrcoef(eA.resample("ME").sum(), eB.resample("ME").sum())[0, 1], 2), "| bonds in the 12 worst months of the stock engines:", round(100 * eB.resample("ME").sum()[eA.resample("ME").sum().nsmallest(12).index].mean(), 1), "%"); print(f"{time.time() - t0:.0f}s")
