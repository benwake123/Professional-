"""Before freezing version 3: use the days on which 60/40 funds are short of stocks for more than size? More entry days, longer holds, IWM as a third ETF, no put spreads. Whole account at equal risk, development years only."""
import time; from v3 import *; from joblib import Parallel, delayed
ERA["M"] = (False, "2004-02-02", "2010-12-31")
def job(names):
    w = World("dev"); D = w.D; i, left = week(D); on = w.size > 1; h3 = np.maximum(np.minimum(left, 3), 1); early = (i < 2) & (left >= 1); t, p = w.bonds(); ex = [(t.assign(units=t.units * np.where(t.right > 0, .10, .04)).drop(columns="right"), p)]; out = []; have = [s for s in ("SPY", "QQQ", "IWM") if s in w.sc]
    for nm, o in names:
        day = early | (on & (left >= 1) & (i < o["days"])) if "days" in o else early; hold = np.where(on, o["hold"], h3) if "hold" in o else h3; hold = np.where(on & (left > 0), np.minimum(np.maximum(left, 1), 5), h3) if o.get("week") else hold; cut = o.get("cut", .5); lam = 1.9 / .75
        out.append(w.row(nm, lambda real: w.standard(real, call_on=lambda z, d: ((z >= .5) | (on & (z >= cut))) & day, call=dict(hold=hold), call_units=lam * (np.where(on, o.get("up", 2.), 1.)), steps=(), spread_units=o.get("spreads", 1.), extra=ex, syms=tuple(o.get("syms", ("SPY", "QQQ"))))) | {"etfs": len(have)})
    return out
G = [("version 3 as planned", {}), ("hungry: also the 3rd session of the week", dict(days=3)), ("hungry: any session but the last of the week", dict(days=9)), ("hungry: any but the last, size x1.5", dict(days=9, up=1.5)), ("hungry: keep to the end of the week", dict(week=1)), ("hungry: keep five sessions, over the weekend", dict(hold=5)), ("hungry: keep four sessions", dict(hold=4)), ("hungry: score from 0.33", dict(cut=.33)), ("hungry: whatever the score", dict(cut=0.)), ("no put spreads", dict(spreads=0.)), ("half the put spreads", dict(spreads=.5)), ("put spreads x1.5", dict(spreads=1.5))]
if __name__ == "__main__":
    t0 = time.time(); print("scores for", list(World("dev").sc)); x = pd.read_pickle("data/score_final.pkl"); print(type(x), list(x[0]) if isinstance(x, tuple) else ""); R = [r for p in Parallel(12)(delayed(job)([g]) for g in G) for r in p]; show(R); print(f"{time.time() - t0:.0f}s")
