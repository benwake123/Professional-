"""Walk-forward ML on single-stock option returns. Refit every 6 months; predictions 2021-2023 are out of sample."""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "research")
from optedge import config
from optedge.backtest.evaluate import summarize
from optedge.ml.walkforward import walk_forward
t0 = time.time()
R = pd.read_parquet("data/stk_feat.parquet"); T = pd.read_parquet("data/stk_ml.parquet")
def table(st, max_rs=.12):
    t = T[(T.st == st) & (T.rs < max_rs)].copy()
    t = t.merge(R.drop(columns=["spot","rsm"]), on=["date","sid"], how="left")
    t["evvar"] = np.where(t.de <= t.dte, np.sqrt(np.clip((t.iv**2 - t.iv2.fillna(t.iv1)**2)*t.dte/365, 0, None)), 0.)   # implied earnings move
    t["ev_ratio"] = np.log(t.evvar.where(t.evvar > .005)/t.emove); t["de_c"] = t.de.clip(upper=60); t["ivrv_b"] = np.log(t.iv/t.rv21); t["dow"] = t.date.dt.dayofweek
    return t.sort_values(["date","sid","b"]).reset_index(drop=True)
drop = ["date","sid","st","cash","hs0","hs1","ml","mg","nd","nleg","g","s1","syn","exit","known_time","sym"]
def run(st, y, models=("ridge","gbm","mlp"), first=2021):
    t = table(st); X = t[[c for c in t.columns if c not in drop]].astype(float); yy = y(t)
    p = walk_forward(X, yy, t.date, first, 2023, models=models, months=6, purge=10)
    return t.join(p), yy
def report(nm, t, sign=1, x=.5):
    t = t[t.ens.notna()].copy(); fee = .007*t.nleg
    t["gr"] = sign*t.g/t.ml; t["n5"] = (sign*t.g - .5*(t.hs0+t.hs1) - 2*fee)/t.ml; t["n10"] = (sign*t.g - (t.hs0+t.hs1) - 2*fee)/t.ml
    for c in ("gr","n5","n10"): t[c] = t[c].clip(-1.5, 8)
    t["era"] = np.where(t.date <= config.STOCK_TRAIN_END, "2021", "22-23")
    q = t.groupby(["date","b"]).ens.rank(pct=True)*sign if sign > 0 else 1 - t.groupby(["date","b"]).ens.rank(pct=True); t["dec"] = np.ceil(q.clip(1e-9, 1)*10).astype(int)
    print(f"\n== {nm}  IC by era:", {f"{e}/{m}": round(g[m].rank().corr(g.gr.rank())*sign, 3) for e, g in t.groupby("era") for m in ("ridge","gbm","mlp","ens") if m in g})
    print((100*t.groupby(["era","dec"])[["gr","n5","n10"]].mean()).unstack(0).round(1).to_string())
    for rs in (.05, .08):
        s = t[(t.dec == 10) & (t.rs < rs)]
        for e, g in s.groupby("era"): k = summarize(g.n5, g.date); f = summarize(g.n10, g.date); print(f"   top decile, spread<{rs:.0%}, {e}: n={k['n']} gross {100*g.gr.mean():.1f}% | half {100*k['mean']:.1f}% (t {k['t']:.1f}) | full {100*f['mean']:.1f}% (t {f['t']:.1f})")
if __name__ == "__main__":
    st = sys.argv[1]
    t, y = run(st, lambda t: (t.g/t.ml).clip(-1, 5)); t.to_parquet(f"data/stk_pred_{st}.parquet")
    report(f"LONG {st}", t, 1); report(f"SHORT {st}", t, -1); print(f"{time.time()-t0:.0f}s, rows {len(t)}")
