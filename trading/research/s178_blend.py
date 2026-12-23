"""After the test: the filter score and the hunger of 60/40 funds blended into one number that decides everything (which engine, what size), against using hunger for the size only. All years, real quotes since 2011; not a proof."""
import time; from s176_all_years import *
def blended(w, a):
    """Percentile of (1-a) x score + a x hunger within the last 750 sessions, per ETF; -1 where there is no score."""
    h = w.hunger.reindex(w.D).to_numpy(); out = {}
    for s, v in w.sc.items(): x = np.where(v >= 0, (1 - a) * v + a * np.nan_to_num(h, nan=.5), np.nan); r = pd.Series(x, w.D).rolling(750, min_periods=250).rank(pct=True).to_numpy(); out[s] = np.where(np.isfinite(r), r, np.where(v >= 0, x, -1.))
    return out
def warm(W):
    """The files of 2023-2025 and 2026 hold scores of those years only; put the earlier ones in front so that the ranks have a past."""
    past = {s: pd.Series(W["dev"].sc[s], W["dev"].D) for s in W["dev"].sc}; mid = {s: pd.Series(W["2023"].sc[s], W["2023"].D) for s in W["dev"].sc}
    for k in ("2023", "2026"):
        for s in W[k].sc:
            v = pd.Series(W[k].sc[s], W[k].D); q = past[s].where(past[s] >= 0).reindex(v.index)
            if k == "2026": q = q.combine_first(mid[s].where(mid[s] >= 0).reindex(v.index))
            W[k].sc[s] = v.where(v >= 0).combine_first(q).fillna(-1.).to_numpy()
    return W
def job(names):
    W = warm(worlds()); old = {k: w.sc for k, w in W.items()}; out = []
    for nm, o in names:
        for k, w in W.items(): w.sc = blended(w, o["a"]) if o.get("a") else old[k]
        out.append(line(nm, o, W))
    return out
G = [("version 2", {}), ("v2, size gap2", dict(size="gap2"))] + [(f"blend {a:.0%}, size {s}{', bonds 5/2%' if b else ''}", dict(a=a, size=s, bonds=(.05, .02) if b else (0, 0))) for a in (.25, .5, .75, 1.) for s in ("score", "one", "gap2") for b in (0, 1) if not (b and s == "one")] + [("v2, bonds 5/2%", dict(bonds=(.05, .02))), ("v2, bonds 3/1.5%", dict(bonds=(.03, .015))), ("v2 calls, size gap2, bonds 3/1.5%", dict(size="gap2", bonds=(.03, .015)))]
if __name__ == "__main__": t0 = time.time(); parts = [G[k::14] for k in range(14)]; R = {r["variant"]: r for p in Parallel(14)(delayed(job)(p) for p in parts) for r in p}; D = pd.DataFrame([R[g[0]] for g in G]); pd.set_option("display.width", 250); print(D.round({c: 2 for c in D.columns[1:8]} | {c: 0 for c in D.columns[8:12]} | {"size": 2}).to_string(index=False)); print(f"{time.time() - t0:.0f}s")
