"""Take profit and stop of the early-week calls: is there a pair whose take profit is larger than its stop and that is as good as +50% / -60%? Whole account at equal risk, development years; without bonds."""
import time, itertools; from bench import *; from s155_week_rule import week; from joblib import Parallel, delayed
PAIRS = [(t, s) for t in (.4, .5, .6, .75, 1.) for s in (.3, .4, .5, .6, .7)]
def job(ps):
    b = Bench(); i, left = week(b.D); n = len(b.D); base = dict(call_on=lambda z, w: (z >= .5) & (i < 2) & (left >= 1), call_units=np.full(n, 1.5)); h = np.maximum(np.minimum(left, 3), 1); out = []
    for t, s in ps:
        r = b.row(f"target {t:.0%} stop {s:.0%}", lambda real: b.standard(real, **base, call=dict(hold=h, exits=(t, s))))
        for real, nm in ((True, "R"), (False, "M")): T, P = b.standard(real, **base, call=dict(hold=h, exits=(t, s))); m = (T.kind == CALL).to_numpy() & (T.day0 >= b.D.searchsorted("2011-01-03" if real else "1998-01-02")).to_numpy() & (T.day0 < b.D.searchsorted("2022-12-24" if real else "2011-01-01")).to_numpy(); x = P[np.arange(len(T)), (T.day1 - T.day0).to_numpy() - 1][m] / T.cost.to_numpy()[m]; r |= {f"call avg% {nm}": 100 * x.mean(), f"call win% {nm}": 100 * (x > 0).mean()}
        out.append(r)
    return out
if __name__ == "__main__":
    t0 = time.time(); R = [r for p in Parallel(9)(delayed(job)(PAIRS[k::9]) for k in range(9)) for r in p]; D = pd.DataFrame(R).set_index("variant").loc[[f"target {t:.0%} stop {s:.0%}" for t, s in PAIRS]].reset_index(); D["both"] = .5 * (D["SR M"] + D["SR R"]); show(D); print(f"{time.time() - t0:.0f}s")
