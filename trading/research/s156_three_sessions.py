"""Calls bought in the first two sessions of the week and held at most three sessions, never over a weekend: neighbours in every direction, whole account at equal risk."""
import time; from bench import *; from s155_week_rule import week
if __name__ == "__main__":
    t0 = time.time(); b = Bench(); i, left = week(b.D); n = len(b.D); two = lambda z, w: (z >= .5) & (i < 2) & (left >= 1); h3 = np.maximum(np.minimum(left, 3), 1); u = np.full(n, 1.5); base = dict(call_on=two, call=dict(hold=h3), call_units=u); V = {"AS TRADED NOW": {}, "first two sessions, 3 sessions at most": base}
    V["  4 sessions at most"] = base | dict(call=dict(hold=np.maximum(np.minimum(left, 4), 1))); V["  2 sessions at most"] = base | dict(call=dict(hold=np.maximum(np.minimum(left, 2), 1))); V["  3 sessions, weekends allowed"] = base | dict(call=dict(hold=np.full(n, 3)))
    for dl in (15, 25, 30): V[f"  {dl}-delta"] = base | dict(call=dict(hold=h3, struct=dl))
    for bk, dte in (("w1", 7), ("w2", 14), ("m1", 31)): V[f"  expiry {dte} days"] = base | dict(call=dict(hold=h3, bucket=bk, dte=dte))
    for tg, sp in ((.25, .6), (.35, .6), (.75, .6), (1., .6), (99., .6), (.5, .4), (.5, .8), (.5, 99.)): V[f"  target {tg:g} stop {sp:g}"] = base | dict(call=dict(hold=h3, exits=(tg, sp)))
    for c in (.4, .6): V[f"  score from {c}"] = base | dict(call_on=lambda z, w, c=c: (z >= c) & (i < 2) & (left >= 1))
    V["  one size for every score"] = base | dict(steps=()); V["  no filter at all"] = base | dict(call_on=lambda z, w: (z >= 0) & (i < 2) & (left >= 1)); V["  middle of the week instead (3rd, 4th)"] = base | dict(call_on=lambda z, w: (z >= .5) & ((i == 2) | (i == 3)), call=dict(hold=np.full(n, 3))); V["  end of the week instead (4th, 5th)"] = base | dict(call_on=lambda z, w: (z >= .5) & (i >= 3), call=dict(hold=np.full(n, 3)))
    show([b.row(k, lambda real, v=v: b.standard(real, **v)) for k, v in V.items()]); print(f"{time.time() - t0:.0f}s")
