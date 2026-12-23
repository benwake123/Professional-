"""What to do on Thursdays and Fridays, and how much of each engine. Whole account at equal risk."""
import time; from bench import *
if __name__ == "__main__":
    t0 = time.time(); b = Bench(); d = b.dow; pick = lambda *w: np.array(w, float)[np.minimum(d, 4)]; fri = np.array([4, 3, 2, 1, 5])[np.minimum(d, 4)]; thu = np.array([3, 2, 1, 5, 4])[np.minimum(d, 4)]
    early = lambda n: (lambda z, w: (z >= .5) & (w < n)); rest = lambda n: (lambda z, w: (z < .5) | (w >= n)); always = lambda z, w: z >= 0; half = np.full(len(d), .5)
    V = {"as traded": {}, "calls Mon-Wed, spreads low score": dict(call_on=early(3)), "calls Mon-Wed, spreads low score or Thu+Fri": dict(call_on=early(3), spread_on=rest(3)), "calls Mon-Wed, spreads every day": dict(call_on=early(3), spread_on=always), "calls Mon+Tue, spreads low score": dict(call_on=early(2)), "calls Mon+Tue, spreads other days": dict(call_on=early(2), spread_on=rest(2)), "calls Mon+Tue, spreads every day": dict(call_on=early(2), spread_on=always),
         "calls Mon-Wed out Fri, spreads every day": dict(call_on=early(3), call=dict(hold=fri), spread_on=always), "calls Mon+Tue out Fri, spreads every day": dict(call_on=early(2), call=dict(hold=fri), spread_on=always), "calls Mon+Tue out Thu, spreads every day": dict(call_on=early(2), call=dict(hold=thu), spread_on=always), "all days, spreads every day": dict(spread_on=always)}
    for u, nm in ((1., "calls x1"), (1.67, "calls x1.67"), (2.5, "calls x2.5")):
        print(f"\n{nm}, spreads 8% each, at most 40%"); show([b.row(k, lambda real, v=v: b.standard(real, **v, call_units=np.full(len(d), u))) for k, v in V.items() if not (k == "as traded" and u > 1)])
    print(f"{time.time() - t0:.0f}s")
