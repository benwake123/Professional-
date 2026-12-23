"""Whole account with weekday rules, at equal risk."""
import time; from bench import *
if __name__ == "__main__":
    t0 = time.time(); b = Bench(); d = b.dow; pick = lambda *w: np.array(w, float)[np.minimum(d, 4)]; fri = np.array([4, 3, 2, 1, 5])[np.minimum(d, 4)]; thu = np.array([3, 2, 1, 5, 4])[np.minimum(d, 4)]
    V = {"as traded": {}, "calls 1.5 1.5 1 .5 .5": dict(call_units=pick(1.5, 1.5, 1, .5, .5)), "calls 2 1.5 1 .25 .25": dict(call_units=pick(2, 1.5, 1, .25, .25)), "calls Mon-Wed only": dict(call_units=pick(1.67, 1.67, 1.67, 0, 0)), "calls Mon+Tue only": dict(call_units=pick(2.5, 2.5, 0, 0, 0)), "calls Thu+Fri only": dict(call_units=pick(0, 0, 0, 2.5, 2.5)),
         "calls out by Friday, Mon-Wed": dict(call_units=pick(1.67, 1.67, 1.67, 0, 0), call=dict(hold=fri)), "calls out by Friday, Mon+Tue": dict(call_units=pick(2.5, 2.5, 0, 0, 0), call=dict(hold=fri)), "calls out by Thursday, Mon+Tue": dict(call_units=pick(2.5, 2.5, 0, 0, 0), call=dict(hold=thu)), "calls out by Thursday, Mon": dict(call_units=pick(5, 0, 0, 0, 0), call=dict(hold=thu)),
         "spreads .5 1 1 1 1.5": dict(spread_units=pick(.5, 1, 1, 1, 1.5)), "calls 1.5.. and spreads .5..1.5": dict(call_units=pick(1.5, 1.5, 1, .5, .5), spread_units=pick(.5, 1, 1, 1, 1.5)), "Thu+Fri: spreads instead of calls": dict(call_units=pick(1.67, 1.67, 1.67, 0, 0))}
    show([b.row(k, lambda real, v=v: b.standard(real, **v)) for k, v in V.items()]); print(f"{time.time() - t0:.0f}s")
