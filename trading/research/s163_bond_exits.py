"""Do take profits and stops help the bond calls? Bought three sessions before the last one of the month, looked at once a day, sold at the last close at the latest. Also: strike, expiry and entry day around the chosen ones."""
import sys, itertools, numpy as np, pandas as pd; from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "research"); from s146_tlt_calls import Tlt, line; pd.set_option("display.width", 220)
def one(a): nm, i, j, k, lift, half = a; T = Tlt(lift=lift, half=half); return {"what": nm, **line(T.months(i, j, **k))}
if __name__ == "__main__":
    H = .015 / 88; P = dict(delta=.5, want=16); J = [("as planned: no target, no stop", 3, 0, P, .05, H)]
    J += [(f"target {tg}, stop {sp}", 3, 0, P | dict(target=tg, stop=sp), .05, H) for tg, sp in itertools.product((None, .5, 1., 1.5, 2.), (None, .4, .5, .6, .75)) if tg or sp]
    J += [(f"delta {d}, {w} days", 3, 0, dict(delta=d, want=w), .05, H) for d in (.35, .5, .65, .8) for w in (9, 16, 25, 35)] + [(f"in {i} before, out {j} before the end", i, j, P, .05, H) for i, j in ((5, 0), (4, 0), (2, 0), (3, 1), (4, 1), (3, -1), (4, -1))]
    with ProcessPoolExecutor(12) as ex: R = pd.DataFrame(list(ex.map(one, J)))
    print(R.round(2).to_string(index=False))
