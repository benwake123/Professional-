"""How much of the bond engine survives dearer options and other choices. Calls bought before month-end, sold at the last close. Volatility lift = addition to the ratio of option volatility to VXTLT measured in 2026 (0.83 at the money)."""
import numpy as np, pandas as pd; from s146_tlt_calls import Tlt, line, HALF
from concurrent.futures import ProcessPoolExecutor
def job(a):
    nm, lift, half, ins, dl, w = a; T = Tlt(lift=lift, half=half); r = sum(T.months(n, 0, delta=dl, want=w) for n in ins) / len(ins); return {"what": nm, **line(r)}
if __name__ == "__main__":
    pd.set_option("display.width", 220); J = [(f"in {'/'.join(map(str, n))} before, delta .50, 16 days, lift {l:+.2f}", l, HALF, n, .5, 16) for n in ((3,), (4, 3), (5, 4, 3)) for l in (0., .05, .1, .15)] + [("in 3, delta .50, 25 days, lift +0.05", .05, HALF, (3,), .5, 25), ("in 3, delta .50, 9 days, lift +0.05", .05, HALF, (3,), .5, 9), ("in 3, delta .35, 16 days, lift +0.05", .05, HALF, (3,), .35, 16), ("in 3, delta .65, 16 days, lift +0.05", .05, HALF, (3,), .65, 16), ("in 4/3, lift +0.05, double spread", .05, 2 * HALF, (4, 3), .5, 16), ("in 4/3, lift +0.10, double spread", .1, 2 * HALF, (4, 3), .5, 16)]
    with ProcessPoolExecutor(8) as ex: print(pd.DataFrame(ex.map(job, J)).round(2).to_string(index=False))
