"""Cheaper exposure? 'Protected synthetic': long ATM call + short ATM put + long 10-delta put, vs calls and vs the ETF. Today's costs, 2008-2022."""
import numpy as np, pandas as pd
from optedge import config
from optedge.backtest import structures as st
from optedge.backtest.costs import modernize, spread_table
from optedge.data import chains
new = {"bull_synth_50_10": [(1, 1, .50, 1), (-1, -1, .50, 1), (1, -1, .10, 1)], "bull_synth_50_15": [(1, 1, .50, 1), (-1, -1, .50, 1), (1, -1, .15, 1)], "bull_rr_35_35_10": [(1, 1, .35, 1), (-1, -1, .35, 1), (1, -1, .10, 1)], "bull_rr_25_30_10": [(1, 1, .25, 1), (-1, -1, .30, 1), (1, -1, .10, 1)], "put_credit_50_10": [(-1, -1, .50, 1), (1, -1, .10, 1)], "put_credit_35_10": [(-1, -1, .35, 1), (1, -1, .10, 1)]}
st.STRUCTURES.update(new); eras = {"08-13": ("2008", "2013-12-31"), "14-18": ("2014", "2018-12-31"), "19-22": ("2019", "2022-12-31"), "all": ("2008", "2022-12-31")}; b = pd.read_parquet("data/bars.parquet")
for sym in ("SPY", "QQQ"):
    ch = chains.load(sym); spot = b[b.sym == sym].set_index("date").close; modernize(ch, spot, spread_table(sym)); P = st.build_panel(ch, spot, structures=list(new) + ["long_call_50", "long_call_35"], buckets=("w2", "m1", "m2"), cross=1.0, commission=0.0, fees=.05)
    P.to_parquet(f"data/panel_{sym}_synth.parquet"); x = P.drop_duplicates("date").sort_values("date").set_index("date").spot; fw = x.shift(-5) / x - 1; sr = lambda z, h=5: z.mean() / z.std() * np.sqrt(252 / h); print(f"\n{sym} ETF: " + "  ".join(f"{k} {sr(fw[a:c]):+.2f}" for k, (a, c) in eras.items())); rows = []
    for (s, k), g in P.groupby(["struct", "bucket"]):
        r = (g.pnl5 / g.maxloss).clip(-1.5, 8); rows.append({"st": s, "bk": k, **{e: sr(r[(g.date >= a) & (g.date <= c)]) for e, (a, c) in eras.items()}, "mean%": 100 * r.mean(), "sd%": 100 * r.std(), "worst%": 100 * r.min(), "skew": r.skew()})
    print(pd.DataFrame(rows).sort_values("all", ascending=False).round(2).to_string(index=False))
