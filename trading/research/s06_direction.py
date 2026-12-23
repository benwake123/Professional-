"""Do classic timing signals predict 5-day index returns? Discover pre-2008, confirm 2008-2018."""
import numpy as np, pandas as pd
from optedge.features.price import price_features
L = pd.read_parquet("data/index_long.parquet")
vix = L[L.sym == "VIX"].set_index("date").close
def sigs(f, v):
    v = v.reindex(f.index)
    vr = v / v.rolling(10).mean()
    return {
        "always long": f.r1.notna(),
        "above MA200": f.ma200 > 0, "below MA200": f.ma200 < 0, "golden cross": f.golden > 0,
        "20d breakout high": f.dd20 >= -1e-9, "20d breakdown low": f.up20 <= 1e-9,
        "12-1 momentum > 0": f.mom_12_1 > 0,
        "RSI2<10": f.rsi2 < 10, "RSI2<10 & >MA200": (f.rsi2 < 10) & (f.ma200 > 0), "RSI2<10 & <MA200": (f.rsi2 < 10) & (f.ma200 < 0),
        "RSI2<5 & >MA200": (f.rsi2 < 5) & (f.ma200 > 0), "RSI2>90": f.rsi2 > 90, "RSI2>95 & <MA200": (f.rsi2 > 95) & (f.ma200 < 0),
        "IBS<.15": f.ibs < .15, "IBS<.15 & >MA200": (f.ibs < .15) & (f.ma200 > 0), "IBS>.85": f.ibs > .85,
        "3+ down days": f.streak <= -3, "z5<-1.5": f.z5 < -1.5, "z5>1.5": f.z5 > 1.5,
        "below BB20 & >MA200": (f.bb20 < -2) & (f.ma200 > 0),
        "VIX>10% over MA10": vr > 1.10, "VIX>20% over MA10": vr > 1.20, "VIX<-10% under MA10": vr < .90,
        "VIX spike & RSI2<15": (vr > 1.10) & (f.rsi2 < 15),
    }
rows = []
for s in ("SPX", "NDX", "RUT"):
    d = L[L.sym == s].set_index("date").sort_index(); d = d[~d.index.duplicated()]
    f = price_features(d.open.where(d.open > 0, d.close), d.high, d.low, d.close, d.close)
    fwd = (np.log(d.close).shift(-5) - np.log(d.close)) * 100
    sd = f.cc21 / 252**.5 * 5**.5 * 100
    for nm, m in sigs(f, vix).items():
        for lab, a, b in (("pre08", "1962-01-01" if "VIX" not in nm else "1990-01-01", "2007-12-31"), ("08-18", "2008-01-01", "2018-12-31")):
            w = (f.index >= a) & (f.index <= b) & fwd.notna() & sd.notna()
            x, base = fwd[w & m.reindex(f.index).fillna(False)], fwd[w].mean()
            if len(x) < 25: continue
            z = (x / sd[x.index])
            rows.append((nm, s, lab, len(x), x.mean() - base, (z.mean() - (fwd[w] / sd[w]).mean()) / z.std() * np.sqrt(len(x) / 2.5)))
T = pd.DataFrame(rows, columns=["signal", "idx", "era", "n", "excess5d%", "t"]).pivot(index="signal", columns=["idx", "era"], values=["excess5d%", "t"])
o = list(sigs(f, vix))
E1 = T["excess5d%"].reindex(o); E2 = T["t"].reindex(o)
print("EXCESS 5-day return over always-long, %"); print(E1.round(2).to_string()); print("\nt-stats (overlap adjusted)"); print(E2.round(1).to_string())
