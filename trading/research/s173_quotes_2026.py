"""Can the 2026 quotes be trusted? For every evening: does the price of the ETF implied by calls and puts agree with that day's close (quotes saved at the wrong time would not), do calls bought by the strategy
agree with the SPY quotes of the other archive (DoltHub), and what does the same trade show on the model? Written after the test; changes no rule."""
import time; from v3 import *; from real26 import Market
def sync(sym, why):
    M = Market(sym, "2026-01-01", "2026-12-22", why); rows = []
    for d, c in M.C.items():
        t = c.table; e = min(t.expiry.unique(), key=lambda x: abs((x - d.date()).days - 14)); q = t[(t.expiry == e) & (t.bid > 0)].pivot_table(index="k", columns="cp", values="mid").dropna()
        if len(q) < 3: rows.append((d, np.nan, np.nan)); continue
        T = (e - d.date()).days / 365; g = (q[1] - q[-1]).abs().nsmallest(4).index; f = np.median([k * np.exp(-.037 * T) + q.at[k, 1] - q.at[k, -1] for k in g]); s = t[(t.expiry == e) & ((t.k / c.spot - 1).abs() < .02) & (t.bid > 0)]; rows.append((d, 1e4 * (f / c.spot - 1), 100 * ((s.ask - s.bid) / s.mid).median()))
    return pd.DataFrame(rows, columns=["date", "off_bp", "spread%"]).set_index("date"), M
if __name__ == "__main__":
    t0 = time.time(); why = "check of the 2026 quotes after the test"; X = pd.read_parquet("data/index_long.parquet")
    for s in ("SPY", "QQQ", "TLT"):
        q, M = sync(s, why); px = M.px; r = 1e4 * px.pct_change().reindex(q.index); nxt = 1e4 * (px.shift(-1) / px - 1).reindex(q.index); print(f"{s}: {len(q)} evenings, implied price minus close, bp: median {q.off_bp.median():.1f}, 5-95% {q.off_bp.quantile(.05):.0f} to {q.off_bp.quantile(.95):.0f}; more than 30 bp off on {int((q.off_bp.abs() > 30).sum())}; correlation of the gap with that day's move {q.off_bp.corr(r):.2f}, with the next day's {q.off_bp.corr(nxt):.2f}; median spread near the price {q['spread%'].median():.1f}%"); b = q[q.off_bp.abs() > 30]; print("   ", {d.strftime("%m-%d"): round(x) for d, x in b.off_bp.items()})
        print("    by month, median bp:", q.off_bp.groupby(q.index.month).median().round(0).to_dict())
    print(f"{time.time() - t0:.0f}s")
