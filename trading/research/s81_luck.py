"""How much of the result could be luck? Rebuilds the daily P&L of every simple structure x expiry x market-state rule that was in the running,
measures how different those rules really are from each other, and corrects the chosen strategy's Sharpe for picking the best of them (development years)."""
from research.dev_common import *
import json
from optedge.backtest.evaluate import deflated_sharpe, pbo
from optedge.features.regime import FRESH_MAX, classify
n = len(dates); cols, names = [], []
for s in ("SPY", "QQQ"):
    P = pd.read_parquet(f"data/panel_{s}_modern.parquet"); P = P[P.date.isin(dates)]; st = classify(B[B.sym == s].set_index("date").close, cb.vix, cb.vix3m, FRESH_MAX).state.reindex(P.date).to_numpy()
    V = np.column_stack([np.zeros(len(P))] + [(P[f"pnl{h}"] / P.maxloss).clip(-1.05, 8) for h in range(1, 6)]); V = pd.DataFrame(V).ffill(axis=1).to_numpy(); inc = np.diff(V, axis=1); pos = dates.get_indexer(P.date)
    for (k, b), ix in P.groupby(["struct", "bucket"], observed=True).indices.items():
        for nm, m in {"always": np.ones(len(ix), bool), **{q: st[ix] == q for q in ("panic", "dip", "stale", "up", "down")}}.items():
            r = np.zeros(n + 6); j = pos[ix][m]
            if len(j) < 40: continue
            for h in range(5): np.add.at(r, j + h + 1, inc[ix][m][:, h])
            cols.append(r[:n]); names.append((s, k, b, nm))
R = np.array(cols).T; ok = R.std(0) > 0; R = R[:, ok]; sr = R.mean(0) / R.std(0); wk = np.arange(n) // 5; W = np.array([np.bincount(wk, R[:, i]) for i in range(R.shape[1])]).T
C = np.corrcoef(W.T); lam = np.clip(np.linalg.eigvalsh(C), 0, None); neff = lam.sum() ** 2 / (lam ** 2).sum(); o, eq, L = show({}, D0, Spec(risk=.04, cap_total=.48)); r = eq.pct_change().dropna(); d = r.mean() / r.std(); print(f"rules rebuilt {R.shape[1]}, average correlation {(C.sum() - len(C)) / (len(C) * (len(C) - 1)):.2f}, effective number of independent rules {neff:.0f}; Sharpe across rules: sd {sr.std() * 252 ** .5:.2f}, best {sr.max() * 252 ** .5:.2f} {np.array(names, dtype=object)[ok][sr.argmax()]}; chosen {d * 252 ** .5:.2f}")
out = {"chosen_sharpe": d * 252 ** .5, "rules": int(R.shape[1]), "effective": float(neff), "sd_across": float(sr.std() * 252 ** .5), "days": len(r)}
for lab, t in (("effective", max(int(round(neff)), 2)), ("ten_times_effective", int(10 * neff)), ("all_2500", 2500)): out[f"dsr_{lab}"] = deflated_sharpe(d, len(r), r.skew(), r.kurt() + 3, t, sr.var()); print(f"  P(real Sharpe > 0) if {t} independent tries: {out[f'dsr_{lab}']:.0%}")
out["psr_no_correction"] = deflated_sharpe(d, len(r), r.skew(), r.kurt() + 3, 1, 0.); h = pd.read_parquet("data/holdout_equity.parquet").equity.pct_change().dropna(); out["holdout_psr"] = deflated_sharpe(h.mean() / h.std(), len(h), h.skew(), h.kurt() + 3, 1, 0.); print("  no correction:", round(out["psr_no_correction"], 4), "| unseen years alone (one try):", round(out["holdout_psr"], 3))
out["pbo"] = pbo(W[: len(W) // 12 * 12]); print("  probability that picking the best in-sample rule lands below the median out of sample:", round(out["pbo"], 2)); json.dump(out, open("data/luck.json", "w"), indent=1)
