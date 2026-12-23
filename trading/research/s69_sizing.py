"""Risk dial: one-year outcomes from block-bootstrapped strategy history, Kelly sizes, and the goal-seeking MDP. Development years 2008-2022."""
from research.dev_common import *
from optedge.features.regime import FRESH_MAX, classify
from optedge.mdp.sizing import SizingMDP, simulate_goal
from optedge.pricing.montecarlo import bootstrap_paths
E = eligible(D0, Spec()); ex = loyo_exit(E); eq, L = simulate(E, dates, Spec(risk=.01, cap_total=.12), ex); r = eq.pct_change().fillna(0); R = {s: classify(B[B.sym == s].set_index("date").close, cb.vix, cb.vix3m, FRESH_MAX).state for s in ("SPY", "QQQ")}
code = {"panic": 0, "dip": 1, "up": 2, "stale": 3, "down": 4}; st = pd.concat([R[s].map(code) for s in R], axis=1).min(axis=1).reindex(dates).astype(int); wk = np.arange(len(dates)) // 5; g = ((1 + r).groupby(wk).prod() - 1).to_numpy(); s = st.shift(1).fillna(2).groupby(wk).first().astype(int).to_numpy()
print("weekly result at 1% risk by market state (mean bp, sd bp, weeks):", {k: (round(1e4 * g[s == v].mean(), 1), round(1e4 * g[s == v].std()), int((s == v).sum())) for k, v in code.items()})
def year(rr, n=20000, seed=1): return bootstrap_paths(rr, 252, n, 15, seed)
rows = []; x = r.to_numpy()
for edge, cut in (("full past edge", 0.), ("half the edge", .5)):
    z = x - cut * x.mean()
    for k in (.02, .03, .04, .05, .06, .08, .10, .15, .20):
        P = np.maximum(year(z) * k / .01, -.9); W = np.cumprod(1 + P, 1); dd = (W / np.maximum.accumulate(np.concatenate([np.ones((len(W), 1)), W], 1), 1)[:, 1:] - 1).min(1); q = 100 * (W[:, -1] - 1)
        rows.append({"assume": edge, "risk/trade": f"{k:.0%}", "median yr%": np.median(q), "5% worst": np.quantile(q, .05), "95% best": np.quantile(q, .95), "P(lose)": 100 * (q < 0).mean(), "P(+100%)": 100 * (q >= 100).mean(), "P(drawdown>50%)": 100 * (dd < -.5).mean(), "P(lose half)": 100 * (q < -50).mean()})
print(pd.DataFrame(rows).round(1).to_string(index=False)); names = list(code)
for lab, cut in (("full edge", 0.), ("half edge", .5)):
    m = SizingMDP(g, s, cut); print(f"\n{lab}: Kelly risk per trade by state", dict(zip(names, m.growth()))); pol, V, xg = m.goal(2.0); W = simulate_goal(m, pol, xg); print(f"   goal MDP: best achievable P(double in a year) = {V[np.argmin(abs(xg)), 2]:.0%}; simulated {np.mean(W >= 1.99):.0%}, P(end below half) {np.mean(W < .5):.0%}, median when it fails {np.median(W[W < 1.99]):.2f}x, average risk used {pol[:, np.argmin(abs(xg)), 2].mean():.0%}")
