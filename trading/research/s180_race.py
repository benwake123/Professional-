"""What can a race of one year prove? Daily results of version 2 and the challenger on real quotes, 2011-2026, reshuffled in blocks of 20 days into 20,000 races of 250 days: how often does the challenger
have the higher Sharpe ratio if its edge continues as in the past, and how often if both are equally good?"""
from s179_challenger import *


def daily(level="standard"):
    W = worlds(); R = {2: [], 4: []}
    for k, (w, real, a, z) in SPAN.items():
        for v in R if real else (): e, _, _ = both(W[w], real, level, v, a, z); R[v].append(e[:z].pct_change().fillna(0))
    return pd.concat([pd.concat(R[v]) for v in R], axis=1).dropna().to_numpy()


if __name__ == "__main__":
    x = daily(); sharpe = lambda q, axis: q.mean(axis) / q.std(axis) * 252 ** .5; s = sharpe(x, 0); print(f"{len(x)} days, correlation {np.corrcoef(x.T)[0, 1]:.2f}, Sharpe ratios {s.round(2)}"); rng = np.random.default_rng(1)
    for name, lift in (("as in the past", 0.), ("both equally good", s[0] - s[1])):
        q = x + np.array([0., lift * x[:, 1].std() / 252 ** .5]); i = (rng.integers(0, len(q) - 20, (20_000, 13))[:, :, None] + np.arange(20)).reshape(20_000, -1)[:, :250]; d = np.diff(sharpe(q[i], 1), axis=1)
        print(f"{name}: the challenger wins {100 * (d > 0).mean():.0f}% of the races, the difference of the Sharpe ratios varies by {d.std():.2f}")
