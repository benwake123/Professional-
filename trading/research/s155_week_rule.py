"""The weekly rule stated in sessions of the week instead of weekdays, so that holidays are handled: bought in the first two sessions, out by the last. Whole account at equal risk. No bonds here."""
import time; from bench import *
def week(D):
    """Position of each session inside its calendar week (0 = first) and sessions left until the last one of the week."""
    w = pd.Series(1, D).groupby([D.isocalendar().year.to_numpy(), D.isocalendar().week.to_numpy()]); return w.cumcount().to_numpy(), w.cumcount(ascending=False).to_numpy()
if __name__ == "__main__":
    t0 = time.time(); b = Bench(); i, left = week(b.D); d = b.dow; end = np.maximum(left, 1); five = np.full(len(d), 5); V = {}
    for nm, on in (("Mon Tue", d < 2), ("first two sessions", i < 2), ("first session", i < 1), ("first three sessions", i < 3)):
        for hn, h in (("5 sessions", five), ("out by end of week", end), ("out one before the end", np.maximum(left - 1, 1)), ("average of both", None)):
            if h is None: continue
            V[f"{nm}, {hn}"] = dict(call_on=lambda z, w, on=on: (z >= .5) & on & (left >= 1), call=dict(hold=h), call_units=np.full(len(d), {0: 1.5}.get(0) * (2 / {"first session": 1, "first three sessions": 3}.get(nm, 2))))
    V["first two sessions, no filter, end of week"] = dict(call_on=lambda z, w: (z >= 0) & (i < 2) & (left >= 1), call=dict(hold=end), call_units=np.full(len(d), 1.)); V["first two sessions, score >= .33, end of week"] = dict(call_on=lambda z, w: (z >= .33) & (i < 2) & (left >= 1), call=dict(hold=end), call_units=np.full(len(d), 1.3)); V["first two sessions, score >= .67, end of week"] = dict(call_on=lambda z, w: (z >= .67) & (i < 2) & (left >= 1), call=dict(hold=end), call_units=np.full(len(d), 2.))
    show([b.row(k, lambda real, v=v: b.standard(real, **v)) for k, v in V.items()]); print(f"{time.time() - t0:.0f}s")
