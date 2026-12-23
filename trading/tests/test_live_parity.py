"""What trades must be what was tested. The running filter has to reproduce the frozen scores of the locked 2026 test, and the live code has to pick the contracts,
prices and results that the backtest found in real option quotes. Needs the research data folder; skipped without it."""
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from optedge import config
from optedge.filter.brain import Brain
from optedge.live import desk
from optedge.live.clock import ET
from optedge.live.quotes import Chain, Prices, clean
from optedge.rules import CALLS, SPREADS

pytestmark = pytest.mark.skipif(not (config.DATA / "real_dry.parquet").exists(), reason="research data not downloaded")
COLS = ["sym", "date", "open", "high", "low", "close"]


def research_history(until: str) -> pd.DataFrame:
    """The research tables in the shape the live system stores."""
    d = config.DATA; flat = lambda s, x: pd.DataFrame({"sym": s, "date": x.index, "open": x, "high": x, "low": x, "close": x}).dropna(); I = pd.read_parquet(d / "index_long.parquet"); E = pd.read_parquet(d / "etf_ohlc.parquet"); C = pd.read_parquet(d / "cboe.parquet"); V = pd.read_parquet(d / "vxn_full.parquet")
    t = pd.concat([I[I.sym.isin(["SPX", "NDX"])][COLS], flat("VIX", C.vix), E[E.sym.isin(["SPY", "QQQ"])][COLS], flat("VIX3M", C.vix3m), flat("SKEW", C["skew"]), flat("VXN", V.vxn), flat("RATE", pd.read_parquet(d / "treasury.parquet")["3_month"].astype(float))], ignore_index=True); t = t[t.date <= until]
    return t.sort_values(["sym", "date"]).reset_index(drop=True)


def test_the_running_filter_reproduces_the_frozen_scores(tmp_path):
    """Fed with the data of the locked test up to one day, as if live, the brain must give the score the test used for that day."""
    f = pd.read_pickle(config.DATA / "final_2026.pkl"); raw = research_history("2026-12-21"); b = Brain(tmp_path / "x"); n = 0
    for day in ("2026-03-31", "2026-06-30", "2026-11-30"):
        day = date.fromisoformat(day); past, new = raw[raw.date < pd.Timestamp(day)], raw[(raw.date <= pd.Timestamp(day)) & (raw.date > pd.Timestamp(day) - pd.Timedelta(days=30))]; b.raw = past; m = b.see(Prices(new, day, datetime(day.year, day.month, day.day, 16, tzinfo=ET)))
        for s in ("SPY", "QQQ"): q = m.rows[s].set_index("date").score; old = pd.Series(f["score"][s], f["dates"]).reindex(q.index); k = (q.index.year == 2026) & old.notna(); assert m.score(s) == q.iloc[-1] and (q[k] - old[k]).abs().max() < 1e-9; n += k.sum()
    assert n > 700 and len(b.years) > 25 and b.votes is not None


@pytest.fixture(scope="module", params=["SPY", "QQQ"])
def world(request):
    from optedge.backtest.costs import modernize, spread_table
    from optedge.data import chains
    s = request.param; P = pd.read_parquet(config.DATA / "real_dry.parquet"); P = P[(P.sym == s) & (P.date >= "2021-01-01") & (((P.struct == "call_20") & (P.bucket == "w3")) | ((P.struct == "ps_10_3") & (P.bucket == "w1")))]; ch = chains.load(s, since="2020-12-15"); modernize(ch, pd.read_parquet(config.DATA / "bars.parquet").query("sym == @s").set_index("date").close, spread_table(s)); return s, ch, P


def snapshot(s, ch, day, spot) -> Chain:
    q = ch.day_slice(ch.dates.get_loc(day)); d = pd.DataFrame({n: ch.c[n][q] for n in ("e", "k", "cp", "bid", "ask", "delta")}); u, inv = np.unique(d.e, return_inverse=True); d["expiry"] = np.array([date(1970, 1, 1) + timedelta(int(e)) for e in u], dtype=object)[inv]; d["days"] = d.e.astype(int) - int(ch.days[ch.dates.get_loc(day)]); d["cp"] = d.cp.astype(int); d["symbol"] = ""
    for c in ("bid", "ask"): d[c] = d[c].astype(float)
    return Chain(s, day.date(), float(spot), datetime(day.year, day.month, day.day, 16, tzinfo=ET), clean(d), sorted(set(d.expiry)))


def test_live_picks_the_contracts_and_prices_of_the_backtest(world):
    s, ch, P = world; same = []; n = 0; money = []
    for r in P.sample(120, random_state=4).itertuples():
        eng = CALLS if r.struct == "call_20" else SPREADS; C = snapshot(s, ch, r.date, r.spot); exp = r.date.date() + timedelta(int(r.dte)); legs = desk.find_legs(s, eng, C, exp, .01)
        if legs is None: continue
        ks = [r.k1] if eng is CALLS else [r.k1, r.k2]; same += [abs(g["strike"] - k) / r.spot for g, k in zip(legs, ks)]; n += 1
        if [g["strike"] for g in legs] == ks: c = desk.costs(legs, desk.net_prices(legs)[1]); assert c["entry"] == pytest.approx(r.entry, abs=2e-3) and c["maxloss"] == pytest.approx(r.maxloss, abs=2e-3); money.append(1)
    assert n > 100 and np.mean(np.array(same) == 0) > .6 and np.mean(same) < .003 and len(money) > 50


def test_live_marks_and_exits_agree_with_the_backtest(world):
    s, ch, P = world; D = ch.dates; checked = exits = 0; spot = P.drop_duplicates("date").set_index("date").spot
    for r in P[P.date < "2022-12-05"].sample(120, random_state=9).itertuples():
        eng = CALLS if r.struct == "call_20" else SPREADS; legs = [{"side": a, "right": b, "strike": k, "qty": q, "expiry": (r.date + pd.Timedelta(days=int(r.dte))).date().isoformat()} for (a, b, _, q), k in zip(eng.legs, (r.k1, r.k2))]; t = {"engine": eng.key, "opened": r.date.date().isoformat(), "expiry": legs[0]["expiry"], "legs": legs, "entry": r.entry, "maxloss": r.maxloss, "unit": r.maxloss if eng is CALLS else r.entry}; i = D.get_loc(r.date)
        for h in range(1, 6):
            day = D[i + h]; from optedge.live.clock import sessions_since
            if sessions_since(r.date.date(), day.date()) != h or day not in spot.index or day.date().isoformat() >= t["expiry"]: break      # a gap in the archive: nothing to compare
            v = desk.mark(t, snapshot(s, ch, day, spot[day]), .01); real = getattr(r, f"pnl{h}")
            if v is None or v["estimated"] or not np.isfinite(real): break
            e = desk.exit_check(t, day.date(), v); assert e["day"] == h and e["share"] == pytest.approx(max(real, -r.maxloss) / t["unit"], abs=.02); checked += 1; hit = real / t["unit"] >= eng.target or real / t["unit"] <= -eng.stop or (eng is CALLS and h == 5)
            if abs(real / t["unit"] - eng.target) > .02 and abs(real / t["unit"] + eng.stop) > .02: assert (e["action"] == "EXIT") == hit
            if e["action"] == "EXIT": exits += 1; break
    assert checked > 200 and exits > 60
