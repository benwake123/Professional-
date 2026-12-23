"""The live code must do exactly what was backtested. Past days (2021-2022) are replayed through the live
functions and compared, contract by contract and exit by exit, with the panel the results came from.
Needs the research data folder; skipped without it."""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from optedge import config
from optedge.live import signals
from optedge.live.clock import ET
from optedge.live.engine import EPOCH, Surface
from optedge.live.quotes import ChainSnapshot, Daily, clean

pytestmark = pytest.mark.skipif(not (config.DATA / "chain_SPY.parquet").exists(), reason="research data not downloaded")
NEED = ["bull_rr_25_30_10", "bull_rr_35_35_10", "put_credit_35_10"]


@pytest.fixture(scope="module", params=["SPY", "QQQ"])
def world(request):
    from optedge.backtest.structures import build_panel
    from optedge.data import chains
    from optedge.strategy import attach
    s = request.param; ch = chains.load(s, since="2021-01-01"); B = pd.read_parquet(config.DATA / "bars.parquet"); B = B[B.date <= config.VALID_END]; cb = pd.read_parquet(config.DATA / "cboe.parquet"); cb = cb[cb.index <= config.VALID_END]
    C = B[B.sym.isin(["SPY", "QQQ"])].pivot(index="date", columns="sym", values="close"); C["VIX"], C["VIX3M"] = cb.vix.reindex(C.index), cb.vix3m.reindex(C.index)
    P = attach(build_panel(ch, C[s], structures=NEED, buckets=("w2",), cross=1.0, commission=0., fees=.05), C[s], cb.vix, cb.vix3m)
    return s, ch, C, P


def daily_at(C, day) -> Daily:
    d = C[C.index <= day].iloc[-500:]; return Daily(d.copy(), .01, day.date(), datetime(day.year, day.month, day.day, 16, tzinfo=ET))


def snapshot(s, ch, C, day) -> tuple[ChainSnapshot, pd.Series]:
    q = ch.day_slice(ch.dates.get_loc(day)); d = pd.DataFrame({n: ch.c[n][q] for n in ("e", "k", "cp", "bid", "ask", "delta")}); u, inv = np.unique(d.e, return_inverse=True); d["expiry"] = np.array([EPOCH + timedelta(int(e)) for e in u], dtype=object)[inv]; d["dte"] = d.e.astype(int) - int(ch.days[ch.dates.get_loc(day)]); d["cp"] = d.cp.astype(int)
    for c in ("bid", "ask"): d[c] = d[c].astype(float)
    return ChainSnapshot(s, day.date(), float(C.at[day, s]), datetime(day.year, day.month, day.day, 16, tzinfo=ET), clean(d))


def sample(P, n=60, seed=7):
    d = P[(P.struct == P.state.map(signals.TRADE)) & (P.date < "2022-12-15")]; return d.sample(n, random_state=seed)


def test_same_state_same_strikes_same_cost(world):
    s, ch, C, P = world; n = 0
    for r in sample(P).itertuples():
        D = daily_at(C, r.date); m = signals.market(D, s, True); assert m["state"] == r.state
        snap = snapshot(s, ch, C, r.date); S = Surface(snap, .01)
        if not S.ok: continue
        t = S.traded; a = snap.table.set_index(["expiry", "k", "cp"]).delta; t["delta"] = [a[(e, k, c)] for e, k, c in zip(t.expiry, t.k, t.cp)]       # archive deltas -> strikes must match exactly
        legs = signals.find_legs(s, r.struct, S); assert [g["strike"] for g in legs] == [x for x in (r.k1, r.k2, r.k3) if np.isfinite(x)]
        c = signals.costs(legs, signals.net_prices(legs)[1]); assert c["entry"] == pytest.approx(r.entry, abs=1e-4); assert c["maxloss"] == pytest.approx(r.maxloss, abs=1e-4); n += 1
    assert n >= 50


def test_own_deltas_pick_the_same_or_the_next_strike(world):
    s, ch, C, P = world; gaps = []
    for r in sample(P, 60, 11).itertuples():
        S = Surface(snapshot(s, ch, C, r.date), .01); legs = signals.find_legs(s, r.struct, S)
        gaps += [abs(g["strike"] - k) / r.spot for g, k in zip(legs, (r.k1, r.k2, r.k3))]
    assert np.mean(gaps) < .002 and np.mean(np.array(gaps) == 0) > .55 and np.max(gaps) < .02


def test_same_exit_day_and_profit(world):
    s, ch, C, P = world; sess = ch.dates; checked = early = 0
    for r in sample(P, 80, 3).itertuples():
        i = sess.get_loc(r.date); snap = snapshot(s, ch, C, r.date); m0 = signals.market(daily_at(C, r.date), s, True); legs = []
        for l, (side, right, _, qty) in enumerate(signals.STRUCTURES[r.struct]): legs.append({"side": side, "right": right, "strike": getattr(r, f"k{l + 1}"), "qty": qty, "expiry": (r.date + pd.Timedelta(days=r.dte)).date().isoformat()})
        t = {"opened": r.date.date().isoformat(), "legs": legs, "entry": r.entry, "maxloss": r.maxloss, "spot0": m0["close"], "vix0": m0["vix"], "sd63": m0["sd63"]}
        V = np.array([[getattr(r, f"V{h}") for h in range(1, 8)]]); M = np.array([[getattr(r, f"m{h}") for h in range(1, 8)]]); X = np.array([[getattr(r, f"d{h}") for h in range(1, 8)]]); Z = np.array([[getattr(r, f"s{h}") for h in range(1, 8)]], dtype=object)
        want = int(signals._exit.exit_day(V, M, X, Z)[0]); got = None
        for h in range(1, 6):
            day = sess[i + h]; D = daily_at(C, day); v = signals.mark(t, snapshot(s, ch, C, day))
            if v is None or v["estimated"] or r.stale or not np.isfinite(getattr(r, f"pnl{h}")): break      # archive gap: nothing to compare
            e = signals.exit_check(t, D, signals.market(D, s, True), v); assert e["day"] == h; assert e["r"] == pytest.approx(getattr(r, f"pnl{h}") / r.maxloss, abs=1e-3)
            if e["action"] == "EXIT": got = h; break
        if got is not None: assert got == want; checked += 1; early += got < 5
    assert checked >= 60
