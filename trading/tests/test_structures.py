"""The cost model is the most dangerous place for a bug, so it is checked against hand arithmetic."""
import numpy as np
import pandas as pd
import pytest

from optedge.backtest import structures as st
from optedge.data.chains import Chain, key


def toy_chain(n_days=8, exp=20010, spot=None):
    """Two strikes, calls and puts, linear quotes: every fill can be computed by hand."""
    d0 = 20000
    rows = []
    for t in range(n_days):
        for k, dc in ((100., .5), (105., .25)):
            for cp in (1, -1):
                mid = {(100., 1): 3.0, (105., 1): 1.0, (100., -1): 2.5, (105., -1): 6.0}[(k, cp)] + 0.1 * t * cp
                rows.append((d0 + t, exp, k, cp, mid - .05, mid + .05, dc if cp > 0 else -(1 - dc), 0, 0))
    a = pd.DataFrame(rows, columns=["d", "e", "k", "cp", "bid", "ask", "delta", "vol", "oi"])
    c = {n: a[n].to_numpy() for n in a}
    kk = key(c["e"], c["k"], c["cp"])
    o = np.lexsort((kk, c["d"]))
    c = {n: v[o] for n, v in c.items()}
    days, start = np.unique(c["d"], return_index=True)
    return Chain("TOY", days, np.append(start, len(a)), c, kk[o])


def run(ch, name, cross, spot=100., **kw):
    s = pd.Series(spot, index=ch.dates) if np.isscalar(spot) else pd.Series(spot, index=ch.dates)
    old = st.BUCKETS.copy(); st.BUCKETS["t"] = (10, 1, 40)
    orig = st.select_expiry
    st.select_expiry = lambda ch, b: np.where(ch.days == ch.days[0], ch.c["e"][0], -1)
    try:
        return st.build_panel(ch, s, [name], ["t"], cross=cross, **kw).iloc[0]
    finally:
        st.select_expiry = orig; st.BUCKETS.clear(); st.BUCKETS.update(old)


def test_long_call_pays_full_spread_and_commission_both_ways():
    r = run(toy_chain(), "long_call_50", 1.0)
    # buy 3.05, sell on day 3 at (3.3 - .05); 0.70 per contract each way = .014/share
    assert r.pnl3 == pytest.approx(3.25 - 3.05 - .014, abs=1e-6)
    assert r.maxloss == pytest.approx(3.05 + .007, abs=1e-6)


def test_flat_market_round_trip_costs_exactly_the_spread():
    ch = toy_chain()
    ch.c["bid"] = ch.c["bid"] * 0 + 1.90; ch.c["ask"] = ch.c["ask"] * 0 + 2.10
    r = run(ch, "straddle", 1.0, commission=0, fees=0)
    assert r.pnl3 == pytest.approx(-2 * .20, abs=1e-6)          # two legs, full 0.20 spread each
    assert run(ch, "straddle", 0.5, commission=0, fees=0).pnl3 == pytest.approx(-.20, abs=1e-6)
    assert run(ch, "straddle", 0.0, commission=0, fees=0).pnl3 == pytest.approx(0, abs=1e-6)


def test_credit_spread_risk_is_width_minus_credit():
    st.STRUCTURES["_cc"] = [(-1, 1, .5, 1), (1, 1, .25, 1)]
    r = run(toy_chain(), "_cc", 1.0, commission=0, fees=0)
    credit = 2.95 - 1.05
    assert r.entry == pytest.approx(credit, abs=1e-6)
    assert r.maxloss == pytest.approx(5 - credit, abs=1e-6) and r.maxgain == pytest.approx(credit, abs=1e-6)
    del st.STRUCTURES["_cc"]


def test_expired_contract_settles_at_intrinsic():
    r = run(toy_chain(exp=20003), "long_call_50", 1.0, spot=[100, 101, 102, 107.5, 90, 90, 90, 90], commission=0, fees=0)
    assert r.pnl3 == pytest.approx(7.5 - 3.05, abs=1e-6)
    assert r.pnl4 == pytest.approx(7.5 - 3.05, abs=1e-6)        # stays settled, ignores later spot


def test_missing_quote_is_flagged_not_dropped():
    ch = toy_chain()
    keep = ~((ch.c["d"] == 20002) & (ch.c["k"] == 100.) & (ch.c["cp"] == 1))
    c = {n: v[keep] for n, v in ch.c.items()}
    days, start = np.unique(c["d"], return_index=True)
    r = run(Chain("TOY", days, np.append(start, keep.sum()), c, ch.key[keep]), "long_call_50", 1.0)
    assert r.stale and np.isfinite(r.pnl2)
