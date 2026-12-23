import numpy as np
import pytest

from optedge.pricing import black_scholes as bs, heston, montecarlo as mc
from optedge.vol import garch

HESTON_REF = np.array([0.0175, 1.5768, 0.0398, 0.5751, -0.5711, 0.0, 0.0, 0.01])


def test_bs_known_value_and_parity():
    c = bs.price(100, 100, 1, .05, 0, .2, 1)
    p = bs.price(100, 100, 1, .05, 0, .2, -1)
    assert c == pytest.approx(10.450583572, abs=1e-8)          # textbook value (Hull)
    assert c - p == pytest.approx(100 - 100 * np.exp(-.05), abs=1e-10)


def test_iv_round_trip_across_surface():
    K = np.linspace(70, 130, 25)
    for T in (3 / 365, 7 / 365, 30 / 365, 1.0):
        for sig in (.08, .2, .6, 1.5):
            cp = np.where(K > 100, 1, -1)
            px = bs.price(100, K, T, .03, .01, sig, cp)
            iv = bs.implied_vol(px, 100, K, T, .03, .01, cp)
            use = px > 1e-6
            assert np.allclose(iv[use], sig, atol=1e-5)


def test_greeks_match_finite_differences():
    a = dict(K=105., T=.08, r=.04, q=.012, sig=.25)
    f = lambda S=100., **k: bs.price(S, *[{**a, **k}[x] for x in ("K", "T", "r", "q", "sig")], 1)
    g = bs.greeks(100., a["K"], a["T"], a["r"], a["q"], a["sig"], 1)
    assert g["delta"] == pytest.approx((f(100.01) - f(99.99)) / .02, rel=1e-5)
    assert g["gamma"] == pytest.approx((f(100.05) - 2 * f() + f(99.95)) / .0025, rel=1e-3)
    assert g["vega"] == pytest.approx((f(sig=.2501) - f(sig=.2499)) / .0002, rel=1e-5)
    assert g["theta"] == pytest.approx(f(T=.08 - 1 / 365 / 10) * 10 - f() * 10, rel=1e-2)


def test_heston_reference_price():
    # Fang & Oosterlee (2008), Table 4: T=1, K=100 -> 5.785155450
    v = heston.cos_prices(100., np.array([100.]), 1., 0., 0., HESTON_REF, np.array([True]), N=400)
    assert v[0] == pytest.approx(5.785155450, abs=1e-5)


def test_heston_collapses_to_black_scholes():
    p = np.array([.04, 2., .04, .05, 0., 0., 0., .01])
    K = np.array([90., 100., 110.])
    v = heston.cos_prices(100., K, .1, .03, .01, p, K > 100)
    assert np.allclose(v, bs.price(100, K, .1, .03, .01, .2, np.where(K > 100, 1, -1)), atol=2e-3)


def test_bates_cos_agrees_with_simulation():
    p = np.array([.03, 3., .04, .6, -.7, 1.5, -.05, .04])
    K = np.array([92., 100., 106.])
    paths = mc.heston_paths(100., p, .03, .01, 14 / 365, 28, 400_000, 3)
    pay = np.maximum(paths[:, -1][:, None] - K, 0) * np.exp(-.03 * 14 / 365)
    se = pay.std(0) / np.sqrt(len(pay))
    v = heston.cos_prices(100., K, 14 / 365, .03, .01, p, np.ones(3, bool))
    assert np.all(np.abs(pay.mean(0) - v) < 4 * se + 2e-3)


def test_calibration_recovers_a_bates_surface():
    p = np.array([.03, 4., .045, .9, -.75, .8, -.07, .05])
    Ks, Ts, ivs, cs = [], [], [], []
    for d in (7, 14, 30, 60):
        K = 100 * np.exp(np.linspace(-.12, .07, 13) * np.sqrt(d / 30))
        call = K > 100
        px = heston.cos_prices(100., K, d / 365, .03, .01, p, call)
        iv = bs.implied_vol(px, 100, K, d / 365, .03, .01, np.where(call, 1, -1))
        ok = np.isfinite(iv)
        Ks.append(K[ok]); Ts.append(np.full(ok.sum(), d / 365)); ivs.append(iv[ok]); cs.append(call[ok])
    fit = heston.calibrate(100., np.concatenate(Ks), np.concatenate(Ts), .03, .01, np.concatenate(ivs), np.concatenate(cs))
    assert fit.rmse_iv < .003


def test_american_exceeds_european_put():
    eu = float(bs.price(100, 110, .25, .05, 0, .2, -1))
    am = bs.american_binomial(100., 110., .25, .05, 0., .2, -1)
    assert eu < am < eu + 1.5
    assert bs.american_binomial(100., 100., .25, .05, 0., .2, 1) == pytest.approx(float(bs.price(100, 100, .25, .05, 0, .2, 1)), abs=2e-3)


def test_garch_recovers_simulated_persistence():
    rng = np.random.default_rng(1)
    h, r = 1e-4, []
    for _ in range(6000):
        e = np.sqrt(h) * rng.standard_t(7) * np.sqrt(5 / 7)
        r.append(e)
        h = 2e-6 + (.03 + .12 * (e < 0)) * e * e + .89 * h
    m = garch.fit(np.array(r))
    assert .95 < m.persistence < .999 and m.gamma > m.alpha
