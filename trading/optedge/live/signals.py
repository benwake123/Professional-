"""From market data to instructions: which trades to open, which to close, and why.

Everything here is a pure function of its inputs, so the tests can replay past days through the
same code that runs live and compare the result with the backtest.
"""
from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..backtest.structures import STRUCTURES
from ..features.regime import FRESH_MAX, classify
from ..mdp.exit_policy import ExitMDP
from ..strategy import MAX_OPEN, SIZE, SYMS, TRADE
from .clock import add_sessions, sessions_since
from .engine import FEE, HOLD, Engine, Surface
from .quotes import ChainSnapshot, Daily, occ_symbol

STATE_NAME = {"panic": "Panic", "dip": "Dip in an uptrend", "stale": "Lingering stress", "up": "Calm uptrend", "down": "Downtrend"}
STATE_WHY = {
    "panic": "Short-term fear is higher than long-term fear, and it is new. Fear like this has usually been overpriced.",
    "dip": "The trend is up and the last week fell by more than a normal week. Dips like this have usually bounced.",
    "stale": "The market has been stressed for a while. The edge is weaker once fear is old news, so this is half size.",
    "up": "The price is above its 200-day average and nothing is stressed. A small edge, so half size and one trade at a time.",
    "down": "The price is below its 200-day average without fresh panic. Nothing tested made money here, so stay out."}
STRUCT_NAME = {"bull_rr_25_30_10": "Bullish call, paid for by a put spread", "bull_rr_35_35_10": "Bullish call, paid for by a put spread", "put_credit_35_10": "Put credit spread"}
CAP = 12                                 # all open trades together may risk 12x one full-size trade (as tested)
CAP_MAX = .90
BRAKE_AT, BRAKE_SIZE = .15, .5            # optional: half-size new trades while the account is this far below its best value (s75)
STRESS = ("panic", "dip", "stale")

_exit = ExitMDP()
_exit.coef = {int(h): np.array(b) for h, b in json.loads((Path(__file__).resolve().parents[1] / "mdp" / "exit_coef.json").read_text()).items()}


# ---------------------------------------------------------------- market state

def market(daily: Daily, sym: str, closed: bool) -> dict:
    """Today's state for one ETF, the numbers behind it, and what would change it."""
    c = daily.close[sym]; R = classify(c, daily.close.VIX, daily.close.VIX3M, FRESH_MAX); r = R.iloc[-1]; sd = np.log(c).diff().rolling(63).std(); ma = c.rolling(200, min_periods=150).mean()
    back = c.iloc[-5] if closed else c.iloc[-6]            # five sessions before the next (or current) decision
    return {"sym": sym, "state": r.state, "name": STATE_NAME[r.state], "why": STATE_WHY[r.state], "close": float(c.iloc[-1]), "change": float(c.iloc[-1] / c.iloc[-2] - 1), "ma200": float(ma.iloc[-1]), "week": float(c.iloc[-1] / c.iloc[-6] - 1),
            "normal_week": float(sd.iloc[-1] * math.sqrt(5)), "z5": float(r.z5), "vix": float(r.vix), "vix3m": float(daily.close.VIX3M.ffill().iloc[-1]), "stress_days": int(r.stress_days), "sd63": float(sd.iloc[-1]),
            "dip_below": float(back * math.exp(-sd.iloc[-1] * math.sqrt(5))), "trend_flips_at": float(ma.iloc[-1])}


def history(daily: Daily, sym: str, n: int = 260) -> list[dict]:
    c = daily.close[sym]; R = classify(c, daily.close.VIX, daily.close.VIX3M, FRESH_MAX); ma = c.rolling(200, min_periods=150).mean(); d = pd.DataFrame({"close": c, "ma": ma, "state": R.state, "vix": daily.close.VIX, "vix3m": daily.close.VIX3M}).iloc[-n:]
    f = lambda x: None if not np.isfinite(x) else round(float(x), 2)
    return [{"d": i.strftime("%Y-%m-%d"), "close": f(r.close), "ma": f(r.ma), "state": r.state, "vix": f(r.vix), "vix3m": f(r.vix3m)} for i, r in d.iterrows()]


# ---------------------------------------------------------------- entries

def expiry_payoff(legs: list[dict]) -> tuple[float, float]:
    """Worst and best value of the legs at expiry, per share; best is infinite when there is an uncovered long call."""
    ks = [g["strike"] for g in legs]; pay = lambda x: sum(g["side"] * g["qty"] * max(g["right"] * (x - g["strike"]), 0.) for g in legs)
    vals = [pay(x) for x in [0.] + ks]; up = sum(g["side"] * g["qty"] for g in legs if g["right"] > 0)
    if up < 0:
        raise ValueError("this trade has unlimited risk")
    return min(vals), math.inf if up > 0 else max(vals)


def costs(legs: list[dict], net_debit: float) -> dict:
    """Entry cash flow, worst loss and best gain per share for a given net price (debit positive, credit negative)."""
    lo, hi = expiry_payoff(legs); entry = -net_debit - FEE * sum(g["qty"] for g in legs)
    return {"entry": entry, "maxloss": -(entry + lo), "maxgain": None if math.isinf(hi) else entry + hi}


def contracts_for(equity: float, risk: float, size: float, maxloss: float, open_risk: float) -> tuple[int, float]:
    """Whole contracts nearest the wanted risk, never past the cap on total open risk. Returns (contracts, wanted dollars)."""
    room = max(min(CAP * risk, CAP_MAX) * equity - open_risk, 0.); want = min(risk * size * equity, room); one = 100 * maxloss
    n = round(want / one)
    if n * one > room + 1e-6:
        n = int(want // one)
    return max(int(n), 0), want


def find_legs(sym: str, struct: str, surf: Surface) -> list[dict] | None:
    out = []
    for side, right, target, qty in STRUCTURES[struct]:
        r = surf.pick(right, target)
        if r is None or any(g["right"] == right and g["strike"] == r.k for g in out):
            return None
        out.append({"side": side, "right": right, "strike": float(r.k), "qty": qty, "expiry": r.expiry.isoformat(), "symbol": occ_symbol(sym, r.expiry, right, r.k), "bid": float(r.bid), "ask": float(r.ask), "delta": float(r.delta), "iv": float(r.iv)})
    return out


def net_prices(legs: list[dict]) -> tuple[float, float]:
    """(mid, worst) net debit per share; negative means you are paid. Worst = buy every ask, sell every bid."""
    mid = sum(g["side"] * g["qty"] * .5 * (g["bid"] + g["ask"]) for g in legs); return mid, sum(g["side"] * g["qty"] * (g["ask"] if g["side"] > 0 else g["bid"]) for g in legs)


def ticket(sym: str, m: dict, daily: Daily, surf: Surface, engine: Engine, equity: float, risk: float, open_risk: float, scale: float = 1.0) -> dict:
    """A complete, ready-to-place trade, or {'problem': reason}."""
    if not surf.ok:
        return {"problem": f"The {sym} option quotes do not form a sensible volatility curve right now, so prices cannot be trusted. Try again in a few minutes."}
    state, struct = m["state"], TRADE[m["state"]]; legs = find_legs(sym, struct, surf)
    if legs is None:
        return {"problem": f"No {sym} contract close to the wanted strike has a live quote right now."}
    mid, worst = net_prices(legs); c = costs(legs, worst)
    if c["maxloss"] <= .02:
        return {"problem": "The quotes imply a trade that cannot lose, which means they are wrong."}
    n, want = contracts_for(equity, risk, SIZE[state] * scale, c["maxloss"], open_risk); f = engine.forecast(sym, surf, legs, c["entry"], c["maxloss"], daily.close); exp = date.fromisoformat(legs[0]["expiry"])
    return {"id": f"{sym}-{daily.session:%Y%m%d}-{struct}-{'-'.join(f'{g['strike']:g}' for g in legs)}", "sym": sym, "state": state, "struct": struct, "name": STRUCT_NAME[struct], "size": SIZE[state] * scale, "expiry": exp.isoformat(), "dte": (exp - daily.session).days, "first_check": add_sessions(daily.session, _exit.first).isoformat(), "last_day": add_sessions(daily.session, HOLD).isoformat(), "legs": legs,
            "mid": round(mid, 3), "worst": round(worst, 3), **c, "contracts": n, "want": want, "risk_dollars": 100 * n * c["maxloss"], "one_contract": 100 * c["maxloss"], "needs_equity": 100 * c["maxloss"] * .5 / (risk * SIZE[state] * scale), "delta": sum(g["side"] * g["qty"] * g["delta"] for g in legs),
            **f, "spot": surf.chain.spot, "vix": m["vix"], "sd63": m["sd63"], "quotes_at": surf.chain.asof.isoformat(), "source": surf.chain.source}


# ---------------------------------------------------------------- open trades

def mark(trade: dict, chain: ChainSnapshot, rate: float = .04) -> dict | None:
    """Value per share of closing now: `sell` crosses every spread (the backtest's assumption), `mid` does not.

    Free quotes for contracts deep in the money are sometimes missing. Such a leg is estimated from the
    other option at the same strike (put-call parity) and the result is flagged. None = cannot be estimated.
    """
    q = chain.table.set_index(["expiry", "k", "cp"])[["bid", "ask"]]; sell = mid = 0.0; legs = []; est = False
    for g in trade["legs"]:
        e, k, cp = date.fromisoformat(g["expiry"]), float(g["strike"]), g["right"]
        if (e, k, cp) in q.index:
            b, a = (float(x) for x in q.loc[(e, k, cp)])
        elif (e, k, -cp) in q.index:
            b, a = (float(x) for x in q.loc[(e, k, -cp)]); T = max((e - chain.session).days, 0) / 365; m = max(.5 * (a + b) + cp * (chain.spot - k * math.exp(-rate * T)), cp * (chain.spot - k), 0.); h = max(.5 * (a - b), .001 * chain.spot); b, a, est = max(m - h, 0.), m + h, True
        else:
            return None
        sell += g["side"] * g["qty"] * (b if g["side"] > 0 else a); mid += g["side"] * g["qty"] * .5 * (a + b); legs.append({**g, "bid": b, "ask": a})
    return {"sell": sell - FEE * sum(g["qty"] for g in trade["legs"]), "mid": mid, "legs": legs, "estimated": est}


def exit_check(trade: dict, daily: Daily, m: dict, value: dict | None) -> dict:
    """Hold or exit, by the tested rule: hold through day 2, ask the exit model on days 3 and 4, always out on day 5."""
    opened = date.fromisoformat(trade["opened"]); h = sessions_since(opened, daily.session); last = add_sessions(opened, HOLD); r = None if value is None else (trade["entry"] + value["sell"]) / trade["maxloss"]
    out = {"day": h, "last_day": last.isoformat(), "first_check": add_sessions(opened, _exit.first).isoformat(), "r": r, "hold_gain": None}
    if h >= HOLD:
        return {**out, "action": "EXIT", "reason": f"Day {h}. Every trade is closed after {HOLD} trading days." if h == HOLD else f"Day {h}: this should have been closed on {last:%a %b %-d}. Close it now."}
    if h < _exit.first:
        return {**out, "action": "HOLD", "reason": f"Day {h} of {HOLD}. The first exit check is {add_sessions(opened, _exit.first):%a %b %-d}."}
    if r is None:
        return {**out, "action": "HOLD", "reason": f"Day {h} of {HOLD}. No quote for one of the legs right now, so the exit check has to wait."}
    move = math.log(m["close"] / trade["spot0"]) / (trade["sd63"] * math.sqrt(5)); dv = math.log(m["vix"] / trade["vix0"]); g = float(_exit.hold_gain(h, r, move, dv, m["state"])[0]); out["hold_gain"] = g
    if g <= _exit.hurdle:
        return {**out, "action": "EXIT", "reason": f"Day {h}. The exit model expects nothing more from waiting ({g:+.1%} of risk)."}
    return {**out, "action": "HOLD", "reason": f"Day {h} of {HOLD}. The exit model still expects {g:+.1%} of risk from holding on."}


# ---------------------------------------------------------------- the whole plan

def plan(daily: Daily, chains: dict[str, ChainSnapshot], engine: Engine, trades: list[dict], equity: float, risk: float, closed: bool, scale: float = 1.0) -> dict:
    """Instructions for this session: one entry decision per ETF and one exit decision per open trade. `scale` shrinks new trades (crash brake)."""
    M = {s: market(daily, s, closed) for s in SYMS}; surf = {s: Surface(chains[s], daily.rate) for s in SYMS if s in chains}; exits, keep = [], []
    for t in trades:
        v = mark(t, chains[t["sym"]], daily.rate) if t["sym"] in chains else None; e = exit_check(t, daily, M[t["sym"]], v); same_day = t["opened"] == daily.session.isoformat()
        exits.append({"trade": t, "value": v, "pnl": None if v is None else 100 * t["contracts"] * (t["entry"] + v["sell"]), "pnl_mid": None if v is None else 100 * t["contracts"] * (t["entry"] + v["mid"]), "today": same_day, **e})
        if e["action"] == "HOLD":
            keep.append(t)
    entries, open_risk = [], sum(100 * t["contracts"] * t["maxloss"] for t in keep)
    for s in SYMS:
        m = M[s]; st = m["state"]; group = ("up",) if st == "up" else STRESS; n = sum(t["sym"] == s and t["state"] in group for t in keep); e = {"sym": s, "state": st, "open": n}
        if st == "down":
            e |= {"action": "NONE", "reason": "No trade. " + STATE_WHY["down"]}
        elif any(t["sym"] == s and t["opened"] == daily.session.isoformat() for t in trades):
            e |= {"action": "DONE", "reason": "Today's trade is already open."}
        elif n >= MAX_OPEN[st]:
            e |= {"action": "NONE", "reason": "No new trade: the one allowed calm-market trade is already open." if st == "up" else f"No new trade: all {MAX_OPEN[st]} slots are in use."}
        elif s not in surf:
            e |= {"action": "WAIT", "reason": f"No {s} option quotes right now."}
        else:
            k = ticket(s, m, daily, surf[s], engine, equity, risk, open_risk, scale)
            if "problem" in k:
                e |= {"action": "WAIT", "reason": k["problem"]}
            elif k["want"] < 1e-4 * equity:
                e |= {"action": "NONE", "reason": "No new trade: total open risk is at its limit."}
            elif k["contracts"] == 0:
                e |= {"action": "TOO_SMALL", "ticket": k, "reason": f"One contract can lose ${k['one_contract']:,.0f}, too much for this account at the chosen risk. It needs about ${math.ceil(k['needs_equity'] / 1000) * 1000:,.0f}."}
            else:
                e |= {"action": "ENTER", "ticket": k, "reason": STATE_WHY[st]}; open_risk += k["risk_dollars"]
        entries.append(e)
    return {"session": daily.session.isoformat(), "asof": daily.asof.isoformat(), "market": M, "entries": entries, "exits": exits, "equity": equity, "risk": risk, "open_risk": open_risk, "warnings": list(daily.warnings)}


# ---------------------------------------------------------------- words

def leg_text(g: dict, sym: str, contracts: int = 1) -> str:
    e = date.fromisoformat(g["expiry"]); return f"{'Buy' if g['side'] > 0 else 'Sell'} {contracts * g['qty']} {sym} {e:%b %-d} ${g['strike']:g} {'call' if g['right'] > 0 else 'put'}"


def price_text(net: float) -> str:
    return f"pay ${net:.2f}" if net > 0 else f"receive ${-net:.2f}"
