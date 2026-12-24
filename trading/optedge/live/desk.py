"""From scores and quotes to instructions: what to open, what to close, how many contracts, and why.

Everything here is a pure function of its inputs, so the tests can replay past days through the same code that runs live.
"""
from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd

from ..filter.lookalike import FEE, Trade
from ..pricing.black_scholes import greeks, implied_vol, price
from ..rules import BOND, BOND_CALLS, BOND_PUTS, CALLS, CAP_PREMIUM, CURRENT, CUT, ENGINES, OPEN, SPREADS, SYMS, Engine, Level, Rules, bond_engine, contracts, engine_for, next_bond_day, units
from .clock import add_sessions, sessions_since
from .quotes import Chain, occ_symbol

EXPIRES_ALONE = .01                      # on its last day a spread this far from the money is left to expire: closing it would only cost money
SMALLEST = .03                           # a credit below this (per share) is eaten by costs


# ---------------------------------------------------------------- choosing contracts

def friday(session: date, engine: Engine) -> date:
    """The Friday the tests traded: next week's for spreads, for everything that is bought the one nearest to the wanted number of days."""
    f = (4 - session.weekday()) % 7; return session + timedelta(f + 7 if engine is SPREADS else f + 7 * round((engine.days[0] - f) / 7))


def pick_expiry(listed: list[date], session: date, engine: Engine) -> date | None:
    """The listed expiry nearest to that Friday (the Thursday before when Friday is a holiday)."""
    want = friday(session, engine); ok = [e for e in listed if engine.days[1] - 1 <= (e - session).days <= engine.days[2]]; return min(ok, key=lambda e: (abs((e - want).days), e)) if ok else None


def smile(chain: Chain, expiry: date, rate: float) -> pd.DataFrame:
    """Quotes of one expiry with implied volatility and delta, both from the mid price and the forward implied by put-call parity."""
    d = chain.table[chain.table.expiry == expiry].copy(); T = max((expiry - chain.session).days, .5) / 365; q = d[d.bid > 0].pivot_table(index="k", columns="cp", values="mid"); F = chain.spot * math.exp(rate * T)
    if {1, -1} <= set(q.columns):
        q = q.dropna(); gap = (q[1] - q[-1]).abs().nsmallest(3).index if len(q) > 2 else ()
        if len(gap) == 3: f = float(np.median([k + math.exp(rate * T) * (q.at[k, 1] - q.at[k, -1]) for k in gap])); F = f if abs(f / chain.spot - 1) < .03 else F
    d.attrs["forward"] = F; d["iv"] = implied_vol(d.mid.to_numpy() * math.exp(rate * T), F, d.k.to_numpy(), T, 0., 0., d.cp.to_numpy()); d["delta"] = greeks(F, d.k.to_numpy(), T, 0., 0., np.nan_to_num(d.iv.to_numpy(), nan=.01), d.cp.to_numpy())["delta"]; d.loc[d.iv.isna(), "delta"] = np.nan; return d


def find_legs(sym: str, engine: Engine, chain: Chain, expiry: date, rate: float) -> list[dict] | None:
    """The contracts closest to the wanted deltas that have a live two-sided quote."""
    d = smile(chain, expiry, rate); out = []
    for side, right, target, qty in engine.legs:
        q = d[(d.cp == right) & (d.bid > 0) & d.delta.notna()]; gap = (q.delta.abs() - target).abs()
        if not len(q) or gap.min() > max(.012, .4 * target): return None
        r = q.loc[gap.idxmin()]
        if any(g["strike"] == r.k for g in out): return None
        out.append({"side": side, "right": right, "strike": float(r.k), "qty": qty, "expiry": expiry.isoformat(), "days": (expiry - chain.session).days, "symbol": occ_symbol(sym, expiry, right, r.k), "bid": float(r.bid), "ask": float(r.ask), "delta": float(r.delta), "iv": float(r.iv)})
    return out


# ---------------------------------------------------------------- money

def payoff(legs: list[dict], x: float) -> float: return sum(g["side"] * g["qty"] * max(g["right"] * (x - g["strike"]), 0.) for g in legs)
def floor(legs: list[dict]) -> float: return min(payoff(legs, x) for x in [0.] + [g["strike"] for g in legs])      # what the legs are worth at expiry in the worst case


def costs(legs: list[dict], net_debit: float) -> dict:
    """Per share, for a net price paid (positive) or received (negative): cash at entry, worst loss, best gain (None = no limit), and the unit that target and stop are measured in."""
    if sum(g["side"] * g["qty"] for g in legs if g["right"] > 0) < 0: raise ValueError("this trade has unlimited risk")
    v = [payoff(legs, x) for x in [0.] + [g["strike"] for g in legs]]; entry = -net_debit - FEE * sum(g["qty"] for g in legs); loss = -(entry + min(v)); free = sum(g["side"] * g["qty"] for g in legs if g["right"] > 0) > 0
    return {"entry": entry, "maxloss": loss, "maxgain": None if free else entry + max(v), "unit": loss if net_debit > 0 else entry}


def net_prices(legs: list[dict]) -> tuple[float, float]:
    """(middle, worst) net debit per share; negative means you are paid. Worst = buy every ask, sell every bid."""
    return sum(g["side"] * g["qty"] * .5 * (g["bid"] + g["ask"]) for g in legs), sum(g["side"] * g["qty"] * (g["ask"] if g["side"] > 0 else g["bid"]) for g in legs)


def used(trades: list[dict]) -> tuple[float, float]:
    """Dollars tied up in (options that were bought, put spreads)."""
    f = lambda sold: sum(100 * t["contracts"] * t["maxloss"] for t in trades if (t["engine"] == SPREADS.key) == sold); return f(False), f(True)


def ticket(sym: str, engine: Engine, score: float | None, size: int, chain: Chain, rate: float, equity: float, level: Level, open_now: tuple[float, float], mind=None) -> dict:
    """A complete, ready-to-place trade of `size` units, or {'problem': reason}."""
    exp = pick_expiry(chain.listed, chain.session, engine)
    if exp is None or not (chain.table.expiry == exp).any(): return {"problem": f"No {sym} options with a usable expiry are quoted right now."}
    legs = find_legs(sym, engine, chain, exp, rate)
    if legs is None: return {"problem": f"No {sym} contract close to the wanted strike has a live quote right now."}
    mid, worst = net_prices(legs); c = costs(legs, worst)
    if engine is SPREADS and c["entry"] < SMALLEST: return {"problem": f"The {sym} spread pays only ${max(c['entry'], 0):.2f} per share after costs. Not worth the risk today."}
    if c["maxloss"] <= .02: return {"problem": "The quotes imply a trade that cannot lose, which means they are wrong."}
    one = 100 * c["maxloss"]; n, why = contracts(equity, level, engine, size, one, *open_now); last = exp if engine is SPREADS else add_sessions(chain.session, engine.sessions); hold = sessions_since(chain.session, last); left = [(exp - add_sessions(chain.session, h)).days for h in range(1, hold + 1)]
    k = {"id": f"{sym}-{chain.session:%Y%m%d}-{engine.key}-{'-'.join(f'{g['strike']:g}' for g in legs)}", "sym": sym, "engine": engine.key, "name": engine.name, "score": score, "units": size, "expiry": exp.isoformat(), "days": (exp - chain.session).days, "last_day": last.isoformat(), "sessions": hold, "legs": legs, "mid": round(mid, 3), "worst": round(worst, 3), **c, "target": engine.target, "stop": engine.stop, "contracts": n, "limit": why, "one": one, "risk_dollars": n * one, "target_dollars": 100 * max(n, 1) * engine.target * c["unit"], "stop_dollars": 100 * max(n, 1) * min(engine.stop * c["unit"], c["maxloss"]), "spot": chain.spot, "quotes_at": chain.asof.isoformat(), "source": chain.source}
    if mind is not None: k["odds"] = mind.forecast(sym, chain.spot, Trade(legs, c["entry"], c["unit"], engine.target, engine.stop, np.array(left, float)))
    return k


# ---------------------------------------------------------------- open trades

def mark(trade: dict, chain: Chain, rate: float = .04) -> dict | None:
    """Value per share of closing now: `sell` crosses every spread (the backtest's assumption), `mid` does not.

    Free quotes for contracts deep in the money are sometimes missing. Such a leg is estimated from the other option at the same strike
    (put-call parity), or from its intrinsic value when it is far from the price, and flagged. None = cannot be estimated.
    """
    q = chain.table.set_index(["expiry", "k", "cp"])[["bid", "ask"]]; sell = mid = 0.; legs = []; est = False
    for g in trade["legs"]:
        e, k, cp = date.fromisoformat(g["expiry"]), float(g["strike"]), g["right"]
        if (e, k, cp) in q.index: b, a = (float(x) for x in q.loc[(e, k, cp)])
        elif (e, k, -cp) in q.index:
            b, a = (float(x) for x in q.loc[(e, k, -cp)]); T = max((e - chain.session).days, 0) / 365; m = max(.5 * (a + b) + cp * (chain.spot - k * math.exp(-rate * T)), cp * (chain.spot - k), 0.); h = max(.5 * (a - b), .001 * chain.spot); b, a, est = max(m - h, 0.), m + h, True
        elif (chain.table.expiry == e).any() and abs(k - chain.spot) > .04 * chain.spot:      # far from the price either way: worthless, or worth its intrinsic value
            m = cp * (chain.spot - k); b, a, est = (max(m - .001 * chain.spot, 0.), m + .001 * chain.spot, True) if m > 0 else (0., .02, True)
        else: return None
        sell += g["side"] * g["qty"] * (b if g["side"] > 0 else a); mid += g["side"] * g["qty"] * .5 * (a + b); legs.append({**g, "bid": b, "ask": a, "days": (e - chain.session).days})
    return {"sell": max(sell, floor(trade["legs"])) - FEE * sum(g["qty"] for g in trade["legs"]), "mid": mid, "legs": legs, "estimated": est, "spot": chain.spot}


def moved(legs: list[dict], chain: Chain, rate: float, then: float, now: float) -> dict[str, tuple[float, float]] | None:
    """What the legs are quoted at now. Yahoo's option quotes are 15 minutes old, but how much the option market charges for risk changes slowly. So each option
    keeps its volatility and its spread, and is priced again with the ETF at `now` instead of `then`. None = a leg has no usable quote."""
    out = {}
    for g in legs:
        e = date.fromisoformat(g["expiry"]); d = smile(chain, e, rate); r = d[(d.k == g["strike"]) & (d.cp == g["right"]) & d.iv.notna()]
        if r.empty: return None
        r = r.iloc[0]; T = max((e - chain.session).days, .5) / 365; m = math.exp(-rate * T) * float(price(d.attrs["forward"] * now / then, r.k, T, 0., 0., r.iv, r.cp)); h = .5 * float(r.ask - r.bid); out[g["symbol"]] = (max(m - h, 0.), m + h)
    return out


def last_day(trade: dict) -> date:
    """When its time is up: the expiry for spreads, so many sessions after the opening for everything else."""
    eng = ENGINES[trade["engine"]]; return date.fromisoformat(trade["expiry"]) if eng is SPREADS else add_sessions(date.fromisoformat(trade["opened"]), eng.sessions)


def exit_check(trade: dict, session: date, value: dict | None, min_hold: int = 1) -> dict:
    """Hold or close, by the tested rule: target, stop or time limit, looked at once a day near the close."""
    eng = ENGINES[trade["engine"]]; opened, exp = date.fromisoformat(trade["opened"]), date.fromisoformat(trade["expiry"]); h = sessions_since(opened, session); last = last_day(trade); total = sessions_since(opened, last); r = None if value is None else (trade["entry"] + value["sell"]) / trade["unit"]; sold = eng is SPREADS; what = "the credit" if sold else "the premium"
    out = {"day": h, "sessions": total, "last_day": last.isoformat(), "share": r, "target": eng.target, "stop": eng.stop}
    if h == 0: return {**out, "action": "HOLD", "why": "new", "reason": f"Just opened. It is checked every day near the close, from {add_sessions(opened, 1):%a %b %-d}."}
    if eng is SPREADS and session >= exp:
        k = next(g["strike"] for g in trade["legs"] if g["side"] < 0); far = None if value is None else value["spot"] / k - 1
        if far is not None and far > EXPIRES_ALONE: return {**out, "action": "HOLD", "why": "expire", "reason": f"Expires today with the price {far:.1%} above the sold strike. Left to expire, so the whole credit is kept."}
        return {**out, "action": "EXIT", "why": "time", "reason": "Expires today and the price is close to the sold strike, so it is closed."}
    if r is not None and r <= -eng.stop: return {**out, "action": "EXIT", "why": "stop", "reason": f"Stop. It lost {-r:.0%} of {what}; the limit is {eng.stop:.0%}." if not sold else f"Stop. It lost {-r:.1f} times {what}; the limit is {eng.stop:.0f} times."}
    if r is not None and r >= eng.target and h >= min_hold: return {**out, "action": "EXIT", "why": "target", "reason": f"Target. It made {r:.0%} of {what}; the goal was {eng.target:.0%}."}
    if h >= total: return {**out, "action": "EXIT", "why": "time", "reason": ("The month ends today, so it is sold." if eng is BOND_CALLS else f"Time is up: day {h} of {total}.") if h == total else f"Day {h}: this should have been closed on {last:%a %b %-d}. Closing it now."}
    if r is None: return {**out, "action": "HOLD", "why": "blind", "reason": f"Day {h} of {total}. No quote right now, so it has to wait for the next look."}
    return {**out, "action": "HOLD", "why": "between", "reason": f"Day {h} of {total}. {'Up' if r >= 0 else 'Down'} {abs(r):.0%} of {what}. Closes at +{eng.target:.0%} or " + (f"−{eng.stop:.0%}." if not sold else f"at a loss of {eng.stop:.0f} times the credit.")}


def settle(trade: dict, close: float) -> float:
    """Value per share of a trade that reached expiry with the ETF at `close`."""
    return payoff(trade["legs"], close)


def outlook(trade: dict, value: dict, chain: Chain, rate: float, session: date, mind) -> dict | None:
    """Odds of an open trade from here on."""
    eng = ENGINES[trade["engine"]]; exp = date.fromisoformat(trade["expiry"]); n = sessions_since(session, last_day(trade))
    if n < 1: return None
    iv = smile(chain, exp, rate).set_index(["k", "cp"]).iv; legs = [{**g, "iv": float(iv.get((g["strike"], g["right"]), np.nan)), "days": (exp - session).days} for g in trade["legs"]]; return mind.forecast(trade["sym"], chain.spot, Trade(legs, trade["entry"], trade["unit"], eng.target, eng.stop, np.array([(exp - add_sessions(session, h)).days for h in range(1, n + 1)], float), (trade["entry"] + value["sell"]) / trade["unit"]))


# ---------------------------------------------------------------- the whole plan

def say(score: float, rules: Rules = CURRENT, hunger: float | None = None) -> str:
    e = engine_for(score); n = units(e, score, rules, hunger)
    if e is SPREADS: return f"Score {score:.2f}, below {CUT:.2f}: not a day to own calls. It sells a small put spread far below the market instead and collects time decay."
    if not rules.flows: return f"Score {score:.2f}: " + ("a good day to own calls." if n == 1 else f"a strong day to own calls, so the trade is {'twice' if n == 2 else 'three times'} the base size.")
    if hunger is None: return f"Score {score:.2f}: a good day to own calls. Bond prices are missing, so it uses the base size."
    return f"Score {score:.2f}: a good day to own calls. " + (f"Mixed funds hold fewer stocks than on {hunger:.0%} of the days of the last three years and have to buy, so the trade is twice the base size." if n == 2 else f"Mixed funds hold {'more' if hunger < .5 else 'about as many'} stocks {'than' if hunger < .5 else 'as'} usual, so it uses the base size.")


def bond_say(session: date, lead: float | None) -> tuple[Engine | None, str]:
    """The bond trade of this day, if there is one, and why."""
    e = bond_engine(session); later = f"The next possible bond trade is on {next_bond_day(session):%A, %b %-d}."
    if e is None: return None, later
    if e is BOND_CALLS: return e, "Three trading days are left this month. Big funds tend to buy long bonds until its last close, so it buys a TLT call and sells it at that close."
    if lead is None: return None, "It cannot tell whether stocks were ahead of bonds this month, because prices are missing."
    if lead > 0: return e, f"Stocks were {lead:.1f} points ahead of long bonds after 15 trading days, so mixed funds bought bonds until today's close. That buying stops now, so it buys a TLT put for one week."
    return None, f"No bond put this month: stocks were {-lead:.1f} points behind long bonds after 15 trading days, so there is no buying that could fade. " + later


def plan(mind, chains: dict[str, Chain], trades: list[dict], equity: float, level: Level, rate: float, warnings=(), min_hold: int = 1, busy: list[dict] = (), rules: Rules = CURRENT) -> dict:
    """Instructions for this session: one entry decision per ETF and one exit decision per open trade. `busy` = trades whose opening order is still being worked."""
    session = mind.session; flow = mind.flow or {} if rules.flows else {}; hunger = flow.get("hunger"); exits, keep = [], []
    for t in trades:
        v = mark(t, chains[t["sym"]], rate) if t["sym"] in chains else None; e = exit_check(t, session, v, min_hold); pnl = lambda x: None if v is None else 100 * t["contracts"] * (t["entry"] + v[x]); exits.append({"trade": t, "value": v, "pnl": pnl("sell"), "pnl_mid": pnl("mid"), "today": t["opened"] == session.isoformat(), **e})
        if e["action"] == "HOLD": keep.append(t)
    keep += list(busy); prem, marg = used(keep); entries = []
    for s in (BOND,) * rules.bonds + tuple(sorted(SYMS, key=mind.score, reverse=True)):               # bonds first, as in the tests; then the higher score gets the money first
        if s == BOND: x = None; eng, text = bond_say(session, flow.get("lead"))
        else: x = mind.score(s); eng = engine_for(x); text = say(x, rules, hunger)
        n = sum(t["sym"] == s and eng is not None and t["engine"] == eng.key for t in keep); e = {"sym": s, "engine": eng and eng.key, "score": x, "open": n, "say": text}
        if any(t["sym"] == s for t in busy): e |= {"action": "SENDING", "reason": "The order is being worked at Alpaca right now."}
        elif any(t["sym"] == s and t["opened"] == session.isoformat() for t in trades): e |= {"action": "DONE", "reason": "Today's trade is open."}
        elif eng is None: e |= {"action": "NONE", "reason": text}
        elif n >= OPEN: e |= {"action": "NONE", "reason": f"No new trade: {OPEN} {s} {eng.name.lower()}s are open already, which is the limit."}
        elif s not in chains: e |= {"action": "WAIT", "blind": True, "reason": f"No {s} option quotes right now."}
        else:
            k = ticket(s, eng, x, units(eng, x, rules, hunger), chains[s], rate, equity, level, (prem, marg), mind)
            if "problem" in k: e |= {"action": "WAIT", "reason": k["problem"]}
            elif not chains[s].live: e |= {"action": "WAIT", "blind": True, "ticket": k, "reason": f"Option quotes are switched off right now, so this is only what it would pick at the last traded prices. It decides on live quotes."}
            elif k["contracts"] == 0: e |= {"action": "TOO_SMALL" if k["limit"] == "small" else "NONE", "ticket": k, "reason": f"One contract risks ${k['one']:,.0f}, too much for this account at this risk level." if k["limit"] == "small" else ("No new trade: the money set aside for put spreads is in use." if eng is SPREADS else "No new trade: the money set aside for calls is in use.")}
            else: e |= {"action": "ENTER", "ticket": k, "reason": text}; prem, marg = (prem, marg + k["risk_dollars"]) if eng is SPREADS else (prem + k["risk_dollars"], marg)
        entries.append(e)
    return {"session": session.isoformat(), "asof": mind.asof.isoformat(), "entries": entries, "exits": exits, "equity": equity, "used": {"calls": prem, "spreads": marg}, "caps": {"calls": CAP_PREMIUM * equity, "spreads": level.cap * equity}, "level": level.key, "warnings": list(warnings), "asleep": any(not c.live for s, c in chains.items() if s in SYMS)}


# ---------------------------------------------------------------- words

def leg_text(g: dict, sym: str, n: int = 1) -> str: e = date.fromisoformat(g["expiry"]); return f"{'Buy' if g['side'] > 0 else 'Sell'} {n * g['qty']} {sym} {e:%b %-d} ${g['strike']:g} {'call' if g['right'] > 0 else 'put'}"
def expires(symbol: str) -> date | None: return date(2000 + int(symbol[-15:-13]), int(symbol[-13:-11]), int(symbol[-11:-9])) if len(symbol) > 15 else None      # None = shares
def holding_text(symbol: str, n: int) -> str:
    """'4 sold SPY Dec 31 $713 puts' or '300 SPY shares', from the symbol the exchange uses."""
    if len(symbol) < 16: return f"{abs(n)} {'borrowed ' if n < 0 else ''}{symbol} share{'s' * (abs(n) != 1)}"
    r, t = symbol[:-15], symbol[-15:]; return f"{abs(n)} {'sold ' if n < 0 else ''}{r} {expires(symbol):%b %-d} ${int(t[7:]) / 1000:g} {'call' if t[6] == 'C' else 'put'}{'s' * (abs(n) != 1)}"
def price_text(net: float) -> str: return f"pay ${net:.2f}" if net > 0 else f"receive ${-net:.2f}"
def title(t: dict) -> str: k = [g for g in t["legs"]]; e = date.fromisoformat(k[0]["expiry"]); return f"{t['sym']} {e:%b %-d} " + (f"${k[0]['strike']:g} {'call' if k[0]['right'] > 0 else 'put'}" if len(k) == 1 else f"${k[0]['strike']:g}/${k[1]['strike']:g} put spread")
