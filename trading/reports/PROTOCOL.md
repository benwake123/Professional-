# Research protocol (written before any strategy return was examined)

The target is 100% a year. Testing many ideas until one shows 100% will always "succeed" on
past data, so these rules decide what counts as real.

1. **Time splits.** Index ETFs: train 2008-2018, validate 2019-2022, holdout 2023-2025.
   Single stocks (data starts 2019): train 2019-2021, validate 2022-2023, holdout 2024 onward.
2. **The holdout is locked in code.** `config.research_cutoff()` hides it. Unlocking requires a
   reason and is logged to `holdout_access.jsonl`. It is opened once, for final candidates only.
3. **Every variant is logged** to `trials.jsonl`. The count feeds the deflated Sharpe ratio, which
   raises the bar for significance the more ideas are tried.
4. **Fills cross the full bid-ask spread** on every leg, entry and exit, plus $0.70 per contract
   per side. Better fills are reported only as a sensitivity.
5. **Signals use data up to the 4:00 pm close**; trades fill on the post-close quote (these ETFs
   trade until 4:15). A one-day-delay test is reported for anything that is selected.
6. **Holding period** is 3 to 5 trading days (3 to 7 calendar days).
7. **Selection** uses train and validation only: a candidate must be positive in both, across
   more than one ETF, and must not hinge on one parameter value or one year.
8. **Risk is sized after the edge is measured.** Leverage is not an edge.
9. **Results are reported as found,** including if nothing reaches the target.

---

## Frozen specification (written 2026-12-22, before any 2023-2025 return was computed)

**Strategy** (`optedge/strategy.py`): SPY and QQQ, options 11-20 days to expiry (nearest 14), decided at the close.

| State | Definition | Trade | Size | Limit |
|---|---|---|---|---|
| panic | VIX > VIX3M, at most 5 stress days in the last 21 | buy 25-delta call, sell 30-delta put, buy 10-delta put | full | one new trade a day, 5 open per ETF |
| dip | above the 200-day average and 5-day fall larger than one normal 5-day move, still fresh | sell 35-delta put, buy 10-delta put | full | same five slots |
| stale | panic or dip that is no longer fresh | same as panic | half | same five slots |
| up | above the 200-day average | buy 35-delta call, sell 35-delta put, buy 10-delta put | half | 1 open per ETF |
| down | everything else | no trade | - | - |

Exit after 5 sessions, or on day 3 or 4 when the exit policy (fitted on all 2008-2022 trades) says so.

**Primary test**: 2023-01-03 to the last date in the archive, same close entry, today's-cost model (identical to development),
4% risk per full-size trade, 48% cap on total open risk.
**Secondary**: quotes exactly as recorded with $0.05 and with $0.65 fees per contract; next-day entry; IWM.

**What I expect** from development (leave-one-year-out): Sharpe about 0.7, about 12% a year at 4% risk, 61% winners.
Three years is short: the standard error of the Sharpe ratio is about 0.58, so anything from -0.4 to 1.9 would be consistent.
2023-2025 was a strong bull market, so the comparison that matters is against holding SPY and QQQ at equal risk, and alpha after market exposure.

**No parameter may change after this point.** Whatever comes out is what gets reported.

## Holdout result (run once, 2026-12-22)

2023-01-03 to 2025-12-24, frozen specification, no changes made afterwards.

| Test | Trades | Winners | Avg return on risk | CAGR | Sharpe | Max drawdown | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|
| **Primary (4% risk)** | 424 | 58.5% | +4.0% | +14.2% | 0.81 | -20.8% | +12.2% | +20.0% | +10.1% |
| Quotes as recorded | 424 | 58.5% | +3.6% | +12.8% | 0.74 | -21.5% | +13.0% | +16.7% | +8.3% |
| Quotes as recorded, $0.65 fee | 424 | 58.3% | +3.4% | +12.0% | 0.70 | -21.6% | +12.1% | +15.8% | +7.8% |
| Next-day entry | 425 | 58.8% | +3.8% | +11.7% | 0.71 | -24.2% | +18.8% | +10.2% | +6.1% |
| IWM only | 171 | 59.7% | +4.3% | +8.7% | 0.96 | -9.9% | +1.4% | +20.9% | +4.5% |
| 8% risk | 424 | 58.5% | +4.0% | +26.2% | 0.81 | -38.3% | +24.2% | +36.4% | +17.7% |
| *Hold SPY* | | | | +23.9% | 1.47 | -18.8% | +26.2% | +24.9% | +19.2% |
| *Hold QQQ* | | | | +34.4% | 1.58 | -22.8% | +54.9% | +25.6% | +22.7% |

The result matches the prediction, and every year was profitable. It did **not** beat simply holding the index in this bull market:
after market exposure (beta 0.20 SPY, 0.59 QQQ) alpha was -8.1% a year (t = -1.15).
