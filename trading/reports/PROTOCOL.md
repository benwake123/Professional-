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

---

# Second strategy: two engines and a learned filter

## Frozen specification (written 2026-12-22, before any 2023-2026 return of this strategy was computed)

**Why a second round.** The first strategy works but earns 11-14% a year. This one was built on 1990-2022 data only.
2023-2025 has been opened once, for the first strategy, so for this one it is a clean but second look. 2026 has never been opened for any strategy.
Prices from 2025-2026 were used for one thing only: checking how option prices move inside a day (time decay, spreads), never for returns.

**Filter.** Five models (two gradient-boosting machines, extra-trees, ridge, logistic) are retrained each 1 January on everything since 1990 up to 16 days earlier.
Target: profit of a one-week 30-delta call. Inputs: 43 price, volatility and calendar features known at the close (SKEW index lagged one day).
Score = percentile of the average prediction rank within the last 750 sessions, per ETF.

| | Engine A: score >= 0.50 | Engine B: score < 0.50 |
|---|---|---|
| Trade | buy a 20-delta call, Friday nearest to 21 days (17-26) | sell a 10-delta put, buy a 3-delta put, Friday nearest to 7 days (7-11) |
| Size (standard) | 0.75% of the account; twice that from 0.67, three times from 0.80 | 8% of the account in margin, at most 40% in all spreads |
| Take profit | +50% of the premium | 90% of the credit kept |
| Stop loss | -60% of the premium | loss of twice the credit |
| Time limit | 5 sessions | expiry (at most 9 sessions) |
| Limit | one new trade per ETF and day, 5 open per ETF | same |

SPY and QQQ only. All decisions once a day, at the close. Full bid-ask spread paid at entry and exit, today's spread widths.
Risk levels: careful 0.4% / 5% / 25%, standard 0.75% / 8% / 40%, aggressive 1.25% / 10% / 50% (calls per unit / spread margin per trade / spread cap).

**What development shows** (standard level): real quotes 2011-2022 +68% a year, Sharpe 1.25, worst fall -40%, 1 losing year of 12;
model quotes 1997-2010 +59% a year, Sharpe 1.10, worst fall -65%, 3 losing years of 14.

**What I expect.** Selection always flatters: about a third of the Sharpe ratio usually disappears on new data, so 0.7-0.9 rather than 1.25,
which would be 25-45% a year at the standard level. Three years is short (standard error of the Sharpe ratio 0.58), one year shorter still (1.0).

**Tests, in this order, each run once:**
1. 2023-01-03 to 2025-12, real quotes, SPY and QQQ, all three risk levels.
2. 2026-01-02 to 2026-12-21, model quotes for both ETFs with every model input known at the time; SPY trades repeated on real quotes where the archive has them.

**No parameter may change after this point.** Whatever comes out is what gets reported.

## Test results (each test run once, 2026-12-22; nothing was changed afterwards)

### Test 1: 2023-01-03 to 2025-12-23, real quotes

| Level | Trades | Winners | Calls: winners, average | Spreads: winners, average of margin | CAGR | Sharpe | Worst fall | Worst day | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Careful | 1370 | 65.0% | 49.6%, +12.2% | 87.0%, +1.21% | +34.8% | 1.20 | -25.8% | -6.1% | +36.2% | +42.5% | +25.6% |
| **Standard** | 1367 | 64.8% | 49.6%, +12.2% | 86.8%, +1.16% | **+65.3%** | **1.18** | **-45.6%** | -11.8% | +72.1% | +87.0% | +39.3% |
| Aggressive | 1372 | 64.9% | 49.6%, +12.2% | 86.9%, +1.18% | +94.5% | 1.15 | -65.8% | -19.7% | +107.9% | +143.9% | +43.6% |
| *Hold SPY* | | | | | +23.8% | 1.46 | -18.8% | | | | |
| *Hold QQQ* | | | | | +34.3% | 1.57 | -22.8% | | | | |

| Variation | CAGR careful / standard / aggressive | Sharpe, standard | Worst fall, standard |
|---|---|---|---|
| $3 per contract to close spreads by hand on expiry day | +32.4% / +60.8% / +88.8% | 1.13 | -45.7% |
| Every trade one day late | +34.5% / +66.7% / +98.7% | 1.21 | -47.9% |

### Test 2: 2026-01-02 to 2026-12-21, model quotes

| Level | Trades | Winners | Calls: winners, average | Spreads: winners, average of margin | Result | Sharpe | Worst fall | Worst day |
|---|---|---|---|---|---|---|---|---|
| Careful | 439 | 58.1% | 42.4%, +5.0% | 82.9%, +0.59% | +15.8% | 0.69 | -25.1% | -5.4% |
| **Standard** | 434 | 57.8% | 42.4%, +5.0% | 83.0%, +0.65% | **+22.4%** | **0.64** | **-44.8%** | -10.2% |
| Aggressive | 436 | 58.0% | 42.4%, +5.0% | 83.2%, +0.67% | +21.1% | 0.64 | -65.3% | -17.1% |
| *Hold SPY* | | | | | +8.5% | 0.59 | -11.6% | |
| *Hold QQQ* | | | | | +10.9% | 0.57 | -19.9% | |

| Variation | Result careful / standard / aggressive | Sharpe, standard | Worst fall, standard |
|---|---|---|---|
| $3 per contract to close spreads by hand on expiry day | +13.3% / +22.0% / +17.9% | 0.64 | -44.8% |
| Every trade one day late | +21.7% / +32.8% / +27.7% | 0.78 | -48.1% |

**The same SPY trades valued on real 2026 quotes** (`s120`). The free archive never quotes one contract twice, so every trade was valued on
the volatility surface of each day. On 2021-2022, where the true quotes are known, this method gives +2.8% for the average call against a true +2.0%.

| | Trades | Average, real surface | Average, model | Winners, real surface | Winners, model |
|---|---|---|---|---|---|
| Calls on the days the strategy traded | 130 | +7.0% | +9.7% | 45.4% | 43.8% |
| Calls on every day | 232 | -6.9% | +1.7% | 37.5% | 39.7% |
| Spreads on the days the strategy traded | 102 | +0.95% | +0.67% | 84.3% | 83.3% |
| Spreads on every day | 232 | +0.87% | +0.50% | 84.9% | 84.5% |

Real options cost 7 to 9% more than the model said. As a whole account (standard level), SPY alone made **+26.4%** on real prices and +32.7% on model prices.

**How far model prices can be trusted.** In years that have both, the same strategy looks much better on model prices than it was:

| Standard level | Real quotes | Model quotes |
|---|---|---|
| 2011-2022 | +68.4% a year | +91.3% a year |
| 2023-2025 | +65.3% a year | +181.2% a year |

No real 2026 quotes for QQQ had been found when this was written. With SPY on real prices, the whole account of 2026 comes to:

| QQQ calls in 2026 | Account, standard level |
|---|---|
| as the model says | +18% |
| overrated by the model as much as the SPY calls of 2026 (2.4 points a trade) | +13% |
| overrated by the model as much as the QQQ calls of 2023-2025 (11.8 points a trade) | -5% |

**So the honest answer for 2026 is somewhere between -5% and +18%, not +22%.** This check was made after the test (`s121`, `gap`). It changed no rule.

> **Replaced on 2026-12-23.** A free source with complete 2026 quotes for both ETFs turned up after all. On these real quotes the second strategy **lost 17% in 2026**, worse than this whole range.
> Everything above and below that rests on model prices for 2026 is too good. The real numbers are at the end of this page.

### What the results say

**Against the expectation.** Expected: Sharpe 0.7 to 0.9 and 25 to 45% a year. Found: 1.18 and 65% in 2023-2025, and 0.64 and 22% in 2026 on model prices (less on
real ones, see above). Both are within the margin of error written down beforehand.

**Against the goal of 100% a year.** Not reached. At the standard level no unseen year doubled the account. The aggressive level did in 2023 and 2024,
made 44% and 21% in the other two years, and lost two thirds of its value on the way.

**Against the index.** The strategy is mostly a leveraged bet on rising markets. Its daily returns moved 2.2 times as much as SPY and QQQ. That much index,
bought with borrowed money at the Treasury-bill rate, would have done this:

| Standard level | Strategy | Half SPY and half QQQ, 2.2 times |
|---|---|---|
| 2023-2025 | +65.3% a year, Sharpe 1.18, worst fall -45.6% | +56.8% a year, Sharpe 1.35, worst fall -42.0% |
| 2026, model prices | +22.4%, Sharpe 0.64, worst fall -44.8% | +12%, Sharpe 0.48, worst fall -33.3% |
| All four years | +53.8% a year, Sharpe 1.05, worst fall -45.9% | +44.6% a year, Sharpe 1.11, worst fall -42.2% |

With the middle estimate for 2026 (+13%) the strategy and the borrowed index finish that year level.

The part of the return that the index does not explain is +1 to +2% a year in 2023-2025 (t = 0.1), +11% in 2026 (t = 0.3) and +6% together (t = 0.3).
None of these can be told apart from zero. In the design years it was +37% a year (t = 3.4), in the model years +47% (t = 4.3), but those are the
years the strategy was built on. **So far there is no proof on unseen data that this beats simply owning more of the index.**

**The filter.** In the design years calls bought on all days made +8.6% on average and those on the filter's days +12.8%. In 2023-2025 it was +8.0% and +12.2%,
the same gap. But the order inside the score was not clean on unseen data: the lowest quarter of scores made +10.7%, more than the band from 0.50 to 0.67 (+8.8%).

**How much was tried.** About 840,000 combinations of trade, expiry, target, stop and market state, all on data before 2023, most of them near copies of each other
(`trials_round2.csv`). The best of that many *independent* coin flips would show a Sharpe ratio of about 1.4 over twelve years, so the 1.25 of the
design years proves nothing by itself. Only the locked tests count: three years on real quotes and one on model prices.

### Known flaws

* One input of the filter, the number of sessions left in the month, was about 7 too low for the last 14 sessions of the 2026 test, because the program counted the
  sessions in its data file and the file ended on 21 December. The live program counts the exchange calendar. The test was not run again.
* The live program gets its data from Yahoo and CBOE and trains its own copy of the models. Its scores correlate 0.995 to 0.998 with the tested ones.
  On 2 to 3% of days the score lands on the other side of 0.50 and the other engine trades. This comes from the random draws inside the tree models.
* The tests decide on the closing price, the live program at 3:45 pm. Trading a full day late did not hurt in either test, so 15 minutes should not matter.
* Idle cash earned nothing in the tests, which makes them slightly too low. Tax is not included, which makes them too high.

---

# Third version: the same two engines, better timed, and a third one on bonds

## Frozen specification (written 2026-12-23, before any result of these rules after 2022 was computed)

**What changes against the second strategy.** The filter, the contracts of calls and put spreads, and their targets and stops stay as they are.

| | Second strategy | Third version |
|---|---|---|
| Calls: when | any day with a score >= 0.50 | same score, but only on the first two sessions of a calendar week, and only if another session follows in that week |
| Calls: how long | up to 5 sessions | up to 3 sessions, and never over a weekend (whichever comes first; at least one session) |
| Calls: size | 1, 2 or 3 units by score (0.67, 0.80) | 2 units when 60/40 funds are short of stocks, else 1. Signal: 26 simulated 60/40 funds (S&P 500, IEF with dividends) that rebalance after 0 to 2.5 points of drift; their average distance from 60% is in the lowest third of the last 750 sessions (`optedge/filter/flows.py`) |
| Put spreads | score < 0.50, any day | unchanged |
| Bond calls | - | every month, three sessions before the last one: buy a 65-delta TLT call, Friday nearest to 16 days; sell at the last close of the month, or at +100% / -75% of the premium |
| Bond puts | - | at the last close of a month in which the S&P 500 was ahead of TLT (with dividends) between the previous month-end and the 15th session: buy a 65-delta TLT put, Friday nearest to 16 days; sell five sessions later, or at +100% / -75% |

| Level | Call, per unit | Spread margin per trade / all together | Bond call | Bond put |
|---|---|---|---|---|
| Careful | 1.0% | 5% / 25% | 5% | 2% |
| Standard | 1.9% | 8% / 40% | 10% | 4% |
| Aggressive | 3.0% | 10% / 50% | 15% | 6% |

All options bought together may use at most 45% of the account. Decisions once a day at the close, full bid-ask spread paid both ways.

**What development shows** (standard level, 1997-2022 data only):

| | 2004-2010, model quotes | 2011-2022, real quotes |
|---|---|---|
| Second strategy | +42% a year, Sharpe 0.87, worst fall -46% | +68%, 1.25, -40% |
| **Third version** | **+135%, 1.83, -40%** | **+116%, 1.84, -39%** |
| Third version, everything one day late | +91%, 1.65, -53% | +101%, 1.85, -39% |
| Third version, bond options 10% dearer and double their spread | +118%, 1.71, -40% | +110%, 1.78, -38% |
| Third version without bond trades | +68%, 1.26, -43% | +74%, 1.44, -36% |

TLT options are priced by a model in all of these years (VXTLT times the smile of January and February 2026, made 5% dearer), because no free history of real quotes exists before 2026.

**How much was tried.** About 1,000 variants in 42 scripts (`research/s130` to `s171`), on top of the 840,000 near-copies of the second strategy. The rejected ideas are listed in RESEARCH.md.

**What was already known about the test years.** They are not untouched:
* 2023-2025 and 2026 were opened once each for the second strategy. Its results there are known, but not split by day of the week, by fund signal or by hold.
* TLT was never looked at after 2022. But two blogs read before this test report that the month-end rise of TLT went on until 2026 on average, weak in 2023-2024 and strong in 2025,
  and the blog behind the bond put probably used the same years. The paper behind the fund signal says its effect "strengthened" through 2025, without numbers.
* The real quotes of 2026 were used for January and February only, for spreads and the smile, never for results. SPY calls and spreads of 2026 were once priced on real quotes, as an average, for the second strategy.

**What I expect.** Half to two thirds of a selected Sharpe ratio usually survive: 0.9 to 1.2 instead of 1.84, which is about 35 to 65% a year at the standard level. Per trade: calls +6 to +10% of the
premium (standard error about 4 points), bond calls about +8% (8), bond puts about +10% (15).

**Tests, each run once, by one script (`research/s165_locked_tests.py`), both versions on the same data:**
1. 2023-01-03 to 2025-12-23: real quotes for SPY and QQQ, TLT on the model.
2. 2026-01-02 to 2026-12-21: every option on its own real closing quotes, chosen by the live program's code. SPY from 2 January, QQQ and TLT from 20 January, when the source begins.

**Decision rules, fixed now.** Over both tests together:
* The third version goes live only if its Sharpe ratio (standard level, daily results of both tests in a row) is above that of the second strategy. Otherwise the second strategy stays.
* A new part stays only if it helped: the week rule, if calls bought by it made more per trade than calls with the old exits bought on the filter's other days; the double size, if double-size calls made
  more per trade than the others; bond calls and bond puts, each if their average result after costs is above zero. A part that fails is taken out and nothing replaces it.
* Passing is weak evidence (see the standard errors), failing as well. Everything is reported, whatever comes out.

**Known flaw, same for both versions.** The stored scores of the last 14 sessions of 2026 have the sessions-left-in-the-month input too low (see above).

## Test results (each test run once, 2026-12-23; nothing was changed afterwards)

How the runs went: the first start of the 2026 test stopped with an error and had printed no result. The second start is the test. Every start is in `holdout_access.jsonl`.
The error came from reading the raw files: an evening with an empty file turned the prices into a type that cannot be sorted. The second start read the copy saved by the first one, where they are proper numbers.
(This page first gave another reason, too few quotes in one option series. That was wrong, and came out when the test was repeated from the raw files.)

### Test 1: 2023-01-03 to 2025-12-23

| | Trades | Winners | Stock calls: winners, average | Put spreads: winners, average of margin | Bond trades: winners, average | A year | Sharpe | Worst fall | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Second strategy, careful | 1370 | 65.0% | 49.6%, +12.2% | 87.0%, +1.21% | - | +34.8% | 1.20 | -25.8% | +36.2% | +42.5% | +25.6% |
| **Second strategy, standard** | 1367 | 64.8% | 49.6%, +12.2% | 86.8%, +1.16% | - | **+65.3%** | **1.18** | **-45.6%** | +72.1% | +87.0% | +39.3% |
| Second strategy, aggressive | 1372 | 64.9% | 49.6%, +12.2% | 86.9%, +1.18% | - | +94.5% | 1.15 | -65.8% | +107.9% | +143.9% | +43.6% |
| Third version, careful | 1043 | 69.2% | 47.0%, +7.1% | 86.9%, +1.20% | 56.9%, +10.4% | +34.7% | 1.27 | -24.5% | +53.7% | +30.6% | +21.2% |
| **Third version, standard** | 1046 | 69.2% | 47.0%, +7.1% | 86.8%, +1.17% | 56.9%, +10.4% | **+68.0%** | **1.25** | **-42.4%** | +114.2% | +61.5% | +36.0% |
| Third version, aggressive | 1052 | 69.5% | 47.0%, +7.1% | 87.1%, +1.22% | 56.9%, +10.4% | +98.0% | 1.20 | -58.3% | +183.0% | +90.9% | +42.1% |

### Test 2: 2026-01-02 to 2026-12-21, real quotes for everything

| | Trades | Winners | Stock calls: winners, average | Put spreads: winners, average of margin | Bond trades: winners, average | Result | Sharpe | Worst fall |
|---|---|---|---|---|---|---|---|---|
| Second strategy, careful | 403 | 54.8% | 38.1%, -3.4% | 80.5%, -0.31% | - | -7.2% | -0.22 | -25.2% |
| **Second strategy, standard** | 401 | 54.1% | 38.1%, -3.4% | 79.0%, -0.35% | - | **-17.1%** | **-0.24** | **-43.9%** |
| Second strategy, aggressive | 403 | 54.1% | 38.1%, -3.4% | 78.6%, -0.28% | - | -33.8% | -0.22 | -64.3% |
| Third version, careful | 294 | 60.2% | 40.7%, -7.4% | 79.5%, -0.42% | 20.0%, -26.2% | -27.1% | -1.38 | -34.4% |
| **Third version, standard** | 294 | 60.5% | 40.7%, -7.4% | 80.1%, -0.37% | 20.0%, -26.2% | **-51.3%** | **-1.54** | **-59.1%** |
| Third version, aggressive | 300 | 60.0% | 40.7%, -7.4% | 78.4%, -0.56% | 20.0%, -26.2% | -68.7% | -1.48 | -76.4% |
| *Hold SPY* | | | | | | +8.5% | 0.59 | -11.6% |
| *Hold QQQ* | | | | | | +10.9% | 0.57 | -19.9% |

### The decision

Both tests in a row, standard level:

| | A year | Sharpe | Worst fall | $1 became |
|---|---|---|---|---|
| **Second strategy** | **+39.4%** | **0.89** | -45.6% | $3.71 |
| Third version | +23.3% | 0.66 | -67.0% | $2.29 |
| *Hold SPY* | +19.3% | 1.22 | -18.8% | $2.01 |
| *Hold QQQ* | +27.4% | 1.25 | -22.8% | $2.60 |

**The third version is rejected (0.66 is below 0.89). The second strategy stays.** The parts, by the rules fixed beforehand:

| Part | Result | |
|---|---|---|
| Week rule for calls | +3.8% a trade (542 calls), against +8.8% for calls with the old exits bought later in the week | failed |
| Double size when the 60/40 funds are short of stocks | +13.0% (182 calls, standard error 6.2) against -0.9% (360 calls, 3.6). In 2026 alone it was -8.8% against -5.9% | passed |
| Bond calls | +1.3% (44 trades, standard error 7.3). 2026 alone: -26.7% (9 trades) | passed, barely |
| Bond puts | +5.3% (29 trades, standard error 14.8). 2026 alone: -25.5% (6 trades) | passed, barely |

"Passed" means only that the number is on the right side of the line. None of the three is far enough from it to be sure.

### What this says about the second strategy

* **2023 to 2026 on real quotes: +39.4% a year, Sharpe 0.89, worst fall -45.6%, 1,768 trades, 62% winners.** The expectation written down in the beginning was 0.7 to 0.9 and 25 to 45% a year.
* It moved 2.1 times as much as SPY and QQQ. That much index on borrowed money would have made **+44% a year** with a Sharpe ratio of 1.14 and a worst fall of -40%.
  What the index does not explain is -3% a year (t = -0.2). **On data it had never seen, this strategy has not beaten simply owning more of the index.**
* In 2026 the calls on the filter's days lost 3.4% on average, those on all days 6.2%. The filter still chose better days than average, but that was not enough.

**Are the quotes of 2026 right?** (`s173`) The price of the ETF that calls and puts agree on is within 0.2 basis points (SPY) and 0.4 basis points (QQQ) of the real close in the middle of all evenings, so they were
saved at the right time. Real calls cost 14% more than the model says, and the same calls made -3.5% on real quotes and +6.3% on the model. The model was wrong about 2026, not the quotes.

---

# The challenger: a race on days that nobody has seen

## Frozen specification (written 2026-12-23, before its first trade)

2023 to 2026 have now been opened for everything. No test on past data can decide any more. So the parts that passed run next to the second strategy, on a second practice account with the same start,
the same quotes and the same risk level (`optedge/rules.py`, `RIVAL`; sizes from `s179`).

| | Second strategy (main account) | Challenger (practice account) |
|---|---|---|
| Calls: when, contract, exits | score >= 0.50, 20-delta, +50% / -60% / 5 sessions | the same |
| Calls: size | 1, 2 or 3 units by score, 0.75% each | 1 unit of 1.05%, or 2 when the 26 simulated 60/40 funds are in the lowest third of the last 750 sessions |
| Put spreads | score < 0.50, 8% margin, 40% in all | the same |
| Bond call | - | 6% in a 65-delta TLT call, three sessions before the last one of the month, sold at its close or at +100% / -75% |
| Bond put | - | 2.4% in a 65-delta TLT put at the last close of a month in which stocks led bonds after 15 sessions, sold five sessions later or at +100% / -75% |

Careful: 0.55% per unit, 5% / 25%, 3%, 1.2%. Aggressive: 1.7%, 10% / 50%, 9%, 3.6%.

**What it would have done.** All of these years were known when it was put together, so this is no test:

| Standard level | 2004-2010, model | 2011-2022 | 2023-2025 | 2026 | 2011-2026 |
|---|---|---|---|---|---|
| Second strategy | +42%, 0.87, -46% | +68%, 1.25, -40% | +65%, 1.18, -46% | -17%, -0.24, -44% | +61% a year, 1.16, -46% |
| Challenger | +83%, 1.38, -37% | +97%, 1.57, -43% | +91%, 1.46, -45% | -38%, -0.79, -47% | +83% a year, 1.42, -49% |

**The rule, fixed now.** The race starts on 2026-12-23 and ends after 250 trading days, on 2027-12-21. Whichever has the higher Sharpe ratio of its daily results over these days wins.
If it is the challenger, the main account gets its rules with the next update. If not, the challenger is dropped. Until then neither of them changes. An error in the program may be repaired, and is written down here.

The main account already owns two small put spreads on the first day, opened on 22 December. The challenger starts with the same money and no trades. Both spreads end by 31 December, so this can move the first few days a little.

**How much that proves.** Not much, but more than another look at the past. The two move together closely (correlation 0.93). If the challenger's past advantage is real, it wins such a race 77% of the time.
If both are equally good, it wins half the time (`s180`).

## Errors repaired during the race

**24 December 2026, after the first day.** Signals, contracts, sizes and exits are unchanged.

1. *Version 2 got a practice account of its own for the race.* The main account began to trade at Alpaca on 23 December. There it is filled at other prices, and it misses trades when the computer sleeps at 3:45 pm, while the challenger can catch up on the closing quotes.
   That would have compared two ways of trading, not two sets of rules. Now both sides have the same start ($100,049), the same quotes and the same moment. On the first day both rules sold the same two spreads, so the new account began as a copy of the challenger's.
   The main account, and the two spreads it owned from 22 December, no longer play a part.
2. *A wrong value on the first day.* At 4:17 pm the quotes of many options had already been taken away. The challenger's QQQ spread was valued from what was left, at a loss of $1,224. At the quotes it was opened with, the loss is $9.60.
   Its account value for 23 December was corrected from $98,811.74 to $100,026.60. After the close the program now also looks at the puts below the price before it believes a set of quotes.
3. *Orders at Alpaca*, which no longer touch the race. They were priced with Alpaca's free quotes, and each of those is off by up to 8 cents at random, so some orders could never be filled. They are now priced with Yahoo's quotes, moved from 15 minutes ago to the ETF's current price, and the last step goes a little beyond them.
   An order that was cut off when the Mac fell asleep was written off without asking Alpaca what had become of it. Both were tried again on the real paper service.
