# Research notes

What was tried, what survived, and how far to trust it. The rules of the game and the results of the locked tests are in [PROTOCOL.md](PROTOCOL.md).

## In short

* **The task:** a systematic options strategy with holds of a few days to two weeks, 100% a year, and almost every trade a winner.
* **What came out:** +65% a year from 2023 to 2025 on real quotes it had never seen, with 65% winners and a fall of 46% on the way.
  2026 has no full set of real quotes, so a model priced it. It says +22%; between −5% and +18% is more likely.
* **What it is:** mostly a leveraged bet on rising markets with a fixed worst case per trade. On unseen data the part that the index does not explain is
  too small to tell from zero.
* **What it is not:** 100% a year with almost every trade a winner. At the aggressive level it made 107% a year in the development years and 94.5% on the unseen
  years 2023 to 2025, with falls of 58% and 66%. Put spreads without a stop win 95% of the time, but then one bad day
  costs up to 37% of the account.
* **How much was tried:** about 840,000 combinations in round two and 966 logged variants in round one. With that many, good results in the development years
  prove little. Only the unseen years count.

## The ideas asked for

| Model | In the final system | What it showed |
|---|---|---|
| Machine learning | **in charge** | Two boosted-tree models, extra-trees, ridge and logistic regression pick the side and the size. It works as a filter for calls. As a forecast of market direction it had a correlation of about zero |
| Black–Scholes | yes | implied volatility, deltas, the value of every leg |
| Numerical simulation | yes | look-alike days for the odds of each trade, 20,000 reshuffled years for the odds page |
| Moving averages | yes, as inputs | distance from the 20, 50 and 200-day average are three of the 43 readings. Alone, the 200-day average beat always holding by 0.04% a week |
| Markov decision process | no | It solved for the best moment to sell. On real quotes 2011-2022 its Sharpe ratio was 0.69 to 1.00, against 1.07 for a fixed target and stop |
| Heston, and Bates with jumps | no | fitted to 10,470 daily surfaces with a typical error of 0.67 volatility points. Describes prices well, predicts nothing |
| GARCH and HAR volatility forecasts | no | correlation 0.80 to 0.84 with what volatility did, but option prices know that already |
| Statistical factor models | no | stocks stretched away from their market and sector factors bounced 0.5% in panics, too little for option costs |

## Round one: simple rules by market state

SPY, QQQ, IWM and about 1,600 single stocks, real quotes, every spread paid in full. 966 variants are logged in `trials.jsonl`.

| Idea | Result after costs |
|---|---|
| Buying straddles and strangles | −5% to −22% of the money at risk per trade |
| Iron condors and iron flies | −5% to −11% per trade |
| Buying puts | −6% to −23% per trade |
| Calendars | −2% to −19% per trade, in every period |
| Selling premium only when it looks rich | as bad when rich as when cheap |
| Holding weekly options to expiry | calls slightly above zero, not reliably; the rest lost |
| Month-end, options-expiry and Fed-day effects | strong before 2008, gone or reversed since |
| Breakouts, momentum, golden cross | −0.1% to +0.2% a week against simply holding |
| Volatility of one ETF against another | −5% to −12% per trade |
| Options on about 1,600 single stocks | near zero at mid prices, −5% to −22% after spreads |
| Dips in sector ETFs | +0.12% a week, too small |
| Betting on declines in a downtrend | worked after 2008, failed from 1990 to 2007 |

The survivor (`optedge/strategy.py`) bought risk reversals in fresh panics and dips. Unseen 2023-2025: **+14% a year, Sharpe 0.81, worst fall −21%**. Real, but far from the goal.

## Round two: target, stop, and more trades as the account grows

**1. A price model for the years without quotes** (`s92`, `s103`, `s108`, `s111`). The archive has one quote a day, from 2008 for SPY and from 2011 for QQQ. To see the years
before, a volatility smile was fitted to the real quotes of 2011-2022 and driven by VIX, VXN and SKEW.

**2. The search** (`s93` to `s107`). 588,800 mixes of target, stop and time limit for 60 structures, 5 expiries and 4 market states. Bets on falling prices and bought straddles
lost money in at least one era in practically every combination. Bets on rising prices paid after panics and dips with most structures, but such days are rare. On ordinary days
nearly all calls failed. To trade every day, something better than a label for the market was needed.

**3. The filter** (`s98` to `s100`, `s109`, `s113`). Each 1 January five models are retrained on everything since 1990 up to 16 days earlier, on 43 readings known at the close.
They learn the profit of a one-week 30-delta call that is sold once it is up 25%. The score is the rank of today's prediction among the last 750 sessions.

**4. Real quotes** (`s110`, `s112`, `s115`). What looked good on model prices was repeated on real quotes of 2011-2022. Most of it shrank, some of it vanished.

**5. Two engines** (`s114`, `s116`). Calls on days the filter likes, put spreads on the others. The two hardly move together (correlation 0.1). On real quotes 2011-2022 both together had
a Sharpe ratio of 1.25, calls alone 1.15, put spreads alone 0.68.

### Mistakes caught on the way

Each of these made results look better than they were. They are listed because a backtest is only as good as the errors somebody looked for.

* Cheap put spreads showed a Sharpe ratio of 6. The first smile model priced far puts 50% too high. It was refitted with straight wings.
* The filter had partly learned the *errors* of the price model. Adding SKEW and the long-term trend to the price model removed them.
* Options that expired while still held have no later quotes, and such trades were left out. Most were losers, because winners had been sold by then. It lifted the Sharpe ratio of
  one variant from 0.9 to 1.7. They now settle at the ETF's closing price on the expiry day.
* The SKEW index is published after the close. The filter now sees yesterday's value.
* Opening prices of the S&P 500 index are stale before 2006, which hides gaps from stop orders. SPY's own prices are used.
* Targets hit *during* the day looked great, but the archive cannot confirm them. Only closing prices count, in the tests and in the live program.
* Model prices still flatter: +91% instead of +68% a year in 2011-2022, and +181% instead of +65% in 2023-2025. **Read 1997-2010 and 2026 with that in mind.**

### Why these numbers

Development years, standard level, everything else unchanged (`s118`, `s121`):

| Change | 2011-2022, real quotes | Worst fall | 1997-2010, model quotes | Worst fall |
|---|---|---|---|---|
| **As traded** | **+68%** | −40% | **+59%** | −65% |
| One day late | +57% | −55% | +49% | −69% |
| Two days late | +53% | −66% | +44% | −66% |
| Double the bid-ask spread | +41% | −45% | +41% | −68% |
| Calls from a score of 0.40 | +72% | −42% | +55% | −72% |
| Calls from a score of 0.60 | +66% | −39% | +53% | −68% |
| 15-delta calls | +70% | −44% | +64% | −64% |
| 30-delta calls | +59% | −49% | +47% | −67% |
| Calls two weeks out | +63% | −43% | +62% | −66% |
| Take profit at 25% | +54% | −37% | +67% | −53% |
| Take profit at 100% | +63% | −61% | +45% | −79% |
| Stop at 35% | +56% | −37% | +39% | −51% |
| No stop on calls | +77% | −45% | +69% | −64% |
| Hold winners at least 3 days | +61% | −60% | +42% | −82% |
| Out after 8 days instead of 5 | +73% | −41% | +63% | −70% |

No single number carries the result. Taking profits early and letting calls lose 60% beats a tight stop: cheap calls swing a lot, and a tight stop sells the ones that come back.

**Luck.** The filter's dates were scrambled 200 times, keeping its ups and downs. None of the 200 had as good a Sharpe ratio as the real one. The median scrambled filter made 30% a year, the best 66%.
This tests the timing, not the choice of the trades, which were picked from many.

### Ideas dropped

Sharpe ratios here are for trades of a fixed size, one after another, not for a whole account.

| Idea | Result |
|---|---|
| The same calls on IWM | +2% per trade against +13% on SPY and QQQ |
| Puts when the filter is bearish | lost money in every period, Sharpe −1.1 to −1.2. With a filter trained on puts −0.1 to −0.6 |
| Call spreads instead of single calls | Sharpe 0.28 to 0.73 against 0.88 |
| Selling a put to pay for the call | Sharpe 0.44 to 0.59 against 0.88 |
| Put spreads closer to the market | no more profit, worst fall 1997-2010 up to −90% instead of −65% |
| Calls about a month out | +8% per trade against +13% |
| Put spreads without a stop | win 95% of the time instead of 86%, whole account +70% a year instead of +68%, but worst day −37% instead of −12% and worst fall −57% instead of −40% (2011-2022) |
| Bonds, credit, currencies, world markets, Fed dates as extra inputs | did not improve the filter |
| Training on the last ten years only | Sharpe 0.85 instead of 0.90 from a score of 0.50, 0.84 instead of 0.99 from 0.67 |

## What a year can look like

20,000 years built from blocks of 20 daily results, 1997-2026 (`s121`). "Half" assumes that only half of the past gains continue.

| Level | Typical year | 1 in 20 worst | 1 in 20 best | Doubles | Ends in a loss | Falls 30% on the way | Falls by half |
|---|---|---|---|---|---|---|---|
| Careful | +34% | −11% | +97% | 4% | 12% | 7% | 0.1% |
| **Standard** | **+63%** | −25% | +236% | 32% | 15% | 54% | 8% |
| Aggressive | +90% | −47% | +511% | 47% | 20% | 91% | 42% |
| Careful, half | +14% | −25% | +67% | 1% | 30% | 16% | 0.4% |
| Standard, half | +19% | −46% | +145% | 12% | 35% | 68% | 17% |
| Aggressive, half | +14% | −69% | +266% | 22% | 43% | 95% | 58% |

**Account size**, 2023-2025, standard level: $5,000 −4% a year, $10,000 +73%, $25,000 +57%, $100,000 +66%, $1 million +69%. Below $10,000 one contract is too big a share.

## Data and costs

| What | From |
|---|---|
| Option chains, SPY and IWM 2008-2025, QQQ 2011-2025 | github.com/lambdaclass/options_portfolio_backtester, release data-v1 |
| SPY option quotes 2026 | DoltHub, post-no-preference/options |
| Daily prices since 1950 | Yahoo Finance |
| VIX, VIX3M, SKEW and others | CBOE |
| Yields and credit | FRED |

Market data is not stored in this repository, only results. Every leg is bought at the ask and sold at the bid, at entry and at exit, unless it expires. Spreads before 2023 are set to today's widths, because that is what trading costs now.
Fees are 5 cents per contract (commission-free broker). Prices are scaled to today's level so that contract sizes are realistic. Tax, and interest on idle cash, are left out.

## What is weak

1. **It is long the market.** In a long decline it can lose: −31% in 2001, −15% in 2008, −22% in 2022.
2. **The unseen data is used up.** 2023 to 2026 have been opened. Tuning further on them would only produce better-looking numbers. The one clean test left is trading forward on paper, which the program now does.
3. **The filter is weaker than it looked.** In the unseen years the lowest scores did well too.
4. **Stops are checked once a day.** A gap goes through them.
5. **Alpaca is untested.** The order handling follows its documentation and passes against an imitation, but has not met the real service.

## Repeat it

```bash
./.venv/bin/pip install -r requirements-research.txt
```

```bash
./.venv/bin/python research/get_data.py
```

```bash
./.venv/bin/python research/get_round2.py
```

```bash
./.venv/bin/python research/run_round2.py
```

The last one takes about four minutes and was checked from raw data in an empty folder: every score, every trade and every number on the dashboard came out identical.
The scripts are numbered in the order they were run: `s00` to `s82` round one, `s90` to `s121` round two. Scripts `s15` and `s20` to `s26` (single stocks) need a separate archive of stock options that `get_data.py` does not download.

To use a new price model or filter in the live program, copy `data/smile_wings.json` to `optedge/filter/smile.json`.

## Reading

Methods taken from:

* Heston (1993), *A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options*, Review of Financial Studies
* Bates (1996), *Jumps and Stochastic Volatility: Exchange Rate Processes Implicit in Deutsche Mark Options*, Review of Financial Studies
* Fang and Oosterlee (2008), *A Novel Pricing Method for European Options Based on Fourier-Cosine Series Expansions*, SIAM Journal on Scientific Computing
* Andersen (2008), *Simple and Efficient Simulation of the Heston Stochastic Volatility Model*, Journal of Computational Finance
* Yang and Zhang (2000), *Drift-Independent Volatility Estimation Based on High, Low, Open, and Close Prices*, Journal of Business
* Corsi (2009), *A Simple Approximate Long-Memory Model of Realized Volatility*, Journal of Financial Econometrics
* Politis and Romano (1994), *The Stationary Bootstrap*, Journal of the American Statistical Association
* Bailey and López de Prado (2014), *The Deflated Sharpe Ratio*, Journal of Portfolio Management
* Avellaneda and Lee (2010), *Statistical Arbitrage in the US Equities Market*, Quantitative Finance
* Nagel (2012), *Evaporating Liquidity*, Review of Financial Studies
* Duarte, Jones, Khorram, Mo and Wang, *Too Good to Be True: Look-Ahead Bias in Empirical Options Research*, Review of Financial Studies

Read for ideas and for warnings:

* Santa-Clara and Saretto (2009), *Option Strategies: Good Deals and Margin Calls*, Journal of Financial Markets
* Goyal and Saretto (2009), *Cross-Section of Option Returns and Volatility*, Journal of Financial Economics
* Cremers and Weinbaum (2010), *Deviations from Put-Call Parity and Stock Return Predictability*, Journal of Financial and Quantitative Analysis
* Boyer and Vorkink (2014), *Stock Options as Lotteries*, Journal of Finance
* Simon and Campasano (2014), *The VIX Futures Basis: Evidence and Trading Strategies*, Journal of Derivatives
* Park (2015), *Volatility-of-Volatility and Tail Risk Hedging Returns*, Journal of Financial Markets
* Andersen, Fusari and Todorov (2017), *Short-Term Market Risks Implied by Weekly Options*, Journal of Finance
* Johnson (2017), *Risk Premia and the VIX Term Structure*, Journal of Financial and Quantitative Analysis
* Choi, Mueller and Vedolin (2017), *Bond Variance Risk Premiums*, Review of Finance
* Gao, Xing and Zhang (2018), *Anticipating Uncertainty: Straddles around Earnings Announcements*, Journal of Financial and Quantitative Analysis
* Becker, Cheridito and Jentzen (2019), *Deep Optimal Stopping*, Journal of Machine Learning Research
* Huang, Schlag, Shaliastovich and Thimme (2019), *Volatility-of-Volatility Risk*, Journal of Financial and Quantitative Analysis
* Muravyev and Pearson (2020), *Options Trading Costs Are Lower than You Think*, Review of Financial Studies
* Chordia, Kurov, Muravyev and Subrahmanyam (2021), *Index Option Trading Activity and Market Returns*, Management Science
* Bali, Beckmeyer, Mörke and Weigert (2023), *Option Return Predictability with Machine Learning and Big Data*, Review of Financial Studies
* Heston, Jones, Khorram, Li and Mo (2023), *Option Momentum*, Journal of Finance
* Dew-Becker and Giglio (2025), *The Decline of the Variance Risk Premium: Evidence from Traded and Synthetic Options*, Federal Reserve Bank of Chicago
