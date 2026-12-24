# Research notes

What was tried, what survived, and how far to trust it. The rules of the game and the results of the locked tests are in [PROTOCOL.md](PROTOCOL.md).

## In short

* **The task:** a systematic options strategy with holds of a few days to two weeks, 100% a year, and almost every trade a winner.
* **What came out:** on real quotes it had never seen it made +65% a year from 2023 to 2025 and lost 17% in 2026. Together that is **+39% a year** over 1,768 trades, 62% of them winners,
  with a fall of 46% on the way.
* **What it is:** mostly a leveraged bet on rising markets with a fixed worst case per trade. The same market risk in plain index, on borrowed money, would have made +44% a year from 2023 to 2026.
* **What it is not:** 100% a year with almost every trade a winner. At the aggressive level it made 107% a year in the development years and 49% on the unseen
  years 2023 to 2026, with falls of 58% and 66%. Put spreads without a stop win 95% of the time, but then one bad day
  costs up to 37% of the account.
* **Round three was meant to make it better and did not.** After about 45 more papers and 1,000 more variants, a third version made +116% a year in the development years instead of +68%.
  On unseen data it made +23% a year instead of +39%, so it was not used. The parts that passed now run as the **challenger** on a second practice account.
* **How much was tried:** 966 logged variants in round one, about 840,000 combinations in round two, about 1,000 variants in round three. With that many, good results in the development years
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
* Model prices still flatter: +91% instead of +68% a year in 2011-2022, +181% instead of +65% in 2023-2025, and +22% instead of −17% in 2026. **Read 1997-2010, which has no real quotes, with that in mind.**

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

## Round three: a better version that was not better

The wish was more profit. About 45 more papers were read (list at the end) and about 1,000 variants tried, again only on years up to 2022 (`s130` to `s171`). Variants were compared
at equal risk: each was scaled until its results swung 45% a year, so that nothing looks better only because it bets more.

### What looked strong up to 2022

| Idea | Development years | Scripts |
|---|---|---|
| **Mixed funds must rebalance.** Funds with 60% stocks and 40% bonds sell what went up and buy what lagged. 26 such funds are simulated. Calls should do better when these funds are short of stocks | Calls when the funds hold many stocks, a middling amount, or few: +1.8%, +4.9%, +16.0% in 1998-2010 and +4.0%, +6.0%, +22.9% in 2011-2022. Other thresholds, sizes and windows gave much the same | `s166` to `s168` |
| **Treasury bonds rise into the end of the month** | TLT calls bought three sessions before the last one: +19% a trade over 227 months, positive in all three periods | `s143` to `s147`, `s154`, `s163` |
| **and fall right after it if stocks had led** | TLT puts for the first five sessions of a month: +31% a trade over 141 months. The same puts bought 5, 8 or 11 sessions later: 0%, −18%, −19% | `s152`, `s170` |
| **Options lose more over weekends** than their price allows for, so buy calls early in the week and sell before the weekend | Checked on IWM, which was not used to find it: apart from the index's own move, calls lost 2% to 6% of their price over a weekend and gained 1% to 5% from Monday to Tuesday | `s130` to `s139`, `s155`, `s156` |

### The test

The third version put all four together. Its rules were frozen in writing, then both versions ran once on the unseen years ([protocol](PROTOCOL.md)):

| Standard level | 2004-2010, model quotes | 2011-2022 | 2023-2025, unseen | 2026, unseen | 2023-2026 | Worst fall 2023-2026 |
|---|---|---|---|---|---|---|
| **Version 2, which trades** | +42% a year | +68% | +65% | −17% | **+39%** | −46% |
| Version 3 | +135% a year | +116% | +68% | −51% | +23% | −67% |

Most of the lead from the development years did not come back. The weekend rule even reversed: calls bought by it made +3.8% a trade, calls bought later in the week and held the old way +8.8%.
**So version 3 was dropped and version 2 stays.**

### Why 2026 went wrong

Looked at after the test, so these are explanations and not discoveries (`s172` to `s178`):

* **The quotes are right.** Calls and puts agree with the closing prices of SPY and QQQ to within 0.4 hundredths of a percent on a typical evening.
* **Calls have become dearer.** Since 2023 they cost about 10% to 20% more than the price model of 1990-2022 says for the same VIX, 14% more in 2026. On the model's prices the calls of 2026 would have made +6.3% on average. On real quotes
  they lost 3.5%.
* **No other call would have saved the year.** Strikes from 10 to 80 delta, one or three weeks out, and six kinds of call spreads all lost money on the filter's days in 2026. Only the 10-delta call three weeks out broke even.
* **Skipping dear calls does not help.** On the filter's days the results show no steady order by price.
* **One blended number hardly helps.** Mixing the filter's score with the fund signal gave a Sharpe ratio of 0.96 to 1.10 in 2023-2026 against 0.93 for version 2 at the same risk, and a worse 2026 in every mix.

### The challenger

Three parts passed their own test, two of them barely: the double size when mixed funds are short of stocks (+13.0% a trade against −0.9%), the bond calls (+1.3%) and the bond puts (+5.3%). Past data cannot settle whether that was luck, because all of it has been
seen now. So a second practice account trades version 2 plus these three parts, next to the main one, from 23 December 2026. After 250 trading days the higher Sharpe ratio wins (`s179`, `s180`).
If its past advantage is real, it wins such a race 77% of the time. If there is none, half the time.

### Ideas dropped in round three

Development years. Sharpe ratios are for the whole account at equal risk, 2011-2022, against the best version at that time.

| Idea | Result | Scripts |
|---|---|---|
| Leave the take-profit order in the market all day | calls make +1.7% a trade instead of +12.8%, because the order sells the big winners too early | `s133`, `s134` |
| Sell options only over the weekend | per weekend, in percent of the margin: put spreads −0.2% to +0.6%, call spreads −0.5% to −1.3%, iron condors −0.3% to −2.1%, iron flies −0.7% to −4.0% | `s140` |
| Calls and straddles on the 10 to 50 most traded stocks, 2019-2022 | calls −17% to +1% a trade, straddles −9% to 0% | `s141` |
| Size by VIX, by realized volatility or by the 200-day average, or bet less after losses | 1.17 to 1.48 against 1.44, and the best of them worse than nothing in 1998-2010 | `s142` |
| Gamma exposure, implied correlation, volatility of VIX, slope of VIX | 1.40 to 1.53 against 1.47, and nearly all worse than nothing in 2017-2022 | `s148`, `s149` |
| Dark-pool index | calls made 9%, 7% and 10% at low, middling and high values | `s148` |
| Bigger calls after bonds have risen for a week | 1.52 against 1.44, but 1.13 against 1.28 in 1998-2010 | `s149`, `s150` |
| TLT puts before Treasury auctions, calls after them | puts −1% to +18% a trade, depending on the day. Bonds did not reliably behave like that from 1980 to 2003, and with somewhat dearer options +8.5% became +2.7% | `s158`, `s159` |
| Bigger bond trades in months of Treasury refunding | the effect was the other way round before 2004 | `s151` |
| Betting on the decay of volatility funds | without its share of the stock market 0.02% a day is left (t = 0.4), and less than nothing since 2013 | `s160` |
| A signal from the rhythm of earnings seasons | 1.59 to 1.60 against 1.69 | `s166` |
| Following trends in gold, silver, oil, copper, emerging markets, the euro and the yen | the next week was not reliably better above a moving average than below it. Only the oil fund came close (t = 2) | `s143` |
| Gold into the end of the month | +0.8% in 2004-2010, nothing since | `s143` |
| The fund signal as part of the filter | 1.70 to 1.79 against 1.86 when it only sets the size | `s167` |
| More entry days or longer holds when the funds are short of stocks | 1.56 to 1.86 against 1.84 | `s171` |

## What a year can look like

20,000 years built from blocks of 20 daily results, 1997-2026 (`s121`). "Half" assumes that only half of the past gains continue.

| Level | Typical year | 1 in 20 worst | 1 in 20 best | Doubles | Ends in a loss | Falls 30% on the way | Falls by half |
|---|---|---|---|---|---|---|---|
| Careful | +34% | −11% | +96% | 4% | 12% | 7% | 0.1% |
| **Standard** | **+61%** | −26% | +231% | 31% | 15% | 54% | 8% |
| Aggressive | +86% | −48% | +497% | 46% | 20% | 92% | 43% |
| Careful, half | +13% | −25% | +66% | 1% | 31% | 16% | 0.4% |
| Standard, half | +18% | −46% | +144% | 12% | 36% | 68% | 17% |
| Aggressive, half | +13% | −69% | +264% | 22% | 43% | 96% | 58% |

**Account size**, 2023-2025, standard level: $5,000 −4% a year, $10,000 +73%, $25,000 +57%, $100,000 +66%, $1 million +69%. Below $10,000 one contract is too big a share.

## Data and costs

| What | From |
|---|---|
| Option chains, SPY and IWM 2008-2025, QQQ 2011-2025 | github.com/lambdaclass/options_portfolio_backtester, release data-v1 |
| Option chains 2026, SPY from January, QQQ and TLT from 20 January | github.com/oceanyang2024, one repository per ETF |
| SPY quotes of 2026 for comparison, single stocks 2019-2022 | DoltHub, post-no-preference/options |
| Daily prices since 1950 | Yahoo Finance |
| VIX, VIX3M, SKEW and others | CBOE |
| Yields and credit | FRED |
| One-minute prices of the S&P 500 and the Nasdaq 100, 2010-2025 | histdata.com |
| VIX futures | CBOE |
| Treasury auctions since 1979 | fiscaldata.treasury.gov |

Market data is not stored in this repository, only results. Every leg is bought at the ask and sold at the bid, at entry and at exit, unless it expires. Spreads before 2023 are set to today's widths, because that is what trading costs now.
Fees are 5 cents per contract (commission-free broker). Prices are scaled to today's level so that contract sizes are realistic. Tax, and interest on idle cash, are left out.

## What is weak

1. **It is long the market.** In a long decline it can lose: −31% in 2001, −15% in 2008, −22% in 2022.
2. **It can lose in a good year too.** In 2026 SPY gained 9% and QQQ 11%, and it lost 17%. If calls stay as dear as they are, more years can look like that.
3. **It has not beaten the index at equal risk on unseen data.** From 2023 to 2026: +39% a year against +44%.
4. **The unseen data is used up.** 2023 to 2026 have been opened for every part. Tuning further on them would only produce better-looking numbers. The one clean test left is trading forward on paper, which version 2 and the challenger now do.
5. **The filter is weaker than it looked.** In 2023-2025 the lowest scores did well too. In 2026 the calls on its days lost 3.4% on average, those on all days 6.2%.
6. **Stops are checked once a day.** A gap goes through them.
7. **Alpaca has only been tried for two days.** On 23 and 24 December 2026 orders were filled at the real market price. Alpaca's free option quotes are off by up to 8 cents at random, so orders are priced with Yahoo's quotes, which are real but 15 minutes old, moved to the ETF's current price. On 17 options, each bought and sold once to see its real price, that was typically 2 cents off and at worst 6. A paper account does not show how large orders move the price.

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

```bash
./.venv/bin/python research/get_round3.py
```

```bash
./.venv/bin/python research/run_round3.py
```

`run_round2.py` takes about four minutes, `run_round3.py` about one. Both were checked from the raw data in a separate folder: every score and every trade of version 2 came out identical, on real quotes and on the model.
Some yearly results of the challenger moved by up to 0.6 points, because Yahoo's dividend-adjusted bond prices differ in the sixth digit from one download to the next.
The scripts are numbered in the order they were run: `s00` to `s82` round one, `s90` to `s121` round two, `s130` to `s180` round three. The commands above run only what the results depend on.
Dropped ideas are single scripts, and `s133` and `s160` need the minute prices and VIX futures from the table above. Scripts `s15` and `s20` to `s26` (single stocks) need a separate archive of stock options that `get_data.py` does not download.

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

Read for round three, on why the effects should exist:

* Lou, Yan and Zhang (2013), *Anticipated and Repeated Shocks in Liquid Markets*, Review of Financial Studies
* Hartley and Schwarz (2019), *Predictable End-of-Month Treasury Returns*, SSRN
* Etula, Rinne, Suominen and Vaittinen (2020), *Dash for Cash: Monthly Market Impact of Institutional Liquidity Needs*, Review of Financial Studies
* Harvey, Mazzoleni and Melone (2025), *The Unintended Consequences of Rebalancing*, NBER
* Fleming, Liu and Nguyen (2026), *Intraday Price Pressure and Order Flow Around U.S. Treasury Auctions*, Federal Reserve Bank of New York
* Guo (2025), *Earnings Extrapolation and Predictable Stock Market Returns*, Review of Financial Studies
* Davies (2022), *Speculation Sentiment*, Journal of Financial and Quantitative Analysis
* Baltussen, Da, Lammers and Martens (2021), *Hedging Demand and Market Intraday Momentum*, Journal of Financial Economics
* Savor and Wilson (2013), *How Much Do Investors Care About Macroeconomic Risk? Evidence from Scheduled Economic Announcements*, Journal of Financial and Quantitative Analysis
* Cieslak, Morse and Vissing-Jorgensen (2019), *Stock Returns over the FOMC Cycle*, Journal of Finance
* Kurov, Wolfe and Gilbert (2021), *The Disappearing Pre-FOMC Announcement Drift*, Finance Research Letters
* Hu, Pan, Wang and Zhu (2022), *Premium for Heightened Uncertainty: Explaining Pre-Announcement Market Returns*, Journal of Financial Economics
* Boyarchenko, Larsen and Whelan (2023), *The Overnight Drift*, Review of Financial Studies
* Zilca (2017), *The Evolution and Cross-Section of the Day-of-the-Week Effect*, Financial Innovation
* Fung and Hsieh (2001), *The Risk in Hedge Fund Strategies: Theory and Evidence from Trend Followers*, Review of Financial Studies
* Hurst, Ooi and Pedersen (2017), *A Century of Evidence on Trend-Following Investing*, Journal of Portfolio Management

On what options cost and earn:

* Constantinides, Jackwerth and Savov (2013), *The Puzzle of Index Option Returns*, Review of Asset Pricing Studies
* Faias and Santa-Clara (2017), *Optimal Option Portfolio Strategies: Deepening the Puzzle of Index Option Mispricing*, Journal of Financial and Quantitative Analysis
* Jones and Shemesh (2018), *Option Mispricing around Nontrading Periods*, Journal of Finance
* Muravyev and Ni (2020), *Why Do Option Returns Change Sign from Day to Night?*, Journal of Financial Economics
* Papagelis and Dotsis (2025), *The Variance Risk Premium Over Trading and Nontrading Periods*, Journal of Futures Markets
* Hu and Jacobs (2020), *Volatility and Expected Option Returns*, Journal of Financial and Quantitative Analysis
* Dew-Becker, Giglio and Kelly (2021), *Hedging Macroeconomic and Financial Uncertainty and Volatility*, Journal of Financial Economics
* Brunhuemer, Larcher and Larcher (2021), *Analysis of Option Trading Strategies Based on the Relation of Implied and Realized S&P500 Volatilities*, ACRN Oxford Journal
* Eraker and Yang (2022), *The Price of Higher Order Catastrophe Insurance: The Case of VIX Options*, Journal of Finance
* Bakshi, Crosby, Gao and Hansen (2023), *Treasury Option Returns and Models with Unspanned Risks*, Journal of Financial Economics
* Israelov and Nze Ndong (2024), *A "Devil's Bargain": When Generating Income Undermines Investment Returns*, Journal of Alternative Investments
* Alexiou, Goyal, Kostakis and Rompolis (2025), *Pricing Event Risk: Evidence from Concave Implied Volatility Curves*, Review of Finance
* Ernst and Spatt (2026), *Payment for Order Flow and Option Internalization*, Review of Financial Studies
* Atilgan, Bali and Demirtas (2015), *Implied Volatility Spreads and Expected Market Returns*, Journal of Business and Economic Statistics
* Cao, Simin and Xiao (2020), *Predicting the Equity Premium with the Implied Volatility Spread*, Journal of Financial Markets
* Han and Li (2021), *Information Content of Aggregate Implied Volatility Spread*, Management Science

On sizing, stops, and how much of a backtest survives:

* DeMiguel, Garlappi and Uppal (2009), *Optimal Versus Naive Diversification: How Inefficient is the 1/N Portfolio Strategy?*, Review of Financial Studies
* Kaminski and Lo (2014), *When Do Stop-Loss Rules Stop Losses?*, Journal of Financial Markets
* Busseti, Ryu and Boyd (2016), *Risk-Constrained Kelly Gambling*, Journal of Investing
* Harvey, Hoyle, Korgaonkar, Rattray and others (2018), *The Impact of Volatility Targeting*, Journal of Portfolio Management
* Bongaerts, Kang and van Dijk (2020), *Conditional Volatility Targeting*, Financial Analysts Journal
* Cederburg, O'Doherty, Wang and Yan (2020), *On the Performance of Volatility-Managed Portfolios*, Journal of Financial Economics
* McLean and Pontiff (2016), *Does Academic Research Destroy Stock Return Predictability?*, Journal of Finance
* Wiecki, Campbell, Lent and Stauth (2016), *All That Glitters Is Not Gold: Comparing Backtest and Out-of-Sample Performance on a Large Cohort of Trading Algorithms*, Journal of Investing
* Suhonen, Lennkh and Perez (2017), *Quantifying Backtest Overfitting in Alternative Beta Strategies*, Journal of Portfolio Management
* Falck, Rej and Thesmar (2022), *When Do Systematic Strategies Decay?*, Quantitative Finance
* Goyal, Welch and Zafirov (2024), *A Comprehensive 2022 Look at the Empirical Performance of Equity Premium Prediction*, Review of Financial Studies

The bond put after the end of the month comes from a blog post, not from a paper: [Two calendar effects at the month end](https://beyondpassive.substack.com/p/two-calendar-effects-at-the-month).
