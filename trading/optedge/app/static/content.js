// Words for the "How it works" page. Every number comes from the research scripts named in README.md.
export const STEPS = [
  ["Read the market", "Shortly before the close it puts SPY and QQQ into one of five states, using three readings: price against its 200-day average, the last five days against a normal week, and short-term fear (VIX) against three-month fear (VIX3M)."],
  ["Match a trade to the state", "Fresh panic and dips in an uptrend get a full-size bullish trade. Old stress and calm uptrends get half size. A downtrend without fresh panic gets nothing."],
  ["Pick the exact contracts", "Black–Scholes turns the live quotes into volatilities and deltas, and the contracts closest to the tested deltas are chosen, 11 to 20 days from expiry. Every trade has a fixed worst case."],
  ["Estimate the odds", "A simulation replays what followed every market day since 1990, giving more weight to days that looked like today, and re-prices the trade each time. That gives the chance of profit on each card."],
  ["Get out within a week", "Nothing is sold before day 3. On days 3 and 4 a Markov decision process compares taking the result now with waiting one more day. Everything is closed on day 5."],
  ["Size it", "Each full-size trade can lose a fixed share of the account, and all open trades together at most twelve times that. The odds page shows what each setting does to a year."]];

export const MODELS = [
  ["Black–Scholes", "In use", "Implied volatility, deltas, and the value of every leg."],
  ["Numerical simulation", "In use", "The odds on each trade card and the yearly odds. When it said 73%, about 72% of trades won."],
  ["Markov decision processes", "In use", "One decides when to exit. Another found the best possible bet sizes for doubling the account, shown on the odds page."],
  ["Moving averages", "In use, as a filter", "Being above the 200-day average alone beat always holding by 0.04% a week, which is nothing. It only helps to tell dips from downtrends."],
  ["Heston and Bates stochastic volatility", "Tested, off", "Fitted to 10,470 daily option surfaces with a typical error of 0.67 volatility points. Good at describing prices, no help in predicting them."],
  ["GARCH and HAR volatility forecasts", "Tested, off", "They forecast volatility well (0.80 to 0.84 correlation), but option prices already include it."],
  ["Statistical factor models", "Tested, off", "Stocks stretched away from their market and sector factors bounced by 0.5% in panics, too little to pay option costs."],
  ["Machine learning", "Tested, off", "Ridge regression, boosted trees and a neural network on about 100 features. Correlation with what happened next: −0.002 for SPY, QQQ and IWM, 0.000 for single stocks."]];

export const TESTED = [
  ["Buying straddles and strangles", "Lost 5% to 22% of the money at risk per trade"],
  ["Iron condors and iron flies", "Lost 5% to 11% per trade after spreads"],
  ["Buying puts", "Lost 6% to 23% per trade"],
  ["Calendars and butterflies", "Calendars lost 2% to 19% per trade in every period"],
  ["Selling premium only when it looks rich", "No pattern: as bad when rich as when cheap"],
  ["Weekend time decay", "Fridays were no better than other days"],
  ["Holding weekly options to expiry", "Calls did a little better than zero but not reliably; everything else lost"],
  ["Month-end, options-expiry and Fed-day effects", "Strong before 2008, gone or reversed since"],
  ["Breakouts, momentum, golden cross", "Between −0.1% and +0.2% a week against simply holding"],
  ["Volatility of one ETF against another", "Lost 5% to 12% per trade"],
  ["Options on about 1,600 single stocks", "Near zero at mid prices, −5% to −22% after spreads"],
  ["Dips in sector ETFs", "+0.12% a week, too small to trade"],
  ["Betting on declines in a downtrend", "Worked after 2008, failed from 1990 to 2007"],
  ["Waiting for fear to peak before buying", "Worse than buying straight away"],
  ["A blend of the 225 best structures", "Sharpe 0.61 with hindsight, 0.28 to 0.39 on years left out"]];

export const LIMITS = [
  "The backtest uses end-of-day quotes and assumes you buy at the ask and sell at the bid. Real fills on fast days can be worse.",
  "A crash like autumn 2008 would hurt. At 4% risk the account would have lost about 44% in two months, estimated from the index and the VIX because there are almost no option quotes from that time.",
  "Spreads up to 2022 are set to what they were in 2021 and 2022, because that is what trading costs now.",
  "Everything here makes money when the market rises. It is a smarter way of being long, not a hedge.",
  "The unseen test has now been used. The only clean test left is trading it forward on paper, which is what the built-in account records."];
