// Words for the "How it works" page. Every number comes from the research scripts, see reports/RESEARCH.md.
export const STEPS = [
  ["Read the market", "At 3:45 pm New York time it takes the prices of SPY, QQQ and the VIX and turns them into 43 readings: trend, recent moves, fear and the calendar."],
  ["Let five models vote", "Each has studied every trading day since 1990 and what a one-week call earned after it. They are retrained every January and never see the year they are used in. Together they give a score: 0.80 means today looks better for calls than 80% of the last three years."],
  ["Pick the side", "From 0.50 up it buys a call about three weeks out: double size from 0.67, triple from 0.80. Below 0.50 it sells a small put spread far under the market that expires next week."],
  ["Pick the contract", "Black–Scholes turns the live quotes into volatilities and deltas. The call has a delta of 0.20. The spread sells a 0.10 put and buys a 0.03 put, so the worst case is fixed."],
  ["Replay it", "The exact contract is replayed after the 1,000 past days that looked most like today and re-priced day by day. That gives the odds you see on the card."],
  ["Set the size", "Each trade is a set share of the account. As the account grows, trades get bigger, and up to five of each kind can be open in each ETF."],
  ["Get out by the rules", "Once a day, near the close, every open trade is checked against its take profit, its stop and its time limit. Whatever comes first closes it."]];

export const RULES = { head: ["", "Calls", "Put spreads"], rows: [
  ["When", "Score 0.50 or higher", "Score under 0.50"],
  ["Trade", "Buy a 20-delta call", "Sell a 10-delta put, buy a 3-delta put"],
  ["Expiry", "The Friday nearest to 21 days", "Next week’s Friday"],
  ["Size, standard level", "0.75% of the account, twice that from 0.67, three times from 0.80", "8% of the account as margin, 40% at most in all"],
  ["Take profit", "+50% of the premium", "90% of the credit kept"],
  ["Stop", "−60% of the premium", "A loss of twice the credit"],
  ["Time limit", "5 trading days", "Expiry, 5 to 9 trading days"],
  ["How many", "One new trade a day per ETF, five open", "One new trade a day per ETF, five open"]] };

export const MODELS = [
  ["Machine learning", "In charge", "Two boosted-tree models, a forest of random trees, ridge and logistic regression pick the side and the size. Of 200 filters with the same ups and downs on the wrong dates, none did as well."],
  ["Black–Scholes", "In use", "Implied volatility, deltas, and the value of every leg."],
  ["Numerical simulation", "In use", "Look-alike days for the odds on each trade, 20,000 reshuffled years for the odds page."],
  ["Moving averages", "In use, as readings", "Distance from the 20, 50 and 200-day averages are three of the 43 readings. On their own they were not enough to trade on."],
  ["Markov decision process", "Tested, off", "It solved for the best moment to sell. On real quotes from 2011 to 2022 its return for the risk was 0.69 to 1.00, against 1.07 for the simple take profit and stop."],
  ["Heston and Bates stochastic volatility", "Tested, off", "Fitted to 10,470 daily option surfaces with a typical error of 0.67 volatility points. Good at describing prices, no help in predicting them."],
  ["GARCH and HAR volatility forecasts", "Tested, off", "They forecast volatility well (correlation 0.80 to 0.84), but option prices already include it."],
  ["Statistical factor models", "Tested, off", "Stocks stretched away from their market and sector factors bounced by 0.5% in panics, too little to pay option costs."]];

export const TESTED = [
  ["Version 3: calls only early in the week, bonds, bigger bets", "Made +116% a year from 2011 to 2022, against +68% for version 2. Then +23% a year from 2023 to 2026, against +39%, so it was rejected. Two of its parts live on in the challenger"],
  ["Call spreads, other deltas and other expiries", "The 20-delta call about three weeks out was the best contract in every period, and all of them lost in 2026"],
  ["Skipping calls that look expensive", "Options were 14% dearer in 2026 than the model expected, but dear calls did no worse than cheap ones"],
  ["Options on volatility, gold, single giants and Treasury auctions", "None survived costs in every period"],
  ["Smaller trades when markets are nervous or after losses", "Same return for the risk, or worse"],
  ["Put spreads without a stop", "They win 95% of the time instead of 86% and earn about the same, but the worst day cost 37% of the account instead of 12%"],
  ["The same calls on IWM", "+2% per trade against +13% on SPY and QQQ"],
  ["Buying puts when the filter is bearish", "Lost money in every period"],
  ["Call spreads instead of single calls", "Return for the risk 0.3 to 0.7 instead of 0.9"],
  ["Selling a put to pay for the call", "Return for the risk 0.4 to 0.6 instead of 0.9"],
  ["Put spreads closer to the market", "No more profit, and the worst fall grew from 65% to 90%"],
  ["Calls about a month out", "+8% per trade against +13% for three weeks"],
  ["Holding winners for at least three days", "61% a year instead of 68%, with a worst fall of 60% instead of 40%"],
  ["Training on the last ten years only", "Return for the risk 0.85 instead of 0.90"],
  ["Buying straddles and strangles", "Lost 5% to 22% of the money at risk per trade"],
  ["Iron condors and iron flies", "Lost 5% to 11% per trade after costs"],
  ["Calendars and butterflies", "Calendars lost 2% to 19% per trade in every period"],
  ["Month-end, options-expiry and Fed-day effects", "Strong before 2008, gone or reversed since"],
  ["Options on about 1,600 single stocks", "Near zero at mid prices, −5% to −22% after costs"],
  ["Neural network and boosted trees on the direction of the market", "Correlation with what happened next: about zero"]];

export const LIMITS = [
  ["It is a leveraged bet on rising markets.", "From 2023 to 2026 it moved about 2.1 times as much as the index, and earned a little less than that much index would have earned: 39% a year against 44%. If stocks fall for months, it loses."],
  ["A sudden crash hurts most.", "Stops are checked once a day, so a gap goes straight through them. A repeat of October 1987 would cost an account at the standard level about half its value."],
  ["A rising market is no guarantee.", "In 2026 SPY gained 8% and the tested account lost 17%. After the chosen days the market rose about as much as in other years, but calls were about 14% dearer, and fewer of them reached their target."],
  ["Most profit comes from a few strong years.", "Long stretches of going nowhere or down are normal. At the standard level the tested account was more than 20% below its best value on one day in four."],
  ["The tests assume the quoted prices.", "They buy at the ask, sell at the bid and use end-of-day quotes. With spreads twice as wide, the yearly return falls from 68% to 41%."],
  ["The past was searched.", "Many ideas were tried and the best ones kept, which flatters 1997 to 2022. The years after 2022 are the honest test, and they are only four."],
  ["Small accounts cannot follow it.", "Below about $10,000 one contract is too big a share of the account. In the test a $5,000 account lost money while larger ones grew."]];

export const DIFFERENT = { head: ["", "Version 2, your account", "Challenger"], rows: [
  ["When to buy calls", "Score 0.50 or higher", "The same"],
  ["Size of a call", "0.75% of the account, two or three times that when the score is high", "1.05%, and twice that when the mixed funds are short of stocks"],
  ["Put spreads", "8% margin each, 40% in all", "The same"],
  ["Bond call", "None", "6% of the account in a TLT call for the last three trading days of the month. Take profit +100%, stop −75%"],
  ["Bond put", "None", "2.4% in a TLT put for the five trading days after that, only if stocks were ahead of bonds after 15 trading days. Take profit +100%, stop −75%"],
  ["Tested on unseen years", "Yes: +39% a year from 2023 to 2026, a little less than the same market risk in plain index would have paid", "Only in parts, so it has to prove itself here"]] };
