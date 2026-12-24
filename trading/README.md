# OptEdge

A program that trades SPY and QQQ options on a **paper account** by itself, and shows live what its model is doing. Nothing has to be clicked.

Near the close of every trading day, five machine-learning models score the day from 0 to 1.

* **0.50 or higher:** it buys a call about three weeks out. It sells at +50%, at −60%, or after five trading days.
* **Below 0.50:** it sells a small put spread far below the market that expires the next week. It buys it back once 90% of the credit is earned, or at a loss of twice the credit.

Calls are held for three trading days on average and put spreads for five, never longer than about a week and a half. Each trade is a fixed share of the account, so as the account grows the trades get bigger and more of them fit.

It cannot trade real money: the only trading address in the code is Alpaca's paper one. This is a research project, not investment advice.

What every file is for, in one sentence each: [file_structure.md](../file_structure.md).

## What it made in tests

The rules were frozen in writing before any of these years was opened, and each test was run once ([protocol](reports/PROTOCOL.md)). Standard risk level, real option quotes, all costs included:

| Year | OptEdge | Hold SPY | Hold QQQ |
|---|---|---|---|
| 2023 | **+72%** | +26% | +55% |
| 2024 | **+87%** | +25% | +26% |
| 2025 | **+39%** | +19% | +22% |
| 2026 to 21 December | **−17%** | +9% | +11% |

From 2023 to 2026 that is **+39% a year** over 1,768 trades. 62% of them made money, and at the worst point the account was 46% below its peak.

The goal was 100% a year with almost every trade a winner. **It does not get there.** What to know before trusting it:

* **Mostly it is leverage.** It moves about 2.1 times as much as the index. That much index, bought with borrowed money, would have made 44% a year from 2023 to 2026. So in the years it had never seen, it has not beaten the index.
* **It can lose in a good year.** In 2026 calls were about 14% dearer than in earlier years with the same VIX, and it lost money while the index rose.
* **Falls of 45% are part of it.** If the past continues, a year at this risk level doubles the account 31% of the time and ends in a loss 15% of the time. If only half of the past gains continue, it is 12% and 36%.
* **Three trades in five win, not nearly all.** Put spreads win 85% of the time, but a loss costs about four times what a win brings. Calls win 47% of the time, and a winner makes +87% where a loser costs 60%. Without their stop the put spreads would win 95% of the time and earn about the same, but in the development years the worst day would have cost 37% of the account instead of 12%.
* **It needs about $10,000 or more.** One contract is too big a share of a smaller account.

All results, including what failed, are in the [research notes](reports/RESEARCH.md).

### The challenger

In December 2026 a third version was built to earn more. In the years it was developed on it made +116% a year instead of +68%. In the years it had never seen it made +23% instead of +39%, so it was not used.

The parts of it that passed their own test now race against version 2 as the **challenger**:

* It buys twice as many calls when funds with a fixed mix of 60% stocks and 40% bonds are short of stocks and have to buy.
* It owns a TLT bond call for the last three trading days of each month, and after months in which stocks led, a TLT put for the next five.

For the race each of the two has a practice account of its own. They trade at the same moment, at the same quotes, from 23 December 2026 to 21 December 2027, so only the rules differ. Your own account is not part of it. Whichever earned more for its risk sets the rules of your account from then on. One year proves little, but every past year has been looked at by now, so this is the only fair test left.

## Start it

You need Python 3.12 or newer. On a Mac, LightGBM also needs OpenMP:

```bash
brew install libomp
```

From this folder (`trading`):

```bash
python3 -m venv .venv
```

```bash
./.venv/bin/pip install -r requirements.txt
```

```bash
./.venv/bin/python -m optedge app
```

The dashboard opens at http://localhost:8787. The first start downloads 40 years of daily prices and trains the models, which takes about ten seconds.

### Keep it running (Mac)

```bash
./.venv/bin/python -m optedge install
```

This copies the program to `~/Library/Application Support/OptEdge`, starts it now and at every login, restarts it if it stops, and adds an **OptEdge** app that opens the dashboard. Run it again after changing the code. To remove it (trades and settings stay):

```bash
./.venv/bin/python -m optedge uninstall
```

**The Mac has to be awake at 3:45 pm New York time**, so leave it open and plugged in. With the lid closed it sleeps, and the decision can be missed or cut off in the middle. On days when the exchange closes early, the decision comes at 12:45 pm. A Mac can also wake itself on weekdays. The time is the Mac's own, so this line is for a Mac set to New York time:

```bash
sudo pmset repeat wakeorpoweron MTWRF 15:40:00
```

If the decision is missed, the built-in account catches up the same evening as long as closing quotes are still online. An Alpaca account waits for the next day.

### In the terminal

```bash
./.venv/bin/python -m optedge
```

shows the open trades and what it would do now.

## The dashboard

| Page | What is on it |
|---|---|
| Live | The model at work in 3-D: 43 readings, five votes, one score, then the trade in its target-and-stop box and the 1,000 most similar past days. Every order plays as a short scene. **Time machine** replays any year since 1998 day by day, **Show an entry** plays the entry scene |
| Trades | Today's decisions with the reasons, open trades, closed trades, a download |
| Challenger | The race between version 2 and the challenger, what the mixed funds have to do, the next bond trades, the challenger's own trades |
| Track record | Every test above, year by year, with a table behind each chart |
| Odds | What a year can look like at each risk level |
| How it works | The rules, the maths, what was tried and dropped, what can go wrong |
| Settings | Risk level, automatic trading, the paper account |

## Use your own Alpaca paper account

The built-in account starts with $100,000 and trades at the quoted bid and ask. To send the orders to Alpaca instead:

1. Make a free account at alpaca.markets and switch to **Paper**.
2. Set the options level to 3, which put spreads need.
3. Create a key, then enter it under **Settings** in the dashboard.

Only your own trades go to Alpaca. The two practice accounts of the race stay on this computer.

**How an order is sent.** The free option quotes are either 15 minutes old (Yahoo) or off by a few cents at random (Alpaca). So the app takes Yahoo's and moves them to the ETF's price at that second. It asks for the middle price first, then for the worst quoted price, then for a little more, all within about a minute. Alpaca fills it at the real market price, so the last step decides whether there is a trade, not what it costs. If the connection breaks in the middle, for example because the Mac falls asleep, the app looks up what became of the order as soon as it is back. If something was closed at Alpaca, by you or by Alpaca itself, it notices that too.

The keys are stored in `secrets/alpaca.json` on your computer, readable only by you, and never leave it except to Alpaca. The order handling was tried on the real paper service on 23 and 24 December 2026, with calls and spreads, a broken connection and a half-closed spread.

## Good to know

* Data comes from Yahoo Finance and CBOE. Yahoo's option quotes are 15 minutes old, and so are the values of open trades on the dashboard. Yahoo clears many of them around midnight, so open trades then show their last traded price, and nothing is traded until live quotes are back.
* Yahoo sometimes loses a whole day of its daily prices. The program notices and rebuilds the day from half-hour prices.
* Stops are checked once a day. A crash overnight goes straight through them: a day like October 1987 would cost about half the account at the standard level.
* It only listens on your own computer. Other programs and websites cannot send it orders.

## What is where

| Folder | |
|---|---|
| `optedge/rules.py` | the strategy in one page: every number that matters |
| `optedge/filter/` | readings, the five models, the score and its explanation, look-alike days, and the challenger's two signals |
| `optedge/live/` | quotes, daily decision, accounts, orders, exchange calendar |
| `optedge/app/` | the dashboard: a small web server, the 3-D stage (`gl.js`, `scenes.js`, `live.js`), charts |
| `optedge/backtest/`, `pricing/`, `vol/`, `mdp/`, `ml/`, `models/`, `features/`, `data/` | backtests, Black–Scholes, Heston and Bates, GARCH and HAR, decision processes, simulations |
| `research/` | every experiment, numbered in the order it was run |
| `reports/` | [test protocol and results](reports/PROTOCOL.md), [research notes](reports/RESEARCH.md), logs of what was tried |
| `tests/` | run them with the two commands below |

```bash
./.venv/bin/pip install -r requirements-research.txt
```

```bash
./.venv/bin/python -m pytest -q
```
