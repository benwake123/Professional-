# File structure

Every file in this repository, with one sentence on what it does. The page is updated together with the code: a test fails when a file of the trading project is missing here or no longer exists.

```text
.
├── file_structure.md                  this page
├── trading/                           OptEdge: trades SPY and QQQ options on paper by itself
│   ├── README.md                      start here
│   ├── optedge/                       the program
│   │   ├── rules.py                   the strategy on one page
│   │   ├── filter/                    prices in, score out: the five models and the odds
│   │   ├── live/                      the daily decision, quotes, accounts and orders
│   │   ├── app/                       the dashboard's web server
│   │   │   └── static/                the dashboard's pages, charts and 3-D stage
│   │   ├── backtest/                  account simulators and costs
│   │   ├── pricing/                   Black–Scholes, Heston, Bates, Monte Carlo
│   │   ├── vol/                       volatility forecasts
│   │   ├── mdp/                       Markov decision processes for exits and bet sizes
│   │   ├── ml/                        machine learning of the first round
│   │   ├── models/                    the look-alike engine of the first strategy
│   │   ├── features/                  inputs of the first round's models
│   │   └── data/                      option quotes and market data for the research
│   ├── research/                      every experiment, numbered in the order it was run
│   ├── reports/                       test protocol, results and research notes
│   └── tests/                         automatic checks
├── sector_reveral_rotation/           a backtest that buys the weakest stock sectors
├── stochastic_volatility_research/    a paper on volatility trading
└── paper.pdf                          a paper about self-tagging numbers
```

Market data, trades, settings and keys stay on the computer that runs the program and are not part of the repository.

## Main page

| File | What it does |
|---|---|
| [file_structure.md](file_structure.md) | This page, which says what every file does. |
| [paper.pdf](paper.pdf) | A four-page paper with the title “Self-Tagging Numbers”. |
| [.gitignore](.gitignore) | Lists the files that never go into the repository, such as Python caches and data files. |
| [.DS_Store](.DS_Store) | A settings file of the Mac's Finder that has nothing to do with the projects. |

## trading/

OptEdge: a program that trades SPY and QQQ options on a paper account by itself.

| File | What it does |
|---|---|
| [README.md](trading/README.md) | What OptEdge is, what it made in the tests, how to start it and what to know before trusting it. |
| [pyproject.toml](trading/pyproject.toml) | Name and version of the program, and the settings of the tests. |
| [requirements.txt](trading/requirements.txt) | The Python packages the program needs, in the versions it was tested with. |
| [requirements-research.txt](trading/requirements-research.txt) | The extra packages for the research scripts and the tests. |
| [.gitignore](trading/.gitignore) | Keeps market data, the Python environment, keys, trades and settings of this computer out of the repository. |

## trading/optedge/

The program itself.

| File | What it does |
|---|---|
| [__init__.py](trading/optedge/__init__.py) | Empty; it makes this folder a Python package. |
| [__main__.py](trading/optedge/__main__.py) | The commands: show today's plan in the terminal, start the dashboard, install or remove the background service. |
| [rules.py](trading/optedge/rules.py) | Every number the two strategies trade by: when, what, how much, take profit, stop and time limit, for version 2 and for the challenger. |
| [strategy.py](trading/optedge/strategy.py) | The first strategy (panic and dip trades), which no longer trades and is kept so that its test can be repeated. |
| [config.py](trading/optedge/config.py) | Folders, the borders between development years and locked test years, and the trading costs that every script shares. |
| [mac.py](trading/optedge/mac.py) | Keeps the program running on a Mac: starts it at login, restarts it if it stops and keeps the computer awake around the decision. |

## trading/optedge/filter/

Prices in, score out.

| File | What it does |
|---|---|
| [__init__.py](trading/optedge/filter/__init__.py) | Empty; it makes this folder a Python package. |
| [brain.py](trading/optedge/filter/brain.py) | Runs the filter: keeps the long price history, retrains the five models once a year and scores the newest day. |
| [gate.py](trading/optedge/filter/gate.py) | The five machine-learning models, how they are trained and how their votes become one score. |
| [tape.py](trading/optedge/filter/tape.py) | Turns daily market history into model prices for any option since 1990 and into the 43 readings the models look at. |
| [history.py](trading/optedge/filter/history.py) | Downloads the daily prices, adds the newest day before every decision and rebuilds a day that Yahoo has lost from half-hour prices. |
| [lookalike.py](trading/optedge/filter/lookalike.py) | Replays today's trade after the 1,000 past days that looked most like today, which gives the odds on every card. |
| [flows.py](trading/optedge/filter/flows.py) | Follows 26 simulated funds with 60% stocks and 40% bonds to see how much they have to buy or sell, which sets the size of the challenger's calls. |
| [monthend.py](trading/optedge/filter/monthend.py) | Works out what long Treasury bonds did around past month-ends, which gives the odds of the challenger's bond trades. |
| [words.py](trading/optedge/filter/words.py) | Plain names for the 43 readings, used on the dashboard. |
| [smile.json](trading/optedge/filter/smile.json) | The fitted numbers of the option price model in `tape.py`. |

## trading/optedge/live/

The daily decision, the quotes, the accounts and the orders.

| File | What it does |
|---|---|
| [__init__.py](trading/optedge/live/__init__.py) | Empty; it makes this folder a Python package. |
| [service.py](trading/optedge/live/service.py) | The system running by itself: it looks at the market, decides once a day, opens and closes trades for the main account and both sides of the race, and books the results. |
| [desk.py](trading/optedge/live/desk.py) | Turns scores and quotes into instructions: which contract, how many, when to get out, and why. |
| [quotes.py](trading/optedge/live/quotes.py) | Gets live prices and option quotes from Yahoo and checks them before anything is traded on them. |
| [broker.py](trading/optedge/live/broker.py) | Sends orders to an Alpaca paper account and refuses keys for real money. |
| [clock.py](trading/optedge/live/clock.py) | The calendar of the New York exchange, with holidays and early closes. |
| [journal.py](trading/optedge/live/journal.py) | Remembers settings, trades, daily account values and the log in one small database file. |
| [feed.py](trading/optedge/live/feed.py) | The list of what just happened, which the dashboard listens to. |

## trading/optedge/app/

The dashboard's web server.

| File | What it does |
|---|---|
| [__init__.py](trading/optedge/app/__init__.py) | Empty; it makes this folder a Python package. |
| [server.py](trading/optedge/app/server.py) | The local web server behind the dashboard: it keeps the system running, streams what happens to the page and refuses requests from anywhere else. |
| [replay.json](trading/optedge/app/replay.json) | The trades and the account of every year since 1998 for the time machine, written by `research/s121_results.py`. |
| [icon.icns](trading/optedge/app/icon.icns) | The icon of the OptEdge app on a Mac. |

## trading/optedge/app/static/

What the browser shows.

| File | What it does |
|---|---|
| [index.html](trading/optedge/app/static/index.html) | The one page of the dashboard, with the menu and an empty space that the scripts fill. |
| [app.js](trading/optedge/app/static/app.js) | Switches between the pages, listens to the live stream and draws the Live, Trades and Settings pages. |
| [live.js](trading/optedge/app/static/live.js) | Directs the live 3-D stage: moves the camera, writes the captions and plays every trade as it happens. |
| [scenes.js](trading/optedge/app/static/scenes.js) | Draws the three scenes of the stage from real numbers: the five models, one trade among its look-alike days, and all open trades. |
| [gl.js](trading/optedge/app/static/gl.js) | A small 3-D renderer for glowing lines, points and surfaces, written without any library. |
| [rival.js](trading/optedge/app/static/rival.js) | Draws the Challenger page: the race against version 2, the 26 mixed funds as beads, the month in bonds and its trades. |
| [pages.js](trading/optedge/app/static/pages.js) | Draws the pages Track record, Odds and How it works. |
| [charts.js](trading/optedge/app/static/charts.js) | Draws the line charts, column charts and tables. |
| [parts.js](trading/optedge/app/static/parts.js) | Small building blocks that every page uses, such as tiles, cards and sections. |
| [content.js](trading/optedge/app/static/content.js) | The words of the How it works page: the rules, the models, the rejected ideas and the risks. |
| [app.css](trading/optedge/app/static/app.css) | Colours and layout of all pages, in light and in dark. |
| [stage.css](trading/optedge/app/static/stage.css) | The look of the live stage, which is always dark. |
| [research.json](trading/optedge/app/static/research.json) | Every test result shown on the dashboard, written by `research/s121_results.py`. |
| [icon.svg](trading/optedge/app/static/icon.svg) | The icon in the browser tab and in the menu. |

## trading/optedge/backtest/

Account simulators and costs.

| File | What it does |
|---|---|
| [__init__.py](trading/optedge/backtest/__init__.py) | Empty; it makes this folder a Python package. |
| [ladder.py](trading/optedge/backtest/ladder.py) | Simulates a whole account with overlapping trades, whole contracts, limits and compounding; versions 2 and 3 and the challenger were tested with it. |
| [fast.py](trading/optedge/backtest/fast.py) | Values any option trade on any day since 1990 with the price model, with take profit and stop during the day or at the close. |
| [structures.py](trading/optedge/backtest/structures.py) | Works out what every kind of option trade really paid on recorded quotes, after costs. |
| [stock_panel.py](trading/optedge/backtest/stock_panel.py) | Does the same for options on single stocks, between quotes three to seven days apart. |
| [account.py](trading/optedge/backtest/account.py) | The account simulator of the first strategy, which values every open trade at what it would cost to close it. |
| [portfolio.py](trading/optedge/backtest/portfolio.py) | Turns a list of trades into an equity curve and compares bet sizes. |
| [costs.py](trading/optedge/backtest/costs.py) | Applies today's bid-ask spreads and fees to historical prices. |
| [evaluate.py](trading/optedge/backtest/evaluate.py) | Trade statistics that allow for overlapping trades and for the number of ideas tried. |

## trading/optedge/pricing/

Option pricing models.

| File | What it does |
|---|---|
| [__init__.py](trading/optedge/pricing/__init__.py) | Empty; it makes this folder a Python package. |
| [black_scholes.py](trading/optedge/pricing/black_scholes.py) | Black–Scholes prices, sensitivities and implied volatilities. |
| [heston.py](trading/optedge/pricing/heston.py) | Prices options with the Heston and Bates models of random volatility and jumps, and fits these models to quotes. |
| [montecarlo.py](trading/optedge/pricing/montecarlo.py) | Simulates price paths with random volatility, jumps and GARCH. |
| [surface_fit.py](trading/optedge/pricing/surface_fit.py) | Fits the Bates model to all option quotes of a day. |

## trading/optedge/vol/

Volatility forecasts.

| File | What it does |
|---|---|
| [__init__.py](trading/optedge/vol/__init__.py) | Empty; it makes this folder a Python package. |
| [garch.py](trading/optedge/vol/garch.py) | Forecasts volatility with a GJR-GARCH model. |
| [har.py](trading/optedge/vol/har.py) | Forecasts volatility from the swings of the last day, week and month (HAR model). |

## trading/optedge/mdp/

Markov decision processes.

| File | What it does |
|---|---|
| [__init__.py](trading/optedge/mdp/__init__.py) | Empty; it makes this folder a Python package. |
| [exit_policy.py](trading/optedge/mdp/exit_policy.py) | Solves for the best day to sell as a Markov decision process. |
| [sizing.py](trading/optedge/mdp/sizing.py) | Solves for the best bet size on the way to a goal as a Markov decision process. |
| [exit_coef.json](trading/optedge/mdp/exit_coef.json) | The solved exit rule of the first strategy. |

## trading/optedge/ml/

Machine learning of the first round.

| File | What it does |
|---|---|
| [__init__.py](trading/optedge/ml/__init__.py) | Empty; it makes this folder a Python package. |
| [walkforward.py](trading/optedge/ml/walkforward.py) | Trains models on the past only and predicts the following year, one year after the other. |

## trading/optedge/models/

The look-alike engine of the first strategy.

| File | What it does |
|---|---|
| [__init__.py](trading/optedge/models/__init__.py) | Empty; it makes this folder a Python package. |
| [analog.py](trading/optedge/models/analog.py) | Finds past days that resemble today and what the index and its volatility did next. |
| [engine.py](trading/optedge/models/engine.py) | Values every possible trade under those scenarios to find the best expected result. |
| [score.py](trading/optedge/models/score.py) | Attaches the engine's forecasts to past trades or to today's candidates. |
| [smiles.py](trading/optedge/models/smiles.py) | Fits a volatility curve to every expiry of every day. |
| [library.npz](trading/optedge/models/library.npz) | Every market day since 1990 with what followed, used by `analog.py`. |
| [spreads.json](trading/optedge/models/spreads.json) | Typical bid-ask spreads by delta and days to expiry, used for the odds of every trade. |
| [vol_response.csv](trading/optedge/models/vol_response.csv) | How option volatility reacts to moves of the index and the VIX, used by `engine.py`. |

## trading/optedge/features/

Inputs of the first round's models.

| File | What it does |
|---|---|
| [__init__.py](trading/optedge/features/__init__.py) | Empty; it makes this folder a Python package. |
| [build.py](trading/optedge/features/build.py) | Puts all inputs together, using only what was known on each day. |
| [price.py](trading/optedge/features/price.py) | Inputs from prices: trend, RSI, swings and streaks. |
| [surface.py](trading/optedge/features/surface.py) | Inputs from option quotes: level, skew and term structure of volatility, and option volume. |
| [regime.py](trading/optedge/features/regime.py) | Sorts every day into panic, dip, uptrend or downtrend. |
| [timing.py](trading/optedge/features/timing.py) | Market-timing signals with an economic reason behind each one. |
| [stocks.py](trading/optedge/features/stocks.py) | Inputs for single stocks: earnings, analysts and distance from their sector factors. |

## trading/optedge/data/

Market data for the research.

| File | What it does |
|---|---|
| [__init__.py](trading/optedge/data/__init__.py) | Empty; it makes this folder a Python package. |
| [chains.py](trading/optedge/data/chains.py) | Stores option quotes compactly and finds the same contract again on a later day. |
| [stock_chains.py](trading/optedge/data/stock_chains.py) | Reads the option quotes of single stocks since 2019. |
| [market.py](trading/optedge/data/market.py) | Daily prices, volatility indices and interest rates. |
| [fomc.csv](trading/optedge/data/fomc.csv) | The dates of the scheduled Fed meetings from 1994 to 2027. |

## trading/reports/

Protocol, results and notes.

| File | What it does |
|---|---|
| [PROTOCOL.md](trading/reports/PROTOCOL.md) | The rules of testing, every strategy as it was frozen before its test, and every locked test result. |
| [RESEARCH.md](trading/reports/RESEARCH.md) | What was read, what was tried, what worked and what failed. |
| [holdout_access.jsonl](trading/reports/holdout_access.jsonl) | A log of every time the locked years were opened, and why. |
| [trials.jsonl](trading/reports/trials.jsonl) | Every variant tried in the first research round, with its result. |
| [trials_round2.csv](trading/reports/trials_round2.csv) | How many combinations each script of the second research round tried. |

## trading/tests/

Automatic checks, run with `python -m pytest`.

| File | What it does |
|---|---|
| [fakes.py](trading/tests/fakes.py) | A made-up market, a filter that says what it is told and a make-believe Alpaca, so that everything can be tested offline. |
| [test_app.py](trading/tests/test_app.py) | Starts the real web server and checks what it returns, streams and refuses, and that the results on the page are those of the locked tests. |
| [test_service.py](trading/tests/test_service.py) | Runs whole trades on the made-up market, for the main account and both sides of the race, also when the connection to Alpaca breaks, and checks that the money adds up. |
| [test_rules.py](trading/tests/test_rules.py) | Checks the calendar, the frozen numbers, the fund and bond signals, and that live exits and sizes equal those of the backtest. |
| [test_live_parity.py](trading/tests/test_live_parity.py) | Checks that the live program picks the same contracts, prices and scores as the tests did on real quotes. |
| [test_broker.py](trading/tests/test_broker.py) | Checks every field of the orders sent to Alpaca, how an order is worked and what happens when an answer gets lost. |
| [test_pricing.py](trading/tests/test_pricing.py) | Checks the pricing models against known values and against each other. |
| [test_structures.py](trading/tests/test_structures.py) | Checks profit and costs of option trades against calculations by hand. |
| [test_mac.py](trading/tests/test_mac.py) | Checks that the Mac stays awake only around the decision and that the program never runs twice. |
| [test_file_structure.py](trading/tests/test_file_structure.py) | Checks that this page names every file of the trading project. |

## trading/research/: tools

Shared by the experiments below.

| File | What it does |
|---|---|
| [get_data.py](trading/research/get_data.py) | Downloads the market data of the first round, 1.3 GB. |
| [get_round2.py](trading/research/get_round2.py) | Downloads the extra data of the second round. |
| [run_round2.py](trading/research/run_round2.py) | Repeats the second round, from the price model to its locked tests. |
| [get_round3.py](trading/research/get_round3.py) | Downloads the full option quotes of 2026 for the third round. |
| [run_round3.py](trading/research/run_round3.py) | Repeats the locked tests with the real quotes of 2026 and writes every number on the dashboard. |
| [dev_common.py](trading/research/dev_common.py) | Shared set-up of the first round's tests on the development years. |
| [stk_common.py](trading/research/stk_common.py) | The shared table behind the scripts about single stocks. |
| [lab.py](trading/research/lab.py) | Shared set-up of the second round: prices, volatility, price model and costs since 1990. |
| [callgate.py](trading/research/callgate.py) | Shared tools for testing calls that are chosen by the filter. |
| [bench.py](trading/research/bench.py) | The test bench of the third round, which compares variants of the whole account at equal risk. |
| [minutes.py](trading/research/minutes.py) | Prepares one-minute prices of SPY and QQQ from 2010 to 2025. |
| [chains26.py](trading/research/chains26.py) | Reads the full option quotes of 2026 and logs every time the locked part is opened. |
| [real26.py](trading/research/real26.py) | Runs the live program's own code on the real option quotes of 2026. |
| [v2.py](trading/research/v2.py) | Builds the list of trades of version 2 for any period. |
| [v3.py](trading/research/v3.py) | Builds the list of trades of version 3 for any period. |

## trading/research/: first round

Classic signals, option structures and market states, which led to the first strategy.

| File | What it does |
|---|---|
| [s00_quality.py](trading/research/s00_quality.py) | Checks the recorded option quotes for gaps and errors. |
| [s01_sync.py](trading/research/s01_sync.py) | Checks whether option quotes were taken at the same moment as the ETF's closing price. |
| [s02_panel.py](trading/research/s02_panel.py) | Builds the table of what every kind of option trade paid on every day. |
| [s03_uncond.py](trading/research/s03_uncond.py) | Measures the average result of every kind of trade without any signal. |
| [s04_index_history.py](trading/research/s04_index_history.py) | Prepares index prices back to 1950 for testing signals on years without option data. |
| [s05_features.py](trading/research/s05_features.py) | Computes the daily inputs from the option quotes of one ETF. |
| [s06_direction.py](trading/research/s06_direction.py) | Tests whether classic timing signals predict the next five days of the index. |
| [s07_cond.py](trading/research/s07_cond.py) | Tests every signal with every kind of option trade on 2008 to 2018. |
| [s08_bates.py](trading/research/s08_bates.py) | Fits the Bates model to every day of the development years. |
| [s09_vol.py](trading/research/s09_vol.py) | Measures how well volatility can be forecast and whether that pays. |
| [s10_exits.py](trading/research/s10_exits.py) | Tries other holding periods and a day of delay for trades bought in fear. |
| [s11_ml.py](trading/research/s11_ml.py) | Tests whether machine learning can predict five-day option returns. |
| [s12_valid.py](trading/research/s12_valid.py) | Scores the rules chosen on 2008 to 2018 on the years 2019 to 2022. |
| [s13_expiry.py](trading/research/s13_expiry.py) | Tests weekly options held until they expire. |
| [s14_calendar.py](trading/research/s14_calendar.py) | Tests month-end and other calendar effects. |
| [s15_stock_bars.py](trading/research/s15_stock_bars.py) | Downloads daily prices for every stock with options. |
| [s16_target_math.py](trading/research/s16_target_math.py) | Works out what would have to be true to make 100% a year. |
| [s17_costs.py](trading/research/s17_costs.py) | Shows how much of each trade's profit goes to costs. |
| [s18_ml_struct.py](trading/research/s18_ml_struct.py) | Trains models on each kind of trade's own result after costs. |
| [s20_ingest.py](trading/research/s20_ingest.py) | Loads the option quotes of single stocks into one compact file. |
| [s20b_summary.py](trading/research/s20b_summary.py) | Counts the days and stocks in that file, year by year. |
| [s21_sync_stocks.py](trading/research/s21_sync_stocks.py) | Finds out when the stock option quotes were taken. |
| [s22_stock_panel.py](trading/research/s22_stock_panel.py) | Builds the table of what options on single stocks paid. |
| [s23_stk_uncond.py](trading/research/s23_stk_uncond.py) | Measures the average result of options on single stocks without any signal. |
| [s24_stk_features.py](trading/research/s24_stk_features.py) | Builds the table that the models for single stocks learn from. |
| [s25_stk_ml.py](trading/research/s25_stk_ml.py) | Predicts the option returns of single stocks with machine learning. |
| [s26_stk_dir.py](trading/research/s26_stk_dir.py) | Predicts where a stock goes and trades that with options. |
| [s30_etp_check.py](trading/research/s30_etp_check.py) | Checks which ETFs and volatility funds the option data covers. |
| [s31_struct2.py](trading/research/s31_struct2.py) | Tests calendars, butterflies and time decay over weekends. |
| [s32_sharpe.py](trading/research/s32_sharpe.py) | Compares the return for the risk of every kind of trade with simply holding the ETF. |
| [s33_fomc_parse.py](trading/research/s33_fomc_parse.py) | Reads the dates of the Fed meetings from the Fed's website. |
| [s34_flows.py](trading/research/s34_flows.py) | Tests the Fed-meeting cycle and month-end rebalancing on index prices. |
| [s35_rebal_placebo.py](trading/research/s35_rebal_placebo.py) | Tries to explain the month-end effect away with wrong dates and without outliers. |
| [s36_event_options.py](trading/research/s36_event_options.py) | Trades month-ends and Fed meetings with real option quotes. |
| [s37_ceiling.py](trading/research/s37_ceiling.py) | Estimates how good timing the index can honestly get. |
| [s38_composite.py](trading/research/s38_composite.py) | Combines the timing signals into one. |
| [s39_modern_spread.py](trading/research/s39_modern_spread.py) | Measures how bid-ask spreads changed over the years. |
| [s40_modern_panel.py](trading/research/s40_modern_panel.py) | Prices every kind of trade again at today's costs. |
| [s41_sharpe_modern.py](trading/research/s41_sharpe_modern.py) | Measures the return for the risk of every kind of trade at today's costs. |
| [s42_regime_map.py](trading/research/s42_regime_map.py) | Shows which trade pays in which kind of market. |
| [s43_regime_history.py](trading/research/s43_regime_history.py) | Checks those market states on index prices from 1950 to 2007. |
| [s44_index_ml.py](trading/research/s44_index_ml.py) | Tests whether a small machine-learning model times the index better than fixed rules. |
| [s45_analog_tune.py](trading/research/s45_analog_tune.py) | Sets the two knobs of the look-alike engine on 1990 to 2007. |
| [s46_structure_portfolio.py](trading/research/s46_structure_portfolio.py) | Looks for the best mix of option trades. |
| [s47_smiles.py](trading/research/s47_smiles.py) | Fits volatility curves and measures how they move with the VIX. |
| [s48_engine_check.py](trading/research/s48_engine_check.py) | Checks whether the engine gives the real option results when it is told what the market did. |
| [s49_vol_response.py](trading/research/s49_vol_response.py) | Measures how option volatility reacts to moves of the index and the VIX. |
| [s50_ev_test.py](trading/research/s50_ev_test.py) | Checks whether the engine's predicted profit matches what trades earned. |
| [s51_ev_select.py](trading/research/s51_ev_select.py) | Tries rules that pick trades by the engine's prediction. |
| [s52_cell_policy.py](trading/research/s52_cell_policy.py) | Learns which trade and size to use in each of four market states. |
| [s53_account.py](trading/research/s53_account.py) | Compares complete trading rules as real accounts. |
| [s54_synthetic.py](trading/research/s54_synthetic.py) | Tests a protected synthetic share as a cheaper way to own the index. |
| [s55_rr_states.py](trading/research/s55_rr_states.py) | Tests risk reversals, put spreads and calls by market state. |
| [s56_panic_reversal.py](trading/research/s56_panic_reversal.py) | Tests whether beaten-down stocks rebound harder in a panic. |
| [s57_policy.py](trading/research/s57_policy.py) | Simulates the account that chooses trade and size by market state. |
| [s58_walkforward.py](trading/research/s58_walkforward.py) | Repeats that with nothing but the past of each day. |
| [s59_panic_timing.py](trading/research/s59_panic_timing.py) | Tests whether it is better to wait for the VIX to turn in a panic. |
| [s60_age.py](trading/research/s60_age.py) | Measures how the rebound fades as a panic or dip gets older. |
| [s61_fresh.py](trading/research/s61_fresh.py) | Tests the rule to trade stress only while it is fresh. |
| [s62_wf_fresh.py](trading/research/s62_wf_fresh.py) | Repeats the test on past data only with that rule. |
| [s63_sector_dips.py](trading/research/s63_sector_dips.py) | Tests whether sector ETFs bounce after their own dips. |
| [s64_last_ideas.py](trading/research/s64_last_ideas.py) | Tests trading volatility between ETFs, and selling options only when they are dear. |
| [s65_exit_mdp.py](trading/research/s65_exit_mdp.py) | Compares the exit of the decision process with fixed holding periods. |
| [s66_dev.py](trading/research/s66_dev.py) | Runs the complete first strategy on the development years. |
| [s67_weights.py](trading/research/s67_weights.py) | Sets the weight of each market state and separates skill from market risk. |
| [s68_filter.py](trading/research/s68_filter.py) | Tests whether the look-alike engine helps as a filter. |
| [s69_sizing.py](trading/research/s69_sizing.py) | Simulates one-year results for different bet sizes. |
| [s70_robust.py](trading/research/s70_robust.py) | Changes one setting at a time and corrects for the number of ideas tried. |
| [s71_holdout.py](trading/research/s71_holdout.py) | The locked test of the first strategy on 2023 to 2025, run once. |
| [s72_contracts.py](trading/research/s72_contracts.py) | Shows what whole contracts do to small accounts. |
| [s73_delta_parity.py](trading/research/s73_delta_parity.py) | Checks that our own deltas pick the same contracts as those in the data. |
| [s74_rebuilt_years.py](trading/research/s74_rebuilt_years.py) | Rebuilds option prices for 1990 to 2010, to include the crashes of 2000 and 2008. |
| [s75_brakes.py](trading/research/s75_brakes.py) | Tests whether a simple crash brake would have helped. |
| [s80_assets.py](trading/research/s80_assets.py) | Writes the small data files that the first live version needed. |
| [s81_luck.py](trading/research/s81_luck.py) | Estimates how much of the first result could be luck. |
| [s82_dashboard_data.py](trading/research/s82_dashboard_data.py) | Wrote the results for the first dashboard and was replaced by `s121_results.py`. |

## trading/research/: second round

The learned filter and the two trades that became version 2.

| File | What it does |
|---|---|
| [s90_highwin.py](trading/research/s90_highwin.py) | Looks for option trades that almost always win and still make money. |
| [s91_highwin_read.py](trading/research/s91_highwin_read.py) | Reads the results of `s90_highwin.py` and keeps what was positive in every era. |
| [s92_engine_check.py](trading/research/s92_engine_check.py) | Checks the fast price engine against rebuilt prices and real quotes. |
| [s93_barriers.py](trading/research/s93_barriers.py) | Tries 588,800 combinations of option, market state, take profit, stop and time limit. |
| [s94_read_barriers.py](trading/research/s94_read_barriers.py) | Prints the best of those that were positive in every era. |
| [s95_intraday_check.py](trading/research/s95_intraday_check.py) | Checks the daily shortcut for take profits and stops against hourly prices. |
| [s96_real_check.py](trading/research/s96_real_check.py) | Repeats the new trades on real quotes from 2011 to 2022. |
| [s97_sleeves.py](trading/research/s97_sleeves.py) | Turns every kind of trade into a daily stream of income that can be added up. |
| [s98_signals.py](trading/research/s98_signals.py) | Tests about 40 inputs, one by one, for which days suit which trade. |
| [s99_ml_filter.py](trading/research/s99_ml_filter.py) | The first test of machine learning as a gatekeeper for trades. |
| [s100_ml_sleeves.py](trading/research/s100_ml_sleeves.py) | Tests that gatekeeper as a daily stream of income after costs. |
| [s101_call_checks.py](trading/research/s101_call_checks.py) | Tries three times to break the result that the chosen calls make money. |
| [s102_call_grid.py](trading/research/s102_call_grid.py) | Varies strike, expiry, take profit, stop and time limit around the best call trade. |
| [s103_intraday_calibration.py](trading/research/s103_intraday_calibration.py) | Calibrates option values during the day on prices that were really traded. |
| [s104_vehicles.py](trading/research/s104_vehicles.py) | Tries every kind of option trade with the same filter. |
| [s105_features2.py](trading/research/s105_features2.py) | Tests whether bonds, currencies, commodities and sectors improve the filter. |
| [s106_select.py](trading/research/s106_select.py) | Chooses a trade for each market state on 1991 to 2010 and checks it on 2011 to 2022. |
| [s107_put_spreads.py](trading/research/s107_put_spreads.py) | Studies the small put spread with a stop in detail. |
| [s108_wings.py](trading/research/s108_wings.py) | Refits the price model so that far-out options are priced realistically. |
| [s109_gate_variants.py](trading/research/s109_gate_variants.py) | Tries to improve the filter and looks for a bearish side. |
| [s110_real_calls.py](trading/research/s110_real_calls.py) | Tests the filtered calls on real quotes from 2011 to 2022. |
| [s111_price_fit.py](trading/research/s111_price_fit.py) | Makes the price model right in dollars for the options that are traded. |
| [s112_shapes_real.py](trading/research/s112_shapes_real.py) | Tries put spreads, call spreads and risk reversals with the filter. |
| [s113_conviction.py](trading/research/s113_conviction.py) | Tests betting more when the filter is surer. |
| [s114_second_sleeve.py](trading/research/s114_second_sleeve.py) | Adds small put spreads as a second source of income. |
| [s115_real_grid.py](trading/research/s115_real_grid.py) | Finds the best strike and expiry on real quotes and tests IWM. |
| [s116_account.py](trading/research/s116_account.py) | Chooses the put spread and its margin with results of the whole account. |
| [s117_mdp_exit.py](trading/research/s117_mdp_exit.py) | Solves the exit of the calls as a Markov decision process. |
| [s118_stress.py](trading/research/s118_stress.py) | Tries to break version 2 before it was frozen. |
| [s119_final_tests.py](trading/research/s119_final_tests.py) | The locked tests of version 2 on 2023 to 2025 and on 2026, run once. |
| [s120_real_2026.py](trading/research/s120_real_2026.py) | Checks the 2026 test with the few real SPY quotes that were free at the time. |
| [s121_results.py](trading/research/s121_results.py) | Collects every number that the dashboard shows about the tests. |

## trading/research/: third round

Better timing, bonds and mixed funds, which led to version 3 and the challenger.

| File | What it does |
|---|---|
| [s130_weekday.py](trading/research/s130_weekday.py) | Tests whether the weekday of entry matters. |
| [s131_weekday_expiry.py](trading/research/s131_weekday_expiry.py) | Separates the effect of the weekday from that of the days left to expiry. |
| [s132_nights.py](trading/research/s132_nights.py) | Measures what each extra night of holding earns. |
| [s133_intraday.py](trading/research/s133_intraday.py) | Tests leaving the take-profit order in the market all day. |
| [s134_after_hit.py](trading/research/s134_after_hit.py) | Explains why such an all-day order loses money. |
| [s135_weekday_account.py](trading/research/s135_weekday_account.py) | Runs the whole account with weekday rules. |
| [s136_why_weekday.py](trading/research/s136_why_weekday.py) | Splits each night's result into the move of the index and time decay. |
| [s137_mix.py](trading/research/s137_mix.py) | Compares what to do on Thursdays and Fridays and how much to put into each trade. |
| [s138_weekday_confirm.py](trading/research/s138_weekday_confirm.py) | Checks the weekday effect on data that was not used to find it. |
| [s139_exit_day.py](trading/research/s139_exit_day.py) | Looks for the best day to get out after an entry early in the week. |
| [s140_weekend.py](trading/research/s140_weekend.py) | Tests selling options over the weekend only. |
| [s141_megacaps.py](trading/research/s141_megacaps.py) | Tests calls on the biggest single stocks. |
| [s142_sizing.py](trading/research/s142_sizing.py) | Tries rules that change the bet size with the market. |
| [s143_bonds_gold.py](trading/research/s143_bonds_gold.py) | Looks for simple effects in bond and gold ETFs. |
| [s144_bond_cycle.py](trading/research/s144_bond_cycle.py) | Follows the monthly cycle of Treasury bonds back to 1962. |
| [s145_tlt_smile.py](trading/research/s145_tlt_smile.py) | Measures how options on bond and gold ETFs are priced. |
| [s146_tlt_calls.py](trading/research/s146_tlt_calls.py) | Tests bond calls bought before the end of the month. |
| [s147_bond_engine.py](trading/research/s147_bond_engine.py) | Adds bond trades next to the two stock trades. |
| [s148_signals.py](trading/research/s148_signals.py) | Screens new signals for the calls. |
| [s149_signal_account.py](trading/research/s149_signal_account.py) | Tests whether those signals add anything to the filter. |
| [s150_bond_signal.py](trading/research/s150_bond_signal.py) | Checks one of them, rising bonds, on years that did not choose it. |
| [s151_bond_detail.py](trading/research/s151_bond_detail.py) | Looks closer at the window and the cause of the bond cycle. |
| [s152_rebalance.py](trading/research/s152_rebalance.py) | Tests whether month-end moves depend on which of stocks and bonds was ahead. |
| [s153_rebalance_calls.py](trading/research/s153_rebalance_calls.py) | Trades that effect with SPY and QQQ calls. |
| [s154_tlt_stress.py](trading/research/s154_tlt_stress.py) | Tests how much dearer options the bond trades can take. |
| [s155_week_rule.py](trading/research/s155_week_rule.py) | Restates the weekday rule in trading days of the week, so that holidays work. |
| [s156_three_sessions.py](trading/research/s156_three_sessions.py) | Varies everything around calls that are held for three trading days at most. |
| [s157_combine.py](trading/research/s157_combine.py) | Puts version 3 together and compares mixes of sizes. |
| [s158_auctions.py](trading/research/s158_auctions.py) | Tests how Treasury prices move around auctions. |
| [s159_auction_puts.py](trading/research/s159_auction_puts.py) | Trades those auctions with bond puts. |
| [s160_vix_roll.py](trading/research/s160_vix_roll.py) | Tests puts on volatility funds, which lose value steadily. |
| [s161_candidate.py](trading/research/s161_candidate.py) | Compares the candidate for version 3 with version 2, year by year. |
| [s162_levels.py](trading/research/s162_levels.py) | Sets the three risk levels of version 3. |
| [s163_bond_exits.py](trading/research/s163_bond_exits.py) | Chooses take profit and stop of the bond calls. |
| [s164_call_exits.py](trading/research/s164_call_exits.py) | Looks for a better take profit and stop for the stock calls. |
| [s165_locked_tests.py](trading/research/s165_locked_tests.py) | The locked tests of version 3 on 2023 to 2025 and on 2026, run once. |
| [s166_two_signals.py](trading/research/s166_two_signals.py) | Rebuilds two published signals: the earnings cycle and the pressure of mixed funds. |
| [s167_gap_filter.py](trading/research/s167_gap_filter.py) | Tests the fund signal as part of the filter. |
| [s168_gap_size.py](trading/research/s168_gap_size.py) | Tests how solid the fund signal is for the size of a call. |
| [s169_last_choices.py](trading/research/s169_last_choices.py) | Settles the last open choices for version 3. |
| [s170_bond_puts.py](trading/research/s170_bond_puts.py) | Tests bond puts after months in which stocks beat bonds. |
| [s171_more_when_hungry.py](trading/research/s171_more_when_hungry.py) | Tests doing more than a bigger call when the funds are short of stocks. |
| [s172_verdict.py](trading/research/s172_verdict.py) | Applies the decision rules to the locked tests, which version 3 failed. |
| [s173_quotes_2026.py](trading/research/s173_quotes_2026.py) | Checks whether the real quotes of 2026 can be trusted. |
| [s174_where_2026_went_wrong.py](trading/research/s174_where_2026_went_wrong.py) | Finds where 2026 lost its money. |
| [s175_dear_calls.py](trading/research/s175_dear_calls.py) | Tests whether skipping expensive calls would have helped. |
| [s176_all_years.py](trading/research/s176_all_years.py) | Runs every building block on all years at once. |
| [s177_contracts.py](trading/research/s177_contracts.py) | Checks whether another call or a call spread would have been better. |
| [s178_blend.py](trading/research/s178_blend.py) | Tests mixing the filter's score and the fund signal into one number. |
| [s179_challenger.py](trading/research/s179_challenger.py) | Sets the sizes of the challenger and compares it with version 2. |
| [s180_race.py](trading/research/s180_race.py) | Estimates how much a race of one year between the two strategies can prove. |

## sector_reveral_rotation/

A backtest that buys the weakest stock sectors.

| File | What it does |
|---|---|
| [README.md](sector_reveral_rotation/README.md) | What the backtest does, how to run it and why its result is no proof. |
| [requirements.txt](sector_reveral_rotation/requirements.txt) | The Python packages it needs. |
| [src/sector_rotation.py](sector_reveral_rotation/src/sector_rotation.py) | Buys the S&P 500 sector ETFs that fell most over the last 20 trading days, holds them for the next 20 and compares the result with SPY. |
| [data/index_prices.csv](sector_reveral_rotation/data/index_prices.csv) | Daily sector ETF prices of 2019, so that it also runs without a download. |
| [outputs/performance_metrics.csv](sector_reveral_rotation/outputs/performance_metrics.csv) | Total return, yearly return, volatility, Sharpe ratio and worst fall of the strategy and of SPY. |
| [outputs/equity_curve.csv](sector_reveral_rotation/outputs/equity_curve.csv) | The growth of one dollar in the strategy and in SPY. |
| [outputs/equity_curve.png](sector_reveral_rotation/outputs/equity_curve.png) | The same growth as a chart. |
| [outputs/drawdowns.png](sector_reveral_rotation/outputs/drawdowns.png) | A chart of how far both were below their last peak. |
| [outputs/daily_returns.csv](sector_reveral_rotation/outputs/daily_returns.csv) | The daily returns of the strategy and of SPY. |
| [outputs/portfolio_weights.csv](sector_reveral_rotation/outputs/portfolio_weights.csv) | How much of each sector it held on each day. |
| [outputs/rebalance_selections.csv](sector_reveral_rotation/outputs/rebalance_selections.csv) | The sectors it picked at each rebalancing. |
| [.DS_Store](sector_reveral_rotation/.DS_Store) | A settings file of the Mac's Finder that has nothing to do with the project. |

## stochastic_volatility_research/

A paper on volatility trading, next to a copy of the sector backtest.

| File | What it does |
|---|---|
| [docs/Trading_the_Variance_Risk_Premium_under_Stochastic_Volatility.pdf](stochastic_volatility_research/docs/Trading_the_Variance_Risk_Premium_under_Stochastic_Volatility.pdf) | An eight-page paper on earning the variance risk premium when volatility is random. |
| [README.md](stochastic_volatility_research/README.md) | The same file as in `sector_reveral_rotation/`: what the backtest does, how to run it and why its result is no proof. |
| [requirements.txt](stochastic_volatility_research/requirements.txt) | The same file as in `sector_reveral_rotation/`: the Python packages it needs. |
| [src/sector_rotation.py](stochastic_volatility_research/src/sector_rotation.py) | The same file as in `sector_reveral_rotation/`: buys the S&P 500 sector ETFs that fell most over the last 20 trading days, holds them for the next 20 and compares the result with SPY. |
| [data/index_prices.csv](stochastic_volatility_research/data/index_prices.csv) | The same file as in `sector_reveral_rotation/`: daily sector ETF prices of 2019, so that it also runs without a download. |
| [outputs/performance_metrics.csv](stochastic_volatility_research/outputs/performance_metrics.csv) | The same file as in `sector_reveral_rotation/`: total return, yearly return, volatility, Sharpe ratio and worst fall of the strategy and of SPY. |
| [outputs/equity_curve.csv](stochastic_volatility_research/outputs/equity_curve.csv) | The same file as in `sector_reveral_rotation/`: the growth of one dollar in the strategy and in SPY. |
| [outputs/equity_curve.png](stochastic_volatility_research/outputs/equity_curve.png) | The same file as in `sector_reveral_rotation/`: the same growth as a chart. |
| [outputs/drawdowns.png](stochastic_volatility_research/outputs/drawdowns.png) | The same file as in `sector_reveral_rotation/`: a chart of how far both were below their last peak. |
| [outputs/daily_returns.csv](stochastic_volatility_research/outputs/daily_returns.csv) | The same file as in `sector_reveral_rotation/`: the daily returns of the strategy and of SPY. |
| [outputs/portfolio_weights.csv](stochastic_volatility_research/outputs/portfolio_weights.csv) | The same file as in `sector_reveral_rotation/`: how much of each sector it held on each day. |
| [outputs/rebalance_selections.csv](stochastic_volatility_research/outputs/rebalance_selections.csv) | The same file as in `sector_reveral_rotation/`: the sectors it picked at each rebalancing. |
| [.DS_Store](stochastic_volatility_research/.DS_Store) | A settings file of the Mac's Finder that has nothing to do with the project. |
