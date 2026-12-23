"""Paths, research splits and cost assumptions shared by every module."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = Path.home() / "Library/Application Support/OptEdge"                                       # where `optedge install` keeps the program on a Mac, see mac.py
HOME = Path(os.environ.get("OPTEDGE_HOME") or (LIBRARY if (LIBRARY / "state").exists() else ROOT))      # trades, settings and broker keys: one account, wherever the program is started from
DATA = Path(os.environ.get("OPTEDGE_DATA", ROOT / "data"))
RAW = Path(os.environ.get("OPTEDGE_RAW", DATA / "raw"))
REPORTS = ROOT / "reports"
ETFS = ("SPY", "QQQ", "IWM")

# Fixed BEFORE any strategy return was looked at. See reports/PROTOCOL.md.
TRAIN_END = "2018-12-31"
VALID_END = "2022-12-31"
HOLDOUT_END = "2025-12-31"
STOCK_TRAIN_END, STOCK_VALID_END = "2021-12-31", "2023-12-31"    # single-stock data starts in 2019

COMMISSION = 0.65      # $ per contract per side
FEES = 0.05            # exchange / regulatory, $ per contract per side
SPREAD_CROSS = 1.0     # fraction of the half-spread paid on every leg (1.0 = buy ask, sell bid)

HOLDOUT_LOG = REPORTS / "holdout_access.jsonl"
TRIAL_LOG = REPORTS / "trials.jsonl"


def research_cutoff(unlock: str | None = None) -> str:
    """Last date research code may see. Unlocking needs a reason and is logged permanently.

    unlock="stocks" is the ordinary single-stock research window, not a holdout opening.
    """
    if unlock is None:
        return VALID_END
    if unlock == "stocks":
        return STOCK_VALID_END
    HOLDOUT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with HOLDOUT_LOG.open("a") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "reason": unlock}) + "\n")
    return "2099-12-31"


def log_trial(name: str, **metrics) -> None:
    """Every strategy variant evaluated is recorded: the count feeds the deflated Sharpe ratio."""
    TRIAL_LOG.parent.mkdir(parents=True, exist_ok=True)
    with TRIAL_LOG.open("a") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "name": name, **metrics}, default=float) + "\n")
