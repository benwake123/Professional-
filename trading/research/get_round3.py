"""The extra data of the third research round. Run get_data.py, get_round2.py and run_round2.py first.

    python research/get_round3.py

Fetches the full option chains of SPY, QQQ and TLT for every evening of 2026, saved by github.com/oceanyang2024 (MIT licence), about 700 MB. Safe to run again: what is there is kept.
Bond prices, yields and volatility indexes are fetched by the scripts themselves when they are missing. The minute prices (histdata.com) and VIX futures (CBOE) behind two dropped ideas,
s133 and s160, are not fetched.
"""
import pathlib, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor

DIR = pathlib.Path(__file__).resolve().parents[1] / "data/chains2026"


def get(name: str) -> str:
    to = DIR / name
    if (to / "data").exists(): return f"{name}: already there"
    part = DIR / f"{name}.part"; shutil.rmtree(part, ignore_errors=True)                 # left over from a download that broke off
    subprocess.run(["git", "clone", "--quiet", "--depth", "1", f"https://github.com/oceanyang2024/{name}.git", str(part)], check=True)
    shutil.rmtree(part / ".git"); part.rename(to); return f"{name}: downloaded"


if __name__ == "__main__":
    DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as ex:
        for line in ex.map(get, ("spy-option", "qqq-option", "tlt-option")): print(line, flush=True)
