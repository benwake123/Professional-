"""Downloads and prepares the market data behind the SPY / QQQ / IWM research. 1.3 GB to download; needs about 3 GB of disk.

    python research/get_data.py

Safe to run again: finished files are kept and checked. The dashboard does not need any of this.
Then run get_round2.py for the rest of the data and run_round2.py for the final strategy.

  option chains 2008-2025   github.com/lambdaclass/options_portfolio_backtester, release data-v1 (checked by SHA-256)
  daily prices              Yahoo Finance
  VIX, VIX9D, VIX3M ...     CBOE
  Treasury yields           FRED
"""
import hashlib, io, os, pathlib, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, requests

ROOT = pathlib.Path(__file__).resolve().parents[1]; os.chdir(ROOT); sys.path.insert(0, str(ROOT))
from optedge import config
from optedge.data import chains, market

URL = "https://github.com/lambdaclass/options_portfolio_backtester/releases/download/data-v1/"
SHA = {
    "SPY_options.parquet": "a7152991b45b81f090f970e945bf88def8093b8ecb9b250e9891cb6d88041f0a",
    "QQQ_options.parquet": "1f831556cd87ec9d7af43d3b47a69a829ffb2fb199cfcef4ff55d289badf8734",
    "IWM_options.parquet": "d16a728116f8095c97c39ed66e75000bf66a0ab422b678002eb9f6086fd10ee5"}
YIELDS = {"1_month": "DGS1MO", "3_month": "DGS3MO", "6_month": "DGS6MO", "1_year": "DGS1", "2_year": "DGS2", "5_year": "DGS5", "10_year": "DGS10", "30_year": "DGS30"}
T0 = time.time(); say = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def digest(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(1 << 22): h.update(b)
    return h.hexdigest()


def fetch(name: str) -> None:
    """Resumes a broken download, and refuses a file that is not byte for byte the one the research used."""
    out, part = config.RAW / name, config.RAW / (name + ".part")
    if out.exists() and digest(out) == SHA[name]: say(name, "already here"); return
    for _ in range(5):
        have = part.stat().st_size if part.exists() else 0
        try:
            with requests.get(URL + name, headers={"Range": f"bytes={have}-"} if have else {}, stream=True, timeout=60) as r:
                if r.status_code == 416: break
                r.raise_for_status()
                with part.open("ab" if r.status_code == 206 else "wb") as f:
                    for b in r.iter_content(1 << 20): f.write(b)
            break
        except requests.RequestException as e: say(name, "interrupted, going on:", type(e).__name__); time.sleep(3)
    if digest(part) != SHA[name]: part.unlink(); raise SystemExit(f"{name}: wrong checksum. The file at the source has changed; nothing was used.")
    part.rename(out); say(name, "downloaded")


def yields() -> None:
    def one(k): d = pd.read_csv(io.StringIO(requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": YIELDS[k], "cosd": "1990-01-01"}, timeout=60).text), index_col=0, parse_dates=True, na_values=".").iloc[:, 0].astype(float); return d.rename(k)
    with ThreadPoolExecutor(4) as ex: d = pd.concat(list(ex.map(one, YIELDS)), axis=1, sort=True).dropna(how="all")
    d.rename_axis("date").to_parquet(config.DATA / "treasury.parquet")


def run(*cmd: str) -> None:
    p = subprocess.run([sys.executable, "-W", "ignore", *cmd], env=os.environ | {"PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
    if p.returncode: raise SystemExit(f"{' '.join(cmd)} failed:\n{p.stderr[-2000:]}")
    say(" ".join(cmd), "done")


if __name__ == "__main__":
    config.RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as ex: list(ex.map(fetch, SHA))
    for s in config.ETFS:
        if not (config.DATA / f"chain_{s}.parquet").exists(): say(s, f"{chains.build(s):,} quotes kept")
    if not (config.DATA / "bars.parquet").exists(): market.refresh(); say("daily prices and volatility indices")
    if not (config.DATA / "treasury.parquet").exists(): yields(); say("Treasury yields")
    if not (config.DATA / "index_long.parquet").exists(): run("research/s04_index_history.py")
    if not (config.DATA / "smile_QQQ.npy").exists(): run("research/s47_smiles.py")
    if not (config.DATA / "panel_QQQ_synth.parquet").exists(): run("research/s54_synthetic.py")
    jobs = [(f, s) for f, out in (("s02_panel", "panel_{}"), ("s40_modern_panel", "panel_{}_modern"), ("s05_features", "surf_{}")) for s in config.ETFS if not (config.DATA / f"{out.format(s)}.parquet").exists()]
    with ThreadPoolExecutor(3) as ex: list(ex.map(lambda j: run(f"research/{j[0]}.py", j[1]), jobs))
    say("ready")
