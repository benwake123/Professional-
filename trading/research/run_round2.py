"""Repeats the second research round, from the price model to the locked tests. Needs get_data.py and get_round2.py first. The numbers on the dashboard come at the end of run_round3.py.

    python research/run_round2.py

Runs only the steps the final strategy depends on. The searches before it (s90 to s107) and the ideas that were dropped are single scripts:
    PYTHONPATH=.:research python research/s93_barriers.py
What every step prints is kept in data/logs. The locked tests note in reports/holdout_access.jsonl that they were opened, every time they run.
"""
import os, pathlib, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]; LOGS = ROOT / "data/logs"
STAGES = (                                                                      # steps on one line do not depend on each other
    ("s108_wings",), ("s111_price_fit",),                                       # price model: shape of the smile, then the level by days to expiry
    ("s109_gate_variants",), ("callgate",),                                     # the filter, year by year; every call trade on real quotes
    ("s112_shapes_real",), ("s113_conviction",),                                # other trade shapes; bet more when the filter is surer
    ("s114_second_sleeve", "s115_real_grid"),                                   # put spreads next to the calls; strikes and expiries on real quotes
    ("s116_account",),                                                          # whole accounts, final scores
    ("s117_mdp_exit", "s118_stress"), ("s119_final_tests dry",),                # exits as a decision process; stress and luck; rehearsal of the locked test
    ("s119_final_tests 2023", "s119_final_tests 2026"),                         # the locked tests
    ("s120_real_2026 check", "s120_real_2026 2026"))                            # 2026 against real volatility surfaces


def step(cmd: str) -> None:
    t = time.time(); f, *a = cmd.split(); log = LOGS / f"{cmd.replace(' ', '_')}.log"
    with log.open("w") as out: r = subprocess.run([sys.executable, "-W", "ignore", f"research/{f}.py", *a], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, env=os.environ | {"PYTHONPATH": f"{ROOT}:{ROOT / 'research'}", "OMP_NUM_THREADS": "1", "PYTHONWARNINGS": "ignore"})
    if r.returncode: raise SystemExit(f"{cmd} failed, see {log}:\n" + "\n".join(log.read_text().splitlines()[-8:]))
    print(f"{cmd:26} {time.time() - t:5.0f} s", flush=True)


def run(stages) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    for s in stages:
        with ThreadPoolExecutor(len(s)) as ex: list(ex.map(step, s))


if __name__ == "__main__": run(STAGES)
