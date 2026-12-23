"""Repeats the last part of the third research round: the locked tests of versions 2 and 3 with the real quotes of 2026, and every number on the dashboard. Needs run_round2.py and get_round3.py first.

    python research/run_round3.py

The ideas tried before the tests (s130 to s171) and the checks made after them (s172 to s180) are single scripts:
    PYTHONPATH=.:research python research/s168_gap_size.py
"""
from run_round2 import run

STAGES = (
    ("s143_bonds_gold", "s144_bond_cycle"),                                     # bond prices and yields, fetched if missing
    ("s165_locked_tests 2023",), ("s165_locked_tests 2026",),                   # the locked tests; the second one also writes the real quotes of 2026
    ("s121_results",))                                                          # everything the dashboard shows

if __name__ == "__main__": run(STAGES)
