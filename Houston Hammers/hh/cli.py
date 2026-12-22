"""Command line: python -m hh <command>"""
from __future__ import annotations

import argparse
import shutil
import sys

from hh import db
from hh.config import CREDENTIALS_FILE, PROJECT_ROOT, get_settings
from hh.logging_setup import setup_logging
from hh.preflight import ERROR, format_report, run_preflight
from hh.util import gen_secret


def cmd_init(_: argparse.Namespace) -> int:
    example = PROJECT_ROOT / "credentials.env.example"
    if CREDENTIALS_FILE.exists():
        print(f"{CREDENTIALS_FILE} already exists - not overwriting.")
        return 0
    shutil.copy(example, CREDENTIALS_FILE)
    print(f"Created {CREDENTIALS_FILE}. Fill it in as you get access, then run: python -m hh preflight")
    return 0


def cmd_preflight(a: argparse.Namespace) -> int:
    results = run_preflight(get_settings(), live=a.live)
    print(format_report(results))
    return 1 if any(r.status == ERROR for r in results) else 0


def cmd_initdb(_: argparse.Namespace) -> int:
    db.init_db()
    print("Database ready.")
    return 0


def cmd_serve(a: argparse.Namespace) -> int:
    import uvicorn
    uvicorn.run("hh.api.app:app", host=a.host, port=a.port, reload=a.reload)
    return 0


def cmd_gen_secret(_: argparse.Namespace) -> int:
    print(gen_secret())
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hh")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="create credentials.env from the template").set_defaults(fn=cmd_init)
    pf = sub.add_parser("preflight", help="show which credentials are missing")
    pf.add_argument("--live", action="store_true", help="also test the real accounts")
    pf.set_defaults(fn=cmd_preflight)
    sub.add_parser("initdb", help="create/upgrade database tables").set_defaults(fn=cmd_initdb)
    sv = sub.add_parser("serve", help="run the web backend")
    sv.add_argument("--host", default="0.0.0.0")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--reload", action="store_true")
    sv.set_defaults(fn=cmd_serve)
    sub.add_parser("gen-secret", help="print a random secret").set_defaults(fn=cmd_gen_secret)
    return p


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
