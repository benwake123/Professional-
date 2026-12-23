"""python -m optedge          what to do today, in the terminal
python -m optedge app      the dashboard, at http://localhost:8787"""
from __future__ import annotations

import argparse
import sys
import textwrap
from datetime import date, datetime

PORT = 8787


def show(p: dict) -> str:
    from .live.signals import leg_text, price_text
    when = datetime.fromisoformat(p["next_decision"]); out = [f"{date.fromisoformat(p['session']):%A %b %-d, %Y}   market {'closed' if p['phase'] == 'closed' else 'open'}   account ${p['equity']:,.0f}   risk {p['risk']:.0%} per full-size trade", ""]
    for x in p["exits"]:
        t = x["trade"]; out.append(f"{t['sym']:4} {x['action']:9} trade #{t['id']}, {t['contracts']} × {t['name'].lower()}" + ("" if x["pnl"] is None else f", {'+' if x['pnl'] >= 0 else '−'}${abs(x['pnl']):,.0f} now")); out.append(f"{'':15}{x['reason']}")
    for e in p["entries"]:
        word = {"ENTER": "ENTER", "NONE": "NO TRADE", "DONE": "DONE", "WAIT": "WAIT", "TOO_SMALL": "TOO BIG", "SENDING": "SENDING"}[e["action"]]; out.append(f"{e['sym']:4} {word:9} " + textwrap.fill(e["reason"], 90, subsequent_indent=" " * 15)); k = e.get("ticket")
        if k and e["action"] == "ENTER":
            out += [f"{'':15}{leg_text(g, k['sym'], k['contracts'])}" for g in k["legs"]] + [f"{'':15}As one order, limit: {price_text(k['mid'])} per share; no worse than {price_text(k['worst'])}.", f"{'':15}Can lose ${k['risk_dollars']:,.0f}. Chance of profit {k['p_profit']:.0%}."]
    return "\n".join(out + [""] + p["warnings"] + [f"Next decision: {when:%A %b %-d at %-I:%M %p} New York time."])


def main() -> int:
    a = argparse.ArgumentParser(prog="optedge", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("what", nargs="?", default="today", choices=["today", "app"]); a.add_argument("--port", type=int, default=PORT); a.add_argument("--no-browser", action="store_true"); o = a.parse_args()
    from .live.service import Service
    if o.what == "app":
        import threading, webbrowser
        import uvicorn
        from .app.server import create_app
        if not o.no_browser: threading.Timer(1.5, lambda: webbrowser.open(f"http://localhost:{o.port}")).start()
        print(f"Dashboard: http://localhost:{o.port}   (Ctrl+C stops it)"); uvicorn.run(create_app(Service(), o.port), host="127.0.0.1", port=o.port, log_level="warning"); return 0
    from .live.broker import BrokerError
    from .live.quotes import QuoteError
    try:
        print(show(Service().plan())); return 0
    except (QuoteError, BrokerError) as e:
        print(e, file=sys.stderr); return 1


if __name__ == "__main__":
    sys.exit(main())
