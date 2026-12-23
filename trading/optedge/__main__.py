"""python -m optedge            what it holds and what it would do now, in the terminal
python -m optedge app        the system with its dashboard, at http://localhost:8787
python -m optedge install    keep it running in the background from now on (macOS)
python -m optedge uninstall  stop that again"""
from __future__ import annotations

import argparse
import sys
import textwrap
from datetime import date, datetime

PORT = 8787


def show(p: dict) -> str:
    from .live.desk import leg_text, price_text, title
    when = datetime.fromisoformat(p["next_decision"]); out = [f"{date.fromisoformat(p['session']):%A %b %-d, %Y}   market {'closed' if p['phase'] == 'closed' else 'open'}   account ${p['equity']:,.0f}   risk level: {p['level']}   automatic: {'on' if p['auto'] else 'off'}", ""]
    for x in p["exits"]: t = x["trade"]; out += [f"{x['action']:6} #{t['id']} {t['contracts']} × {title(t)}" + ("" if x["pnl"] is None else f", {'+' if x['pnl'] >= 0 else '−'}${abs(x['pnl']):,.0f} now"), f"{'':7}{x['reason']}"]
    for e in p["entries"]:
        word = {"ENTER": "OPEN", "NONE": "NOTHING", "DONE": "DONE", "WAIT": "WAIT", "TOO_SMALL": "TOO BIG", "SENDING": "SENDING"}[e["action"]]; out.append(f"{word:6} {e['sym']}  " + textwrap.fill(e["reason"], 100, subsequent_indent=" " * 12)); k = e.get("ticket")
        if k and e["action"] == "ENTER": out += [f"{'':12}{leg_text(g, k['sym'], k['contracts'])}" for g in k["legs"]] + [f"{'':12}Limit: {price_text(k['mid'])} per share, no worse than {price_text(k['worst'])}.", f"{'':12}Close at +${k['target_dollars']:,.0f} or −${k['stop_dollars']:,.0f}, or on {date.fromisoformat(k['last_day']):%a %b %-d}. Chance of the target: {k['odds']['p_target']:.0%}."]
    return "\n".join(out + [""] + p["warnings"] + [f"Next decision: {when:%A %b %-d at %-I:%M %p} New York time."])


def main() -> int:
    a = argparse.ArgumentParser(prog="optedge", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("what", nargs="?", default="today", choices=["today", "app", "install", "uninstall"]); a.add_argument("--port", type=int, default=PORT); a.add_argument("--no-browser", action="store_true"); o = a.parse_args()
    if o.what in ("install", "uninstall"):
        from . import mac
        return mac.install(o.port, not o.no_browser) if o.what == "install" else mac.uninstall()
    from .live.service import Service
    if o.what == "app":
        import threading, webbrowser
        import uvicorn
        from . import mac
        from .app.server import create_app
        if mac.running(o.port):                       # never two at once: with one Alpaca account, both would trade
            print(f"It is already running: http://localhost:{o.port}"); o.no_browser or webbrowser.open(f"http://localhost:{o.port}"); return 0
        s = Service(); s.pause = 9.                    # seconds between automatic actions, so that each one can be watched
        if not o.no_browser: threading.Timer(1.5, lambda: webbrowser.open(f"http://localhost:{o.port}")).start()
        print(f"Dashboard: http://localhost:{o.port}   (Ctrl+C stops it)", flush=True); uvicorn.run(create_app(s, o.port), host="127.0.0.1", port=o.port, log_level="warning", timeout_graceful_shutdown=2); return 0
    from .live.broker import BrokerError
    from .live.quotes import QuoteError
    try: print(show(Service().plan())); return 0
    except (QuoteError, BrokerError) as e: print(e, file=sys.stderr); return 1


if __name__ == "__main__":
    sys.exit(main())
