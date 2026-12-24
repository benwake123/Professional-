"""Keeps the system running on a Mac: started at login, started again if it ever stops, and awake when it has to decide.

macOS does not let background programs read the Documents folder, so what runs is a copy of the program with its own Python packages in
~/Library/Application Support/OptEdge. Installing again updates that copy and keeps the trades and settings.
"""
from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

from . import config
from .live.clock import ET

LABEL = "com.optedge.app"; USER = Path.home()
HOME, AGENT, LOG, ICON = config.LIBRARY, USER / f"Library/LaunchAgents/{LABEL}.plist", USER / "Library/Logs/OptEdge.log", USER / "Applications/OptEdge.app"
PYTHON = HOME / "venv/bin/python"


def running(port: int) -> bool:
    """Is the dashboard already being served on this port?"""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as r: return b"OptEdge" in r.read()
    except OSError: return False


def _launchctl(*args: str) -> subprocess.CompletedProcess: return subprocess.run(["/bin/launchctl", *args], capture_output=True, text=True)


def _stop() -> None:
    """Stop the background program and wait until it is really gone."""
    job = f"gui/{os.getuid()}/{LABEL}"; _launchctl("bootout", job); end = time.time() + 15
    while _launchctl("print", job).returncode == 0 and time.time() < end: time.sleep(.3)


def _packages() -> None:
    need = f"{sys.version}\n{(config.ROOT / 'requirements.txt').read_text()}"; mark = HOME / "venv/installed.txt"
    if PYTHON.exists() and mark.exists() and mark.read_text() == need: return
    print("Installing the Python packages. This takes a minute or two.", flush=True); shutil.rmtree(HOME / "venv", ignore_errors=True); subprocess.run([getattr(sys, "_base_executable", None) or sys.executable, "-m", "venv", str(HOME / "venv")], check=True)
    subprocess.run([str(PYTHON), "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "-r", str(config.ROOT / "requirements.txt")], check=True); mark.write_text(need)


def _program() -> None:
    """Copy the program. The first time, trades, settings and broker keys of the project folder come along."""
    new = HOME / "optedge.new"; shutil.rmtree(new, ignore_errors=True); shutil.copytree(config.ROOT / "optedge", new, ignore=shutil.ignore_patterns("__pycache__")); shutil.rmtree(HOME / "optedge", ignore_errors=True); new.rename(HOME / "optedge")
    if not (HOME / "state/journal.db").exists():
        for x in ("state", "secrets"):
            if (config.ROOT / x).exists(): shutil.copytree(config.ROOT / x, HOME / x, dirs_exist_ok=True)


def _icon(port: int) -> None:
    """A small app that opens the dashboard, so that Spotlight and the Applications folder know it."""
    shutil.rmtree(ICON, ignore_errors=True); run = ICON / "Contents/MacOS/OptEdge"; run.parent.mkdir(parents=True); (ICON / "Contents/Resources").mkdir(); shutil.copy(config.ROOT / "optedge/app/icon.icns", ICON / "Contents/Resources/icon.icns"); run.write_text(f"#!/bin/sh\nexec /usr/bin/open http://localhost:{port}\n"); run.chmod(0o755)
    (ICON / "Contents/Info.plist").write_bytes(plistlib.dumps({"CFBundleName": "OptEdge", "CFBundleIdentifier": "com.optedge.open", "CFBundleExecutable": "OptEdge", "CFBundleIconFile": "icon", "CFBundlePackageType": "APPL", "CFBundleShortVersionString": "1.0", "LSUIElement": True}))


def _service(port: int) -> None:
    LOG.unlink(missing_ok=True); AGENT.parent.mkdir(parents=True, exist_ok=True)
    AGENT.write_bytes(plistlib.dumps({"Label": LABEL, "ProgramArguments": [str(PYTHON), "-W", "ignore", "-m", "optedge", "app", "--no-browser", "--port", str(port)], "WorkingDirectory": str(HOME), "EnvironmentVariables": {"PYTHONUTF8": "1", "OMP_NUM_THREADS": "1"}, "RunAtLoad": True, "KeepAlive": True, "ThrottleInterval": 15, "ProcessType": "Interactive", "StandardOutPath": str(LOG), "StandardErrorPath": str(LOG)}))
    r = _launchctl("bootstrap", f"gui/{os.getuid()}", str(AGENT))
    if r.returncode: raise RuntimeError(f"macOS refused to start it: {(r.stderr or r.stdout).strip()}")


def install(port: int, browser: bool = True) -> int:
    if sys.platform != "darwin": print("This command is for macOS. On other systems, start `python -m optedge app` and leave it running."); return 1
    if config.ROOT == HOME: print("This is the installed copy. Run the command from the project folder."); return 1
    HOME.mkdir(parents=True, exist_ok=True); _packages(); _stop()
    if running(port): print(f"Something is already using port {port}. Stop it first, or choose another one with --port."); return 1
    _program(); _icon(port); _service(port); end = time.time() + 90
    while not running(port):
        if time.time() > end: print(f"It does not answer. The last lines of {LOG}:\n" + "\n".join(LOG.read_text().splitlines()[-15:] if LOG.exists() else [])); return 1
        time.sleep(.5)
    local = datetime.now(ET).replace(hour=15, minute=45, second=0).astimezone(); wake = datetime.now(ET).replace(hour=15, minute=40, second=0).astimezone()
    print(f"""OptEdge is running, and from now on it starts by itself when you log in.
Dashboard: http://localhost:{port}   (or open "OptEdge" with Spotlight)

It decides at 3:45 pm New York time ({local:%-I:%M %p} here). The Mac has to be awake then, so leave it open and plugged in.
To let it wake up by itself on weekdays, run this once:
    sudo pmset repeat wakeorpoweron MTWRF {wake:%H:%M:%S}

Trades and settings: {HOME / 'state'}
Stop and remove it:  python -m optedge uninstall""")
    if browser: subprocess.run(["/usr/bin/open", f"http://localhost:{port}"])
    return 0


def uninstall() -> int:
    if sys.platform != "darwin": print("There is nothing to remove: this command is for macOS."); return 1
    _stop(); AGENT.unlink(missing_ok=True)
    for x in (ICON, HOME / "optedge", HOME / "venv"): shutil.rmtree(x, ignore_errors=True)
    print(f"Stopped and removed. Your trades and settings are still in {HOME}. Delete that folder to remove them too." if HOME.exists() else "Stopped and removed."); return 0


_caffeine: subprocess.Popen | None = None


def keep_awake(status: dict, run=subprocess.Popen) -> None:
    """From 25 minutes before the decision until just after the close, a Mac that is on does not fall asleep by itself.

    A sleeping Mac wakes up for a few seconds about every quarter of an hour. On mains power -s then keeps it awake, even with the lid closed; on battery macOS ignores that.
    """
    global _caffeine
    left = (status["next_decision"] - status["now"]).total_seconds()
    if sys.platform == "darwin" and -900 < left < 1500 and (_caffeine is None or _caffeine.poll() is not None): _caffeine = run(["/usr/bin/caffeinate", "-i", "-s", "-t", str(int(left) + 1200)])
