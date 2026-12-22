"""Readiness report: which credentials are still blank, and (optionally) do the
real accounts respond. Run any time:  python -m hh preflight [--live]"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import httpx

from hh.config import FEATURE_GROUPS, Settings

OK, MISSING, ERROR, SKIPPED = "ok", "missing", "error", "skipped"


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str = ""
    week: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


def _config_checks(s: Settings) -> list[CheckResult]:
    out = []
    for key, g in FEATURE_GROUPS.items():
        miss = s.missing(key)
        if miss:
            out.append(CheckResult(g.label, MISSING, "blank: " + ", ".join(miss), g.week))
        else:
            out.append(CheckResult(g.label, OK, "configured", g.week))
    return out


def _tool_checks() -> list[CheckResult]:
    from hh.render.video import RenderError, ffmpeg_exe

    try:
        return [CheckResult("Video tools (FFmpeg)", OK, ffmpeg_exe(), 5)]
    except RenderError as e:
        return [CheckResult("Video tools (FFmpeg)", MISSING, str(e), 5)]


def _twilio_live(s: Settings, client: httpx.Client) -> CheckResult:
    name = "Twilio SMS (live)"
    r = client.get(
        f"https://api.twilio.com/2010-04-01/Accounts/{s.twilio_account_sid}.json",
        auth=(s.twilio_account_sid, s.twilio_auth_token),
    )
    if r.status_code == 200:
        return CheckResult(name, OK, f"status={r.json().get('status')}", 3)
    return CheckResult(name, ERROR, f"HTTP {r.status_code}", 3)


def _instagram_live(s: Settings, client: httpx.Client) -> CheckResult:
    name = "Instagram publishing (live)"
    ver = s.meta_graph_version
    if s.instagram_login_mode == "facebook":
        url = f"https://graph.facebook.com/{ver}/{s.instagram_user_id}"
        params = {"fields": "username,name", "access_token": s.instagram_access_token}
    else:
        url = f"https://graph.instagram.com/{ver}/me"
        params = {"fields": "user_id,username,account_type", "access_token": s.instagram_access_token}
    r = client.get(url, params=params)
    if r.status_code != 200:
        return CheckResult(name, ERROR, f"HTTP {r.status_code}: {r.text[:200]}", 4)
    d = r.json()
    acct = d.get("account_type")
    if acct and acct not in ("BUSINESS", "MEDIA_CREATOR", "CREATOR"):
        return CheckResult(name, ERROR, f"@{d.get('username')} is {acct}; needs Business or Creator", 4)
    return CheckResult(name, OK, f"@{d.get('username')} {acct or ''}".strip(), 4)


def _google_live(s: Settings, client: httpx.Client) -> CheckResult:
    from hh.drive import GoogleDriveClient

    name = "Google Drive / Sheets (live)"
    folder = GoogleDriveClient(s).verify()
    return CheckResult(name, OK, f"can read root folder {folder!r}", 2)


LIVE_CHECKS = {"google": _google_live, "twilio": _twilio_live, "instagram": _instagram_live}


def run_preflight(s: Settings, live: bool = False, client: httpx.Client | None = None) -> list[CheckResult]:
    results = _config_checks(s) + _tool_checks()
    if not live:
        return results
    own = client is None
    client = client or httpx.Client(timeout=15)
    try:
        for key, fn in LIVE_CHECKS.items():
            if s.missing(key):
                results.append(CheckResult(f"{FEATURE_GROUPS[key].label} (live)", SKIPPED, "credentials missing", FEATURE_GROUPS[key].week))
                continue
            try:
                results.append(fn(s, client))
            except Exception as e:  # noqa: BLE001  network, auth or library errors
                results.append(CheckResult(f"{FEATURE_GROUPS[key].label} (live)", ERROR, str(e), FEATURE_GROUPS[key].week))
    finally:
        if own:
            client.close()
    return results


def format_report(results: list[CheckResult]) -> str:
    icon = {OK: "[ OK ]", MISSING: "[TODO]", ERROR: "[FAIL]", SKIPPED: "[skip]"}
    lines = [f"{icon[r.status]} (week {r.week}) {r.name}: {r.detail}" for r in sorted(results, key=lambda r: (r.week, r.name))]
    return "\n".join(lines)
