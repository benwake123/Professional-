"""Scheduled FOMC decision days 1994-2027 from the Federal Reserve's own calendar pages -> optedge/data/fomc.csv"""
import re, sys, calendar, pandas as pd
from pathlib import Path
src = Path(sys.argv[1]); M = {m.lower()[:3]: i for i, m in enumerate(calendar.month_name) if m}
out = []
for y in range(1994, 2021):
    t = (src / f"h{y}.html").read_text(errors="ignore")
    for h in re.findall(r"<h5[^>]*>(.*?)</h5>", t, flags=re.S):
        h = re.sub(r"<[^>]+>", "", h).strip()
        if "Meeting" not in h or "unscheduled" in h.lower() or "cancel" in h.lower(): continue
        m = re.match(r"([A-Za-z]+)(?:[/ ]+([A-Za-z]+))?\s+(\d+)(?:\s*-\s*(?:([A-Za-z]+)\s+)?(\d+))?", h)
        mo1, mo2, d1, mo3, d2 = m.groups(); mo = M[(mo3 or mo2 or mo1).lower()[:3]] if (mo3 or mo2) and (mo3 or mo2).lower()[:3] in M else M[mo1.lower()[:3]]
        out.append((pd.Timestamp(y, mo, int(d2 or d1)), h))
t = (src / "cal.html").read_text(errors="ignore")
for y in range(2021, 2028):
    i = re.search(rf"{y} FOMC Meetings", t)
    if not i: continue
    j = re.search(r"\d{4} FOMC Meetings", t[i.end():]); blk = t[i.end(): i.end() + j.start() if j else None]
    for mo, d in re.findall(r'fomc-meeting__month[^>]*>\s*<strong>(.*?)</strong>.*?fomc-meeting__date[^>]*>(.*?)</div>', blk, flags=re.S):
        d = re.sub(r"<[^>]+>", "", d).strip()
        if "unscheduled" in d.lower() or "notation" in d.lower() or "cancel" in d.lower(): continue
        n = re.findall(r"\d+", d); out.append((pd.Timestamp(y, M[mo.split("/")[-1].lower()[:3]], int(n[-1])), f"{mo} {d}"))
D = pd.DataFrame(out, columns=["date", "label"]).drop_duplicates("date").sort_values("date")
print(D.groupby(D.date.dt.year).size().to_dict()); print(D[D.date.dt.year.isin([1994, 2003, 2020, 2026, 2027])].to_string(index=False))
D[["date"]].to_csv("optedge/data/fomc.csv", index=False)
