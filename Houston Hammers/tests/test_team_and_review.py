import csv
from datetime import datetime

import numpy as np
import pytest
from sqlalchemy import select

from hh.highlights import team
from hh.highlights.review import export_review, import_labels, pick_for_review
from hh.highlights.service import apply_team_filter
from hh.highlights.scoring import Scored
from hh.learning import build_dataset
from hh.models import Candidate, SourceAsset
from hh.render.brand import Jerseys
from hh.storage import LocalStorage

NAVY, LIGHT, COURT = (16, 34, 71), (145, 169, 189), (40, 80, 160)


def make_frames(n=10, ours=True, opp=True, court=COURT):
    frames = np.zeros((n, 180, 320, 3), dtype=np.uint8)
    frames[:] = court
    frames[:, :20] = (90, 90, 90)
    for i in range(n):                                   # players move: foreground differs from the median background
        x = 20 + i * 25
        if ours:
            frames[i, 90:130, x:x + 20] = NAVY
        if opp:
            frames[i, 100:140, 300 - x - 20:300 - x] = LIGHT
    return frames


def test_hex_and_foreground_ignores_static_court():
    assert team.hex_to_rgb("#102247") == NAVY
    m = team.foreground(make_frames())
    assert m.mean() < 0.15                                # court/wall pixels are background


def test_classify_tells_teams_apart():
    st = team.classify(make_frames(), ["#102247"], ["#91a9bd"])
    assert st.team_visible == 1.0 and 0.4 < st.team_share < 0.6
    st = team.classify(make_frames(ours=False), ["#102247"], ["#91a9bd"])
    assert st.team_visible == 0.0 and st.team_share == 0.0 and st.opp_px > 0
    st = team.classify(make_frames(opp=False), ["#102247"], ["#91a9bd"])
    assert st.team_share == 1.0
    assert team.classify(make_frames(), [], ["#91a9bd"]).team_share is None           # not configured


def test_court_colour_is_not_mistaken_for_a_jersey():
    st = team.classify(make_frames(ours=False, opp=False), ["#102247"], ["#91a9bd"])
    assert st.ours_px == 0 and st.opp_px == 0


def test_dominant_colors_finds_jerseys():
    cols = dict(team.dominant_colors(make_frames(), 4))
    assert any(abs(int(c[1:3], 16) - 16) < 25 and abs(int(c[5:7], 16) - 71) < 25 for c in cols)


def test_apply_team_filter_flags_clips_without_our_team(monkeypatch, tmp_path):
    scored = [Scored(0, 10, 1, 8, 8, 0, 0, 0, 0, 0, 70, 0.9, {}, {}, []) for _ in range(2)]
    seq = iter([make_frames(), make_frames(ours=False)])
    monkeypatch.setattr(team, "sample_frames", lambda *a, **k: next(seq))
    apply_team_filter(scored, tmp_path / "x.mp4", "ffmpeg", Jerseys(ours=["#102247"], opponent=["#91a9bd"]))
    assert scored[0].flags == [] and scored[1].flags and scored[1].flags[0].startswith("our team not clearly visible")
    # not configured -> untouched
    fresh = [Scored(0, 10, 1, 8, 8, 0, 0, 0, 0, 0, 70, 0.9, {}, {}, [])]
    apply_team_filter(fresh, tmp_path / "x.mp4", "ffmpeg", Jerseys())
    assert fresh[0].flags == [] and "team_share" not in fresh[0].raw


def test_flagged_team_forces_review():
    from hh.highlights.service import classify_candidate
    sc = Scored(0, 10, 1, 8, 8, 0, 0, 0, 0, 0, 95, 0.9, {}, {}, ["our team not clearly visible (0% of frames)"])
    assert classify_candidate(sc, True)[0] == "needs_review"


# ----------------------------------------------------------------- review labels
@pytest.fixture
def cands(session):
    a = SourceAsset(drive_file_id="1", revision="1", name="m.mp4", kind="video", status="ready", storage_key="m.mp4", rights_status="cleared",
                    event_date=datetime(2026, 1, 1))
    session.add(a)
    session.flush()
    rows = [Candidate(asset_id=a.id, start=i * 30, end=i * 30 + 10, s_rules=100 - i, score=100 - i, rank=i + 1,
                      features={"A": 50, "M": 50, "Q": 50, "R": 50 + i, "C": 10, "hits": 5, "raw": {}}) for i in range(30)]
    session.add_all(rows)
    session.commit()
    return a, rows


def test_pick_for_review_is_stratified(cands):
    _, rows = cands
    pick = pick_for_review(rows, 12)
    ids = {r.id for r in pick}
    assert len(pick) == 12 and rows[0].id in ids and rows[-1].id in ids                 # includes best AND worst


def test_labels_roundtrip_and_blank_means_unreviewed(session, cands, tmp_path):
    a, rows = cands
    p = tmp_path / "labels.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["candidate_id", "file", "start", "end", "label", "notes"])
        w.writerow([rows[0].id, "x", 0, 1, "good", ""])
        w.writerow([rows[1].id, "x", 0, 1, "0", ""])
        w.writerow([rows[2].id, "x", 0, 1, "", ""])          # not reviewed
    res = import_labels(session, p)
    session.commit()
    assert res == {"labeled": 2, "skipped_blank": 1}
    ds = build_dataset(session)
    assert sorted(r.y for r in ds) == [0, 1] and len(ds) == 2                    # the blank one is NOT a negative
    bad = tmp_path / "bad.csv"
    bad.write_text("candidate_id,file,start,end,label,notes\n%d,x,0,1,maybe,\n" % rows[0].id)
    with pytest.raises(ValueError):
        import_labels(session, bad)


def test_export_review_writes_clips_and_hides_scores(session, cands, tmp_path):
    import subprocess
    from hh.render.video import ffmpeg_exe
    a, rows = cands
    src = tmp_path / "m.mp4"
    r = subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=25:duration=60",
                        "-f", "lavfi", "-i", "sine=frequency=300:duration=60", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)])
    assert r.returncode == 0
    store = LocalStorage(tmp_path / "s")
    store.put_file("m.mp4", src)
    for c in rows:
        c.start, c.end = c.start % 40, c.start % 40 + 5
    session.commit()
    path = export_review(session, store, a.id, tmp_path / "review", 6)
    lines = list(csv.DictReader(open(path)))
    assert len(lines) == 6 and "score" not in lines[0] and all((tmp_path / "review" / l["file"]).stat().st_size > 0 for l in lines)
