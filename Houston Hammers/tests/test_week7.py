import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import select

from hh import config
from hh.highlights import detect
from hh.highlights.evaluation import evaluate
from hh.highlights.features import SR, analyze_pcm, extract_video_signals, pick_peaks
from hh.highlights.scoring import Calibration, quality, s_rules
from hh.highlights.service import analyze_asset, analyze_file, classify_candidate
from hh.models import Candidate, SourceAsset
from hh.render.video import ffmpeg_exe
from hh.storage import LocalStorage


# ----------------------------------------------------------------- formulas from the plan
def test_plan_example_scores():
    assert s_rules(A=80, M=90, Q=75, R=95, C=60) == 83.5
    assert quality(dict(sharpness=100, stability=100, exposure=100, framing=100, audio=100)) == 100.0


def test_calibration_normalisation_and_roundtrip(tmp_path):
    cal = Calibration()
    assert cal.norm("hit_count", 3) == 0 and cal.norm("hit_count", 20) == 100 and cal.norm("hit_count", 99) == 100
    assert cal.norm("shake_px", 0.0, invert=True) == 100
    cal.profile["hit_count"] = (1.0, 5.0)
    cal.save(tmp_path / "c.json")
    assert Calibration.load(tmp_path / "c.json").profile["hit_count"] == (1.0, 5.0)


# ----------------------------------------------------------------- detection logic
def test_pick_peaks_min_distance():
    v = np.zeros(100)
    v[[10, 12, 50]] = [5, 9, 7]
    assert list(pick_peaks(v, 1.0, 5)) == [12, 50]


def test_find_rallies_groups_by_gap():
    hits = np.array([1, 1.5, 2, 2.5, 3.0, 10, 10.5, 20, 20.4, 20.8, 21.2])
    r = detect.find_rallies(hits, 2.0, 3)
    assert [(a, b, n) for a, b, n in r] == [(1.0, 3.0, 5), (20.0, 21.2, 4)]


def test_window_respects_scene_cut_and_length():
    cfg = config.HighlightTuning()
    hits = np.arange(10, 14, 0.5)
    w = detect.window_for_rally((10, 13.5, 8), hits, [(0, 12), (12, 60)], cfg, 60)   # cut at 12
    assert 0 <= w[0] and w[1] <= 12                          # padded, but never crosses the cut at 12
    w = detect.window_for_rally((10, 13.5, 8), hits, [(0, 60)], cfg, 60)
    assert w == (8.5, 16.5)
    s0, e0 = detect.window_for_rally((10, 11, 3), np.array([10, 10.5, 11]), [(0, 60)], cfg, 60)
    assert e0 - s0 >= 6 - 0.01                              # short rallies are padded to the minimum clip length


def test_overlap_suppression_and_diversity():
    items = [(0, 10, 90), (2, 12, 80), (30, 40, 70), (33, 43, 85)]
    kept = detect.suppress_overlaps(items, lambda x: x[2], lambda x: (x[0], x[1]), 0.3)
    assert sorted(kept) == [(0, 10, 90), (33, 43, 85)]
    ranked = [(0, 5, 9), (6, 11, 8), (40, 45, 7)]
    assert detect.select_diverse(ranked, 2, 15, lambda x: (x[0], x[1])) == [(0, 5, 9), (40, 45, 7)]


def test_threshold_classification():
    from hh.highlights.scoring import Scored
    def sc(score, conf=0.9, flags=()):
        return Scored(0, 10, 1, 8, 8, 0, 0, 0, 0, 0, score, conf, {}, {}, list(flags))
    assert classify_candidate(sc(85), True)[0] == "auto_draft"
    assert classify_candidate(sc(70), True)[0] == "shortlist"
    assert classify_candidate(sc(50), True)[0] == "skipped"
    st, why = classify_candidate(sc(95), False)
    assert st == "needs_review" and "rights" in why[0]                 # rights never offset by excitement
    assert classify_candidate(sc(95, conf=0.3), True)[0] == "needs_review"
    assert classify_candidate(sc(95, flags=["unusable framing"]), True)[0] == "needs_review"


def test_evaluation_metrics():
    cands = {"1": [(10, 20, 90), (50, 60, 80), (100, 110, 70), (200, 210, 60)]}
    labels = {"1": [[12, 22], [100, 108], [300, 310]]}
    r = evaluate(cands, labels, k=3)
    assert r["precision_at_k"] == round(2 / 3, 3) and r["recall_of_highlights"] == round(2 / 3, 3)
    assert r["mean_score_matched"] == 80.0 and r["mean_score_unmatched"] == 80.0


# ----------------------------------------------------------------- audio on synthetic signals
def synth_audio(total=30.0, rally=(8.0, 16.0), seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.004, int(total * SR)).astype(np.float32)           # quiet background
    t = rally[0]
    while t < rally[1]:                                                    # sharp paddle-like clicks
        i = int(t * SR)
        n = int(0.008 * SR)
        x[i:i + n] += (rng.normal(0, 0.5, n) * np.hanning(n)).astype(np.float32)
        t += 0.55
    j0, j1 = int(rally[1] * SR) + int(0.5 * SR), int((rally[1] + 3) * SR)   # crowd cheer afterwards
    x[j0:j1] += rng.normal(0, 0.08, j1 - j0).astype(np.float32)
    return np.clip(x, -1, 1)


def test_audio_finds_hits_and_rally():
    a = analyze_pcm(synth_audio())
    assert a.has_audio
    in_rally = a.hits[(a.hits > 7.8) & (a.hits < 16.5)]
    assert 11 <= in_rally.size <= 16                                       # ~14 clicks
    assert a.hits[(a.hits < 7.5) | (a.hits > 17)].size <= 2                # not triggered by the quiet part / cheer swell
    r = detect.find_rallies(a.hits, 2.0, 3)
    assert len(r) >= 1 and abs(r[0][0] - 8.0) < 0.6 and abs(r[0][1] - 15.6) < 1.0


def test_silent_audio_is_handled():
    assert not analyze_pcm(np.zeros(100, dtype=np.float32)).has_audio


# ----------------------------------------------------------------- end-to-end on a synthetic video
@pytest.fixture(scope="module")
def synth_video(tmp_path_factory):
    d = tmp_path_factory.mktemp("hl")
    wav = d / "a.wav"
    pcm = (synth_audio() * 32767).astype(np.int16)
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    out = d / "match.mp4"
    r = subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=25:duration=30",
                        "-i", str(wav), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out)], capture_output=True)
    if r.returncode != 0:
        pytest.skip("cannot synthesise test video")
    return out


def test_video_signals(synth_video):
    v = extract_video_signals(ffmpeg_exe(), synth_video, 4.0)
    assert 29 <= v.duration <= 31 and v.luma.size == v.sharp.size == v.local.size
    assert v.local.mean() > 0 and v.sharp.mean() > 0


def test_analyze_file_ranks_the_rally_first(synth_video):
    cands = analyze_file(synth_video)
    assert cands
    best = max(cands, key=lambda c: c.s_rules)
    assert best.rally_start is not None and 7.0 <= best.rally_start <= 9.0
    assert best.start <= 8.0 and best.end >= 15.5 and best.hits >= 10
    assert 0 <= best.s_rules <= 100 and best.confidence >= 0.8
    # nothing overlaps heavily
    for i, a in enumerate(cands):
        for b in cands[i + 1:]:
            assert detect.iou((a.start, a.end), (b.start, b.end)) <= 0.3


def test_analyze_asset_persists_ranked_candidates(session, synth_video, tmp_path):
    store = LocalStorage(tmp_path / "s")
    store.put_file("originals/m.mp4", synth_video)
    a = SourceAsset(drive_file_id="1", revision="1", name="m.mp4", kind="video", status="ready", category="Match Footage",
                    storage_key="originals/m.mp4", rights_status="unknown")
    session.add(a)
    session.commit()
    rows = analyze_asset(session, None, store, a.id)
    session.commit()
    assert rows[0].rank == 1 and rows[0].score >= rows[-1].score
    assert all(r.status == "needs_review" for r in rows)            # rights not cleared -> human review, never auto
    a.rights_status = "cleared"
    session.commit()
    rows = analyze_asset(session, None, store, a.id)                 # re-analysis replaces, not duplicates
    session.commit()
    assert session.query(Candidate).count() == len(rows)
