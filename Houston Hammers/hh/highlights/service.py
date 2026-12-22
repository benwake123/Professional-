"""Analyse a source video: signals -> candidates -> scores -> stored, ranked rows."""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import numpy as np
from sqlalchemy import delete
from sqlalchemy.orm import Session

from hh import jobs
from hh.audit import audit
from hh.config import Settings, get_settings, get_tuning
from hh.highlights import detect
from hh.highlights.features import AudioSignals, VideoSignals, extract_audio_signals, extract_video_signals
from hh.highlights.scoring import Calibration, Scored, score_window
from hh.models import Candidate, SourceAsset
from hh.render.video import ffmpeg_exe
from hh.storage import Storage, get_storage
from hh.util import utcnow

log = logging.getLogger(__name__)
HARD_REASONS = ("footage rights", "low confidence", "low AI confidence", "unusable", "no audio", "our team not")


def candidates_from_signals(v: VideoSignals, a: AudioSignals, cal: Calibration | None = None) -> list[Scored]:
    cfg = get_tuning().highlights
    cal = cal or Calibration.load()
    scenes = detect.scene_bounds(v.cuts, v.duration)
    baseline = float(np.median(a.rms_db)) if a.has_audio and a.rms_db.size else 0.0
    dyn = float(np.percentile(a.rms_db, 90) - np.percentile(a.rms_db, 10)) if a.has_audio and a.rms_db.size else 0.0
    rallies = detect.find_rallies(a.hits, cfg.rally_max_gap, cfg.rally_min_hits) if a.has_audio else []
    windows: list[tuple[float, float, tuple[float, float, int] | None]] = []
    for r in rallies:
        s, e = detect.window_for_rally(r, a.hits, scenes, cfg, v.duration)
        windows.append((s, e, r))
    if len(windows) < 3:   # not enough hit-based evidence: add motion/audio windows
        for s, e in detect.fallback_windows(v, a, cfg):
            if all(detect.iou((s, e), (w[0], w[1])) < 0.2 for w in windows):
                windows.append((s, e, None))
    scored = [score_window(v, a, s, e, r, cal, baseline, dyn) for s, e, r in windows if e - s >= 1.0]
    kept = detect.suppress_overlaps(scored, lambda x: x.s_rules, lambda x: (x.start, x.end), cfg.overlap_iou)
    return kept[: cfg.max_candidates]


def classify_candidate(c: Scored, rights_ok: bool) -> tuple[str, list[str]]:
    cfg = get_tuning().highlights
    reasons = list(c.flags)
    if not rights_ok:
        reasons.append("footage rights not cleared")
    if c.confidence < cfg.min_confidence:
        reasons.append(f"low confidence ({c.confidence})")
    if reasons and any(r.startswith(HARD_REASONS) or r == "clip too short to analyse" for r in reasons):
        return "needs_review", reasons
    if c.s_rules >= cfg.auto_threshold:
        return "auto_draft", reasons
    if c.s_rules >= cfg.shortlist_threshold:
        return "shortlist", reasons
    return "skipped", reasons


def apply_team_filter(scored: list[Scored], path: Path, exe: str, jerseys=None) -> None:
    """Annotate candidates with which team is on screen; flag clips where OUR team is not clearly visible."""
    from hh.highlights import team
    from hh.render.brand import load_brand

    j = jerseys or load_brand().jerseys
    if not j.ours:
        return                     # not configured: no team filtering
    for sc in scored:
        frames = team.sample_frames(exe, path, sc.start, sc.end, 10)
        st = team.classify(frames, j.ours, j.opponent, j.tolerance)
        sc.raw["team_share"], sc.raw["team_visible"] = st.team_share, st.team_visible
        if st.team_visible < j.min_visible:
            sc.flags.append(f"our team not clearly visible ({st.team_visible:.0%} of frames)")


def analyze_file(path: Path, exe: str | None = None, with_team: bool = True) -> list[Scored]:
    exe = exe or ffmpeg_exe()
    v = extract_video_signals(exe, path, get_tuning().highlights.analysis_fps)
    a = extract_audio_signals(exe, path)
    scored = candidates_from_signals(v, a)
    if with_team:
        apply_team_filter(scored, path, exe)
    return scored


def analyze_asset(s: Session, st: Settings, storage: Storage, asset_id: int) -> list[Candidate]:
    a = s.get(SourceAsset, asset_id)
    if not a or a.kind != "video" or not a.storage_key:
        raise ValueError("asset must be a stored video")
    cfg = get_tuning().highlights
    with tempfile.TemporaryDirectory() as td:
        local = storage.fetch(a.storage_key, Path(td) / f"src{Path(a.storage_key).suffix}")
        scored = analyze_file(local)
    s.execute(delete(Candidate).where(Candidate.asset_id == asset_id, Candidate.status.in_(("new", "auto_draft", "shortlist", "skipped", "needs_review"))))
    rights_ok = a.rights_status == "cleared"
    rows: list[Candidate] = []
    for sc in scored:
        status, reasons = classify_candidate(sc, rights_ok)
        rows.append(Candidate(asset_id=asset_id, start=sc.start, end=sc.end, s_rules=sc.s_rules, score=sc.s_rules,
                              confidence=sc.confidence, status=status, reasons=reasons, features=sc.as_features()))
    rows.sort(key=lambda r: r.score, reverse=True)
    for i, r in enumerate(rows, 1):
        r.rank = i
        s.add(r)
    s.flush()
    # only the top-k *diverse* clips may be auto-drafted; the rest stay on the shortlist
    chosen = {id(c) for c in detect.select_diverse([r for r in rows if r.status == "auto_draft"], cfg.top_k, cfg.min_gap_seconds,
                                                    lambda r: (r.start, r.end))}
    for r in rows:
        if r.status == "auto_draft" and id(r) not in chosen:
            r.status = "shortlist"
    from hh.learning import apply_active_model

    apply_active_model(s, rows)
    audit(s, "system", "asset_analyzed", subject=str(asset_id), detail={"candidates": len(rows)})
    if cfg.ai_eval and rights_ok and st is not None and st.ai_provider.lower() != "none" and not st.missing("ai"):
        jobs.enqueue(s, "ai_evaluate_asset", {"asset_id": asset_id}, dedupe_key=f"ai_eval:{asset_id}:{int(utcnow().timestamp())}")
    if cfg.auto_draft and rights_ok and not (cfg.ai_eval and st is not None and st.ai_provider.lower() != "none" and not st.missing("ai")):
        for r in rows:
            if r.status == "auto_draft":
                jobs.enqueue(s, "make_reel", {"asset_id": asset_id, "start": r.start, "end": r.end, "template": "match_highlight",
                                              "candidate_id": r.id, "game": None}, dedupe_key=f"auto_reel:{r.id}")
    return rows


@jobs.register("analyze_asset")
def _job(payload: dict) -> None:
    from hh import db

    st = get_settings()
    with db.session_scope() as s:
        analyze_asset(s, st, get_storage(st), payload["asset_id"])


@jobs.register("ai_evaluate_asset")
def _ai_job(payload: dict) -> None:
    from hh import db
    from hh.highlights.ai_eval import evaluate_asset

    st = get_settings()
    with db.session_scope() as s:
        evaluate_asset(s, st, get_storage(st), payload["asset_id"])
        enqueue_auto_drafts(s, payload["asset_id"])


def enqueue_auto_drafts(s: Session, asset_id: int) -> int:
    """Opt-in: render Reels for the final auto_draft candidates (after any AI re-scoring)."""
    from sqlalchemy import select

    cfg = get_tuning().highlights
    a = s.get(SourceAsset, asset_id)
    if not (cfg.auto_draft and a and a.rights_status == "cleared"):
        return 0
    n = 0
    for r in s.scalars(select(Candidate).where(Candidate.asset_id == asset_id, Candidate.status == "auto_draft")):
        if jobs.enqueue(s, "make_reel", {"asset_id": asset_id, "start": r.start, "end": r.end, "template": "match_highlight",
                                         "candidate_id": r.id, "score": r.score}, dedupe_key=f"auto_reel:{r.id}"):
            n += 1
    return n
