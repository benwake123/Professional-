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

log = logging.getLogger(__name__)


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
    if reasons and any(r.startswith(("footage rights", "low confidence", "unusable", "no audio")) or r == "clip too short to analyse" for r in reasons):
        return "needs_review", reasons
    if c.s_rules >= cfg.auto_threshold:
        return "auto_draft", reasons
    if c.s_rules >= cfg.shortlist_threshold:
        return "shortlist", reasons
    return "skipped", reasons


def analyze_file(path: Path, exe: str | None = None) -> list[Scored]:
    exe = exe or ffmpeg_exe()
    v = extract_video_signals(exe, path, get_tuning().highlights.analysis_fps)
    a = extract_audio_signals(exe, path)
    return candidates_from_signals(v, a)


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
    audit(s, "system", "asset_analyzed", subject=str(asset_id), detail={"candidates": len(rows)})
    if cfg.auto_draft and rights_ok:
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
