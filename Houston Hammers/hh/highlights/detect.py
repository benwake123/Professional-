"""Candidate generation: rallies from paddle-hit transients, snapped to scene
boundaries, with pre/post-roll, overlap suppression and diversity selection."""
from __future__ import annotations

import numpy as np

from hh.config import HighlightTuning
from hh.highlights.features import AudioSignals, VideoSignals


def find_rallies(hits: np.ndarray, max_gap: float, min_hits: int) -> list[tuple[float, float, int]]:
    """Group hits separated by <= max_gap seconds. Returns (start, end, n_hits)."""
    out: list[tuple[float, float, int]] = []
    if hits.size == 0:
        return out
    s = prev = float(hits[0])
    n = 1
    for h in hits[1:]:
        h = float(h)
        if h - prev <= max_gap:
            n += 1
        else:
            if n >= min_hits:
                out.append((s, prev, n))
            s, n = h, 1
        prev = h
    if n >= min_hits:
        out.append((s, prev, n))
    return out


def scene_bounds(cuts: list[float], duration: float) -> list[tuple[float, float]]:
    pts = [0.0, *sorted(cuts), duration]
    return [(a, b) for a, b in zip(pts, pts[1:]) if b - a > 0.5]


def _scene_of(t: float, scenes: list[tuple[float, float]]) -> tuple[float, float]:
    for a, b in scenes:
        if a <= t <= b:
            return a, b
    return scenes[-1] if scenes else (0.0, t + 1)


def window_for_rally(rally: tuple[float, float, int], hits: np.ndarray, scenes: list[tuple[float, float]],
                     cfg: HighlightTuning, duration: float) -> tuple[float, float]:
    rs, re_, _ = rally
    sa, sb = _scene_of((rs + re_) / 2, scenes)   # never cut across a scene boundary
    start, end = max(sa, rs - cfg.pre_roll), min(sb, re_ + cfg.post_roll, duration)
    if end - start > cfg.max_clip:               # trim to the densest max_clip window of hits
        inside = hits[(hits >= rs) & (hits <= re_)]
        best, best_n = start, -1
        for t0 in np.arange(max(start, rs - cfg.pre_roll), max(start, re_ - cfg.max_clip + cfg.post_roll) + 0.01, 0.5):
            n = int(((inside >= t0) & (inside <= t0 + cfg.max_clip - cfg.post_roll)).sum())
            if n > best_n:
                best, best_n = float(t0), n
        start, end = best, min(best + cfg.max_clip, sb, duration)
    if end - start < cfg.min_clip:               # pad short clips (within the scene)
        need = cfg.min_clip - (end - start)
        start = max(sa, start - need / 2)
        end = min(sb, duration, end + need / 2)
    return round(start, 2), round(end, 2)


def fallback_windows(v: VideoSignals, a: AudioSignals, cfg: HighlightTuning, n: int = 8) -> list[tuple[float, float]]:
    """When no hit pattern exists (no audio, other sport): windows of sustained
    local motion + loudness."""
    win = int(15 * v.fps)
    if v.local.size < win:
        return []
    act = np.convolve(v.local, np.ones(win) / win, mode="valid")
    if a.has_audio and a.rms_db.size:
        per_s = np.interp(np.arange(act.size) / v.fps, np.arange(a.rms_db.size) * a.hop, a.rms_db)
        z = (per_s - per_s.mean()) / (per_s.std() + 1e-6)
        act = act / (act.std() + 1e-6) + 0.5 * z
    order = np.argsort(-act)
    chosen: list[float] = []
    for i in order:
        t = i / v.fps
        if all(abs(t - c) >= 15 for c in chosen):
            chosen.append(float(t))
        if len(chosen) >= n:
            break
    return [(round(t, 2), round(min(t + 15, v.duration), 2)) for t in sorted(chosen)]


def iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def suppress_overlaps(items: list, key_score, key_win, max_iou: float) -> list:
    """Greedy non-maximum suppression: keep the best-scoring of overlapping windows."""
    kept: list = []
    for it in sorted(items, key=key_score, reverse=True):
        if all(iou(key_win(it), key_win(k)) <= max_iou for k in kept):
            kept.append(it)
    return kept


def select_diverse(ranked: list, k: int, min_gap: float, key_win) -> list:
    """Top-k by rank, skipping clips that start within min_gap seconds of a chosen one."""
    out: list = []
    for it in ranked:
        if all(abs(key_win(it)[0] - key_win(o)[0]) >= min_gap for o in out):
            out.append(it)
        if len(out) >= k:
            break
    return out
