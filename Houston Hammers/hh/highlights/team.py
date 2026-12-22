"""Which team is on screen?  Colour-based jersey recognition (no AI).

Jersey colours for our team and for opponents are configured in config/brand.yaml
(`jerseys`). For each candidate we sample frames, isolate *moving/foreground*
pixels with background subtraction (a median frame removes the static court,
walls and banners; this assumes a mostly fixed camera - broadcast cameras that
pan constantly need a different approach), assign each foreground pixel to the
nearest configured jersey colour, and report:

  team_share    : our jersey pixels / (ours + opponent jersey pixels)
  team_visible  : fraction of sampled frames where our jersey is clearly present

Limits: similar colours (navy shirts vs. black shorts/officials; light-blue shirts
vs. a blue court) need tuned tolerances; always confirm against real footage with
`python -m hh team-check`. Numbers/logos/OCR are not used."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass

import numpy as np

W, H = 320, 180


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def sample_frames(exe: str, path, start: float, end: float, n: int = 12) -> np.ndarray:
    """n RGB frames (n, H, W, 3) evenly spaced in [start, end]."""
    frames = []
    for i in range(n):
        t = start + (end - start) * (i + 0.5) / n
        r = subprocess.run([exe, "-v", "error", "-ss", f"{t:.2f}", "-i", str(path), "-frames:v", "1", "-vf", f"scale={W}:{H}",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
        if r.returncode == 0 and len(r.stdout) == W * H * 3:
            frames.append(np.frombuffer(r.stdout, dtype=np.uint8).reshape(H, W, 3))
    return np.asarray(frames)


def foreground(frames: np.ndarray, thresh: int = 38) -> np.ndarray:
    """Boolean mask (n, H, W) of pixels that differ from the median background."""
    if len(frames) < 3:
        return np.ones(frames.shape[:3], dtype=bool)
    bg = np.median(frames, axis=0)
    return np.abs(frames.astype(np.int16) - bg.astype(np.int16)).max(axis=3) > thresh


@dataclass
class TeamStats:
    team_share: float | None     # None when no jersey pixels at all
    team_visible: float          # 0..1
    ours_px: int
    opp_px: int


def classify(frames: np.ndarray, ours: list[str], opp: list[str], tol: float = 60.0, min_px: int = 60) -> TeamStats:
    if len(frames) == 0 or not ours:
        return TeamStats(None, 0.0, 0, 0)
    mask = foreground(frames)
    refs = [hex_to_rgb(c) for c in ours] + [hex_to_rgb(c) for c in opp]
    owner = np.array([1] * len(ours) + [0] * len(opp))
    R = np.asarray(refs, dtype=np.float32)
    ours_total = opp_total = vis = 0
    for f, m in zip(frames, mask):
        px = f[m].astype(np.float32)
        if px.size == 0:
            continue
        d = np.linalg.norm(px[:, None, :] - R[None, :, :], axis=2)
        nearest = d.argmin(axis=1)
        ok = d.min(axis=1) <= tol
        o = int(((owner[nearest] == 1) & ok).sum())
        p = int(((owner[nearest] == 0) & ok).sum())
        ours_total += o
        opp_total += p
        vis += o >= min_px
    tot = ours_total + opp_total
    return TeamStats(round(ours_total / tot, 3) if tot else None, round(vis / len(frames), 3), ours_total, opp_total)


def dominant_colors(frames: np.ndarray, k: int = 8, seed: int = 0) -> list[tuple[str, float]]:
    """Cluster foreground colours (helps choose jersey colours for config)."""
    mask = foreground(frames)
    px = frames[mask].astype(np.float32)
    if len(px) > 60000:
        px = px[np.random.default_rng(seed).choice(len(px), 60000, replace=False)]
    rng = np.random.default_rng(seed)
    centers = px[rng.choice(len(px), k, replace=False)]
    for _ in range(25):
        lab = np.linalg.norm(px[:, None] - centers[None], axis=2).argmin(axis=1)
        for j in range(k):
            if (lab == j).any():
                centers[j] = px[lab == j].mean(axis=0)
    share = np.bincount(lab, minlength=k) / len(px)
    out = [("#%02x%02x%02x" % tuple(int(v) for v in c), round(float(s), 3)) for c, s in zip(centers, share)]
    return sorted(out, key=lambda x: -x[1])
