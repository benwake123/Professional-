"""Rule-based scoring. Every feature is normalised to 0-100 with a calibration
profile (lo/hi per raw metric, ideally fitted on the team's own reference
footage with `python -m hh calibrate`).

  S_rules = 0.20 A + 0.20 M + 0.20 Q + 0.30 R + 0.10 C
  Q       = 0.30 sharpness + 0.25 stability + 0.20 exposure + 0.15 framing + 0.10 audio clarity

Weights are proposed starting values, NOT trained coefficients."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from hh.config import PROJECT_ROOT
from hh.highlights.features import AudioSignals, VideoSignals

CALIBRATION_FILE = PROJECT_ROOT / "config" / "calibration.json"
WEIGHTS = dict(A=0.20, M=0.20, Q=0.20, R=0.30, C=0.10)
Q_WEIGHTS = dict(sharpness=0.30, stability=0.25, exposure=0.20, framing=0.15, audio=0.10)

# metric -> (lo, hi): raw values at/below lo map to 0, at/above hi map to 100
DEFAULT_PROFILE: dict[str, tuple[float, float]] = {
    "loud_rise_db": (0.0, 18.0),
    "local_motion": (0.8, 10.0),
    "sharpness": (15.0, 300.0),
    "shake_px": (0.0, 3.0),          # inverted: less shake is better
    "hit_count": (3.0, 20.0),
    "rally_seconds": (3.0, 20.0),
    "hit_rate": (0.6, 2.5),
    "cheer_rise_db": (0.0, 9.0),
    "dyn_range_db": (6.0, 30.0),
}


@dataclass
class Calibration:
    profile: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_PROFILE))

    def norm(self, metric: str, value: float, invert: bool = False) -> float:
        lo, hi = self.profile.get(metric, DEFAULT_PROFILE[metric])
        s = 100.0 * (value - lo) / (hi - lo) if hi > lo else 0.0
        s = float(np.clip(s, 0.0, 100.0))
        return 100.0 - s if invert else s

    @classmethod
    def load(cls, path: Path | None = None) -> "Calibration":
        path = path or CALIBRATION_FILE
        cal = cls()
        if path.exists():
            cal.profile.update({k: tuple(v) for k, v in json.loads(path.read_text()).items() if k in DEFAULT_PROFILE})
        return cal

    def save(self, path: Path | None = None) -> None:
        (path or CALIBRATION_FILE).write_text(json.dumps({k: list(v) for k, v in self.profile.items()}, indent=2))


@dataclass
class Scored:
    start: float
    end: float
    rally_start: float | None
    rally_end: float | None
    hits: int
    A: float
    M: float
    Q: float
    R: float
    C: float
    s_rules: float
    confidence: float
    raw: dict
    q_parts: dict
    flags: list[str]

    def as_features(self) -> dict:
        return {"A": self.A, "M": self.M, "Q": self.Q, "R": self.R, "C": self.C, "hits": self.hits, "raw": self.raw,
                "q_parts": self.q_parts, "confidence": self.confidence}


def s_rules(A: float, M: float, Q: float, R: float, C: float) -> float:
    w = WEIGHTS
    return round(w["A"] * A + w["M"] * M + w["Q"] * Q + w["R"] * R + w["C"] * C, 2)


def quality(parts: dict[str, float]) -> float:
    return round(sum(Q_WEIGHTS[k] * parts[k] for k in Q_WEIGHTS), 2)


def _sl(arr: np.ndarray, t0: float, t1: float, rate: float) -> np.ndarray:
    a, b = int(max(0, t0) * rate), int(max(t0, t1) * rate) + 1
    return arr[a:b]


def score_window(v: VideoSignals, a: AudioSignals, start: float, end: float, rally: tuple[float, float, int] | None,
                 cal: Calibration, baseline_db: float, dyn_range_db: float) -> Scored:
    flags: list[str] = []
    vr = v.fps
    # ---- A: audio excitement (loudness rise over the match baseline + hit density)
    if a.has_audio:
        seg = _sl(a.rms_db, start, end, 1 / a.hop)
        rise = float(np.percentile(seg, 90) - baseline_db) if seg.size else 0.0
        A = cal.norm("loud_rise_db", rise)
    else:
        rise, A = 0.0, 0.0
        flags.append("no audio")
    # ---- M: meaningful (local) player motion, not camera shake
    local = _sl(v.local, start, end, vr)
    lm = float(np.mean(local)) if local.size else 0.0
    M = cal.norm("local_motion", lm)
    # ---- Q: technical quality
    sharp = float(np.median(_sl(v.sharp, start, end, vr))) if local.size else 0.0
    shake = float(np.std(_sl(v.shift, start, end, vr))) if local.size else 0.0
    luma = _sl(v.luma, start, end, vr)
    dark, bright = _sl(v.dark_frac, start, end, vr), _sl(v.bright_frac, start, end, vr)
    exposure = 100.0 * float(np.clip(1.0 - (np.mean(dark) + np.mean(bright)) * 2.0, 0, 1)) if luma.size else 0.0
    if luma.size and not (50 <= float(np.mean(luma)) <= 200):
        exposure *= 0.6
    cx, cy = _sl(v.cx, start, end, vr), _sl(v.cy, start, end, vr)
    active = _sl(v.local, start, end, vr) > 0.5
    framing = 100.0 * float(np.mean((cx[active] > 0.12) & (cx[active] < 0.88) & (cy[active] > 0.08) & (cy[active] < 0.92))) if active.any() else 50.0
    audio_clarity = 50.0
    if a.has_audio:
        audio_clarity = cal.norm("dyn_range_db", dyn_range_db) * (1.0 - min(1.0, a.clip_frac * 50))
    q_parts = dict(sharpness=cal.norm("sharpness", sharp), stability=cal.norm("shake_px", shake, invert=True),
                   exposure=exposure, framing=framing, audio=audio_clarity)
    Q = quality(q_parts)
    # ---- R: rally / action quality
    hits = 0
    rs = re_ = None
    if rally:
        rs, re_, hits = rally
        dur = re_ - rs
        rate = hits / max(dur, 0.5)
        R = 0.40 * cal.norm("hit_count", hits) + 0.35 * cal.norm("rally_seconds", dur) + 0.25 * cal.norm("hit_rate", rate)
    else:
        R = 0.5 * M + 0.5 * A  # fallback when no hit pattern was found
        flags.append("no rally detected")
    # ---- C: celebration / reaction right after the action
    C = 0.0
    if rally and a.has_audio:
        after = _sl(a.rms_db, re_ + 0.3, re_ + 3.5, 1 / a.hop)
        during = _sl(a.rms_db, rs, re_, 1 / a.hop)
        if after.size and during.size:
            cheer = float(np.percentile(after, 90) - np.median(during))
            lm_after = _sl(v.local, re_ + 0.3, re_ + 3.5, vr)
            burst = float(np.mean(lm_after)) if lm_after.size else 0.0
            C = 0.6 * cal.norm("cheer_rise_db", cheer) + 0.4 * cal.norm("local_motion", burst)
    # ---- confidence & review flags
    conf = 0.35 + (0.25 if a.has_audio else 0) + (0.25 if rally and hits >= 4 else 0) + (0.15 if local.size >= 8 else 0)
    if framing < 20:
        flags.append("unusable framing")
    if local.size < 4:
        flags.append("clip too short to analyse")
    return Scored(start, end, rs, re_, hits, round(A, 1), round(M, 1), round(Q, 1), round(R, 1), round(C, 1),
                  s_rules(A, M, Q, R, C), round(conf, 2),
                  {"loud_rise_db": round(rise, 2), "local_motion": round(lm, 3), "sharpness": round(sharp, 1), "shake_px": round(shake, 3),
                   "rally_seconds": round((re_ - rs), 2) if rally else 0.0, "hit_count": hits,
                   "hit_rate": round(hits / max((re_ - rs), 0.5), 2) if rally else 0.0, "dyn_range_db": round(dyn_range_db, 1)},
                  {k: round(x, 1) for k, x in q_parts.items()}, flags)
