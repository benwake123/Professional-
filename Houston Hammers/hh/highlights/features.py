"""Low-level signal extraction with FFmpeg + NumPy (no AI).

Video is decoded to tiny grayscale frames at a low analysis rate and processed
as a stream, so a 60-minute match does not need to fit in memory. Audio is
decoded to 16 kHz mono PCM and analysed with a chunked STFT.

Notes on proxies (documented limitations): paddle hits and rally length are
imperfect proxies for quality; crowd noise can be unrelated to play; global
camera motion is separated from local (player) motion with a median-cell model
and phase correlation."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field

import numpy as np

W, H = 160, 90
GRID = 4


@dataclass
class VideoSignals:
    fps: float
    duration: float
    luma: np.ndarray            # mean luminance 0..255 per sample
    sharp: np.ndarray           # variance of Laplacian per sample
    shift: np.ndarray           # global translation magnitude (px) vs previous sample
    local: np.ndarray           # local (player) motion
    glob: np.ndarray            # global motion (median cell difference)
    cx: np.ndarray              # activity centroid x in 0..1
    cy: np.ndarray
    dark_frac: np.ndarray       # fraction of pixels < 20
    bright_frac: np.ndarray     # fraction of pixels > 235
    cuts: list[float] = field(default_factory=list)  # scene-cut times in seconds


@dataclass
class AudioSignals:
    has_audio: bool
    hop: float                  # seconds per feature frame
    duration: float
    rms_db: np.ndarray
    onset: np.ndarray
    hits: np.ndarray            # times (s) of detected paddle-hit-like transients
    clip_frac: float = 0.0


def _lap_var(f: np.ndarray) -> float:
    lap = 4 * f[1:-1, 1:-1] - f[:-2, 1:-1] - f[2:, 1:-1] - f[1:-1, :-2] - f[1:-1, 2:]
    return float(lap.var())


def _phase_shift(a: np.ndarray, b: np.ndarray) -> float:
    fa, fb = np.fft.rfft2(a), np.fft.rfft2(b)
    cross = fa * np.conj(fb)
    cross /= np.abs(cross) + 1e-9
    r = np.fft.irfft2(cross, s=a.shape)
    dy, dx = np.unravel_index(int(np.argmax(r)), r.shape)
    dy = dy - a.shape[0] if dy > a.shape[0] // 2 else dy
    dx = dx - a.shape[1] if dx > a.shape[1] // 2 else dx
    return float(np.hypot(dy, dx))


def extract_video_signals(exe: str, path, fps: float = 4.0, cut_threshold: float = 0.45) -> VideoSignals:
    cmd = [exe, "-v", "error", "-i", str(path), "-an", "-vf", f"fps={fps},scale={W}:{H},format=gray", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    fsz = W * H
    cols: dict[str, list] = {k: [] for k in ("luma", "sharp", "shift", "local", "glob", "cx", "cy", "dark", "bright")}
    cuts: list[float] = []
    prev = None
    prev_hist = None
    n = 0
    xs, ys = np.meshgrid(np.arange(W) / W, np.arange(H) / H)
    ch, cw = H // GRID, W // GRID
    while True:
        buf = proc.stdout.read(fsz)
        if len(buf) < fsz:
            break
        f = np.frombuffer(buf, dtype=np.uint8).reshape(H, W).astype(np.float32)
        hist = np.histogram(f, bins=32, range=(0, 255))[0] / fsz
        is_cut = prev is not None and 0.5 * np.abs(hist - prev_hist).sum() > cut_threshold
        if is_cut:
            cuts.append(n / fps)
        cols["luma"].append(float(f.mean()))
        cols["sharp"].append(_lap_var(f))
        cols["dark"].append(float((f < 20).mean()))
        cols["bright"].append(float((f > 235).mean()))
        if prev is None or is_cut:
            cols["shift"].append(0.0), cols["local"].append(0.0), cols["glob"].append(0.0)
            cols["cx"].append(0.5), cols["cy"].append(0.5)
        else:
            diff = np.abs(f - prev)
            cells = diff[: ch * GRID, : cw * GRID].reshape(GRID, ch, GRID, cw).mean(axis=(1, 3)).ravel()
            med = float(np.median(cells))
            cols["glob"].append(med)
            cols["local"].append(float(np.maximum(cells - med, 0).mean()))
            cols["shift"].append(_phase_shift(f, prev))
            w = np.maximum(diff - np.median(diff), 0)
            tot = float(w.sum())
            cols["cx"].append(float((w * xs).sum() / tot) if tot > 1e-6 else 0.5)
            cols["cy"].append(float((w * ys).sum() / tot) if tot > 1e-6 else 0.5)
        prev, prev_hist = f, hist
        n += 1
    proc.stdout.close()
    proc.wait()
    if n < 2:
        raise ValueError("could not decode video frames (corrupt or unsupported file)")
    a = {k: np.asarray(v, dtype=np.float32) for k, v in cols.items()}
    return VideoSignals(fps=fps, duration=n / fps, luma=a["luma"], sharp=a["sharp"], shift=a["shift"], local=a["local"],
                        glob=a["glob"], cx=a["cx"], cy=a["cy"], dark_frac=a["dark"], bright_frac=a["bright"], cuts=cuts)


# --------------------------------------------------------------------- audio
SR = 16000
FRAME, HOP = 512, 256


def analyze_pcm(x: np.ndarray, sr: int = SR) -> AudioSignals:
    """Features from mono float samples in [-1, 1]."""
    hop_s = HOP / sr
    if x.size < FRAME * 4:
        return AudioSignals(False, hop_s, x.size / sr, np.zeros(0), np.zeros(0), np.zeros(0))
    win = np.hanning(FRAME).astype(np.float32)
    freqs = np.fft.rfftfreq(FRAME, 1 / sr)
    band = (freqs >= 1500) & (freqs <= 6000)
    n_frames = 1 + (x.size - FRAME) // HOP
    rms = np.empty(n_frames, dtype=np.float32)
    bandE = np.empty(n_frames, dtype=np.float32)
    step = 20000
    for s0 in range(0, n_frames, step):
        s1 = min(n_frames, s0 + step)
        idx = (np.arange(s0, s1)[:, None] * HOP) + np.arange(FRAME)[None, :]
        fr = x[idx]
        rms[s0:s1] = np.sqrt((fr ** 2).mean(axis=1) + 1e-12)
        spec = np.abs(np.fft.rfft(fr * win, axis=1)) ** 2
        bandE[s0:s1] = spec[:, band].sum(axis=1)
    rms_db = 20 * np.log10(rms + 1e-9)
    logb = np.log10(bandE + 1e-9)
    onset = np.maximum(np.diff(logb, prepend=logb[0]), 0)
    # Adaptive hit threshold: median + k * MAD of onset strength
    med = np.median(onset)
    mad = np.median(np.abs(onset - med)) + 1e-6
    thr = max(med + 8 * mad, 0.6)
    hits = pick_peaks(onset, thr, int(0.15 / hop_s)) * hop_s
    clip = float((np.abs(x) > 0.98).mean())
    return AudioSignals(True, hop_s, x.size / sr, rms_db, onset, hits, clip)


def pick_peaks(v: np.ndarray, threshold: float, min_dist: int) -> np.ndarray:
    """Local maxima above `threshold`, at least `min_dist` samples apart (higher wins)."""
    cand = np.where((v[1:-1] >= v[:-2]) & (v[1:-1] > v[2:]) & (v[1:-1] >= threshold))[0] + 1
    keep: list[int] = []
    for i in cand[np.argsort(-v[cand])] if cand.size else []:
        if all(abs(i - j) >= min_dist for j in keep):
            keep.append(int(i))
    return np.asarray(sorted(keep), dtype=np.int64)


def extract_audio_signals(exe: str, path) -> AudioSignals:
    r = subprocess.run([exe, "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                       capture_output=True)
    if r.returncode != 0 or len(r.stdout) < 4:
        return AudioSignals(False, HOP / SR, 0.0, np.zeros(0), np.zeros(0), np.zeros(0))
    x = np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return analyze_pcm(x)
