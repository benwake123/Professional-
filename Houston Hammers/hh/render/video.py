"""Reel rendering with FFmpeg: trim, reframe to 9:16, brand overlay, loudness
normalisation, Instagram-friendly H.264/AAC output."""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from hh.config import RenderTuning, get_tuning


class RenderError(RuntimeError):
    pass


def ffmpeg_exe(t: RenderTuning | None = None) -> str:
    t = t or get_tuning().render
    if t.ffmpeg_path:
        return t.ffmpeg_path
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:  # noqa: BLE001
        raise RenderError("FFmpeg not found: install ffmpeg or `pip install imageio-ffmpeg`") from e


@dataclass
class VideoInfo:
    width: int
    height: int
    duration: float
    has_audio: bool


_DUR = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_VID = re.compile(r"Stream #\S+.*?Video:.*?,\s*(\d{2,5})x(\d{2,5})")


def probe(path: Path, exe: str | None = None) -> VideoInfo:
    """Read basic stream info by parsing `ffmpeg -i` (works without ffprobe)."""
    exe = exe or ffmpeg_exe()
    r = subprocess.run([exe, "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    text = r.stderr
    dur, vid = _DUR.search(text), _VID.search(text)
    if not dur or not vid:
        raise RenderError(f"cannot read video {path.name}: unsupported or corrupt")
    h, m, s = dur.groups()
    return VideoInfo(int(vid.group(1)), int(vid.group(2)), int(h) * 3600 + int(m) * 60 + float(s), " Audio:" in text)


def plan_clip(info: VideoInfo, start: float, end: float, t: RenderTuning | None = None) -> tuple[float, float, list[str]]:
    """Apply pre/post-roll, clamp to the file, enforce duration limits. Returns (start, duration, warnings)."""
    t = t or get_tuning().render
    warnings: list[str] = []
    if end <= start:
        raise RenderError("end must be after start")
    s0 = max(0.0, start - t.pre_roll)
    e0 = min(info.duration, end + t.post_roll)
    if e0 - s0 < 1:
        raise RenderError("clip is shorter than 1 second after clamping")
    if e0 - s0 > t.hard_max_seconds:
        raise RenderError(f"clip is {e0 - s0:.0f}s; maximum is {t.hard_max_seconds:.0f}s")
    dur = e0 - s0
    if not (t.target_min_seconds <= dur <= t.target_max_seconds):
        warnings.append(f"duration {dur:.1f}s is outside the {t.target_min_seconds:.0f}-{t.target_max_seconds:.0f}s target")
    return s0, dur, warnings


def build_filter(info: VideoInfo, fit: str, focus_x: float, t: RenderTuning, duration: float) -> str:
    W, H = t.reel_width, t.reel_height
    focus_x = min(1.0, max(0.0, focus_x))
    landscape = info.width / info.height > W / H
    if fit == "letterbox" and landscape:
        base = (f"[0:v]split[a][b];[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},boxblur=25:2[bg];"
                f"[b]scale={W}:-2[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1,fps={t.fps}[base]")
    elif landscape:  # crop a 9:16 window; focus_x slides it left (0) to right (1)
        base = (f"[0:v]crop='ih*{W}/{H}':ih:'(iw-ih*{W}/{H})*{focus_x:.3f}':0,scale={W}:{H},setsar=1,fps={t.fps}[base]")
    else:            # already portrait / square-ish: fill the frame
        base = f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1,fps={t.fps}[base]"
    fade_out = max(0.0, duration - 0.35)
    return (f"{base};[base][1:v]overlay=0:0,fade=t=in:st=0:d=0.3,fade=t=out:st={fade_out:.2f}:d=0.35,format=yuv420p[v]")


def build_command(exe: str, src: Path, overlay: Path, out: Path, info: VideoInfo, start: float, duration: float,
                  fit: str = "crop", focus_x: float = 0.5, t: RenderTuning | None = None) -> list[str]:
    t = t or get_tuning().render
    cmd = [exe, "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{duration:.3f}",
           "-loop", "1", "-i", str(overlay), "-filter_complex", build_filter(info, fit, focus_x, t, duration), "-map", "[v]"]
    if info.has_audio:
        cmd += ["-map", "0:a:0", "-af", f"loudnorm=I=-16:TP=-1.5:LRA=11,afade=t=in:st=0:d=0.2,afade=t=out:st={max(0.0, duration - 0.35):.2f}:d=0.35",
                "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2"]
    else:
        cmd += ["-an"]
    cmd += ["-t", f"{duration:.3f}", "-c:v", "libx264", "-preset", "medium", "-crf", str(t.crf), "-profile:v", "high",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-shortest", str(out)]
    return cmd


def render_reel(src: Path, overlay: Path, out: Path, start: float, end: float, *, fit: str = "crop",
                focus_x: float = 0.5) -> tuple[Path, list[str]]:
    t = get_tuning().render
    exe = ffmpeg_exe(t)
    info = probe(src, exe)
    s0, dur, warnings = plan_clip(info, start, end, t)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_command(exe, src, overlay, out, info, s0, dur, fit, focus_x, t)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not out.exists() or out.stat().st_size == 0:
        raise RenderError(f"ffmpeg failed: {r.stderr[-400:]}")
    return out, warnings
