"""Screen recording for match preview: captures Minecraft client window via FFmpeg."""
from __future__ import annotations

import pathlib
import subprocess
import time

# FFmpeg path
_FFMPEG = None
for candidate in [
    pathlib.Path(__file__).resolve().parents[2] / ".tools" / "ffmpeg" / "bin" / "ffmpeg.exe",
    pathlib.Path("C:/McRLTrainer/.tools/ffmpeg/bin/ffmpeg.exe"),
]:
    if candidate.is_file():
        _FFMPEG = str(candidate)
        break


def find_ffmpeg() -> str | None:
    return _FFMPEG


def record_screen(output_path: str, duration_seconds: float, fps: int = 20) -> subprocess.Popen | None:
    """Starts FFmpeg screen capture. Returns the process handle (caller must wait/stop)."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        print("FFmpeg not found")
        return None

    out = pathlib.Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Capture entire screen at specified fps, encode H.264
    cmd = [
        ffmpeg,
        "-f", "gdigrab",
        "-framerate", str(fps),
        "-i", "desktop",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-t", str(duration_seconds),
        "-y",
        str(out),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return proc
