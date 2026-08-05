from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

from .models import VideoInfo


def parse_rate(value: str | None) -> float:
    if not value:
        return 0.0
    try:
        if "/" in value:
            numerator, denominator = value.split("/", 1)
            denominator_value = float(denominator)
            return float(numerator) / denominator_value if denominator_value else 0.0
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def _run(command: list[str], purpose: str) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(command, text=True, capture_output=True)
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"{purpose} failed: {detail}")
    return completed


def probe_video(path: str | Path, ffprobe: str = "ffprobe") -> VideoInfo:
    media_path = Path(path).expanduser().resolve()
    if not media_path.is_file():
        raise FileNotFoundError(media_path)
    completed = _run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration,codec_name:stream_tags=rotate:stream_side_data=rotation:format=duration",
            "-of",
            "json",
            str(media_path),
        ],
        "ffprobe",
    )
    payload = json.loads(completed.stdout)
    streams = payload.get("streams", [])
    if not streams:
        raise ValueError(f"no video stream found: {media_path}")
    stream = streams[0]
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    rotation = 0
    if stream.get("tags", {}).get("rotate") is not None:
        rotation = int(float(stream["tags"]["rotate"]))
    for side_data in stream.get("side_data_list", []):
        if side_data.get("rotation") is not None:
            rotation = int(float(side_data["rotation"]))
    if abs(rotation) % 180 == 90:
        width, height = height, width
    fps = parse_rate(stream.get("avg_frame_rate")) or parse_rate(stream.get("r_frame_rate"))
    duration = float(stream.get("duration") or payload.get("format", {}).get("duration") or 0.0)
    raw_count = stream.get("nb_frames")
    try:
        frame_count = int(raw_count) if raw_count not in {None, "N/A"} else 0
    except ValueError:
        frame_count = 0
    if frame_count <= 0 and duration > 0 and fps > 0:
        frame_count = max(1, int(round(duration * fps)))
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid video dimensions: {width}x{height}")
    return VideoInfo(
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration=duration,
        codec=str(stream.get("codec_name") or ""),
    )


def extract_frame(
    video: str | Path,
    frame_index: int,
    destination: str | Path,
    ffmpeg: str = "ffmpeg",
) -> Path:
    if frame_index < 0:
        raise ValueError("frame index cannot be negative")
    output = Path(destination).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(Path(video).expanduser().resolve()),
            "-vf",
            f"select=eq(n\\,{frame_index})",
            "-frames:v",
            "1",
            str(output),
        ],
        "frame extraction",
    )
    if not output.is_file():
        raise ValueError(f"frame {frame_index} is outside the video")
    return output


def encode_mask_video(
    frames_dir: str | Path,
    fps: float,
    destination: str | Path,
    ffmpeg: str = "ffmpeg",
) -> Path:
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")
    frames = Path(frames_dir).expanduser().resolve()
    if not (frames / "000000.png").is_file():
        raise FileNotFoundError(f"first mask frame missing in {frames}")
    output = Path(destination).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-framerate",
            f"{fps:.12g}",
            "-start_number",
            "0",
            "-i",
            str(frames / "%06d.png"),
            "-c:v",
            "libx264",
            "-crf",
            "0",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv444p",
            str(output),
        ],
        "mask video encoding",
    )
    return output


def create_preview(
    video: str | Path,
    mask_video: str | Path,
    destination: str | Path,
    ffmpeg: str = "ffmpeg",
) -> Path:
    output = Path(destination).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    filter_graph = (
        "[0:v]setpts=PTS-STARTPTS,split=2[base][base_overlay];"
        "[1:v]setpts=PTS-STARTPTS,split=2[mask][mask_overlay];"
        "[base_overlay][mask_overlay]blend=all_mode=screen:all_opacity=0.45[overlay];"
        "[base][mask][overlay]hstack=inputs=3[out]"
    )
    _run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(Path(video).expanduser().resolve()),
            "-i",
            str(Path(mask_video).expanduser().resolve()),
            "-filter_complex",
            filter_graph,
            "-map",
            "[out]",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-shortest",
            str(output),
        ],
        "preview encoding",
    )
    return output
