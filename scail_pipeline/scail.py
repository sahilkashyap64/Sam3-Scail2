from __future__ import annotations

import json
from pathlib import Path

from .config import Settings
from .media import probe_video
from .models import Project, VideoInfo


def value_after(command: list[str], flag: str) -> str:
    try:
        return command[command.index(flag) + 1]
    except (ValueError, IndexError) as error:
        raise ValueError(f"command has no value for {flag}") from error


def _required_file(value: str | None, label: str) -> str:
    if not value:
        raise ValueError(f"{label} is missing")
    supplied_path = Path(value).expanduser()
    if not supplied_path.resolve().is_file():
        raise FileNotFoundError(f"{label} is missing: {supplied_path}")
    return str(supplied_path)


def build_scail_command(project: Project, settings: Settings) -> list[str]:
    generation = project.generation
    if generation.solver not in {"unipc", "dpm++"}:
        raise ValueError("solver must be unipc or dpm++")
    if generation.target_w <= 0 or generation.target_h <= 0:
        raise ValueError("target dimensions must be positive")
    if generation.target_w % 32 or generation.target_h % 32:
        raise ValueError("target dimensions must be multiples of 32")
    if generation.steps < 1 or generation.max_frames < 1:
        raise ValueError("steps and maximum frames must be positive")
    if (generation.max_frames - 1) % 4:
        raise ValueError("maximum frames must use the SCAIL 4n+1 temporal layout")
    generator = settings.scail_repo / "scripts" / "generate.py"
    if not generator.is_file():
        raise FileNotFoundError(f"SCAIL generator is missing: {generator}")
    if not settings.scail_python.is_file():
        raise FileNotFoundError(f"SCAIL Python is missing: {settings.scail_python}")
    if not settings.weights_dir.is_dir():
        raise FileNotFoundError(f"SCAIL weights are missing: {settings.weights_dir}")
    if not settings.tokenizer_dir.is_dir():
        raise FileNotFoundError(f"tokenizer is missing: {settings.tokenizer_dir}")

    reference = _required_file(project.reference_path, "reference image")
    video = _required_file(project.video_path, "driving video")
    reference_mask = _required_file(project.artifacts.get("reference_mask"), "reference mask")
    video_mask = _required_file(project.artifacts.get("video_mask"), "video mask")
    project_root = Path(video).parent.parent
    output = project_root / "artifacts" / "output" / "scail-output.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)

    return [
        str(settings.scail_python),
        str(generator),
        "--weights-dir",
        str(settings.weights_dir),
        "--tokenizer-dir",
        str(settings.tokenizer_dir),
        "--image",
        reference,
        "--mask-image",
        reference_mask,
        "--pose",
        video,
        "--mask-video",
        video_mask,
        "--prompt",
        generation.prompt,
        "--sample-solver",
        generation.solver,
        "--sample-steps",
        str(generation.steps),
        "--sample-shift",
        str(generation.shift),
        "--sample-guide-scale",
        str(generation.guide_scale),
        "--target-w",
        str(generation.target_w),
        "--target-h",
        str(generation.target_h),
        "--max-frames",
        str(generation.max_frames),
        "--segment-len",
        str(generation.segment_len),
        "--segment-overlap",
        str(generation.segment_overlap),
        "--base-seed",
        str(generation.seed),
        "--save-file",
        str(output),
    ]


def write_scail_request(
    command: list[str],
    destination: str | Path,
    *,
    cwd: str | Path,
    ffprobe: str = "ffprobe",
) -> Path:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "command": command,
        "cwd": str(Path(cwd).expanduser().resolve()),
        "output_path": value_after(command, "--save-file"),
        "ffprobe": ffprobe,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return path


def verify_generated_video(path: str | Path, ffprobe: str = "ffprobe") -> VideoInfo:
    info = probe_video(path, ffprobe)
    if info.frame_count < 1:
        raise ValueError("generated output has no video frames")
    return info
