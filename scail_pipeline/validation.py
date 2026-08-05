from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from .config import Settings
from .masks import mask_statistics
from .media import probe_video
from .models import Project, ValidationIssue, ValidationReport


def _issue(code: str, message: str, blocking: bool, **details: object) -> ValidationIssue:
    return ValidationIssue(code=code, message=message, blocking=blocking, details=details)


def validate_dimensions(width: int, height: int) -> ValidationReport:
    issues: list[ValidationIssue] = []
    if width <= 0 or height <= 0:
        issues.append(_issue("target_not_positive", "target dimensions must be positive", True))
    elif width % 32 or height % 32:
        issues.append(
            _issue(
                "target_not_multiple_32",
                "target width and height must be multiples of 32",
                True,
                width=width,
                height=height,
            )
        )
    return ValidationReport(issues=issues)


def clamp_temporal_frames(requested: int, available: int) -> int:
    limit = min(requested, available)
    if limit < 1:
        raise ValueError("at least one video frame is required")
    return 1 + 4 * ((limit - 1) // 4)


def _exists(path: str | None) -> bool:
    return bool(path and Path(path).is_file())


def _runtime_issues(settings: Settings) -> list[ValidationIssue]:
    checks = (
        (settings.sam_python, "sam_runtime_missing", "SAM3 Python is missing", "file"),
        (settings.scail_python, "scail_runtime_missing", "SCAIL Python is missing", "file"),
        (settings.weights_dir, "weights_missing", "SCAIL weights directory is missing", "dir"),
        (settings.tokenizer_dir, "tokenizer_missing", "tokenizer directory is missing", "dir"),
    )
    issues = []
    for path, code, message, kind in checks:
        present = path.is_file() if kind == "file" else path.is_dir()
        if not present:
            issues.append(_issue(code, message, True, path=str(path)))
    return issues


def _reference_mask_issues(project: Project) -> list[ValidationIssue]:
    path_value = project.artifacts.get("reference_mask")
    if not _exists(path_value):
        return [_issue("reference_mask_missing", "reference mask has not been created", True)]
    try:
        with Image.open(path_value) as image:
            rgb = np.asarray(image.convert("RGB"))
        stats = mask_statistics(rgb, project.mode)
    except Exception as error:
        return [_issue("reference_mask_unreadable", f"reference mask cannot be read: {error}", True)]
    issues: list[ValidationIssue] = []
    for role in project.roles:
        role_stats = stats[role]
        if role_stats["area"] == 0:
            issues.append(
                _issue("reference_role_empty", f"reference role {role} is empty", True, role=role)
            )
        elif role_stats["coverage"] < 0.005:
            issues.append(
                _issue(
                    "reference_role_tiny",
                    f"reference role {role} covers less than 0.5% of the image",
                    False,
                    role=role,
                )
            )
        if role_stats["touches_boundary"]:
            issues.append(
                _issue(
                    "reference_role_boundary",
                    f"reference role {role} touches the image boundary",
                    False,
                    role=role,
                )
            )
    return issues


def _video_mask_issues(project: Project, settings: Settings) -> list[ValidationIssue]:
    mask_value = project.artifacts.get("video_mask")
    if not _exists(mask_value):
        return [_issue("video_mask_missing", "video mask has not been created", True)]
    if not _exists(project.video_path):
        return []
    try:
        source = probe_video(project.video_path, settings.ffprobe)
        mask = probe_video(mask_value, settings.ffprobe)
    except Exception as error:
        return [_issue("video_mask_unreadable", f"video mask cannot be read: {error}", True)]
    issues: list[ValidationIssue] = []
    if (source.width, source.height) != (mask.width, mask.height):
        issues.append(
            _issue(
                "video_mask_dimensions",
                "video mask dimensions do not match the driving video",
                True,
                source=[source.width, source.height],
                mask=[mask.width, mask.height],
            )
        )
    if source.frame_count and mask.frame_count != source.frame_count:
        issues.append(
            _issue(
                "video_mask_frame_count",
                "video mask frame count does not match the driving video",
                True,
                source=source.frame_count,
                mask=mask.frame_count,
            )
        )
    if not math.isclose(source.fps, mask.fps, abs_tol=0.001):
        issues.append(
            _issue(
                "video_mask_fps",
                "video mask FPS does not match the driving video",
                True,
                source=source.fps,
                mask=mask.fps,
            )
        )
    return issues


def validate_project(
    project: Project,
    settings: Settings,
    *,
    check_runtimes: bool = True,
) -> ValidationReport:
    issues = list(validate_dimensions(project.generation.target_w, project.generation.target_h).issues)
    if (project.generation.max_frames - 1) % 4:
        issues.append(
            _issue(
                "max_frames_not_4n_plus_1",
                "maximum frames must be 1 plus a multiple of 4",
                True,
                maximum=project.generation.max_frames,
            )
        )
    if check_runtimes:
        issues.extend(_runtime_issues(settings))
    if not _exists(project.reference_path):
        issues.append(_issue("reference_missing", "reference image is missing", True))
    if not _exists(project.video_path):
        issues.append(_issue("video_missing", "driving video is missing", True))
    issues.extend(_reference_mask_issues(project))
    issues.extend(_video_mask_issues(project, settings))
    if project.video_info and project.generation.max_frames > project.video_info.frame_count:
        issues.append(
            _issue(
                "max_frames_exceeds_video",
                "maximum frames exceeds the driving video frame count",
                True,
                maximum=project.generation.max_frames,
                available=project.video_info.frame_count,
            )
        )
    return ValidationReport(issues=issues)
