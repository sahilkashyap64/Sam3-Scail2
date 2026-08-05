from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from .models import Annotation, Project


def order_annotations(annotations: Iterable[Annotation]) -> list[Annotation]:
    return sorted(annotations, key=lambda item: (item.frame_index, item.order, item.id))


def build_sam_request(
    project: Project,
    role: str,
    target: str,
    *,
    expected_frames: int,
    sam_repo: str | Path = "/Users/kashyap/AI/sam3",
) -> dict[str, object]:
    if role not in project.roles:
        raise ValueError(f"unknown role: {role}")
    if target not in {"reference", "video"}:
        raise ValueError("target must be reference or video")
    annotations = order_annotations(
        item for item in project.annotations if item.role == role and item.target == target
    )
    if not annotations:
        raise ValueError(f"at least one {target} annotation is required for role {role}")
    resource_value = project.reference_path if target == "reference" else project.video_path
    if not resource_value:
        raise ValueError(f"{target} input is missing")
    resource = Path(resource_value).expanduser().resolve()
    if expected_frames < 1:
        raise ValueError("expected frames must be positive")
    project_root = resource.parent.parent
    output_dir = project_root / "artifacts" / "sam" / target / role
    return {
        "resource_path": str(resource),
        "role": role,
        "target": target,
        "annotations": [asdict(item) for item in annotations],
        "expected_frames": expected_frames,
        "output_dir": str(output_dir),
        "sam_repo": str(Path(sam_repo).expanduser().resolve()),
    }


def write_sam_request(request: dict[str, object], destination: str | Path) -> Path:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(request, indent=2, sort_keys=True))
    return path


def verify_sam_result(result_path: str | Path, *, expected_frames: int) -> dict[str, object]:
    path = Path(result_path)
    if not path.is_file():
        raise FileNotFoundError(f"SAM result is missing: {path}")
    result = json.loads(path.read_text())
    frames = sorted(int(value) for value in result.get("frames", []))
    expected = list(range(expected_frames))
    if frames != expected:
        missing = sorted(set(expected) - set(frames))
        raise ValueError(f"missing mask frames: {missing}")
    mask_dir = Path(str(result.get("mask_dir", "")))
    missing_files = [index for index in expected if not (mask_dir / f"{index:06d}.png").is_file()]
    if missing_files:
        raise ValueError(f"missing mask frame files: {missing_files}")
    scores = result.get("scores")
    if not isinstance(scores, dict):
        raise ValueError("SAM result scores must be an object")
    return result
