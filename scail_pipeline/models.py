from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any


def _id() -> str:
    return uuid.uuid4().hex


@dataclass(slots=True)
class Annotation:
    role: str
    target: str
    frame_index: int = 0
    points: list[list[float]] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)
    box: list[float] | None = None
    text: str = ""
    order: int = 0
    id: str = field(default_factory=_id)

    def __post_init__(self) -> None:
        if self.target not in {"reference", "video"}:
            raise ValueError("annotation target must be reference or video")
        if self.frame_index < 0:
            raise ValueError("frame index cannot be negative")
        if len(self.points) != len(self.labels):
            raise ValueError("points and labels must have equal length")
        if any(label not in {0, 1} for label in self.labels):
            raise ValueError("point labels must be 0 or 1")
        coordinates = [value for point in self.points for value in point]
        if any(len(point) != 2 for point in self.points):
            raise ValueError("each point must contain x and y")
        if self.box is not None:
            if len(self.box) != 4:
                raise ValueError("box must contain x, y, width, height")
            coordinates.extend(self.box)
            if self.box[2] <= 0 or self.box[3] <= 0:
                raise ValueError("box width and height must be positive")
        if any(value < 0 or value > 1 for value in coordinates):
            raise ValueError("annotation coordinates must be normalized from 0 to 1")


@dataclass(slots=True)
class GenerationSettings:
    prompt: str = ""
    target_w: int = 832
    target_h: int = 480
    max_frames: int = 65
    solver: str = "dpm++"
    steps: int = 16
    seed: int = 42
    guide_scale: float = 5.0
    shift: float = 5.0
    segment_len: int = 81
    segment_overlap: int = 5


@dataclass(slots=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float
    codec: str = ""


@dataclass(slots=True)
class ValidationIssue:
    code: str
    message: str
    blocking: bool
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ValidationReport:
    issues: list[ValidationIssue] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    @property
    def blocking(self) -> bool:
        return any(issue.blocking for issue in self.issues)


@dataclass(slots=True)
class JobRecord:
    id: str
    project_id: str
    kind: str
    status: str = "queued"
    progress: float = 0.0
    message: str = ""
    command: list[str] = field(default_factory=list)
    expected_artifact: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    return_code: int | None = None


@dataclass(slots=True)
class Project:
    id: str
    name: str
    mode: str
    roles: list[str]
    reference_path: str | None = None
    video_path: str | None = None
    video_info: VideoInfo | None = None
    annotations: list[Annotation] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)
    generation: GenerationSettings = field(default_factory=GenerationSettings)
    warnings_acknowledged: bool = False
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Project":
        payload = dict(data)
        payload["annotations"] = [Annotation(**item) for item in data.get("annotations", [])]
        payload["generation"] = GenerationSettings(**data.get("generation", {}))
        if data.get("video_info"):
            payload["video_info"] = VideoInfo(**data["video_info"])
        return cls(**payload)

