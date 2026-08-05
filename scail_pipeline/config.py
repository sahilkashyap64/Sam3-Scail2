from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class Settings:
    data_root: Path = field(default_factory=lambda: Path.cwd() / "data" / "projects")
    sam_repo: Path = Path("/Users/kashyap/AI/sam3")
    sam_python: Path = Path("/Users/kashyap/AI/sam3/.venv/bin/python")
    scail_repo: Path = Path("/Users/kashyap/AI/scail-2-mlx")
    scail_python: Path = Path("/Users/kashyap/AI/scail-2-mlx/.venv/bin/python")
    weights_dir: Path = Path("/Users/kashyap/AI/scail-2-mlx/weights/mlx")
    tokenizer_dir: Path = Path("/Users/kashyap/AI/scail-2-mlx/weights/umt5-tokenizer")
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"

    def __post_init__(self) -> None:
        self.data_root = Path(self.data_root).expanduser().resolve()
        for name in ("sam_python", "scail_python"):
            # Keep the virtualenv symlink path. Resolving it selects the base
            # interpreter and silently loses the environment's packages.
            setattr(self, name, Path(getattr(self, name)).expanduser().absolute())
        for name in (
            "sam_repo",
            "scail_repo",
            "weights_dir",
            "tokenizer_dir",
        ):
            setattr(self, name, Path(getattr(self, name)).expanduser().resolve())

    @classmethod
    def from_env(cls) -> "Settings":
        values: dict[str, object] = {}
        mapping = {
            "data_root": "SAM3_SCAIL_DATA_ROOT",
            "sam_repo": "SAM3_REPO",
            "sam_python": "SAM3_PYTHON",
            "scail_repo": "SCAIL_REPO",
            "scail_python": "SCAIL_PYTHON",
            "weights_dir": "SCAIL_WEIGHTS_DIR",
            "tokenizer_dir": "SCAIL_TOKENIZER_DIR",
            "ffmpeg": "FFMPEG",
            "ffprobe": "FFPROBE",
        }
        for field_name, env_name in mapping.items():
            if env_name in os.environ:
                values[field_name] = os.environ[env_name]
        return cls(**values)
