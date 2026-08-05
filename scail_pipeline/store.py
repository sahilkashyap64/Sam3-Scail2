from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from .config import Settings
from .models import Project


_SAFE_ID = re.compile(r"^[a-f0-9]{32}$")


class ProjectStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.root = settings.data_root
        self.root.mkdir(parents=True, exist_ok=True)

    def _directory(self, project_id: str) -> Path:
        if not _SAFE_ID.fullmatch(project_id):
            raise ValueError("invalid project id")
        path = (self.root / project_id).resolve()
        if self.root not in path.parents:
            raise ValueError("invalid project id")
        return path

    def create(self, name: str, mode: str) -> Project:
        name = name.strip()
        if not name:
            raise ValueError("project name is required")
        if mode not in {"single", "two"}:
            raise ValueError("mode must be single or two")
        project_id = uuid.uuid4().hex
        directory = self._directory(project_id)
        (directory / "inputs").mkdir(parents=True)
        (directory / "artifacts").mkdir()
        (directory / "logs").mkdir()
        roles = ["subject"] if mode == "single" else ["a", "b"]
        project = Project(id=project_id, name=name, mode=mode, roles=roles)
        self.save(project)
        return project

    def get(self, project_id: str) -> Project:
        metadata = self._directory(project_id) / "project.json"
        if not metadata.is_file():
            raise KeyError(f"project not found: {project_id}")
        return Project.from_dict(json.loads(metadata.read_text()))

    def save(self, project: Project) -> Project:
        directory = self._directory(project.id)
        directory.mkdir(parents=True, exist_ok=True)
        project.updated_at = time.time()
        payload = json.dumps(project.to_dict(), indent=2, sort_keys=True)
        with tempfile.NamedTemporaryFile(
            mode="w", dir=directory, prefix="project-", suffix=".tmp", delete=False
        ) as handle:
            handle.write(payload)
            temp_path = Path(handle.name)
        os.replace(temp_path, directory / "project.json")
        return project

    def update(self, project_id: str, patch: dict[str, Any]) -> Project:
        project = self.get(project_id)
        allowed = {"name", "mode", "generation", "warnings_acknowledged", "annotations", "artifacts", "video_info"}
        unknown = set(patch) - allowed
        if unknown:
            raise ValueError(f"unsupported project fields: {sorted(unknown)}")
        data = project.to_dict()
        data.update(patch)
        if data["mode"] not in {"single", "two"}:
            raise ValueError("mode must be single or two")
        data["roles"] = ["subject"] if data["mode"] == "single" else ["a", "b"]
        updated = Project.from_dict(data)
        return self.save(updated)

    def ingest_file(self, project_id: str, kind: str, source: str | Path) -> Project:
        if kind not in {"reference", "video"}:
            raise ValueError("file kind must be reference or video")
        source_path = Path(source).expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        project = self.get(project_id)
        destination = self._directory(project_id) / "inputs" / f"{kind}{source_path.suffix.lower()}"
        temp_destination = destination.with_suffix(destination.suffix + ".tmp")
        shutil.copyfile(source_path, temp_destination)
        os.replace(temp_destination, destination)
        if kind == "reference":
            project.reference_path = str(destination)
            project.annotations = [a for a in project.annotations if a.target != "reference"]
            self._drop_artifacts(project, {"reference_mask", "validation", "output"}, prefixes=("reference_role_",))
        else:
            project.video_path = str(destination)
            project.video_info = None
            project.annotations = [a for a in project.annotations if a.target != "video"]
            self._drop_artifacts(
                project,
                {"video_mask", "preview", "validation", "output"},
                prefixes=("video_role_",),
            )
        project.warnings_acknowledged = False
        return self.save(project)

    @staticmethod
    def _drop_artifacts(project: Project, names: set[str], prefixes: tuple[str, ...] = ()) -> None:
        project.artifacts = {
            key: value
            for key, value in project.artifacts.items()
            if key not in names and not key.startswith(prefixes)
        }
