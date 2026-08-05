from __future__ import annotations

import json
import threading
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict
from PIL import Image

from .config import Settings
from .jobs import JobManager
from .masks import save_composite
from .media import create_preview, encode_mask_video, extract_frame, probe_video
from .models import Annotation, GenerationSettings, Project
from .sam import build_sam_request, verify_sam_result, write_sam_request
from .scail import build_scail_command, value_after, write_scail_request
from .store import ProjectStore
from .timing import estimate_generation
from .validation import clamp_temporal_frames, validate_project


GENERATION_FLAGS = {
    "prompt": "--prompt",
    "solver": "--sample-solver",
    "steps": "--sample-steps",
    "shift": "--sample-shift",
    "guide_scale": "--sample-guide-scale",
    "target_w": "--target-w",
    "target_h": "--target-h",
    "max_frames": "--max-frames",
    "segment_len": "--segment-len",
    "segment_overlap": "--segment-overlap",
    "seed": "--base-seed",
}


class ProjectCreate(BaseModel):
    name: str
    mode: str = "single"


class AnnotationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: str
    target: str
    frame_index: int = 0
    points: list[list[float]] = []
    labels: list[int] = []
    box: list[float] | None = None
    text: str = ""
    order: int = 0


class GenerationInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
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


def _detail(code: str, message: str, **details: object) -> dict[str, object]:
    return {"code": code, "message": message, "details": details}


def _project_dict(project: Project) -> dict[str, Any]:
    return project.to_dict()


def _job_generation_command(job) -> list[str] | None:
    try:
        request_path = Path(job.command[job.command.index("--request") + 1])
        command = json.loads(request_path.read_text())["command"]
        if not isinstance(command, list):
            return None
        return [str(value) for value in command]
    except (OSError, ValueError, KeyError, IndexError, json.JSONDecodeError):
        return None


def _active_generation_payload(job, timing: dict[str, object] | None = None) -> dict[str, object]:
    settings_payload: dict[str, object] = {}
    command = _job_generation_command(job)
    try:
        if command is None:
            raise ValueError("generation command is unavailable")
        for name, flag in GENERATION_FLAGS.items():
            raw = value_after(command, flag)
            if name in {"prompt", "solver"}:
                settings_payload[name] = raw
            elif name in {"shift", "guide_scale"}:
                settings_payload[name] = float(raw)
            else:
                settings_payload[name] = int(raw)
    except (OSError, ValueError, KeyError, IndexError, json.JSONDecodeError):
        settings_payload = {}
    job_payload = asdict(job)
    if timing is not None:
        job_payload["timing"] = timing
    return {"active_job": job_payload, "settings": settings_payload}


def _load_role_result(project: Project, target: str, role: str) -> dict[str, object]:
    key = f"{target}_role_{role}"
    value = project.artifacts.get(key)
    if not value:
        raise ValueError(f"SAM3 {target} mask for role {role} is missing")
    expected = 1 if target == "reference" else int(project.video_info.frame_count if project.video_info else 0)
    return verify_sam_result(value, expected_frames=expected)


def _compose_target(project: Project, target: str, settings: Settings) -> Project:
    results = {role: _load_role_result(project, target, role) for role in project.roles}
    project_root = Path(project.reference_path or project.video_path).parent.parent
    if target == "reference":
        masks = {}
        scores = {}
        for role, result in results.items():
            with Image.open(Path(str(result["mask_dir"])) / "000000.png") as image:
                masks[role] = np.asarray(image.convert("L")) >= 128
            scores[role] = float(result["scores"].get("0", 0.0))
        output = project_root / "artifacts" / "reference-mask.png"
        save_composite(output, masks, scores, project.mode)
        project.artifacts["reference_mask"] = str(output)
    else:
        if not project.video_info:
            raise ValueError("driving video metadata is missing")
        frame_dir = project_root / "artifacts" / "mask-frames"
        frame_dir.mkdir(parents=True, exist_ok=True)
        for old_frame in frame_dir.glob("*.png"):
            old_frame.unlink()
        for index in range(project.video_info.frame_count):
            masks = {}
            scores = {}
            for role, result in results.items():
                with Image.open(Path(str(result["mask_dir"])) / f"{index:06d}.png") as image:
                    masks[role] = np.asarray(image.convert("L")) >= 128
                scores[role] = float(result["scores"].get(str(index), 0.0))
            save_composite(frame_dir / f"{index:06d}.png", masks, scores, project.mode)
        output = project_root / "artifacts" / "video-mask.mp4"
        encode_mask_video(frame_dir, project.video_info.fps, output, settings.ffmpeg)
        project.artifacts["video_mask_frames"] = str(frame_dir)
        project.artifacts["video_mask"] = str(output)
    project.artifacts.pop("validation", None)
    project.artifacts.pop("output", None)
    return project


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    store = ProjectStore(settings)
    jobs = JobManager(settings.data_root.parent / "jobs")
    generation_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        jobs.close()

    app = FastAPI(title="SAM3 → SCAIL-MLX", lifespan=lifespan)
    app.state.settings = settings
    app.state.store = store
    app.state.jobs = jobs

    def get_project(project_id: str) -> Project:
        try:
            return store.get(project_id)
        except (KeyError, ValueError) as error:
            raise HTTPException(404, detail=_detail("project_not_found", str(error))) from error

    def finalize_job(job_id: str):
        try:
            job = jobs.get(job_id)
        except KeyError as error:
            raise HTTPException(404, detail=_detail("job_not_found", str(error))) from error
        if job.status == "succeeded" and job.expected_artifact:
            project = get_project(job.project_id)
            if job.kind.startswith("sam:"):
                _, target, role = job.kind.split(":", 2)
                key = f"{target}_role_{role}"
                if project.artifacts.get(key) != job.expected_artifact:
                    project.artifacts[key] = job.expected_artifact
                    store.save(project)
            elif job.kind == "scail" and project.artifacts.get("output") != job.expected_artifact:
                project.artifacts["output"] = job.expected_artifact
                store.save(project)
        return job

    def job_payload(job) -> dict[str, object]:
        payload = asdict(job)
        payload["timing"] = jobs.timing(job.id)
        return payload

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/config")
    def config():
        return {
            "sam_python": str(settings.sam_python),
            "sam_ready": settings.sam_python.is_file() and settings.sam_repo.is_dir(),
            "scail_python": str(settings.scail_python),
            "scail_ready": settings.scail_python.is_file(),
            "weights_ready": settings.weights_dir.is_dir(),
            "tokenizer_ready": settings.tokenizer_dir.is_dir(),
        }

    @app.post("/api/projects", status_code=201)
    def create_project(payload: ProjectCreate):
        try:
            return _project_dict(store.create(payload.name, payload.mode))
        except ValueError as error:
            raise HTTPException(422, detail=_detail("invalid_project", str(error))) from error

    @app.get("/api/projects")
    def list_projects():
        projects = []
        for metadata in sorted(settings.data_root.glob("*/project.json")):
            try:
                projects.append(store.get(metadata.parent.name))
            except (KeyError, ValueError, json.JSONDecodeError):
                continue
        projects.sort(key=lambda item: item.updated_at, reverse=True)
        return [_project_dict(project) for project in projects]

    @app.get("/api/projects/{project_id}")
    def project_detail(project_id: str):
        return _project_dict(get_project(project_id))

    async def ingest_upload(project_id: str, kind: str, file: UploadFile) -> Project:
        project = get_project(project_id)
        suffix = Path(file.filename or "").suffix or (".png" if kind == "reference" else ".mp4")
        upload = settings.data_root / project.id / "inputs" / f"upload-{kind}{suffix}"
        with upload.open("wb") as handle:
            while chunk := await file.read(1024 * 1024):
                handle.write(chunk)
        try:
            if kind == "reference":
                with Image.open(upload) as image:
                    image.verify()
            updated = store.ingest_file(project.id, kind, upload)
            if kind == "video":
                updated.video_info = probe_video(updated.video_path, settings.ffprobe)
                updated.generation.max_frames = clamp_temporal_frames(
                    updated.generation.max_frames, updated.video_info.frame_count
                )
                store.save(updated)
            return updated
        except Exception as error:
            raise HTTPException(422, detail=_detail("invalid_upload", str(error))) from error
        finally:
            upload.unlink(missing_ok=True)

    @app.post("/api/projects/{project_id}/reference")
    async def upload_reference(project_id: str, file: UploadFile = File(...)):
        return _project_dict(await ingest_upload(project_id, "reference", file))

    @app.post("/api/projects/{project_id}/video")
    async def upload_video(project_id: str, file: UploadFile = File(...)):
        return _project_dict(await ingest_upload(project_id, "video", file))

    @app.get("/api/projects/{project_id}/reference-file")
    def reference_file(project_id: str):
        project = get_project(project_id)
        if not project.reference_path:
            raise HTTPException(404, detail=_detail("reference_missing", "reference image is missing"))
        return FileResponse(project.reference_path)

    @app.get("/api/projects/{project_id}/frames/{frame_index}")
    def video_frame(project_id: str, frame_index: int):
        project = get_project(project_id)
        if not project.video_path or not project.video_info:
            raise HTTPException(409, detail=_detail("video_missing", "driving video is missing"))
        if frame_index < 0 or frame_index >= project.video_info.frame_count:
            raise HTTPException(422, detail=_detail("invalid_frame", "frame is outside the video"))
        output = settings.data_root / project.id / "artifacts" / "frames" / f"{frame_index:06d}.png"
        if not output.is_file():
            try:
                extract_frame(project.video_path, frame_index, output, settings.ffmpeg)
            except Exception as error:
                raise HTTPException(422, detail=_detail("frame_failed", str(error))) from error
        return FileResponse(output, media_type="image/png")

    @app.post("/api/projects/{project_id}/annotations")
    def add_annotation(project_id: str, payload: AnnotationInput):
        project = get_project(project_id)
        if payload.role not in project.roles:
            raise HTTPException(422, detail=_detail("invalid_annotation", "role is not enabled"))
        try:
            annotation = Annotation(**payload.model_dump())
        except ValueError as error:
            raise HTTPException(422, detail=_detail("invalid_annotation", str(error))) from error
        annotation.order = max((item.order for item in project.annotations), default=-1) + 1
        project.annotations.append(annotation)
        prefix = f"{annotation.target}_role_{annotation.role}"
        invalidated = {prefix, "validation", "output"}
        if annotation.target == "reference":
            invalidated.add("reference_mask")
        else:
            invalidated.update({"video_mask", "video_mask_frames", "preview"})
        project.artifacts = {
            key: value
            for key, value in project.artifacts.items()
            if key not in invalidated
        }
        return _project_dict(store.save(project))

    @app.delete("/api/projects/{project_id}/annotations/{annotation_id}")
    def delete_annotation(project_id: str, annotation_id: str):
        project = get_project(project_id)
        before = len(project.annotations)
        project.annotations = [item for item in project.annotations if item.id != annotation_id]
        if len(project.annotations) == before:
            raise HTTPException(404, detail=_detail("annotation_not_found", "annotation was not found"))
        return _project_dict(store.save(project))

    @app.put("/api/projects/{project_id}/generation")
    def update_generation(project_id: str, payload: GenerationInput):
        project = get_project(project_id)
        try:
            project.generation = GenerationSettings(**payload.model_dump())
            if project.generation.target_w % 32 or project.generation.target_h % 32:
                raise ValueError("target dimensions must be multiples of 32")
            if (project.generation.max_frames - 1) % 4:
                raise ValueError("maximum frames must be 1 plus a multiple of 4")
        except ValueError as error:
            raise HTTPException(422, detail=_detail("invalid_generation", str(error))) from error
        project.artifacts.pop("output", None)
        return _project_dict(store.save(project))

    @app.post("/api/projects/{project_id}/sam/{target}/{role}", status_code=202)
    def start_sam(project_id: str, target: str, role: str):
        project = get_project(project_id)
        expected_frames = 1 if target == "reference" else (project.video_info.frame_count if project.video_info else 0)
        try:
            request = build_sam_request(
                project,
                role,
                target,
                expected_frames=expected_frames,
                sam_repo=settings.sam_repo,
            )
            request_path = Path(str(request["output_dir"])) / "request.json"
            write_sam_request(request, request_path)
        except Exception as error:
            raise HTTPException(409, detail=_detail("sam_not_ready", str(error))) from error
        worker = Path(__file__).parent / "workers" / "sam3_worker.py"
        result = Path(str(request["output_dir"])) / "result.json"
        job = jobs.submit(
            project.id,
            f"sam:{target}:{role}",
            [str(settings.sam_python), str(worker), "--request", str(request_path)],
            result,
        )
        return asdict(job)

    @app.post("/api/projects/{project_id}/compose/{target}")
    def compose(project_id: str, target: str):
        if target not in {"reference", "video", "all"}:
            raise HTTPException(422, detail=_detail("invalid_target", "target must be reference, video, or all"))
        project = get_project(project_id)
        try:
            if target in {"reference", "all"}:
                project = _compose_target(project, "reference", settings)
            if target in {"video", "all"}:
                project = _compose_target(project, "video", settings)
            return _project_dict(store.save(project))
        except Exception as error:
            raise HTTPException(409, detail=_detail("compose_failed", str(error))) from error

    @app.post("/api/projects/{project_id}/preview")
    def preview(project_id: str):
        project = get_project(project_id)
        if not project.video_path or not project.artifacts.get("video_mask"):
            raise HTTPException(409, detail=_detail("preview_not_ready", "video mask is missing"))
        output = settings.data_root / project.id / "artifacts" / "mask-preview.mp4"
        try:
            create_preview(project.video_path, project.artifacts["video_mask"], output, settings.ffmpeg)
        except Exception as error:
            raise HTTPException(409, detail=_detail("preview_failed", str(error))) from error
        project.artifacts["preview"] = str(output)
        return _project_dict(store.save(project))

    @app.post("/api/projects/{project_id}/validate")
    def validate(project_id: str):
        project = get_project(project_id)
        report = validate_project(project, settings)
        path = settings.data_root / project.id / "artifacts" / "validation.json"
        path.write_text(json.dumps(asdict(report), indent=2, sort_keys=True))
        project.artifacts["validation"] = str(path)
        store.save(project)
        return asdict(report)

    @app.get("/api/projects/{project_id}/command")
    def generation_command(project_id: str):
        project = get_project(project_id)
        report = validate_project(project, settings)
        if report.blocking:
            raise HTTPException(409, detail=_detail("validation_failed", "blocking validation errors remain", issues=[asdict(i) for i in report.issues]))
        try:
            return {"command": build_scail_command(project, settings)}
        except Exception as error:
            raise HTTPException(409, detail=_detail("generation_not_ready", str(error))) from error

    @app.post("/api/projects/{project_id}/generate", status_code=202)
    def generate(project_id: str, overwrite: bool = False):
        project = get_project(project_id)
        report = validate_project(project, settings)
        warnings = [issue for issue in report.issues if not issue.blocking]
        if report.blocking or (warnings and not project.warnings_acknowledged):
            raise HTTPException(409, detail=_detail("validation_failed", "validation must pass and warnings must be acknowledged", issues=[asdict(i) for i in report.issues]))
        command = build_scail_command(project, settings)
        worker = Path(__file__).parent / "workers" / "scail_worker.py"
        output = value_after(command, "--save-file")
        with generation_lock:
            active = jobs.active(project.id, "scail")
            if active and not overwrite:
                raise HTTPException(
                    409,
                    detail=_detail(
                        "active_generation",
                        "a generation is already active",
                        **_active_generation_payload(active[0], jobs.timing(active[0].id)),
                    ),
                )
            if overwrite:
                for active_job in active:
                    jobs.cancel(active_job.id)
            job_id = uuid.uuid4().hex
            request_path = (
                settings.data_root
                / project.id
                / "artifacts"
                / "scail-requests"
                / f"{job_id}.json"
            )
            write_scail_request(
                command,
                request_path,
                cwd=settings.scail_repo,
                ffprobe=settings.ffprobe,
            )
            history: list[tuple[list[str], float]] = []
            for completed in jobs.records(kind="scail", statuses={"succeeded"}):
                historical_command = _job_generation_command(completed)
                active_seconds = jobs.timing(completed.id)["active_seconds"]
                if historical_command is not None and isinstance(active_seconds, (int, float)):
                    history.append((historical_command, float(active_seconds)))
            estimate, sample_count = estimate_generation(command, history)
            initial_events = []
            if estimate is not None:
                initial_events.append(
                    {
                        "type": "timing",
                        "message": "generation estimate ready",
                        "estimated_total_seconds": estimate,
                        "history_samples": sample_count,
                    }
                )
            job = jobs.submit(
                project.id,
                "scail",
                [str(settings.scail_python), str(worker), "--request", str(request_path)],
                output,
                job_id=job_id,
                initial_events=initial_events,
            )
        return job_payload(job)

    @app.get("/api/projects/{project_id}/generations/latest")
    def latest_generation(project_id: str):
        get_project(project_id)
        records = jobs.records(project_id=project_id, kind="scail")
        if not records:
            raise HTTPException(
                404,
                detail=_detail("generation_not_found", "no generation job was found"),
            )
        active = [record for record in records if record.status not in {"succeeded", "failed", "cancelled"}]
        succeeded = [record for record in records if record.status == "succeeded"]
        selected = active[-1] if active else succeeded[-1] if succeeded else records[-1]
        return job_payload(selected)

    @app.post("/api/projects/{project_id}/acknowledge-warnings")
    def acknowledge_warnings(project_id: str):
        project = get_project(project_id)
        project.warnings_acknowledged = True
        return _project_dict(store.save(project))

    @app.get("/api/jobs/{job_id}")
    def job_detail(job_id: str):
        return job_payload(finalize_job(job_id))

    @app.get("/api/jobs/{job_id}/events")
    def job_events(job_id: str, after: int = 0):
        try:
            events = jobs.events(job_id, after)
        except KeyError as error:
            raise HTTPException(404, detail=_detail("job_not_found", str(error))) from error
        finalize_job(job_id)
        return {"events": events, "next": events[-1]["sequence"] if events else after}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        try:
            return job_payload(jobs.cancel(job_id))
        except KeyError as error:
            raise HTTPException(404, detail=_detail("job_not_found", str(error))) from error

    @app.get("/api/artifacts/{project_id}/{artifact_name}")
    def artifact(project_id: str, artifact_name: str):
        project = get_project(project_id)
        value = project.artifacts.get(artifact_name)
        if not value or not Path(value).is_file():
            raise HTTPException(404, detail=_detail("artifact_missing", "artifact was not found"))
        return FileResponse(value)

    static_dir = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/")
    def root():
        return FileResponse(static_dir / "index.html", media_type="text/html")

    return app
