from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .api import _compose_target, create_app
from .config import Settings
from .media import create_preview, extract_frame, probe_video
from .models import Annotation
from .sam import build_sam_request, verify_sam_result, write_sam_request
from .scail import build_scail_command, value_after, verify_generated_video, write_scail_request
from .store import ProjectStore
from .validation import clamp_temporal_frames, validate_project


def _output(value: object, as_json: bool) -> None:
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    elif hasattr(value, "__dataclass_fields__"):
        value = asdict(value)
    if as_json:
        print(json.dumps(value, indent=2, sort_keys=True))
    elif isinstance(value, str):
        print(value)
    else:
        print(json.dumps(value, indent=2, sort_keys=True))


def _run_worker(command: list[str]) -> None:
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    with process.stdout:
        for line in process.stdout:
            try:
                event = json.loads(line)
                message = event.get("message") or line.rstrip()
            except json.JSONDecodeError:
                message = line.rstrip()
            print(message, file=sys.stderr, flush=True)
    return_code = process.wait()
    if return_code:
        raise RuntimeError(f"worker exited with status {return_code}")


def _add_annotation(store: ProjectStore, project_id: str, args: argparse.Namespace):
    project = store.get(project_id)
    if args.role not in project.roles:
        raise ValueError(f"role must be one of: {', '.join(project.roles)}")
    points, labels = [], []
    for raw in args.point or []:
        x, y, label = raw.split(",")
        points.append([float(x), float(y)])
        labels.append(int(label))
    box = [float(value) for value in args.box.split(",")] if args.box else None
    annotation = Annotation(
        role=args.role,
        target=args.target,
        frame_index=args.frame,
        points=points,
        labels=labels,
        box=box,
        text=args.text or "",
        order=max((item.order for item in project.annotations), default=-1) + 1,
    )
    project.annotations.append(annotation)
    return store.save(project)


def _track(
    store: ProjectStore,
    settings: Settings,
    project_id: str,
    role: str,
    target: str,
    dry_run: bool,
) -> dict[str, object]:
    project = store.get(project_id)
    expected = 1 if target == "reference" else (project.video_info.frame_count if project.video_info else 0)
    request = build_sam_request(
        project, role, target, expected_frames=expected, sam_repo=settings.sam_repo
    )
    request_path = Path(str(request["output_dir"])) / "request.json"
    write_sam_request(request, request_path)
    worker = Path(__file__).parent / "workers" / "sam3_worker.py"
    command = [str(settings.sam_python), str(worker), "--request", str(request_path)]
    if dry_run:
        return {"status": "ready", "command": command, "request": str(request_path)}
    _run_worker(command)
    result_path = Path(str(request["output_dir"])) / "result.json"
    verify_sam_result(result_path, expected_frames=expected)
    project = store.get(project_id)
    project.artifacts[f"{target}_role_{role}"] = str(result_path)
    store.save(project)
    return {"status": "succeeded", "result": str(result_path)}


def _generate(
    store: ProjectStore,
    settings: Settings,
    project_id: str,
    dry_run: bool,
) -> dict[str, object]:
    project = store.get(project_id)
    report = validate_project(project, settings)
    if report.blocking:
        raise ValueError("blocking validation errors remain")
    command = build_scail_command(project, settings)
    if dry_run:
        return {"status": "ready", "command": command}
    request_path = settings.data_root / project.id / "artifacts" / "scail-request.json"
    write_scail_request(command, request_path, cwd=settings.scail_repo, ffprobe=settings.ffprobe)
    worker = Path(__file__).parent / "workers" / "scail_worker.py"
    _run_worker([str(settings.scail_python), str(worker), "--request", str(request_path)])
    output_path = value_after(command, "--save-file")
    info = verify_generated_video(output_path, settings.ffprobe)
    project = store.get(project_id)
    project.artifacts["output"] = output_path
    store.save(project)
    return {"status": "succeeded", "output": output_path, "video": asdict(info)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sam3-scail", description="SAM3 → SCAIL-MLX pipeline")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    sub = parser.add_subparsers(dest="command_name", required=True)

    serve = sub.add_parser("serve", help="start the local web UI")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    sub.add_parser("doctor", help="check configured runtimes and media tools")

    create = sub.add_parser("create", help="create a project")
    create.add_argument("name")
    create.add_argument("--mode", choices=["single", "two"], default="single")
    create.add_argument("--reference")
    create.add_argument("--video")

    inspect = sub.add_parser("inspect", help="show project metadata")
    inspect.add_argument("project_id")

    configure = sub.add_parser("configure", help="update SCAIL generation settings")
    configure.add_argument("project_id")
    configure.add_argument("--prompt")
    configure.add_argument("--width", type=int)
    configure.add_argument("--height", type=int)
    configure.add_argument("--frames", type=int)
    configure.add_argument("--solver", choices=["dpm++", "unipc"])
    configure.add_argument("--steps", type=int)
    configure.add_argument("--seed", type=int)
    configure.add_argument("--guide-scale", type=float)
    configure.add_argument("--shift", type=float)
    configure.add_argument("--segment-len", type=int)
    configure.add_argument("--segment-overlap", type=int)

    frame = sub.add_parser("frame", help="extract one driving-video frame")
    frame.add_argument("project_id")
    frame.add_argument("frame_index", type=int)
    frame.add_argument("--output")

    annotate = sub.add_parser("annotate", help="add normalized box or click prompts")
    annotate.add_argument("project_id")
    annotate.add_argument("--role", required=True)
    annotate.add_argument("--target", choices=["reference", "video"], required=True)
    annotate.add_argument("--frame", type=int, default=0)
    annotate.add_argument("--point", action="append", help="x,y,label where label is 0 or 1")
    annotate.add_argument("--box", help="x,y,width,height")
    annotate.add_argument("--text", default="")

    track = sub.add_parser("track", help="run SAM3 for one role")
    track.add_argument("project_id")
    track.add_argument("--role", required=True)
    track.add_argument("--target", choices=["reference", "video"], required=True)
    track.add_argument("--dry-run", action="store_true")

    compose = sub.add_parser("compose", help="create colored SCAIL masks")
    compose.add_argument("project_id")
    compose.add_argument("--target", choices=["reference", "video", "all"], default="all")

    validate = sub.add_parser("validate", help="validate current masks")
    validate.add_argument("project_id")

    preview = sub.add_parser("preview", help="create side-by-side mask preview")
    preview.add_argument("project_id")

    command = sub.add_parser("command", help="print the SCAIL command")
    command.add_argument("project_id")
    command.add_argument("--dry-run", action="store_true")

    generate = sub.add_parser("generate", help="run SCAIL-MLX")
    generate.add_argument("project_id")
    generate.add_argument("--dry-run", action="store_true")

    run = sub.add_parser("run", help="track, compose, validate, and generate")
    run.add_argument("project_id")
    run.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = Settings.from_env()
    store = ProjectStore(settings)
    try:
        if args.command_name == "serve":
            import uvicorn

            uvicorn.run(create_app(settings), host=args.host, port=args.port)
            return 0
        if args.command_name == "doctor":
            checks = {
                "sam_repo": settings.sam_repo.is_dir(),
                "sam_python": settings.sam_python.is_file(),
                "scail_repo": settings.scail_repo.is_dir(),
                "scail_python": settings.scail_python.is_file(),
                "weights": settings.weights_dir.is_dir(),
                "tokenizer": settings.tokenizer_dir.is_dir(),
                "ffmpeg": bool(shutil.which(settings.ffmpeg)),
                "ffprobe": bool(shutil.which(settings.ffprobe)),
            }
            result = {"status": "ready" if all(checks.values()) else "incomplete", **checks}
        elif args.command_name == "create":
            project = store.create(args.name, args.mode)
            if args.reference:
                project = store.ingest_file(project.id, "reference", args.reference)
            if args.video:
                project = store.ingest_file(project.id, "video", args.video)
                project.video_info = probe_video(project.video_path, settings.ffprobe)
                project.generation.max_frames = clamp_temporal_frames(
                    project.generation.max_frames, project.video_info.frame_count
                )
                store.save(project)
            result: Any = project
        elif args.command_name == "inspect":
            result = store.get(args.project_id)
        elif args.command_name == "configure":
            project = store.get(args.project_id)
            updates = {
                "prompt": args.prompt,
                "target_w": args.width,
                "target_h": args.height,
                "max_frames": args.frames,
                "solver": args.solver,
                "steps": args.steps,
                "seed": args.seed,
                "guide_scale": args.guide_scale,
                "shift": args.shift,
                "segment_len": args.segment_len,
                "segment_overlap": args.segment_overlap,
            }
            for name, value in updates.items():
                if value is not None:
                    setattr(project.generation, name, value)
            if project.generation.target_w <= 0 or project.generation.target_h <= 0:
                raise ValueError("target dimensions must be positive")
            if project.generation.target_w % 32 or project.generation.target_h % 32:
                raise ValueError("target dimensions must be multiples of 32")
            if project.generation.max_frames < 1 or (project.generation.max_frames - 1) % 4:
                raise ValueError("maximum frames must be 1 plus a multiple of 4")
            if project.generation.steps < 1:
                raise ValueError("steps must be positive")
            project.artifacts.pop("validation", None)
            project.artifacts.pop("output", None)
            result = store.save(project)
        elif args.command_name == "frame":
            project = store.get(args.project_id)
            if not project.video_path:
                raise ValueError("driving video is missing")
            output = Path(args.output) if args.output else settings.data_root / project.id / "artifacts" / "frames" / f"{args.frame_index:06d}.png"
            result = {"frame": str(extract_frame(project.video_path, args.frame_index, output, settings.ffmpeg))}
        elif args.command_name == "annotate":
            result = _add_annotation(store, args.project_id, args)
        elif args.command_name == "track":
            result = _track(store, settings, args.project_id, args.role, args.target, args.dry_run)
        elif args.command_name == "compose":
            project = store.get(args.project_id)
            if args.target in {"reference", "all"}:
                project = _compose_target(project, "reference", settings)
            if args.target in {"video", "all"}:
                project = _compose_target(project, "video", settings)
            result = store.save(project)
        elif args.command_name == "validate":
            result = validate_project(store.get(args.project_id), settings)
        elif args.command_name == "preview":
            project = store.get(args.project_id)
            output = settings.data_root / project.id / "artifacts" / "mask-preview.mp4"
            create_preview(project.video_path, project.artifacts["video_mask"], output, settings.ffmpeg)
            project.artifacts["preview"] = str(output)
            store.save(project)
            result = {"preview": str(output)}
        elif args.command_name == "command":
            result = {"status": "ready", "command": build_scail_command(store.get(args.project_id), settings)}
        elif args.command_name == "generate":
            result = _generate(store, settings, args.project_id, args.dry_run)
        elif args.command_name == "run":
            project = store.get(args.project_id)
            if args.dry_run:
                commands = []
                for target in ("reference", "video"):
                    for role in project.roles:
                        commands.append(_track(store, settings, project.id, role, target, True)["command"])
                result = {"status": "ready", "sam_commands": commands}
            else:
                for target in ("reference", "video"):
                    for role in project.roles:
                        _track(store, settings, project.id, role, target, False)
                project = store.get(project.id)
                project = _compose_target(project, "reference", settings)
                project = _compose_target(project, "video", settings)
                store.save(project)
                result = _generate(store, settings, project.id, False)
        else:
            parser.error("unknown command")
        _output(result, args.json)
        return 0
    except Exception as error:
        payload = {"status": "error", "type": type(error).__name__, "message": str(error)}
        if args.json:
            print(json.dumps(payload, sort_keys=True))
        else:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
