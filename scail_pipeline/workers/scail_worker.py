from __future__ import annotations

import argparse
import json
import re
import subprocess
import traceback
from pathlib import Path


STEP_PATTERN = re.compile(r"(?:sampling\s+)?step\s+(\d+)\s*/\s*(\d+)", re.IGNORECASE)


def emit(event_type: str, **payload: object) -> None:
    print(json.dumps({"type": event_type, **payload}), flush=True)


def _probe_output(path: Path, ffprobe: str) -> None:
    if not path.is_file():
        raise RuntimeError(f"SCAIL did not create output: {path}")
    completed = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "default=nokey=1:noprint_wrappers=1",
            str(path),
        ],
        text=True,
        capture_output=True,
    )
    if completed.returncode or not completed.stdout.strip().isdigit() or int(completed.stdout) < 1:
        raise RuntimeError(f"generated video probe failed: {completed.stderr.strip()}")


def run(request: dict[str, object]) -> Path:
    command = [str(value) for value in request["command"]]
    output = Path(str(request["output_path"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    emit("progress", progress=0.01, message="starting SCAIL-MLX")
    process = subprocess.Popen(
        command,
        cwd=str(request["cwd"]),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        message = line.rstrip()
        match = STEP_PATTERN.search(message)
        if match:
            current, total = int(match.group(1)), int(match.group(2))
            emit(
                "progress",
                progress=0.02 + 0.95 * current / max(1, total),
                message=message,
            )
        else:
            emit("log", message=message)
    return_code = process.wait()
    if return_code:
        raise RuntimeError(f"SCAIL exited with status {return_code}")
    _probe_output(output, str(request.get("ffprobe") or "ffprobe"))
    emit("result", progress=1.0, message="SCAIL video ready", path=str(output))
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    try:
        request = json.loads(Path(args.request).read_text())
        run(request)
        return 0
    except Exception as error:
        emit("error", message=str(error), traceback=traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
