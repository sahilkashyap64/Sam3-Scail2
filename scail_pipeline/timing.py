from __future__ import annotations

import statistics
import time

from .models import JobRecord


STALL_THRESHOLD_SECONDS = 600.0
TERMINAL_STATES = {"succeeded", "failed", "cancelled"}


def calculate_timing(
    job: JobRecord,
    events: list[dict[str, object]],
    now: float | None = None,
) -> dict[str, float | int | None]:
    current_time = time.time() if now is None else float(now)
    stored_estimate = None
    history_samples = 0
    for event in events:
        if event.get("type") == "timing":
            value = event.get("estimated_total_seconds")
            if isinstance(value, (int, float)):
                stored_estimate = max(0.0, float(value))
            samples = event.get("history_samples")
            if isinstance(samples, int):
                history_samples = max(0, samples)

    if job.started_at is None:
        return {
            "elapsed_seconds": 0.0,
            "active_seconds": 0.0,
            "stalled_seconds": 0.0,
            "estimated_total_seconds": stored_estimate,
            "estimated_remaining_seconds": stored_estimate,
            "estimated_finish_at": None,
            "history_samples": history_samples,
        }

    terminal = job.status in TERMINAL_STATES
    endpoint = job.finished_at if terminal and job.finished_at is not None else current_time
    endpoint = max(float(job.started_at), float(endpoint))
    elapsed = endpoint - float(job.started_at)
    timestamps = [float(job.started_at)]
    for event in events:
        value = event.get("timestamp")
        if isinstance(value, (int, float)) and job.started_at <= float(value) <= endpoint:
            timestamps.append(float(value))
    timestamps.append(endpoint)
    timestamps.sort()
    stalled = sum(
        right - left
        for left, right in zip(timestamps, timestamps[1:])
        if right - left > STALL_THRESHOLD_SECONDS
    )
    active = max(0.0, elapsed - stalled)

    estimate = stored_estimate
    if not terminal:
        progress_values = [
            float(event["progress"])
            for event in events
            if isinstance(event.get("progress"), (int, float))
            and 0.1 <= float(event["progress"]) < 1.0
        ]
        if progress_values:
            estimate = active / max(progress_values)
    remaining = 0.0 if terminal else max(0.0, estimate - active) if estimate is not None else None
    finish_at = current_time + remaining if remaining is not None and not terminal else None
    return {
        "elapsed_seconds": elapsed,
        "active_seconds": active,
        "stalled_seconds": stalled,
        "estimated_total_seconds": estimate,
        "estimated_remaining_seconds": remaining,
        "estimated_finish_at": finish_at,
        "history_samples": history_samples,
    }


def generation_signature(command: list[str]) -> dict[str, str | int] | None:
    flags = {
        "solver": "--sample-solver",
        "steps": "--sample-steps",
        "width": "--target-w",
        "height": "--target-h",
        "frames": "--max-frames",
    }
    values: dict[str, str | int] = {}
    try:
        for name, flag in flags.items():
            raw = command[command.index(flag) + 1]
            values[name] = raw if name == "solver" else int(raw)
    except (ValueError, IndexError, TypeError):
        return None
    if any(int(values[name]) <= 0 for name in ("steps", "width", "height", "frames")):
        return None
    return values


def estimate_generation(
    command: list[str],
    samples: list[tuple[list[str], float]],
) -> tuple[float | None, int]:
    current = generation_signature(command)
    if current is None:
        return None, 0
    exact: list[float] = []
    scaled: list[float] = []
    current_complexity = _complexity(current)
    for sample_command, duration in samples:
        signature = generation_signature(sample_command)
        if signature is None or signature["solver"] != current["solver"] or duration <= 0:
            continue
        if signature == current:
            exact.append(float(duration))
        scaled.append(float(duration) * current_complexity / _complexity(signature))
    values = exact or scaled
    return (statistics.median(values), len(values)) if values else (None, 0)


def _complexity(signature: dict[str, str | int]) -> int:
    return (
        int(signature["width"])
        * int(signature["height"])
        * int(signature["frames"])
        * int(signature["steps"])
    )
