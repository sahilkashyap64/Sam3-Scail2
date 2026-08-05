from __future__ import annotations

import copy
import json
import os
import queue
import signal
import subprocess
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from .models import JobRecord
from .timing import calculate_timing


TERMINAL_STATES = {"succeeded", "failed", "cancelled"}


class JobManager:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, JobRecord] = {}
        self._events: dict[str, list[dict[str, object]]] = {}
        self._processes: dict[str, subprocess.Popen[str]] = {}
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._lock = threading.RLock()
        self._closed = False
        self._load_persisted()
        self._thread = threading.Thread(target=self._work, name="pipeline-jobs", daemon=True)
        self._thread.start()

    def _load_persisted(self) -> None:
        for metadata in sorted(self.root.glob("*/job.json")):
            try:
                job = JobRecord(**json.loads(metadata.read_text()))
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                continue
            events: list[dict[str, object]] = []
            event_path = metadata.parent / "events.ndjson"
            if event_path.is_file():
                try:
                    for line in event_path.read_text().splitlines():
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(event, dict):
                            events.append(event)
                except OSError:
                    events = []
            self._jobs[job.id] = job
            self._events[job.id] = events
            if job.status not in TERMINAL_STATES:
                timestamps = [
                    float(event["timestamp"])
                    for event in events
                    if isinstance(event.get("timestamp"), (int, float))
                ]
                job.status = "failed"
                job.message = "interrupted by server restart"
                job.finished_at = max(timestamps, default=job.started_at or job.created_at)
                self._persist(job)

    def submit(
        self,
        project_id: str,
        kind: str,
        command: list[str],
        expected_artifact: str | Path | None = None,
        *,
        job_id: str | None = None,
        initial_events: list[dict[str, object]] | None = None,
    ) -> JobRecord:
        if self._closed:
            raise RuntimeError("job manager is closed")
        if not command:
            raise ValueError("job command cannot be empty")
        job = JobRecord(
            id=job_id or uuid.uuid4().hex,
            project_id=project_id,
            kind=kind,
            command=[str(value) for value in command],
            expected_artifact=str(Path(expected_artifact).expanduser().resolve())
            if expected_artifact
            else None,
        )
        with self._lock:
            if job.id in self._jobs:
                raise ValueError(f"job already exists: {job.id}")
            self._jobs[job.id] = job
            self._events[job.id] = []
            self._persist(job)
            for event in initial_events or []:
                self._append_event(job.id, event)
        self._queue.put(job.id)
        return copy.deepcopy(job)

    def get(self, job_id: str) -> JobRecord:
        with self._lock:
            try:
                return copy.deepcopy(self._jobs[job_id])
            except KeyError as error:
                raise KeyError(f"job not found: {job_id}") from error

    def active(self, project_id: str, kind: str) -> list[JobRecord]:
        with self._lock:
            matches = [
                copy.deepcopy(job)
                for job in self._jobs.values()
                if job.project_id == project_id
                and job.kind == kind
                and job.status not in TERMINAL_STATES
            ]
        return sorted(
            matches,
            key=lambda job: (0 if job.status == "running" else 1, job.created_at, job.id),
        )

    def records(
        self,
        project_id: str | None = None,
        kind: str | None = None,
        statuses: set[str] | None = None,
    ) -> list[JobRecord]:
        with self._lock:
            matches = [
                copy.deepcopy(job)
                for job in self._jobs.values()
                if (project_id is None or job.project_id == project_id)
                and (kind is None or job.kind == kind)
                and (statuses is None or job.status in statuses)
            ]
        return sorted(matches, key=lambda job: (job.created_at, job.id))

    def events(self, job_id: str, after: int = 0) -> list[dict[str, object]]:
        with self._lock:
            if job_id not in self._events:
                raise KeyError(f"job not found: {job_id}")
            return copy.deepcopy(
                [event for event in self._events[job_id] if int(event["sequence"]) > after]
            )

    def timing(self, job_id: str, now: float | None = None) -> dict[str, object]:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"job not found: {job_id}")
            job = copy.deepcopy(self._jobs[job_id])
            events = copy.deepcopy(self._events[job_id])
        return calculate_timing(job, events, now=now)

    def append_event(self, job_id: str, event: dict[str, object]) -> dict[str, object]:
        with self._lock:
            if job_id not in self._events:
                raise KeyError(f"job not found: {job_id}")
            return copy.deepcopy(self._append_event(job_id, event))

    def cancel(self, job_id: str) -> JobRecord:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"job not found: {job_id}")
            if job.status in TERMINAL_STATES:
                return copy.deepcopy(job)
            job.status = "cancelled"
            job.message = "cancelled"
            job.finished_at = time.time()
            process = self._processes.get(job_id)
            self._append_event(job_id, {"type": "cancelled", "message": "cancelled"})
            self._persist(job)
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        return self.get(job_id)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._lock:
            active = [job_id for job_id, job in self._jobs.items() if job.status not in TERMINAL_STATES]
        for job_id in active:
            self.cancel(job_id)
        self._queue.put(None)
        self._thread.join(timeout=3.0)

    def _work(self) -> None:
        while True:
            job_id = self._queue.get()
            if job_id is None:
                return
            with self._lock:
                job = self._jobs[job_id]
                if job.status == "cancelled":
                    continue
                job.status = "running"
                job.started_at = time.time()
                job.message = "running"
                self._persist(job)
            self._run(job_id)

    def _run(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            command = list(job.command)
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            with self._lock:
                self._processes[job_id] = process
            assert process.stdout is not None
            with process.stdout:
                for line in process.stdout:
                    message = line.rstrip()
                    if not message:
                        continue
                    try:
                        event = json.loads(message)
                        if not isinstance(event, dict):
                            event = {"type": "log", "message": message}
                    except json.JSONDecodeError:
                        event = {"type": "log", "message": message}
                    with self._lock:
                        self._append_event(job_id, event)
                        current = self._jobs[job_id]
                        if isinstance(event.get("progress"), (int, float)):
                            current.progress = min(1.0, max(0.0, float(event["progress"])))
                        if event.get("message") is not None:
                            current.message = str(event["message"])
                        self._persist(current)
            return_code = process.wait()
            with self._lock:
                job = self._jobs[job_id]
                job.return_code = return_code
                if job.status == "cancelled":
                    return
                if return_code:
                    raise RuntimeError(f"worker exited with status {return_code}")
                if job.expected_artifact and not Path(job.expected_artifact).is_file():
                    raise RuntimeError(f"expected artifact is missing: {job.expected_artifact}")
                job.status = "succeeded"
                job.progress = 1.0
                job.finished_at = time.time()
                self._persist(job)
        except Exception as error:
            with self._lock:
                job = self._jobs[job_id]
                if job.status != "cancelled":
                    job.status = "failed"
                    job.message = str(error)
                    job.finished_at = time.time()
                    self._append_event(job_id, {"type": "error", "message": str(error)})
                    self._persist(job)
        finally:
            with self._lock:
                self._processes.pop(job_id, None)

    def _append_event(self, job_id: str, event: dict[str, object]) -> dict[str, object]:
        events = self._events[job_id]
        payload = dict(event)
        payload["sequence"] = max((int(item.get("sequence", 0)) for item in events), default=0) + 1
        payload["timestamp"] = time.time()
        events.append(payload)
        directory = self.root / job_id
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "events.ndjson").open("a") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
        return payload

    def _persist(self, job: JobRecord) -> None:
        directory = self.root / job.id
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / "job.json.tmp"
        temporary.write_text(json.dumps(asdict(job), indent=2, sort_keys=True))
        os.replace(temporary, directory / "job.json")
