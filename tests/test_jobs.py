import json
import sys
import tempfile
import time
import unittest
from dataclasses import asdict
from pathlib import Path

from scail_pipeline.jobs import JobManager
from scail_pipeline.models import JobRecord


class JobManagerTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.manager = JobManager(Path(self.tempdir.name) / "jobs")
        self.worker = Path(__file__).parent / "fixtures" / "job_worker.py"

    def tearDown(self):
        self.manager.close()
        self.tempdir.cleanup()

    def command(self, delay=0.0, message="done"):
        return [sys.executable, str(self.worker), "--delay", str(delay), "--message", message]

    def wait_until(self, predicate, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.01)
        self.fail("condition did not become true")

    def test_jobs_run_one_at_a_time(self):
        first = self.manager.submit("p", "sam", self.command(delay=0.3))
        second = self.manager.submit("p", "scail", self.command())
        self.wait_until(lambda: self.manager.get(first.id).status == "running")
        self.assertEqual(self.manager.get(second.id).status, "queued")
        self.wait_until(lambda: self.manager.get(second.id).status == "succeeded")
        self.assertEqual(self.manager.get(first.id).status, "succeeded")

    def test_active_filters_project_and_kind_with_running_first(self):
        running = self.manager.submit("p", "scail", self.command(delay=2.0))
        queued = self.manager.submit("p", "scail", self.command(delay=2.0))
        self.manager.submit("p", "sam:video:subject", self.command(delay=2.0))
        self.manager.submit("other", "scail", self.command(delay=2.0))
        self.wait_until(lambda: self.manager.get(running.id).status == "running")

        active = self.manager.active("p", "scail")

        self.assertEqual([job.id for job in active], [running.id, queued.id])

    def test_submit_accepts_reserved_job_id(self):
        job = self.manager.submit("p", "scail", self.command(), job_id="reserved")
        self.assertEqual(job.id, "reserved")
        self.assertTrue(
            (Path(self.tempdir.name) / "jobs" / "reserved" / "job.json").is_file()
        )

    def test_cancel_running_job_records_cancelled(self):
        job = self.manager.submit("p", "sam", self.command(delay=2.0))
        self.wait_until(lambda: self.manager.get(job.id).status == "running")
        cancelled = self.manager.cancel(job.id)
        self.assertEqual(cancelled.status, "cancelled")
        self.wait_until(lambda: self.manager.get(job.id).finished_at is not None)
        self.assertEqual(self.manager.get(job.id).status, "cancelled")

    def test_worker_json_events_update_progress(self):
        job = self.manager.submit("p", "sam", self.command(message="ready"))
        self.wait_until(lambda: self.manager.get(job.id).status == "succeeded")
        events = self.manager.events(job.id, after=0)
        self.assertTrue(any(event.get("progress") == 0.25 for event in events))
        self.assertEqual(self.manager.get(job.id).message, "ready")

    def test_completed_jobs_and_events_reload_after_restart(self):
        root = Path(self.tempdir.name) / "reload-jobs"
        manager = JobManager(root)
        job = manager.submit("p", "sam", self.command(message="persisted"))
        self.wait_until(lambda: manager.get(job.id).status == "succeeded")
        manager.close()

        reloaded = JobManager(root)
        try:
            self.assertEqual(reloaded.get(job.id).status, "succeeded")
            self.assertTrue(reloaded.events(job.id))
        finally:
            reloaded.close()

    def test_stale_running_job_becomes_failed_at_last_event(self):
        root = Path(self.tempdir.name) / "stale-jobs"
        directory = root / "stale"
        directory.mkdir(parents=True)
        job = JobRecord(
            id="stale",
            project_id="p",
            kind="scail",
            status="running",
            started_at=100.0,
        )
        (directory / "job.json").write_text(json.dumps(asdict(job)))
        (directory / "events.ndjson").write_text(
            json.dumps({"sequence": 1, "timestamp": 125.0, "type": "log"}) + "\n"
        )

        manager = JobManager(root)
        try:
            recovered = manager.get("stale")
            self.assertEqual(recovered.status, "failed")
            self.assertEqual(recovered.message, "interrupted by server restart")
            self.assertEqual(recovered.finished_at, 125.0)
        finally:
            manager.close()

    def test_timing_events_queries_and_public_append(self):
        job = self.manager.submit(
            "p",
            "scail",
            self.command(delay=0.2),
            initial_events=[
                {
                    "type": "timing",
                    "estimated_total_seconds": 100.0,
                    "history_samples": 2,
                }
            ],
        )

        appended = self.manager.append_event(job.id, {"type": "log", "message": "manual"})

        self.assertEqual(self.manager.events(job.id)[0]["type"], "timing")
        self.assertEqual(self.manager.records(project_id="p", kind="scail")[0].id, job.id)
        self.assertEqual(self.manager.timing(job.id, now=job.created_at + 10)["history_samples"], 2)
        self.assertEqual(appended["sequence"], 2)
        self.assertIn("timestamp", appended)

    def test_missing_expected_artifact_fails_job(self):
        missing = Path(self.tempdir.name) / "missing.mp4"
        job = self.manager.submit("p", "scail", self.command(), expected_artifact=missing)
        self.wait_until(lambda: self.manager.get(job.id).status in {"succeeded", "failed"})
        self.assertEqual(self.manager.get(job.id).status, "failed")
        self.assertIn("artifact", self.manager.get(job.id).message)


if __name__ == "__main__":
    unittest.main()
