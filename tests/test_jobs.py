import sys
import tempfile
import time
import unittest
from pathlib import Path

from scail_pipeline.jobs import JobManager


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

    def test_missing_expected_artifact_fails_job(self):
        missing = Path(self.tempdir.name) / "missing.mp4"
        job = self.manager.submit("p", "scail", self.command(), expected_artifact=missing)
        self.wait_until(lambda: self.manager.get(job.id).status in {"succeeded", "failed"})
        self.assertEqual(self.manager.get(job.id).status, "failed")
        self.assertIn("artifact", self.manager.get(job.id).message)


if __name__ == "__main__":
    unittest.main()
