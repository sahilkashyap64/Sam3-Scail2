import sys
import json
import tempfile
import time
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np

warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient` is deprecated.*")

from fastapi.testclient import TestClient
from PIL import Image

from scail_pipeline.api import create_app
from scail_pipeline.config import Settings
from scail_pipeline.media import encode_mask_video
from scail_pipeline.models import ValidationReport


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.settings = Settings(data_root=self.root / "projects")
        self.app = create_app(self.settings)
        self.client_context = TestClient(self.app)
        self.client = self.client_context.__enter__()
        self.job_worker = Path(__file__).parent / "fixtures" / "job_worker.py"
        self.reference = self.root / "reference.png"
        Image.new("RGB", (64, 32), "navy").save(self.reference)
        frames = self.root / "video-frames"
        frames.mkdir()
        for index in range(2):
            Image.new("RGB", (64, 32), (20 + index, 30, 40)).save(frames / f"{index:06d}.png")
        self.video = self.root / "video.mp4"
        encode_mask_video(frames, 8.0, self.video)

    def tearDown(self):
        self.client_context.__exit__(None, None, None)
        self.tempdir.cleanup()

    def create_project(self, mode="single"):
        response = self.client.post("/api/projects", json={"name": "BJJ", "mode": mode})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def wait_until(self, predicate, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.01)
        self.fail("condition did not become true")

    def generation_command(self, output: Path):
        return [
            "python",
            "generate.py",
            "--prompt",
            "anime person",
            "--sample-solver",
            "dpm++",
            "--sample-steps",
            "16",
            "--sample-shift",
            "5.0",
            "--sample-guide-scale",
            "5.0",
            "--target-w",
            "480",
            "--target-h",
            "832",
            "--max-frames",
            "61",
            "--segment-len",
            "81",
            "--segment-overlap",
            "5",
            "--base-seed",
            "42",
            "--save-file",
            str(output),
        ]

    def test_generate_rejects_duplicate_with_active_job_and_settings(self):
        project = self.create_project()
        jobs = self.app.state.jobs
        blocker = jobs.submit(
            "blocker",
            "sam",
            [sys.executable, str(self.job_worker), "--delay", "10"],
        )
        self.wait_until(lambda: jobs.get(blocker.id).status == "running")
        command = self.generation_command(self.root / "output.mp4")
        with patch(
            "scail_pipeline.api.validate_project", return_value=ValidationReport()
        ), patch("scail_pipeline.api.build_scail_command", return_value=command):
            first = self.client.post(f"/api/projects/{project['id']}/generate")
            second = self.client.post(f"/api/projects/{project['id']}/generate")

        self.assertEqual(first.status_code, 202)
        self.assertEqual(second.status_code, 409)
        detail = second.json()["detail"]
        self.assertEqual(detail["code"], "active_generation")
        self.assertEqual(detail["details"]["active_job"]["id"], first.json()["id"])
        self.assertEqual(detail["details"]["settings"]["target_w"], 480)
        self.assertEqual(len(jobs.active(project["id"], "scail")), 1)
        request_path = Path(first.json()["command"][-1])
        self.assertEqual(request_path.stem, first.json()["id"])
        self.assertTrue(request_path.is_file())

    def test_generate_overwrite_replaces_only_same_project_scail_jobs(self):
        project = self.create_project()
        jobs = self.app.state.jobs
        blocker = jobs.submit(
            "blocker",
            "sam",
            [sys.executable, str(self.job_worker), "--delay", "10"],
        )
        self.wait_until(lambda: jobs.get(blocker.id).status == "running")
        command = self.generation_command(self.root / "output.mp4")
        with patch(
            "scail_pipeline.api.validate_project", return_value=ValidationReport()
        ), patch("scail_pipeline.api.build_scail_command", return_value=command):
            old_response = self.client.post(f"/api/projects/{project['id']}/generate")
            old_scail = old_response.json()
            sam_job = jobs.submit(project["id"], "sam:video:subject", ["unused"])
            other_scail = jobs.submit("other", "scail", ["unused"])
            replacement = self.client.post(
                f"/api/projects/{project['id']}/generate?overwrite=true"
            )

        self.assertEqual(replacement.status_code, 202, replacement.text)
        self.assertEqual(jobs.get(old_scail["id"]).status, "cancelled")
        self.assertEqual(jobs.get(sam_job.id).status, "queued")
        self.assertEqual(jobs.get(other_scail.id).status, "queued")
        self.assertEqual(len(jobs.active(project["id"], "scail")), 1)
        self.assertNotEqual(old_scail["command"][-1], replacement.json()["command"][-1])

    def test_job_detail_includes_timing(self):
        jobs = self.app.state.jobs
        job = jobs.submit(
            "project",
            "sam",
            [sys.executable, str(self.job_worker), "--delay", "10"],
        )
        self.wait_until(lambda: jobs.get(job.id).status == "running")

        payload = self.client.get(f"/api/jobs/{job.id}").json()

        self.assertIn("timing", payload)
        self.assertGreaterEqual(payload["timing"]["elapsed_seconds"], 0)

    def test_latest_generation_returns_newest_project_scail_job(self):
        project = self.create_project()
        jobs = self.app.state.jobs
        older = jobs.submit(project["id"], "scail", [sys.executable, str(self.job_worker)])
        newer = jobs.submit(project["id"], "scail", [sys.executable, str(self.job_worker)])
        self.wait_until(lambda: jobs.get(newer.id).status == "succeeded")

        response = self.client.get(f"/api/projects/{project['id']}/generations/latest")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["id"], newer.id)
        self.assertIn("timing", response.json())

    def test_latest_generation_prefers_success_over_newer_cancelled_duplicate(self):
        project = self.create_project()
        jobs = self.app.state.jobs
        succeeded = jobs.submit(project["id"], "scail", [sys.executable, str(self.job_worker)])
        self.wait_until(lambda: jobs.get(succeeded.id).status == "succeeded")
        cancelled = jobs.submit(project["id"], "scail", [sys.executable, str(self.job_worker)])
        jobs.cancel(cancelled.id)

        response = self.client.get(f"/api/projects/{project['id']}/generations/latest")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["id"], succeeded.id)

    def test_generate_uses_completed_history_for_initial_estimate(self):
        project = self.create_project()
        jobs = self.app.state.jobs
        history_request = self.root / "history-request.json"
        history_request.write_text(json.dumps({"command": self.generation_command(self.root / "old.mp4")}))
        historical = jobs.submit(
            project["id"],
            "scail",
            [sys.executable, str(self.job_worker), "--request", str(history_request)],
        )
        self.wait_until(lambda: jobs.get(historical.id).status == "succeeded")
        blocker = jobs.submit(
            "blocker",
            "sam",
            [sys.executable, str(self.job_worker), "--delay", "10"],
        )
        self.wait_until(lambda: jobs.get(blocker.id).status == "running")
        command = self.generation_command(self.root / "output.mp4")

        with patch(
            "scail_pipeline.api.validate_project", return_value=ValidationReport()
        ), patch("scail_pipeline.api.build_scail_command", return_value=command):
            response = self.client.post(f"/api/projects/{project['id']}/generate")

        self.assertEqual(response.status_code, 202, response.text)
        timing = response.json()["timing"]
        self.assertGreater(timing["estimated_total_seconds"], 0)
        self.assertEqual(timing["history_samples"], 1)

    def test_create_upload_annotate_and_fetch_frame(self):
        project = self.create_project()
        with self.reference.open("rb") as image:
            response = self.client.post(
                f"/api/projects/{project['id']}/reference", files={"file": ("anime.png", image, "image/png")}
            )
        self.assertEqual(response.status_code, 200, response.text)
        with self.video.open("rb") as video:
            response = self.client.post(
                f"/api/projects/{project['id']}/video", files={"file": ("drive.mp4", video, "video/mp4")}
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["video_info"]["frame_count"], 2)

        annotation = {
            "role": "subject",
            "target": "video",
            "frame_index": 0,
            "points": [[0.5, 0.5]],
            "labels": [1],
        }
        response = self.client.post(f"/api/projects/{project['id']}/annotations", json=annotation)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(response.json()["annotations"]), 1)

        response = self.client.get(f"/api/projects/{project['id']}/frames/1")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["content-type"], "image/png")

    def test_bad_annotation_returns_structured_error(self):
        project = self.create_project(mode="two")
        response = self.client.post(
            f"/api/projects/{project['id']}/annotations",
            json={"role": "a", "target": "video", "frame_index": 0, "points": [[2, 0.5]], "labels": [1]},
        )
        self.assertEqual(response.status_code, 422)
        payload = response.json()["detail"]
        self.assertEqual(payload["code"], "invalid_annotation")

    def test_unknown_role_is_rejected(self):
        project = self.create_project()
        response = self.client.post(
            f"/api/projects/{project['id']}/annotations",
            json={"role": "b", "target": "reference", "frame_index": 0, "box": [0.1, 0.1, 0.2, 0.2]},
        )
        self.assertEqual(response.status_code, 422)

    def test_list_projects_contains_created_project(self):
        project = self.create_project()
        response = self.client.get("/api/projects")
        self.assertEqual(response.status_code, 200)
        self.assertEqual([item["id"] for item in response.json()], [project["id"]])

    def test_reference_correction_keeps_completed_video_masks(self):
        created = self.create_project()
        store = self.app.state.store
        project = store.get(created["id"])
        project.artifacts = {
            "reference_role_subject": "old-reference-result",
            "reference_mask": "old-reference-mask",
            "video_role_subject": "keep-video-result",
            "video_mask": "keep-video-mask",
            "preview": "keep-preview",
            "output": "old-output",
        }
        store.save(project)
        response = self.client.post(
            f"/api/projects/{created['id']}/annotations",
            json={"role": "subject", "target": "reference", "frame_index": 0, "points": [[0.5, 0.5]], "labels": [1]},
        )
        artifacts = response.json()["artifacts"]
        self.assertNotIn("reference_mask", artifacts)
        self.assertNotIn("reference_role_subject", artifacts)
        self.assertEqual(artifacts["video_mask"], "keep-video-mask")
        self.assertEqual(artifacts["preview"], "keep-preview")
        self.assertNotIn("output", artifacts)


if __name__ == "__main__":
    unittest.main()
