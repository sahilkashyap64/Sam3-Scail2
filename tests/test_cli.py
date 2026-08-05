import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.env = dict(os.environ)
        self.env["SAM3_SCAIL_DATA_ROOT"] = str(self.root / "projects")

    def tearDown(self):
        self.tempdir.cleanup()

    def run_cli(self, *arguments):
        return subprocess.run(
            [sys.executable, "-m", "scail_pipeline", *arguments],
            cwd=Path(__file__).parents[1],
            env=self.env,
            text=True,
            capture_output=True,
        )

    def test_module_help_lists_core_commands(self):
        completed = self.run_cli("--help")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for command in ["serve", "create", "inspect", "annotate", "track", "compose", "validate", "command", "generate", "run"]:
            self.assertIn(command, completed.stdout)

    def test_create_and_inspect_json(self):
        created = self.run_cli("--json", "create", "BJJ", "--mode", "two")
        self.assertEqual(created.returncode, 0, created.stderr)
        project = json.loads(created.stdout)
        self.assertEqual(project["roles"], ["a", "b"])

        inspected = self.run_cli("--json", "inspect", project["id"])
        self.assertEqual(inspected.returncode, 0, inspected.stderr)
        self.assertEqual(json.loads(inspected.stdout)["name"], "BJJ")

    def test_human_mode_can_print_dataclass_results(self):
        completed = self.run_cli("create", "Human output")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn('"name": "Human output"', completed.stdout)

    def test_bad_project_returns_nonzero_and_json_error(self):
        completed = self.run_cli("--json", "inspect", "bad")
        self.assertNotEqual(completed.returncode, 0)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["status"], "error")

    def test_doctor_reports_external_runtime_paths(self):
        completed = self.run_cli("--json", "doctor")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertIn("sam_python", payload)
        self.assertIn("scail_python", payload)
        self.assertTrue(payload["ffmpeg"])
        self.assertTrue(payload["ffprobe"])

    def test_configure_updates_resolution_and_sampling(self):
        created = json.loads(self.run_cli("--json", "create", "Configure me").stdout)
        completed = self.run_cli(
            "--json", "configure", created["id"], "--width", "640", "--height", "384",
            "--frames", "9", "--steps", "4", "--prompt", "anime fight",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        generation = json.loads(completed.stdout)["generation"]
        self.assertEqual((generation["target_w"], generation["target_h"]), (640, 384))
        self.assertEqual(generation["max_frames"], 9)
        self.assertEqual(generation["steps"], 4)
        self.assertEqual(generation["prompt"], "anime fight")


if __name__ == "__main__":
    unittest.main()
