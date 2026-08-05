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

    def test_bad_project_returns_nonzero_and_json_error(self):
        completed = self.run_cli("--json", "inspect", "bad")
        self.assertNotEqual(completed.returncode, 0)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["status"], "error")


if __name__ == "__main__":
    unittest.main()
