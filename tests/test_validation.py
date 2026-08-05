import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scail_pipeline.config import Settings
from scail_pipeline.models import Project
from scail_pipeline.validation import validate_dimensions, validate_project


class ValidationTests(unittest.TestCase):
    def test_non_multiple_of_32_blocks_generation(self):
        report = validate_dimensions(833, 480)
        self.assertTrue(report.blocking)
        self.assertTrue(
            any(issue.code == "target_not_multiple_32" and issue.blocking for issue in report.issues)
        )

    def test_valid_dimensions_pass(self):
        self.assertFalse(validate_dimensions(832, 480).blocking)

    def test_max_frames_must_match_vae_temporal_stride(self):
        with tempfile.TemporaryDirectory() as root:
            settings = Settings(data_root=Path(root) / "projects")
            project = Project(id="a" * 32, name="Bad frames", mode="single", roles=["subject"])
            project.generation.max_frames = 64
            report = validate_project(project, settings, check_runtimes=False)
        self.assertTrue(any(issue.code == "max_frames_not_4n_plus_1" for issue in report.issues))

    def test_missing_inputs_and_runtimes_are_blocking(self):
        with tempfile.TemporaryDirectory() as root:
            settings = Settings(
                data_root=Path(root) / "projects",
                sam_python=Path(root) / "missing-sam",
                scail_python=Path(root) / "missing-scail",
                weights_dir=Path(root) / "missing-weights",
                tokenizer_dir=Path(root) / "missing-tokenizer",
            )
            project = Project(id="a" * 32, name="Empty", mode="single", roles=["subject"])
            report = validate_project(project, settings)
        codes = {issue.code for issue in report.issues if issue.blocking}
        self.assertIn("reference_missing", codes)
        self.assertIn("video_missing", codes)
        self.assertIn("sam_runtime_missing", codes)
        self.assertIn("scail_runtime_missing", codes)

    def test_empty_required_reference_role_is_blocking(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            reference = root_path / "reference.png"
            mask = root_path / "reference-mask.png"
            Image.new("RGB", (32, 32), "black").save(reference)
            Image.new("RGB", (32, 32), "black").save(mask)
            settings = Settings(data_root=root_path / "projects")
            project = Project(
                id="a" * 32,
                name="Empty mask",
                mode="single",
                roles=["subject"],
                reference_path=str(reference),
                artifacts={"reference_mask": str(mask)},
            )
            report = validate_project(project, settings, check_runtimes=False)
        self.assertTrue(any(issue.code == "reference_role_empty" for issue in report.issues))


if __name__ == "__main__":
    unittest.main()
