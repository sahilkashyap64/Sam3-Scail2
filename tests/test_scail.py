import tempfile
import unittest
from pathlib import Path

from scail_pipeline.config import Settings
from scail_pipeline.models import GenerationSettings, Project
from scail_pipeline.scail import build_scail_command, value_after, verify_generated_video


class ScailTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        root = Path(self.tempdir.name)
        self.scail_repo = root / "scail"
        (self.scail_repo / "scripts").mkdir(parents=True)
        (self.scail_repo / "scripts" / "generate.py").write_text("print('fake')")
        self.python = root / "python"
        self.python.write_text("")
        self.weights = root / "weights"
        self.tokenizer = root / "tokenizer"
        self.weights.mkdir()
        self.tokenizer.mkdir()
        self.settings = Settings(
            data_root=root / "projects",
            scail_repo=self.scail_repo,
            scail_python=self.python,
            weights_dir=self.weights,
            tokenizer_dir=self.tokenizer,
        )
        project_root = root / "projects" / ("a" * 32)
        inputs = project_root / "inputs"
        artifacts = project_root / "artifacts"
        inputs.mkdir(parents=True)
        artifacts.mkdir()
        paths = {
            "reference": inputs / "reference.png",
            "video": inputs / "video.mp4",
            "reference_mask": artifacts / "reference-mask.png",
            "video_mask": artifacts / "video-mask.mp4",
        }
        for path in paths.values():
            path.write_bytes(b"x")
        self.project = Project(
            id="a" * 32,
            name="BJJ",
            mode="single",
            roles=["subject"],
            reference_path=str(paths["reference"]),
            video_path=str(paths["video"]),
            artifacts={
                "reference_mask": str(paths["reference_mask"]),
                "video_mask": str(paths["video_mask"]),
            },
            generation=GenerationSettings(prompt="anime grappling", target_w=640, target_h=384),
        )

    def tearDown(self):
        self.tempdir.cleanup()

    def test_build_command_contains_four_conditioning_inputs(self):
        command = build_scail_command(self.project, self.settings)
        self.assertEqual(command[0], str(self.settings.scail_python))
        self.assertEqual(value_after(command, "--image"), self.project.reference_path)
        self.assertEqual(value_after(command, "--mask-image"), self.project.artifacts["reference_mask"])
        self.assertEqual(value_after(command, "--pose"), self.project.video_path)
        self.assertEqual(value_after(command, "--mask-video"), self.project.artifacts["video_mask"])
        self.assertEqual(value_after(command, "--target-w"), "640")
        self.assertEqual(value_after(command, "--prompt"), "anime grappling")

    def test_build_command_uses_project_output_path(self):
        command = build_scail_command(self.project, self.settings)
        output = Path(value_after(command, "--save-file"))
        self.assertEqual(output.name, "scail-output.mp4")
        self.assertEqual(output.parent.name, "output")

    def test_invalid_solver_is_rejected(self):
        self.project.generation.solver = "bad"
        with self.assertRaisesRegex(ValueError, "solver"):
            build_scail_command(self.project, self.settings)

    def test_invalid_temporal_frame_count_is_rejected(self):
        self.project.generation.max_frames = 64
        with self.assertRaisesRegex(ValueError, r"4n\+1"):
            build_scail_command(self.project, self.settings)

    def test_verify_generated_video_rejects_missing_output(self):
        with self.assertRaises(FileNotFoundError):
            verify_generated_video(Path(self.tempdir.name) / "missing.mp4")


if __name__ == "__main__":
    unittest.main()
