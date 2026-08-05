import tempfile
import unittest
from pathlib import Path

from scail_pipeline.config import Settings
from scail_pipeline.models import Annotation
from scail_pipeline.store import ProjectStore


class ProjectStoreTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.settings = Settings(data_root=self.root / "projects")
        self.store = ProjectStore(self.settings)
        self.reference_a = self.root / "reference-a.png"
        self.reference_b = self.root / "reference-b.png"
        self.video_a = self.root / "video-a.mp4"
        self.video_b = self.root / "video-b.mp4"
        for path, payload in (
            (self.reference_a, b"image-a"),
            (self.reference_b, b"image-b"),
            (self.video_a, b"video-a"),
            (self.video_b, b"video-b"),
        ):
            path.write_bytes(payload)

    def tearDown(self):
        self.tempdir.cleanup()

    def test_create_round_trips_project(self):
        created = self.store.create("BJJ Test", "two")
        loaded = self.store.get(created.id)
        self.assertEqual(loaded.name, "BJJ Test")
        self.assertEqual(loaded.mode, "two")
        self.assertEqual(loaded.roles, ["a", "b"])

    def test_replacing_video_invalidates_only_video_dependencies(self):
        project = self.store.create("BJJ", "two")
        project = self.store.ingest_file(project.id, "reference", self.reference_a)
        project = self.store.ingest_file(project.id, "video", self.video_a)
        project.artifacts = {
            "reference_mask": "keep.png",
            "video_role_a": "old-a",
            "video_mask": "old.mp4",
            "preview": "old-preview.mp4",
            "validation": "validation.json",
            "output": "old-out.mp4",
        }
        project.annotations = [
            Annotation(role="a", target="reference", frame_index=0, points=[[0.5, 0.5]], labels=[1]),
            Annotation(role="a", target="video", frame_index=0, points=[[0.5, 0.5]], labels=[1]),
        ]
        self.store.save(project)

        updated = self.store.ingest_file(project.id, "video", self.video_b)

        self.assertEqual(updated.artifacts["reference_mask"], "keep.png")
        self.assertNotIn("video_mask", updated.artifacts)
        self.assertNotIn("output", updated.artifacts)
        self.assertEqual([a.target for a in updated.annotations], ["reference"])

    def test_replacing_reference_keeps_video_track_but_invalidates_output(self):
        project = self.store.create("BJJ", "single")
        project = self.store.ingest_file(project.id, "reference", self.reference_a)
        project.artifacts = {
            "reference_mask": "old.png",
            "video_role_subject": "keep-track",
            "video_mask": "keep-mask.mp4",
            "output": "old-out.mp4",
        }
        self.store.save(project)

        updated = self.store.ingest_file(project.id, "reference", self.reference_b)

        self.assertNotIn("reference_mask", updated.artifacts)
        self.assertEqual(updated.artifacts["video_mask"], "keep-mask.mp4")
        self.assertNotIn("output", updated.artifacts)

    def test_annotation_coordinates_must_be_normalized(self):
        with self.assertRaisesRegex(ValueError, "normalized"):
            Annotation(
                role="a",
                target="video",
                frame_index=0,
                points=[[1.2, 0.5]],
                labels=[1],
            )

    def test_project_id_cannot_escape_data_root(self):
        with self.assertRaisesRegex(ValueError, "project id"):
            self.store.get("../outside")


if __name__ == "__main__":
    unittest.main()
