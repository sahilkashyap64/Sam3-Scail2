import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scail_pipeline.models import Annotation, Project
from scail_pipeline.sam import build_sam_request, order_annotations, verify_sam_result
from scail_pipeline.workers.sam3_worker import _initial_prompt, _seed_tracker_from_detection


class FakePredictor:
    def __init__(self):
        self.requests = []

    def handle_request(self, request):
        self.requests.append(request)
        if request["type"] == "reset_session":
            return {"is_success": True}
        mask = np.zeros((1, 4, 4), dtype=bool)
        mask[0, 1:3, 1:3] = True
        return {
            "frame_index": request["frame_index"],
            "outputs": {
                "out_obj_ids": np.array([7]),
                "out_binary_masks": mask,
                "out_probs": np.array([0.9]),
            },
        }


class SamProtocolTests(unittest.TestCase):
    def test_empty_box_propagation_can_seed_tracker_from_detected_mask(self):
        predictor = FakePredictor()
        annotation = {"frame_index": 0, "box": [0.0, 0.0, 1.0, 1.0]}
        detected_id, detected_response = _initial_prompt(
            predictor,
            "session",
            annotation,
            fixed_id=1,
        )
        object_id, _ = _seed_tracker_from_detection(
            predictor,
            "session",
            annotation,
            detected_id,
            detected_response["outputs"],
        )

        self.assertEqual(object_id, 7)
        self.assertEqual(len(predictor.requests), 2)
        confirmation = predictor.requests[1]
        self.assertEqual(confirmation["obj_id"], 7)
        self.assertEqual(confirmation["point_labels"], [1])
        self.assertEqual(len(confirmation["points"]), 1)

    def test_annotations_replay_by_frame_then_creation_order(self):
        annotations = [
            Annotation(role="a", target="video", frame_index=20, order=2, points=[[0.5, 0.5]], labels=[1]),
            Annotation(role="a", target="video", frame_index=0, order=3, points=[[0.4, 0.5]], labels=[1]),
            Annotation(role="a", target="video", frame_index=0, order=1, box=[0.1, 0.1, 0.3, 0.4]),
        ]
        ordered = order_annotations(annotations)
        self.assertEqual([(a.frame_index, a.order) for a in ordered], [(0, 1), (0, 3), (20, 2)])

    def test_build_request_filters_role_and_target(self):
        with tempfile.TemporaryDirectory() as root:
            video = Path(root) / "inputs" / "video.mp4"
            video.parent.mkdir()
            video.write_bytes(b"video")
            project = Project(
                id="a" * 32,
                name="BJJ",
                mode="two",
                roles=["a", "b"],
                video_path=str(video),
                annotations=[
                    Annotation(role="a", target="video", frame_index=0, box=[0.1, 0.1, 0.2, 0.3]),
                    Annotation(role="b", target="video", frame_index=0, box=[0.5, 0.1, 0.2, 0.3]),
                ],
            )
            request = build_sam_request(project, "a", "video", expected_frames=12)
        self.assertEqual(request["role"], "a")
        self.assertEqual(request["target"], "video")
        self.assertEqual(request["expected_frames"], 12)
        self.assertEqual(len(request["annotations"]), 1)
        self.assertTrue(request["output_dir"].endswith("artifacts/sam/video/a"))

    def test_build_request_requires_annotation(self):
        project = Project(id="a" * 32, name="BJJ", mode="single", roles=["subject"])
        with self.assertRaisesRegex(ValueError, "annotation"):
            build_sam_request(project, "subject", "reference", expected_frames=1)

    def test_worker_result_requires_every_expected_frame(self):
        with tempfile.TemporaryDirectory() as root:
            result_path = Path(root) / "result.json"
            result_path.write_text(json.dumps({"frames": [0, 2], "mask_dir": root, "scores": {}}))
            with self.assertRaisesRegex(ValueError, "missing mask frames"):
                verify_sam_result(result_path, expected_frames=3)

    def test_worker_result_accepts_complete_frames_and_files(self):
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            masks = root_path / "masks"
            masks.mkdir()
            for index in range(2):
                (masks / f"{index:06d}.png").write_bytes(b"png")
            result_path = root_path / "result.json"
            result_path.write_text(
                json.dumps({"frames": [0, 1], "mask_dir": str(masks), "scores": {"0": 1.0, "1": 0.8}})
            )
            result = verify_sam_result(result_path, expected_frames=2)
        self.assertEqual(result["frames"], [0, 1])


if __name__ == "__main__":
    unittest.main()
