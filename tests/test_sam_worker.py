import unittest

from scail_pipeline.workers.sam3_worker import _initial_prompt


class BoxSensitivePredictor:
    def handle_request(self, request):
        if request.get("bounding_boxes"):
            outputs = {
                "out_obj_ids": [],
                "out_binary_masks": [],
                "out_probs": [],
            }
        elif request.get("text") == "person":
            outputs = {
                "out_obj_ids": [7],
                "out_binary_masks": [[[True, True], [True, False]]],
                "out_probs": [0.9],
            }
        else:
            raise AssertionError(f"unexpected SAM3 request: {request}")
        return {"frame_index": request["frame_index"], "outputs": outputs}


class SamWorkerTests(unittest.TestCase):
    def test_box_with_no_detector_candidate_retries_as_person_text(self):
        annotation = {
            "frame_index": 0,
            "box": [0.01, 0.01, 0.96, 0.98],
            "points": [],
            "labels": [],
            "text": "",
        }

        try:
            object_id, response = _initial_prompt(
                BoxSensitivePredictor(), "session", annotation, fixed_id=1
            )
        except RuntimeError as error:
            self.fail(f"box prompt was not retried: {error}")

        self.assertEqual(object_id, 7)
        self.assertEqual(response["outputs"]["out_obj_ids"], [7])


if __name__ == "__main__":
    unittest.main()
