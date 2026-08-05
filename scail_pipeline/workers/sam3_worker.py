from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image


def emit(event_type: str, **payload: object) -> None:
    print(json.dumps({"type": event_type, **payload}), flush=True)


def _outputs(response: dict[str, object]) -> dict[str, object]:
    outputs = response.get("outputs")
    if not isinstance(outputs, dict):
        raise RuntimeError("SAM3 response did not contain outputs")
    return outputs


def _candidate_id(outputs: dict[str, object], annotation: dict[str, object]) -> int:
    ids = np.asarray(outputs.get("out_obj_ids", []), dtype=np.int64)
    masks = np.asarray(outputs.get("out_binary_masks", []), dtype=bool)
    scores = np.asarray(outputs.get("out_probs", np.zeros(len(ids))), dtype=np.float32)
    if not len(ids) or masks.ndim != 3:
        raise RuntimeError("SAM3 found no selectable object for the initial prompt")
    ranking = scores.astype(np.float64)
    box = annotation.get("box")
    if box:
        x, y, width, height = [float(value) for value in box]
        h, w = masks.shape[1:]
        x0, y0 = max(0, int(x * w)), max(0, int(y * h))
        x1, y1 = min(w, int(np.ceil((x + width) * w))), min(h, int(np.ceil((y + height) * h)))
        box_area = max(1, (x1 - x0) * (y1 - y0))
        for index, mask in enumerate(masks):
            intersection = int(mask[y0:y1, x0:x1].sum())
            union = int(mask.sum()) + box_area - intersection
            ranking[index] += 10.0 * intersection / max(1, union)
    points = annotation.get("points") or []
    labels = annotation.get("labels") or []
    for point, label in zip(points, labels):
        if int(label) != 1:
            continue
        px = min(masks.shape[2] - 1, max(0, int(float(point[0]) * masks.shape[2])))
        py = min(masks.shape[1] - 1, max(0, int(float(point[1]) * masks.shape[1])))
        ranking += masks[:, py, px].astype(np.float64) * 20.0
    return int(ids[int(np.argmax(ranking))])


def _mask_and_score(outputs: dict[str, object], object_id: int) -> tuple[np.ndarray | None, float]:
    ids = np.asarray(outputs.get("out_obj_ids", []), dtype=np.int64)
    positions = np.flatnonzero(ids == object_id)
    if not len(positions):
        return None, 0.0
    index = int(positions[0])
    masks = np.asarray(outputs.get("out_binary_masks", []), dtype=bool)
    scores = np.asarray(outputs.get("out_probs", []), dtype=np.float32)
    score = float(scores[index]) if index < len(scores) else 0.0
    return masks[index], score


def _object_ids(outputs: dict[str, object]) -> list[int]:
    return [int(value) for value in np.asarray(outputs.get("out_obj_ids", []), dtype=np.int64)]


def _confirmation_point(outputs: dict[str, object], object_id: int) -> list[float]:
    mask, _ = _mask_and_score(outputs, object_id)
    if mask is None or not mask.any():
        raise RuntimeError("SAM3 initial object has an empty mask")
    coordinates = np.argwhere(mask)
    center = coordinates.mean(axis=0)
    row, column = coordinates[int(np.argmin(np.square(coordinates - center).sum(axis=1)))]
    height, width = mask.shape
    return [(float(column) + 0.5) / width, (float(row) + 0.5) / height]


def _seed_tracker_from_detection(
    predictor,
    session_id: str,
    annotation: dict[str, object],
    object_id: int,
    outputs: dict[str, object],
):
    points = annotation.get("points") or [_confirmation_point(outputs, object_id)]
    labels = annotation.get("labels") or [1]
    response = predictor.handle_request(
        request={
            "type": "add_prompt",
            "session_id": session_id,
            "frame_index": int(annotation["frame_index"]),
            "points": points,
            "point_labels": labels,
            "obj_id": object_id,
        }
    )
    return object_id, response


def _initial_prompt(predictor, session_id: str, annotation: dict[str, object], fixed_id: int):
    text = str(annotation.get("text") or "") or None
    box = annotation.get("box")
    points = annotation.get("points") or []
    labels = annotation.get("labels") or []
    if text or box:
        request = {
            "type": "add_prompt",
            "session_id": session_id,
            "frame_index": int(annotation["frame_index"]),
            "text": text,
        }
        if box:
            request["bounding_boxes"] = [box]
            request["bounding_box_labels"] = [1]
        response = predictor.handle_request(request=request)
        outputs = _outputs(response)
        ids = np.asarray(outputs.get("out_obj_ids", []), dtype=np.int64)
        masks = np.asarray(outputs.get("out_binary_masks", []), dtype=bool)
        if box and (not len(ids) or masks.ndim != 3):
            fallback_text = text or "person"
            emit(
                "progress",
                progress=0.03,
                message=f"box detector found nothing; retrying with text '{fallback_text}'",
            )
            response = predictor.handle_request(
                request={
                    "type": "add_prompt",
                    "session_id": session_id,
                    "frame_index": int(annotation["frame_index"]),
                    "text": fallback_text,
                }
            )
            outputs = _outputs(response)
        object_id = _candidate_id(outputs, annotation)
        return object_id, response
    if not points:
        raise ValueError("initial annotation needs text, a box, or points")
    response = predictor.handle_request(
        request={
            "type": "add_prompt",
            "session_id": session_id,
            "frame_index": int(annotation["frame_index"]),
            "points": points,
            "point_labels": labels,
            "obj_id": fixed_id,
        }
    )
    return fixed_id, response


def run(request: dict[str, object]) -> Path:
    sam_repo = Path(str(request["sam_repo"]))
    sys.path.insert(0, str(sam_repo))
    from sam3.model_builder import build_sam3_video_predictor

    annotations = list(request["annotations"])
    if not annotations:
        raise ValueError("SAM request has no annotations")
    expected_frames = int(request["expected_frames"])
    output_dir = Path(str(request["output_dir"]))
    mask_dir = output_dir / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    for old_frame in mask_dir.glob("*.png"):
        old_frame.unlink()

    emit("progress", progress=0.01, message="loading SAM3")
    predictor = build_sam3_video_predictor()
    session_id = None
    try:
        started = predictor.handle_request(
            request={"type": "start_session", "resource_path": str(request["resource_path"])}
        )
        session_id = started["session_id"]
        fixed_id = 2 if request["role"] == "b" else 1
        object_id, response = _initial_prompt(predictor, session_id, annotations[0], fixed_id)
        initial_outputs = _outputs(response)
        detector_outputs = initial_outputs
        emit(
            "progress",
            progress=0.04,
            message=f"selected object {object_id}; initial objects {_object_ids(initial_outputs)}",
        )
        frame_outputs: dict[int, dict[str, object]] = {
            int(response["frame_index"]): initial_outputs
        }
        for annotation in annotations[1:]:
            if annotation.get("box") or annotation.get("text"):
                raise ValueError("only the first prompt may use a box or text; use clicks for corrections")
            response = predictor.handle_request(
                request={
                    "type": "add_prompt",
                    "session_id": session_id,
                    "frame_index": int(annotation["frame_index"]),
                    "points": annotation.get("points") or [],
                    "point_labels": annotation.get("labels") or [],
                    "obj_id": object_id,
                }
            )
            frame_outputs[int(response["frame_index"])] = _outputs(response)

        if request["target"] == "video":
            start_frame = int(annotations[-1]["frame_index"])
            for item in predictor.handle_stream_request(
                request={
                    "type": "propagate_in_video",
                    "session_id": session_id,
                    "propagation_direction": "both",
                    "start_frame_index": start_frame,
                    "max_frame_num_to_track": expected_frames,
                }
            ):
                index = int(item["frame_index"])
                if 0 <= index < expected_frames:
                    frame_outputs[index] = _outputs(item)
                    emit(
                        "progress",
                        progress=0.05 + 0.85 * len(frame_outputs) / expected_frames,
                        message=f"tracked frame {index + 1}/{expected_frames}",
                    )

        available_masks: dict[int, np.ndarray] = {}
        frame_scores: dict[int, float] = {}
        shape = None
        for index, outputs in frame_outputs.items():
            mask, score = _mask_and_score(outputs, object_id)
            if mask is not None:
                available_masks[index] = mask
                frame_scores[index] = score
                shape = mask.shape
        if shape is None and request["target"] == "video" and (
            annotations[0].get("box") or annotations[0].get("text")
        ):
            emit(
                "progress",
                progress=0.75,
                message="detector track was empty; locking the selected mask and retrying",
            )
            object_id, response = _seed_tracker_from_detection(
                predictor,
                session_id,
                annotations[0],
                object_id,
                detector_outputs,
            )
            frame_outputs = {int(response["frame_index"]): _outputs(response)}
            for item in predictor.handle_stream_request(
                request={
                    "type": "propagate_in_video",
                    "session_id": session_id,
                    "propagation_direction": "both",
                    "start_frame_index": int(annotations[0]["frame_index"]),
                    "max_frame_num_to_track": expected_frames,
                }
            ):
                index = int(item["frame_index"])
                if 0 <= index < expected_frames:
                    frame_outputs[index] = _outputs(item)
            available_masks = {}
            frame_scores = {}
            for index, outputs in frame_outputs.items():
                mask, score = _mask_and_score(outputs, object_id)
                if mask is not None:
                    available_masks[index] = mask
                    frame_scores[index] = score
                    shape = mask.shape
        if shape is None:
            observed_ids = sorted(
                {value for outputs in frame_outputs.values() for value in _object_ids(outputs)}
            )
            raise RuntimeError(
                f"selected SAM3 object {object_id} has no masks; observed objects {observed_ids}"
            )
        known_frames = sorted(available_masks)
        for index in range(expected_frames):
            if index in frame_outputs:
                mask, score = _mask_and_score(frame_outputs[index], object_id)
                if mask is None:
                    mask = np.zeros(shape, dtype=bool)
                    score = 0.0
            else:
                nearest = min(known_frames, key=lambda known: abs(known - index))
                mask = available_masks[nearest]
                score = frame_scores[nearest]
            Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(
                mask_dir / f"{index:06d}.png"
            )
            frame_scores[index] = float(score)

        result = {
            "frames": list(range(expected_frames)),
            "mask_dir": str(mask_dir),
            "scores": {str(index): frame_scores[index] for index in range(expected_frames)},
            "object_id": object_id,
            "role": request["role"],
            "target": request["target"],
        }
        result_path = output_dir / "result.json"
        result_path.write_text(json.dumps(result, indent=2, sort_keys=True))
        emit("result", progress=1.0, message="SAM3 masks ready", path=str(result_path))
        return result_path
    finally:
        if session_id is not None:
            predictor.handle_request(request={"type": "close_session", "session_id": session_id})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    try:
        request = json.loads(Path(args.request).read_text())
        run(request)
        return 0
    except Exception as error:
        emit("error", message=str(error), traceback=traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
