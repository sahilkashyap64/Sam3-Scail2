from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
from PIL import Image


BLACK = np.array([0, 0, 0], dtype=np.uint8)
WHITE = np.array([255, 255, 255], dtype=np.uint8)
RED = np.array([255, 0, 0], dtype=np.uint8)
GREEN = np.array([0, 255, 0], dtype=np.uint8)

ROLE_COLORS = {
    "single": {"subject": WHITE},
    "two": {"a": RED, "b": GREEN},
}


def _score_array(score: float | np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    value = np.asarray(score, dtype=np.float32)
    if value.ndim == 0:
        return np.full(shape, float(value), dtype=np.float32)
    if value.shape != shape:
        raise ValueError(f"score shape {value.shape} does not match mask shape {shape}")
    return value


def compose_roles(
    role_masks: Mapping[str, np.ndarray],
    role_scores: Mapping[str, float | np.ndarray],
    mode: str,
) -> np.ndarray:
    if mode not in ROLE_COLORS:
        raise ValueError("mode must be single or two")
    required = list(ROLE_COLORS[mode])
    missing = [role for role in required if role not in role_masks]
    if missing:
        raise ValueError(f"missing role masks: {', '.join(missing)}")
    masks = {role: np.asarray(role_masks[role], dtype=bool) for role in required}
    shape = masks[required[0]].shape
    if len(shape) != 2 or any(mask.shape != shape for mask in masks.values()):
        raise ValueError("all role masks must have the same two-dimensional shape")
    output = np.zeros((*shape, 3), dtype=np.uint8)
    if mode == "single":
        output[masks["subject"]] = WHITE
        return output

    score_a = _score_array(role_scores.get("a", 0.0), shape)
    score_b = _score_array(role_scores.get("b", 0.0), shape)
    a_wins = masks["a"] & (~masks["b"] | (score_a >= score_b))
    b_wins = masks["b"] & ~a_wins
    output[a_wins] = RED
    output[b_wins] = GREEN
    return output


def palette_labels(mask_rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(mask_rgb)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("mask must have RGB channels")
    on = rgb[..., :3] >= 225
    r = on[..., 0].astype(np.uint8)
    g = on[..., 1].astype(np.uint8)
    b = on[..., 2].astype(np.uint8)
    bits = r * 4 + g * 2 + b
    lookup = np.array([0, 4, 3, 7, 2, 6, 5, 1], dtype=np.uint8)
    return lookup[bits]


def role_boolean_masks(mask_rgb: np.ndarray, mode: str) -> dict[str, np.ndarray]:
    labels = palette_labels(mask_rgb)
    if mode == "single":
        return {"subject": labels == 1}
    if mode == "two":
        return {"a": labels == 2, "b": labels == 3}
    raise ValueError("mode must be single or two")


def mask_statistics(mask_rgb: np.ndarray, mode: str) -> dict[str, dict[str, object]]:
    statistics: dict[str, dict[str, object]] = {}
    for role, mask in role_boolean_masks(mask_rgb, mode).items():
        y, x = np.nonzero(mask)
        area = int(mask.sum())
        centroid = [float(x.mean()), float(y.mean())] if area else None
        touches = bool(
            area
            and (mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
        )
        statistics[role] = {
            "area": area,
            "coverage": float(area / mask.size),
            "centroid": centroid,
            "touches_boundary": touches,
        }
    return statistics


def save_composite(
    destination: str | Path,
    role_masks: Mapping[str, np.ndarray],
    role_scores: Mapping[str, float | np.ndarray],
    mode: str,
) -> Path:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(compose_roles(role_masks, role_scores, mode), mode="RGB").save(path)
    return path

