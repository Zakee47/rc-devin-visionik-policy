"""Eval-only mapping from simulator poses to the organiser scene-estimate schema."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def part_truth_to_estimate(
    name: str,
    part_id: str,
    shape: str,
    position: np.ndarray,
    rotation: np.ndarray,
    role: str,
) -> dict[str, Any]:
    position = np.asarray(position, dtype=float).reshape(3)
    rotation = np.asarray(rotation, dtype=float).reshape(3, 3)
    if shape == "bolt":
        axis = rotation[:, 0]
        yaw = math.atan2(float(axis[1]), float(axis[0]))
        vertical = abs(float(axis[2]))
        pose = "standing" if vertical >= 0.85 else "leaning" if vertical >= 0.25 else "lying"
    else:
        axis = rotation[:, 2]
        yaw = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
        if shape == "nut":
            vertical = abs(float(axis[2]))
            pose = "on_edge" if vertical < 0.65 or (position[2] > 0.0195 and vertical < 0.88) else "lying"
        else:
            pose = "lying"
    return {
        "part_name": name,
        "kind": part_id,
        "shape": shape,
        "position": position.tolist(),
        "axis": axis.tolist(),
        "yaw": float(yaw),
        "pose": pose,
        "confidence": 1.0,
        "role": role,
    }
