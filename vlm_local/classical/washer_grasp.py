"""Parallel-jaw rim pickup on the tabletop."""

from dataclasses import dataclass
import os

import numpy as np

from .kinematics import active_embodiment

# (Outer diameter, hole diameter, thickness) from the pack's fasteners/VENDORED.md.
WASHER_GEOMETRY = {
    "washer_m12": (.024, .013, .0025),
    "washer_m16": (.030, .017, .003),
    "washer_m20": (.037, .021, .003),
    "washer_m33": (.060, .034, .005),
}


@dataclass(frozen=True)
class WasherGrasp:
    reach: float
    clearance: float
    close: float
    min_hold: float


def washer_grasp(model: str) -> WasherGrasp | None:
    if os.environ.get("RC_WASHER_SIZE", "1") != "1" or model not in WASHER_GEOMETRY:
        return None
    od, hole, thickness = WASHER_GEOMETRY[model]
    jaws = np.asarray(active_embodiment.get().washer_jaws)
    gap = od - min(thickness, (od - hole) / 2)
    if not jaws[0, 0] <= gap <= jaws[-1, 0]:
        return None
    close, empty, reach = (float(np.interp(gap, jaws[:, 0], values)) for values in jaws[:, 1:].T)
    clearance = .4 * thickness - .00065
    return WasherGrasp(reach, clearance, close, empty + .00035)
