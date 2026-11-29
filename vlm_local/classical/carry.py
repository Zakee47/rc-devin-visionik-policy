"""Carry heights in metres in the controller's world frame."""
import math
import os
from itertools import product

import numpy as np

from .kinematics import active_embodiment, fk_pose, rot_error, slerp_rot
from .scene_interface import FASTENER_GEOM, FIXTURE_BLOCK_TOP_Z, SEAT_LOCAL_GEOM, TRAY_FLOOR_Z, TRAY_WALL_TOP_Z

CARRY_CLEARANCE_M = 0.010
# Fixture-v3 block, tray floor and three free walls, in fixture coordinates.
_OBSTACLES = np.array([
    ((-0.026, -0.115, 0.0), (0.125, 0.115, FIXTURE_BLOCK_TOP_Z)),
    ((-0.125, -0.115, 0.0), (-0.026, 0.115, TRAY_FLOOR_Z)),
    ((-0.125, -0.115, 0.0), (-0.121, 0.115, TRAY_WALL_TOP_Z)),
    ((-0.121, -0.115, 0.0), (-0.026, -0.111, TRAY_WALL_TOP_Z)),
    ((-0.121, 0.111, 0.0), (-0.026, 0.115, TRAY_WALL_TOP_Z)),
])
_BOX_GRID = np.array(tuple(product((0.0, 0.5, 1.0), repeat=3)))
_RING = np.arange(12) * (2.0 * math.pi / 12)


def safe_carry_enabled() -> bool:
    return os.environ.get("RC_SAFE_CARRY", os.environ.get("RC_LARGE_BOLT_BORE", "1")) == "1"


def bolt_fixture_carry(model: str, seat_id: str) -> bool:
    return model.startswith("bolt") and SEAT_LOCAL_GEOM.get(seat_id, {}).get("kind") in (
        "hole_vertical", "hex_pocket",
    )


def elevated_carry_height(base: float, model: str, mode: str, *, rotate_to_insert: bool = False) -> float:
    bolt = FASTENER_GEOM[model]
    pad_tip = active_embodiment.get().gripper.pad_tip_closed
    if rotate_to_insert:
        # Reserve three quarters of the shank length for tip swing and sliding in the pads.
        drop = pad_tip + 0.75 * bolt["length"]
    elif mode in ("standing", "leaning"):
        drop = pad_tip + bolt["head_height"] + (0.037 if mode == "leaning" else 0.026)
    else:
        drop = pad_tip + 0.007
    # Vertical fixture separation plus 10 mm for tracking lag.
    height = FIXTURE_BLOCK_TOP_Z + drop + 0.020
    return max(base, math.ceil(height / 0.005) * 0.005)


def joint_path(start, waypoints):
    for end in waypoints:
        n = max(1, math.ceil(np.max(np.abs(end - start)) / 0.035))
        for i in range(n):
            yield fk_pose(start + (i / n) * (end - start))
        start = end
    yield fk_pose(start)


def cartesian_path(start, end):
    pos, rot = start
    end_pos, end_rot = end
    n = max(1, math.ceil(max(np.linalg.norm(end_pos - pos) / 0.010,
                             np.linalg.norm(rot_error(rot, end_rot)) / 0.08)))
    for i in range(n + 1):
        t = i / n
        yield pos + t * (end_pos - pos), slerp_rot(rot, end_rot, t)


def _bolt_points(geom, center, axis):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    basis = np.eye(3)[np.argmin(np.abs(axis))]
    u = np.cross(axis, basis)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    ring = np.cos(_RING)[:, None] * u + np.sin(_RING)[:, None] * v
    ring = np.vstack((ring, np.zeros(3)))
    points = []
    head_start = geom["under_head_x"]
    for lo, hi, radius in (
        (geom["tip_x"], head_start, geom["diameter"] / 2.0),
        (head_start, head_start + geom["head_height"], geom["across_flats"] / math.sqrt(3.0)),
    ):
        length = hi - lo
        for x in np.linspace(lo, hi, max(2, math.ceil(length / 0.008) + 1)):
            points.append(center + x * axis + radius * ring)
    return np.concatenate(points)


def _gripper_points(geom):
    gripper = active_embodiment.get().gripper
    half_gap = geom["diameter"] / 2.0
    half_x = gripper.pad_half_width_x
    width = gripper.finger_outer_width
    root, tip = gripper.finger_root_z, gripper.pad_tip_closed
    boxes = [
        gripper.palm_bounds,
        ((-half_x, -half_gap - width, root), (half_x, -half_gap, tip)),
        ((-half_x, half_gap, root), (half_x, half_gap + width, tip)),
    ]
    return np.concatenate([lo + _BOX_GRID * (np.asarray(hi) - lo) for lo, hi in boxes])


def carry_clearance(path, model, part_center, part_axis, fixture_xy, fixture_yaw):
    """Sample the commanded path against the fixture block and tray in the observed fixture frame."""
    geom = FASTENER_GEOM[model]
    part = _bolt_points(geom, part_center, part_axis)
    gripper = _gripper_points(geom)
    points = np.concatenate((part, gripper))
    poses = list(path)
    positions, rotations = zip(*poses)
    world = points @ np.asarray(rotations).transpose(0, 2, 1) + np.asarray(positions)[:, None, :]
    c, s = math.cos(fixture_yaw), math.sin(fixture_yaw)
    local = (world - np.r_[fixture_xy, 0.0]) @ np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))
    if not np.all(np.isfinite(local)):
        raise ValueError("nonfinite carry geometry")
    lo, hi = _OBSTACLES[:, 0], _OBSTACLES[:, 1]
    offset = np.maximum(lo - local[:, :, None, :], local[:, :, None, :] - hi)
    distance = np.linalg.norm(np.maximum(offset, 0.0), axis=-1) + np.minimum(offset.max(axis=-1), 0.0)
    return float(distance[:, :len(part)].min()), float(distance[:, len(part):].min())
