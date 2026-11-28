"""v13 port: constants of the Reality Check v13 cell, from the v13 engine assets.

Sources (contestant pack, engine/rc_engine/): assets/cell/cell.json, cell.py, tasks/tabletop.py,
tasks/fixture.py, assets/fixture/fixture_v3.json (revision 3) and assets/fasteners/manifest.json.

Frame: the upstream code works in a world frame with the table top at z = 0 and the UR base at
the origin (the v1/v2 cell). In v13 the base stands on a pedestal BASE_Z above the table and
`proprio.ee_pos` is reported in the base frame. This port keeps the table at z = 0 (the
simulator's own world frame, cell.py) and moves the robot base to (0, 0, BASE_Z): forward
kinematics, the robot self-mask and `ee_pos` (see `to_policy_obs`) are shifted by BASE_Z. The
base has no rotation, so x, y and every orientation are unchanged.
"""
from __future__ import annotations

import math
from typing import Any

BASE_Z = 0.187  # engine/rc_engine/cell.py:27, derived from cell.json table_z_in_base.

# New pack source: engine/rc_engine/embodiment.py:56-58, 65-66, 78-82, 94.
HOME_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)
TOOL_MOUNT_YAW = 7.0 * math.pi / 8.0
GRIPPER_SPACER_M = 0.0244
GRIPPERFRAME_POS = (0.0, 0.0, 0.100)
GRIPPERFRAME_QUAT = (0.7071, 0.0, 0.0, -0.7071)
WRIST_CAMERA_POS_MOUNT = (0.0140, 0.1103, 0.0649)
WRIST_CAMERA_XYAXES_MOUNT = (-1.0, 0.0, 0.0, 0.0, 0.92388, 0.38268)
GRIPPER_BASE_MOUNT_Z = 0.007  # engine/rc_engine/assets/robotiq_2f140/2f140.xml:68
BRACKET_FLANGE_Z_MM = 6.4
CAMERA_HOUSING_HALF = (0.04475, 0.0125, 0.01535)
BRACKET_PLATE_NORMAL = (0.0, -0.38268, 0.92388)
BRACKET_PLATE_CENTRE = (0.00027, 0.12209, 0.04292 - BRACKET_FLANGE_Z_MM / 1000.0)
CAMERA_HOUSING_POS = tuple(
    c + n * CAMERA_HOUSING_HALF[2]
    for c, n in zip(BRACKET_PLATE_CENTRE, BRACKET_PLATE_NORMAL)
)
TOOL0_TO_GRIPPERFRAME_POS = (
    0.0,
    0.0,
    GRIPPER_SPACER_M + GRIPPER_BASE_MOUNT_Z + GRIPPERFRAME_POS[2],
)

# New pack source: engine/rc_engine/arm_limits.py:49-57.
SAFETY_PLANES = {
    "bottom": (2, -0.20, 1),
    "left": (1, 0.45, -1),
    "right": (1, -0.60, 1),
    "back": (0, -0.50, 1),
    "front": (0, 0.95, -1),
}
BOX_BODIES = (
    "shoulder_link",
    "upper_arm_link",
    "forearm_link",
    "wrist_1_link",
    "wrist_2_link",
    "wrist_3_link",
    "tool0",
)
J1_RANGE = (HOME_Q[0] - math.radians(90.0), HOME_Q[0] + math.radians(90.0))
J3_RANGE = (math.radians(-160.0), math.radians(-30.0))

# Side tripod cameras, nominal poses (cell.json "cameras"); pos converted from base frame to world.
SIDE_CAMERA_FOVY = 54.9
SIDE_CAMERAS: dict[str, tuple[tuple[float, float, float], tuple[float, ...]]] = {
    "left": ((1.0258, 0.3027, 0.0043 + BASE_Z), (-0.57209, 0.82018, -0.00376, -0.09034, -0.05846, 0.99419)),
    "right": ((1.1212, -0.1976, 0.3731 + BASE_Z), (0.43279, 0.90074, -0.03695, -0.59615, 0.3167, 0.73777)),
}
WRIST_CAMERA_FOVY = 61.1  # engine/rc_engine/embodiment.py:75-82 and assets/cell/cell.json

# Table top (cell.json "table": centre (0.621, 0.0361), size 2.5473 x 1.0639 m, yaw 90 deg).
TABLE_X = (0.621 - 0.5 * 1.0639, 0.621 + 0.5 * 1.0639)
TABLE_Y = (0.0361 - 0.5 * 2.5473, 0.0361 + 0.5 * 2.5473)

# Fixture: nominal pose (cell.json "fixture.nominal") and the v3 rev-3 block (115 mm tall).
FIXTURE_ORIGIN_XY = (0.594, 0.009)
FIXTURE_NOMINAL_YAW = math.radians(-90.0)
FIXTURE_BLOCK_TOP_Z = 0.115

# Upstream hard-codes a few table positions (vantage, free spots) for its old layout with the fixture
# at (0.70, 0.10). v13 moves every spawn with the fixture by tabletop.LAYOUT_SHIFT.
FIXTURE_SHIFT = (FIXTURE_ORIGIN_XY[0] - 0.70, FIXTURE_ORIGIN_XY[1] - 0.10)
LAYOUT_SHIFT = (FIXTURE_ORIGIN_XY[0] - 0.66, FIXTURE_ORIGIN_XY[1] - 0.15)

# New pack source: engine/rc_engine/tasks/tabletop.py:189-193.
SPAWN_X = (0.40 + LAYOUT_SHIFT[0], SAFETY_PLANES["front"][1])
SPAWN_Y = (
    max(SAFETY_PLANES["right"][1], -0.42 + LAYOUT_SHIFT[1]),
    0.42 + LAYOUT_SHIFT[1],
)
SPAWN_REACH = 1.05


def to_policy_obs(obs: dict[str, Any]) -> dict[str, Any]:
    """Map a schema-v3 /act envelope onto what the upstream (schema v2) code reads.

    * `proprio.ee_pos` goes from the base frame to the table frame (z + BASE_Z).
    * `goal` is three views in v3; upstream expects one picture from a fixed goal camera that v13
      no longer has, so it is withheld (the vision falls back to its no-goal path: side-camera
      calibration on the table border, then a multi-view fixture fit). The hard-coded planner
      never reads it. The views stay available under `goal_views`.
    """
    out = dict(obs)
    proprio = dict(obs.get("proprio") or {})
    if "ee_pos" in proprio:
        x, y, z = (float(v) for v in proprio["ee_pos"])
        proprio["ee_pos"] = [x, y, z + BASE_Z]
    out["proprio"] = proprio
    out["goal_views"] = obs.get("goal")
    out["goal"] = None
    return out
