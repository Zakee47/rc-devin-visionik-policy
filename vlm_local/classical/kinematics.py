"""Exact pure-NumPy UR12e + Robotiq 2F-140 forward kinematics, analytic Jacobian,
capsule clearance checks, and bounded damped least-squares IK.

Derived directly from the public participant kit UR12e model (ur12e.xml,
embodiment.py, 2f140.xml). Uses only NumPy and math (no MuJoCo at policy runtime).
"""
from __future__ import annotations

import math
from contextvars import ContextVar
from dataclasses import dataclass, field

import numpy as np

from . import v13_cell as V13
from .v13_cell import BASE_Z  # v13 port

NUM_JOINTS = 6

# New-pack engine/rc_engine/embodiment.py:94; also docs/api.md:172-174.
HOME_Q = np.array(V13.HOME_Q, dtype=np.float64)

# Protocol limits (docs/api.md, RULES.md)
PROTOCOL_JOINT_LO = np.array(
    [-6.28319, -6.28319, -2.792526803190927, -6.28319, -6.28319, -6.28319], dtype=np.float64
)
PROTOCOL_JOINT_HI = np.array(
    [6.28319, 6.28319, 2.792526803190927, 6.28319, 6.28319, 6.28319], dtype=np.float64
)
PROTOCOL_MAX_DELTA = 0.05

# Conservative internal bounds to guarantee zero runner clamps (RULES.md float32 margin note)
SAFE_STEP_LIMIT = 0.0495
IK_JOINT_LO = np.array([-6.22, -6.22, -2.75, -6.22, -6.22, -6.22], dtype=np.float64)
IK_JOINT_HI = np.array([6.22, 6.22, 2.75, 6.22, 6.22, 6.22], dtype=np.float64)
_JOINT_MARGIN_RAD = math.radians(3.0)
IK_JOINT_LO[0] = V13.J1_RANGE[0] + _JOINT_MARGIN_RAD
IK_JOINT_HI[0] = V13.J1_RANGE[1] - _JOINT_MARGIN_RAD
IK_JOINT_LO[2] = V13.J3_RANGE[0] + _JOINT_MARGIN_RAD
IK_JOINT_HI[2] = V13.J3_RANGE[1] - _JOINT_MARGIN_RAD
UNLEAN_APPROACH_J3_MIN = math.radians(-156.0)

TOOL0_SPEED_LIMIT_M_S = 0.35
CONTROL_PERIOD_S = 0.05
SAFETY_BOX_MARGIN_M = 0.02

# Known Robotiq 2F-140 linkage pad tip reach along gripperframe +Z as a function of inner gap.
# Derived from public 2f140.xml linkage geometry:
#   gap ~0.6mm (closed) -> 0.1381 m
#   gap 16mm (M16 bolt) -> 0.1377 m
#   gap 26mm (M30 nut edge) -> 0.1372 m
#   gap 30mm (M30 bolt) -> 0.1369 m
#   gap 46mm (M30 nut flat) -> 0.1353 m
#   gap 62mm (M30 washer) -> 0.1329 m
#   gap 88mm (open ~0.72) -> 0.1275 m
PAD_TIP_CLOSED = 0.1381
PAD_TIP_BOLT_M16 = 0.1377
PAD_TIP_BOLT_M24 = 0.1373
PAD_TIP_BOLT_M30 = 0.1369
PAD_TIP_NUT_FLAT = 0.1353
PAD_TIP_NUT_EDGE = 0.1372
PAD_TIP_WASHER = 0.1329
PAD_HALF_WIDTH_X = 0.0135

@dataclass(frozen=True)
class GripperGeometry:
    model: str = "robotiq_2f140"
    pad_tip_closed: float = PAD_TIP_CLOSED
    pad_tip_bolt_m16: float = PAD_TIP_BOLT_M16
    pad_tip_bolt_m24: float = PAD_TIP_BOLT_M24
    pad_tip_bolt_m30: float = PAD_TIP_BOLT_M30
    pad_tip_nut_flat: float = PAD_TIP_NUT_FLAT
    pad_tip_washer: float = PAD_TIP_WASHER
    pad_half_width_x: float = PAD_HALF_WIDTH_X
    insertion_pad_half_y: float = 0.012
    held_bolt_offset_z: tuple[float, float] = (0.120, 0.138)
    palm_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (-0.030, -0.058, -0.012), (0.030, 0.058, 0.064),
    )
    finger_root_z: float = 0.064
    finger_outer_width: float = 0.016


ROBOTIQ_2F140 = GripperGeometry()

# (Unloaded jaw gap in m, target opening, unloaded readback, deepest pad in m).
# Both published embodiments use this 2F-140 linkage and the same gripperframe.
_2F140_WASHER_JAWS = (
    (.021, .26514, .26203, .13746),
    (.027, .30326, .30015, .13708),
    (.034, .34802, .34491, .13652),
)

def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion (w, x, y, z) to 3x3 rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion (w, x, y, z) with w >= 0."""
    R = np.asarray(R, dtype=np.float64)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n > 1e-12:
        q /= n
    if q[0] < 0.0:
        q = -q
    return q


def _rot_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def nearest_pi_yaw(target_yaw: float, ref_yaw: float) -> float:
    """Return target_yaw or target_yaw + pi (wrapped), whichever is closer to ref_yaw."""
    d0 = abs(wrap_angle(target_yaw - ref_yaw))
    d1 = abs(wrap_angle(target_yaw + math.pi - ref_yaw))
    return wrap_angle(target_yaw) if d0 <= d1 else wrap_angle(target_yaw + math.pi)


def closest_hex_yaw(current_yaw: float, target_mod60: float) -> float:
    """Return angle congruent to target_mod60 (mod pi/3) closest to current_yaw."""
    step = math.pi / 3.0
    k = round((current_yaw - target_mod60) / step)
    return target_mod60 + k * step


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("cannot normalize zero vector")
    return v / n


def rot_error(r_cur: np.ndarray, r_des: np.ndarray) -> np.ndarray:
    """World-frame axis-angle rotation vector rotating r_cur onto r_des."""
    r_err = r_des @ r_cur.T
    q = mat_to_quat(r_err)
    sin_half = float(np.linalg.norm(q[1:4]))
    if sin_half < 1e-11:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(sin_half, float(q[0]))
    return (angle / sin_half) * q[1:4]


def axis_angle_to_mat(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix for unit axis and angle (rad)."""
    ax = normalize(axis)
    c, s = math.cos(angle), math.sin(angle)
    kx, ky, kz = ax
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def slerp_rot(r0: np.ndarray, r1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between two 3x3 rotation matrices."""
    err = rot_error(r0, r1)
    angle = float(np.linalg.norm(err))
    if angle < 1e-10 or t <= 0.0:
        return r0.copy()
    if t >= 1.0:
        return r1.copy()
    return axis_angle_to_mat(err / angle, angle * t) @ r0


def down_mat(x_yaw: float) -> np.ndarray:
    """Gripperframe pointing straight down: +z=[0,0,-1], +x=[cos(x_yaw), sin(x_yaw), 0].

    Note: fingers open along +y = z x x = [sin(x_yaw), -cos(x_yaw), 0].
    Wrist camera bracket sits on -x.
    """
    c, s = math.cos(x_yaw), math.sin(x_yaw)
    return np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)


def site_rot_from_zx(z_axis: np.ndarray, x_hint: np.ndarray) -> np.ndarray:
    """Right-handed 3x3 rotation matrix with +Z = z_axis and +X closest to x_hint."""
    z = normalize(z_axis)
    x = np.asarray(x_hint, dtype=np.float64)
    x = x - float(np.dot(x, z)) * z
    if float(np.linalg.norm(x)) < 1e-8:
        fallback = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x = fallback - float(np.dot(fallback, z)) * z
    x = normalize(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def site_rot_from_zy(z_axis: np.ndarray, y_hint: np.ndarray) -> np.ndarray:
    """Right-handed 3x3 rotation matrix with +Z = z_axis and +Y closest to y_hint."""
    z = normalize(z_axis)
    y = np.asarray(y_hint, dtype=np.float64)
    y = y - float(np.dot(y, z)) * z
    if float(np.linalg.norm(y)) < 1e-8:
        fallback = np.array([0.0, 1.0, 0.0]) if abs(z[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        y = fallback - float(np.dot(fallback, z)) * z
    y = normalize(y)
    x = np.cross(y, z)
    return np.column_stack([x, y, z])


# Static link transforms from ur12e.xml: (pos, quat_wxyz) before each joint's local Z rotation.
_R_BASE_INERTIA = quat_to_mat(np.array([0.0, 0.0, 0.0, 1.0]))
_LINK_STATIC = (
    (np.array([0.0, 0.0, 0.1807]), np.eye(3)),  # shoulder_link
    (np.array([0.0, 0.0, 0.0]), quat_to_mat(np.array([0.707107, 0.707107, 0.0, 0.0]))),  # upper_arm_link
    (np.array([-0.6127, 0.0, 0.0]), np.eye(3)),  # forearm_link
    (np.array([-0.57155, 0.0, 0.17415]), np.eye(3)),  # wrist_1_link
    (
        np.array([0.0, -0.11985, -2.45816e-11]),
        quat_to_mat(np.array([0.707107, 0.707107, 0.0, 0.0])),
    ),  # wrist_2_link
    (
        np.array([0.0, 0.11655, -2.39048e-11]),
        quat_to_mat(np.array([0.707107, -0.707107, 0.0, 0.0])),
    ),  # wrist_3_link
)

# flange * tool0 = identity; verified against MuJoCo
_R_FLANGE = quat_to_mat(np.array([0.5, -0.5, -0.5, -0.5]))
_R_TOOL0 = _R_FLANGE @ quat_to_mat(np.array([0.5, 0.5, 0.5, 0.5]))
@dataclass(frozen=True, eq=False)
class Embodiment:
    name: str
    mount_yaw: float
    wrist_parent: str
    goal_q: tuple[float, ...]
    stacked_goal_j6_delta: float
    spawn_x: tuple[float, float]
    spawn_y: tuple[float, float]
    spawn_reach: float = 1.05
    gripperframe_pos: tuple[float, float, float] = (0.0, 0.0, 0.0244 + 0.007 + 0.100)
    gripperframe_quat: tuple[float, ...] = (0.7071, 0.0, 0.0, -0.7071)
    wrist_pos: tuple[float, ...] = (0.0140, 0.1103, 0.0649)
    wrist_xyaxes: tuple[float, ...] = (-1.0, 0.0, 0.0, 0.0, 0.92388, 0.38268)
    wrist_fovy: float = V13.WRIST_CAMERA_FOVY
    housing_pos: tuple[float, ...] = V13.CAMERA_HOUSING_POS
    workspace_planes: tuple = tuple(V13.SAFETY_PLANES.items())
    gripper: GripperGeometry = ROBOTIQ_2F140
    bolt_transit_z: float = 0.275
    washer_jaws: tuple[tuple[float, float, float, float], ...] = _2F140_WASHER_JAWS
    mount_rot: np.ndarray = field(init=False, repr=False)
    tool_to_site_pos: np.ndarray = field(init=False, repr=False)
    tool_to_site_rot: np.ndarray = field(init=False, repr=False)
    tool_to_camera_pos: np.ndarray = field(init=False, repr=False)
    tool_to_camera_rot: np.ndarray = field(init=False, repr=False)
    tool_to_housing_pos: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        mount = _rot_z(self.mount_yaw)
        x, y = np.asarray(self.wrist_xyaxes, dtype=np.float64).reshape(2, 3)
        for name, array in (
            ("mount_rot", mount),
            ("tool_to_site_pos", np.asarray(self.gripperframe_pos, dtype=np.float64)),
            ("tool_to_site_rot", mount @ quat_to_mat(np.asarray(self.gripperframe_quat))),
            ("tool_to_camera_pos", mount @ np.asarray(self.wrist_pos, dtype=np.float64)),
            ("tool_to_camera_rot", mount @ np.column_stack([x, y, np.cross(x, y)])),
            ("tool_to_housing_pos", mount @ np.asarray(self.housing_pos, dtype=np.float64)),
        ):
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    def goal_wrist_joints(self, *, stacked: bool = False) -> np.ndarray:
        q = np.asarray(self.goal_q, dtype=np.float64).copy()
        if stacked:
            q[5] += self.stacked_goal_j6_delta
        return q


_SPAWN_Y = (-0.42 + V13.LAYOUT_SHIFT[1], 0.42 + V13.LAYOUT_SHIFT[1])
OLD = Embodiment("old", 7.0 * math.pi / 8.0, "tool_mount", V13.HOME_Q, 0.0,
                 (0.40 + V13.LAYOUT_SHIFT[0], V13.SAFETY_PLANES["front"][1]),
                 (max(V13.SAFETY_PLANES["right"][1], _SPAWN_Y[0]), _SPAWN_Y[1]))
NEW = Embodiment("new", 0.0, "tool0", (-0.5729, -1.8367, 1.9775, -1.9350, -1.1251, 1.8863), -0.4,
                 (0.40 + V13.LAYOUT_SHIFT[0], 1.05 + V13.LAYOUT_SHIFT[0]), _SPAWN_Y)
active_embodiment: ContextVar[Embodiment] = ContextVar("active_embodiment", default=OLD)


@dataclass
class FKResult:
    """Full forward-kinematics result for UR12e + 2F-140."""

    ee_pos: np.ndarray  # gripperframe world position (3,)
    ee_rot: np.ndarray  # gripperframe world rotation (3, 3)
    joint_pos_world: np.ndarray  # (6, 3) origins of the 6 arm joints
    joint_axes_world: np.ndarray  # (6, 3) unit rotation axes of the 6 arm joints
    link_rots: tuple[np.ndarray, ...]  # 6 world rotation matrices for shoulder..wrist_3
    tool0_pos: np.ndarray  # (3,) tool0 world origin
    tool0_rot: np.ndarray  # (3, 3) tool0 world rotation
    camera_housing_pos: np.ndarray  # (3,) wrist camera collision box center


def forward_kinematics(q: np.ndarray, *, embodiment: Embodiment | None = None) -> FKResult:
    """Compute exact UR12e + 2F-140 forward kinematics for joint angles q (6,)."""
    embodiment = active_embodiment.get() if embodiment is None else embodiment
    q = np.asarray(q, dtype=np.float64)
    p = np.array([0.0, 0.0, BASE_Z], dtype=np.float64)  # v13 port: base on the 0.187 m pedestal
    R = _R_BASE_INERTIA.copy()

    j_pos = np.empty((6, 3), dtype=np.float64)
    j_axes = np.empty((6, 3), dtype=np.float64)
    link_rots: list[np.ndarray] = []

    for i in range(6):
        offset, r_static = _LINK_STATIC[i]
        p = p + R @ offset
        R = R @ r_static @ _rot_z(float(q[i]))
        j_pos[i] = p
        j_axes[i] = R[:, 2]
        link_rots.append(R.copy())

    tool0_pos = p
    tool0_rot = R @ _R_TOOL0
    ee_pos = tool0_pos + tool0_rot @ embodiment.tool_to_site_pos
    ee_rot = tool0_rot @ embodiment.tool_to_site_rot
    cam_pos = tool0_pos + tool0_rot @ embodiment.tool_to_housing_pos

    return FKResult(
        ee_pos=ee_pos,
        ee_rot=ee_rot,
        joint_pos_world=j_pos,
        joint_axes_world=j_axes,
        link_rots=tuple(link_rots),
        tool0_pos=tool0_pos,
        tool0_rot=tool0_rot,
        camera_housing_pos=cam_pos,
    )


def fk_pose(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (ee_pos, ee_rot) for gripperframe at joint configuration q."""
    res = forward_kinematics(q)
    return res.ee_pos, res.ee_rot


def detect_embodiment(proprio: dict) -> tuple[Embodiment | None, tuple[float, float] | None]:
    try:
        q, xyz, quat = (np.asarray(proprio.get(key), dtype=np.float64)
                        for key in ("joint_pos", "ee_pos", "ee_quat"))
    except (TypeError, ValueError):
        return None, None
    if (q.shape != (6,) or xyz.shape != (3,) or quat.shape != (4,)
            or not all(np.all(np.isfinite(v)) for v in (q, xyz, quat))
            or not np.isclose(np.linalg.norm(quat), 1.0, atol=0.01, rtol=0.0)):
        return None, None
    measured_rot = quat_to_mat(quat)

    def residual(embodiment):
        predicted = forward_kinematics(q, embodiment=embodiment)
        meters = np.linalg.norm(predicted.ee_pos - xyz)
        cosine = (np.trace(predicted.ee_rot.T @ measured_rot) - 1.0) / 2.0
        degrees = math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))
        return max(float(meters) / 0.005, degrees / 2.0)

    old, new = residual(OLD), residual(NEW)
    if old < 1.0 and old < new and new >= 10.0 * old:
        return OLD, (old, new)
    if new < 1.0 and new < old and old >= 10.0 * new:
        return NEW, (old, new)
    return None, (old, new)


def wrist_camera_pose(q: np.ndarray, *, embodiment: Embodiment | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (cam_pos_world, cam_rot_world) for the Gemini 336 wrist camera.

    Columns of cam_rot_world are OpenGL/MuJoCo camera axes: +X right, +Y up, -Z forward.
    """
    embodiment = active_embodiment.get() if embodiment is None else embodiment
    res = forward_kinematics(q, embodiment=embodiment)
    pos = res.tool0_pos + res.tool0_rot @ embodiment.tool_to_camera_pos
    rot = res.tool0_rot @ embodiment.tool_to_camera_rot
    return pos, rot


def goal_wrist_camera_pose(*, stacked: bool = False) -> tuple[np.ndarray, np.ndarray]:
    embodiment = active_embodiment.get()
    return wrist_camera_pose(embodiment.goal_wrist_joints(stacked=stacked), embodiment=embodiment)


def jacobian(q: np.ndarray, fk: FKResult | None = None) -> np.ndarray:
    """Analytic 6x6 geometric Jacobian [J_p; J_r] for gripperframe in world frame."""
    res = forward_kinematics(q) if fk is None else fk
    J = np.empty((6, 6), dtype=np.float64)
    ee = res.ee_pos
    for i in range(6):
        axis = res.joint_axes_world[i]
        J[:3, i] = np.cross(axis, ee - res.joint_pos_world[i])
        J[3:, i] = axis
    return J


def tool0_jacobian(q: np.ndarray, fk: FKResult | None = None) -> np.ndarray:
    """Linear Jacobian of the tool0 body origin in world coordinates."""
    res = forward_kinematics(q) if fk is None else fk
    J = np.empty((3, NUM_JOINTS), dtype=np.float64)
    for i in range(NUM_JOINTS):
        J[:, i] = np.cross(res.joint_axes_world[i], res.tool0_pos - res.joint_pos_world[i])
    return J


def tool0_speed_m_s(q: np.ndarray, dq: np.ndarray) -> float:
    """Predicted tool0 linear speed at the commanded target for one 50 ms action."""
    return float(np.linalg.norm(tool0_jacobian(q) @ np.asarray(dq, dtype=np.float64)) / CONTROL_PERIOD_S)


def govern_tool0_speed(
    q: np.ndarray, dq: np.ndarray, max_speed: float = TOOL0_SPEED_LIMIT_M_S, *,
    qvel: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Return (scaled delta, unscaled speed) for J(q) times measured plus commanded velocity."""
    delta = np.asarray(dq, dtype=np.float64)
    jacobian = tool0_jacobian(q)
    command = jacobian @ (delta / CONTROL_PERIOD_S)
    measured = np.zeros_like(command) if qvel is None else jacobian @ qvel
    speed = float(np.linalg.norm(measured + command))
    if speed <= max_speed:
        return delta.copy(), speed
    command_sq = float(command @ command)
    if command_sq == 0.0:
        return delta.copy(), speed
    nearest = -float(measured @ command) / command_sq
    residual = measured + nearest * command
    slack = max_speed ** 2 - float(residual @ residual)
    scale = nearest + math.sqrt(slack / command_sq) if slack >= 0.0 else nearest
    return np.clip(scale, 0.0, 1.0) * delta, speed


def safety_plane_margins(q: np.ndarray, fk: FKResult | None = None) -> dict[str, float]:
    """Minimum base-frame margin for each new-pack SafetyBox plane over BOX_BODIES."""
    res = forward_kinematics(q) if fk is None else fk
    base_offset = np.array([0.0, 0.0, BASE_Z], dtype=np.float64)
    points = np.vstack((res.joint_pos_world, res.tool0_pos)) - base_offset
    return {
        name: float((sign * (points[:, axis] - bound)).min())
        for name, (axis, bound, sign) in active_embodiment.get().workspace_planes
    }


def safety_configuration_ok(
    q: np.ndarray, *, margin: float = SAFETY_BOX_MARGIN_M, fk: FKResult | None = None
) -> bool:
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (NUM_JOINTS,) or not np.all(np.isfinite(q)):
        return False
    if q[0] < IK_JOINT_LO[0] or q[0] > IK_JOINT_HI[0]:
        return False
    if q[2] < IK_JOINT_LO[2] or q[2] > IK_JOINT_HI[2]:
        return False
    return min(safety_plane_margins(q, fk=fk).values()) >= margin


def clearance_penalty(q: np.ndarray, fk: FKResult | None = None, *, wrist_up: bool = False) -> float:
    """Compute collision-clearance penalty for UR12e arm capsules & wrist camera against table z=0.

    Matches the collision primitives in embodiment._apply_arm_collisions and _add_wrist_mount.
    Returns 0.0 when all capsules/links have safe clearance above the table.
    """
    res = forward_kinematics(q) if fk is None else fk
    pen = 0.0

    if q[1] > -0.05:
        pen += 20.0 + 40.0 * (float(q[1]) + 0.05)

    # Link origins: [shoulder, upper_arm, forearm, wrist_1, wrist_2, wrist_3]
    forearm_p, forearm_R = res.joint_pos_world[2], res.link_rots[2]
    w1_p, w1_R = res.joint_pos_world[3], res.link_rots[3]
    w2_p, w2_R = res.joint_pos_world[4], res.link_rots[4]
    w3_p, w3_R = res.joint_pos_world[5], res.link_rots[5]

    # Exact lowest-point z of collision capsules (radius subtracted)
    # forearm_collision: fromto (-0.08, 0, 0.04) to (-0.48, 0, 0.04), r=0.048
    fa_a = forearm_p + forearm_R @ np.array([-0.08, 0.0, 0.04])
    fa_b = forearm_p + forearm_R @ np.array([-0.48, 0.0, 0.04])
    fa_min_z = min(float(fa_a[2]), float(fa_b[2])) - 0.048

    # wrist_1_collision: fromto (0, -0.02, 0) to (0, -0.10, 0), r=0.045
    w1_a = w1_p + w1_R @ np.array([0.0, -0.02, 0.0])
    w1_b = w1_p + w1_R @ np.array([0.0, -0.10, 0.0])
    w1_min_z = min(float(w1_a[2]), float(w1_b[2])) - 0.045

    # wrist_2_collision: fromto (0, 0.02, 0) to (0, 0.08, 0), r=0.042
    w2_a = w2_p + w2_R @ np.array([0.0, 0.02, 0.0])
    w2_b = w2_p + w2_R @ np.array([0.0, 0.08, 0.0])
    w2_min_z = min(float(w2_a[2]), float(w2_b[2])) - 0.042

    # wrist_3_collision: cylinder at (0, 0, -0.025), r=0.045, half=0.025
    w3_c = w3_p + w3_R @ np.array([0.0, 0.0, -0.025])
    w3_min_z = float(w3_c[2]) - 0.045

    # wrist camera housing box center minus conservative radius
    cam_min_z = float(res.camera_housing_pos[2]) - 0.030

    # Safe heights above table (z = 0)
    checks = (
        (fa_min_z, 0.030),
        (w1_min_z, 0.025),
        (w2_min_z, 0.022),
        (w3_min_z, 0.020),
        (cam_min_z, 0.025),
        (float(w1_p[2]), 0.075),
        (float(w2_p[2]), 0.070),
        (float(w3_p[2]), 0.065),
        (float(forearm_p[2]), 0.080),
        (float(res.camera_housing_pos[2]), 0.055),
    )
    for z, min_z in checks:
        if z < min_z:
            pen += 500.0 * (min_z - z) + 5.0

    if wrist_up:
        w1z = float(w1_p[2])
        if w1z < 0.14:
            pen += 60.0 * (0.14 - w1z) + 2.0

    return pen


def unwrap_near(
    q: np.ndarray,
    q_ref: np.ndarray,
    lo: np.ndarray = IK_JOINT_LO,
    hi: np.ndarray = IK_JOINT_HI,
) -> np.ndarray:
    """Shift 2*pi-periodic joints (all except shoulder_lift & elbow) closest to q_ref within limits."""
    out = np.asarray(q, dtype=np.float64).copy()
    for i in (0, 3, 4, 5):
        best = out[i]
        best_d = abs(best - q_ref[i])
        for k in (-2, -1, 1, 2):
            cand = out[i] + k * 2.0 * math.pi
            if lo[i] <= cand <= hi[i]:
                d = abs(cand - q_ref[i])
                if d < best_d:
                    best_d = d
                    best = cand
        out[i] = best
    return np.clip(out, lo, hi)


@dataclass
class IKSolution:
    q: np.ndarray
    pos_err: float
    rot_err: float
    clearance_pen: float
    converged: bool


class BoundedDampedIK:
    """Bounded damped least-squares IK solver with multi-branch clearance selection."""

    def __init__(
        self,
        lo: np.ndarray = IK_JOINT_LO,
        hi: np.ndarray = IK_JOINT_HI,
    ) -> None:
        self.lo = np.asarray(lo, dtype=np.float64).copy()
        self.hi = np.asarray(hi, dtype=np.float64).copy()

    def _dls_single(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_init: np.ndarray,
        *,
        max_iter: int = 80,
        damping: float = 1e-2,
        pos_tol: float = 1e-4,
        rot_tol: float = 1e-3,
    ) -> tuple[np.ndarray, float, float]:
        q = np.clip(np.asarray(q_init, dtype=np.float64).copy(), self.lo, self.hi)
        eye6 = np.eye(6, dtype=np.float64)
        pos_err = 1e9
        r_err_norm = 1e9

        for _ in range(max_iter):
            fk = forward_kinematics(q)
            dp = target_pos - fk.ee_pos
            dr = rot_error(fk.ee_rot, target_rot)
            pos_err = float(np.linalg.norm(dp))
            r_err_norm = float(np.linalg.norm(dr))
            if pos_err < pos_tol and r_err_norm < rot_tol:
                break
            J = jacobian(q, fk)
            err = np.concatenate([dp, dr])
            lam = damping + 0.05 * min(pos_err, 0.2)
            A = J @ J.T + (lam * lam) * eye6
            try:
                dq = J.T @ np.linalg.solve(A, err)
            except np.linalg.LinAlgError:
                dq = J.T @ np.linalg.lstsq(A + 1e-3 * eye6, err, rcond=None)[0]
            peak = float(np.max(np.abs(dq)))
            if peak > 0.35:
                dq *= 0.35 / peak
            q = np.clip(q + dq, self.lo, self.hi)

        return q, pos_err, r_err_norm

    def solve(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        q_ref: np.ndarray,
        *,
        wrist_up: bool = False,
        prefer_close: bool = True,
        max_iter: int = 80,
    ) -> IKSolution:
        """Solve bounded DLS IK for gripperframe pose (target_pos, target_rot) near q_ref."""
        target_pos = np.asarray(target_pos, dtype=np.float64)
        target_rot = np.asarray(target_rot, dtype=np.float64)
        q_ref = np.asarray(q_ref, dtype=np.float64)

        # Fast path from q_ref
        q0, pe0, re0 = self._dls_single(target_pos, target_rot, q_ref, max_iter=max_iter)
        q0 = unwrap_near(q0, q_ref, self.lo, self.hi)
        pen0 = clearance_penalty(q0, wrist_up=wrist_up)
        if pe0 < 1e-3 and re0 < 5e-3 and pen0 == 0.0 and safety_configuration_ok(q0):
            return IKSolution(q=q0, pos_err=pe0, rot_err=re0, clearance_pen=0.0, converged=True)

        # Keep every seed on the negative-elbow branch around the new engine HOME_Q.
        pan = math.atan2(float(target_pos[1]), float(target_pos[0]))
        seeds = [
            np.array([pan, -1.25, -2.20, -1.20, 1.570474, 0.615173307]),
            np.array([pan - 0.35, -1.25, -2.50, -1.35, 1.00, 0.615173307]),
            HOME_Q.copy(),
            np.array([pan, -1.10, -1.60, -2.00, 1.570474, float(q_ref[5])]),
            np.array([pan, -0.90, -1.30, -1.90, 1.570474, 0.615173307]),
            np.array([pan, -1.30, -1.80, -0.50, 1.570474, 0.615173307]),
            np.array([pan + 0.25, -1.35, -2.10, -1.80, 1.570474, 0.615173307]),
        ]

        candidates = []
        if safety_configuration_ok(q0):
            candidates.append((q0, pe0, re0, pen0))
        if safety_configuration_ok(q_ref):
            p_ref, r_ref = fk_pose(q_ref)
            candidates.append((
                q_ref.copy(),
                float(np.linalg.norm(p_ref - target_pos)),
                float(np.linalg.norm(rot_error(r_ref, target_rot))),
                clearance_penalty(q_ref, wrist_up=wrist_up),
            ))
        for seed in seeds:
            qc, pec, rec = self._dls_single(target_pos, target_rot, seed, max_iter=120)
            qc = unwrap_near(qc, q_ref, self.lo, self.hi)
            if not safety_configuration_ok(qc):
                continue
            penc = clearance_penalty(qc, wrist_up=wrist_up)
            candidates.append((qc, pec, rec, penc))

        if not candidates:
            p_ref, r_ref = fk_pose(q_ref)
            return IKSolution(
                q=q_ref.copy(),
                pos_err=float(np.linalg.norm(p_ref - target_pos)),
                rot_err=float(np.linalg.norm(rot_error(r_ref, target_rot))),
                clearance_pen=float("inf"),
                converged=False,
            )

        best = candidates[0]
        best_cost = float("inf")
        dist_weight = 0.05 if prefer_close else 0.005
        for qc, pec, rec, penc in candidates:
            err_cost = 1000.0 * (pec + 0.2 * rec)
            dist_cost = float(np.linalg.norm(qc - q_ref))
            cost = err_cost + penc + dist_weight * dist_cost
            if cost < best_cost:
                best_cost = cost
                best = (qc, pec, rec, penc)

        q_best, pe_best, re_best, pen_best = best
        return IKSolution(
            q=q_best,
            pos_err=pe_best,
            rot_err=re_best,
            clearance_pen=pen_best,
            converged=(pe_best < 3e-3 and re_best < 1.5e-2),
        )


def compute_safe_delta(
    q_target_now: np.ndarray,
    q_goal: np.ndarray,
    *,
    max_step: float = SAFE_STEP_LIMIT,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a strictly legal joint delta from q_target_now toward q_goal.

    Guarantees:
      - |delta[i]| <= SAFE_STEP_LIMIT < 0.05
      - q_target_next = q_target_now + delta stays strictly inside PROTOCOL_JOINT_LO/HI
    Returns (delta, q_target_next).
    """
    q_now = np.asarray(q_target_now, dtype=np.float64)
    q_des = np.clip(np.asarray(q_goal, dtype=np.float64), IK_JOINT_LO, IK_JOINT_HI)
    if not safety_configuration_ok(q_now) or not safety_configuration_ok(q_des):
        return np.zeros(NUM_JOINTS, dtype=np.float64), q_now.copy()
    step = min(float(max_step), SAFE_STEP_LIMIT)
    dq = q_des - q_now
    peak = float(np.max(np.abs(dq)))
    if peak > step:
        dq = dq * (step / peak)

    def safe_segment(delta: np.ndarray) -> bool:
        n = max(1, int(math.ceil(float(np.max(np.abs(delta))) / 0.01)))
        return all(
            safety_configuration_ok(q_now + (i / n) * delta)
            for i in range(1, n + 1)
        )

    if not safe_segment(dq):
        lo, hi = 0.0, 1.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            if safe_segment(mid * dq):
                lo = mid
            else:
                hi = mid
        dq *= lo
    # Enforce per-joint target limits strictly inside protocol bounds
    q_next = np.clip(q_now + dq, IK_JOINT_LO, IK_JOINT_HI)
    dq = np.clip(q_next - q_now, -SAFE_STEP_LIMIT, SAFE_STEP_LIMIT)
    q_next = q_now + dq
    return dq, q_next
