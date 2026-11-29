"""Closed-loop manipulation state machine and motion primitives for RGB vision + IK.

Pure public-observation controller:
  - Uses ONLY proprioception (`joint_pos`, `joint_vel`, `gripper`, `ee_pos`, `ee_quat`),
    `task_id`, `instruction`, and the normalized output of `vision.estimate_scene(obs)`.
  - Uses pure-NumPy UR12e FK/Jacobian/DLS-IK (`policy.kinematics`).
  - Tracks commanded `q_target` starting from `HOME_Q` with strictly bounded increments.
  - Implements gripper sequencing, proprio grasp verification, nudge recovery,
    contact-guided bolt insertion, hex nut seating with contact wiggle, and retries.
"""
from __future__ import annotations

import logging
import math
import os
import re
import time
from dataclasses import replace
from itertools import chain
from typing import Any, Iterator

import numpy as np

from ..plan import WasherBoltGoal, WasherBoltOp
from . import v13_cell as V13  # v13 port
from .carry import (CARRY_CLEARANCE_M, bolt_fixture_carry, carry_clearance, cartesian_path, elevated_carry_height,
                    joint_path, safe_carry_enabled)
from .kinematics import (
    HOME_Q,
    NUM_JOINTS,
    ROBOTIQ_2F140,
    SAFE_STEP_LIMIT,
    UNLEAN_APPROACH_J3_MIN,
    BoundedDampedIK,
    active_embodiment,
    axis_angle_to_mat,
    clearance_penalty,
    closest_hex_yaw,
    compute_safe_delta,
    down_mat,
    fk_pose,
    nearest_pi_yaw,
    normalize,
    quat_to_mat,
    rot_error,
    safety_configuration_ok,
    site_rot_from_zx,
    site_rot_from_zy,
    slerp_rot,
    unwrap_near,
    wrap_angle,
)
from .scene_interface import (
    FASTENER_GEOM,
    FIXTURE_BLOCK_TOP_Z,
    SEAT_LOCAL_GEOM,
    TRAY_FLOOR_Z,
    GoalSpec,
    PartEstimate,
    SceneEstimate,
    TemporalSceneFilter,
    fixture_bolt_refit_requested,
    has_trusted_identity,
    in_reachable_table,
    is_part_in_seat,
    parse_task_goals,
    select_target_part,
)
from .washer_grasp import WASHER_GEOMETRY, washer_grasp

# Step command yielded by the generator: (dq_6, gripper_01, want_vision_next_step)
StepCommand = tuple[np.ndarray, float, bool]
WRIST_REFINE_ENABLED = os.environ.get("RC_FIX_WRIST_REFINE", "0") == "1"
WRIST_HOVER_HEIGHT_M = 0.100
HIGH_TRANSIT_Z = 0.24
TRAY_FAST_CARRY_MIN_Z = 0.25
LOG = logging.getLogger(__name__)
PART_GRIP_THRESHOLDS = {
    "bolt_m16x50": 0.125,
    "bolt_m24x70": 0.195,
    "bolt_m30x100": 0.235,
    "nut_m12": 0.080,
    "nut_m16": 0.160,
    "nut_m20": 0.205,
    "nut_m24": 0.265,
    "nut_m30": 0.335,
    "nut_m36": 0.395,
    "washer_m12": 0.130,
    "washer_m16": 0.185,
    "washer_m20": 0.225,
    "washer_m33": 0.420,
}


def _part_grip_table_enabled() -> bool:
    return os.environ.get("RC_PART_GRIP_TABLE", os.environ.get("RC_SMALL_WASHER_TRAY", "1")) == "1"


def _fast_path_enabled() -> bool:
    return os.environ.get("RC_FAST_PATH", "1") == "1"


def _precise_place_enabled() -> bool:
    return os.environ.get("RC_PRECISE_PLACE", "1") == "1"


def _h07_insert_requested(goal) -> bool:
    return (os.environ.get("RC_H07_INSERT", "1") == "1" and isinstance(goal, WasherBoltGoal)
            and goal.operation == WasherBoltOp.BOLT_THROUGH_WASHER)


def _held_bolt_axis_height(geom):
    tip = geom["tip_x"]
    head_end = geom["head_local_x"] + 0.5 * geom["head_height"]
    rise = 0.5 * (geom["across_flats"] - geom["diameter"])
    return 0.5 * geom["diameter"] + rise * (-tip) / (head_end - tip)


def _held_bolt_endpoints(center, geom, axis):
    return center + np.array([geom["tip_x"], geom["under_head_x"]])[:, None] * axis


def _h07_insertion_target(bore_xy, washer_xy):
    if _h07_washer_is_offset(bore_xy, washer_xy):
        return washer_xy
    return bore_xy


def _h07_washer_is_offset(bore_xy, washer_xy):
    return washer_xy is not None and np.linalg.norm(washer_xy - bore_xy) > .0015


def _center_observed_bolt(seat_xy, held_points, rot):
    axis = normalize(rot @ (held_points[1] - held_points[0]))
    up = np.array([0., 0., 1.])
    cross = np.cross(axis, up)
    sine = float(np.linalg.norm(cross))
    if sine > 1e-6:
        angle = min(math.atan2(sine, float(axis @ up)), math.radians(6.))
        rot = axis_angle_to_mat(cross / sine, angle) @ rot
    return rot, seat_xy - (rot @ held_points.mean(axis=0))[:2]


def _matches_flat_bolt_track(anchor: PartEstimate, candidate: PartEstimate) -> bool:
    return (
        candidate.raw_kind == anchor.raw_kind and candidate.pose_hint == "lying"
        and float(np.linalg.norm(candidate.position[:2] - anchor.position[:2])) <= 0.08
    )


def _place_q_enabled() -> bool:
    return os.environ.get("RC_PLACE_Q", "1") == "1"


def _place_q_for_bore(obs, model, seat, goals) -> bool:
    if not _place_q_enabled() or obs.get("task_id") not in ("1", "2", "3", "4", "hidden"):
        return False
    target = (model, seat)
    if target not in (("bolt_m24x70", "bore_m24"), ("bolt_m30x100", "bore_m30")):
        return False
    if any(isinstance(goal, WasherBoltGoal) for goal in goals):
        return False
    plan = sorted((goal.part_model, goal.seat_id) for goal in goals)
    return plan == [target] or (
        model == "bolt_m24x70" and plan == [target, ("nut_m24", "hex_m24")]
    )


def _stand_tray_requested(instruction: str) -> bool:
    if os.environ.get("RC_STAND_TRAY", "1") != "1":
        return False
    instruction = instruction.lower()
    if (not re.search(r"\bbolt\b", instruction) or not re.search(r"\btray\b", instruction)
            or re.search(r"\b(?:washers?|nuts?)\b", instruction)):
        return False
    instruction = re.sub(
        r"\b(?:standing|upright|vertical|head[- ]down)\s+(?:(?:larger|smaller|largest|smallest)\s+)?(?=bolt\b)",
        "", instruction,
    )
    return bool(re.search(
        r"\b(?:stand|upright|vertical(?:ly)?|head[- ]down|on its head|"
        r"so (?:that )?it stands|standing up|is standing)\b",
        instruction,
    ))


def _held_tray_bolt(part, geom, grasp_pos, grasp_rot):
    if part.pose_hint == "standing":
        head = np.r_[part.position[:2], 0.]
        axis = np.array([0., 0., -1.])
    else:
        head = part.position + part.axis * (geom["head_local_x"] + .5 * geom["head_height"])
        axis = part.axis
    return grasp_rot.T @ (head - grasp_pos), grasp_rot.T @ axis


def _stand_tray_pose(part, geom, grasp_pos, grasp_rot, tray_xy, approach_xy):
    head_down = np.array([0., 0., -1.])
    held_head, held_axis = _held_tray_bolt(part, geom, grasp_pos, grasp_rot)
    if part.pose_hint == "standing":
        rot = grasp_rot
    else:
        held_basis = site_rot_from_zx(np.array([0., 0., 1.]), held_axis)
        rot = site_rot_from_zx(np.r_[approach_xy, 0.], head_down) @ held_basis.T
    release = np.r_[tray_xy, TRAY_FLOOR_Z + .001] - rot @ held_head
    return release, rot


def _standing_bolt_for_tip(part: PartEstimate, model: str) -> bool:
    return (
        part.kind == "bolt"
        and part.raw_kind == model
        and part.pose_hint == "standing"
        and float(part.axis[2]) < -0.95
        and part.confidence >= 0.65
        and {"left", "right"}.issubset(part.extra.get("views") or ())
        and not part.extra.get("occluded")
    )


def _nearest_high_wrist_goal(q_goal, q_start):
    if min(fk_pose(q_start)[0][2], fk_pose(q_goal)[0][2]) < HIGH_TRANSIT_Z:
        return q_goal
    wrapped = unwrap_near(q_goal, q_start)
    candidate = q_goal.copy()
    candidate[5] = wrapped[5]
    return candidate


def _shorter_tray_hover(ik, pos, yaw, q_start, q_hover):
    if min(pos[2], fk_pose(q_start)[0][2]) < HIGH_TRANSIT_Z:
        return None
    travel = np.abs(q_hover - q_start)
    if travel[5] < max(np.max(travel[:5]), math.pi / 2):
        return None
    yaw = wrap_angle(yaw + math.pi)
    solved = ik.solve(pos, down_mat(yaw), q_start)
    alternative = _nearest_high_wrist_goal(solved.q, q_start)
    alternative_travel = np.abs(alternative - q_start)
    if (
        not solved.converged
        or solved.clearance_pen != 0.0
        or np.max(np.abs(alternative[:5] - q_hover[:5])) > 0.10
        or np.max(alternative_travel) >= np.max(travel) - 0.25
    ):
        return None
    if any(
        not (safety_configuration_ok(q) and clearance_penalty(q) == 0.0
             and fk_pose(q)[0][2] >= HIGH_TRANSIT_Z - 0.001)
        for q in np.linspace(q_start, alternative, 9)
    ):
        return None
    return alternative, yaw


def _level_lying_bolt_at_insertion(rot, geom):
    rise = 0.5 * (geom["across_flats"] - geom["diameter"])
    span = geom["length"] + 0.5 * geom["head_height"]
    return rot @ axis_angle_to_mat(np.array([0.0, 1.0, 0.0]), math.asin(rise / span))


def _tray_carry_spacing(target_z: float, measured_z: float, goal_z: float) -> tuple[float, float]:
    if (
        _fast_path_enabled()
        and min(target_z, measured_z, goal_z) >= TRAY_FAST_CARRY_MIN_Z
    ):
        return 0.056, 0.28
    return 0.028, 0.18

# Measured Robotiq 2F-140 empty-closed proprio reading is ~0.073; held parts read higher:
#   M16 bolt (16mm) ~ 0.22, M30 bolt (30mm) ~ 0.32, M30 nut flat (46mm) ~ 0.42, washer (62mm) ~ 0.53
EMPTY_GRIPPER_THRESH = 0.135


def _lost_bolt_hover_mask(prior: PartEstimate, hover: PartEstimate) -> bool:
    if (os.environ.get("RC_HOVER_FIX") != "1"
        or prior.kind != "bolt" or hover.kind != "bolt"
        or prior.pose_hint != "lying" or hover.pose_hint != "lying"
        or prior.raw_kind != hover.raw_kind or prior.confidence < 0.65):
        return False
    before = prior.extra.get("blob_pixel_areas")
    after = hover.extra.get("blob_pixel_areas")
    if not isinstance(before, dict) or not isinstance(after, dict):
        return False
    sides = {"left", "right"}
    if before.keys() != sides or after.keys() != sides:
        return False
    return any(4 * after[side] < 3 * before[side] for side in sides)


def _lifted_part_height_change(
    scene: SceneEstimate | None,
    part_model: str,
    pre_lift_z: float,
    expected_xy: np.ndarray,
) -> float | None:
    if scene is None:
        return None
    oracle_perception = bool(getattr(scene, "raw", {}).get("oracle_perception"))
    candidates = [
        part for part in scene.parts
        if part.raw_kind == part_model
        and (oracle_perception or "wrist" in part.extra.get("views", []))
        and float(np.linalg.norm(part.position[:2] - expected_xy[:2])) <= 0.10
    ]
    if not candidates:
        return None
    return float(max(part.position[2] for part in candidates) - pre_lift_z)


def _extract_proprio(obs: dict[str, Any]) -> dict[str, Any]:
    raw = obs.get("proprio") if isinstance(obs.get("proprio"), dict) else {}
    jp = np.asarray(raw.get("joint_pos", HOME_Q), dtype=np.float64).reshape(-1)
    if jp.size != NUM_JOINTS or not np.all(np.isfinite(jp)):
        jp = HOME_Q.copy()
    jv = np.asarray(raw.get("joint_vel", np.zeros(NUM_JOINTS)), dtype=np.float64).reshape(-1)
    if jv.size != NUM_JOINTS or not np.all(np.isfinite(jv)):
        jv = np.zeros(NUM_JOINTS, dtype=np.float64)
    try:
        grip = float(raw.get("gripper", 1.0))
        if not math.isfinite(grip):
            grip = 1.0
    except (TypeError, ValueError):
        grip = 1.0

    ee_pos_raw = raw.get("ee_pos")
    ee_quat_raw = raw.get("ee_quat")
    if ee_pos_raw is not None and ee_quat_raw is not None:
        ee_pos = np.asarray(ee_pos_raw, dtype=np.float64).reshape(-1)
        ee_quat = np.asarray(ee_quat_raw, dtype=np.float64).reshape(-1)
        if ee_pos.size == 3 and np.all(np.isfinite(ee_pos)) and ee_quat.size == 4 and np.all(np.isfinite(ee_quat)):
            ee_rot = quat_to_mat(ee_quat)
        else:
            ee_pos, ee_rot = fk_pose(jp)
    else:
        ee_pos, ee_rot = fk_pose(jp)

    return {
        "joint_pos": jp,
        "joint_vel": jv,
        "gripper": grip,
        "ee_pos": ee_pos,
        "ee_rot": ee_rot,
    }


def _legacy_min_grip_for_part(part_model: str) -> float:
    if "washer" in part_model:
        return 0.34
    if "nut" in part_model:
        return 0.24
    if "m30" in part_model:
        return 0.19
    return EMPTY_GRIPPER_THRESH


def _with_optimization(owner, flag, operation, default):
    try:
        return operation()
    except Exception as exc:
        if not getattr(owner, "_optimization_warning_logged", False):
            owner._optimization_warning_logged = True
            LOG.warning("%s failed; using default planner path: %s", flag, exc)
        return default


class EpisodeController:
    """Step-driven closed-loop controller for one episode."""

    def _with_optimization(self, flag, operation, default):
        if flag != "RC_WRIST_NBV":
            return _with_optimization(self, flag, operation, default)
        try:
            return operation()
        except Exception as exc:
            if not hasattr(self, "_nbv_fallback_exceptions"):
                self._nbv_fallback_exceptions = []
            self._nbv_fallback_exceptions.append(f"{type(exc).__name__}: {exc}")
            LOG.warning("%s failed; using default planner path: %s", flag, exc)
            return default

    def nbv_summary(self) -> dict[str, Any]:
        return {
            "NBV_looks": int(getattr(self, "_nbv_looks_used", 0)),
            "NBV_commits": int(getattr(self, "_nbv_commits", 0)),
            "NBV_fallback_exceptions": list(getattr(self, "_nbv_fallback_exceptions", [])),
        }

    def _min_grip_for_part(self, model: str) -> float:
        default = _legacy_min_grip_for_part(model)
        if not _part_grip_table_enabled() or active_embodiment.get().gripper.model != ROBOTIQ_2F140.model:
            return default
        return self._with_optimization(
            "RC_PART_GRIP_TABLE", lambda: PART_GRIP_THRESHOLDS.get(model, default), default,
        )

    def _carry_height(self, base, model, seat, mode, fixture_xy, fixture_yaw, path, held_pose, *,
                      rotate_to_insert=False):
        if not safe_carry_enabled() or not bolt_fixture_carry(model, seat):
            return base

        def predict():
            part_center, part_axis = held_pose()
            part, gripper = carry_clearance(path(), model, part_center, part_axis, fixture_xy, fixture_yaw)
            height = base
            if min(part, gripper) < CARRY_CLEARANCE_M:
                height = elevated_carry_height(base, model, mode, rotate_to_insert=rotate_to_insert)
            if hasattr(self, "_log"):
                self._log("carry_clearance", model=model, seat=seat, part_m=round(part, 5),
                          gripper_m=round(gripper, 5), raised=bool(height > base))
            return height

        return self._with_optimization("RC_SAFE_CARRY", predict, base)

    def _execute_bolt_transfer(self, model, seat, fixture_xy, fixture_yaw, s_pre, s_ins, rot, part_center, *,
                               phase_guard=False):
        s_transit = np.array([s_pre[0], s_pre[1], active_embodiment.get().bolt_transit_z], dtype=np.float64)
        q_cur = self.q_target.copy()
        q_ins = self.ik.solve(s_ins, rot, q_cur, wrist_up=True).q
        q_pre = self.ik.solve(s_pre, rot, q_ins, wrist_up=True).q
        q_transit = self.ik.solve(s_transit, rot, q_pre, wrist_up=True).q
        q_mid = None
        if q_cur[4] * q_transit[4] < 0.0:
            q_mid = 0.5 * (q_cur + q_transit)
            q_mid[1] = min(float(q_mid[1]), -1.55)
            q_mid[2] = min(float(q_mid[2]), 1.75)
        waypoints = (q_transit,) if q_mid is None else (q_mid, q_transit)
        lift_z = self._carry_height(
            s_transit[2], model, seat, "lying", fixture_xy, fixture_yaw,
            lambda: chain(joint_path(q_cur, waypoints),
                          cartesian_path(fk_pose(q_transit), (s_pre, rot))),
            lambda: (part_center, (-1.0, 0.0, 0.0)), rotate_to_insert=True,
        )
        if lift_z > s_transit[2]:
            cur_p, cur_r = fk_pose(q_cur)
            if lift_z > cur_p[2]:
                yield from self._move_cartesian(
                    np.array([cur_p[0], cur_p[1], lift_z]), cur_r, 0.0, pos_speed=0.024, settle=2,
                )
            s_transit[2] = lift_z
            motion = self._move_cartesian(
                s_transit, rot, 0.0, pos_speed=0.024, rot_speed=0.12, settle=3, wrist_up=True,
            )
        else:
            if q_mid is not None:
                yield from self._move_joint(q_mid, 0.0, settle=0)
            motion = self._move_joint(q_transit, 0.0, settle=2)
        yield from self._bolt_transit_motion(motion) if phase_guard else motion
        return s_transit

    def __init__(self, first_obs: dict[str, Any]) -> None:
        self.ik = BoundedDampedIK()
        self.goals: list[GoalSpec] = parse_task_goals(first_obs)
        self.tracker = TemporalSceneFilter(window=7)

        proprio = _extract_proprio(first_obs)
        # At real episode start, simulator target is HOME_Q; fall back to joint_pos for synthetic tests
        if float(np.max(np.abs(proprio["joint_pos"] - HOME_Q))) < 0.25:
            self.q_target = HOME_Q.copy()
        else:
            self.q_target = proprio["joint_pos"].copy()

        self.obs: dict[str, Any] = first_obs
        self.proprio: dict[str, Any] = proprio
        self.scene: SceneEstimate | None = None
        self.want_vision: bool = True
        self.raw_vision_only: bool = False
        self.step_idx: int = 0
        self._decoys: list[PartEstimate] = []
        self.target_fix_activations: set[str] = set()
        self.lean_face_activations: set[str] = set()
        self.motion_phase = "transit"
        self._nbv_looks_used: int = 0
        self._nbv_commits: int = 0
        self._nbv_fallback_exceptions: list[str] = []
        self._nbv_resolved_goals: set[int] = set()
        self._nbv_logs: list[dict[str, Any]] = []

        self._gen: Iterator[StepCommand] = self._run_episode()

    def step(self, obs: dict[str, Any], scene: SceneEstimate | None) -> tuple[np.ndarray, float]:
        """Advance controller by one 20 Hz step and return (safe_dq, gripper)."""
        self.obs = obs
        self.proprio = _extract_proprio(obs)
        if scene is not None:
            self.scene = scene
            self.tracker.update_fixture(scene)
            # Record any explicitly identified decoys on early unobstructed observations
            if self.step_idx <= 5:
                for p in scene.parts:
                    if any(has_trusted_identity(p, goal) for goal in self.goals):
                        continue
                    if (p.role or "").lower() in ("decoy", "large_bolt", "bolt_m24") and p.confidence >= 0.50:
                        if not any(float(np.linalg.norm(p.position[:2] - d.position[:2])) < 0.04 for d in self._decoys):
                            self._decoys.append(p)
        self.step_idx += 1
        self.raw_vision_only = False

        try:
            dq, grip, want_vis = next(self._gen)
        except StopIteration:
            dq = np.zeros(NUM_JOINTS, dtype=np.float64)
            grip = 0.80
            want_vis = False

        self.want_vision = bool(want_vis)
        return dq, float(np.clip(grip, 0.0, 1.0))

    # ------------------------------------------------------------------ low-level primitives

    def _bolt_transit_motion(self, motion: Iterator[StepCommand]) -> Iterator[StepCommand]:
        if self.motion_phase != "transit":
            yield from motion
            return
        yield from self._motion_in_phase(motion, "bolt_transit")

    def _motion_in_phase(self, motion: Iterator[StepCommand], phase: str) -> Iterator[StepCommand]:
        previous = self.motion_phase
        self.motion_phase = phase
        try:
            return (yield from motion)
        finally:
            self.motion_phase = previous

    def _emit_toward(
        self,
        q_goal: np.ndarray,
        grip: float,
        *,
        max_step: float = SAFE_STEP_LIMIT,
        want_vision: bool = False,
    ) -> StepCommand:
        dq, q_next = compute_safe_delta(self.q_target, q_goal, max_step=max_step)
        self.q_target = q_next
        return dq, float(np.clip(grip, 0.0, 1.0)), want_vision

    def _emit_hold(self, grip: float, *, want_vision: bool = False) -> StepCommand:
        return np.zeros(NUM_JOINTS, dtype=np.float64), float(np.clip(grip, 0.0, 1.0)), want_vision

    def _cur_ee_yaw(self) -> float:
        R = self.proprio["ee_rot"]
        return math.atan2(float(R[1, 0]), float(R[0, 0]))

    def _cur_y_yaw(self) -> float:
        R = self.proprio["ee_rot"]
        return math.atan2(float(R[1, 1]), float(R[0, 1]))

    def _move_joint(
        self,
        q_goal: np.ndarray,
        grip: float,
        *,
        max_step: float = SAFE_STEP_LIMIT,
        settle: int = 2,
        tol: float = 0.010,
        max_steps: int = 180,
        want_vision: bool = False,
    ) -> Iterator[StepCommand]:
        q_goal = np.asarray(q_goal, dtype=np.float64)
        for _ in range(max_steps):
            if float(np.max(np.abs(q_goal - self.q_target))) <= 2e-4:
                break
            yield self._emit_toward(q_goal, grip, max_step=max_step, want_vision=want_vision)
        for _ in range(settle):
            yield self._emit_toward(q_goal, grip, max_step=max_step, want_vision=want_vision)
            err = float(np.max(np.abs(self.proprio["joint_pos"] - q_goal)))
            vel = float(np.max(np.abs(self.proprio["joint_vel"])))
            if err < tol and vel < 0.06:
                break

    def _move_cartesian(
        self,
        pos_goal: np.ndarray,
        rot_goal: np.ndarray,
        grip: float,
        *,
        pos_speed: float = 0.018,
        rot_speed: float = 0.14,
        max_step: float = SAFE_STEP_LIMIT,
        settle: int = 2,
        tol: float = 0.010,
        wrist_up: bool = False,
        want_vision: bool = False,
        raw_vision_on_settle: bool = False,
    ) -> Iterator[StepCommand]:
        pos_goal = np.asarray(pos_goal, dtype=np.float64)
        rot_goal = np.asarray(rot_goal, dtype=np.float64)
        pos0, rot0 = fk_pose(self.q_target)
        dist = float(np.linalg.norm(pos_goal - pos0))
        ang = float(np.linalg.norm(rot_error(rot0, rot_goal)))
        n_seg = max(1, int(math.ceil(max(dist / pos_speed, ang / rot_speed))))
        q_prev = self.q_target.copy()
        for i in range(1, n_seg + 1):
            t = i / n_seg
            p_t = pos0 + t * (pos_goal - pos0)
            r_t = slerp_rot(rot0, rot_goal, t)
            q_t = self.ik.solve(p_t, r_t, q_prev, wrist_up=wrist_up).q
            if self.motion_phase == "unlean_approach" and q_t[2] < UNLEAN_APPROACH_J3_MIN:
                return False
            q_prev = q_t
            for _ in range(35):
                if float(np.max(np.abs(q_t - self.q_target))) <= 2e-4:
                    break
                yield self._emit_toward(q_t, grip, max_step=max_step, want_vision=want_vision)
        for _ in range(settle):
            self.raw_vision_only = raw_vision_on_settle and not want_vision
            yield self._emit_toward(q_prev, grip, max_step=max_step, want_vision=want_vision or raw_vision_on_settle)
            err = float(np.max(np.abs(self.proprio["joint_pos"] - q_prev)))
            vel = float(np.max(np.abs(self.proprio["joint_vel"])))
            if err < tol and vel < 0.05:
                break

    def _grip_hold(
        self,
        grip: float,
        *,
        steps: int = 14,
        early_stop: bool = True,
        want_vision: bool = False,
    ) -> Iterator[StepCommand]:
        prev_g = self.proprio["gripper"]
        still = 0
        for i in range(steps):
            # Request vision on the last step if caller wants fresh perception next
            wv = want_vision and (i == steps - 1)
            yield self._emit_hold(grip, want_vision=wv)
            cur_g = self.proprio["gripper"]
            if early_stop and i >= 6 and abs(cur_g - prev_g) < 0.0025:
                still += 1
                if still >= 3:
                    break
            else:
                still = 0
            prev_g = cur_g

    def _ensure_safe_height(self, min_z: float, grip: float, *, wrist_up: bool = False) -> Iterator[StepCommand]:
        cur_p, cur_r = fk_pose(self.q_target)
        if cur_p[2] < min_z:
            yield from self._move_cartesian(
                np.array([cur_p[0], cur_p[1], min_z + 0.02], dtype=np.float64),
                cur_r,
                grip,
                pos_speed=0.024,
                settle=1,
                wrist_up=wrist_up,
            )

    def _move_to_vantage(self, grip: float = 0.75, *, goal: GoalSpec | None = None) -> Iterator[StepCommand]:
        """Move arm high over +y / fixture side on the standard wrist-down branch."""
        cur_p, _ = fk_pose(self.q_target)
        if cur_p[2] < 0.28:
            yield from self._ensure_safe_height(0.28, grip)
        # v13 port: upstream vantage over the old fixture position, moved with the fixture
        vantage_pos = np.array([0.62 + V13.FIXTURE_SHIFT[0], 0.14 + V13.FIXTURE_SHIFT[1], 0.34], dtype=np.float64)
        vantage_rot = down_mat(0.0)
        # Solve near HOME_Q so we cleanly reset to the standard elbow-up wrist-down branch when empty
        q_v = self.ik.solve(vantage_pos, vantage_rot, HOME_Q).q
        q_cur = self.q_target.copy()
        def fast_vantage():
            standard = _nearest_high_wrist_goal(q_v, q_cur)
            if goal is not None and cur_p[2] >= HIGH_TRANSIT_Z and abs(float(standard[5] - q_cur[5])) > math.pi / 2:
                alt = standard.copy()
                alt[5] = wrap_angle(float(standard[5] + math.pi))
                alt = _nearest_high_wrist_goal(alt, q_cur)
                if (
                    abs(float(alt[5] - q_cur[5])) < abs(float(standard[5] - q_cur[5]))
                    and safety_configuration_ok(alt)
                    and clearance_penalty(alt) == 0.0
                ):
                    return alt, standard
            return standard, None

        fallback = None
        if _fast_path_enabled():
            q_v, fallback = self._with_optimization("RC_FAST_PATH", fast_vantage, (q_v, None))
        if q_cur[4] * q_v[4] < 0.0:
            q_mid = 0.5 * (q_cur + q_v)
            q_mid[1] = min(float(q_mid[1]), -1.55)
            q_mid[2] = min(float(q_mid[2]), 1.75)
            yield from self._move_joint(q_mid, grip, settle=0, want_vision=False)
        yield from self._move_joint(q_v, grip, settle=2, want_vision=False)
        yield self._emit_hold(grip, want_vision=True)
        if fallback is not None:
            def matches_target():
                part = self._select(goal)
                return (part is not None and getattr(part, "confidence", 0.0) >= 0.45
                        and getattr(part, "raw_kind", None) == getattr(goal, "part_model", ""))

            if not self._with_optimization("RC_FAST_PATH", matches_target, False):
                yield from self._move_joint(fallback, grip, settle=2, want_vision=False)
                yield self._emit_hold(grip, want_vision=True)

    # ------------------------------------------------------------------ perception helpers

    def _select(
        self,
        goal: GoalSpec,
        *,
        min_confidence: float = 0.25,
        ignore_seated: bool = True,
    ) -> PartEstimate | None:
        if self.scene is None:
            return None
        options = dict(min_confidence=min_confidence, ignore_seated=ignore_seated, exclude_decoys=self._decoys)
        part = select_target_part(self.scene, goal, **options)
        if part is None and self._decoys and os.environ.get("RC_TARGET_FIX", "1") == "1":
            part = select_target_part(self.scene, goal, allow_duplicate_target=True, **options)
            if part is not None:
                self.target_fix_activations.add(goal.goal_id)
        return part

    def _nbv_resolve_target(self, goal: GoalSpec, *, grip: float = 0.75) -> Iterator[StepCommand]:
        """NBV v3: policy-observable stereo trigger + Mask R-CNN wrist masks + twin silhouette margin gate.

        Default-on (RC_WRIST_NBV=1; opt out via RC_WRIST_NBV=0). Wrapped in _with_optimization so any failure falls back
        transparently to the default 88da04e planner path. Never overwrites calibrated stereo
        or fixture/seat poses.
        """
        if os.environ.get("RC_WRIST_NBV", "1") != "1":
            return
        if id(goal) in self._nbv_resolved_goals:
            return
        max_looks = int(os.environ.get("RC_WRIST_NBV_MAX_LOOKS", "2"))
        if self._nbv_looks_used >= max_looks or self.scene is None:
            return

        def _load_nbv():
            from . import twin_nbv as NBV
            return NBV

        NBV = self._with_optimization("RC_WRIST_NBV", _load_nbv, None)
        if NBV is None:
            self._nbv_resolved_goals.add(id(goal))
            return

        pre_nbv_part = self._select(goal)
        trig_res = self._with_optimization(
            "RC_WRIST_NBV",
            lambda: NBV.should_trigger_stereo_nbv(self.scene, goal, selected_part=pre_nbv_part),
            (False, "error_fallback", None),
        )
        should_fire, trig_reason, trig_part = trig_res
        self._nbv_logs.append({
            "goal_kind": goal.part_kind,
            "goal_model": getattr(goal, "part_model", None),
            "trigger": bool(should_fire),
            "reason": trig_reason,
        })
        if not should_fire:
            self._nbv_resolved_goals.add(id(goal))
            return

        twin = self._with_optimization("RC_WRIST_NBV", NBV.get_twin_renderer, None)
        if twin is None:
            self._nbv_resolved_goals.add(id(goal))
            return

        fixture_observed = self.scene.fixture_xy is not None
        fx_xy = self.scene.fixture_xy if fixture_observed else np.array([0.62, 0.16])
        fx_yaw = float(self.scene.fixture_yaw)
        fx_xyyaw = np.array([float(fx_xy[0]), float(fx_xy[1]), fx_yaw], dtype=np.float64)

        if trig_part is not None:
            search_xy = trig_part.position[:2].copy()
            search_z = float(trig_part.position[2])
        elif fixture_observed and goal.part_kind == "bolt":
            search_xy = np.asarray(fx_xy, dtype=np.float64) + np.array([0.0, -0.095], dtype=np.float64)
            search_z = 0.030
        else:
            clusters = self._with_optimization(
                "RC_WRIST_NBV",
                lambda: NBV.rank_candidate_clusters(self.scene, goal, exclude_decoys=self._decoys),
                [],
            )
            if not clusters:
                self._nbv_resolved_goals.add(id(goal))
                return
            _idx, cand_part, _hyps = clusters[0]
            search_xy = cand_part.position[:2].copy()
            search_z = float(cand_part.position[2])

        prev_dirs: list[np.ndarray] = []
        hyps: list[Any] = []
        committed_hyp: Any | None = None
        goal_looks = 0

        while self._nbv_looks_used < max_looks and goal_looks < max_looks:
            t_plan = time.perf_counter()
            cur_xy = hyps[0].xy if hyps else search_xy
            cur_z = float(hyps[0].position[2]) if hyps else search_z
            cands = self._with_optimization(
                "RC_WRIST_NBV",
                lambda: NBV.generate_candidate_views(cur_xy, cur_z, self.q_target, self.ik),
                [],
            )
            if not cands:
                break

            def _pick_view():
                if goal_looks == 0:
                    b = NBV._solve_named_view(
                        "wrist_tilt30_ny_wide",
                        np.array([cur_xy[0], cur_xy[1], cur_z], dtype=np.float64),
                        0.34,
                        60.0,
                        -90.0,
                        self.q_target,
                        self.ik,
                    )
                    if b is None:
                        b = next((c for c in cands if c.get("name") == "wrist_tilt30_ny"), cands[0])
                    return b
                if hyps:
                    return NBV.select_disagreement_view(twin, cands, hyps, fx_xyyaw, self.q_target, prev_dirs)
                return next(
                    (c for c in cands if not any(float(np.dot(c["view_dir"], pv)) > 0.94 for pv in prev_dirs)),
                    cands[0],
                )

            best = self._with_optimization("RC_WRIST_NBV", _pick_view, None)
            plan_s = time.perf_counter() - t_plan
            if best is None:
                break

            prev_dirs.append(best["view_dir"])
            prev_phase = self.motion_phase
            self.motion_phase = "transit"
            try:
                yield from self._move_joint(best["q"], grip, settle=2, want_vision=False)
                yield self._emit_hold(grip, want_vision=True)
            finally:
                self.motion_phase = prev_phase

            self._nbv_looks_used += 1
            goal_looks += 1

            upd_res = self._with_optimization(
                "RC_WRIST_NBV",
                lambda: NBV.update_hypotheses_v3_partdet(
                    twin,
                    self.obs,
                    fx_xyyaw,
                    goal,
                    prev_hyps=hyps if hyps else None,
                    fixture_observed=fixture_observed,
                ),
                (hyps, {"status": "error_fallback"}),
            )
            hyps, info = upd_res
            self._nbv_logs.append({
                "goal_kind": goal.part_kind,
                "look": self._nbv_looks_used,
                "view_name": best.get("name", ""),
                "n_cands": len(cands),
                "plan_s": round(plan_s, 3),
                **info,
            })

            if info.get("status") == "updated" and hyps:
                top_h = hyps[0]
                w_margin = float(info.get("w_margin", 0.0))
                iou_margin = float(info.get("iou_margin", 0.0))
                if goal_looks == 1:
                    if top_h.wrist_iou >= 0.42 and w_margin >= 0.20 and iou_margin >= 0.05:
                        committed_hyp = top_h
                        break
                else:
                    if top_h.wrist_iou >= 0.35 and w_margin >= 0.12:
                        committed_hyp = top_h
                        break

        self._nbv_resolved_goals.add(id(goal))
        # Never overwrite side-camera fixture/seat poses or any valid stereo/calibrated pose;
        # commit only when no valid stereo pose existed and the margin gate passed.
        if committed_hyp is not None and not NBV.has_valid_stereo_pose(pre_nbv_part, scene=self.scene):
            self._nbv_commits += 1
            best_est = committed_hyp.to_part_estimate()
            self.tracker.reset_part()
            self.tracker.update_part(best_est)
            if hasattr(goal, "target_xy") and getattr(goal, "target_xy") is not None:
                goal.target_xy = best_est.position[:2].copy()
        elif pre_nbv_part is not None and goal_looks > 0:
            self.tracker.reset_part()
            self.tracker.update_part(pre_nbv_part)
        LOG.info(
            "NBV_SUMMARY goal=%s NBV_looks=%d NBV_commits=%d NBV_fallback_exceptions=%d",
            goal.part_kind,
            self._nbv_looks_used,
            self._nbv_commits,
            len(self._nbv_fallback_exceptions),
        )

    def _observe_target(
        self,
        goal: GoalSpec,
        *,
        grip: float = 0.75,
        min_samples: int = 1,
        max_wait: int = 5,
        accept=None,
    ) -> Iterator[StepCommand]:
        """Collect filtered vision observations of `goal`'s target part without moving."""
        for _ in range(max_wait):
            cand = self._select(goal)
            if cand is not None and (accept is None or accept(cand)):
                self.tracker.update_part(cand)
                if self.tracker.part_count >= min_samples:
                    break
            yield self._emit_hold(grip, want_vision=True)
        if os.environ.get("RC_WRIST_NBV", "1") == "1":
            yield from self._nbv_resolve_target(goal, grip=grip)

    def _get_filtered_fixture(self) -> tuple[dict[str, np.ndarray], float, np.ndarray]:
        if self.scene is None:
            from .scene_interface import normalize_scene
            return self.tracker.filtered_fixture(normalize_scene({}))
        return self.tracker.filtered_fixture(self.scene)

    def _held_bolt_endpoints_from_frame(self, model, geom, center, local_axis, background):
        from .vision import observe_held_bolt

        if self.scene is None:
            return None
        ee, rot = self.proprio["ee_pos"], self.proprio["ee_rot"]
        _, yaw, xy = self._get_filtered_fixture()
        pose = observe_held_bolt(
            self.obs, self.scene.raw.get("cameras", {}), np.r_[xy, yaw], model,
            ee + rot @ center, site_rot_from_zx(rot[:, 2], rot @ local_axis), background,
        )
        if pose is None:
            return None
        pos, part_rot = pose
        return _held_bolt_endpoints(rot.T @ (pos - ee), geom, rot.T @ part_rot[:, 0])

    def _align_before_release(self, seat_id, held_points, final_z, *, wrist_up=False):
        if not _place_q_enabled():
            return
        ee, rot = self.proprio["ee_pos"], self.proprio["ee_rot"]
        if ee[2] > final_z + 0.004:
            return
        seats, _, _ = self._get_filtered_fixture()
        if seat_id not in seats:
            return
        # The midpoint minimizes the worse of the two projected bolt endpoint errors.
        center_xy = ee[:2] + (rot @ held_points.mean(axis=0))[:2]
        shift = seats[seat_id][:2] - center_xy
        distance = float(np.linalg.norm(shift))
        if not 0.00045 < distance <= 0.005:
            return
        target, commanded_rot = fk_pose(self.q_target)
        target[:2] += shift * min(1., 0.002 / distance)
        yield from self._move_cartesian(target, commanded_rot, 0., pos_speed=0.004,
                                        max_step=0.015, settle=2, wrist_up=wrist_up)

    def _h07_held_bolt_endpoints_from_frame(self, model, geom, center, local_axis, background):
        from .vision import observe_h07_held_bolt

        if self.scene is None:
            return None
        ee, rot = self.proprio["ee_pos"], self.proprio["ee_rot"]
        _, yaw, xy = self._get_filtered_fixture()
        prior = ee + rot @ center
        pose = self._with_optimization(
            "RC_H07_INSERT",
            lambda: observe_h07_held_bolt(
                self.obs, self.scene.raw.get("cameras", {}), np.r_[xy, yaw], model,
                prior, site_rot_from_zx(rot[:, 2], rot @ local_axis), background,
            ),
            None,
        )
        if pose is None:
            return None
        pos, part_rot = pose
        if not np.linalg.norm(pos - prior) <= .003:
            return None
        return _held_bolt_endpoints(rot.T @ (pos - ee), geom, rot.T @ part_rot[:, 0])

    def _h07_washer_hole(self, goal, images, center):
        from .vision import observe_washer_hole

        if self.scene is None:
            return None
        return self._with_optimization(
            "RC_H07_INSERT",
            lambda: observe_washer_hole(images, self.scene.raw.get("cameras", {}), goal.washer_model, center),
            None,
        )

    def _h07_needs_settle(self, goal, hover_images, washer_center):
        if goal.part_model == "bolt_m30x100":
            return True
        for images in reversed(hover_images):
            xy = self._h07_washer_hole(goal, images, washer_center)
            if xy is not None:
                return _h07_washer_is_offset(washer_center[:2], xy)
        return False

    def _clear_table_spot(self, exclude_xy: np.ndarray | None = None) -> np.ndarray:
        """Choose a free table XY on the -y side away from fixture and detected parts."""
        others: list[np.ndarray] = []
        if self.scene is not None:
            for p in self.scene.parts:
                if exclude_xy is not None and float(np.linalg.norm(p.position[:2] - exclude_xy)) < 0.03:
                    continue
                others.append(p.position[:2])

        # v13 port: the parts' side moved with the fixture (tabletop.LAYOUT_SHIFT)
        sx, sy = V13.LAYOUT_SHIFT
        best_xy = np.array([0.66 + sx, -0.22 + sy], dtype=np.float64)
        best_score = -1e9
        for x in np.linspace(0.56 + sx, 0.84 + sx, 8):
            for y in np.linspace(-0.34 + sy, -0.14 + sy, 7):
                p = np.array([x, y], dtype=np.float64)
                if math.hypot(x, y) > 0.95:
                    continue
                d_fix = self.scene.fixture_distance(p) if self.scene is not None else 0.12
                if d_fix < 0.075:
                    continue
                d_oth = min((float(np.linalg.norm(p - o)) for o in others), default=1.0)
                score = min(d_fix, d_oth) - 0.1 * float(np.linalg.norm(p - np.array([0.70 + sx, -0.22 + sy])))
                if score > best_score:
                    best_score = score
                    best_xy = p
        return best_xy

    def _hover_and_descend_with_nudge_watch(
        self,
        goal: GoalSpec,
        compute_grasp_fn,
        *,
        attempt: int = 0,
        keep_flat_bolt_track: bool = False,
        capture_hover_images: bool = False,
    ) -> Iterator[StepCommand]:
        """Hover over target, refine pose with vision, then descend watching for nudges.

        `compute_grasp_fn(part, seats, fyaw, ref_yaw)` returns
        `(grasp_pos, grasp_rot, g_open, hover_z, meta_dict)`.
        Stores final grasp result in `self._last_grasp_meta`.
        """
        self.motion_phase = "transit"
        part = self.tracker.filtered_part()
        assert part is not None
        anchor = part if keep_flat_bolt_track and part.pose_hint == "lying" else None

        def accept(candidate):
            return anchor is None or _matches_flat_bolt_track(anchor, candidate)

        seats, fyaw, _ = self._get_filtered_fixture()
        ref_yaw = self._cur_ee_yaw()
        grasp_pos, grasp_rot, g_open, hover_z, meta = compute_grasp_fn(part, seats, fyaw, ref_yaw)
        wrist_refine = WRIST_REFINE_ENABLED and getattr(goal, "part_kind", None) == "bolt"
        if wrist_refine:
            hover_z = max(float(part.position[2]) + WRIST_HOVER_HEIGHT_M, float(grasp_pos[2]) + 0.08)

        # Small deterministic retry offset if previous attempt missed
        retry_offsets = (
            np.array([0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, -0.002]),
            np.array([0.004, 0.0, -0.002]),
            np.array([-0.004, 0.004, -0.002]),
        )
        r_off = retry_offsets[attempt % len(retry_offsets)]

        # 1. Lift clear first if currently low
        yield from self._ensure_safe_height(max(0.24, hover_z - 0.02), g_open)

        # 2. Move to hover above part (no need to run vision during transit before arrival)
        hover_pos = np.array([grasp_pos[0], grasp_pos[1], hover_z], dtype=np.float64)
        q_hover = self.ik.solve(hover_pos, grasp_rot, self.q_target).q
        def fast_hover():
            standard = _nearest_high_wrist_goal(q_hover, self.q_target)
            yaw = meta.get("grasp_yaw")
            if getattr(goal, "seat_id", None) == "tray" and meta.get("mode") != "leaning" and yaw is not None:
                shorter = _shorter_tray_hover(self.ik, hover_pos, yaw, self.q_target, standard)
                if shorter is not None:
                    return shorter
            return standard, None

        fast_hover_yaw = None
        if _fast_path_enabled():
            q_hover, fast_hover_yaw = self._with_optimization("RC_FAST_PATH", fast_hover, (q_hover, None))
        hover_motion = self._move_joint(q_hover, g_open, settle=2, want_vision=False)
        if goal.seat_id == "bore_m16":
            hover_motion = self._bolt_transit_motion(hover_motion)
        yield from hover_motion
        yield self._emit_hold(g_open, want_vision=True)
        hover_images = [dict(self.obs.get("images") or {})] if capture_hover_images else []

        # 3. Collect 1 clean close-range frame at hover (arm settled; avoids redundant identical renders)
        self.tracker.reset_part()
        observe_options = {"accept": accept} if anchor is not None else {}
        yield from self._observe_target(goal, grip=g_open, min_samples=1, max_wait=3, **observe_options)

        refined = self.tracker.filtered_part()
        if os.environ.get("RC_FIX_TARGET_GATE", "0") == "1" and refined is None:
            yield from self._move_to_vantage(grip=g_open)
            yield from self._observe_target(goal, grip=g_open, min_samples=1, max_wait=4, **observe_options)
            refined = self.tracker.filtered_part()
            if refined is None:
                self._last_grasp_meta = {"target_rejected": True}
                return
        if refined is not None and accept(refined) and refined.confidence >= 0.45 and not _lost_bolt_hover_mask(part, refined):
            # Keep original estimate if hover view was degraded/occluded by the gripper itself
            if (
                os.environ.get("RC_FIX_TARGET_GATE", "0") == "1"
                or float(np.linalg.norm(refined.position[:2] - part.position[:2])) < 0.08
                or refined.confidence >= 0.65
            ):
                part = refined
        if wrist_refine:
            wrist_candidates = []
            for _ in range(3):
                yield self._emit_hold(g_open, want_vision=True)
                if self.scene is None:
                    continue
                candidates = [
                    p for p in self.scene.parts
                    if p.kind == "bolt"
                    and accept(p)
                    and (not getattr(goal, "part_model", None) or p.raw_kind == goal.part_model)
                    and "wrist" in (p.extra.get("views") or [])
                    and p.confidence >= 0.55
                ]
                if candidates:
                    candidate = min(
                        candidates,
                        key=lambda p: float(np.linalg.norm(p.position[:2] - part.position[:2])),
                    )
                    if float(np.linalg.norm(candidate.position[:2] - part.position[:2])) <= 0.10:
                        wrist_candidates.append(candidate)
            if wrist_candidates:
                positions = np.asarray([p.position for p in wrist_candidates], float)
                spread = float(np.max(np.linalg.norm(positions[:, :2] - np.median(positions[:, :2], axis=0), axis=1)))
                strongest = max(wrist_candidates, key=lambda p: p.confidence)
                if spread <= 0.025 and (len(wrist_candidates) >= 2 or strongest.confidence >= 0.80):
                    axes = []
                    for candidate in wrist_candidates:
                        axis = candidate.axis.copy()
                        if float(np.dot(axis, strongest.axis)) < 0.0:
                            axis = -axis
                        axes.append(axis)
                    axis = np.mean(axes, axis=0)
                    axis /= max(float(np.linalg.norm(axis)), 1e-9)
                    part = replace(
                        part,
                        position=np.median(positions, axis=0),
                        axis=axis,
                        yaw=math.atan2(float(axis[1]), float(axis[0])),
                        confidence=float(np.mean([p.confidence for p in wrist_candidates])),
                    )
                    logger = getattr(self, "_log", None)
                    if logger:
                        logger(
                            "wrist_refinement",
                            confidence=round(float(part.confidence), 3),
                            xy_m=[round(float(v), 4) for v in part.position[:2]],
                            yaw_rad=round(float(part.yaw), 4),
                            observations=len(wrist_candidates),
                            spread_mm=round(spread * 1000.0, 1),
                        )
        seats, fyaw, _ = self._get_filtered_fixture()
        grasp = None if fast_hover_yaw is None else self._with_optimization(
            "RC_FAST_PATH", lambda: compute_grasp_fn(part, seats, fyaw, fast_hover_yaw), None,
        )
        if grasp is None:
            grasp = compute_grasp_fn(part, seats, fyaw, self._cur_ee_yaw())
        grasp_pos, grasp_rot, g_open, hover_z, meta = grasp
        if wrist_refine:
            hover_z = max(float(part.position[2]) + WRIST_HOVER_HEIGHT_M, float(grasp_pos[2]) + 0.08)
        if meta.get("washer_grasp") is not None:
            r_off[2] = 0.
        grasp_pos = grasp_pos + r_off

        # Re-align at hover if refined xy shifted > 4 mm
        cur_p, _ = fk_pose(self.q_target)
        if float(np.linalg.norm(grasp_pos[:2] - cur_p[:2])) > 0.004:
            hover_pos = np.array([grasp_pos[0], grasp_pos[1], hover_z], dtype=np.float64)
            realign_motion = self._move_cartesian(
                hover_pos, grasp_rot, g_open, pos_speed=0.020, settle=2, want_vision=False
            )
            if goal.seat_id == "bore_m16":
                realign_motion = self._bolt_transit_motion(realign_motion)
            yield from realign_motion

        # 4. Descend vertically to grasp_pos, with a single midpoint nudge check before gripper occlusion
        self.motion_phase = "contact"
        nudge_recoveries = 0
        while True:
            pos0, rot0 = fk_pose(self.q_target)
            dist = float(np.linalg.norm(grasp_pos - pos0))
            n_seg = max(1, int(math.ceil(dist / 0.014)))
            mid_seg = max(1, n_seg // 3)
            q_prev = self.q_target.copy()
            nudged = False
            checked_mid = False

            for i in range(1, n_seg + 1):
                t = i / n_seg
                p_t = pos0 + t * (grasp_pos - pos0)
                r_t = slerp_rot(rot0, grasp_rot, t)
                q_t = self.ik.solve(p_t, r_t, q_prev).q
                q_prev = q_t

                do_check_now = (
                    (not checked_mid)
                    and (i == mid_seg)
                    and (p_t[2] > grasp_pos[2] + 0.045)
                    and (nudge_recoveries < 2)
                )
                for k_step in range(25):
                    if float(np.max(np.abs(q_t - self.q_target))) <= 2e-4:
                        break
                    req_vis = do_check_now and (k_step == 0)
                    yield self._emit_toward(q_t, g_open, max_step=0.042, want_vision=req_vis)
                    if do_check_now and (k_step == 1):
                        checked_mid = True
                        if capture_hover_images:
                            hover_images.append(dict(self.obs.get("images") or {}))
                        live = self._select(goal, min_confidence=0.60)
                        if live is not None and accept(live):
                            shift = float(np.linalg.norm(live.position[:2] - part.position[:2]))
                            if shift > 0.025 and live.confidence >= 0.65:
                                nudged = True
                                nudge_recoveries += 1
                                break
                if nudged:
                    break

            if not nudged:
                # Settle briefly at grasp pose
                for _ in range(4):
                    yield self._emit_toward(q_prev, g_open, max_step=0.035, want_vision=False)
                    err = float(np.max(np.abs(self.proprio["joint_pos"] - q_prev)))
                    vel = float(np.max(np.abs(self.proprio["joint_vel"])))
                    if err < 0.008 and vel < 0.04:
                        break
                break

            # Recover from nudge: lift back to hover and re-estimate
            self.motion_phase = "transit"
            cur_p, cur_r = fk_pose(self.q_target)
            yield from self._move_cartesian(
                np.array([cur_p[0], cur_p[1], hover_z], dtype=np.float64),
                cur_r,
                g_open,
                pos_speed=0.025,
                settle=1,
                want_vision=False,
            )
            yield self._emit_hold(g_open, want_vision=True)
            self.tracker.reset_part()
            yield from self._observe_target(goal, grip=g_open, min_samples=1, max_wait=4, **observe_options)
            updated = self.tracker.filtered_part()
            if updated is not None and accept(updated):
                part = updated
            seats, fyaw, _ = self._get_filtered_fixture()
            grasp_pos, grasp_rot, g_open, hover_z, meta = compute_grasp_fn(part, seats, fyaw, self._cur_ee_yaw())
            hover_pos = np.array([grasp_pos[0], grasp_pos[1], hover_z], dtype=np.float64)
            yield from self._move_cartesian(hover_pos, grasp_rot, g_open, pos_speed=0.022, settle=2, want_vision=False)

            self.motion_phase = "contact"

        meta = dict(meta)
        meta["part"] = part
        meta["grasp_ee_pos"] = self.proprio["ee_pos"].copy()
        meta["grasp_rot"] = grasp_rot.copy()
        if capture_hover_images:
            meta["hover_images"] = hover_images
        self._last_grasp_meta = meta

    # ------------------------------------------------------------------ Skill 1: Tray pick-and-place

    def _compute_tray_grasp(
        self,
        goal: GoalSpec,
        part: PartEstimate,
        seats: dict[str, np.ndarray],
        fyaw: float,
        ref_yaw: float,
        *,
        sized_washer: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float, float, dict[str, Any]]:
        pos = part.position
        if goal.part_kind == "washer":
            grasp = (washer_grasp(part.raw_kind)
                     if sized_washer or (goal.seat_id == "tray" and not getattr(goal, "relation", None)) else None)
            geom = FASTENER_GEOM["washer_m33"]
            grasp_yaw = nearest_pi_yaw(fyaw, ref_yaw)
            z_tip = (grasp.reach + grasp.clearance if grasp is not None else
                     max(float(pos[2]) - 0.5 * geom["thickness"], 0.0)
                     + active_embodiment.get().gripper.pad_tip_washer + 0.0015)
            grasp_pos = np.array([float(pos[0]), float(pos[1]), z_tip], dtype=np.float64)
            meta = {"mode": "washer", "grasp_yaw": grasp_yaw}
            if grasp is not None:
                meta["washer_grasp"] = grasp
            return grasp_pos, down_mat(grasp_yaw), 0.82, 0.24, meta

        # Bolt (M30x60 or generic)
        geom = FASTENER_GEOM.get(goal.part_model, FASTENER_GEOM["bolt_m30x100"])
        pad_tip = active_embodiment.get().gripper.pad_tip_bolt_m30
        mode = part.pose_hint
        if mode == "standing":
            # Standing on head, shank points straight up: grip upper shank above head
            grasp_yaw = nearest_pi_yaw(fyaw + math.pi / 2.0, ref_yaw)
            z_tip = geom["head_height"] + 0.015 + pad_tip
            grasp_pos = np.array([float(pos[0]), float(pos[1]), z_tip], dtype=np.float64)
            return grasp_pos, down_mat(grasp_yaw), 0.65, 0.27, {"mode": "standing", "grasp_yaw": grasp_yaw}

        if mode == "leaning":
            # Leaning against fixture -y face: point +x toward fixture wall so camera (-x) stays away
            # Fixture -y inward normal is [-sin(fyaw), cos(fyaw)]
            ax_xy = part.axis[:2]
            if float(np.linalg.norm(ax_xy)) > 0.15:
                # Ensure we point gripper +x into the fixture wall (+y_fixture)
                wall_in = np.array([-math.sin(fyaw), math.cos(fyaw)], dtype=np.float64)
                dir_xy = ax_xy / float(np.linalg.norm(ax_xy))
                if float(np.dot(dir_xy, wall_in)) < 0.0:
                    dir_xy = -dir_xy
                grasp_yaw = math.atan2(float(dir_xy[1]), float(dir_xy[0]))
            else:
                grasp_yaw = math.atan2(math.cos(fyaw), -math.sin(fyaw))
            z_tip = max(float(pos[2]) - 0.010, 0.022) + pad_tip
            grasp_pos = np.array([float(pos[0]), float(pos[1]), z_tip], dtype=np.float64)
            return grasp_pos, down_mat(grasp_yaw), 0.65, 0.27, {"mode": "leaning", "grasp_yaw": grasp_yaw}

        # Lying bolt: align gripper +x along bolt horizontal axis so fingers pinch across shank
        ax_xy = part.axis[:2]
        if float(np.linalg.norm(ax_xy)) > 0.15:
            bolt_yaw = math.atan2(float(ax_xy[1]), float(ax_xy[0]))
        else:
            bolt_yaw = part.yaw
        grasp_yaw = (
            bolt_yaw if part.axis_directed and _stand_tray_requested(str(self.obs.get("instruction") or ""))
            else nearest_pi_yaw(bolt_yaw, ref_yaw)
        )
        # If axis is explicitly directed (tip->head), shift +3 mm toward head on shank; else stay at center
        p_shank = pos.copy()
        if part.axis_directed:
            p_shank = pos + 0.003 * part.axis
        z_tip = max(float(p_shank[2]) - 0.5 * geom["diameter"], 0.004) + pad_tip
        grasp_pos = np.array([float(p_shank[0]), float(p_shank[1]), z_tip], dtype=np.float64)
        return (
            grasp_pos,
            down_mat(grasp_yaw),
            0.65,
            0.25,
            {"mode": "lying", "grasp_yaw": grasp_yaw, "bolt_yaw": bolt_yaw},
        )

    def _execute_tray_goal(self, goal: GoalSpec) -> Iterator[StepCommand]:
        gripper = active_embodiment.get().gripper
        stand = goal.part_kind == "bolt" and _stand_tray_requested(str(self.obs.get("instruction") or ""))
        max_attempts = 4
        legacy_min_grip = self._min_grip_for_part(goal.part_model)
        self.motion_phase = "transit"

        for attempt in range(max_attempts):
            # 1. Observe target part (move to clear vantage if not yet detected or on retry)
            self.tracker.reset_part()
            if attempt > 0:
                yield from self._move_to_vantage(grip=0.75)
            yield from self._observe_target(goal, grip=0.75, min_samples=1, max_wait=3)

            if self.tracker.filtered_part() is None:
                # Could be occluded by parked gripper at HOME_Q -> move to clear vantage and look again
                yield from self._move_to_vantage(grip=0.75)
                yield from self._observe_target(goal, grip=0.75, min_samples=1, max_wait=4)

            part = self.tracker.filtered_part()
            if part is None:
                # Check if target part is already seated in tray
                if self.scene is not None:
                    all_kind = [p for p in self.scene.parts if p.kind == goal.part_kind]
                    if all_kind and all(is_part_in_seat(p, goal.seat_id, self.scene) for p in all_kind):
                        return
                continue

            # 2. Hover, refine, descend (with nudge watch)
            yield from self._hover_and_descend_with_nudge_watch(
                goal,
                lambda p, s, fy, ry: self._compute_tray_grasp(goal, p, s, fy, ry),
                attempt=attempt,
            )
            meta = self._last_grasp_meta
            if meta.get("target_rejected"):
                continue
            mode = meta["mode"]
            grasp = meta.get("washer_grasp")
            close = grasp.close if grasp is not None else 0.
            min_grip = grasp.min_hold if grasp is not None else legacy_min_grip
            model = meta["part"].raw_kind if stand else ""
            if stand and model in FASTENER_GEOM:
                min_grip = self._min_grip_for_part(model)

            # 3. Close gripper
            close_steps = 16 if goal.part_kind == "washer" else 14
            yield from self._grip_hold(close, steps=close_steps, early_stop=True, want_vision=False)
            self.motion_phase = "transit"

            # 4. Lift and verify grasp purely via proprio gripper reading
            cur_p, cur_r = fk_pose(self.q_target)
            lift_z = 0.26 if goal.part_kind == "washer" else 0.295
            yield from self._move_cartesian(
                np.array([cur_p[0], cur_p[1], lift_z], dtype=np.float64),
                cur_r,
                close,
                pos_speed=0.026,
                settle=1,
            )

            g_now = self.proprio["gripper"]
            if g_now < min_grip or g_now > 0.78:
                # Missed grasp or dropped during lift -> open and retry
                yield from self._grip_hold(0.75, steps=8, early_stop=True, want_vision=True)
                continue

            # 5. Carry over tray center, aligning lying bolt with tray's 222 mm long axis
            self.motion_phase = "transit"
            seats, fyaw, _ = self._get_filtered_fixture()
            tray_xyz = seats["tray"]
            if stand and model in FASTENER_GEOM:
                if (yield from self._place_standing_tray_bolt(meta, FASTENER_GEOM[model], tray_xyz, lift_z, fyaw)):
                    return
            cur_yaw = self._cur_ee_yaw()
            if goal.part_kind == "bolt" and mode == "lying":
                # Since gripper +x was aligned with bolt axis at grasp, aligning +x with tray long axis
                # (fyaw + pi/2) puts the 78.7 mm bolt lengthwise inside the 222 mm tray!
                place_yaw = nearest_pi_yaw(fyaw + math.pi / 2.0, cur_yaw)
            else:
                place_yaw = cur_yaw

            place_rot = down_mat(place_yaw)
            above_tray = np.array([float(tray_xyz[0]), float(tray_xyz[1]), lift_z], dtype=np.float64)
            carry_pos_step, carry_rot_step = 0.028, 0.18
            if _fast_path_enabled():
                carry_pos_step, carry_rot_step = self._with_optimization(
                    "RC_FAST_PATH",
                    lambda: _tray_carry_spacing(fk_pose(self.q_target)[0][2], self.proprio["ee_pos"][2], lift_z),
                    (carry_pos_step, carry_rot_step),
                )
            yield from self._move_cartesian(
                above_tray, place_rot, close, pos_speed=carry_pos_step, rot_speed=carry_rot_step, settle=2
            )

            # Re-verify still holding part before lowering
            if self.proprio["gripper"] < min_grip:
                yield from self._grip_hold(0.75, steps=8, early_stop=True, want_vision=True)
                continue

            # 6. Lower gently into tray
            self.motion_phase = "contact"
            if goal.part_kind == "washer":
                drop_z = TRAY_FLOOR_Z + 0.006 + (grasp.reach if grasp is not None else gripper.pad_tip_washer)
            elif mode == "standing":
                drop_z = TRAY_FLOOR_Z + 0.036 + gripper.pad_tip_bolt_m30
            elif mode == "leaning":
                drop_z = TRAY_FLOOR_Z + 0.032 + gripper.pad_tip_bolt_m30
            else:
                drop_z = TRAY_FLOOR_Z + 0.018 + gripper.pad_tip_bolt_m30

            lower_pos = np.array([float(tray_xyz[0]), float(tray_xyz[1]), drop_z], dtype=np.float64)
            yield from self._move_cartesian(
                lower_pos, place_rot, close, pos_speed=0.018, max_step=0.040, settle=2
            )

            # 7. Release and retract straight up
            g_rel = 0.82 if goal.part_kind == "washer" else 0.72
            yield from self._grip_hold(g_rel, steps=10, early_stop=True, want_vision=False)
            self.motion_phase = "transit"
            retract_pos = np.array([float(tray_xyz[0]), float(tray_xyz[1]), lift_z], dtype=np.float64)
            yield from self._move_cartesian(
                retract_pos, place_rot, g_rel, pos_speed=0.028, settle=1, want_vision=False
            )

            # 8. Hold for HOLD_STEPS settling and check via vision once settled
            for i in range(10):
                yield self._emit_hold(g_rel, want_vision=(i == 8))

            still_out = self._select(goal, min_confidence=0.60, ignore_seated=True)
            if still_out is not None:
                # Part didn't land inside tray -> retry
                continue
            return

    def _place_standing_tray_bolt(self, meta, geom, tray_xyz, lift_z, fixture_yaw):
        part, grasp_pos, grasp_rot = (meta[k] for k in ("part", "grasp_ee_pos", "grasp_rot"))
        if meta["mode"] != "standing":
            point, orientation = fk_pose(self.q_target)
            carry_height = max(lift_z, .36)
            yield from self._move_cartesian(np.r_[point[:2], carry_height], orientation, 0., pos_speed=.02)
            yield from self._move_cartesian(np.r_[tray_xyz[:2], carry_height], orientation, 0., pos_speed=.021)
        else:
            carry_height = lift_z
        offsets = (math.pi, math.pi / 2, -math.pi / 2, 0.)
        best = self._find_stand_tray_release(part, geom, grasp_pos, grasp_rot, tray_xyz, carry_height,
                                             fixture_yaw, offsets)
        if best is None and meta["mode"] != "standing":
            diagonals = tuple((2 * k + 1) * math.pi / 4 for k in range(4))
            best = self._find_stand_tray_release(part, geom, grasp_pos, grasp_rot, tray_xyz, carry_height,
                                                 fixture_yaw, diagonals)
        if best is None:
            return False
        _, release, rot, high = best
        above, _ = fk_pose(high.q)
        yield from self._move_cartesian(above, rot, 0., rot_speed=.07, max_step=.035, settle=3)
        self.motion_phase = "contact"
        yield from self._move_cartesian(release, rot, 0., pos_speed=.008, max_step=.025, settle=4)
        held_head, held_axis = _held_tray_bolt(part, geom, grasp_pos, grasp_rot)
        current_p, current_r = self.proprio["ee_pos"], self.proprio["ee_rot"]
        head = current_p + current_r @ held_head
        axis = current_r @ held_axis
        if (np.linalg.norm(head[:2] - tray_xyz[:2]) > .045 or axis[2] > -math.cos(.20)
                or not TRAY_FLOOR_Z - .005 <= head[2] <= TRAY_FLOOR_Z + .12):
            self.motion_phase = "transit"
            yield from self._move_cartesian(np.r_[current_p[:2], carry_height], current_r, 0., pos_speed=.012)
            return False
        yield from self._grip_hold(.72, steps=12, early_stop=True, want_vision=False)
        retract = current_p - .045 * current_r[:, 2]
        yield from self._move_cartesian(retract, current_r, .72, pos_speed=.009, settle=2)
        self.motion_phase = "transit"
        yield from self._move_cartesian(np.r_[retract[:2], lift_z], current_r, .72, pos_speed=.018, settle=2)
        return True

    def _find_stand_tray_release(self, part, geom, grasp_pos, grasp_rot, tray_xyz, carry_height, fixture_yaw, offsets):
        best = None
        for offset in offsets:
            yaw = fixture_yaw + offset
            release, rot = _stand_tray_pose(part, geom, grasp_pos, grasp_rot, tray_xyz[:2],
                                            (math.cos(yaw), math.sin(yaw)))
            above = np.r_[release[:2], carry_height]
            high = self.ik.solve(above, rot, self.q_target)
            if not (high.converged and high.clearance_pen == 0.):
                continue
            for gap in (0., .025, .05):
                point = release + (0., 0., gap)
                low = self.ik.solve(point, rot, high.q)
                if low.converged and low.clearance_pen == 0. and np.max(np.abs(low.q - high.q)) < 1.5:
                    if best is None or gap < best[0]:
                        best = gap, point, rot, high
                    break
            if best is not None and best[0] == 0.:
                break
        return best

    # ------------------------------------------------------------------ Skill 2: M16 bolt -> bore_m16

    def _standing_bolt_tip_path(
        self, part: PartEstimate, geom: dict[str, float]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        scene = self.scene
        if scene is None or scene.fixture_confidence < 0.60:
            return None
        gripper = active_embodiment.get().gripper
        xy = part.position[:2]
        other_parts = [p for p in scene.parts if float(np.linalg.norm(p.position[:2] - xy)) > 0.012]
        head_radius = geom["across_flats"] / math.sqrt(3.0)
        approach, sweep = 0.055, 0.035
        fall = geom["length"] + geom["head_height"]
        tip_z = float(part.position[2]) - geom["tip_x"] - 0.016 + gripper.pad_tip_closed
        directions = []
        for yaw in np.arange(8) * (math.pi / 4.0):
            direction = np.array([math.cos(yaw), math.sin(yaw)])
            landing_center = np.r_[xy + (0.5 * fall + sweep) * direction, geom["lying_radius"]]
            if not in_reachable_table(landing_center):
                continue
            corridor = xy + np.linspace(-approach, fall, 12)[:, None] * direction
            clearance = min(scene.fixture_distance(point) - 0.06 for point in corridor)
            for other in other_parts:
                g = FASTENER_GEOM.get(other.raw_kind, {})
                radius = max(
                    0.020,
                    0.5 * (g.get("length", 0.0) + g.get("head_height", 0.0)),
                    g.get("across_flats", 0.0) / math.sqrt(3.0),
                    0.5 * g.get("outer_diameter", 0.0),
                )
                along = float(np.clip((other.position[:2] - xy) @ direction, -approach, fall))
                separation = float(np.linalg.norm(other.position[:2] - xy - along * direction))
                clearance = min(clearance, separation - radius - head_radius - 0.006)
            if clearance > 0.0:
                directions.append((clearance, float(yaw), direction))

        ref_yaw = self._cur_ee_yaw()
        for _, yaw, direction in sorted(directions, key=lambda d: -d[0]):
            rot = down_mat(nearest_pi_yaw(yaw, ref_yaw))
            pre = np.r_[xy - approach * direction, tip_z]
            end = np.r_[xy + sweep * direction, tip_z]
            high = pre.copy()
            high[2] = 0.28
            q = self.q_target
            for pos in (high, pre, 0.5 * (pre + end), end):
                solved = self.ik.solve(pos, rot, q)
                if not solved.converged or solved.clearance_pen != 0.0 or not safety_configuration_ok(solved.q):
                    break
                q = solved.q
            else:
                return high, pre, end, rot
        return None

    def _tip_standing_bolt(self, part: PartEstimate, geom: dict[str, float]) -> Iterator[StepCommand]:
        """Tip the shank from above before using the flat-bolt grasp."""
        path = self._standing_bolt_tip_path(part, geom)
        if path is None:
            return False
        high, pre, end, rot = path
        yield from self._ensure_safe_height(0.28, 0.0)
        yield from self._bolt_transit_motion(
            self._move_cartesian(high, rot, 0.0, pos_speed=0.026, settle=2),
        )
        self.motion_phase = "contact"
        yield from self._move_cartesian(pre, rot, 0.0, pos_speed=0.012, settle=2)
        yield from self._move_cartesian(end, rot, 0.0, pos_speed=0.008, settle=2)
        self.motion_phase = "transit"
        retreat = end.copy()
        retreat[2] = high[2]
        yield from self._move_cartesian(retreat, rot, 0.55, pos_speed=0.020, settle=3, want_vision=True)
        return True

    def _unlean_bolt(
        self, part: PartEstimate, fyaw: float, *, outward_xy: list[float] | None = None,
    ) -> Iterator[StepCommand]:
        """Grasp a bolt off the fixture face and lay it flat on clear table."""
        pos = part.position
        axis = part.axis.copy()
        # Ensure axis points down & away from fixture wall (toward head)
        w_out = np.array([math.sin(fyaw), -math.cos(fyaw), 0.0], dtype=np.float64)
        if outward_xy is not None:
            w_out = np.array([*outward_xy, 0.0], dtype=np.float64)
        if float(axis[2]) > 0.0:
            axis = -axis
        if float(np.linalg.norm(axis)) < 1e-6:
            axis = normalize(np.array([0.5 * w_out[0], 0.5 * w_out[1], -0.866], dtype=np.float64))
        else:
            axis = normalize(axis)
        if outward_xy is None and os.environ.get("RC_WRIST_NBV", "1") == "1":
            ax_h = np.array([float(axis[0]), float(axis[1]), 0.0], dtype=np.float64)
            if float(np.linalg.norm(ax_h)) > 0.15:
                w_out = normalize(ax_h)

        p_grasp = pos - 0.002 * axis
        x_site = axis  # +X along head (down-out) => wrist camera (-X) points UP-in, clear of table
        z_site = normalize((-w_out) - float(np.dot(-w_out, x_site)) * x_site)
        y_site = np.cross(z_site, x_site)
        rot_grasp = np.column_stack([x_site, y_site, z_site])

        p_site_grasp = p_grasp - 0.129 * z_site
        p_site_pre = p_site_grasp - 0.075 * z_site + np.array([0.0, 0.0, 0.03], dtype=np.float64)
        grip_open = 0.46

        yield from self._ensure_safe_height(0.24, grip_open)
        q_pre = self.ik.solve(p_site_pre, rot_grasp, self.q_target).q
        if q_pre[2] < UNLEAN_APPROACH_J3_MIN:
            return False
        yield from self._move_joint(q_pre, grip_open, settle=3)
        if self.q_target[2] < UNLEAN_APPROACH_J3_MIN:
            return False
        reached = yield from self._motion_in_phase(
            self._move_cartesian(p_site_grasp, rot_grasp, grip_open, pos_speed=0.012, settle=3),
            "unlean_approach",
        )
        if reached is False:
            yield from self._move_joint(q_pre, grip_open, settle=2)
            return False
        yield from self._grip_hold(0.0, steps=14, early_stop=True)

        # Pull back from fixture wall and lift
        p_pull = p_site_grasp - 0.070 * z_site + np.array([0.0, 0.0, 0.095], dtype=np.float64)
        yield from self._bolt_transit_motion(
            self._move_cartesian(p_pull, rot_grasp, 0.0, pos_speed=0.018, settle=1)
        )

        if self.proprio["gripper"] < EMPTY_GRIPPER_THRESH:
            # Missed leaning grasp; open and back away so we can re-observe (or bolt already toppled!)
            yield from self._grip_hold(0.55, steps=8, early_stop=True, want_vision=True)
            yield from self._ensure_safe_height(0.26, 0.55)
            return

        # Carry to clear spot on -y table and lay flat
        drop_xy = self._clear_table_spot(exclude_xy=pos[:2])
        rot_flat = site_rot_from_zx(np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]))
        p_above = np.array([float(drop_xy[0]), float(drop_xy[1]), 0.25], dtype=np.float64)
        q_above = self.ik.solve(p_above, rot_flat, self.q_target).q
        yield from self._move_joint(q_above, 0.0, settle=2)

        p_drop = np.array([float(drop_xy[0]), float(drop_xy[1]), 0.146], dtype=np.float64)
        yield from self._move_cartesian(p_drop, rot_flat, 0.0, pos_speed=0.015, settle=3)
        yield from self._grip_hold(0.55, steps=10, early_stop=True)
        yield from self._move_cartesian(p_above, rot_flat, 0.55, pos_speed=0.025, settle=1, want_vision=False)
        yield from self._grip_hold(0.55, steps=6, early_stop=False, want_vision=True)

    def _compute_lying_m16_grasp(
        self,
        part: PartEstimate,
        seats: dict[str, np.ndarray],
        fyaw: float,
        ref_yaw: float,
    ) -> tuple[np.ndarray, np.ndarray, float, float, dict[str, Any]]:
        pos = part.position
        ax_xy = np.array([float(part.axis[0]), float(part.axis[1]), 0.0], dtype=np.float64)
        if float(np.linalg.norm(ax_xy)) < 1e-4:
            ax_xy = np.array([math.cos(part.yaw), math.sin(part.yaw), 0.0], dtype=np.float64)
        else:
            ax_xy = normalize(ax_xy)

        # Grasp on shank near head (+4 mm along +axis toward head => 2.5 mm clear of head bearing face).
        # Point gripperframe -X along +axis (head) so wrist camera (-X) stays UP on vertical insertion!
        d_along = 0.004
        p_grasp = pos + d_along * ax_xy
        rot_grasp = site_rot_from_zx(np.array([0.0, 0.0, -1.0]), -ax_xy)
        z_grasp = max(0.002, float(pos[2]) - 0.008) + active_embodiment.get().gripper.pad_tip_bolt_m16
        grasp_pos = np.array([float(p_grasp[0]), float(p_grasp[1]), z_grasp], dtype=np.float64)
        hover_z = max(0.27, z_grasp + 0.12)
        return grasp_pos, rot_grasp, 0.50, hover_z, {"d_along": d_along, "axis_xy": ax_xy}

    def _contact_descend_bolt(
        self,
        s_pre: np.ndarray,
        s_ins: np.ndarray,
        rot_insert: np.ndarray,
        *,
        spiral: bool = True,
    ) -> Iterator[StepCommand]:
        """Vertical descent into bore_m16 with proprio contact-stall detection and spiral search."""
        # Spiral XY offsets (metres) in case vision/grasp offset puts tip slightly on bore rim
        offsets = (
            (0.0, 0.0),
            (0.005, 0.0),
            (-0.005, 0.0),
            (0.0, 0.005),
            (0.0, -0.005),
            (0.006, 0.006),
            (-0.006, -0.006),
            (0.006, -0.006),
            (-0.006, 0.006),
        )
        for idx, (ox, oy) in enumerate(offsets if spiral else offsets[:1]):
            p_start = s_pre + np.array([ox, oy, 0.0], dtype=np.float64)
            p_end = s_ins + np.array([ox, oy, 0.0], dtype=np.float64)
            if idx > 0:
                # Lift slightly above mouth and shift to next spiral point
                cur_p, _ = fk_pose(self.q_target)
                p_lift = np.array([cur_p[0], cur_p[1], max(float(cur_p[2]) + 0.014, float(s_pre[2]) - 0.006)])
                yield from self._move_cartesian(
                    p_lift, rot_insert, 0.0, pos_speed=0.016, max_step=0.035, settle=1, wrist_up=True
                )
                yield from self._move_cartesian(
                    np.array([p_start[0], p_start[1], p_lift[2]]),
                    rot_insert,
                    0.0,
                    pos_speed=0.016,
                    max_step=0.035,
                    settle=2,
                    wrist_up=True,
                )

            pos0, rot0 = fk_pose(self.q_target)
            dist = float(np.linalg.norm(p_end - pos0))
            n_seg = max(1, int(math.ceil(dist / 0.006)))
            q_prev = self.q_target.copy()
            stall_steps = 0
            stalled = False

            for i in range(1, n_seg + 1):
                t = i / n_seg
                p_t = pos0 + t * (p_end - pos0)
                r_t = slerp_rot(rot0, rot_insert, t)
                q_t = self.ik.solve(p_t, r_t, q_prev, wrist_up=True).q
                q_prev = q_t
                for _ in range(30):
                    if float(np.max(np.abs(q_t - self.q_target))) <= 2e-4:
                        break
                    yield self._emit_toward(q_t, 0.0, max_step=0.030, want_vision=False)
                    # Check proprio vertical lag (contact with fixture top around hole mouth)
                    cmd_p, _ = fk_pose(self.q_target)
                    z_lag = float(self.proprio["ee_pos"][2] - cmd_p[2])
                    if z_lag > 0.0075 and cmd_p[2] > p_end[2] + 0.008:
                        stall_steps += 1
                        if stall_steps >= 6:
                            stalled = True
                            break
                    else:
                        stall_steps = max(0, stall_steps - 1)
                if stalled:
                    break

            if not stalled:
                # Reached insertion depth freely! Settle cleanly.
                for _ in range(5):
                    yield self._emit_toward(q_prev, 0.0, max_step=0.025, want_vision=False)
                    err = float(np.max(np.abs(self.proprio["joint_pos"] - q_prev)))
                    vel = float(np.max(np.abs(self.proprio["joint_vel"])))
                    if err < 0.008 and vel < 0.04:
                        break
                return

    def _execute_bolt_hole_goal(self, goal: GoalSpec) -> Iterator[StepCommand]:
        gripper = active_embodiment.get().gripper
        geom = FASTENER_GEOM.get(goal.part_model, FASTENER_GEOM["bolt_m16x50"])
        seat_geom = SEAT_LOCAL_GEOM.get(goal.seat_id, SEAT_LOCAL_GEOM["bore_m16"])
        min_grip = self._min_grip_for_part(goal.part_model)
        self.motion_phase = "transit"
        fixture_refit = (goal.part_model == "bolt_m16x50" and goal.seat_id == "bore_m16"
                         and fixture_bolt_refit_requested(str(self.obs.get("instruction") or "")))
        hover_options = {"keep_flat_bolt_track": True} if fixture_refit else {}
        align_held_bolt = _h07_insert_requested(goal) and goal.washer_model in WASHER_GEOMETRY
        align_m30 = align_held_bolt and goal.part_model == "bolt_m30x100"
        if align_held_bolt and not align_m30:
            hover_options["capture_hover_images"] = True

        for attempt in range(3):
            self.tracker.reset_part()
            if attempt > 0:
                yield from self._bolt_transit_motion(self._move_to_vantage(grip=0.55, goal=goal))
            yield from self._observe_target(goal, grip=0.55, min_samples=1, max_wait=3)
            if self.tracker.filtered_part() is None:
                yield from self._move_to_vantage(grip=0.55, goal=goal)
                yield from self._observe_target(goal, grip=0.55, min_samples=1, max_wait=4)

            part = self.tracker.filtered_part()
            if part is None:
                return
            seats, fyaw, _ = self._get_filtered_fixture()

            if (
                os.environ.get("RC_UPRIGHT_GRASP", "1") == "1"
                and _standing_bolt_for_tip(part, goal.part_model)
                and (yield from self._tip_standing_bolt(part, geom))
            ):
                self.tracker.reset_part()
                yield from self._observe_target(goal, grip=0.55, min_samples=1, max_wait=4)
                part = self.tracker.filtered_part()
                if part is None:
                    continue
                seats, fyaw, _ = self._get_filtered_fixture()

            # 1. If leaning or standing, lay bolt flat on clear table first, then re-observe
            if part.pose_hint in ("leaning", "standing"):
                outward_xy = None
                if part.pose_hint == "leaning" and os.environ.get("RC_TARGET_FIX", "1") == "1":
                    outward_xy = part.extra.get("lean_face_normal")
                if outward_xy is not None:
                    self.lean_face_activations.add(goal.goal_id)
                if (yield from self._unlean_bolt(part, fyaw, outward_xy=outward_xy)) is False:
                    continue
                self.tracker.reset_part()
                yield from self._observe_target(goal, grip=0.55, min_samples=1, max_wait=4)
                part = self.tracker.filtered_part()
                if part is None:
                    continue
                seats, fyaw, _ = self._get_filtered_fixture()

            # 2. Hover, refine, descend onto lying bolt shank
            yield from self._hover_and_descend_with_nudge_watch(
                goal, self._compute_lying_m16_grasp, attempt=attempt, **hover_options,
            )
            meta = self._last_grasp_meta
            if meta.get("target_rejected"):
                continue
            d_along = float(meta["d_along"])
            ee_at_grasp = meta["grasp_ee_pos"]
            pre_lift_z = float(part.position[2])

            # 3. Close gripper & lift to verify grasp
            yield from self._grip_hold(0.0, steps=14, early_stop=True)
            self.motion_phase = "transit"
            cur_p, cur_r = fk_pose(self.q_target)
            yield from self._move_cartesian(
                np.array([cur_p[0], cur_p[1], 0.28], dtype=np.float64),
                cur_r,
                0.0,
                pos_speed=0.024,
                settle=2,
            )
            if self.proprio["gripper"] < min_grip or self.proprio["gripper"] > 0.65:
                yield from self._grip_hold(0.55, steps=8, early_stop=True, want_vision=True)
                continue
            if os.environ.get("RC_FIX_VERIFY", "0") == "1":
                yield self._emit_hold(0.0, want_vision=True)
                height_change = _lifted_part_height_change(
                    self.scene, goal.part_model, pre_lift_z, ee_at_grasp[:2]
                )
                if height_change is None or height_change < 0.06:
                    yield from self._grip_hold(0.55, steps=8, early_stop=True, want_vision=True)
                    continue

            # 4. Compute exact insertion pose using pure proprio + known M16 bolt geometry
            seats, fyaw, fixture_xy = self._get_filtered_fixture()
            seat_xyz = seats[goal.seat_id]
            top_z = float(seat_geom["top_z"])
            # Bolt shank center on table is ~0.0103 m above table; ee_at_grasp[2] gives exact z_s
            z_s_held = float(np.clip(ee_at_grasp[2] - 0.0103, *gripper.held_bolt_offset_z))
            p_s_b = np.array([d_along, 0.0, z_s_held], dtype=np.float64)

            # Insertion orientation: bolt +axis (-x_site) -> [0, 0, +1] (so x_site = [0, 0, -1]),
            # z_site horizontal along +x_fixture (from tray toward block)
            approach_xy = np.array([math.cos(fyaw), math.sin(fyaw), 0.0], dtype=np.float64)
            rot_insert = site_rot_from_zx(approach_xy, np.array([0.0, 0.0, -1.0]))
            nominal_rot = rot_insert
            if _precise_place_enabled():
                rot_insert = self._with_optimization(
                    "RC_PRECISE_PLACE",
                    lambda: _level_lying_bolt_at_insertion(rot_insert, geom)
                    if getattr(meta.get("part"), "pose_hint", None) == "lying" else rot_insert,
                    rot_insert,
                )
            offset_s_to_b = rot_insert @ p_s_b

            # Keep lowest pad edge >= top_z + 2 mm
            pad_z_drop = (
                abs(float(rot_insert[2, 0])) * gripper.pad_half_width_x
                + abs(float(rot_insert[2, 1])) * gripper.insertion_pad_half_y
                + max(0.0, -float(rot_insert[2, 2])) * gripper.pad_tip_bolt_m16
            )
            min_site_z = top_z + 0.002 + pad_z_drop

            # Pre-insert: bolt tip 25 mm above fixture top, centered on bore
            b_pre = np.array([float(seat_xyz[0]), float(seat_xyz[1]), top_z + 0.025 - geom["tip_x"]])
            s_pre = b_pre - offset_s_to_b

            # Seated bolt depth (head hex corners sit in 8 mm 45 deg chamfer)
            corner = geom["across_flats"] / math.sqrt(3.0)
            head_sink = float(
                np.clip(0.5 * seat_geom["diameter"] + seat_geom["chamfer"] - corner, 0.0, seat_geom["chamfer"])
            )
            b_seated_z = top_z - head_sink - geom["under_head_x"]
            s_ins_z = max(min_site_z, b_seated_z - float(offset_s_to_b[2]) + 0.002)
            s_ins = np.array(
                [float(seat_xyz[0]) - float(offset_s_to_b[0]), float(seat_xyz[1]) - float(offset_s_to_b[1]), s_ins_z],
                dtype=np.float64,
            )
            correct = _place_q_for_bore(self.obs, goal.part_model, goal.seat_id, self.goals)
            background = self.obs.get("images") or {} if correct else {}

            washer_xy = None
            h07_aligned = False
            if align_held_bolt:
                washer_top_z = top_z + WASHER_GEOMETRY[goal.washer_model][2]
                washer_center = np.r_[seat_xyz[:2], washer_top_z]
                if self._h07_needs_settle(goal, meta.get("hover_images", ()), washer_center):
                    yield self._emit_hold(0.0, want_vision=True)
                    h07_background = dict(self.obs.get("images") or {})
                    washer_xy = self._h07_washer_hole(goal, h07_background, washer_center)
            self.motion_phase = "transit"
            s_transit = yield from self._execute_bolt_transfer(
                goal.part_model, goal.seat_id, fixture_xy, fyaw, s_pre, s_ins, rot_insert, p_s_b, phase_guard=True,
            )
            self.motion_phase = "contact"
            yield from self._move_cartesian(
                s_pre, rot_insert, 0.0, pos_speed=0.016, settle=3, wrist_up=True,
                raw_vision_on_settle=correct,
            )

            held_points = None
            if correct:
                held_center = p_s_b.copy()
                held_center[2] = float(np.clip(ee_at_grasp[2] - _held_bolt_axis_height(geom),
                                               *gripper.held_bolt_offset_z))
                local_axis = rot_insert.T @ -nominal_rot[:, 0]
                held_points = self._held_bolt_endpoints_from_frame(
                    goal.part_model, geom, held_center, local_axis, background,
                )
                if held_points is not None:
                    current_seats, _, _ = self._get_filtered_fixture()
                    corrected_rot, corrected_xy = _center_observed_bolt(current_seats[goal.seat_id][:2], held_points, rot_insert)
                    if float(np.linalg.norm(corrected_xy - s_pre[:2])) <= 0.010:
                        s_pre[:2] = s_ins[:2] = corrected_xy
                        s_transit[:2] = corrected_xy
                        rot_insert = corrected_rot
                        safe_drop = (abs(rot_insert[2, 0]) * gripper.pad_half_width_x
                                     + abs(rot_insert[2, 1]) * gripper.insertion_pad_half_y
                                     + max(0., -rot_insert[2, 2]) * gripper.pad_tip_bolt_m16)
                        s_ins[2] = max(s_ins[2], top_z + .002 + safe_drop)
                        yield from self._move_cartesian(s_pre, rot_insert, 0.0, pos_speed=0.008, settle=2, wrist_up=True)
                    else:
                        held_points = None

            if washer_xy is not None:
                yield self._emit_hold(0.0, want_vision=True)
            if washer_xy is not None and np.max(np.abs(self.proprio["joint_vel"])) <= .05:
                held_center = p_s_b.copy()
                held_center[2] = float(np.clip(ee_at_grasp[2] - _held_bolt_axis_height(geom),
                                               *gripper.held_bolt_offset_z))
                local_axis = rot_insert.T @ -nominal_rot[:, 0]
                h07_points = self._h07_held_bolt_endpoints_from_frame(
                    goal.part_model, geom, held_center, local_axis, h07_background,
                )
                if h07_points is not None:
                    target_xy = _h07_insertion_target(seat_xyz[:2], washer_xy)
                    corrected_rot, corrected_xy = _center_observed_bolt(target_xy, h07_points, rot_insert)
                    correction = float(np.linalg.norm(corrected_xy - s_pre[:2]))
                    if correction <= 0.010:
                        s_pre[:2] = s_ins[:2] = s_transit[:2] = corrected_xy
                        rot_insert = corrected_rot
                        safe_drop = (abs(rot_insert[2, 0]) * gripper.pad_half_width_x
                                     + abs(rot_insert[2, 1]) * gripper.insertion_pad_half_y
                                     + max(0., -rot_insert[2, 2]) * gripper.pad_tip_bolt_m16)
                        s_ins[2] = max(s_ins[2], washer_top_z + .002 + safe_drop)
                        yield from self._move_cartesian(s_pre, rot_insert, 0.0, pos_speed=0.008,
                                                        settle=2, wrist_up=True)
                        h07_aligned = True
                        self._log("h07_insert_aligned", correction_mm=round(correction * 1000, 2))

            # 5. Contact-guided vertical insertion into bore_m16
            yield from self._contact_descend_bolt(s_pre, s_ins, rot_insert, spiral=not h07_aligned)
            if held_points is not None:
                yield from self._align_before_release(goal.seat_id, held_points, s_ins[2], wrist_up=True)

            # 6. Release cleanly and retract straight up
            yield from self._grip_hold(0.65, steps=12, early_stop=True)
            self.motion_phase = "transit"
            yield from self._move_cartesian(s_transit, rot_insert, 0.65, pos_speed=0.025, settle=1, wrist_up=True)

            # Move to clear vantage (which captures 1 fresh unobstructed vision frame) and verify bolt is seated
            yield from self._bolt_transit_motion(self._move_to_vantage(grip=0.65))
            still_out = self._select(goal, min_confidence=0.60, ignore_seated=True)
            if still_out is not None and float(still_out.position[1]) < 0.05:
                if fixture_refit and float(np.linalg.norm(still_out.position[:2] - seat_xyz[:2])) >= 0.25:
                    return
                # Target small bolt fell back onto the -y table -> retry!
                continue
            return

    # ------------------------------------------------------------------ Skill 3: M30 nut -> hex_m30

    def _tip_edge_nut(self, part: PartEstimate) -> Iterator[StepCommand]:
        """Tip an on-edge nut flat onto the table with a horizontal sweep across its top edge."""
        self.motion_phase = "transit"
        pos = part.position
        n_ax = np.array([float(part.axis[0]), float(part.axis[1]), 0.0], dtype=np.float64)
        if float(np.linalg.norm(n_ax)) < 1e-4:
            n_ax = np.array([math.cos(part.yaw), math.sin(part.yaw), 0.0], dtype=np.float64)
        else:
            n_ax = normalize(n_ax)

        # Pick push direction along +-n_ax staying on table and clear of fixture/other parts
        others = []
        if self.scene is not None:
            for p in self.scene.parts:
                if float(np.linalg.norm(p.position[:2] - pos[:2])) > 0.03:
                    others.append(p.position[:2])

        best_dir = -n_ax
        best_score = -1e9
        for sign in (-1.0, 1.0):
            d = sign * n_ax
            cand = pos[:2] + 0.05 * d[:2]
            in_bounds = (
                0.48 + V13.LAYOUT_SHIFT[0] <= cand[0] <= 0.98 + V13.LAYOUT_SHIFT[0]  # v13 port: moved with the fixture
                and -0.36 + V13.LAYOUT_SHIFT[1] <= cand[1] <= -0.08 + V13.LAYOUT_SHIFT[1]
                and math.hypot(float(cand[0]), float(cand[1])) <= 0.99
            )
            d_fix = self.scene.fixture_distance(cand) if self.scene is not None else 0.12
            d_oth = min((float(np.linalg.norm(cand - o)) for o in others), default=1.0)
            score = (10.0 if in_bounds else 0.0) + min(d_fix, d_oth) - 0.5 * abs(float(cand[0]) - (0.85 + V13.LAYOUT_SHIFT[0]))
            if score > best_score:
                best_score = score
                best_dir = d

        rot_push = site_rot_from_zx(np.array([0.0, 0.0, -1.0]), best_dir)
        z_site = 0.036 + active_embodiment.get().gripper.pad_tip_closed
        p_start = np.array([pos[0] - 0.048 * best_dir[0], pos[1] - 0.048 * best_dir[1], z_site], dtype=np.float64)
        p_end = np.array([pos[0] + 0.038 * best_dir[0], pos[1] + 0.038 * best_dir[1], z_site], dtype=np.float64)
        p_hover = np.array([p_start[0], p_start[1], 0.25], dtype=np.float64)

        yield from self._ensure_safe_height(0.24, 0.0)
        q_hover = self.ik.solve(p_hover, rot_push, self.q_target).q
        yield from self._move_joint(q_hover, 0.0, settle=2)
        self.motion_phase = "contact"
        yield from self._move_cartesian(p_start, rot_push, 0.0, pos_speed=0.020, settle=2)
        yield from self._move_cartesian(p_end, rot_push, 0.0, pos_speed=0.015, settle=2)
        yield from self._move_cartesian(
            np.array([p_end[0], p_end[1], 0.26], dtype=np.float64), rot_push, 0.72, pos_speed=0.025, settle=1,
            want_vision=False,
        )
        yield from self._grip_hold(0.72, steps=10, early_stop=False, want_vision=True)

    def _compute_flat_nut_grasp(
        self,
        part: PartEstimate,
        seats: dict[str, np.ndarray],
        fyaw: float,
        ref_yaw: float,
    ) -> tuple[np.ndarray, np.ndarray, float, float, dict[str, Any]]:
        pos = part.position
        cur_y_yaw = self._cur_y_yaw()
        # Align finger-opening (+Y) with one of the nut's 6 flat normals
        grasp_y_yaw = closest_hex_yaw(cur_y_yaw, part.yaw)
        y_site = np.array([math.cos(grasp_y_yaw), math.sin(grasp_y_yaw), 0.0], dtype=np.float64)
        rot_grasp = site_rot_from_zy(np.array([0.0, 0.0, -1.0]), y_site)

        # Grip upper 11 mm of 25.6 mm nut so fingertips stay > top_z (0.075) when nut bottom hits floor_z (0.062)
        z_grasp = 0.0145 + active_embodiment.get().gripper.pad_tip_nut_flat
        grasp_pos = np.array([float(pos[0]), float(pos[1]), z_grasp], dtype=np.float64)
        return grasp_pos, rot_grasp, 0.78, 0.25, {"grasp_y_yaw": grasp_y_yaw}

    def _contact_descend_nut(
        self,
        s_pre: np.ndarray,
        s_place: np.ndarray,
        des_y_yaw: float,
    ) -> Iterator[StepCommand]:
        """Descend nut into hex_m30 with proprio contact-stall detection and yaw/XY seating wiggle."""
        # Try nominal pose first, then small yaw wiggles (+-7 deg, +-13 deg) and +-3 mm XY offsets
        trials = (
            (0.0, 0.0, 0.0),
            (0.0, 0.0, math.radians(7.0)),
            (0.0, 0.0, math.radians(-7.0)),
            (0.0035, 0.0, 0.0),
            (-0.0035, 0.0, 0.0),
            (0.0, 0.0035, 0.0),
            (0.0, -0.0035, 0.0),
            (0.0, 0.0, math.radians(14.0)),
            (0.0, 0.0, math.radians(-14.0)),
        )
        for idx, (ox, oy, dyaw) in enumerate(trials):
            y_yaw = des_y_yaw + dyaw
            y_site = np.array([math.cos(y_yaw), math.sin(y_yaw), 0.0], dtype=np.float64)
            rot_place = site_rot_from_zy(np.array([0.0, 0.0, -1.0]), y_site)
            p_end = s_place + np.array([ox, oy, 0.0], dtype=np.float64)

            if idx > 0:
                cur_p, _ = fk_pose(self.q_target)
                p_lift = np.array([cur_p[0], cur_p[1], max(float(cur_p[2]) + 0.010, float(s_place[2]) + 0.015)])
                yield from self._move_cartesian(p_lift, rot_place, 0.0, pos_speed=0.016, max_step=0.035, settle=1)
                yield from self._move_cartesian(
                    np.array([p_end[0], p_end[1], p_lift[2]]),
                    rot_place,
                    0.0,
                    pos_speed=0.016,
                    max_step=0.035,
                    settle=2,
                )

            pos0, rot0 = fk_pose(self.q_target)
            dist = float(np.linalg.norm(p_end - pos0))
            n_seg = max(1, int(math.ceil(dist / 0.006)))
            q_prev = self.q_target.copy()
            stall_steps = 0
            stalled = False

            for i in range(1, n_seg + 1):
                t = i / n_seg
                p_t = pos0 + t * (p_end - pos0)
                r_t = slerp_rot(rot0, rot_place, t)
                q_t = self.ik.solve(p_t, r_t, q_prev).q
                q_prev = q_t
                for _ in range(30):
                    if float(np.max(np.abs(q_t - self.q_target))) <= 2e-4:
                        break
                    yield self._emit_toward(q_t, 0.0, max_step=0.030, want_vision=False)
                    cmd_p, _ = fk_pose(self.q_target)
                    z_lag = float(self.proprio["ee_pos"][2] - cmd_p[2])
                    if z_lag > 0.0055 and cmd_p[2] > p_end[2] + 0.004:
                        stall_steps += 1
                        if stall_steps >= 6:
                            stalled = True
                            break
                    else:
                        stall_steps = max(0, stall_steps - 1)
                if stalled:
                    break

            if not stalled:
                for _ in range(5):
                    yield self._emit_toward(q_prev, 0.0, max_step=0.025, want_vision=False)
                    err = float(np.max(np.abs(self.proprio["joint_pos"] - q_prev)))
                    vel = float(np.max(np.abs(self.proprio["joint_vel"])))
                    if err < 0.008 and vel < 0.04:
                        break
                return

    def _execute_nut_pocket_goal(self, goal: GoalSpec) -> Iterator[StepCommand]:
        gripper = active_embodiment.get().gripper
        seat_geom = SEAT_LOCAL_GEOM.get(goal.seat_id, SEAT_LOCAL_GEOM["hex_m30"])
        min_grip = self._min_grip_for_part(goal.part_model)
        self.motion_phase = "transit"

        for attempt in range(3):
            self.tracker.reset_part()
            if attempt > 0:
                yield from self._move_to_vantage(grip=0.72)
            yield from self._observe_target(goal, grip=0.72, min_samples=1, max_wait=3)
            if self.tracker.filtered_part() is None:
                yield from self._move_to_vantage(grip=0.72)
                yield from self._observe_target(goal, grip=0.72, min_samples=1, max_wait=4)

            part = self.tracker.filtered_part()
            if part is None:
                return

            # 1. If nut stands on edge, tip it flat first and re-observe
            if part.pose_hint == "on_edge":
                yield from self._tip_edge_nut(part)
                self.tracker.reset_part()
                self.motion_phase = "transit"
                yield from self._observe_target(goal, grip=0.72, min_samples=1, max_wait=4)
                part = self.tracker.filtered_part()
                if part is None:
                    continue

            # 2. Hover, refine, descend onto upper 11 mm of flat nut
            yield from self._hover_and_descend_with_nudge_watch(
                goal, self._compute_flat_nut_grasp, attempt=attempt
            )
            if self._last_grasp_meta.get("target_rejected"):
                continue

            # 3. Close gripper (parallel jaws self-align nut flats to gripper +Y!) & lift
            yield from self._grip_hold(0.0, steps=14, early_stop=True)
            self.motion_phase = "transit"
            cur_p, cur_r = fk_pose(self.q_target)
            yield from self._move_cartesian(
                np.array([cur_p[0], cur_p[1], 0.27], dtype=np.float64),
                cur_r,
                0.0,
                pos_speed=0.022,
                settle=2,
            )
            if self.proprio["gripper"] < min_grip or self.proprio["gripper"] > 0.72:
                yield from self._grip_hold(0.75, steps=8, early_stop=True, want_vision=True)
                continue

            # 4. Align gripper +Y (which is now the grasped nut's flat normal!) with pocket flat normal
            seats, fyaw, _ = self._get_filtered_fixture()
            seat_xyz = seats[goal.seat_id]
            top_z = float(seat_geom["top_z"])
            flat_normal_yaw = math.pi / 2.0 + fyaw
            des_y_yaw = closest_hex_yaw(self._cur_y_yaw(), flat_normal_yaw)
            y_site = np.array([math.cos(des_y_yaw), math.sin(des_y_yaw), 0.0], dtype=np.float64)
            rot_place = site_rot_from_zy(np.array([0.0, 0.0, -1.0]), y_site)

            # Fingertips stay 1.5 mm above top_z (0.075), placing nut bottom ~0.0 mm above floor_z (0.062)
            s_place_z = top_z + 0.0015 + gripper.pad_tip_nut_flat
            s_place = np.array([float(seat_xyz[0]), float(seat_xyz[1]), s_place_z], dtype=np.float64)
            s_pre = np.array([float(seat_xyz[0]), float(seat_xyz[1]), top_z + 0.045 + gripper.pad_tip_nut_flat])
            s_transit = np.array([float(seat_xyz[0]), float(seat_xyz[1]), 0.295], dtype=np.float64)

            # Use smooth Cartesian transit while holding the nut so arm never flips IK branches mid-carry
            self.motion_phase = "transit"
            yield from self._move_cartesian(
                s_transit, rot_place, 0.0, pos_speed=0.025, rot_speed=0.16, settle=2
            )
            self.motion_phase = "contact"
            yield from self._move_cartesian(s_pre, rot_place, 0.0, pos_speed=0.016, settle=3)

            # 5. Contact-guided hex seating
            yield from self._contact_descend_nut(s_pre, s_place, des_y_yaw)
            # 6. Release, lift slightly, then perform a gentle blunt-finger top-seat press
            #    (settles any nut perched 2-6 mm high on the 4 mm hex pocket lead-in chamfer)
            yield from self._grip_hold(0.80, steps=10, early_stop=True)
            s_clear_top = np.array([float(seat_xyz[0]), float(seat_xyz[1]), top_z + 0.042 + gripper.pad_tip_closed])
            yield from self._move_cartesian(s_clear_top, rot_place, 0.80, pos_speed=0.024, settle=1)
            yield from self._grip_hold(0.0, steps=10, early_stop=True)
            # Seated M30 nut top face is floor_z (0.062) + thickness (0.0256) = 0.0876 m.
            # Pressing closed fingertip to 0.0885 m settles perched nuts without jamming seated ones.
            s_tap = np.array([
                float(seat_xyz[0]), float(seat_xyz[1]), float(seat_geom["floor_z"]) + 0.0265 + gripper.pad_tip_closed,
            ])
            self.motion_phase = "contact"
            yield from self._move_cartesian(
                s_tap, rot_place, 0.0, pos_speed=0.010, max_step=0.030, settle=2
            )
            self.motion_phase = "transit"
            yield from self._move_cartesian(s_transit, rot_place, 0.80, pos_speed=0.026, settle=1, want_vision=False)

            # Hold briefly to let nut settle and verify via vision once settled
            for i in range(10):
                yield self._emit_hold(0.80, want_vision=(i == 8))
            still_out = self._select(goal, min_confidence=0.60, ignore_seated=True)
            if still_out is not None and float(still_out.position[1]) < 0.05:
                continue
            return

    # ------------------------------------------------------------------ top-level episode loop

    def _run_episode(self) -> Iterator[StepCommand]:
        # Let step 0 observation settle into tracker
        for goal in self.goals:
            seat_kind = SEAT_LOCAL_GEOM.get(goal.seat_id, {}).get("kind", "tray")
            if seat_kind == "tray":
                yield from self._execute_tray_goal(goal)
            elif seat_kind == "hole_vertical":
                yield from self._execute_bolt_hole_goal(goal)
            elif seat_kind == "hex_pocket":
                yield from self._execute_nut_pocket_goal(goal)
            else:
                yield from self._execute_tray_goal(goal)

        # Final clean hold for HOLD_STEPS completion
        while True:
            yield self._emit_hold(0.80, want_vision=False)
