"""Proprioceptive release and contact guards for the real-arm profile."""
from __future__ import annotations

from types import GeneratorType

import numpy as np

from .kinematics import active_embodiment, compute_safe_delta, fk_pose
from .scene_interface import FIXTURE_BLOCK_TOP_Z, FIXTURE_HALF_FOOTPRINT, NOMINAL_FIXTURE_XY
from .v13_cell import FIXTURE_NOMINAL_YAW


PLANE_CLEARANCE_M = 0.005
SAG_ALLOWANCE_M = 0.0039
CONTACT_LAG_M = 0.004
CONTACT_TARGET_M = 0.003
CONTACT_PHASES = {"_contact_descend_bolt", "_contact_descend_nut", "_descend_with_search", "_lift_and_correct"}


def frames(generator):
    while isinstance(generator, GeneratorType) and generator.gi_frame is not None:
        yield generator.gi_frame
        generator = generator.gi_yieldfrom


def is_seating(controller):
    stack = list(frames(controller._gen))
    if any(f.f_code.co_name in CONTACT_PHASES for f in stack):
        return True
    if controller.motion_phase == "contact" and any(
        f.f_code.co_name in {"_execute_bolt_hole_goal", "_execute_nut_pocket_goal", "_execute_tray_goal"}
        for f in stack
    ):
        return not any(f.f_code.co_name in {"_hover_and_descend_with_nudge_watch", "_grip_hold"} for f in stack)
    move = next((f for f in stack if f.f_code.co_name == "_move_cartesian"), None)
    if move is None:
        return False
    dest = move.f_locals["pos_goal"]
    return any(
        (f.f_code.co_name == "_retreat" and f.f_locals.get("s_tap") is dest)
        or (f.f_code.co_name == "_execute_place_goal" and f.f_locals.get("drop_z") == dest[2])
        for f in stack
    )


def plane_clearance(position, rotation, scene):
    gripper = active_embodiment.get().gripper
    reach = gripper.pad_tip_closed
    palm_min, palm_max = map(np.asarray, gripper.palm_bounds)
    finger_min = np.array([-gripper.pad_half_width_x, -0.072, gripper.finger_root_z])
    finger_max = np.array([gripper.pad_half_width_x, 0.072, reach])
    height = float("inf")
    for lo, hi in ((palm_min, palm_max), (finger_min, finger_max)):
        center = position + rotation @ ((lo + hi) / 2)
        half = (hi - lo) / 2
        bottom = center[2] - np.abs(rotation[2]) @ half
        yaw = scene.fixture_yaw if scene is not None else FIXTURE_NOMINAL_YAW
        c, s = np.cos(yaw), np.sin(yaw)
        world_to_fixture = np.array([[c, s], [-s, c]])
        local = world_to_fixture @ (center[:2] - (scene.fixture_xy if scene is not None else NOMINAL_FIXTURE_XY))
        local_rotation = world_to_fixture @ rotation[:2]
        extent = np.abs(local_rotation) @ half
        xmin, ymin = local - extent
        xmax, ymax = local + extent
        fx, fy = FIXTURE_HALF_FOOTPRINT
        surface = 0.0
        if xmax >= -fx and xmin <= fx and ymax >= -fy and ymin <= fy:
            if xmax >= -0.026:
                surface = FIXTURE_BLOCK_TOP_Z
            elif xmin <= -fx + 0.004 or ymin <= -fy + 0.004 or ymax >= fy - 0.004:
                surface = 0.022
            else:
                surface = 0.004
        height = min(height, bottom - surface)
    return height


def limit_contact_target(current, proposed, measured):
    actual, _ = fk_pose(measured)

    def error(q):
        return np.linalg.norm(fk_pose(q)[0] - actual)

    if error(current) >= CONTACT_LAG_M:
        return measured.copy(), True
    if error(proposed) <= CONTACT_TARGET_M:
        return proposed, False
    low, high = 0.0, 1.0
    for _ in range(9):
        mid = (low + high) / 2
        if error(measured + mid * (proposed - measured)) <= CONTACT_TARGET_M:
            low = mid
        else:
            high = mid
    return measured + low * (proposed - measured), False


class RealArmSafety:
    def __init__(self):
        self.previous_grip = 0.80
        self.retract_grip = None
        self.release_grip = None
        self.retract_xy = None
        self.retracting = False
        self.seating = False

    def read_clearance(self, ctrl):
        return plane_clearance(ctrl.proprio["ee_pos"], ctrl.proprio["ee_rot"], ctrl.scene)

    def should_retract(self, ctrl):
        self.seating = False
        self.retracting = self.retract_grip is not None and (
            self.release_grip is not None or self.read_clearance(ctrl) < PLANE_CLEARANCE_M + SAG_ALLOWANCE_M
        )
        if not self.retracting:
            self.retract_grip = None
        return self.retracting

    def _start_retract(self, ctrl, grip, release_grip):
        self.retract_grip = grip
        self.release_grip = release_grip
        self.retract_xy = ctrl.proprio["ee_pos"][:2].copy()
        self.retracting = True

    def retract(self, ctrl, q_ref):
        p, r = ctrl.proprio["ee_pos"], ctrl.proprio["ee_rot"]
        deficit = PLANE_CLEARANCE_M + SAG_ALLOWANCE_M - self.read_clearance(ctrl)
        if deficit <= 0 and self.release_grip is not None:
            self.retract_grip = self.release_grip
            self.release_grip = None
            return np.zeros_like(q_ref), self.retract_grip, False
        target = np.r_[self.retract_xy, p[2] + np.clip(deficit + 0.002, 0.002, 0.008)]
        solved = ctrl.ik.solve(target, r, ctrl.proprio["joint_pos"]).q
        dq, ctrl.q_target = compute_safe_delta(q_ref, solved, max_step=0.025)
        return dq, self.retract_grip, False

    def protect(self, ctrl, q_ref, dq, grip, vision):
        opening = grip > self.previous_grip + 0.025 and grip > ctrl.proprio["gripper"] + 0.025
        previous_grip = self.previous_grip
        self.previous_grip = grip
        self.seating = is_seating(ctrl)
        stack = list(frames(ctrl._gen))
        parked = (len(stack) <= 1 and not np.any(dq)) or (
            not np.any(dq) and grip >= 0.55 and not self.seating
        )
        if (opening or parked) and self.read_clearance(ctrl) < PLANE_CLEARANCE_M + SAG_ALLOWANCE_M:
            self.seating = False
            self._start_retract(ctrl, previous_grip if opening else grip, grip if opening else None)
            return self.retract(ctrl, q_ref)
        return dq, grip, vision
