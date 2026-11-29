"""Bounded final approach adjustments for the two-part fixture task."""

import os

import cv2
import numpy as np

from .classical.kinematics import active_embodiment
from .classical.scene_interface import FASTENER_GEOM
from .classical.vision import _decode_image, _wrist_camera_from_proprio
from .finisher import PlacementFinisher

FLAG = "RC_FIXTURE_Q"
NUT_JAW_OFFSET = 0.0007
MAX_NUT_SHIFT = 0.002


def fixture_q_enabled(obs, goals):
    return (
        os.environ.get(FLAG, "1") == "1"
        and obs.get("task_id") == "bolt_and_nut_to_fixture"
        and len(goals) == 2
        and {(getattr(g, "part_model", None), getattr(g, "seat_id", None)) for g in goals}
        == {("bolt_m16x50", "bore_m16"), ("nut_m30", "hex_m30")}
    )


def jaw_axis_shift(rotation, distance):
    axis = np.asarray(rotation, dtype=float)[:2, 1]
    length = np.linalg.norm(axis)
    if not np.isfinite(length) or length > 1.000001:
        raise ValueError("invalid fixture approach rotation")
    return np.r_[-distance * axis / max(1.0, length), 0.0]


def bolt_seating_release(gripper):
    if not np.isfinite(gripper) or not 0.135 <= gripper <= 0.40:
        return ()
    return 0.0, 0.0, 0.0, gripper + 0.04, gripper + 0.08


def nut_centering_shift(rotation, along=0.0):
    # The closed jaws hold an M30 nut 0.7 mm toward the positive jaw axis.
    shift = jaw_axis_shift(rotation, NUT_JAW_OFFSET)
    shift[:2] -= along * np.asarray(rotation)[:2, 0]
    length = np.linalg.norm(shift)
    if not np.isfinite(length):
        raise ValueError("invalid fixture nut correction")
    return shift * (MAX_NUT_SHIFT / max(MAX_NUT_SHIFT, length))


def held_nut_x(image, camera, tcp, rotation, centre_z):
    """Fit the exposed front and back hex edges in the calibrated wrist view."""
    if image is None or camera is None:
        return None
    geom = FASTENER_GEOM["nut_m30"]
    gx, gz = np.meshgrid(np.arange(-24, 25), np.arange(-18, 19))
    dx, dz = gx.ravel() * .000125, gz.ravel() * .000125
    y = np.r_[np.linspace(-.016, -.003, 12), np.linspace(.003, .016, 12)]
    x = (geom["across_flats"] - np.abs(y)) / np.sqrt(3)
    half_height = 0.5 * geom["thickness"]
    z = np.full_like(x, half_height)
    silhouette = np.column_stack((np.r_[x, -x], np.tile(y + NUT_JAW_OFFSET, 2),
                                  centre_z + np.r_[-z, z]))
    points = silhouette[None] + np.column_stack((dx, np.zeros_like(dx), dz))[:, None]
    u, v, depth = camera.project(tcp + points @ rotation.T)
    if not (np.isfinite(u).all() and np.isfinite(v).all() and np.all(depth > .02)
            and np.all((1 <= u) & (u < camera.width - 1) & (1 <= v) & (v < camera.height - 1))):
        return None
    smoothed = cv2.GaussianBlur(image.astype(np.float32), (3, 3), 0)
    u = u.astype(np.float32)
    above = cv2.remap(smoothed, u, (v - .7).astype(np.float32), cv2.INTER_LINEAR)
    below = cv2.remap(smoothed, u, (v + .7).astype(np.float32), cv2.INTER_LINEAR)
    sides = np.minimum(np.linalg.norm(above - below, axis=2), 180).reshape(-1, 4, 12).mean(axis=2)
    score = sides.mean(axis=1)
    best = int(np.argmax(score))
    alternatives = np.abs(dx - dx[best]) > .00065
    if min(sides[best]) < 24 or score[best] < 45 or score[best] - max(score[alternatives]) < .35:
        return None
    return float(dx[best] - .00025)


def observe_nut_x(ctrl, held):
    image = _decode_image((ctrl.obs.get("images") or {}).get("wrist"))
    if image is None:
        return None
    camera = _wrist_camera_from_proprio(ctrl.obs.get("proprio"), image.shape[1], image.shape[0])
    centre_z = (active_embodiment.get().gripper.pad_tip_nut_flat + held.nut_pad_bottom
                - FASTENER_GEOM["nut_m30"]["thickness"] / 2)
    return held_nut_x(image, camera, ctrl.proprio["ee_pos"], ctrl.proprio["ee_rot"], centre_z)


class FixtureNutFinisher(PlacementFinisher):
    def _refine_held(self, plan, held, *, raw_vision_final=False):
        c = self.c
        views = []
        for command in super()._refine_held(plan, held, raw_vision_final=raw_vision_final):
            yield command
            if command[2]:
                estimate = c._with_optimization(FLAG, lambda: observe_nut_x(c, held), None)
                if estimate is not None:
                    views.append(estimate)

        def corrected_targets():
            along = float(np.mean(views)) if len(views) >= 2 and np.ptp(views) <= .0005 else 0.0
            shift = nut_centering_shift(plan["rot"], along)
            if along:
                c._log("fixture_nut_centering", grasp_x_mm=round(along * 1000, 3))
            return plan["s_pre"] + shift, plan["s_end"] + shift

        correction = c._with_optimization(FLAG, corrected_targets, None)
        if correction is not None:
            plan["s_pre"], plan["s_end"] = correction
