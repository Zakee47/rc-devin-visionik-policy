"""Policy-side digital twin, multi-hypothesis tracker, and wrist next-best-view (NBV).

Built strictly from public contestant-pack assets (UR12e + 2F-140 embodiment, fixture STL,
fastener OBJs, camera intrinsics/extrinsics) and populated solely from the policy's own
perception estimates and proprioception. Never reads judged simulator state.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np

from . import v13_cell as V13
from . import vision as V
from .kinematics import (
    HOME_Q,
    BoundedDampedIK,
    clearance_penalty,
    mat_to_quat,
    safety_configuration_ok,
    wrap_angle,
)
from .scene_interface import GoalSpec, PartEstimate, SceneEstimate

KIT_PART_IDS: tuple[str, ...] = (
    "bolt_m16x50",
    "bolt_m24x70",
    "bolt_m30x100",
    "nut_m24",
    "nut_m30",
    "nut_m36",
    "washer_m33",
)

NBV_MAX_HYPOTHESES = 5
NBV_MAX_LOOKS = 2
NBV_CONF_THRESHOLD = 0.80


@dataclass
class PartHypothesis:
    part_id: str
    shape: str
    pose_class: str
    xy: np.ndarray
    yaw: float
    position: np.ndarray
    axis: np.ndarray
    rotation: np.ndarray
    weight: float
    score: float
    cluster_idx: int = 0
    confidence: float = 0.5
    views: list[str] = field(default_factory=list)
    wrist_iou: float = 0.0

    def to_part_estimate(self, role: str = "target") -> PartEstimate:
        return PartEstimate(
            kind=self.shape,
            raw_kind=self.part_id,
            position=self.position.astype(np.float64).copy(),
            axis=self.axis.astype(np.float64).copy(),
            yaw=float(self.yaw),
            confidence=float(max(self.confidence, min(0.98, 0.5 + 0.5 * self.weight))),
            role=role,
            pose_hint=self.pose_class,
            extra={
                "views": list(self.views),
                "nbv_weight": float(self.weight),
                "nbv_score": float(self.score),
                "nbv_wrist_iou": float(self.wrist_iou),
            },
        )


from . import kinematics as K
from . import twin_model as TM


class TwinRenderer:
    """Lightweight policy-side MuJoCo twin for wrist segmentation rendering.

    Uses only public pack meshes from `/weights/twin_assets/` (zero `rc_engine` imports):
    UR12e + 2F-140 (`twin_model.robot_spec()`), fixture STL (`twin_model.add_fixture_visual`),
    and fastener OBJs (`twin_assets/fasteners/*.obj`).
    """

    def __init__(
        self,
        low_size: tuple[int, int] = (214, 120),
        hi_size: tuple[int, int] = (320, 180),
        embodiment: K.Embodiment | None = None,
    ) -> None:
        self.embodiment = K.active_embodiment.get() if embodiment is None else embodiment
        assets = TM.find_twin_assets_dir()
        fasteners_dir = assets / "fasteners"

        spec = TM.robot_spec(assets, embodiment=self.embodiment)
        spec.body("base_link").pos = [0.0, 0.0, V13.BASE_Z]
        spec.worldbody.add_geom(
            name="twin_table",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.621, 0.0361, -0.025],
            size=[0.55, 1.30, 0.025],
            rgba=[0.2, 0.2, 0.2, 1.0],
        )
        TM.add_fixture_visual(spec, assets)

        for part_id in KIT_PART_IDS:
            mesh_path = fasteners_dir / f"{part_id}.obj"
            mesh_name = f"twin_mesh_{part_id}"
            spec.add_mesh(name=mesh_name, file=str(mesh_path))
            body = spec.worldbody.add_body(
                name=f"twin_part_{part_id}",
                mocap=True,
                pos=[0.0, 0.0, -10.0],
            )
            body.add_geom(
                name=f"twin_geom_{part_id}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mesh_name,
                contype=0,
                conaffinity=0,
                rgba=[0.7, 0.7, 0.7, 1.0],
            )

        self.model = spec.compile()
        self.model.vis.quality.offsamples = 0
        self.data = mujoco.MjData(self.model)

        self._gripper_qposadr = int(self.model.jnt_qposadr[self.model.joint(TM.GRIPPER_JOINT).id])
        self._gripper_range = tuple(float(v) for v in self.model.jnt_range[self.model.joint(TM.GRIPPER_JOINT).id])

        fix_body_id = int(self.model.body("fixture").id)
        self._fixture_mocap_id = int(self.model.body_mocapid[fix_body_id])
        self._fixture_body_id = fix_body_id

        self._part_mocap_id: dict[str, int] = {}
        self._part_body_id: dict[str, int] = {}
        for part_id in KIT_PART_IDS:
            bid = int(self.model.body(f"twin_part_{part_id}").id)
            self._part_body_id[part_id] = bid
            self._part_mocap_id[part_id] = int(self.model.body_mocapid[bid])

        robot_root = int(self.model.body_rootid[self.model.body("base_link").id])
        self._geom_is_robot = np.array(
            [self.model.body_rootid[self.model.geom_bodyid[g]] == robot_root for g in range(self.model.ngeom)],
            dtype=bool,
        )
        self._geom_is_fixture = np.array(
            [self.model.geom_bodyid[g] == fix_body_id for g in range(self.model.ngeom)],
            dtype=bool,
        )
        self._geom_body = np.array(self.model.geom_bodyid, dtype=np.int32)

        self.low_w, self.low_h = low_size
        self.hi_w, self.hi_h = hi_size
        self._renderer_low = mujoco.Renderer(self.model, height=self.low_h, width=self.low_w)
        self._renderer_low.enable_segmentation_rendering()
        self._renderer_hi = mujoco.Renderer(self.model, height=self.hi_h, width=self.hi_w)
        self._renderer_hi.enable_segmentation_rendering()

    def set_robot(self, q: np.ndarray, gripper: float = 0.75) -> None:
        self.data.qpos[:6] = np.asarray(q, dtype=np.float64)[:6]
        lo, hi = self._gripper_range
        g = float(np.clip(gripper, 0.0, 1.0))
        self.data.qpos[self._gripper_qposadr] = hi + g * (lo - hi)

    def set_fixture(self, fx: float, fy: float, fyaw: float) -> None:
        self.data.mocap_pos[self._fixture_mocap_id] = [float(fx), float(fy), 0.0]
        self.data.mocap_quat[self._fixture_mocap_id] = [math.cos(0.5 * fyaw), 0.0, 0.0, math.sin(0.5 * fyaw)]

    def park_all_parts(self) -> None:
        for mid in self._part_mocap_id.values():
            self.data.mocap_pos[mid] = [0.0, 0.0, -10.0]
            self.data.mocap_quat[mid] = [1.0, 0.0, 0.0, 0.0]

    def set_active_part(self, part_id: str, pos: np.ndarray, rot_mat: np.ndarray) -> None:
        self.park_all_parts()
        if part_id not in self._part_mocap_id:
            return
        mid = self._part_mocap_id[part_id]
        self.data.mocap_pos[mid] = np.asarray(pos, dtype=np.float64)
        self.data.mocap_quat[mid] = mat_to_quat(np.asarray(rot_mat, dtype=np.float64))

    def _render_seg(self, hi_res: bool = False) -> np.ndarray:
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        r = self._renderer_hi if hi_res else self._renderer_low
        r.update_scene(self.data, camera="wrist")
        return r.render()

    def render_part_mask(
        self,
        q: np.ndarray,
        fixture_xyyaw: np.ndarray,
        part_id: str,
        pos: np.ndarray,
        rot_mat: np.ndarray,
        *,
        gripper: float = 0.75,
        hi_res: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.set_robot(q, gripper=gripper)
        self.set_fixture(float(fixture_xyyaw[0]), float(fixture_xyyaw[1]), float(fixture_xyyaw[2]))
        self.set_active_part(part_id, pos, rot_mat)
        seg = self._render_seg(hi_res=hi_res)
        geom_ids = seg[..., 0]
        is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        valid = is_geom & (geom_ids >= 0) & (geom_ids < self.model.ngeom)
        safe_ids = np.where(valid, geom_ids, 0)
        target_bid = self._part_body_id.get(part_id, -1)
        part_mask = valid & (self._geom_body[safe_ids] == target_bid)
        fix_mask = valid & self._geom_is_fixture[safe_ids]
        rob_mask = valid & self._geom_is_robot[safe_ids]
        return part_mask, fix_mask, rob_mask

    def render_scene_masks(
        self,
        q: np.ndarray,
        fixture_xyyaw: np.ndarray,
        *,
        gripper: float = 0.75,
        out_size: tuple[int, int] = (640, 360),
    ) -> tuple[np.ndarray, np.ndarray]:
        self.set_robot(q, gripper=gripper)
        self.set_fixture(float(fixture_xyyaw[0]), float(fixture_xyyaw[1]), float(fixture_xyyaw[2]))
        self.park_all_parts()
        seg = self._render_seg(hi_res=True)
        geom_ids = seg[..., 0]
        is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        valid = is_geom & (geom_ids >= 0) & (geom_ids < self.model.ngeom)
        safe_ids = np.where(valid, geom_ids, 0)
        rob_small = (valid & self._geom_is_robot[safe_ids]).astype(np.uint8)
        fix_small = (valid & self._geom_is_fixture[safe_ids]).astype(np.uint8)
        w, h = out_size
        rob_full = cv2.resize(rob_small, (w, h), interpolation=cv2.INTER_NEAREST) > 0
        fix_full = cv2.resize(fix_small, (w, h), interpolation=cv2.INTER_NEAREST) > 0
        return rob_full, fix_full

    def wrist_camera_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (pos_world, rot_world) of the twin's wrist camera at joint angles `q`."""
        self.data.qpos[:6] = np.asarray(q, dtype=np.float64)[:6]
        mujoco.mj_forward(self.model, self.data)
        cam_id = int(self.model.camera(TM.WRIST_CAMERA).id)
        return (
            self.data.cam_xpos[cam_id].copy(),
            self.data.cam_xmat[cam_id].reshape(3, 3).copy(),
        )


_TWIN_CACHE: dict[str, TwinRenderer] = {}


def get_twin_renderer(embodiment: K.Embodiment | None = None) -> TwinRenderer:
    emb = K.active_embodiment.get() if embodiment is None else embodiment
    twin = _TWIN_CACHE.get(emb.name)
    if twin is None:
        twin = TwinRenderer(embodiment=emb)
        _TWIN_CACHE[emb.name] = twin
    return twin


# ---------------------------------------------------------------------------
# Camera-to-EE pose inversion and safe candidate view generation (10-20 views)
# ---------------------------------------------------------------------------

def _look_cam_rot(eye: np.ndarray, target: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    fwd = target - eye
    fn = float(np.linalg.norm(fwd))
    if fn < 1e-6:
        return np.eye(3, dtype=np.float64)
    fwd = fwd / fn
    z_ax = -fwd
    x_ax = np.cross(fwd, up_hint)
    xn = float(np.linalg.norm(x_ax))
    if xn < 1e-4:
        alt = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(fwd[0]) < 0.8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x_ax = np.cross(fwd, alt)
        xn = float(np.linalg.norm(x_ax))
    x_ax = x_ax / max(xn, 1e-9)
    y_ax = np.cross(z_ax, x_ax)
    return np.column_stack([x_ax, y_ax, z_ax])


def cam_pose_to_ee_pose(p_w_c: np.ndarray, R_w_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    emb = K.active_embodiment.get()
    R_w_t = R_w_c @ emb.tool_to_camera_rot.T
    p_w_t = p_w_c - R_w_t @ emb.tool_to_camera_pos
    R_w_ee = R_w_t @ emb.tool_to_site_rot
    p_w_ee = p_w_t + R_w_t @ emb.tool_to_site_pos
    return p_w_ee, R_w_ee


def _joint_path_safe(q_start: np.ndarray, q_end: np.ndarray, n_steps: int = 12) -> bool:
    for i in range(1, n_steps + 1):
        t = i / n_steps
        qt = q_start + t * (q_end - q_start)
        if not safety_configuration_ok(qt):
            return False
        if clearance_penalty(qt) > 0.0:
            return False
    return True


def _solve_named_view(
    name: str,
    target: np.ndarray,
    dist: float,
    elev_deg: float,
    az_deg: float,
    q_cur: np.ndarray,
    ik: BoundedDampedIK,
) -> dict[str, Any] | None:
    elev = math.radians(elev_deg)
    az = math.radians(az_deg)
    horiz = dist * math.cos(elev)
    dz = dist * math.sin(elev)
    eye = target + np.array([horiz * math.cos(az), horiz * math.sin(az), dz], dtype=np.float64)
    if eye[2] < 0.22 or eye[2] > 0.58:
        return None
    if elev_deg >= 70.0:
        up_hints = [
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([math.cos(az), math.sin(az), 0.0], dtype=np.float64),
            np.array([-math.cos(az), -math.sin(az), 0.0], dtype=np.float64),
            np.array([-math.sin(az), math.cos(az), 0.0], dtype=np.float64),
        ]
    else:
        up_hints = [
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
            np.array([0.0, 0.0, -1.0], dtype=np.float64),
        ]
    for up_hint in up_hints:
        R_cam = _look_cam_rot(eye, target, up_hint)
        p_ee, R_ee = cam_pose_to_ee_pose(eye, R_cam)
        if p_ee[2] < 0.25 or p_ee[2] > 0.62:
            continue
        sol = ik.solve(p_ee, R_ee, q_cur, prefer_close=True, max_iter=55)
        if not sol.converged or sol.pos_err > 0.005 or sol.rot_err > 0.03:
            continue
        q = sol.q
        if float(np.max(np.abs(q - q_cur))) > 2.4:
            continue
        if not safety_configuration_ok(q):
            continue
        if clearance_penalty(q) > 0.0:
            continue
        if not _joint_path_safe(q_cur, q):
            continue
        view_dir = (target - eye) / max(float(np.linalg.norm(target - eye)), 1e-9)
        return {
            "name": name,
            "q": q,
            "eye": eye,
            "view_dir": view_dir,
            "dist": dist,
            "elev_deg": elev_deg,
            "az_deg": az_deg,
        }
    return None


def fixed_look_candidate(
    target_xy: np.ndarray,
    target_z: float,
    q_cur: np.ndarray,
    ik: BoundedDampedIK,
    *,
    prefer: str = "wrist_tilt30_ny",
) -> dict[str, Any] | None:
    """Return the canonical fixed look pose (VISIBILITY.md: tilt30_ny -> wrist_down -> tilt30_nx)."""
    target = np.array([float(target_xy[0]), float(target_xy[1]), float(np.clip(target_z, 0.01, 0.06))], dtype=np.float64)
    order = [
        ("wrist_tilt30_ny", 0.28, 60.0, -90.0),
        ("wrist_down", 0.28, 88.0, -90.0),
        ("wrist_tilt30_nx", 0.28, 60.0, 180.0),
    ]
    if prefer == "wrist_down":
        order = [order[1], order[0], order[2]]
    elif prefer == "wrist_tilt30_nx":
        order = [order[2], order[0], order[1]]
    for name, dist, elev, az in order:
        c = _solve_named_view(name, target, dist, elev, az, q_cur, ik)
        if c is not None:
            return c
    return None


def generate_candidate_views(
    target_xy: np.ndarray,
    target_z: float,
    q_cur: np.ndarray,
    ik: BoundedDampedIK,
    *,
    max_candidates: int = 16,
) -> list[dict[str, Any]]:
    """Generate 10-20 reachable, safety-box-valid, capsule-clear wrist poses looking at target.

    Always includes the canonical VISIBILITY.md views (`wrist_tilt30_ny`, `wrist_down`, `wrist_tilt30_nx`).
    """
    tx, ty = float(target_xy[0]), float(target_xy[1])
    target = np.array([tx, ty, float(np.clip(target_z, 0.01, 0.06))], dtype=np.float64)

    # Named (name, distance, elevation_deg, azimuth_deg) grid; VISIBILITY.md canonical views first
    # Keep dist >= 0.30 m so 2F-140 gripper fingers stay well above the 0.12 m fixture during transit.
    specs: list[tuple[str, float, float, float]] = [
        ("wrist_tilt30_ny", 0.33, 60.0, -90.0),
        ("wrist_down", 0.32, 88.0, -90.0),
        ("wrist_tilt30_nx", 0.33, 60.0, 180.0),
        # Steep overhead (78 deg) - best for lying bolt lengths & washer/nut holes
        ("ovh_180", 0.31, 78.0, 180.0),
        ("ovh_m120", 0.31, 78.0, -120.0),
        ("ovh_m60", 0.31, 78.0, -60.0),
        ("ovh_0", 0.31, 78.0, 0.0),
        ("ovh_60", 0.31, 78.0, 60.0),
        ("ovh_120", 0.31, 78.0, 120.0),
        # Mid-high (62 deg) - balanced overhead + height cue
        ("mid_m150", 0.32, 62.0, -150.0),
        ("mid_m110", 0.32, 62.0, -110.0),
        ("mid_m50", 0.32, 62.0, -50.0),
        ("mid_0", 0.25, 62.0, 0.0),
        ("mid_60", 0.25, 62.0, 60.0),
        ("mid_120", 0.25, 62.0, 120.0),
        # Oblique (46 deg) - best for standing/leaning bolts & nut thickness
        ("obl_m140", 0.28, 46.0, -140.0),
        ("obl_m90", 0.28, 46.0, -90.0),
        ("obl_m40", 0.28, 46.0, -40.0),
        ("obl_20", 0.28, 46.0, 20.0),
        ("obl_100", 0.28, 46.0, 100.0),
    ]

    candidates: list[dict[str, Any]] = []
    for name, dist, elev_deg, az_deg in specs:
        if len(candidates) >= max_candidates:
            break
        cand = _solve_named_view(name, target, dist, elev_deg, az_deg, q_cur, ik)
        if cand is None:
            continue
        if any(float(np.linalg.norm(cand["q"] - c["q"])) < 0.08 for c in candidates):
            continue
        candidates.append(cand)
    return candidates


def score_candidate_views(
    twin: TwinRenderer,
    candidates: list[dict[str, Any]],
    hypotheses: list[PartHypothesis],
    fixture_xyyaw: np.ndarray,
    q_cur: np.ndarray,
    *,
    prev_view_dirs: list[np.ndarray] | None = None,
    gripper: float = 0.75,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Score each candidate wrist pose via twin segmentation rendering (visibility x separation)."""
    if not candidates or not hypotheses:
        return None, []

    # Score against hypotheses sharing the primary cluster (the one we're aiming at)
    primary_cluster = hypotheses[0].cluster_idx
    active_hyps = [h for h in hypotheses if h.cluster_idx == primary_cluster][:NBV_MAX_HYPOTHESES]
    if not active_hyps:
        active_hyps = hypotheses[:NBV_MAX_HYPOTHESES]

    weights = np.array([h.weight for h in active_hyps], dtype=np.float64)
    w_sum = float(weights.sum())
    weights = (weights / w_sum) if w_sum > 1e-9 else (np.ones(len(active_hyps), dtype=np.float64) / len(active_hyps))

    H, W = twin.low_h, twin.low_w
    border_margin = 5
    inner = np.zeros((H, W), dtype=bool)
    inner[border_margin:H - border_margin, border_margin:W - border_margin] = True

    scored: list[dict[str, Any]] = []
    for cand in candidates:
        q = cand["q"]
        masks: list[np.ndarray] = []
        vis_scores: list[float] = []
        for h in active_hyps:
            part_m, _fix_m, _rob_m = twin.render_part_mask(
                q, fixture_xyyaw, h.part_id, h.position, h.rotation, gripper=gripper, hi_res=False
            )
            area = int(part_m.sum())
            if area < 15:
                vis = 0.0
            else:
                inner_frac = float((part_m & inner).sum()) / float(area)
                area_score = min(1.0, area / 260.0)
                ys, xs = np.nonzero(part_m)
                cx_n = abs(float(xs.mean()) / W - 0.5) * 2.0
                cy_n = abs(float(ys.mean()) / H - 0.5) * 2.0
                center_score = max(0.0, 1.0 - 0.50 * math.hypot(cx_n, cy_n))
                vis = area_score * (inner_frac ** 2) * (0.60 + 0.40 * center_score)
            masks.append(part_m)
            vis_scores.append(vis)

        exp_vis = float(np.dot(weights, vis_scores))

        sep_num = 0.0
        sep_den = 0.0
        for i in range(len(active_hyps)):
            for j in range(i + 1, len(active_hyps)):
                wij = float(weights[i] * weights[j])
                inter = int((masks[i] & masks[j]).sum())
                union = int((masks[i] | masks[j]).sum())
                dissim = 1.0 - (inter / union) if union > 0 else 0.0
                sep_num += wij * dissim
                sep_den += wij
        exp_sep = (sep_num / sep_den) if sep_den > 1e-9 else 0.5

        div_pen = 0.0
        if prev_view_dirs:
            max_cos = max(float(np.dot(cand["view_dir"], d)) for d in prev_view_dirs)
            if max_cos > 0.85:
                div_pen = 0.35 * (max_cos - 0.85) / 0.15

        # Mild preference for steeper / canonical visibility-map views (avoid noisy oblique foreshortening)
        elev_bonus = 0.06 if cand.get("elev_deg", 60.0) >= 58.0 else 0.0
        if cand.get("canonical"):
            elev_bonus += 0.08
        q_dist = float(np.linalg.norm(q - q_cur))
        total = exp_vis * (0.65 + 0.35 * exp_sep) + elev_bonus - 0.015 * q_dist - div_pen

        entry = dict(cand)
        entry["score"] = float(total)
        entry["exp_vis"] = float(exp_vis)
        entry["exp_sep"] = float(exp_sep)
        scored.append(entry)

    scored.sort(key=lambda c: c["score"], reverse=True)
    best = scored[0] if scored and scored[0]["exp_vis"] > 0.05 else None
    return best, scored


# ---------------------------------------------------------------------------
# Multi-hypothesis construction, cluster ranking & confidence trigger
# ---------------------------------------------------------------------------

def _hyp_from_dict(d: dict[str, Any], cluster_idx: int, views: list[str], conf: float) -> PartHypothesis:
    pid = str(d["kind"])
    part = V.KIT_PARTS.get(pid)
    shape = str(d.get("shape") or (part.shape if part else "bolt"))
    pose = str(d.get("pose", "lying"))
    pos = np.asarray(d["position"], dtype=np.float64)
    axis = np.asarray(d["axis"], dtype=np.float64)
    yaw = float(d.get("yaw", 0.0))
    if "rotation" in d and d["rotation"] is not None:
        R = np.asarray(d["rotation"], dtype=np.float64)
    elif part is not None and pose != "leaning":
        _, R, _ = V._part_pose_world(part, pose, float(pos[0]), float(pos[1]), yaw)
    else:
        R = np.eye(3, dtype=np.float64)
    return PartHypothesis(
        part_id=pid,
        shape=shape,
        pose_class=pose,
        xy=pos[:2].copy(),
        yaw=yaw,
        position=pos,
        axis=axis,
        rotation=R,
        weight=1.0,
        score=float(d.get("total_score", d.get("iou", 0.5))),
        cluster_idx=cluster_idx,
        confidence=float(conf),
        views=list(views),
    )


def _normalize_weights(hyps: list[PartHypothesis], beta: float = 8.0) -> list[PartHypothesis]:
    if not hyps:
        return []
    scores = np.array([h.score for h in hyps], dtype=np.float64)
    s_max = float(np.max(scores))
    exps = np.exp(np.clip(beta * (scores - s_max), -30.0, 0.0))
    total = float(exps.sum())
    w = (exps / total) if total > 1e-12 else (np.ones(len(hyps), dtype=np.float64) / len(hyps))
    for h, wi in zip(hyps, w):
        h.weight = float(wi)
    hyps.sort(key=lambda h: h.weight, reverse=True)
    return hyps


def _size_rank(part_id: str) -> float:
    return {
        "bolt_m30x100": 3.0,
        "bolt_m24x70": 2.0,
        "bolt_m16x50": 1.0,
        "washer_m33": 2.5,
        "nut_m36": 2.4,
        "nut_m30": 1.8,
        "nut_m24": 1.2,
    }.get(part_id, 0.5)


def rank_candidate_clusters(
    scene: SceneEstimate | None,
    goal: GoalSpec,
    *,
    exclude_decoys: list[PartEstimate] | None = None,
) -> list[tuple[int, PartEstimate, list[PartHypothesis]]]:
    """Return all non-excluded scene clusters ranked by plausibility for `goal`."""
    if scene is None or not scene.parts:
        return []

    excluded = [p.position[:2] for p in exclude_decoys or ()]

    def _is_excluded(xy: np.ndarray) -> bool:
        return any(float(np.linalg.norm(xy - e)) < 0.045 for e in excluded)

    cluster_hyps: list[tuple[int, PartEstimate, list[PartHypothesis]]] = []
    for idx, p in enumerate(scene.parts):
        if _is_excluded(p.position[:2]):
            continue
        views = list(p.extra.get("views", []))
        raw_hyps = p.extra.get("hypotheses") or []
        hyps_here: list[PartHypothesis] = []
        for hd in raw_hyps:
            if hd.get("kind") in V.KIT_PARTS:
                hyps_here.append(_hyp_from_dict(hd, idx, views, p.confidence))
        if not hyps_here and p.raw_kind in V.KIT_PARTS:
            part = V.KIT_PARTS[p.raw_kind]
            pos, R, ax = V._part_pose_world(part, p.pose_hint, float(p.position[0]), float(p.position[1]), p.yaw)
            hyps_here.append(
                PartHypothesis(
                    part_id=p.raw_kind,
                    shape=p.kind,
                    pose_class=p.pose_hint,
                    xy=p.position[:2].copy(),
                    yaw=float(p.yaw),
                    position=pos,
                    axis=ax,
                    rotation=R,
                    weight=1.0,
                    score=float(p.extra.get("iou", p.confidence)),
                    cluster_idx=idx,
                    confidence=float(p.confidence),
                    views=views,
                )
            )
        if hyps_here:
            cluster_hyps.append((idx, p, hyps_here))

    want_kind = goal.part_kind
    want_model = goal.part_model
    selector = getattr(goal, "selector", "")
    target_xy_hint = getattr(goal, "target_xy", None)

    def _priority(entry: tuple[int, PartEstimate, list[PartHypothesis]]) -> float:
        _idx, p, hyps_here = entry
        bonus = 0.0
        if target_xy_hint is not None:
            d = float(np.linalg.norm(p.position[:2] - np.asarray(target_xy_hint, float)[:2]))
            bonus += max(0.0, 0.50 - 2.5 * d)
        if p.kind == want_kind:
            bonus += 0.35
        if want_model and p.raw_kind == want_model:
            bonus += 0.30
        if any(h.shape == want_kind for h in hyps_here):
            bonus += 0.20
        # Size-aware tie-breaking: M30 bolt / M33 washer are large (avoid tiny clutter nuts!);
        # smaller_bolt (M16) prefers smaller / leaning bolts over M24/M30!
        if selector == "smaller_bolt" or want_model == "bolt_m16x50":
            if p.raw_kind == "bolt_m16x50" or any(h.part_id == "bolt_m16x50" for h in hyps_here):
                bonus += 0.35
            if p.pose_hint == "leaning":
                bonus += 0.25
            if p.raw_kind in ("bolt_m24x70", "bolt_m30x100"):
                bonus -= 0.15
        elif want_model in ("bolt_m30x100", "washer_m33"):
            bonus += 0.15 * _size_rank(p.raw_kind)
            if p.raw_kind == "nut_m24":
                bonus -= 0.15
        return 0.5 * float(p.confidence) + bonus

    from .scene_interface import select_target_part

    cluster_hyps.sort(key=_priority, reverse=True)

    # Anchor Cluster 0 on `select_target_part(scene, goal)` when available so we never
    # discard an already-correct 2-camera match in favor of a distant clutter cluster!
    base_sel = select_target_part(scene, goal, exclude_decoys=exclude_decoys)
    if base_sel is not None:
        for i, (_idx, p, _hyps) in enumerate(cluster_hyps):
            if float(np.linalg.norm(p.position[:2] - base_sel.position[:2])) < 0.015:
                if i > 0:
                    cluster_hyps.insert(0, cluster_hyps.pop(i))
                break

    # Public-prior fallback for fixture-occluded leaning bolts (VISIBILITY.md: 98.3% of leaning M16
    # are blocked in `left` by the fixture, so reset stereo can miss them completely).
    # Only add when no 2-camera lying bolt was already found (avoids false jumps to fixture glare!).
    need_lean_fallback = (
        base_sel is None
        or base_sel.kind != "bolt"
        or len(base_sel.extra.get("views", [])) < 2
        or base_sel.pose_hint == "leaning"
    )
    if want_kind == "bolt" and scene.fixture_xy is not None and goal.seat_id != "tray" and need_lean_fallback:
        fx, fy = float(scene.fixture_xy[0]), float(scene.fixture_xy[1])
        fyaw = float(scene.fixture_yaw)
        fx_xyyaw = np.array([fx, fy, fyaw], dtype=np.float64)
        c_f, s_f = math.cos(fyaw), math.sin(fyaw)
        lean_center = np.array([fx + 0.065 * s_f, fy - 0.065 * c_f], dtype=np.float64)
        already_near_fix = any(
            float(np.linalg.norm(p.position[:2] - lean_center)) < 0.095 for _, p, _ in cluster_hyps
        )
        if not already_near_fix and not _is_excluded(lean_center):
            syn_idx = len(scene.parts) + 100
            syn_hyps: list[PartHypothesis] = []
            for pid in ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100"):
                part = V.KIT_PARTS[pid]
                pos, R, ax = V._part_pose_world(part, "leaning", float(lean_center[0]), float(lean_center[1]), 0.0, fx_xyyaw, 0.02, 0.65)
                syn_hyps.append(
                    PartHypothesis(
                        part_id=pid,
                        shape="bolt",
                        pose_class="leaning",
                        xy=pos[:2].copy(),
                        yaw=float(math.atan2(ax[1], ax[0])),
                        position=pos,
                        axis=ax,
                        rotation=R,
                        weight=1.0 / 3.0,
                        score=0.45 if pid == (want_model or "bolt_m16x50") else 0.35,
                        cluster_idx=syn_idx,
                        confidence=0.35,
                        views=[],
                    )
                )
            syn_est = syn_hyps[0].to_part_estimate()
            # Insert right after bolt-like clusters (before nuts/clutter!) so Look 2 checks
            # the fixture -y face if Look 1 ruled out the only visible bolt as a decoy!
            insert_at = 0
            for i, (_idx, p, _hs) in enumerate(cluster_hyps):
                if p.kind == "bolt":
                    insert_at = i + 1
                else:
                    break
            cluster_hyps.insert(insert_at, (syn_idx, syn_est, syn_hyps))

    return cluster_hyps


def build_hypotheses_for_cluster(
    cluster_entry: tuple[int, PartEstimate, list[PartHypothesis]],
    goal: GoalSpec,
    *,
    max_hypotheses: int = NBV_MAX_HYPOTHESES,
) -> list[PartHypothesis]:
    """Build <= 5 PoseRBPF-style hypotheses for one candidate cluster."""
    c_idx, primary_p, primary_hyps = cluster_entry
    collected: list[PartHypothesis] = []
    seen_keys: set[tuple[str, str]] = set()
    for h in primary_hyps:
        key = (h.part_id, h.pose_class)
        if key not in seen_keys:
            seen_keys.add(key)
            collected.append(h)
        if len(collected) >= max_hypotheses:
            break

    # Ensure goal's target model (if known) is in the hypothesis set for this cluster
    want_model = goal.part_model
    if want_model in V.KIT_PARTS and not any(h.part_id == want_model for h in collected):
        part = V.KIT_PARTS[want_model]
        pose_try = "lying"
        pos, R, ax = V._part_pose_world(part, pose_try, float(primary_p.position[0]), float(primary_p.position[1]), primary_p.yaw)
        base_score = min(h.score for h in collected) - 0.08 if collected else 0.3
        if len(collected) >= max_hypotheses:
            collected.pop()
        collected.append(
            PartHypothesis(
                part_id=want_model,
                shape=part.shape,
                pose_class=pose_try,
                xy=primary_p.position[:2].copy(),
                yaw=float(primary_p.yaw),
                position=pos,
                axis=ax,
                rotation=R,
                weight=0.1,
                score=float(base_score),
                cluster_idx=c_idx,
                confidence=float(primary_p.confidence * 0.8),
                views=list(primary_p.extra.get("views", [])),
            )
        )
    return _normalize_weights(collected[:max_hypotheses], beta=8.0)


def build_target_hypotheses(
    scene: SceneEstimate | None,
    goal: GoalSpec,
    *,
    exclude_decoys: list[PartEstimate] | None = None,
    max_hypotheses: int = NBV_MAX_HYPOTHESES,
) -> list[PartHypothesis]:
    clusters = rank_candidate_clusters(scene, goal, exclude_decoys=exclude_decoys)
    if not clusters:
        return []
    return build_hypotheses_for_cluster(clusters[0], goal, max_hypotheses=max_hypotheses)


def hypothesis_matches_goal(hyp: PartHypothesis, goal: GoalSpec) -> bool:
    """Does `hyp` match the goal's requested part kind (and size if explicitly specified)?"""
    if goal.part_kind and hyp.shape != goal.part_kind:
        return False
    selector = getattr(goal, "selector", "")
    if selector == "smaller_bolt" and hyp.part_id in ("bolt_m24x70", "bolt_m30x100"):
        return False
    if goal.part_model in ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100") and selector not in ("", "any_bolt", "bolt"):
        if hyp.part_id != goal.part_model:
            return False
    return True


def should_look(
    hypotheses: list[PartHypothesis],
    goal: GoalSpec,
    *,
    looks_used: int = 0,
    max_looks: int = NBV_MAX_LOOKS,
    conf_threshold: float = 0.78,
) -> bool:
    if looks_used >= max_looks or not hypotheses:
        return False
    top = hypotheses[0]
    # Priority 1 (VISIBILITY.md): single-camera or unviewed targets (e.g. fixture-occluded leaning bolts)
    if len(top.views) < 2 and looks_used == 0:
        return True
    if top.pose_class == "leaning" and "wrist" not in top.views and looks_used == 0:
        return True
    # Priority 2: top hypothesis does not match the requested goal kind/model
    if not hypothesis_matches_goal(top, goal):
        return True
    # Priority 3: when stereo calibration is off, always take 1 close-up wrist look;
    # when RC_STEREO_FIX=1 is on, default to selective triggering on single-cam / leaning / ambiguous targets.
    trigger = os.environ.get("RC_WRIST_NBV_TRIGGER", "auto").lower()
    if trigger == "auto":
        trigger = "selective" if V.stereo_fix_enabled() else "always"
    if trigger == "always" and "wrist" not in top.views and looks_used == 0:
        return True
    # Priority 4: still ambiguous / low confidence
    if top.weight < conf_threshold or top.confidence < 0.72:
        return True
    return False


# ---------------------------------------------------------------------------
# Wrist-image segmentation (merged local ROI), pose refinement & twin CAD scoring
# ---------------------------------------------------------------------------

def _merged_wrist_roi(
    blobs: list[V.Blob2D],
    ctx_w: dict[str, Any],
    cam_w: V.Camera,
    ref_pos: np.ndarray,
    H: int,
    W: int,
    max_px_radius: float = 115.0,
) -> tuple[np.ndarray, tuple[int, int, int, int], bool] | None:
    """Merge all foreground pixels/blobs belonging to the target around `ref_pos`.

    Avoids splitting a close-up bolt's hex head and shank into separate components.
    """
    u_ref, v_ref, d_ref = cam_w.project(np.asarray(ref_pos, float)[None, :])
    if float(d_ref[0]) <= 0.05:
        return None
    u0, v0 = float(u_ref[0]), float(v_ref[0])

    # Collect all blobs whose bbox center or nearest corner is within max_px_radius of (u0, v0)
    near_blobs: list[tuple[float, V.Blob2D]] = []
    for b in blobs:
        x0, y0, x1, y1 = b.bbox
        dx = max(x0 - u0, 0.0, u0 - x1)
        dy = max(y0 - v0, 0.0, v0 - y1)
        d_box = math.hypot(dx, dy)
        if d_box <= max_px_radius:
            near_blobs.append((d_box, b))

    if not near_blobs:
        return None

    near_blobs.sort(key=lambda t: t[0])
    # Anchor on the closest blob, then merge any sibling blob within 30 px of the anchor's bbox
    # (catches bolt head + shank split by shadow, without merging a distant neighbor part!)
    anchor = near_blobs[0][1]
    ax0, ay0, ax1, ay1 = anchor.bbox
    merged = np.zeros((H, W), dtype=bool)
    merged[ay0:ay1, ax0:ax1] |= anchor.mask_crop
    mx0, my0, mx1, my1 = ax0, ay0, ax1, ay1

    for _d, b in near_blobs[1:]:
        bx0, by0, bx1, by1 = b.bbox
        # Gap between bounding boxes
        gx = max(bx0 - mx1, mx0 - bx1, 0)
        gy = max(by0 - my1, my0 - by1, 0)
        if math.hypot(gx, gy) <= 28.0:
            merged[by0:by1, bx0:bx1] |= b.mask_crop
            mx0, my0 = min(mx0, bx0), min(my0, by0)
            mx1, my1 = max(mx1, bx1), max(my1, by1)

    # Check if merged silhouette has a real interior hole (washer / flat nut)
    crop = merged[my0:my1, mx0:mx1]
    filled = V._fill_holes_2d(crop)
    hole_px = int((filled & (~crop)).sum())
    has_hole = hole_px >= max(35, int(0.04 * max(int(crop.sum()), 1)))
    return merged, (mx0, my0, mx1, my1), has_hole


def _score_and_refine_in_wrist(
    part_id: str,
    pose_class: str,
    init_xy: np.ndarray,
    init_yaw: float,
    cam_w: V.Camera,
    fg_iso: np.ndarray,
    rob_mask: np.ndarray,
    blob_bbox: tuple[int, int, int, int],
    fixture_xyyaw: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float]:
    """Score and locally refine (x, y, yaw) of a (part_id, pose_class) hypothesis in the wrist image."""
    part = V.KIT_PARTS[part_id]
    view_obs = [(cam_w, fg_iso, rob_mask, blob_bbox, None)]

    if pose_class == "leaning" and part.shape == "bolt":
        fx, fy, fyaw = float(fixture_xyyaw[0]), float(fixture_xyyaw[1]), float(fixture_xyyaw[2])
        c, s = math.cos(fyaw), math.sin(fyaw)
        dx0, dy0 = float(init_xy[0]) - fx, float(init_xy[1]) - fy
        u0 = float(np.clip(c * dx0 + s * dy0, V.FIXTURE_XM + 0.012, V.FIXTURE_X1 - 0.012))
        best_sc = -1.0
        best_u = u0
        best_th = 0.65
        best_pos, best_R, best_ax = V._part_pose_world(part, "leaning", float(init_xy[0]), float(init_xy[1]), init_yaw, fixture_xyyaw, u0, 0.65)
        u_grid = np.linspace(V.FIXTURE_XM + 0.012, V.FIXTURE_X1 - 0.012, 9)
        for u_try in u_grid:
            for th in (0.50, 0.68, 0.85):
                pos, R, ax = V._part_pose_world(part, "leaning", float(init_xy[0]), float(init_xy[1]), 0.0, fixture_xyyaw, float(u_try), th)
                sc = V._score_part_hypothesis(part, "leaning", pos, R, view_obs, "light")
                if sc > best_sc:
                    best_sc, best_u, best_th = sc, float(u_try), th
                    best_pos, best_R, best_ax = pos, R, ax
        for du in (-0.010, -0.005, 0.0, 0.005, 0.010):
            for dth in (-0.08, 0.0, 0.08):
                u_try = float(np.clip(best_u + du, V.FIXTURE_XM + 0.008, V.FIXTURE_X1 - 0.008))
                th = float(np.clip(best_th + dth, 0.35, 1.05))
                pos, R, ax = V._part_pose_world(part, "leaning", float(init_xy[0]), float(init_xy[1]), 0.0, fixture_xyyaw, u_try, th)
                sc = V._score_part_hypothesis(part, "leaning", pos, R, view_obs, "light")
                if sc > best_sc:
                    best_sc, best_pos, best_R, best_ax = sc, pos, R, ax
        return float(best_sc), best_pos, best_R, best_ax, float(math.atan2(best_ax[1], best_ax[0]))

    z_exp = part.lying_z if pose_class == "lying" else (part.standing_z if pose_class == "standing" else 0.5 * part.across_flats)
    bx0, by0, bx1, by1 = blob_bbox
    ys_b, xs_b = np.nonzero(fg_iso[by0:by1, bx0:bx1])
    if len(xs_b) >= 6:
        cu = bx0 + float(xs_b.mean())
        cv = by0 + float(ys_b.mean())
        hit = cam_w.intersect_z(cu, cv, z_exp)
        if hit is not None and math.hypot(float(hit[0]) - float(init_xy[0]), float(hit[1]) - float(init_xy[1])) < 0.065:
            rx, ry = float(hit[0]), float(hit[1])
        else:
            rx, ry = float(init_xy[0]), float(init_xy[1])
        step_s = max(1, len(xs_b) // 140)
        pts_t = []
        for py, px in zip(ys_b[::step_s], xs_b[::step_s]):
            hpt = cam_w.intersect_z(float(bx0 + px), float(by0 + py), z_exp)
            if hpt is not None:
                pts_t.append(hpt[:2])
        if len(pts_t) >= 8:
            P2 = np.asarray(pts_t, dtype=np.float64)
            Pc = P2 - P2.mean(axis=0, keepdims=True)
            _vals, vecs = np.linalg.eigh((Pc.T @ Pc) / len(Pc))
            pca_yaw = math.atan2(float(vecs[1, 1]), float(vecs[0, 1]))
        else:
            pca_yaw = init_yaw
    else:
        rx, ry, pca_yaw = float(init_xy[0]), float(init_xy[1]), init_yaw

    if part.shape == "bolt" and pose_class == "lying":
        yaw_cands = [pca_yaw, pca_yaw + math.pi, init_yaw, init_yaw + math.pi]
    elif part.shape == "nut" and pose_class == "on_edge":
        yaw_cands = [pca_yaw + k * (math.pi / 4.0) for k in range(4)]
    elif part.shape == "nut" and pose_class == "lying":
        yaw_cands = [init_yaw + math.radians(k * 6.0) for k in range(10)]
    else:
        yaw_cands = [init_yaw]

    best_sc = -1e9
    best_yaw = yaw_cands[0]
    for ya in yaw_cands:
        pos, R, _ = V._part_pose_world(part, pose_class, rx, ry, ya)
        sc = V._score_part_hypothesis(part, pose_class, pos, R, view_obs, "light")
        if sc > best_sc:
            best_sc, best_yaw = sc, ya

    if part.shape == "bolt" and pose_class == "lying":
        for y_try in (best_yaw, best_yaw + math.pi):
            d_ax = np.array([math.cos(y_try), math.sin(y_try)])
            for sh in (-0.012, -0.006, 0.0, 0.006, 0.012):
                tx, ty = rx + sh * d_ax[0], ry + sh * d_ax[1]
                pos, R, _ = V._part_pose_world(part, pose_class, tx, ty, y_try)
                sc = V._score_part_hypothesis(part, pose_class, pos, R, view_obs, "light")
                if sc > best_sc:
                    best_sc, rx, ry, best_yaw = sc, tx, ty, y_try

    do_yaw = (part.shape == "bolt" and pose_class == "lying") or (part.shape == "nut")
    for sxy, syaw in ((0.003, math.radians(8.0)), (0.001, math.radians(2.5))):
        for _ in range(3):
            improved = False
            moves = [(-sxy, 0.0, 0.0), (sxy, 0.0, 0.0), (0.0, -sxy, 0.0), (0.0, sxy, 0.0)]
            if do_yaw:
                moves.extend([(0.0, 0.0, -syaw), (0.0, 0.0, syaw)])
            for dx, dy, dyaw in moves:
                pos, R, _ = V._part_pose_world(part, pose_class, rx + dx, ry + dy, best_yaw + dyaw)
                sc = V._score_part_hypothesis(part, pose_class, pos, R, view_obs, "light")
                if sc > best_sc + 1e-4:
                    best_sc = sc
                    rx, ry, best_yaw = rx + dx, ry + dy, best_yaw + dyaw
                    improved = True
            if not improved:
                break

    pos, R, ax = V._part_pose_world(part, pose_class, rx, ry, best_yaw)
    return float(best_sc), pos, R, ax, float(wrap_angle(best_yaw))


def _twin_cad_iou(
    twin: TwinRenderer,
    q_meas: np.ndarray,
    grip_meas: float,
    fixture_xyyaw: np.ndarray,
    part_id: str,
    pos: np.ndarray,
    R: np.ndarray,
    fg_small: np.ndarray,
    rob_small: np.ndarray,
) -> float:
    """Exact 3D CAD mesh silhouette IoU rendered in the policy-side twin at 320x180."""
    pred_m, _fix_m, _rob_m = twin.render_part_mask(
        q_meas, fixture_xyyaw, part_id, pos, R, gripper=grip_meas, hi_res=True
    )
    valid = ~rob_small
    p = pred_m & valid
    f = fg_small & valid
    union = int((p | f).sum())
    if union < 20:
        return 0.0
    inter = int((p & f).sum())
    return float(inter) / float(union)


def update_hypotheses_from_wrist(
    twin: TwinRenderer,
    hypotheses: list[PartHypothesis],
    obs: dict[str, Any],
    fixture_xyyaw: np.ndarray,
    goal: GoalSpec,
) -> tuple[list[PartHypothesis], dict[str, Any]]:
    """Update hypothesis weights & refine poses using one real wrist image + twin CAD scoring."""
    t0 = time.perf_counter()
    raw_images = obs.get("images") or {}
    img_wrist = V._decode_image(raw_images.get("wrist"))
    proprio = obs.get("proprio") or {}
    if img_wrist is None or not hypotheses:
        return hypotheses, {"status": "no_wrist_image", "latency_s": time.perf_counter() - t0}

    H, W = img_wrist.shape[:2]
    cam_w = V._wrist_camera_from_proprio(proprio, W, H)
    if cam_w is None:
        return hypotheses, {"status": "no_wrist_cam", "latency_s": time.perf_counter() - t0}

    q_meas = np.asarray(
        proprio.get("joint_pos", K.active_embodiment.get().goal_wrist_joints()), dtype=np.float64
    ).reshape(-1)
    grip_meas = float(proprio.get("gripper", 0.75))
    rob_mask, twin_fix_mask = twin.render_scene_masks(q_meas, fixture_xyyaw, gripper=grip_meas, out_size=(W, H))
    rob_mask = V._dilate_mask(rob_mask, 3)

    blobs_w, ctx_w = V._segment_view(img_wrist, cam_w, rob_mask, fixture_xyyaw)
    ref_pos = hypotheses[0].position
    fx, fy, fyaw = float(fixture_xyyaw[0]), float(fixture_xyyaw[1]), float(fixture_xyyaw[2])
    c_f, s_f = math.cos(fyaw), math.sin(fyaw)
    dx_f, dy_f = float(ref_pos[0]) - fx, float(ref_pos[1]) - fy
    u_fix = c_f * dx_f + s_f * dy_f
    v_fix = -s_f * dx_f + c_f * dy_f
    near_fixture = (abs(u_fix) < 0.15) and (-0.15 < v_fix < 0.04)

    roi = _merged_wrist_roi(blobs_w, ctx_w, cam_w, ref_pos, H, W)
    if near_fixture:
        # A bolt leaning against the dark-gray fixture (-y face) projects over twin_fix_mask,
        # so _segment_view masks it out. Recover bright metallic steel pixels over twin_fix_mask!
        hsv = cv2.cvtColor(img_wrist, cv2.COLOR_RGB2HSV)
        s_ch = hsv[..., 1].astype(np.float32) / 255.0
        v_ch = hsv[..., 2].astype(np.float32) / 255.0
        steel_on_fix = twin_fix_mask & (~rob_mask) & (v_ch > 0.30) & (s_ch < 0.30)
        u_ref, v_ref, d_ref = cam_w.project(np.asarray(ref_pos, float)[None, :])
        if float(d_ref[0]) > 0.05:
            u0, v0 = float(u_ref[0]), float(v_ref[0])
            x0w = max(0, int(u0 - 125))
            x1w = min(W, int(u0 + 125))
            y0w = max(0, int(v0 - 125))
            y1w = min(H, int(v0 + 125))
            win_steel = np.zeros((H, W), dtype=bool)
            win_steel[y0w:y1w, x0w:x1w] = steel_on_fix[y0w:y1w, x0w:x1w]
            if int(win_steel.sum()) >= 60:
                if roi is None:
                    ys_s, xs_s = np.nonzero(win_steel)
                    roi = (
                        win_steel,
                        (int(xs_s.min()), int(ys_s.min()), int(xs_s.max()) + 1, int(ys_s.max()) + 1),
                        False,
                    )
                else:
                    fg_prev, (px0, py0, px1, py1), hole_prev = roi
                    fg_comb = fg_prev | win_steel
                    ys_s, xs_s = np.nonzero(fg_comb)
                    roi = (
                        fg_comb,
                        (int(xs_s.min()), int(ys_s.min()), int(xs_s.max()) + 1, int(ys_s.max()) + 1),
                        hole_prev,
                    )

    if roi is None:
        return hypotheses, {
            "status": "no_wrist_blob",
            "n_blobs": len(blobs_w),
            "latency_s": round(time.perf_counter() - t0, 3),
        }

    fg_iso, blob_bbox, has_hole = roi
    bx0, by0, bx1, by1 = blob_bbox
    ys_f, xs_f = np.nonzero(fg_iso[by0:by1, bx0:bx1])
    cu = bx0 + float(xs_f.mean()) if len(xs_f) else 0.5 * (bx0 + bx1)
    cv = by0 + float(ys_f.mean()) if len(ys_f) else 0.5 * (by0 + by1)

    candidate_pairs: dict[tuple[str, str], PartHypothesis | None] = {}
    for h in hypotheses:
        candidate_pairs[(h.part_id, h.pose_class)] = h

    extra_pairs: list[tuple[str, str]] = [
        ("bolt_m16x50", "lying"),
        ("bolt_m24x70", "lying"),
        ("bolt_m30x100", "lying"),
        ("bolt_m16x50", "standing"),
        ("bolt_m24x70", "standing"),
        ("bolt_m30x100", "standing"),
        ("nut_m24", "lying"),
        ("nut_m30", "lying"),
        ("nut_m36", "lying"),
        ("nut_m24", "on_edge"),
        ("nut_m30", "on_edge"),
        ("nut_m36", "on_edge"),
        ("washer_m33", "lying"),
    ]
    if near_fixture:
        extra_pairs.extend([
            ("bolt_m16x50", "leaning"),
            ("bolt_m24x70", "leaning"),
            ("bolt_m30x100", "leaning"),
        ])
    for pid, ptype in extra_pairs:
        if (pid, ptype) not in candidate_pairs:
            candidate_pairs[(pid, ptype)] = None

    screened: list[tuple[float, str, str, PartHypothesis | None]] = []
    for (pid, ptype), existing in candidate_pairs.items():
        if existing is not None:
            screened.append((1.0, pid, ptype, existing))
        elif ptype == "leaning":
            # Always evaluate leaning bolt hypotheses directly when near fixture
            screened.append((0.9, pid, ptype, None))
        else:
            part = V.KIT_PARTS[pid]
            z_exp = part.lying_z if ptype == "lying" else (part.standing_z if ptype == "standing" else 0.5 * part.across_flats)
            hit = cam_w.intersect_z(cu, cv, z_exp)
            if hit is None:
                continue
            pos0, R0, _ = V._part_pose_world(part, ptype, float(hit[0]), float(hit[1]), hypotheses[0].yaw)
            sc0 = V._score_part_hypothesis(part, ptype, pos0, R0, [(cam_w, fg_iso, rob_mask, blob_bbox, None)], "light")
            if (part.shape == "bolt" and ptype == "lying") or (part.shape == "nut" and ptype == "on_edge"):
                pos1, R1, _ = V._part_pose_world(part, ptype, float(hit[0]), float(hit[1]), hypotheses[0].yaw + math.pi / 2.0)
                sc1 = V._score_part_hypothesis(part, ptype, pos1, R1, [(cam_w, fg_iso, rob_mask, blob_bbox, None)], "light")
                sc0 = max(sc0, sc1)
            screened.append((sc0, pid, ptype, None))

    existing_items = [x for x in screened if x[3] is not None]
    new_items = sorted([x for x in screened if x[3] is None], key=lambda x: x[0], reverse=True)[:5]
    to_refine = existing_items + new_items

    # Downsample fg_iso & rob_mask to twin hi_res (320x180) once for exact CAD mesh re-scoring
    fg_small_raw = cv2.resize(fg_iso.astype(np.uint8), (twin.hi_w, twin.hi_h), interpolation=cv2.INTER_NEAREST) > 0
    fg_small = cv2.dilate(fg_small_raw.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    rob_small = cv2.resize(rob_mask.astype(np.uint8), (twin.hi_w, twin.hi_h), interpolation=cv2.INTER_NEAREST) > 0

    ref_xy = hypotheses[0].xy
    ref_yaw = hypotheses[0].yaw
    refined: list[tuple[float, float, str, str, np.ndarray, np.ndarray, np.ndarray, float, PartHypothesis | None]] = []
    for _sc0, pid, ptype, existing in to_refine:
        init_xy = existing.xy if existing is not None else ref_xy
        init_yaw = existing.yaw if existing is not None else ref_yaw
        sc_prim, pos, R, ax, yaw = _score_and_refine_in_wrist(
            pid, ptype, init_xy, init_yaw, cam_w, fg_iso, rob_mask, blob_bbox, fixture_xyyaw
        )
        refined.append((sc_prim, 0.0, pid, ptype, pos, R, ax, yaw, existing))

    # Re-score top 6 refined candidates with exact 3D CAD mesh segmentation in the policy-side twin!
    refined.sort(key=lambda r: r[0], reverse=True)
    updated: list[PartHypothesis] = []
    for i, (sc_prim, _, pid, ptype, pos, R, ax, yaw, existing) in enumerate(refined):
        if i < 6:
            cad_iou = _twin_cad_iou(twin, q_meas, grip_meas, fixture_xyyaw, pid, pos, R, fg_small, rob_small)
            sc = 0.35 * sc_prim + 0.65 * cad_iou
        else:
            cad_iou = sc_prim
            sc = sc_prim

        part = V.KIT_PARTS[pid]
        if ptype == "leaning" and cad_iou < 0.40:
            sc -= 0.25
        # Guard against lying 2-cam hex nut flipping to on_edge due to dark bevel/hole shadow
        if (
            existing is not None
            and len(existing.views) >= 2
            and part.shape == "nut"
            and existing.pose_class == "lying"
            and ptype == "on_edge"
            and cad_iou < 0.72
        ):
            sc -= 0.18
        if part.shape == "washer":
            sc += 0.05 if has_hole else -0.14
        elif part.shape == "nut" and ptype == "lying":
            sc += 0.03 if has_hole else -0.06
        elif part.shape == "bolt" and ptype == "lying" and has_hole:
            sc -= 0.12

        prior_w = existing.weight if existing is not None else 0.05
        if existing is not None and len(existing.views) >= 2:
            prior_alpha = 1.25 if V.stereo_fix_enabled() else 0.90
        else:
            prior_alpha = 0.20
        log_post = prior_alpha * math.log(max(prior_w, 1e-3)) + 13.0 * sc
        views = list(existing.views) if existing is not None else []
        if "wrist" not in views:
            views.append("wrist")
        updated.append(
            PartHypothesis(
                part_id=pid,
                shape=part.shape,
                pose_class=ptype,
                xy=pos[:2].copy(),
                yaw=yaw,
                position=pos,
                axis=ax,
                rotation=R,
                weight=1.0,
                score=log_post,
                cluster_idx=existing.cluster_idx if existing is not None else hypotheses[0].cluster_idx,
                confidence=float(np.clip(cad_iou, 0.1, 0.99)),
                views=views,
                wrist_iou=float(cad_iou),
            )
        )

    updated = _normalize_weights(updated, beta=1.0)[:NBV_MAX_HYPOTHESES]
    return updated, {
        "status": "updated",
        "top_id": updated[0].part_id if updated else None,
        "top_pose": updated[0].pose_class if updated else None,
        "top_weight": round(updated[0].weight, 3) if updated else 0.0,
        "top_iou": round(updated[0].wrist_iou, 3) if updated else 0.0,
        "has_hole": has_hole,
        "latency_s": round(time.perf_counter() - t0, 3),
    }


def ibvs_wrist_correction(
    obs: dict[str, Any],
    est_pos: np.ndarray,
    est_yaw: float,
    part_kind: str,
    fixture_xyyaw: np.ndarray | None = None,
) -> tuple[np.ndarray | None, float | None, float]:
    """Pure-OpenCV/NumPy eye-in-hand IBVS measurement from one wrist frame during descent.

    Projects `est_pos` into the wrist camera, segments fastener blobs via `V._segment_view`
    (pure classical CV + analytical UR12e capsule self-mask), picks the blob nearest `(u0, v0)`,
    back-projects its centroid onto `z = est_pos[2]` (pinhole IBVS Jacobian), and estimates
    bolt yaw via 2D PCA (mod 180 deg). Returns `(delta_xy_m, delta_yaw_rad, latency_ms)`.
    """
    t0 = time.perf_counter()
    raw_images = obs.get("images") or {}
    img_rgb = V._decode_image(raw_images.get("wrist"))
    proprio = obs.get("proprio") or {}
    if img_rgb is None:
        return None, None, (time.perf_counter() - t0) * 1000.0

    H, W = img_rgb.shape[:2]
    cam = V._wrist_camera_from_proprio(proprio, W, H)
    if cam is None:
        return None, None, (time.perf_counter() - t0) * 1000.0

    est_pos = np.asarray(est_pos, dtype=np.float64)
    u_ref, v_ref, d_ref = cam.project(est_pos[None, :])
    if float(d_ref[0]) <= 0.05:
        return None, None, (time.perf_counter() - t0) * 1000.0
    u0, v0 = float(u_ref[0]), float(v_ref[0])
    if not (20 <= u0 < W - 20 and 20 <= v0 < H - 20):
        return None, None, (time.perf_counter() - t0) * 1000.0

    rob_mask = V._project_capsules_mask(V._ur12e_capsules(proprio), cam)
    rob_mask = cv2.dilate(rob_mask.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0
    if fixture_xyyaw is None:
        fixture_xyyaw = np.array([0.45, 0.25, 0.0], dtype=np.float64)
    blobs, _ = V._segment_view(img_rgb, cam, rob_mask, fixture_xyyaw)
    if not blobs:
        return None, None, (time.perf_counter() - t0) * 1000.0

    px_per_m = cam.f / float(d_ref[0])
    max_px = 0.030 * px_per_m
    best_blob = None
    best_dist = 1e9
    for b in blobs:
        if b.area < 40:
            continue
        cu, cv = float(b.centroid_uv[0]), float(b.centroid_uv[1])
        d = math.hypot(cu - u0, cv - v0)
        if d <= max_px and d < best_dist:
            best_dist = d
            best_blob = b
    if best_blob is None:
        return None, None, (time.perf_counter() - t0) * 1000.0

    u_obs, v_obs = float(best_blob.centroid_uv[0]), float(best_blob.centroid_uv[1])
    p_obs = cam.intersect_z(u_obs, v_obs, float(est_pos[2]))
    if p_obs is None:
        return None, None, (time.perf_counter() - t0) * 1000.0
    delta_xy = p_obs[:2] - est_pos[:2]
    if float(np.linalg.norm(delta_xy)) > 0.025:
        return None, None, (time.perf_counter() - t0) * 1000.0

    delta_yaw = None
    if part_kind == "bolt" and best_blob.mask_crop is not None:
        ys, xs = np.nonzero(best_blob.mask_crop)
        if len(xs) >= 40:
            pts = np.stack([xs - xs.mean(), ys - ys.mean()], axis=1).astype(np.float64)
            cov = (pts.T @ pts) / max(len(pts), 1)
            eigvals, eigvecs = np.linalg.eigh(cov)
            if eigvals[1] > 1.8 * max(eigvals[0], 1e-6):
                v_major = eigvecs[:, 1]
                p_a = cam.intersect_z(u_obs - 20.0 * v_major[0], v_obs - 20.0 * v_major[1], float(est_pos[2]))
                p_b = cam.intersect_z(u_obs + 20.0 * v_major[0], v_obs + 20.0 * v_major[1], float(est_pos[2]))
                if p_a is not None and p_b is not None:
                    obs_yaw = math.atan2(float(p_b[1] - p_a[1]), float(p_b[0] - p_a[0]))
                    dy = wrap_angle(obs_yaw - est_yaw)
                    if dy > math.pi / 2:
                        dy -= math.pi
                    elif dy < -math.pi / 2:
                        dy += math.pi
                    delta_yaw = float(dy)

    return delta_xy, delta_yaw, (time.perf_counter() - t0) * 1000.0


# ==============================================================================
# NBV v3: Policy-Observable Stereo Trigger + Mask R-CNN Wrist Masks + Margin Gate
# ==============================================================================

_PART_DET_CACHE: dict[str, Any] = {"loaded": False, "model": None, "classes": [], "device": "cpu", "path": None}


def _find_part_det_dir() -> str | None:
    env_dir = os.environ.get("RC_PART_DET_DIR", "").strip()
    candidates = [env_dir] if env_dir else []
    weights_dir = os.environ.get("RC_WEIGHTS_DIR", "").strip()
    if weights_dir:
        candidates.append(str(Path(weights_dir) / "part_det"))
    here = Path(__file__).resolve()
    candidates.extend([
        "/weights/part_det",
        "/mnt/rc-shared/weights/part_det",
        "/tmp/part_det",
        str(here.parents[2] / "weights" / "part_det"),
        str(here.parents[3] / "weights" / "part_det"),
        "/workspace/part_det",
        "/app/part_det",
    ])
    for d in candidates:
        if d and os.path.isfile(os.path.join(d, "model.safetensors")) and os.path.isfile(os.path.join(d, "config.json")):
            return d
    return None


def get_part_det_model() -> tuple[Any, list[str], str]:
    """Lazy-load offline Mask R-CNN wrist detector (`part_det/model.safetensors`)."""
    if _PART_DET_CACHE["loaded"]:
        return _PART_DET_CACHE["model"], _PART_DET_CACHE["classes"], _PART_DET_CACHE["device"]
    _PART_DET_CACHE["loaded"] = True
    if os.environ.get("RC_NBV_DISABLE_PART_DET", "0") == "1":
        return None, [], "cpu"
    d = _find_part_det_dir()
    if d is None:
        return None, [], "cpu"
    try:
        import json
        import torch
        from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
        from torchvision.models.detection.rpn import AnchorGenerator
        from safetensors.torch import load_file

        with open(os.path.join(d, "config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        classes = list(cfg["classes"])
        anchor_sizes = tuple(tuple(s) for s in cfg["anchor_sizes"])
        model = maskrcnn_resnet50_fpn_v2(
            weights=None,
            weights_backbone=None,
            num_classes=len(classes),
            min_size=int(cfg.get("min_size", 360)),
            max_size=int(cfg.get("max_size", 640)),
            box_score_thresh=0.30,
            box_nms_thresh=float(cfg.get("nms_thresh", 0.45)),
        )
        model.rpn.anchor_generator = AnchorGenerator(
            sizes=anchor_sizes,
            aspect_ratios=((0.5, 1.0, 2.0),) * len(anchor_sizes),
        )
        sd = {k: v.float() for k, v in load_file(os.path.join(d, "model.safetensors")).items()}
        model.load_state_dict(sd, strict=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 4))
        model.to(device).eval()
        _PART_DET_CACHE.update({"model": model, "classes": classes, "device": device, "path": d})
        return model, classes, device
    except Exception:
        return None, [], "cpu"


def detect_wrist_target_mask(
    img_rgb: np.ndarray,
    goal: Any,
    *,
    prefer_xy_cam: tuple[float, float] | None = None,
) -> tuple[np.ndarray | None, str | None, float, dict[str, Any]]:
    """Run offline Mask R-CNN on a wrist RGB frame and select the target fastener mask."""
    t0 = time.perf_counter()
    model, classes, device = get_part_det_model()
    if model is None:
        return None, None, 0.0, {"detector": "none", "det_s": 0.0}
    import torch

    x = torch.from_numpy(np.ascontiguousarray(img_rgb).copy()).permute(2, 0, 1).float().div_(255.0).to(device)
    with torch.no_grad():
        out = model([x])[0]
    dt = time.perf_counter() - t0

    goal_model = getattr(goal, "part_model", None)
    goal_kind = str(getattr(goal, "part_kind", "bolt"))
    labels = out["labels"].detach().cpu().tolist()
    scores = out["scores"].detach().cpu().tolist()
    masks = out["masks"].detach().cpu().numpy()

    cands = []
    for lbl, sc, m in zip(labels, scores, masks):
        if lbl <= 0 or lbl >= len(classes):
            continue
        cls_name = classes[lbl]
        if not cls_name.startswith(goal_kind + "_"):
            continue
        exact = 1 if (goal_model and cls_name == goal_model) else 0
        # Never confuse an M30 bolt (or wrong-size part) for an M16 target
        if goal_model and not exact:
            if not (goal_model == "bolt_m16x50" and cls_name == "bolt_m24x70" and int((m[0] > 0.5).sum()) < 1400):
                continue
        bmask = m[0] > 0.5
        area = int(bmask.sum())
        if area < 60:
            continue
        ys, xs = np.nonzero(bmask)
        cu, cv = float(xs.mean()), float(ys.mean())
        dist_pen = 0.0
        if prefer_xy_cam is not None:
            dist_pen = 0.0015 * math.hypot(cu - prefer_xy_cam[0], cv - prefer_xy_cam[1])
        rank_sc = float(exact) * 1.5 + float(sc) - dist_pen
        cands.append((rank_sc, exact, float(sc), cls_name, bmask, area, cu, cv))

    if not cands:
        return None, None, 0.0, {"detector": "part_det", "det_s": round(dt, 3), "n_dets": len(labels)}

    cands.sort(key=lambda t: t[0], reverse=True)
    _, exact, sc, cls_name, bmask, area, cu, cv = cands[0]
    return bmask, cls_name, sc, {
        "detector": "part_det",
        "det_s": round(dt, 3),
        "det_cls": cls_name,
        "det_score": round(sc, 3),
        "det_area": area,
        "det_exact": bool(exact),
        "det_uv": [round(cu, 1), round(cv, 1)],
    }


RIGHT_WRIST_NEAR_FIXTURE_OR_LEANING_INVALID: bool = True
RIGHT_WRIST_FIXTURE_FACE_THRESH_M: float = 0.050


def _dist_to_fixture_face_m(pos_xy: np.ndarray, scene: Any | None) -> float | None:
    """Euclidean XY distance from `pos_xy` to the nearest detected fixture face, or None."""
    if scene is None:
        return None
    fx_xy = getattr(scene, "fixture_xy", None)
    if fx_xy is None:
        return None
    fx_arr = np.asarray(fx_xy, dtype=np.float64).reshape(-1)
    if fx_arr.size < 2 or not bool(np.all(np.isfinite(fx_arr[:2]))):
        return None
    yaw = float(getattr(scene, "fixture_yaw", 0.0) or 0.0)
    dx = float(pos_xy[0]) - float(fx_arr[0])
    dy = float(pos_xy[1]) - float(fx_arr[1])
    c, s = math.cos(yaw), math.sin(yaw)
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    qx = max(float(V.FIXTURE_XM) - lx, 0.0, lx - float(V.FIXTURE_X1))
    qy = max(float(V.FIXTURE_Y0) - ly, 0.0, ly - float(V.FIXTURE_Y1))
    return float(math.hypot(qx, qy))


def has_valid_stereo_pose(
    part: Any | None,
    *,
    disagreement_thresh_m: float = 0.050,
    scene: Any | None = None,
) -> bool:
    """Return True iff `part` already carries a valid multi-view stereo/calibrated pose.

    Add-only NBV rule: NBV may only add a pose when no valid stereo/calibrated pose of the
    target exists. It never replaces one unless the stereo pose fails its own validity checks
    (non-finite position, invalid Z, zero confidence, <2 camera views, per-view triangulation
    disagreement above threshold, or a no-left `right+wrist` pose that is leaning or within
    50 mm of a detected fixture face).
    """
    if part is None:
        return False
    pos = getattr(part, "position", None)
    if pos is None:
        return False
    pos_arr = np.asarray(pos, dtype=np.float64).reshape(-1)
    if pos_arr.size < 3 or not bool(np.all(np.isfinite(pos_arr[:3]))):
        return False
    if float(pos_arr[2]) < -0.02 or float(pos_arr[2]) > 0.45:
        return False
    if float(getattr(part, "confidence", 0.0)) <= 0.0:
        return False
    ex = getattr(part, "extra", None) or {}
    views = set(ex.get("views") or [])
    if len(views) < 2:
        return False
    pose_label = str(getattr(part, "pose_hint", "") or getattr(part, "pose_class", "") or "")
    kind_label = str(getattr(part, "kind", "") or "")
    is_lying_bolt = kind_label == "bolt" and pose_label == "lying"
    disagree = float(ex.get("per_view_disagreement_m") or 0.0)
    if not math.isfinite(disagree) or (disagree > disagreement_thresh_m and not is_lying_bolt):
        return False
    if RIGHT_WRIST_NEAR_FIXTURE_OR_LEANING_INVALID and "left" not in views:
        if pose_label == "leaning":
            return False
        dist_face = _dist_to_fixture_face_m(pos_arr[:2], scene)
        if dist_face is not None and dist_face <= RIGHT_WRIST_FIXTURE_FACE_THRESH_M:
            return False
    return True


def should_trigger_stereo_nbv(
    scene: Any,
    goal: Any,
    *,
    disagreement_thresh_m: float = 0.050,
    selected_part: Any | None = None,
) -> tuple[bool, str, Any | None]:
    """Policy-observable add-only stereo reliability gate. Never reads oracle or visibility_map.

    Fires ONLY when no valid multi-view stereo/calibrated pose exists for the target
    (missing target, <2 views, or stereo pose fails its own validity checks).
    """
    if has_valid_stereo_pose(selected_part, disagreement_thresh_m=disagreement_thresh_m, scene=scene):
        return False, "valid_stereo_selected", selected_part

    if scene is None:
        return True, "no_scene", None
    parts = list(getattr(scene, "parts", []) or [])
    goal_model = getattr(goal, "part_model", None)
    goal_kind = str(getattr(goal, "part_kind", "bolt"))

    if goal_model:
        matched = [p for p in parts if getattr(p, "raw_kind", None) == goal_model]
    else:
        matched = [p for p in parts if getattr(p, "kind", None) == goal_kind]

    if not matched:
        return True, "missing_target", None

    # Pick the best stereo-supported candidate matching the goal
    def _stereo_rank(p: Any) -> tuple[int, int, float]:
        ex = getattr(p, "extra", None) or {}
        views = set(ex.get("views") or [])
        valid = 1 if has_valid_stereo_pose(p, disagreement_thresh_m=disagreement_thresh_m, scene=scene) else 0
        return (valid, len(views), float(getattr(p, "confidence", 0.0)))

    best = max(matched, key=_stereo_rank)
    if has_valid_stereo_pose(best, disagreement_thresh_m=disagreement_thresh_m, scene=scene):
        return False, "valid_stereo_ok", best

    ex = getattr(best, "extra", None) or {}
    views = set(ex.get("views") or [])
    disagree = float(ex.get("per_view_disagreement_m") or 0.0)
    conf = float(getattr(best, "confidence", 0.0))
    pose_hint = str(getattr(best, "pose_hint", "") or getattr(best, "pose_class", "") or "")

    if len(views) < 2:
        if "right" in views and pose_hint == "leaning" and conf >= 0.75:
            return False, "right_leaning_high_conf", best
        return True, "missing_left" if "left" not in views else "single_view", best
    is_lying_bolt = str(getattr(best, "kind", "") or "") == "bolt" and pose_hint == "lying"
    if not math.isfinite(disagree) or (disagree > disagreement_thresh_m and not is_lying_bolt):
        return True, f"disagreement_{disagree*1000:.1f}mm", best
    if RIGHT_WRIST_NEAR_FIXTURE_OR_LEANING_INVALID and "left" not in views:
        if pose_hint == "leaning":
            return True, "no_left_leaning", best
        pos_arr = np.asarray(getattr(best, "position", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(-1)
        dist_face = _dist_to_fixture_face_m(pos_arr[:2], scene)
        if dist_face is not None and dist_face <= RIGHT_WRIST_FIXTURE_FACE_THRESH_M:
            return True, f"no_left_near_fixture_{dist_face*1000:.0f}mm", best
    return True, "stereo_invalid", best


def _make_leaning_pose(pos_xy: np.ndarray, z: float, yaw_out: float, tilt_from_vert: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """General leaning bolt pose: head down & outward along `yaw_out`, tip up against support."""
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    n_out = np.array([math.cos(yaw_out), math.sin(yaw_out), 0.0], dtype=np.float64)
    c, s = math.cos(tilt_from_vert), math.sin(tilt_from_vert)
    # body +x points from tip toward head (downward & outward from fixture)
    ax_x = -c * up + s * n_out
    ax_x /= max(float(np.linalg.norm(ax_x)), 1e-9)
    ax_y = np.cross(up, ax_x)
    if float(np.linalg.norm(ax_y)) < 1e-6:
        ax_y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    ax_y /= float(np.linalg.norm(ax_y))
    ax_z = np.cross(ax_x, ax_y)
    R = np.column_stack([ax_x, ax_y, ax_z])
    pos = np.array([float(pos_xy[0]), float(pos_xy[1]), float(z)], dtype=np.float64)
    return pos, R, ax_x


def _build_pose_mode_hypotheses_from_mask(
    cam: V.Camera,
    bmask: np.ndarray,
    part_id: str,
    fx_xyyaw: np.ndarray,
    *,
    fixture_observed: bool = True,
) -> list[PartHypothesis]:
    """Generate K<=5 pose-mode hypotheses (lying, leaning on fixture, standing) from wrist mask."""
    part = V.KIT_PARTS.get(part_id)
    if part is None:
        return []
    ys, xs = np.nonzero(bmask)
    if len(xs) < 40:
        return []
    u_c, v_c = float(xs.mean()), float(ys.mean())

    # 2D PCA principal axis on wrist mask for lying/leaning yaw initialization
    pts = np.stack([xs - u_c, ys - v_c], axis=1).astype(np.float64)
    cov = (pts.T @ pts) / max(len(pts), 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    v_maj = eigvecs[:, 1]
    elong = float(math.sqrt(max(eigvals[1], 1e-6) / max(eigvals[0], 1e-6)))

    hyps: list[PartHypothesis] = []
    fx_xy = np.asarray(fx_xyyaw[:2], dtype=np.float64)

    # 1. Lying hypothesis (single primary yaw from mask PCA so lying(0) and lying(pi) don't self-tie)
    p_lie = cam.intersect_z(u_c, v_c, part.lying_z)
    if p_lie is not None:
        p_a = cam.intersect_z(u_c - 18.0 * v_maj[0], v_c - 18.0 * v_maj[1], part.lying_z)
        p_b = cam.intersect_z(u_c + 18.0 * v_maj[0], v_c + 18.0 * v_maj[1], part.lying_z)
        yaw_lie = math.atan2(float(p_b[1] - p_a[1]), float(p_b[0] - p_a[0])) if (p_a is not None and p_b is not None) else 0.0
        pos, R, ax = V._part_pose_world(part, "lying", float(p_lie[0]), float(p_lie[1]), wrap_angle(yaw_lie))
        hyps.append(PartHypothesis(
            part_id=part_id, shape=part.shape, pose_class="lying",
            xy=pos[:2].copy(), yaw=wrap_angle(yaw_lie), position=pos.copy(), axis=ax.copy(), rotation=R.copy(),
            weight=0.25, score=0.0, views=["wrist"],
        ))

    # 2. General leaning-on-fixture hypothesis — ONLY when a fixture is observed AND bolt is physically adjacent (<=19 cm)
    if part.shape == "bolt" and fixture_observed:
        # Rigid-body CoM height of a leaning bolt (head on table, tip against fixture)
        z_lean0 = 0.5 * float(part.full_length) * math.cos(0.58) + 0.25 * float(part.across_flats) * math.sin(0.58) + 0.004
        p_ln_ref = cam.intersect_z(u_c, v_c, z_lean0)
        if p_ln_ref is not None:
            rel = p_ln_ref[:2] - fx_xy
            dist_fix = float(np.linalg.norm(rel))
            if dist_fix <= 0.19:
                yaw_out = math.atan2(float(rel[1]), float(rel[0])) if dist_fix > 1e-4 else (-math.pi / 2.0)
                pos, R, ax = _make_leaning_pose(p_ln_ref[:2], z_lean0, yaw_out, 0.58)
                hyps.append(PartHypothesis(
                    part_id=part_id, shape=part.shape, pose_class="leaning",
                    xy=pos[:2].copy(), yaw=yaw_out, position=pos.copy(), axis=ax.copy(), rotation=R.copy(),
                    weight=0.25, score=0.0, views=["wrist"],
                ))

    # 3. Standing hypothesis
    p_st = cam.intersect_z(u_c, v_c, part.standing_z)
    if p_st is not None and (elong < 1.9 or part.shape != "bolt"):
        pos, R, ax = V._part_pose_world(part, "standing", float(p_st[0]), float(p_st[1]), 0.0)
        hyps.append(PartHypothesis(
            part_id=part_id, shape=part.shape, pose_class="standing",
            xy=pos[:2].copy(), yaw=0.0, position=pos.copy(), axis=ax.copy(), rotation=R.copy(),
            weight=0.20, score=0.0, views=["wrist"],
        ))

    return hyps[:NBV_MAX_HYPOTHESES]


def _score_hyp_against_mask(
    twin: TwinRenderer,
    h: PartHypothesis,
    cam: V.Camera,
    obs_mask: np.ndarray,
    fx_xyyaw: np.ndarray,
    q: np.ndarray,
) -> tuple[float, PartHypothesis]:
    """Score hypothesis silhouette IoU in the MuJoCo twin, with fast local XY/yaw refinement."""
    part = V.KIT_PARTS.get(h.part_id)
    if part is None:
        return 0.0, h

    best_iou = -1.0
    best_pos = h.position.copy()
    best_R = h.rotation.copy()
    best_yaw = h.yaw
    best_ax = h.axis.copy()
    obs_small_cache: list[np.ndarray | None] = [None]

    def _eval(pos: np.ndarray, R: np.ndarray) -> float:
        rmask, _, _ = twin.render_part_mask(q, fx_xyyaw, h.part_id, pos, R, hi_res=False)
        if obs_small_cache[0] is None:
            obs_small_cache[0] = cv2.resize(
                obs_mask.astype(np.uint8),
                (rmask.shape[1], rmask.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ) > 0
        obs_s = obs_small_cache[0]
        inter = int((rmask & obs_s).sum())
        union = int((rmask | obs_s).sum())
        return float(inter) / float(max(union, 1))

    if h.pose_class == "leaning" and part.shape == "bolt":
        # Refine general leaning pose: XY (+/-8 mm), tilt from vertical, and outward yaw (+/-18 deg)
        base_xy = h.position[:2].copy()
        best_th = 0.58
        for dx in (-0.008, 0.0, 0.008):
            for dy in (-0.008, 0.0, 0.008):
                for th in (0.46, 0.60, 0.74):
                    z_th = 0.5 * float(part.full_length) * math.cos(th) + 0.25 * float(part.across_flats) * math.sin(th) + 0.004
                    p_try, R_try, ax_try = _make_leaning_pose(base_xy + np.array([dx, dy]), z_th, h.yaw, th)
                    sc = _eval(p_try, R_try)
                    if sc > best_iou:
                        best_iou = sc
                        best_pos = p_try
                        best_R = R_try
                        best_ax = ax_try
                        best_yaw = h.yaw
                        best_th = th
        z_best = 0.5 * float(part.full_length) * math.cos(best_th) + 0.25 * float(part.across_flats) * math.sin(best_th) + 0.004
        for dyaw_deg in (-18.0, 0.0, 18.0):
            yw = wrap_angle(h.yaw + math.radians(dyaw_deg))
            p_try, R_try, ax_try = _make_leaning_pose(best_pos[:2], z_best, yw, best_th)
            sc = _eval(p_try, R_try)
            if sc > best_iou:
                best_iou = sc
                best_pos = p_try
                best_R = R_try
                best_ax = ax_try
                best_yaw = yw
    else:
        # Coarse XY grid around initial back-projection
        for dx in (-0.008, 0.0, 0.008):
            for dy in (-0.008, 0.0, 0.008):
                p_try = h.position + np.array([dx, dy, 0.0])
                sc = _eval(p_try, h.rotation)
                if sc > best_iou:
                    best_iou = sc
                    best_pos = p_try

        # Fine yaw refinement for lying bolts
        if part.shape == "bolt":
            for dyaw_deg in (-12.0, 0.0, 12.0):
                yw = wrap_angle(h.yaw + math.radians(dyaw_deg))
                c, s = math.cos(math.radians(dyaw_deg)), math.sin(math.radians(dyaw_deg))
                rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                R_try = rz @ h.rotation
                sc = _eval(best_pos, R_try)
                if sc > best_iou:
                    best_iou = sc
                    best_R = R_try
                    best_yaw = yw
                    best_ax = (rz @ h.axis)

    refined = PartHypothesis(
        part_id=h.part_id,
        shape=h.shape,
        pose_class=h.pose_class,
        xy=best_pos[:2].copy(),
        yaw=best_yaw,
        position=best_pos,
        axis=best_ax,
        rotation=best_R,
        weight=h.weight,
        score=h.score + 14.0 * max(best_iou, 0.0),
        cluster_idx=h.cluster_idx,
        confidence=float(np.clip(best_iou, 0.1, 0.99)),
        views=list(set(h.views) | {"wrist"}),
        wrist_iou=float(max(best_iou, 0.0)),
    )
    return float(max(best_iou, 0.0)), refined


def select_disagreement_view(
    twin: TwinRenderer,
    cands: list[dict[str, Any]],
    hyps: list[PartHypothesis],
    fx_xyyaw: np.ndarray,
    q_cur: np.ndarray,
    prev_view_dirs: list[np.ndarray],
) -> dict[str, Any] | None:
    """Pick the reachable collision-free wrist pose maximizing top-2 silhouette disagreement minus travel cost."""
    if not cands:
        return None
    top2 = hyps[:2]
    best_cand = None
    best_val = -1e9
    for cand in cands[:5]:
        vdir = cand["view_dir"]
        if any(float(np.dot(vdir, pv)) > 0.96 for pv in prev_view_dirs):
            continue
        q = cand["q"]
        masks = []
        for h in top2:
            m, _, _ = twin.render_part_mask(q, fx_xyyaw, h.part_id, h.position, h.rotation, hi_res=False)
            if int(m.sum()) >= 25:
                masks.append(m)
        if not masks:
            continue
        vis = min(1.0, float(int(masks[0].sum())) / 250.0)
        if len(masks) >= 2:
            inter = int((masks[0] & masks[1]).sum())
            union = int((masks[0] | masks[1]).sum())
            disagree = 1.0 - float(inter) / float(max(union, 1))
        else:
            disagree = 0.0
        travel = float(np.linalg.norm(q - q_cur))
        val = 0.65 * disagree + 0.35 * vis - 0.03 * travel
        if val > best_val:
            best_val = val
            best_cand = cand
    return best_cand or cands[0]


def update_hypotheses_v3_partdet(
    twin: TwinRenderer,
    obs: dict[str, Any],
    fx_xyyaw: np.ndarray,
    goal: Any,
    prev_hyps: list[PartHypothesis] | None = None,
    *,
    fixture_observed: bool = True,
) -> tuple[list[PartHypothesis], dict[str, Any]]:
    """Score K<=5 pose-mode hypotheses against Mask R-CNN wrist mask via twin CAD renders."""
    t0 = time.perf_counter()
    raw_images = obs.get("images") or {}
    img_rgb = V._decode_image(raw_images.get("wrist"))
    proprio = obs.get("proprio") or {}
    if img_rgb is None:
        return prev_hyps or [], {"status": "no_wrist_image", "latency_s": round(time.perf_counter() - t0, 3)}
    H, W = img_rgb.shape[:2]
    cam = V._wrist_camera_from_proprio(proprio, W, H)
    if cam is None:
        return prev_hyps or [], {"status": "no_wrist_cam", "latency_s": round(time.perf_counter() - t0, 3)}

    q = np.asarray(
        proprio.get("joint_pos", K.active_embodiment.get().goal_wrist_joints()), dtype=np.float64
    )
    prefer_uv = None
    if prev_hyps:
        u0, v0, d0 = cam.project(prev_hyps[0].position[None, :])
        if float(d0[0]) > 0.05:
            prefer_uv = (float(u0[0]), float(v0[0]))

    bmask, det_cls, det_sc, det_info = detect_wrist_target_mask(img_rgb, goal, prefer_xy_cam=prefer_uv)
    if bmask is None:
        return prev_hyps or [], {"status": "no_target_det", **det_info, "latency_s": round(time.perf_counter() - t0, 3)}

    target_id = getattr(goal, "part_model", None) or det_cls
    if not prev_hyps:
        hyps = _build_pose_mode_hypotheses_from_mask(
            cam, bmask, target_id, fx_xyyaw, fixture_observed=fixture_observed
        )
    else:
        hyps = list(prev_hyps)

    if not hyps:
        return [], {"status": "no_hyps", **det_info, "latency_s": round(time.perf_counter() - t0, 3)}

    scored: list[PartHypothesis] = []
    for h in hyps:
        iou, h_ref = _score_hyp_against_mask(twin, h, cam, bmask, fx_xyyaw, q)
        # Mild physical prior: if fixture is observed, bolt is adjacent (<16 cm), and leaning silhouette matches
        dist_fix = float(np.linalg.norm(h_ref.xy - fx_xyyaw[:2]))
        if fixture_observed and h_ref.pose_class == "leaning" and dist_fix < 0.16 and iou >= 0.35:
            h_ref.score += 0.45
        scored.append(h_ref)

    scored = _normalize_weights(scored, beta=1.0)[:NBV_MAX_HYPOTHESES]
    top = scored[0]
    w_margin = float(top.weight - (scored[1].weight if len(scored) >= 2 else 0.0))
    iou_margin = float(top.wrist_iou - (scored[1].wrist_iou if len(scored) >= 2 else 0.0))
    return scored, {
        "status": "updated",
        **det_info,
        "top_id": top.part_id,
        "top_pose": top.pose_class,
        "top_iou": round(top.wrist_iou, 3),
        "top_weight": round(top.weight, 3),
        "w_margin": round(w_margin, 3),
        "iou_margin": round(iou_margin, 3),
        "n_hyps": len(scored),
        "latency_s": round(time.perf_counter() - t0, 3),
    }
