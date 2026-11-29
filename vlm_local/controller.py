"""Vision-IK motion library driven by a planner-supplied goal list (+ a new relative/stacking placement skill).

`VLMEpisodeController` subclasses the vision-IK `EpisodeController` and changes only:
  * where the goals come from (planner instead of `parse_task_goals`),
  * how a goal's target part is selected in the perception output (nearest to the planner's chosen part, not the
    instruction-keyword roles),
  * the dispatch: tray / hole / pocket goals use the original skills; nut->tray, washer->hole mouth and relative
    placement (`on` / `next_to`) use `_execute_place_goal`, a generic pick-carry-drop skill built from the same
    primitives (hover/refine/descend, grasp verification by gripper reading, Cartesian carry).
"""
from __future__ import annotations

import math
import os
from typing import Any, Iterator

import numpy as np

from .classical.carry import cartesian_path
from .classical.kinematics import active_embodiment, down_mat, fk_pose, nearest_pi_yaw
from .classical.planner import EpisodeController, StepCommand
from .classical.scene_interface import (FASTENER_GEOM, SEAT_LOCAL_GEOM, TRAY_FLOOR_Z, PartEstimate, is_part_in_seat,
                                        matches_seat_size, select_target_part)
from .classical.vision import _decode_image, _wrist_camera_from_proprio
from .classical.washer_seat import MAX_SEAT_CORRECTION_M, wrist_circle_center
from .fixture_q import FLAG as FIXTURE_Q_FLAG, bolt_seating_release, fixture_q_enabled
from .plan import PlannedGoal, WasherBoltGoal, WasherBoltOp
from .skills_v2 import PlacementV2Mixin

TRACK_RADIUS = 0.10          # a tracked part may have moved this far between detections
# top surface heights (m) a relative destination offers
TABLE_Z = 0.0
FIX_TARGET_GATE = os.environ.get("RC_FIX_TARGET_GATE", "0") == "1"
MAX_TRIANGULATION_RESIDUAL_M = 0.012
MAX_PER_VIEW_DISAGREEMENT_M = 0.050


def target_gate_rejection(
    candidate: PartEstimate,
    *,
    track_xy: np.ndarray | None = None,
    competitor_positions: list[np.ndarray] | None = None,
) -> str | None:
    if candidate.confidence < 0.5:
        return "low_confidence"
    residual = candidate.extra.get("triangulation_residual_m")
    if residual is not None and float(residual) > MAX_TRIANGULATION_RESIDUAL_M:
        return "triangulation_residual"
    disagreement = candidate.extra.get("per_view_disagreement_m")
    if disagreement is not None and float(disagreement) > MAX_PER_VIEW_DISAGREEMENT_M:
        return "view_disagreement"
    if track_xy is not None and competitor_positions:
        candidate_distance = float(np.linalg.norm(candidate.position[:2] - track_xy[:2]))
        other_distance = min(
            float(np.linalg.norm(np.asarray(position, float)[:2] - track_xy[:2]))
            for position in competitor_positions
        )
        if candidate_distance > 0.005 and other_distance + 0.005 < candidate_distance:
            return "closer_competitor_to_track"
    return None


class VLMEpisodeController(PlacementV2Mixin, EpisodeController):
    def __init__(self, first_obs: dict[str, Any], goals: list) -> None:
        super().__init__(first_obs)
        self.goals = list(goals)
        self.events: list[dict] = []
        self.finisher_results: list = []
        self._target_gate_rejections = 0

    def _log(self, kind: str, **kw: Any) -> None:
        self.events.append({"step": self.step_idx, "event": kind, **kw})

    # ------------------------------------------------------------------ target selection
    def _select(self, goal, *, min_confidence: float = 0.25, ignore_seated: bool = True) -> PartEstimate | None:
        if self.scene is None:
            return None
        if not isinstance(goal, PlannedGoal) or goal.target_xy is None:
            return super()._select(goal, min_confidence=min_confidence, ignore_seated=ignore_seated)
        # Track the planner's chosen part. Model labels from perception are reliable for bolts (and for the goal's own
        # part after it has been unleaned/tipped, which moves it by tens of cm), so prefer same-model candidates at any
        # distance; otherwise the nearest same-kind detection within TRACK_RADIUS.
        best = None
        for floor in (min_confidence, 0.15):  # same relaxation as the original selector
            pool = [p for p in self.scene.parts if p.kind == goal.part_kind and p.confidence >= floor
                    and matches_seat_size(p.raw_kind, goal.seat_id)
                    and not (ignore_seated and goal.seat_id and is_part_in_seat(p, goal.seat_id, self.scene))]
            same = [p for p in pool if p.raw_kind == goal.part_model]
            if goal.selector == "washer-size":
                pool, radius = same, 0.025
            elif goal.part_kind == "bolt" and same:
                pool, radius = same, 0.5
            else:
                radius = TRACK_RADIUS
            best_d = radius
            for p in pool:
                d = float(np.linalg.norm(p.position[:2] - goal.target_xy))
                if d < best_d:
                    best, best_d = p, d
            if best is not None:
                break
        if best is not None:
            if FIX_TARGET_GATE:
                previous = self.tracker.filtered_part()
                track_xy = previous.position[:2] if previous is not None else goal.target_xy
                competitors = [p.position[:2] for p in self.scene.parts if p is not best]
                reason = target_gate_rejection(best, track_xy=track_xy, competitor_positions=competitors)
                if reason is not None:
                    self._target_gate_rejections += 1
                    self._log(
                        "target_rejected",
                        reason=reason,
                        confidence=round(float(best.confidence), 3),
                        residual_m=best.extra.get("triangulation_residual_m"),
                        view_disagreement_m=best.extra.get("per_view_disagreement_m"),
                        retries=self._target_gate_rejections,
                    )
                    return None
            if best.confidence >= 0.4:
                goal.target_xy = best.position[:2].copy()  # follow the part if it was nudged
        return best

    # ------------------------------------------------------------------ grasp for any part kind
    def _grasp_fn(self, goal):
        if goal.part_kind == "nut":
            return self._compute_flat_nut_grasp
        if isinstance(goal, WasherBoltGoal):
            return lambda p, s, fy, ry: self._compute_tray_grasp(goal, p, s, fy, ry, sized_washer=True)
        return lambda p, s, fy, ry: self._compute_tray_grasp(goal, p, s, fy, ry)

    def _surface_z(self, goal, seats) -> float:
        """Height of the top surface the carried part will rest on at the destination."""
        relation = getattr(goal, "relation", None)
        if relation == "on" and goal.ref_part_kind == "bolt":
            geom = FASTENER_GEOM.get(goal.ref_model or "bolt_m30x100", FASTENER_GEOM["bolt_m30x100"])
            return geom["head_height"]  # washer resting on the head of a bolt standing on its head
        if goal.seat_id in SEAT_LOCAL_GEOM:
            g = SEAT_LOCAL_GEOM[goal.seat_id]
            return float(g["floor_z"] if g["kind"] == "tray" else g["top_z"])
        if relation == "on":
            return 0.03
        return TABLE_Z

    def _dest_xy(self, goal, seats) -> np.ndarray:
        if goal.seat_id in seats:
            return np.asarray(seats[goal.seat_id], float)[:2]
        ref_xy = goal.ref_part_xy
        if goal.ref_part_xy is not None and self.scene is not None:  # refresh from the latest detection
            best = min((p for p in self.scene.parts if p.kind == goal.ref_part_kind),
                       key=lambda p: float(np.linalg.norm(p.position[:2] - goal.ref_part_xy)), default=None)
            if best is not None and float(np.linalg.norm(best.position[:2] - goal.ref_part_xy)) < 0.06:
                ref_xy = best.position[:2]
        if ref_xy is None and goal.ref_seat in seats:
            ref_xy = np.asarray(seats[goal.ref_seat], float)[:2]
        if ref_xy is None:
            ref_xy = np.asarray(seats["tray"], float)[:2]
        if goal.relation == "on":
            return np.asarray(ref_xy, float)
        return self._free_spot_near(np.asarray(ref_xy, float), goal)

    def _free_spot_near(self, ref_xy: np.ndarray, goal) -> np.ndarray:
        """A table spot ~9 cm from ref, away from every other detected part and the fixture, inside the easy-reach box."""
        others = [p.position[:2] for p in (self.scene.parts if self.scene else [])
                  if float(np.linalg.norm(p.position[:2] - ref_xy)) > 0.02 and float(np.linalg.norm(p.position[:2] - (goal.target_xy if goal.target_xy is not None else ref_xy))) > 0.02]
        best, best_s = ref_xy + np.array([0.0, -0.09]), -1e9
        embodiment = active_embodiment.get()
        for ang in np.linspace(0, 2 * math.pi, 16, endpoint=False):
            for r in (0.09, 0.11):
                c = ref_xy + r * np.array([math.cos(ang), math.sin(ang)])
                if (
                    not (embodiment.spawn_x[0] <= c[0] <= embodiment.spawn_x[1]
                         and embodiment.spawn_y[0] <= c[1] <= embodiment.spawn_y[1])
                    or math.hypot(*c) > embodiment.spawn_reach
                ):
                    continue
                d_fix = self.scene.fixture_distance(c) if self.scene is not None else 0.2
                d_oth = min((float(np.linalg.norm(c - o)) for o in others), default=1.0)
                s = min(d_fix - 0.05, d_oth - 0.06, 0.1) - 0.2 * abs(r - 0.09)
                if s > best_s:
                    best, best_s = c, s
        return best

    def _washer_bolt_destination(self, goal: WasherBoltGoal, seats, previous=None) -> tuple[np.ndarray, float] | None:
        if goal.operation == WasherBoltOp.WASHER_OVER_BORE:
            if goal.seat_id not in seats:
                return None
            seat = np.asarray(seats[goal.seat_id], dtype=float)
            return seat[:2], float(seat[2])
        if self.scene is None or goal.ref_part_xy is None:
            return previous
        ref = min((p for p in self.scene.parts if p.kind == "bolt" and p.raw_kind == goal.ref_model
                   and p.confidence >= .25),
                  key=lambda p: np.linalg.norm(p.position[:2] - goal.ref_part_xy), default=None)
        if ref is None or np.linalg.norm(ref.position[:2] - goal.ref_part_xy) > .025:
            return previous
        if ref.pose_hint != "standing" or abs(ref.axis[2]) < .97:
            return None
        axis_to_tip = ref.axis if ref.axis[2] > 0 else -ref.axis
        tip = ref.position - FASTENER_GEOM[ref.raw_kind]["tip_x"] * axis_to_tip
        return tip[:2], float(tip[2])

    def _settle_washer_pose(self, grip: float) -> Iterator[StepCommand]:
        target, _ = fk_pose(self.q_target)
        for _ in range(8):
            if (np.linalg.norm(self.proprio["ee_pos"] - target) <= .0006
                    and np.max(np.abs(self.proprio["joint_vel"])) <= .025):
                break
            yield self._emit_hold(grip, want_vision=False)

    def _align_washer_seat(self, goal: WasherBoltGoal, xy: np.ndarray, tip_z: float,
                           close: float) -> Iterator[StepCommand]:
        yield self._emit_hold(close, want_vision=True)
        image = _decode_image((self.obs.get("images") or {}).get("wrist"))
        if image is None:
            return xy
        camera = _wrist_camera_from_proprio(self.obs.get("proprio"), image.shape[1], image.shape[0])
        if camera is None:
            return xy
        radius = .44 * FASTENER_GEOM[goal.ref_model]["diameter"]
        tip = wrist_circle_center(image, camera, np.array([*xy, tip_z]), radius)
        if tip is None:
            return xy
        delta = tip - xy
        if not .0015 < np.linalg.norm(delta) <= MAX_SEAT_CORRECTION_M:
            return xy
        self._log("washer_seat_aligned", offset_mm=(delta * 1000).round(2).tolist())
        return tip

    # ------------------------------------------------------------------ generic pick -> carry -> drop skill
    def _execute_place_goal(self, goal) -> Iterator[StepCommand]:
        gripper = active_embodiment.get().gripper
        min_grip = self._min_grip_for_part(goal.part_model)
        relation_washer = isinstance(goal, WasherBoltGoal)
        thread_over_bolt = relation_washer and goal.operation == WasherBoltOp.WASHER_ON_BOLT
        legacy_m33_grasp = (
            relation_washer and goal.operation == WasherBoltOp.WASHER_OVER_BORE
            and goal.part_model == "washer_m33" and goal.seat_id == "bore_m30"
            and os.environ.get("RC_H07_INSERT", "1") == "1"
        )
        tip = self._washer_bolt_destination(goal, {}) if thread_over_bolt else None
        for attempt in range(4):
            self.tracker.reset_part()
            if attempt > 0:
                yield from self._move_to_vantage(grip=0.75)
            yield from self._observe_target(goal, grip=0.75, min_samples=1, max_wait=3)
            if self.tracker.filtered_part() is None:
                yield from self._move_to_vantage(grip=0.75)
                yield from self._observe_target(goal, grip=0.75, min_samples=1, max_wait=4)
            part = self.tracker.filtered_part()
            if part is None:
                self._log("place_no_part", goal=goal.goal_id)
                return
            if goal.part_kind == "nut" and part.pose_hint == "on_edge":
                yield from self._tip_edge_nut(part)
                self.tracker.reset_part()
                yield from self._observe_target(goal, grip=0.75, min_samples=1, max_wait=4)
                part = self.tracker.filtered_part()
                if part is None:
                    continue
            yield from self._hover_and_descend_with_nudge_watch(goal, self._grasp_fn(goal), attempt=attempt)
            meta = self._last_grasp_meta
            if meta.get("target_rejected"):
                continue
            mode = meta.get("mode", "flat")
            grasp = meta.get("washer_grasp") if relation_washer else None
            if relation_washer and grasp is None and not legacy_m33_grasp:
                return
            close = grasp.close if grasp is not None else 0.0
            if grasp is not None:
                min_grip = grasp.min_hold
            if thread_over_bolt:
                tip = self._washer_bolt_destination(goal, {}, tip)
                yield from self._settle_washer_pose(0.82)
            yield from self._grip_hold(close, steps=16 if goal.part_kind == "washer" else 14, early_stop=True)
            cur_p, cur_r = fk_pose(self.q_target)
            lift_z = 0.28 if goal.part_kind != "bolt" else 0.295
            yield from self._move_cartesian(np.array([cur_p[0], cur_p[1], lift_z]), cur_r, close, pos_speed=0.026, settle=1)
            g_now = self.proprio["gripper"]
            if g_now < min_grip or g_now > 0.78:
                self._log("place_grasp_failed", gripper=round(float(g_now), 3), attempt=attempt)
                yield from self._grip_hold(0.75, steps=8, early_stop=True, want_vision=True)
                continue
            # fresh look from the lifted pose (destination part may have moved), then carry
            yield self._emit_hold(close, want_vision=True)
            seats, fyaw, fixture_xy = self._get_filtered_fixture()
            if relation_washer:
                destination = self._washer_bolt_destination(goal, seats, tip)
                if destination is None:
                    yield from self._grip_hold(0.82, steps=10, early_stop=True)
                    return
                dxy, surf = destination
            else:
                dxy = self._dest_xy(goal, seats)
                surf = self._surface_z(goal, seats)
            cur_yaw = self._cur_ee_yaw()
            place_yaw = nearest_pi_yaw(fyaw + math.pi / 2.0, cur_yaw) if (goal.part_kind == "bolt" and mode == "lying") else cur_yaw
            rot = down_mat(place_yaw)

            def held_pose():
                part, grasp_rot = meta["part"], meta["grasp_rot"]
                return grasp_rot.T @ (part.position - meta["grasp_ee_pos"]), grasp_rot.T @ part.axis

            safe_z = self._carry_height(
                lift_z, goal.part_model, goal.seat_id, mode, fixture_xy, fyaw,
                lambda: cartesian_path(fk_pose(self.q_target), (np.array([*dxy, lift_z]), rot)),
                held_pose,
            )
            if safe_z > lift_z:
                cur_p, cur_r = fk_pose(self.q_target)
                yield from self._move_cartesian(np.array([cur_p[0], cur_p[1], safe_z]), cur_r, 0.0,
                                                pos_speed=0.026, settle=1)
                lift_z = safe_z
            yield from self._move_cartesian(np.array([dxy[0], dxy[1], lift_z]), rot, close, pos_speed=0.028, rot_speed=0.18, settle=2)
            if self.proprio["gripper"] < min_grip:
                yield from self._grip_hold(0.75, steps=8, early_stop=True, want_vision=True)
                continue
            # lowest allowed palm z: part bottom ~ surface + clearance
            if grasp is not None:
                drop_z = surf + grasp.reach + grasp.clearance + .001
            elif goal.part_kind == "washer":
                drop_z = surf + 0.006 + gripper.pad_tip_washer + (0.004 if getattr(goal, "relation", None) == "on" else 0.0)
            elif goal.part_kind == "nut":
                drop_z = surf + 0.0145 + 0.010 + gripper.pad_tip_nut_flat
            elif mode == "standing":
                drop_z = surf + 0.036 + gripper.pad_tip_bolt_m30
            elif mode == "leaning":
                drop_z = surf + 0.032 + gripper.pad_tip_bolt_m30
            else:
                drop_z = surf + 0.018 + gripper.pad_tip_bolt_m30
            if thread_over_bolt and os.environ.get("RC_WASHER_SEAT_ALIGN", "1") == "1" and lift_z - drop_z > .055:
                look_z = drop_z + .055
                yield from self._move_cartesian(np.array([*dxy, look_z]), rot, close,
                                                pos_speed=.018, max_step=.040, settle=2)
                dxy = yield from self._align_washer_seat(goal, dxy, surf, close)
            yield from self._move_cartesian(np.array([dxy[0], dxy[1], drop_z]), rot, close, pos_speed=0.018, max_step=0.040, settle=2)
            if thread_over_bolt:
                yield from self._settle_washer_pose(close)
            g_rel = 0.82 if goal.part_kind in ("washer", "nut") else 0.72
            yield from self._grip_hold(g_rel, steps=10, early_stop=True)
            yield from self._move_cartesian(np.array([dxy[0], dxy[1], lift_z]), rot, g_rel, pos_speed=0.028, settle=1)
            self._log("placed", goal=goal.goal_id, dest_xy=[round(float(dxy[0]), 3), round(float(dxy[1]), 3)], surf=surf)
            for i in range(10):
                yield self._emit_hold(g_rel, want_vision=(i == 8))
            return True

    # ------------------------------------------------------------------ dispatch
    @staticmethod
    def _execution_order(goals: list) -> list:
        """Skill-library prior: with a bolt->hole and a nut->pocket goal and no stacking relation, insert the bolt first
        (the nut sitting in its pocket gets knocked by the insertion approach otherwise; the baseline always does this)."""
        if any(getattr(g, "relation", None) for g in goals):
            return goals
        def rank(g):
            kind = SEAT_LOCAL_GEOM.get(getattr(g, "seat_id", ""), {}).get("kind")
            return 0 if (kind == "hole_vertical" and g.part_kind == "bolt") else (2 if kind == "hex_pocket" else 1)
        seats = [getattr(g, "seat_id", "") for g in goals]
        if len(set(seats)) < len(seats):  # two goals over one seat (washer then bolt) are order-sensitive: keep as planned
            return goals
        return sorted(goals, key=rank)

    def _contact_descend_bolt(self, s_pre, s_ins, rot_insert, *, spiral=True) -> Iterator[StepCommand]:
        yield from super()._contact_descend_bolt(s_pre, s_ins, rot_insert, spiral=spiral)
        if fixture_q_enabled(self.obs, self.goals):
            release = self._with_optimization(
                FIXTURE_Q_FLAG, lambda: bolt_seating_release(self.proprio["gripper"]), (),
            )
            for grip in release:
                yield self._emit_hold(grip)

    def _run_episode(self) -> Iterator[StepCommand]:
        self.goals = self._execution_order(self.goals)
        for goal in self.goals:
            seat = SEAT_LOCAL_GEOM.get(getattr(goal, "seat_id", ""), {})
            kind = seat.get("kind")
            rel = getattr(goal, "relation", None)
            if isinstance(goal, WasherBoltGoal) and goal.part_kind == "washer":
                if not (yield from self._execute_place_goal(goal)):
                    break
            elif rel:
                yield from self._execute_place_goal(goal)
            elif kind == "tray" and goal.part_kind in ("bolt", "washer"):
                yield from self._execute_tray_goal(goal)
            elif kind == "tray":
                yield from self._execute_place_goal(goal)          # nut -> tray
            elif kind == "hole_vertical" and goal.part_kind == "bolt":
                yield from self._execute_bolt_hole_goal(goal)
            elif kind == "hole_vertical":
                yield from self._execute_place_goal(goal)          # washer over a hole mouth
            elif kind == "hex_pocket" and goal.part_kind == "nut":
                yield from self._execute_nut_pocket_goal(goal)
            else:
                yield from self._execute_place_goal(goal)
            self._log("goal_done", goal=getattr(goal, "goal_id", "?"))
        while True:
            yield self._emit_hold(0.80, want_vision=False)
