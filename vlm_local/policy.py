"""Planner-driven vision-IK policy (contract v0 `Policy`: load() + act(obs)).

Per episode: at step 0 the classical perception module estimates the scene, ONE planner call turns
(instruction + goal picture + candidates) into an ordered goal list, and from then on every /act is the unchanged
vision-IK controller (milliseconds). The original hard-coded planner is the fallback when the VLM call fails or
returns nothing executable (and is selectable as the baseline).
"""
from __future__ import annotations

import math
import os
import time
from typing import Any

import numpy as np

from .classical import vision as V
from .classical.kinematics import (
    NUM_JOINTS,
    SAFE_STEP_LIMIT,
    SAFETY_BOX_MARGIN_M,
    govern_tool0_speed,
    safety_plane_margins,
)
from .classical.scene_interface import normalize_scene
from .controller import VLMEpisodeController
from .plan import HardcodedPlanner, Plan, PlanContext, validate_and_ground

TRACKING_ERROR_LIMIT_RAD = 0.03
UNLEAN_APPROACH_TRACKING_LIMIT_RAD = 0.10
BOLT_TRANSIT_TRACKING_LIMIT_RAD = 0.12
TRANSIT_SPEED_LIMIT_M_S = 0.50
CONTACT_SPEED_LIMIT_M_S = 0.25


def speed_limit_for_phase(phase: str) -> float:
    if phase == "contact":
        return CONTACT_SPEED_LIMIT_M_S
    return TRANSIT_SPEED_LIMIT_M_S


def limit_tracking_target(q_target, q_measured, bound=TRACKING_ERROR_LIMIT_RAD):
    q_target = np.asarray(q_target, dtype=np.float64)
    q_measured = np.asarray(q_measured, dtype=np.float64)
    bound -= 1e-9
    return q_measured + np.clip(
        q_target - q_measured, -bound, bound
    )


def tracking_limited_delta(q_target, dq, q_measured, phase="transit"):
    q_target = np.asarray(q_target, dtype=np.float64)
    dq = np.asarray(dq, dtype=np.float64)
    if phase == "unlean_approach":
        bound = UNLEAN_APPROACH_TRACKING_LIMIT_RAD
    elif phase == "bolt_transit":
        bound = BOLT_TRANSIT_TRACKING_LIMIT_RAD
    else:
        bound = TRACKING_ERROR_LIMIT_RAD
    return limit_tracking_target(q_target + dq, q_measured, bound) - q_target


def workspace_guarded_delta(q_target: np.ndarray, delta: np.ndarray) -> np.ndarray:
    def inside(q: np.ndarray) -> bool:
        return min(safety_plane_margins(q).values()) >= SAFETY_BOX_MARGIN_M

    if inside(q_target + delta):
        return delta
    if not inside(q_target):
        return np.zeros_like(delta)
    lo, hi = 0.0, 1.0
    for _ in range(12):
        mid = (lo + hi) / 2
        if inside(q_target + mid * delta):
            lo = mid
        else:
            hi = mid
    return lo * delta


class VLMPolicy:
    def __init__(self, planner=None, *, fallback_to_hardcoded: bool = True, rule_first: bool = False) -> None:
        self.planner = planner or HardcodedPlanner()
        self.fallback = HardcodedPlanner()
        self.use_fallback = fallback_to_hardcoded
        self.rule_first = rule_first
        self._ep: Any = None
        self._ctrl: VLMEpisodeController | None = None
        self._last: tuple | None = None
        self.reset_stats()

    # --------------------------------------------------------------- bookkeeping
    def reset_stats(self) -> None:
        self.act_times: list[float] = []
        self.vision_calls = 0
        self.vision_errors = 0
        self.plan_info: dict[str, Any] = {}
        self.planner_calls: list[dict] = []

    def load(self) -> None:
        self._ep, self._ctrl, self._last = None, None, None

    @property
    def events(self) -> list[dict]:
        return self._ctrl.events if self._ctrl else []

    # --------------------------------------------------------------- act
    @staticmethod
    def _action(dq, grip, q_ref=None, max_speed=TRANSIT_SPEED_LIMIT_M_S, *, qvel=None, q_target=None) -> dict[str, Any]:
        delta = np.array(
            [
                max(
                    -SAFE_STEP_LIMIT,
                    min(
                        SAFE_STEP_LIMIT,
                        float(dq[i])
                        if i < len(dq) and math.isfinite(float(dq[i]))
                        else 0.0,
                    ),
                )
                for i in range(NUM_JOINTS)
            ],
            dtype=np.float64,
        )
        if q_target is not None:
            delta = workspace_guarded_delta(q_target, delta)
        if q_ref is not None:
            delta, _ = govern_tool0_speed(
                np.asarray(q_ref, dtype=np.float64), delta, max_speed=max_speed, qvel=qvel
            )
        vals = [float(value) for value in delta]
        g = float(grip) if math.isfinite(float(grip)) else 0.8
        return {"type": "joint_delta", "values": vals, "gripper": max(0.0, min(1.0, g))}

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            return self._act(obs)
        finally:
            self.act_times.append(time.perf_counter() - t0)

    def _act(self, obs: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(obs, dict):
            return self._action(np.zeros(NUM_JOINTS), 0.8)
        ep, step = obs.get("episode_id"), obs.get("step", 0)
        if self._last is not None and self._last[0] == (ep, step):
            return self._last[1]
        images = obs.get("images")
        if not isinstance(images, dict) or not images:  # warm-up request: hold
            return self._action(np.zeros(NUM_JOINTS), 1.0)
        scene = None
        if self._ctrl is None or ep != self._ep or step == 0:
            self._ep = ep
            self.reset_stats()
            scene = self._estimate(obs)
            goals = self._plan(obs, scene)
            self._ctrl = VLMEpisodeController(obs, goals)
        elif self._ctrl.want_vision or self._ctrl.scene is None:
            scene = self._estimate(obs)
        q_ref = self._ctrl.q_target.copy()
        proprio = obs.get("proprio") if isinstance(obs.get("proprio"), dict) else {}
        q_measured = np.asarray(proprio.get("joint_pos", q_ref), dtype=np.float64).reshape(-1)
        if q_measured.size != NUM_JOINTS or not np.all(np.isfinite(q_measured)):
            q_measured = q_ref.copy()
        qvel = np.asarray(proprio.get("joint_vel"), dtype=np.float64).reshape(-1)
        if qvel.size != NUM_JOINTS or not np.all(np.isfinite(qvel)):
            qvel = None
        dq, grip = self._ctrl.step(obs, scene)
        phase = self._ctrl.motion_phase
        dq = tracking_limited_delta(q_ref, dq, q_measured, phase)
        max_speed = speed_limit_for_phase(phase)
        action = self._action(dq, grip, q_measured, max_speed, qvel=qvel, q_target=q_ref)
        self._ctrl.q_target = q_ref + np.asarray(action["values"], dtype=np.float64)
        self._last = ((ep, step), action)
        return action

    def _estimate(self, obs):
        self.vision_calls += 1
        try:
            oracle_scene = obs.pop("_oracle_scene", None)
            if os.environ.get("RC_ORACLE_PERCEPTION", "0") == "1" and oracle_scene is not None:
                return normalize_scene(oracle_scene)
            return normalize_scene(V.estimate_scene(obs))
        except Exception:  # noqa: BLE001
            self.vision_errors += 1
            return None

    def _plan(self, obs, scene) -> list:
        t0 = time.perf_counter()
        imgs = {k: V._decode_image(v) for k, v in (obs.get("images") or {}).items()}
        ctx = PlanContext(obs, scene, imgs, V._decode_image(obs.get("goal")) if obs.get("goal") else None)
        plan: Plan | None = None
        rule_plan: Plan | None = None
        goals: list = []
        err = None
        try:
            recognized = False
            if self.rule_first:
                rule_plan = self.fallback.plan(ctx)
                recognized = self.fallback.recognizes(ctx.obs)
                if recognized and self.fallback.is_grounded(rule_plan, ctx):
                    plan = rule_plan
            if plan is None:
                plan = self.planner.plan(ctx)
            self.planner_calls = list(plan.calls)
            if getattr(plan, "legacy_goals", None) is not None:
                goals = list(plan.legacy_goals)
                problems: list[str] = []
            else:
                goals, problems = validate_and_ground(plan, ctx)
                if self.rule_first:
                    problems = [*plan.problems, *problems]
                    if recognized and len(goals) < len(rule_plan.steps):
                        problems.append("Qwen omitted a requested step")
                    if not plan.valid or problems:
                        goals = []
        except Exception as e:  # noqa: BLE001
            err, problems = f"{type(e).__name__}: {str(e)[:160]}", [f"planner error"]
        used_fallback = False
        if not goals and self.use_fallback and not isinstance(self.planner, HardcodedPlanner):
            fb = rule_plan if rule_plan is not None else self.fallback.plan(ctx)
            goals, used_fallback = list(fb.legacy_goals), True  # type: ignore[attr-defined]
        self.plan_info = {
            "planner": plan.source if plan is not None else getattr(self.planner, "name", "?"),
            "wall_s": round(time.perf_counter() - t0, 3),
            "steps": [(s.part, s.dest) for s in plan.steps] if plan else [],
            "analysis": plan.analysis if plan else "", "raw": (plan.raw[:600] if plan else ""),
            "problems": problems, "error": err, "used_fallback": used_fallback,
            "candidates": {k: [p.raw_kind, p.pose_hint, [round(float(x), 3) for x in p.position[:2]], round(p.confidence, 2)]
                           for k, p in ctx.ids.items()},
            "goals": [getattr(g, "goal_id", "?") for g in goals],
        }
        return goals
