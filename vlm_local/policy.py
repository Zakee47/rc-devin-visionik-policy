"""Planner-driven vision-IK policy (contract v0 `Policy`: load() + act(obs)).

Per episode: at step 0 the classical perception module estimates the scene, ONE planner call turns
(instruction + goal picture + candidates) into an ordered goal list, and from then on every /act is the unchanged
vision-IK controller (milliseconds). The original hard-coded planner is the fallback when the VLM call fails or
returns nothing executable (and is selectable as the baseline).
"""
from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from .classical import vision as V
from .classical import v13_cell as V13
from .classical.kinematics import (
    CONTROL_PERIOD_S,
    NUM_JOINTS,
    OLD,
    SAFE_STEP_LIMIT,
    SAFETY_BOX_MARGIN_M,
    UNLEAN_APPROACH_J3_MIN,
    active_embodiment,
    detect_embodiment,
    forward_kinematics,
    govern_tool0_speed,
    safety_plane_margins,
)
from .classical.planner import _with_optimization
from .classical.real_arm_safe import CONTACT_LAG_M, CONTACT_TARGET_M, PICKUP_LAG_M, PICKUP_TARGET_M, limit_contact_target
from .classical.scene_interface import normalize_scene
from .controller import VLMEpisodeController
from .plan import HardcodedPlanner, Plan, PlanContext, plan_washer_bolt, validate_and_ground, washer_bolt_relation
from .size_ground import resolve_bolt_size
from .washer_size import resolve_washer_size, retain_washer_tracks, washer_size_enabled

TRACKING_ERROR_LIMIT_RAD = 0.03
UNLEAN_APPROACH_TRACKING_LIMIT_RAD = 0.10
BOLT_TRANSIT_TRACKING_LIMIT_RAD = 0.12
TRANSIT_SPEED_LIMIT_M_S = 0.50
CONTACT_SPEED_LIMIT_M_S = 0.25
_GUARDED_JOINTS = [0, 2]
_JOINT_COMMAND_LO = np.array([V13.HOME_Q[0] - math.radians(89.5), math.radians(-159.5)])
_JOINT_COMMAND_HI = np.array([V13.HOME_Q[0] + math.radians(89.5), math.radians(-30.5)])
_UNLEAN_JOINT_COMMAND_LO = np.array([_JOINT_COMMAND_LO[0], UNLEAN_APPROACH_J3_MIN])
# Public pack servoj: 5 ms substeps, 100 ms lookahead, and kv/kp velocity feed-forward.
_SERVO_DT = 0.005
_SERVO_LOOKAHEAD = 0.10
_SERVO_RETAIN = 1.0 - _SERVO_DT / _SERVO_LOOKAHEAD
_SERVO_SUBSTEPS = np.arange(1, round(CONTROL_PERIOD_S / _SERVO_DT) + 1)[:, None]
_SERVO_WEIGHTS = _SERVO_RETAIN ** _SERVO_SUBSTEPS
_SERVO_RETAIN_AT_END = float(_SERVO_WEIGHTS[-1, 0])
_SERVO_FEEDFORWARD = np.array([237 / 2000, 232 / 2000, 105 / 2000, 13 / 500, 11 / 500, 10 / 500]) / CONTROL_PERIOD_S
_SUBSTEP_SPEED_LIMIT = 0.55  # m/s, below the pack's measured tool0 stop at 0.60
_BLOCKED_TRACKING_LAG_RAD = 0.065
LOG = logging.getLogger(__name__)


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


def joint_limit_guarded_delta(
    q_target: np.ndarray, delta: np.ndarray, servo_start: np.ndarray | None = None, *,
    phase: str = "transit",
) -> np.ndarray:
    start = q_target[_GUARDED_JOINTS]
    servo = start if servo_start is None else servo_start
    lower = _UNLEAN_JOINT_COMMAND_LO if phase == "unlean_approach" else _JOINT_COMMAND_LO

    def inside(q: np.ndarray) -> bool:
        return bool(np.all(q >= lower) and np.all(q <= _JOINT_COMMAND_HI))

    def safe(fraction: float) -> bool:
        dq = fraction * delta[_GUARDED_JOINTS]
        end = start + dq
        feedforward = _SERVO_FEEDFORWARD[_GUARDED_JOINTS] * dq
        # The lookahead is monotone within one control interval; check both endpoints.
        first = end + _SERVO_RETAIN * (servo - end) + feedforward
        last = end + _SERVO_RETAIN_AT_END * (servo - end) + feedforward
        return inside(end) and inside(first) and inside(last)

    if not inside(start) or not safe(0.0):
        return np.zeros_like(delta)
    if safe(1.0):
        return delta
    lo, hi = 0.0, 1.0
    for _ in range(12):
        mid = (lo + hi) / 2
        if safe(mid):
            lo = mid
        else:
            hi = mid
    return lo * delta


def _tool_jacobians(q_measured):
    fk = forward_kinematics(q_measured)
    offsets = np.stack((fk.tool0_pos, fk.ee_pos))[:, None] - fk.joint_pos_world
    return np.cross(fk.joint_axes_world, offsets).transpose(0, 2, 1)


def tracking_lag_guarded_delta(q_measured, target, delta, jac):
    lag = target + delta - q_measured
    release_speed = float(np.max(np.linalg.norm(jac @ lag, axis=1))) / CONTROL_PERIOD_S
    if release_speed <= _SUBSTEP_SPEED_LIMIT:
        return delta
    unwind = (_SUBSTEP_SPEED_LIMIT / release_speed - 1) * lag
    command = delta + unwind
    if np.max(np.abs(command)) <= SAFE_STEP_LIMIT:
        return command
    lower, upper = -SAFE_STEP_LIMIT - delta, SAFE_STEP_LIMIT - delta
    return delta + np.clip(unwind, lower, upper)


def substep_speed_guarded_delta(q_measured, qvel, target, servo_start, delta, *, jac=None):
    """Screen commanded flange/TCP motion and lag that can drive a blocked arm on release."""
    if jac is None:
        jac = _tool_jacobians(q_measured)
    leverage = np.sqrt(np.sum(jac ** 2, axis=1))
    velocity = np.zeros(NUM_JOINTS) if qvel is None else np.asarray(qvel)
    projected_q = q_measured + _SERVO_DT * _SERVO_SUBSTEPS * velocity
    actuator_base = target + _SERVO_WEIGHTS * (servo_start - target)
    actuator_factor = 1.0 - _SERVO_WEIGHTS + _SERVO_FEEDFORWARD
    speed_factor = _SERVO_WEIGHTS / (_SERVO_RETAIN * _SERVO_LOOKAHEAD)
    advance = actuator_base - projected_q
    next_velocity = (target - servo_start) * speed_factor
    blocked = np.max(np.abs(target - q_measured)) >= _BLOCKED_TRACKING_LAG_RAD

    def peak(dq):
        command = (next_velocity + speed_factor * dq) @ jac.transpose(0, 2, 1)
        speed = float(np.sqrt(np.max(np.sum(command ** 2, axis=-1))))
        if blocked:
            # Blocked joints need not release together or cancel one another.
            tracking = (np.abs(advance + actuator_factor * dq) @ leverage.T) / _SERVO_LOOKAHEAD
            speed = max(speed, float(np.max(tracking)))
        return speed

    full = peak(delta)
    if full <= _SUBSTEP_SPEED_LIMIT:
        return delta
    start = np.zeros_like(delta)
    if peak(start) > _SUBSTEP_SPEED_LIMIT:
        # Holding an accumulated lead still commands the arm into the contact.
        # Move the driver target back toward measured position instead.
        start = np.clip(q_measured - target, -SAFE_STEP_LIMIT, SAFE_STEP_LIMIT)
        if peak(start) > _SUBSTEP_SPEED_LIMIT:
            choices = (np.zeros_like(delta), start, delta)
            return min(choices, key=peak)
    lo, hi = 0.0, 1.0
    for _ in range(12):
        mid = (lo + hi) / 2
        if peak(start + mid * (delta - start)) <= _SUBSTEP_SPEED_LIMIT:
            lo = mid
        else:
            hi = mid
    return start + lo * (delta - start)


class VLMPolicy:
    def __init__(self, planner=None, *, fallback_to_hardcoded: bool = True, rule_first: bool = False) -> None:
        self.planner = planner or HardcodedPlanner()
        self.fallback = HardcodedPlanner()
        self.use_fallback = fallback_to_hardcoded
        self.rule_first = rule_first
        self._ep: Any = None
        self._embodiment = OLD
        self._ctrl: VLMEpisodeController | None = None
        self._last: tuple | None = None
        self._joint_servo: np.ndarray | None = None
        self._stereo_cache: dict = {}
        self._part_identity = None
        self.reset_stats()

    # --------------------------------------------------------------- bookkeeping
    def reset_stats(self) -> None:
        self.act_times: list[float] = []
        self.vision_calls = 0
        self.vision_errors = 0
        self.part_det_model_calls = 0
        self.plan_info: dict[str, Any] = {}
        self.planner_calls: list[dict] = []
        self.substep_speed_guard_activations = 0

    def load(self) -> None:
        self._ep, self._ctrl, self._last = None, None, None
        self._embodiment = OLD
        self._joint_servo = None
        self._stereo_cache.clear()
        self._part_identity = None
        if os.environ.get("RC_PART_ID_V2") != "1":
            return
        weights = Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights") / "part_id_v2"
        try:
            import torch

            from .classical.part_identity_v2 import PartIdentityV2

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._part_identity = PartIdentityV2(weights, device=device, pose_mode="classical")
        except Exception as exc:  # noqa: BLE001
            LOG.warning("RC_PART_ID_V2 disabled: could not load %s (%s); using classical vision", weights, exc)

    @property
    def events(self) -> list[dict]:
        return self._ctrl.events if self._ctrl else []

    # --------------------------------------------------------------- act
    @staticmethod
    def _action(
        dq, grip, q_ref=None, max_speed=TRANSIT_SPEED_LIMIT_M_S, *, qvel=None, q_target=None,
        joint_servo=None, phase="transit", speed_guard_count=None, with_optimization=None,
    ) -> dict[str, Any]:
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
        if q_target is not None:
            if q_ref is not None and os.environ.get("RC_SUBSTEP_SPEED_GUARD", "1") == "1":
                servo = q_target if joint_servo is None else joint_servo
                def guard():
                    jac = _tool_jacobians(q_ref)
                    screened = substep_speed_guarded_delta(q_ref, qvel, q_target, servo, delta, jac=jac)
                    return tracking_lag_guarded_delta(q_ref, q_target, screened, jac)

                limited = (guard() if with_optimization is None else
                           with_optimization("RC_SUBSTEP_SPEED_GUARD", guard, delta))
                if speed_guard_count is not None and limited is not delta:
                    speed_guard_count()
                if limited is not delta:
                    delta = workspace_guarded_delta(q_target, limited)
            servo_joints = joint_servo[_GUARDED_JOINTS] if joint_servo is not None else None
            delta = joint_limit_guarded_delta(q_target, delta, servo_joints, phase=phase)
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
        new_episode = self._ctrl is None or ep != self._ep or step == 0
        if new_episode or (isinstance(step, int) and step > 0 and step % 50 == 0):
            proprio = obs.get("proprio")
            match, errors = _with_optimization(
                self, "embodiment detection",
                lambda: detect_embodiment(proprio if isinstance(proprio, dict) else {}),
                (None, None),
            )
            if new_episode:
                self._embodiment = match if match is not None else OLD
                if match is None:
                    LOG.warning("Embodiment undetermined at episode %s step %s; using old (residuals old/new: %s)",
                                ep, step, errors)
                else:
                    LOG.info("Episode %s embodiment: %s (residuals old/new: %s)", ep, match.name, errors)
            elif match is not self._embodiment:
                LOG.warning("Embodiment mismatch at episode %s step %s; keeping %s (residuals old/new: %s)",
                            ep, step, self._embodiment.name, errors)
        token = active_embodiment.set(self._embodiment)
        try:
            return self._act_episode(obs, ep, step, new_episode)
        finally:
            active_embodiment.reset(token)

    def _act_episode(self, obs, ep, step, new_episode):
        scene = None
        if new_episode:
            self._ep = ep
            self.reset_stats()
            self._stereo_cache.clear()
            self._washer_tracks = []
            scene = self._estimate(obs, for_planner=True)
            goals = self._plan(obs, scene)
            self._ctrl = VLMEpisodeController(obs, goals)
            self._joint_servo = None
        elif self._ctrl.want_vision or self._ctrl.scene is None:
            scene = self._estimate(obs, for_planner=False)
        q_ref = self._ctrl.q_target.copy()
        proprio = obs.get("proprio") if isinstance(obs.get("proprio"), dict) else {}
        q_measured = np.asarray(proprio.get("joint_pos", q_ref), dtype=np.float64).reshape(-1)
        if q_measured.size != NUM_JOINTS or not np.all(np.isfinite(q_measured)):
            q_measured = q_ref.copy()
        qvel = np.asarray(proprio.get("joint_vel"), dtype=np.float64).reshape(-1)
        if qvel.size != NUM_JOINTS or not np.all(np.isfinite(qvel)):
            qvel = None
        if self._joint_servo is None:
            self._joint_servo = q_ref.copy()
        dq, grip = self._ctrl.step(obs, scene)
        phase = self._ctrl.motion_phase
        dq = tracking_limited_delta(q_ref, dq, q_measured, phase)
        max_speed = speed_limit_for_phase(phase)
        safety = getattr(self._ctrl, "real_arm_safety", None)
        if safety is not None:
            max_speed = min(max_speed, 0.40)
            if safety.seating or safety.pickup_contact:
                limited, backed_off = limit_contact_target(
                    q_ref, q_ref + dq, q_measured,
                    target_error=PICKUP_TARGET_M if safety.pickup_contact else CONTACT_TARGET_M,
                    backoff_error=PICKUP_LAG_M if safety.pickup_contact else CONTACT_LAG_M,
                )
                if backed_off:
                    if safety.pickup_contact:
                        self._ctrl._log("real_arm_pickup_backoff")
                    else:
                        safety.backoffs += 1
                        self._ctrl._log("real_arm_contact_backoff")
                dq = limited - q_ref
        action = self._action(dq, grip, q_measured, max_speed, qvel=qvel, q_target=q_ref,
                              joint_servo=self._joint_servo, phase=phase, speed_guard_count=self._speed_guard_scaled,
                              with_optimization=getattr(self._ctrl, "_with_optimization", None))
        self._ctrl.q_target = q_ref + np.asarray(action["values"], dtype=np.float64)
        joint_target = self._ctrl.q_target
        self._joint_servo = joint_target + _SERVO_RETAIN_AT_END * (self._joint_servo - joint_target)
        self._last = ((ep, step), action)
        return action

    def _speed_guard_scaled(self) -> None:
        self.substep_speed_guard_activations += 1

    def _estimate(self, obs, *, for_planner: bool = True):
        self.vision_calls += 1
        try:
            oracle_scene = obs.pop("_oracle_scene", None)
            if os.environ.get("RC_ORACLE_PERCEPTION", "0") == "1" and oracle_scene is not None:
                return normalize_scene(oracle_scene)
            if self._part_identity is not None:
                return normalize_scene(self._part_identity.estimate_scene(obs))
            kw: dict[str, Any] = {}
            if V.stereo_fix_enabled():
                kw["stereo_anchor_cache"] = self._stereo_cache
            if not for_planner:
                kw["use_part_det"] = False
            raw_scene = V.estimate_scene(obs, **kw)
            if isinstance(raw_scene, dict) and isinstance(raw_scene.get("part_det_stats"), dict):
                self.part_det_model_calls = int(raw_scene["part_det_stats"].get("model_calls", 0))
            scene = normalize_scene(raw_scene)
            instruction = str(obs.get("instruction") or "")
            if washer_size_enabled(instruction) or washer_bolt_relation(instruction) is not None:
                if for_planner:
                    self._washer_tracks = [p for p in scene.parts if "washer_table_od_m" in p.extra]
                else:
                    retain_washer_tracks(self._washer_tracks, scene.parts)
            return scene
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
            plan = plan_washer_bolt(ctx)
            if plan is None and self.rule_first:
                rule_plan = resolve_bolt_size(resolve_washer_size(self.fallback.plan(ctx), ctx), ctx)
                recognized = self.fallback.recognizes(ctx.obs)
                if recognized and self.fallback.is_grounded(rule_plan, ctx):
                    plan = rule_plan
            if plan is None:
                plan = resolve_bolt_size(resolve_washer_size(self.planner.plan(ctx), ctx), ctx)
            self.planner_calls = list(plan.calls)
            if getattr(plan, "legacy_goals", None) is not None:
                goals = list(plan.legacy_goals)
                problems: list[str] = []
            else:
                goals, problems = validate_and_ground(plan, ctx)
                if plan.source == "washer-bolt":
                    problems = [*plan.problems, *problems]
                elif self.rule_first:
                    problems = [*plan.problems, *problems]
                    if recognized and len(goals) < len(rule_plan.steps):
                        problems.append("Qwen omitted a requested step")
                    if not plan.valid or problems:
                        goals = []
        except Exception as e:  # noqa: BLE001
            err, problems = f"{type(e).__name__}: {str(e)[:160]}", [f"planner error"]
        used_fallback = False
        if (not goals and (plan is None or plan.source != "washer-bolt") and self.use_fallback
                and not isinstance(self.planner, HardcodedPlanner)):
            fb = rule_plan if rule_plan is not None else resolve_bolt_size(
                resolve_washer_size(self.fallback.plan(ctx), ctx), ctx
            )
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
