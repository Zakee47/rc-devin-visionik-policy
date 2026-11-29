"""Planner interface: a planner turns (instruction, goal picture, detected scene) into an ordered goal list.

The motion code (vision-IK skills in `classical/planner.py`) is unchanged; a planner only decides

  * which detected part to move (`part_id`, one of the P1..Pn ids shown to it),
  * where it goes: a fixture seat (`tray`, `bore_*`, `hex_*`) or a RELATIVE destination
    (`on:<part id>` = stack on that part, `next_to:<part id|seat>` = free table spot beside it),
  * in which order.

Compatible with exports/benchmarks/llm-oneshot: there a planner call answers one primitive (pick|place) with
pixel targets; here one call answers the whole ordered list with candidate ids and (optionally) 2D points.
`Plan.to_primitives()` yields the same pick/place primitive sequence if a caller wants the llm-oneshot shape.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

import numpy as np

from .classical.scene_interface import (FASTENER_GEOM, SEAT_LOCAL_GEOM, GoalSpec, PartEstimate, SceneEstimate, matches_seat_size,
                                        parse_task_goals, select_target_part)
from .classical.washer_grasp import WASHER_GEOMETRY

SEAT_IDS = tuple(SEAT_LOCAL_GEOM)  # tray, bore_m24, bore_m16, bore_m30, hex_m30, hex_m36, hex_m24
KIND_OF = {"bolt": "bolt", "nut": "nut", "washer": "washer"}


@dataclass
class Step:
    """One requested placement, as a planner states it (ids refer to the PlanContext candidate table)."""
    part: str                      # "P2"
    dest: str                      # "tray" | "bore_m16" | "hex_m30" | "on:P3" | "next_to:P3" | "next_to:bore_m24"
    pt_left: list[float] | None = None   # optional 2D point of the part in the LEFT image (px)
    pt_right: list[float] | None = None
    note: str = ""


class WasherBoltOp(Enum):
    WASHER_ON_BOLT = "washer_on_bolt"
    WASHER_OVER_BORE = "washer_over_bore"
    BOLT_THROUGH_WASHER = "bolt_through_washer"


@dataclass
class WasherBoltStep(Step):
    operation: WasherBoltOp = WasherBoltOp.WASHER_ON_BOLT
    washer_model: str = ""


@dataclass
class Plan:
    steps: list[Step]
    source: str = "?"
    analysis: str = ""
    raw: str = ""
    valid: bool = True
    problems: list[str] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)   # per-call stats: latency_s, tokens_in/out, model, kind

    def to_primitives(self) -> list[dict]:
        out = []
        for s in self.steps:
            out += [{"primitive": "pick", "target": s.part, "left": {"center": s.pt_left}, "right": {"center": s.pt_right}},
                    {"primitive": "place", "target": s.dest}]
        return out


@dataclass
class PlannedGoal:
    """Duck-types `GoalSpec` (goal_id, part_kind, part_model, seat_id, selector, colour_hint) and adds grounding."""
    goal_id: str
    part_kind: str
    part_model: str
    seat_id: str                       # "" for relative destinations
    selector: str = "vlm"
    colour_hint: str | None = None
    target_xy: np.ndarray | None = None  # world xy of the chosen part (updated while it is tracked)
    relation: str | None = None          # None | "on" | "next_to"
    ref_part_xy: np.ndarray | None = None
    ref_part_kind: str | None = None
    ref_seat: str | None = None
    ref_model: str | None = None


@dataclass
class WasherBoltGoal(PlannedGoal):
    operation: WasherBoltOp = WasherBoltOp.WASHER_ON_BOLT
    washer_model: str = ""


class PlanContext:
    """Everything a planner may look at. Built only from the /act envelope + the perception module's output."""

    def __init__(self, obs: dict, scene: SceneEstimate, images: dict[str, np.ndarray], goal_img: np.ndarray | None):
        self.obs = obs
        self.instruction = str(obs.get("instruction") or "")
        self.scene = scene
        self.images = images
        self.goal_img = goal_img
        self.cameras = scene.raw.get("cameras", {}) if scene is not None else {}
        # candidate parts in a stable order (left-to-right is not needed: ids are just labels)
        self.parts: list[PartEstimate] = sorted(scene.parts, key=lambda p: (-p.confidence)) if scene else []
        self.ids = {f"P{i + 1}": p for i, p in enumerate(self.parts)}

    def part_by_id(self, pid: str) -> PartEstimate | None:
        return self.ids.get(str(pid).strip().upper())


class Planner(Protocol):
    name: str

    def plan(self, ctx: PlanContext) -> Plan: ...


class HardcodedPlanner:
    """Baseline: the original keyword rules (`parse_task_goals`) + vision's instruction-driven role assignment."""
    name = "hardcoded"

    @staticmethod
    def recognizes(obs: dict) -> bool:
        instruction = str(obs.get("instruction") or "").strip().lower().rstrip(".")
        task_id = obs.get("task_id")
        if task_id == "bolt_to_tray":
            return re.fullmatch(
                r"(?:pick up the (?:bolt|washer) and (?:place|put) it (?:in|into) the tray|"
                r"(?:put|drop|move|place|set|carry) the (?:bolt|washer)(?: down| over)? (?:in|into|to) the tray)",
                instruction,
            ) is not None
        if task_id == "bolt_and_nut_to_fixture":
            bolt = (r"the (?:smaller bolt|shorter bolt|smaller of the two bolts|bolt nearer the tray) "
                    r"(?:in|into) (?:its (?:matching )?hole|the hole that matches its size)")
            nut = r"the nut in (?:its (?:matching )?hex pocket|the hex pocket that matches its size)"
            return re.fullmatch(
                rf"(?:insert|put|seat|place) (?:{bolt}(?:, then| and) (?:seat )?{nut}|{nut} and {bolt})",
                instruction,
            ) is not None
        return False

    @staticmethod
    def is_grounded(plan: Plan, ctx: PlanContext) -> bool:
        parts = [step.part for step in plan.steps]
        return bool(ctx.scene is not None and parts and len(set(parts)) == len(parts)
                    and all(ctx.part_by_id(step.part) is not None and step.dest in ctx.scene.seats
                            for step in plan.steps))

    def plan(self, ctx: PlanContext) -> Plan:
        goals = parse_task_goals(ctx.obs)
        steps = []
        for g in goals:
            p = select_target_part(ctx.scene, g) if ctx.scene is not None else None
            pid = next((k for k, v in ctx.ids.items() if v is p), "P?") if p is not None else "P?"
            steps.append(Step(part=pid, dest=g.seat_id, note=g.goal_id))
        plan = Plan(steps=steps, source=self.name)
        plan.legacy_goals = goals  # type: ignore[attr-defined]
        return plan


_BOLT_COMPARATIVES = r"smaller|smallest|shorter|shortest|larger|largest|longer|longest|bigger|biggest"
_BOLT_METRIC = r"m\d+(?:x\d+)?"
_BOLT_POSE = r"(?:(?:standing|upright|vertical) )?"
_REL_BOLT = (rf"(?:(?:the|a|that|this) )?{_BOLT_POSE}(?:(?P<size>{_BOLT_COMPARATIVES}|{_BOLT_METRIC})[ -])?"
             rf"{_BOLT_POSE}bolt\b(?: (?P<post_size>{_BOLT_METRIC})\b)?")
_BOLT_SIZE = re.compile(rf"\b{_REL_BOLT}")
_WASHER_SIZE = re.compile(r"\b(m\d+)[ -]washer\b")
_ON_BOLT = re.compile(
    rf"\bwasher (?:down )?(?:on|onto|over|around) {_REL_BOLT}(?!'s\b(?! shank\b))"
)
_BOLT_THROUGH = re.compile(
    rf"\b{_REL_BOLT}(?: (?:in|into) [^,;.!?]*?\b(?:hole|bore))? through (?:(?:the|a|that) )?"
    r"(?:m\d+[ -])?(?P<object>washer|it)\b"
)
_WASHER_AT_BORE = re.compile(r"\bwasher (?:on|onto|over) [^,;.!?]*?\b(?:hole|bore)\b")
_WASHER_UNDER_HEAD = re.compile(
    rf"\b{_REL_BOLT}[^,;.!?]*?\bwasher under (?:its|(?:the )?bolt's) head\b"
)
_WASHER_THEN_BOLT_IN_BORE = re.compile(
    r"\bwasher (?:in|into) (?:the|a) (?:same |matching )?(?:hole|bore)\b[^.;!?]*?"
    r"\b(?:(?P<size>smaller|shorter|larger|longer|m\d+(?:x\d+)?)[ -])?bolt (?:in|into) "
    r"(?:the|its) (?:same |matching )?(?:hole|bore) (?:(?:with|through|on top of) (?:(?:the|that) washer|it)|on it)\b"
)


def washer_bolt_relation(instruction: str) -> tuple[WasherBoltOp, str | None] | None:
    if os.environ.get("RC_WASHER_BOLT", "1") != "1":
        return None
    text = " ".join(instruction.lower().replace("’", "'").split())
    if match := _WASHER_THEN_BOLT_IN_BORE.search(text):
        return WasherBoltOp.BOLT_THROUGH_WASHER, match["size"]
    for match in _BOLT_THROUGH.finditer(text):
        before = text[:match.start()]
        washer_at_bore = _WASHER_AT_BORE.search(before)
        if match["object"] == "washer" or washer_at_bore:
            antecedent = next((m["size"] or m["post_size"] for m in _BOLT_SIZE.finditer(
                before, washer_at_bore.start()) if m["size"] or m["post_size"]), None) if washer_at_bore else None
            return WasherBoltOp.BOLT_THROUGH_WASHER, match["size"] or match["post_size"] or antecedent
    if match := _WASHER_UNDER_HEAD.search(text):
        return WasherBoltOp.BOLT_THROUGH_WASHER, match["size"] or match["post_size"]
    if match := _ON_BOLT.search(text):
        return WasherBoltOp.WASHER_ON_BOLT, match["size"] or match["post_size"]
    return None


def _bolt_bore(bolt: PartEstimate) -> str:
    return f"bore_{bolt.raw_kind.removeprefix('bolt_').split('x')[0]}"


def _washer_fits_bolt(washer: PartEstimate, bolt: PartEstimate, bore: str | None) -> bool:
    outer, hole, _ = WASHER_GEOMETRY[washer.raw_kind]
    geom = FASTENER_GEOM[bolt.raw_kind]
    return geom["diameter"] < hole < geom["across_flats"] and (
        bore is None or (bore in SEAT_LOCAL_GEOM and
                         outer > SEAT_LOCAL_GEOM[bore]["diameter"] + 2 * SEAT_LOCAL_GEOM[bore]["chamfer"])
    )


def _resolve_washer_bolt_pair(
    bolts: list[tuple[str, PartEstimate]],
    washers: list[tuple[str, PartEstimate]],
    seats: dict[str, np.ndarray],
    *,
    on_bolt: bool,
) -> tuple[tuple[str, PartEstimate], tuple[str, PartEstimate]] | None:
    distinct_bolts: list[tuple[str, PartEstimate]] = []
    for bolt_id, bolt in sorted(bolts, key=lambda candidate: -candidate[1].confidence):
        if not any(bolt.raw_kind == other.raw_kind and
                   np.linalg.norm(bolt.position[:2] - other.position[:2]) <= .03
                   for _, other in distinct_bolts):
            distinct_bolts.append((bolt_id, bolt))
    pairs = []
    for bolt_id, bolt in distinct_bolts:
        bore = None if on_bolt else _bolt_bore(bolt)
        if bore is not None and bore not in seats:
            continue
        for washer_id, washer in washers:
            if _washer_fits_bolt(washer, bolt, bore):
                clearance = WASHER_GEOMETRY[washer.raw_kind][1] - FASTENER_GEOM[bolt.raw_kind]["diameter"]
                nominal_match = washer.raw_kind == _bolt_bore(bolt).replace("bore_", "washer_")
                confidence = (-(washer.confidence + bolt.confidence), -bolt.confidence, -washer.confidence)
                target = bolt.position if on_bolt else seats[bore]
                distance = np.linalg.norm(washer.position[:2] - target[:2])
                pair_distance = np.linalg.norm(washer.position[:2] - bolt.position[:2])
                pairs.append((clearance, nominal_match, confidence, distance, pair_distance,
                              (bolt_id, bolt), (washer_id, washer)))
    if not pairs:
        return None
    single_washer = len({pair[-1][0] for pair in pairs}) == 1

    def rank(pair):
        clearance, nominal_match, confidence, distance, pair_distance, _, _ = pair
        if single_washer:
            return clearance, *confidence, pair_distance
        return not nominal_match, *confidence, clearance, distance, pair_distance

    return min(pairs, key=rank)[-2:]


def plan_washer_bolt(ctx: PlanContext) -> Plan | None:
    parsed = washer_bolt_relation(ctx.instruction)
    if parsed is None:
        return None
    operation, size = parsed
    on_bolt = operation == WasherBoltOp.WASHER_ON_BOLT
    resolve_pairs = on_bolt or os.environ.get("RC_H07_BOLT_RESOLVE", "1") == "1"
    bolts = [(pid, p) for pid, p in ctx.ids.items()
             if p.kind == "bolt" and p.raw_kind in FASTENER_GEOM and p.confidence >= .25
             and p.extra.get("pose_source") != "unavailable" and (not on_bolt or p.pose_hint == "standing")]
    if size is not None and bolts:
        if size.startswith("m"):
            bolts = [(pid, p) for pid, p in bolts if size in (
                p.raw_kind.removeprefix("bolt_"), _bolt_bore(p).removeprefix("bore_"),
            )]
        else:
            rank = max if size in ("larger", "largest", "longer", "longest", "bigger", "biggest") else min
            key = "length" if size in ("shorter", "shortest", "longer", "longest") else "diameter"
            expected = rank(FASTENER_GEOM[p.raw_kind][key] for _, p in bolts)
            bolts = [(pid, p) for pid, p in bolts if FASTENER_GEOM[p.raw_kind][key] == expected]
    plan = Plan([], source="washer-bolt")
    washers = [(pid, p) for pid, p in ctx.ids.items()
               if p.kind == "washer" and p.raw_kind in WASHER_GEOMETRY and p.pose_hint == "lying"
               and p.confidence >= .25 and p.extra.get("pose_source") != "unavailable"]
    if resolve_pairs and (size_match := _WASHER_SIZE.search(ctx.instruction.lower())):
        washers = [(pid, p) for pid, p in washers if p.raw_kind == f"washer_{size_match[1]}"]
    if resolve_pairs and (len(bolts) > 1 or (len(washers) > 1 and size is None)):
        pair = _resolve_washer_bolt_pair(bolts, washers, ctx.scene.seats if ctx.scene is not None else {}, on_bolt=on_bolt)
        if pair is None:
            return None
        bolts, washers = [pair[0]], [pair[1]]
    if len(bolts) != 1:
        if resolve_pairs:
            return None
        plan.problems.append("expected one grounded reference bolt")
        return plan
    bolt_id, bolt = bolts[0]
    seat = _bolt_bore(bolt)
    washers = [(pid, p) for pid, p in washers if _washer_fits_bolt(p, bolt, None if on_bolt else seat)]
    if not washers or (not on_bolt and (ctx.scene is None or seat not in ctx.scene.seats)):
        if resolve_pairs:
            return None
        plan.problems.append("no compatible perceived washer or bore")
        return plan
    target_xy = bolt.position[:2] if on_bolt else ctx.scene.seats[seat][:2]
    washer_id, washer = min(washers, key=lambda candidate: (
        WASHER_GEOMETRY[candidate[1].raw_kind][1],
        np.linalg.norm(candidate[1].position[:2] - target_xy),
    ))
    if on_bolt:
        plan.steps.append(WasherBoltStep(washer_id, f"on:{bolt_id}", operation=operation, washer_model=washer.raw_kind))
    else:
        plan.steps.extend([
            WasherBoltStep(washer_id, seat, operation=WasherBoltOp.WASHER_OVER_BORE, washer_model=washer.raw_kind),
            WasherBoltStep(bolt_id, seat, operation=operation, washer_model=washer.raw_kind),
        ])
    return plan


def _cos(a: float) -> float:
    return math.cos(a)


def part_kind(model: str) -> str:
    m = (model or "").lower()
    return "washer" if "washer" in m else ("nut" if "nut" in m else "bolt")


def validate_and_ground(plan: Plan, ctx: PlanContext) -> tuple[list[PlannedGoal], list[str]]:
    """Turn planner steps into executable goals. Unknown ids/seats are reported and the step is skipped."""
    goals: list[PlannedGoal] = []
    problems: list[str] = []
    used: set[str] = set()
    for i, s in enumerate(plan.steps):
        part = ctx.part_by_id(s.part)
        if part is None and (s.pt_left or s.pt_right):
            part = nearest_to_pixel(ctx, s.pt_left, s.pt_right)
        if part is None:
            problems.append(f"step {i}: unknown part {s.part!r}")
            continue
        pid = next(k for k, v in ctx.ids.items() if v is part)
        if pid in used:
            problems.append(f"step {i}: part {pid} used twice")
            continue
        used.add(pid)
        model = part.raw_kind if part.raw_kind and part.raw_kind != "unknown" else part.kind
        dest = (s.dest or "").strip().lower()
        g = PlannedGoal(goal_id=f"{pid}->{dest}", part_kind=part.kind, part_model=model, seat_id="",
                        target_xy=part.position[:2].copy(),
                        colour_hint=str(part.extra.get("color") or part.extra.get("colour") or "") or None)
        if isinstance(s, WasherBoltStep):
            g = WasherBoltGoal(**vars(g), operation=s.operation, washer_model=s.washer_model)
        if dest in SEAT_LOCAL_GEOM:
            if not matches_seat_size(model, dest):
                problems.append(f"step {i}: {model} does not match {dest}")
                continue
            g.seat_id = dest
        elif dest.startswith("on:") or dest.startswith("next_to:"):
            rel, _, ref = dest.partition(":")
            ref = ref.strip()
            g.relation = rel
            rp = ctx.part_by_id(ref.upper())
            if rp is not None:
                g.ref_part_xy, g.ref_part_kind = rp.position[:2].copy(), rp.kind
                g.ref_model = rp.raw_kind
                if rp is part:
                    problems.append(f"step {i}: relative to itself")
                    continue
            elif ref in SEAT_LOCAL_GEOM:
                g.ref_seat = ref
            else:
                problems.append(f"step {i}: unknown reference {ref!r}")
                continue
        else:
            problems.append(f"step {i}: unknown destination {s.dest!r}")
            continue
        goals.append(g)
    return goals, problems


def nearest_to_pixel(ctx: PlanContext, pt_left, pt_right) -> PartEstimate | None:
    best, best_d = None, 60.0
    for p in ctx.parts:
        ds = []
        for name, pt in (("left", pt_left), ("right", pt_right)):
            cam = ctx.cameras.get(name)
            if cam is None or not pt:
                continue
            u, v, d = cam.project(np.asarray(p.position, float)[None, :])
            if float(d[0]) > 0:
                ds.append(math.hypot(float(u[0]) - pt[0], float(v[0]) - pt[1]))
        if ds and min(ds) < best_d:
            best, best_d = p, min(ds)
    return best


def goals_from_legacy(goals: list[GoalSpec]) -> list[Any]:
    return list(goals)
