"""Ground comparative or explicit bolt size instructions to perceived bolt models and matching seats."""
from __future__ import annotations

from dataclasses import replace
import os
import re

from .classical.scene_interface import FASTENER_GEOM, SEAT_LOCAL_GEOM
from .plan import HardcodedPlanner, Plan, PlanContext, validate_and_ground, washer_bolt_relation

_SMALL_DIAM = {"smaller", "smallest"}
_LARGE_DIAM = {"larger", "largest", "bigger", "biggest"}
_SHORT_LEN = {"shorter", "shortest"}
_LONG_LEN = {"longer", "longest"}
_ALL_SIZE = "|".join(sorted(_SMALL_DIAM | _LARGE_DIAM | _SHORT_LEN | _LONG_LEN))

_COMP_PATTERNS = tuple(re.compile(regex) for regex in (
    rf"\b(?P<word>{_ALL_SIZE})[ -]+(?:(?:standing|upright|vertical|lying) )?bolt\b",
    rf"\b(?P<word>{_ALL_SIZE}) of (?:the )?(?:(?:both|two|three|\d+) )?bolts\b",
    rf"\bbolt (?:that is|which is|that's) (?:the )?(?P<word>{_ALL_SIZE})\b",
))
_EXPLICIT_BOLT = re.compile(r"\bm(?P<size>16|24|30)(?:x\d+)?[ -]+bolt\b|\bbolt[_\s]m(?P<size2>16|24|30)(?:x\d+)?\b")
_REFERENCE = re.compile(r"\b(?:on|onto|above|beside|near|under|around) (?:the |a |an )?$|already[ -]$")
_HOLE_OR_BORE = re.compile(r"\b(?:hole|bore)\b")
_NUT_POCKET = re.compile(r"\b(?:hex )?pocket\b")


def size_ground_enabled() -> bool:
    return os.environ.get("RC_SIZE_GROUND", "1") == "1"


def parse_bolt_size_referent(instruction: str) -> tuple[str, str] | None:
    """Return ('explicit', 'm24') or ('max'|'min', 'diameter'|'length') if instruction names a bolt size."""
    if not size_ground_enabled():
        return None
    if washer_bolt_relation(instruction) is not None:
        return None
    text = " ".join(instruction.lower().replace("’", "'").split())

    explicit = {
        f"m{m['size'] or m['size2']}"
        for m in _EXPLICIT_BOLT.finditer(text)
        if not _REFERENCE.search(text[:m.start()])
    }
    if len(explicit) == 1:
        return ("explicit", explicit.pop())

    specs: set[tuple[str, str]] = set()
    for pattern in _COMP_PATTERNS:
        for m in pattern.finditer(text):
            if _REFERENCE.search(text[:m.start()]):
                continue
            w = m["word"]
            if w in _LARGE_DIAM:
                specs.add(("max", "diameter"))
            elif w in _SMALL_DIAM:
                specs.add(("min", "diameter"))
            elif w in _LONG_LEN:
                specs.add(("max", "length"))
            elif w in _SHORT_LEN:
                specs.add(("min", "length"))
    return specs.pop() if len(specs) == 1 else None


def _bolt_size_token(raw_kind: str) -> str:
    return raw_kind.removeprefix("bolt_").split("x")[0]


def _step_kind(plan: Plan, idx: int, ctx: PlanContext) -> str | None:
    legacy = getattr(plan, "legacy_goals", ())
    if idx < len(legacy):
        return legacy[idx].part_kind
    part = ctx.part_by_id(plan.steps[idx].part)
    if part is not None:
        return part.kind
    dest = str(plan.steps[idx].dest or "")
    if dest.startswith("bore_"):
        return "bolt"
    if dest.startswith("hex_"):
        return "nut"
    return None


def resolve_bolt_size(plan: Plan, ctx: PlanContext) -> Plan:
    """Override conflicting bolt/nut destinations or referents when instruction specifies bolt size."""
    if HardcodedPlanner.recognizes(ctx.obs):
        return plan
    ref = parse_bolt_size_referent(ctx.instruction)
    if ref is None or not plan.steps:
        return plan

    bolts = [
        (pid, p) for pid, p in ctx.ids.items()
        if p.kind == "bolt" and p.raw_kind in FASTENER_GEOM
        and p.confidence >= 0.25 and p.extra.get("pose_source") != "unavailable"
    ]
    if not bolts:
        return plan

    mode, param = ref
    if mode == "explicit":
        matched = [(pid, p) for pid, p in bolts if _bolt_size_token(p.raw_kind) == param]
        if not matched:
            return plan
        bolt_pid, bolt_part = max(matched, key=lambda x: x[1].confidence)
    else:
        rank = max if mode == "max" else min
        target_val = rank(FASTENER_GEOM[p.raw_kind][param] for _, p in bolts)
        winners = [(pid, p) for pid, p in bolts if FASTENER_GEOM[p.raw_kind][param] == target_val]
        bolt_pid, bolt_part = max(winners, key=lambda x: x[1].confidence)

    bolt_size = _bolt_size_token(bolt_part.raw_kind)
    target_bore = f"bore_{bolt_size}"
    seats = ctx.scene.seats if ctx.scene is not None else SEAT_LOCAL_GEOM
    if target_bore not in SEAT_LOCAL_GEOM or (seats and target_bore not in seats):
        return plan

    text = " ".join(ctx.instruction.lower().replace("’", "'").split())
    wants_bore = bool(_HOLE_OR_BORE.search(text))
    wants_nut_pocket = bool(_NUT_POCKET.search(text)) and "nut" in text

    bolt_indices = [i for i in range(len(plan.steps)) if _step_kind(plan, i, ctx) == "bolt"]
    if len(bolt_indices) != 1:
        return plan
    bi = bolt_indices[0]
    bolt_step = plan.steps[bi]
    if not (bolt_step.dest.startswith("bore_") or wants_bore):
        return plan

    steps = list(plan.steps)
    changed_indices: set[int] = set()

    cur_bolt = ctx.part_by_id(bolt_step.part)
    bolt_part_conflict = cur_bolt is None or cur_bolt.raw_kind != bolt_part.raw_kind
    bolt_dest_conflict = bolt_step.dest != target_bore
    if bolt_part_conflict or bolt_dest_conflict:
        new_part = bolt_step.part
        if bolt_part_conflict and not any(j != bi and s.part == bolt_pid for j, s in enumerate(steps)):
            new_part = bolt_pid
        steps[bi] = replace(
            bolt_step,
            part=new_part,
            dest=target_bore,
            pt_left=None if new_part != bolt_step.part else bolt_step.pt_left,
            pt_right=None if new_part != bolt_step.part else bolt_step.pt_right,
        )
        changed_indices.add(bi)

    target_hex = f"hex_{bolt_size}"
    target_nut_model = f"nut_{bolt_size}"
    nut_indices = [i for i in range(len(plan.steps)) if i != bi and _step_kind(plan, i, ctx) == "nut"]
    if (
        len(nut_indices) == 1
        and target_hex in SEAT_LOCAL_GEOM
        and (not seats or target_hex in seats)
        and (steps[nut_indices[0]].dest.startswith("hex_") or wants_nut_pocket)
    ):
        ni = nut_indices[0]
        nut_step = steps[ni]
        matching_nuts = [
            (pid, p) for pid, p in ctx.ids.items()
            if p.raw_kind == target_nut_model
            and p.confidence >= 0.25 and p.extra.get("pose_source") != "unavailable"
            and pid != steps[bi].part
        ]
        if matching_nuts:
            best_nut_pid, best_nut = max(matching_nuts, key=lambda x: x[1].confidence)
            cur_nut = ctx.part_by_id(nut_step.part)
            nut_part_conflict = (
                cur_nut is None
                or cur_nut.raw_kind != target_nut_model
                or (cur_nut.confidence < 0.50 and best_nut.confidence >= 0.75)
            )
            nut_dest_conflict = nut_step.dest != target_hex
            if nut_part_conflict or nut_dest_conflict:
                new_nut_part = best_nut_pid if nut_part_conflict else nut_step.part
                steps[ni] = replace(
                    nut_step,
                    part=new_nut_part,
                    dest=target_hex,
                    pt_left=None if new_nut_part != nut_step.part else nut_step.pt_left,
                    pt_right=None if new_nut_part != nut_step.part else nut_step.pt_right,
                )
                changed_indices.add(ni)

    if not changed_indices:
        return plan

    legacy = getattr(plan, "legacy_goals", None)
    if legacy:
        new_legacy = list(legacy)
        for idx in sorted(changed_indices):
            grounded, _ = validate_and_ground(replace(plan, steps=[steps[idx]]), ctx)
            if not grounded:
                return plan
            grounded[0].selector = "size-ground"
            new_legacy[idx] = grounded[0]
        replacement = replace(plan, steps=steps)
        replacement.legacy_goals = new_legacy  # type: ignore[attr-defined]
        return replacement
    return replace(plan, steps=steps)
