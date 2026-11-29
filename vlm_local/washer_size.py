"""Resolve a comparative washer instruction without changing its destination."""

from dataclasses import replace
from math import isfinite
import os
import re

import numpy as np

from .plan import Plan, PlanContext, validate_and_ground

_SMALL = {"small", "smaller", "smallest", "shorter", "shortest"}
_LARGE = {"large", "larger", "largest", "bigger", "biggest", "longer", "longest"}
_SIZE = "|".join(sorted(_SMALL | _LARGE))
_PATTERNS = tuple(re.compile(regex) for regex in (
    rf"\b(?P<word>{_SIZE})[ -]+washer\b",
    rf"\b(?P<word>{_SIZE}) of (?:the )?(?:(?:both|two|three|\d+) )?washers\b",
    rf"\bwasher (?:that is|which is|that's) (?:the )?(?P<word>{_SIZE})\b",
))
_REFERENCE = re.compile(r"\b(?:on|onto|above|beside|near|under|around) (?:the |a |an )?$|already[ -]$")


def _washer_order(instruction: str) -> bool | None:
    if os.environ.get("RC_WASHER_SIZE", "1") != "1":
        return None
    text = " ".join(instruction.lower().replace("’", "'").split())
    directions = {m["word"] in _SMALL for pattern in _PATTERNS for m in pattern.finditer(text)
                  if not _REFERENCE.search(text[:m.start()])}
    return directions.pop() if len(directions) == 1 else None


def washer_size_enabled(instruction: str) -> bool:
    return _washer_order(instruction) is not None


def retain_washer_tracks(reference, parts) -> None:
    candidates = [p for p in parts if p.kind in ("washer", "nut")]
    matches = {}
    for part in reference:
        nearest = [p for p in candidates if np.linalg.norm(p.position[:2] - part.position[:2]) < .015]
        if len(nearest) == 1:
            matches.setdefault(id(nearest[0]), []).append((part, nearest[0]))
    for pairs in matches.values():
        if len(pairs) == 1:
            old, current = pairs[0]
            current.raw_kind, current.kind, current.pose_hint = old.raw_kind, "washer", "lying"
            current.extra["washer_table_od_m"] = old.extra["washer_table_od_m"]


def resolve_washer_size(plan: Plan, ctx: PlanContext) -> Plan:
    smallest = _washer_order(ctx.instruction)
    if smallest is None:
        return plan

    ranked = []
    for pid, part in ctx.ids.items():
        if part.kind != "washer":
            continue
        od = part.extra.get("washer_table_od_m")
        if od is None or not isfinite(od) or od <= 0:
            return plan
        ranked.append((od, pid))
    ranked.sort()
    if len(ranked) < 2 or any(hi < 1.15 * lo for (lo, _), (hi, _) in zip(ranked, ranked[1:])):
        return plan

    legacy = getattr(plan, "legacy_goals", ())
    indices = [i for i, s in enumerate(plan.steps)
               if (legacy[i].part_kind if i < len(legacy) else getattr(ctx.part_by_id(s.part), "kind", None))
               == "washer"]
    if not indices and len(plan.steps) == 1 and not re.search(r"\b(?:bolts?|nuts?)\b", ctx.instruction.lower()):
        indices = [0]
    if len(indices) != 1:
        return plan
    i = indices[0]
    winner = ranked[0 if smallest else -1][1]
    if any(j != i and s.part == winner for j, s in enumerate(plan.steps)):
        return plan
    step = replace(plan.steps[i], part=winner, pt_left=None, pt_right=None)
    steps = [*plan.steps]
    steps[i] = step
    if legacy:
        washer_goals, _ = validate_and_ground(replace(plan, steps=[step]), ctx)
        if not washer_goals:
            return plan
        washer_goals[0].selector = "washer-size"
        replacement = replace(plan, steps=steps)
        replacement.legacy_goals = [*legacy[:i], *washer_goals, *legacy[i + 1:]]
        return replacement
    return replace(plan, steps=steps)
