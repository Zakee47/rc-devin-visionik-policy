"""Typed intent and explicit physical orientation grounding for the offline prototype."""

import json
import re

from .code_planner import FIELDS, KINDS, Goal, Part, Program, ProgramError, rank_parts


CONTACT = {"not_requested": "unspecified", "head_end": "head_down", "tip_end": "head_up", "side": "flat"}
VALUES = {
    "kind": KINDS,
    "field": ("size", *FIELDS),
    "pick": ("first_seen", "min", "max", "second_min", "second_max", "median"),
    "support": tuple(CONTACT),
}
SCHEMA = {
    "type": "object",
    "properties": {key: {"type": "string", "enum": values} for key, values in VALUES.items()},
    "required": list(VALUES),
    "additionalProperties": False,
}

SYSTEM = """Translate a robot request into exactly one JSON object choosing a single part.
Do not choose a part ID. These rules apply regardless of wording in the request:
- kind: bolt (also screw), washer (also ring or spacer), nut.
- field: size means bolt length or washer/nut diameter. Use left_mm for left/right,
  front_mm for front/back, tray_distance for proximity to the tray. Use first_seen
  only if no specific size, spatial, or distance is requested.
- pick: min means least (e.g. shorter, small, squat, not the bigger one, closest, leftmost).
  max means greatest (e.g. longer, large, not the smaller one, farthest, rightmost).
  second_min means second smallest, second_max means second largest. Median means middle.
- Size compares the named objects to each other, not to an absolute threshold.
- support asks which physical end actually touches the table. It is separate from selection:
  head_end: on its head, head down, tip up.
  tip_end: on its tip, head up, tip down.
  side: lying flat on its side.
  not_requested: no explicit final orientation. Mentioning the length from tip to head
  does not request orientation.
Example: Stand the smaller of the two bolts upright with its tip on the table.
{"kind":"bolt","field":"size","pick":"min","support":"tip_end"}
Example: Get the longer screw and leave it flat.
{"kind":"bolt","field":"size","pick":"max","support":"side"}
Example: Move the squat screw to the tray.
{"kind":"bolt","field":"size","pick":"min","support":"not_requested"}
Example: Grab the washer second from the right.
{"kind":"washer","field":"left_mm","pick":"second_max","support":"not_requested"}"""


DIRECTION_CUE = r"(?:[- ](?:faces?|facing|points?|pointing))?[- ]"
END_ORIENTATION = {
    "head_down": re.compile(
        rf"\bon (?:its|the) head\b|\bhead{DIRECTION_CUE}down\b"
        rf"|\bhead (?:at|on) the bottom\b|\btip{DIRECTION_CUE}up\b"
    ),
    "head_up": re.compile(
        rf"\bon (?:its|the) tip\b|\bhead{DIRECTION_CUE}up\b"
        rf"|\bhead uppermost\b|\btip{DIRECTION_CUE}down\b"
    ),
}
UPRIGHT = re.compile(r"\b(?:stand\w*|upright|vertical\w*)\b")
NEGATION = re.compile(r"\b(?:not|never|avoid|without|don't|do not)\b")


def ground_orientation(instruction: str, goal: Goal, parts: tuple[Part, ...]) -> Goal:
    """Prefer an unambiguous positive physical contact cue for the selected bolt."""
    if not any(part.id == goal.part and part.kind == "bolt" for part in parts):
        return goal
    instruction = instruction.lower()
    if NEGATION.search(instruction):
        return goal
    matches = {orientation for orientation, pattern in END_ORIENTATION.items() if pattern.search(instruction)}
    if not matches and "upside down" in instruction and UPRIGHT.search(instruction):
        matches.add("head_down")
    return Goal(goal.part, matches.pop()) if len(matches) == 1 else goal


def compile_intent(source: str) -> Program:
    try:
        data = json.loads(source)
    except (ValueError, RecursionError) as exc:
        raise ProgramError("invalid intent JSON") from exc
    if not isinstance(data, dict) or data.keys() != VALUES.keys():
        raise ProgramError("unexpected intent keys")
    if any(data[key] not in values for key, values in VALUES.items()):
        raise ProgramError("unexpected intent value")
    kind, field, pick, contact = (data[key] for key in VALUES)
    if field == "size":
        field = "length_mm" if kind == "bolt" else "diameter_mm"
    orientation = CONTACT[contact]
    if kind != "bolt" and orientation in ("head_down", "head_up"):
        raise ProgramError("only bolts have heads")

    def run(parts: tuple[Part, ...], tray: tuple[float, float]) -> Goal:
        candidates = tuple(part for part in parts if part.kind == kind)
        if pick != "first_seen":
            candidates = rank_parts(candidates, field, pick in ("max", "second_max"), tray)
        index = {"second_min": 1, "second_max": 1, "median": len(candidates) // 2}.get(pick, 0)
        if not 0 <= index < len(candidates):
            raise ProgramError("candidate rank unavailable")
        return Goal(candidates[index].id, orientation)

    return run
