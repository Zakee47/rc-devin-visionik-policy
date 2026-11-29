"""Carry heights in metres in the controller's world frame."""
import math
import os

from .kinematics import PAD_TIP_CLOSED
from .scene_interface import FASTENER_GEOM, FIXTURE_BLOCK_TOP_Z, SEAT_LOCAL_GEOM


def safe_carry_enabled() -> bool:
    return os.environ.get("RC_SAFE_CARRY", os.environ.get("RC_LARGE_BOLT_BORE", "1")) == "1"


def carry_height(base: float, model: str, seat_id: str, mode: str, *, rotate_to_insert: bool = False) -> float:
    if not model.startswith("bolt") or SEAT_LOCAL_GEOM.get(seat_id, {}).get("kind") not in (
        "hole_vertical", "hex_pocket",
    ):
        return base
    bolt = FASTENER_GEOM.get(model)
    if rotate_to_insert:
        geom = bolt or FASTENER_GEOM["bolt_m30x100"]
        # Reserve three quarters of the shank length for tip swing and sliding in the pads.
        drop = PAD_TIP_CLOSED + 0.75 * geom["length"]
    elif bolt and mode in ("standing", "leaning"):
        drop = PAD_TIP_CLOSED + bolt["head_height"] + (0.037 if mode == "leaning" else 0.026)
    else:
        drop = PAD_TIP_CLOSED + 0.007
    # Vertical fixture separation plus 10 mm for tracking lag.
    height = FIXTURE_BLOCK_TOP_Z + drop + 0.020
    return max(base, math.ceil(height / 0.005) * 0.005)
