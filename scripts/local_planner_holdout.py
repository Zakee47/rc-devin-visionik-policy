"""Frozen extra phrases, scored separately from the original benchmark."""

from scripts.eval_code_planner import Family


HOLDOUT = (
    Family("composition", "bolt", 0, (
        "Balance the less lengthy of the two bolts upright on its head.",
        "Of the two screws, take the one with less length and set it with its head facing down.",
    ), orientation="head_down", count=2),
    Family("composition", "bolt", 1, (
        "Set the bolt with the greater shank length upright, resting on its tip.",
        "Of the two screws, put the one with more length in a vertical position, head facing up.",
    ), orientation="head_up", count=2),
    Family("minimum", "washer", 0, (
        "Drop the washer with the narrowest outside diameter into the tray.",
        "Select whichever spacer has the lowest outside width.",
    )),
    Family("ordinal", "washer", 1, (
        "Ignore both extremes and take the median-sized ring.",
        "Of the three washers, collect the next-to-biggest one.",
    )),
    Family("spatial", "nut", 0, (
        "Starting at the left edge of the tabletop, move the first nut you would reach.",
        "Grab the nut that's farther left than any of the other nuts.",
    ), axis="left"),
    Family("relation", "bolt", 0, (
        "Pick whichever screw is the shortest trip from the tray.",
        "Between the two bolts, take the one closer to the tray, no matter which is longer.",
    ), count=2, axis="tray"),
)
