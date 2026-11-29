"""Capture private suite resets with the upstream resolver, then score local typed intent.

Run capture with the pinned resolver and engine first on PYTHONPATH; run score with
this policy repo first. Keep the snapshots and generated instruction cache private.
"""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys


# Goal kinds, injected Qwen candidate models, and which step the single-object
# prototype is compared with. These are replay inputs, not live-Qwen predictions.
REPLAY = {
    "h01": (("bolt", "bolt_m16x50"),),
    "h02": (("nut", "nut_m36"),),
    "h03": (("nut", "nut_m24"),),
    "h04": (("washer", "washer_m33"),),
    "h05": (("bolt", "bolt_m30x100"),),
    "h06": (("nut", "nut_m24"), ("nut", "nut_m30")),
    "h07": (("washer", "washer_m20"), ("bolt", "bolt_m16x50")),
    "h08": (("washer", "washer_m16"),),
    "h09": (("bolt", "bolt_m24x70"),),
    "h10": (("bolt", "bolt_m16x50"), ("nut", "nut_m24")),
}


def truth_scene(env):
    actual, oracle = {}, []
    for name in [*(part.name for part in env.task.parts), *env.active_clutter]:
        geometry = env._parts[name].part
        position, rotation = env.part_pose(name)
        is_bolt = geometry.shape == "bolt"
        axis = rotation[:, 0 if is_bolt else 2]
        size = (geometry.outer_diameter if geometry.shape == "washer"
                else geometry.diameter if is_bolt else geometry.across_flats)
        measures = {"size": dict.fromkeys(("left", "right"), size)}
        if is_bolt:
            measures["length"] = dict.fromkeys(("left", "right"), geometry.length)
        actual[name] = {"model": geometry.part_id, "xy": position[:2], "footprint": geometry.footprint}
        oracle.append({"kind": geometry.part_id, "position": position.tolist(), "axis": axis.tolist(),
                       "yaw": math.atan2(float(axis[1]), float(axis[0])), "confidence": 1.0,
                       "stereo_extents_m": measures})
    return actual, {"parts": oracle, "seats": {"tray": [*env.seats["tray"].xy, 0.]}}


def associate(position, actual):
    distance, name = min((math.dist(position[:2], part["xy"]), name) for name, part in actual.items())
    return name if distance <= actual[name]["footprint"] else None


def compare_resolver(task, obs, raw_scene, actual):
    from vlm_local.attr_resolver import _measured_washer_model, _rank, parse_attributes, resolve_attributes
    from vlm_local.classical.scene_interface import normalize_scene
    from vlm_local.plan import Plan, PlanContext, Step

    ctx = PlanContext(obs, normalize_scene(raw_scene), {}, None)
    attributes = parse_attributes(ctx.instruction)
    candidates = {}
    for pid, part in ctx.ids.items():
        physical = associate(part.position, actual)
        candidates[pid] = {
            "kind": part.kind, "label": part.raw_kind, "truth": physical,
            "model": actual[physical]["model"] if physical else None, "xy": part.position[:2].tolist(),
            "extents_m": part.extra.get("stereo_extents_m", {}),
            "washer_class": _measured_washer_model(part) if part.kind == "washer" else None,
        }
    steps = []
    for kind, label in REPLAY[task]:
        eligible = [pid for pid in candidates if pid not in {step.part for step in steps}]
        # Identical labels on multiple washers cannot identify the injected large
        # washer. Use scoring-only identity solely to place that fixed Qwen input.
        exact = [pid for pid in eligible if candidates[pid]["model"] == label]
        exact.sort(key=lambda pid: candidates[pid]["kind"] != kind)
        chosen = next(iter(exact), "P?")
        steps.append(Step(chosen, "tray"))
    old = Plan(steps, source="injected-qwen")
    new, overrides = resolve_attributes(old, ctx)
    decisions = []
    for index, ((kind, _), before, after) in enumerate(zip(REPLAY[task], old.steps, new.steps, strict=True)):
        attr = attributes.get(kind)
        ranked = _rank(ctx, kind, attr.size) if attr and attr.size else None
        changed = next((item for item in overrides if item["step"] == index), None)
        decision = ("override" if changed else "agrees" if ranked and ranked[0] == before.part
                    else "abstain" if attr else "not applicable")
        decisions.append({"before": before.part, "after": after.part, "decision": decision, "rank": ranked,
                          "pose": after.pose, "parsed_size": attr.size if attr else None})
    return {"candidates": candidates, "resolver": decisions, "tray": ctx.scene.seats["tray"][:2].tolist()}


def capture(args):
    from rc_engine.episode import EpisodeManager
    from rc_engine.tasks.tabletop import TableTask, TabletopEnv
    from rc_engine.tasks.variation import load_eval_profile
    from vlm_local.classical.v13_cell import to_policy_obs
    from vlm_local.classical.vision import estimate_scene

    os.environ["RC_ATTR_RESOLVER"] = "1"
    if "eval" in args.profiles and load_eval_profile(args.suite) is None:
        raise ValueError("missing private eval profile")
    tasks = {path.name.split("_", 1)[0]: path for path in sorted((args.suite / "tasks").glob("*.json"))}
    if missing_tasks := set(args.tasks) - tasks.keys():
        raise ValueError(f"missing task definitions: {sorted(missing_tasks)}")
    with args.snapshot.open("x", buffering=1) as output:
        for index, (task, path) in enumerate(tasks.items()):
            if task not in args.tasks:
                continue
            spec = TableTask.from_json({**json.loads(path.read_text()), "wire_id": str(index % 4 + 1)},
                                       default_visibility="hidden")
            env = TabletopEnv(spec)
            manager = EpisodeManager({spec.task_id: env}, jpeg_quality=90)
            try:
                for profile in args.profiles:
                    for seed in range(args.first_seed, args.last_seed + 1):
                        payload = manager.reset({"task_id": spec.task_id, "seed": seed,
                                                 "options": {"profile": profile}})
                        obs = to_policy_obs(payload["observation"])
                        actual, oracle = truth_scene(env)
                        expected = [goal.part for goal in env.task.goals]
                        for mode, raw in (("oracle", oracle), ("camera", estimate_scene(obs, stereo_anchor_cache={}))):
                            result = compare_resolver(task, obs, raw, actual)
                            row = {"task": task, "profile": profile, "seed": seed, "mode": mode,
                                   "instruction": obs["instruction"], "expected": expected, **result}
                            output.write(json.dumps(row) + "\n")
                    print(f"captured {profile} {task}", flush=True)
            finally:
                env.close()


def typed_choice(row, source):
    from vlm_local.code_planner import Part, ProgramError
    from vlm_local.intent_planner import compile_intent, ground_orientation

    def extent(candidate, field):
        values = candidate["extents_m"].get(field, {}).values()
        return 1000 * median(values) if values else math.nan

    def coordinates(xy):
        return -1000 * xy[1], 1000 * xy[0]

    try:
        program = compile_intent(source)
        intent = json.loads(source)
        parts = tuple(Part(pid, c["kind"], extent(c, "length"), extent(c, "size"), *coordinates(c["xy"]))
                      for pid, c in row["candidates"].items())
        matching = [part for part in parts if part.kind == intent["kind"]]
        field = intent["field"]
        if field == "size":
            field = "length_mm" if intent["kind"] == "bolt" else "diameter_mm"
        if intent["pick"] != "first_seen" and field in ("length_mm", "diameter_mm"):
            if len(matching) < 2 or any(not math.isfinite(getattr(part, field)) for part in matching):
                return None, None, "unavailable size ranking"
        goal = ground_orientation(row["instruction"], program(parts, coordinates(row["tray"])), parts)
        return goal.part, goal.orientation, None
    except ProgramError as exc:
        return None, None, str(exc)


def score_resolver_steps(row, index):
    candidates = row["candidates"]
    steps = []
    for step, expected in zip(row["resolver"], row["expected"], strict=True):
        before = candidates.get(step["before"], {}).get("truth")
        after = candidates.get(step["after"], {}).get("truth")
        steps.append({**step, "expected": expected, "truth": after, "correct": after == expected,
                      "injected_truth": before, "injected_correct": before == expected})
    scored = steps if row["task"] == "h06" else [steps[index]]
    return steps, all(s["correct"] for s in scored), all(s["injected_correct"] for s in scored)


def score(args):
    from scripts.eval_local_code_planner import generate, key_for

    rows = [json.loads(line) for line in args.snapshot.read_text().splitlines()]
    # Capture writes confidence order, which must survive this replay.
    cache = json.loads(args.cache.read_text()) if args.cache.exists() else {"records": {}, "runtime": {}}
    missing = [("intent", phrase) for phrase in dict.fromkeys(r["instruction"] for r in rows)
               if key_for("intent", phrase) not in cache["records"]]
    if missing:
        if not args.weights:
            raise ValueError("local GGUF required for cache misses")
        generate(cache, missing, args.weights, args.cache)
    counts = {}
    with args.details.open("w", buffering=1) as output:
        for row in rows:
            task = row["task"]
            # h06 is two same-kind target steps; the one-object prototype has
            # no comparable output. For h07 compare the bolt; h10 compares the bolt.
            index = 1 if task == "h07" else 0
            expected = row["expected"][index]
            src = cache["records"][key_for("intent", row["instruction"])]["source"]
            pid, pose, error = typed_choice(row, src) if task != "h06" else (None, None, "two target steps")
            decision = row["resolver"][index]
            candidates = row["candidates"]
            steps, upstream_ok, injected_ok = score_resolver_steps(row, index)
            typed = candidates.get(pid, {})
            typed_ok = typed.get("truth") == expected
            kind = REPLAY[task][index][0]
            same_kind = [c for c in candidates.values() if c["kind"] == kind]
            metric = (decision["parsed_size"] or ("", "length" if kind == "bolt" else "size"))[1]
            views = [c["extents_m"].get(metric, {}) for c in same_kind]
            goals = set(row["expected"]) if task == "h06" else {expected}
            target_detected = goals <= {c["truth"] for c in candidates.values()}
            target_correct_kind = goals <= {c["truth"] for c in same_kind}
            target_measured = goals <= {c["truth"] for c, v in zip(same_kind, views, strict=True) if v}
            key = (row["profile"], task, row["mode"])
            count = counts.setdefault(key, Counter())
            count.update({"n": 1, decision["decision"]: 1, "resolver": upstream_ok, "typed": typed_ok,
                          "typed_null": pid is None, "typed_only": typed_ok and not upstream_ok,
                          "resolver_only": upstream_ok and not typed_ok, "injected": injected_ok,
                          "physical_seen": target_detected, "true_seen": target_correct_kind,
                          "true_measured": target_measured,
                          "resolver_pose": upstream_ok and decision["pose"] == "standing",
                          "typed_pose": typed_ok and pose == "head_down",
                          "resolver_spurious_pose": decision["pose"] is not None,
                          "typed_spurious_pose": pose not in (None, "unspecified")})
            output.write(json.dumps({"profile": row["profile"], "task": task, "seed": row["seed"],
                                     "mode": row["mode"], "expected": expected, "injected": steps[index]["injected_truth"],
                                     "injected_correct": injected_ok,
                                     "resolver": steps[index]["truth"], "resolver_correct": upstream_ok,
                                     "decision": decision["decision"], "resolver_pose": decision["pose"],
                                     "typed_id": pid, "typed": typed.get("truth"), "typed_correct": typed_ok,
                                     "typed_pose": pose, "typed_error": error,
                                     "target_detected": target_detected, "target_correct_kind": target_correct_kind,
                                     "candidate_count": len(same_kind), "measurement_views": [sorted(v) for v in views],
                                     "typed_intent": src,
                                     "resolver_steps": steps}) + "\n")
    print("| Profile | Task | Input | N | Injected correct | Resolver correct | Typed correct | "
          "Typed-only correct | Override / abstain / agrees / n/a | Typed no choice | Target seen / right kind / measured |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (profile, task, mode), c in sorted(counts.items()):
        decision = " / ".join(str(c[k]) for k in ("override", "abstain", "agrees", "not applicable"))
        print(f"| {profile} | {task} | {mode} | {c['n']} | {c['injected']} | {c['resolver']} | "
              f"{c['typed'] if task != 'h06' else 'n/a'} | {c['typed_only']} | {decision} | "
              f"{c['typed_null']} | {c['physical_seen']} / {c['true_seen']} / {c['true_measured']} |")
    print()
    for (profile, task, mode), c in sorted(counts.items()):
        if task == "h09":
            print(f"h09 {profile} {mode} target+head-down: resolver {c['resolver_pose']}, typed {c['typed_pose']}")
        if task == "h08":
            print(f"h08 {profile} {mode} unsolicited pose: resolver {c['resolver_spurious_pose']}, "
                  f"typed {c['typed_spurious_pose']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True)
    capture_args = subs.add_parser("capture")
    capture_args.add_argument("suite", type=Path)
    capture_args.add_argument("snapshot", type=Path)
    capture_args.add_argument("--profiles", nargs="+", choices=("eval", "public"), default=("eval", "public"))
    capture_args.add_argument("--tasks", nargs="+", choices=tuple(REPLAY), default=tuple(REPLAY))
    capture_args.add_argument("--first-seed", type=int, default=300)
    capture_args.add_argument("--last-seed", type=int, default=309)
    capture_args.set_defaults(run=capture)
    score_args = subs.add_parser("score")
    score_args.add_argument("snapshot", type=Path)
    score_args.add_argument("cache", type=Path)
    score_args.add_argument("details", type=Path)
    score_args.add_argument("--weights", type=Path)
    score_args.set_defaults(run=score)
    paraphrase_args = subs.add_parser("paraphrases")
    paraphrase_args.add_argument("resolver_root", type=Path)
    paraphrase_args.set_defaults(run=paraphrases)
    args = parser.parse_args()
    args.run(args)


def paraphrases(args):
    from scripts.local_planner_holdout import HOLDOUT

    expected = {"minimum": ("min", "size"), "ordinal": None, "spatial": None, "relation": None}
    rows = [{"family": family.name, "kind": family.kind, "instruction": phrase,
             "expected_size": (("max" if family.index else "min"), "length") if family.name == "composition"
             else expected[family.name], "expected_orientation": family.orientation}
            for family in HOLDOUT for phrase in family.phrases]
    subprocess.run([sys.executable, "-c", """
import json
import sys
from vlm_local.attr_resolver import parse_attributes

for row in json.load(sys.stdin):
    attr = parse_attributes(row["instruction"]).get(row["kind"])
    print(json.dumps({**row, "size": attr.size if attr else None, "pose": attr.pose if attr else None}))
"""], cwd=args.resolver_root, input=json.dumps(rows), text=True, check=True)


if __name__ == "__main__":
    main()
