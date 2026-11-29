"""Compare single-object target and orientation on synthetic scenes. Run with python -m scripts.eval_code_planner."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import time
import urllib.request

from vlm_local.code_planner import Goal, Part, ProgramError, SYSTEM, compile_program, size_rule, with_fallback


@dataclass(frozen=True)
class Family:
    name: str
    kind: str
    index: int
    phrases: tuple[str, ...]
    orientation: str = "unspecified"
    count: int = 3
    axis: str = "size"
    reported_fragment: bool = False


FAMILIES = (
    Family("minimum", "washer", 0, (
        "smallest washer",
        "Put the tiniest washer in the tray.",
        "Move the ring with the least outer diameter to the tray.",
        "Of the washers, take the one with the smallest outside edge.",
    ), reported_fragment=True),
    Family("comparative", "bolt", 1, (
        "longer bolt",
        "Put the bolt that isn't short in the tray.",
        "Move the screw with the greater length into the tray.",
        "Take the bolt whose tip is farther from its head.",
    ), count=2, reported_fragment=True),
    Family("orientation", "bolt", 0, (
        "Pick up the bolt and stand it on its head.",
        "Take the bolt, flip it upside down, and leave it upright.",
        "Set the screw head-down.",
        "Stand the bolt with its tip pointing up.",
    ), orientation="head_down", count=1, reported_fragment=True),
    Family("ordinal", "washer", 1, (
        "Put the second largest washer in the tray.",
        "Choose the spacer that's one size down from the biggest.",
        "Take the washer with the middle diameter.",
        "Rank the rings by size and move the runner-up.",
    )),
    Family("spatial", "nut", 0, (
        "Move the leftmost nut into the tray.",
        "Of the nuts, pick the farthest one to the left.",
        "Take the nut at the left end of the group.",
        "Grab the nut on the extreme left, regardless of size.",
    ), axis="left"),
    Family("relation", "bolt", 0, (
        "Move the bolt nearer the tray into it.",
        "Pick up the screw closest to the tray.",
        "Move whichever bolt has the least distance to the tray.",
        "Take the bolt that is not the one farthest from the tray.",
    ), count=2, axis="tray"),
    Family("composition", "bolt", 0, (
        "Take the shortest bolt and stand it on its head.",
        "Rest the shorter screw on its head so it points up.",
        "Set the stubby bolt head-down.",
        "Leave the least long bolt upright with its head at the bottom.",
    ), count=2, orientation="head_down"),
    Family("orientation control", "bolt", 2, (
        "Stand the longest bolt on its tip.",
        "Leave the longest screw with the head uppermost.",
        "Choose the longest bolt and set it vertically with its tip down.",
        "Place the longest bolt so its head points up.",
    ), orientation="head_up"),
)

SIZES = {
    "bolt": ((50, 16), (70, 24), (100, 30)),
    "washer": ((36, 36), (50, 50), (62, 62)),
    "nut": ((41, 41), (51, 51), (60, 60)),
}
SCENES = 6
DEFAULT_CACHE = Path(__file__).with_name("code_planner_cache.json")
DEFAULT_MODEL = "gpt-4.1-mini-2025-04-14"
TEMPERATURE = 0.4


def scene(family: Family, seed: int) -> tuple[tuple[Part, ...], tuple[float, float], Goal]:
    rng = random.Random(2025 + seed)
    tray = (200.0, 90.0)
    total = family.count + 2
    ids = rng.sample(range(1, 30), total)
    left_ranks = rng.sample(range(family.count), family.count)
    tray_ranks = rng.sample(range(family.count), family.count)
    parts, target = [], None
    kinds = [family.kind] * family.count + [kind for kind in SIZES if kind != family.kind]
    for idx, kind in enumerate(kinds):
        size_index = idx if kind == family.kind else rng.randrange(len(SIZES[kind]))
        length, diameter = SIZES[kind][size_index]
        if kind == family.kind:
            left = 40 + 45 * left_ranks[idx]
            front = 130 + 55 * tray_ranks[idx]
            if family.axis == "tray":
                left = 160
            rank = {"size": size_index, "left": left_ranks[idx], "tray": tray_ranks[idx]}[family.axis]
        else:
            left, front = rng.randrange(35, 165), rng.randrange(100, 270)
            rank = None
        part = Part(f"P{ids[idx]}", kind, length + rng.uniform(-2, 2), diameter + rng.uniform(-2, 2),
                    left + rng.uniform(-3, 3), front + rng.uniform(-3, 3))
        parts.append(part)
        if rank == family.index:
            target = part.id
    # Balance the highest-confidence candidate across all nominal size ranks.
    candidates, distractors = parts[:family.count], parts[family.count:]
    first = candidates.pop(seed % family.count)
    rng.shuffle(candidates)
    rng.shuffle(distractors)
    assert target is not None
    return (*distractors[:seed % 2], first, *candidates, *distractors[seed % 2:]), tray, Goal(target, family.orientation)


def generate(model: str, instruction: str) -> dict:
    body = json.dumps({
        "model": model, "temperature": TEMPERATURE, "max_completion_tokens": 320,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": instruction}],
    }).encode()
    request = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=body, headers={
        "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
        "Content-Type": "application/json",
    })
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=45) as response:
        result = json.load(response)
    return {"source": result["choices"][0]["message"]["content"] or "",
            "seconds": round(time.perf_counter() - start, 4)}


def cache_key(instruction: str, model: str, trial: int) -> str:
    return hashlib.sha256(json.dumps([SYSTEM, model, TEMPERATURE, instruction, trial]).encode()).hexdigest()


def summarize(rows):
    print("| Slice | Planner | N | Target | Orientation | Both | Code fallbacks |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for (category, planner), samples in rows.items():
        n = len(samples)
        totals = [sum(column) for column in zip(*samples)]
        target, orientation, joint = (f"{100 * total / n:.1f}%" for total in totals[:3])
        print(f"| {category} | {planner} | {n} | {target} | {orientation} | {joint} | {totals[3]} |")


def evaluate(cache: dict, model: str, trials: int) -> None:
    rows, joint_by_trial = defaultdict(list), defaultdict(list)
    times, compile_times, execute_times, rule_times = [], [], [], []
    compiled = bypassed = 0
    for family in FAMILIES:
        scenes = [scene(family, seed) for seed in range(SCENES)]
        for index, instruction in enumerate(family.phrases):
            for trial in range(trials):
                record = cache[cache_key(instruction, model, trial)]
                times.append(record["seconds"])
                started = time.perf_counter()
                try:
                    program = compile_program(record["source"])
                    compiled += 1
                except ProgramError:
                    program = None
                compile_times.append(time.perf_counter() - started)
                for parts, tray, expected in scenes:
                    started = time.perf_counter()
                    baseline = size_rule(instruction, parts)
                    rule_times.append(time.perf_counter() - started)
                    started = time.perf_counter()
                    coded, failed = with_fallback(program, parts, tray, baseline)
                    execute_times.append(time.perf_counter() - started)
                    hybrid = (baseline.goal, False) if baseline.confident else (coded, failed)
                    bypassed += baseline.confident
                    for name, (goal, fallback) in (
                        ("size rule", (baseline.goal, False)), ("code + fallback", (coded, failed)), ("hybrid", hybrid),
                    ):
                        item = (goal.part == expected.part, goal.orientation == expected.orientation,
                                goal == expected, fallback)
                        slices = ["All", family.name, "Reported-style" if family.reported_fragment and index == 0
                                  else "Paraphrases/extensions"]
                        if family.orientation != "unspecified":
                            slices.append("Explicit orientation")
                        for category in slices:
                            rows[category, name].append(item)
                        if name == "code + fallback":
                            joint_by_trial[trial].append(item[2])
    summarize(rows)
    print(f"Compiled programs: {compiled}/{len(times)}")
    print(f"Recorded generation median: {statistics.median(times):.3f} s "
          f"(range {min(times):.3f}–{max(times):.3f} s)")
    print(f"CPU medians: rule {statistics.median(rule_times) * 1000:.3f} ms; "
          f"compile {statistics.median(compile_times) * 1000:.3f} ms; "
          f"execute {statistics.median(execute_times) * 1000:.3f} ms")
    print(f"Hybrid rule shortcuts: {bypassed}/{len(rule_times)} decisions")
    for trial, samples in joint_by_trial.items():
        print(f"Code trial {trial + 1} joint accuracy: {sum(samples)}/{len(samples)} "
              f"({100 * sum(samples) / len(samples):.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--fetch", action="store_true", help="make paid API calls for missing programs")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    cache = json.loads(args.cache.read_text()) if args.cache.exists() else {}
    jobs = [(cache_key(instruction, args.model, trial), instruction)
            for family in FAMILIES for instruction in family.phrases for trial in range(args.trials)]
    missing = [(key, instruction) for key, instruction in jobs if key not in cache]
    if missing and not args.fetch:
        parser.error(f"{len(missing)} programs missing from cache; use --fetch with OPENAI_API_KEY to generate them")
    if missing and not os.environ.get("OPENAI_API_KEY"):
        parser.error("--fetch requires OPENAI_API_KEY")
    if missing:
        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = [(key, pool.submit(generate, args.model, instruction)) for key, instruction in missing]
            for key, future in pending:
                cache[key] = future.result()
                args.cache.write_text(json.dumps(cache, indent=2, sort_keys=True) + "\n")
    evaluate(cache, args.model, args.trials)


if __name__ == "__main__":
    main()
