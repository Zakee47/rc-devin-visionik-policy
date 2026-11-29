"""Replay or generate the CPU-only Qwen planner comparison."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import resource
import statistics
import time

from scripts.eval_code_planner import (
    DEFAULT_CACHE, DEFAULT_MODEL, FAMILIES, SCENES, cache_key, scene,
)
from scripts.local_planner_holdout import HOLDOUT
from vlm_local.code_planner import SYSTEM as CODE_SYSTEM, ProgramError, compile_program, size_rule, with_fallback
from vlm_local.intent_planner import SCHEMA, SYSTEM as INTENT_SYSTEM, compile_intent, ground_orientation


CACHE = Path(__file__).with_name("local_code_planner_cache.json")
PROMPTS = {"code": CODE_SYSTEM, "intent": INTENT_SYSTEM}
TOKEN_LIMIT = 160
CONTEXT = 1024
THREADS = 4
SPLITS = {"Original": FAMILIES, "Held-out": HOLDOUT}


def key_for(method: str, phrase: str) -> str:
    config = [method, PROMPTS[method], SCHEMA if method == "intent" else None, TOKEN_LIMIT, phrase]
    return hashlib.sha256(json.dumps(config).encode()).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate(cache, missing, weights: Path, path: Path) -> None:
    from llama_cpp import Llama, LlamaGrammar, __version__

    identity = {"file": weights.name, "sha256": sha256_file(weights), "llama_cpp_python": __version__,
                "threads": THREADS, "context": CONTEXT}
    if any(cache["runtime"].get(key) != value for key, value in identity.items()) and cache["records"]:
        raise ValueError("weights/runtime changed; use a separate cache file")
    t0 = time.perf_counter()
    llm = Llama(model_path=str(weights), n_gpu_layers=0, n_ctx=CONTEXT, n_threads=THREADS,
                n_threads_batch=THREADS, seed=42, chat_format="chatml", verbose=False)
    load_seconds = time.perf_counter() - t0
    grammar = LlamaGrammar.from_json_schema(json.dumps(SCHEMA), verbose=False)
    for method, phrase in missing:
        started = time.perf_counter()
        result = llm.create_chat_completion(
            [{"role": "system", "content": PROMPTS[method]}, {"role": "user", "content": phrase}],
            temperature=0, max_tokens=TOKEN_LIMIT, grammar=grammar if method == "intent" else None,
        )
        cache["records"][key_for(method, phrase)] = {
            "source": result["choices"][0]["message"]["content"] or "",
            "seconds": round(time.perf_counter() - started, 4),
            "tokens": result["usage"]["completion_tokens"],
        }
    peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    cache["runtime"] = {**identity, "load_seconds": round(load_seconds, 4),
                        "peak_mib": round(max(peak_mib, cache["runtime"].get("peak_mib", 0)), 1)}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(cache, sort_keys=True, indent=2) + "\n")
    temporary.replace(path)


def try_compile(compile_source, source):
    try:
        return compile_source(source)
    except ProgramError:
        return None


def evaluate(cache, splits) -> None:
    hosted = json.loads(DEFAULT_CACHE.read_text()) if "Original" in splits else {}
    rows = defaultdict(list)
    latency = defaultdict(list)
    for split in splits:
        for family in SPLITS[split]:
            scenes = [scene(family, seed) for seed in range(SCENES)]
            for phrase in family.phrases:
                generated = {}
                for method, compiler in (("code", compile_program), ("intent", compile_intent)):
                    record = cache["records"][key_for(method, phrase)]
                    generated[method] = try_compile(compiler, record["source"])
                    latency[method].append(record["seconds"])
                hosted_programs = [
                    try_compile(compile_program, hosted[cache_key(phrase, DEFAULT_MODEL, trial)]["source"])
                    for trial in range(3)
                ] if split == "Original" else []
                for parts, tray, expected in scenes:
                    baseline = size_rule(phrase, parts)
                    code, code_failed = with_fallback(generated["code"], parts, tray, baseline)
                    intent, intent_failed = with_fallback(generated["intent"], parts, tray, baseline)
                    methods = [
                        ("Size-rule proxy", baseline.goal, False),
                        ("Qwen code", code, code_failed),
                        ("Qwen code + contact grounding", ground_orientation(phrase, code, parts), code_failed),
                        ("Qwen typed intent", intent, intent_failed),
                        ("Qwen typed intent + contact grounding", ground_orientation(phrase, intent, parts), intent_failed),
                    ]
                    for program in hosted_programs:
                        goal, failed = with_fallback(program, parts, tray, baseline)
                        methods.append(("GPT-4.1-mini code", goal, failed))
                    for name, goal, failed in methods:
                        result = (goal.part == expected.part, goal.orientation == expected.orientation,
                                  goal == expected, failed)
                        rows[split, "All", name].append(result)
                        if family.name == "composition":
                            rows[split, "Size + orientation", name].append(result)
    print("| Split | Slice | Planner | N | Target | Orientation | Joint | Fallbacks |")
    print("|---|---|---|---:|---:|---:|---:|---:|")
    for (split, subset, name), samples in sorted(rows.items(), key=lambda row: (row[0][0] != "Original", row[0])):
        n = len(samples)
        target, orientation, joint, failures = map(sum, zip(*samples))
        print(f"| {split} | {subset} | {name} | {n} | {target/n:.1%} | {orientation/n:.1%} | {joint/n:.1%} | {failures} |")
    for method, seconds in latency.items():
        print(f"Qwen {method} generation: {len(seconds)} phrases, median {statistics.median(seconds):.3f} s "
              f"(range {min(seconds):.3f}–{max(seconds):.3f} s)")
    runtime = cache["runtime"]
    print(f"CPU peak process RSS: {runtime['peak_mib']:.1f} MiB; "
          f"model load {runtime['load_seconds']:.3f} s; {runtime['threads']} threads")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--weights", type=Path, help="local GGUF; required only to fill missing cache entries")
    parser.add_argument("--original-only", action="store_true", help="do not generate or evaluate held-out phrases")
    args = parser.parse_args()
    splits = ("Original",) if args.original_only else tuple(SPLITS)
    cache = json.loads(args.cache.read_text()) if args.cache.is_file() else {"records": {}, "runtime": {}}
    missing = [(method, phrase)
               for split in splits for family in SPLITS[split] for phrase in family.phrases for method in PROMPTS
               if key_for(method, phrase) not in cache["records"]]
    if missing:
        if args.weights is None or not args.weights.is_file():
            parser.error(f"{len(missing)} entries missing; pass --weights with an existing local GGUF")
        generate(cache, missing, args.weights, args.cache)
    evaluate(cache, splits)


if __name__ == "__main__":
    main()
