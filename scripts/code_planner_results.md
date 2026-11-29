# Offline Code-as-Policies prototype

The generated planner improved **target + orientation from 28.6% to 84.4%** on the synthetic suite. It did **not** improve target selection on the three reported-style anchors (both planners picked the right target every time): the joint gain there came from interpreting “stand it on its head.” The model still reversed head and tip on several paraphrases. This is an offline semantic-grounding result, not a robot success rate.

## Reproduce

```sh
python -m unittest scripts.test_code_planner
python -m scripts.eval_code_planner
```

Replay uses only the Python standard library and the checked-in `code_planner_cache.json`; no model weights, network, credentials or GPU. To generate a fresh cache, use `python -m scripts.eval_code_planner --fetch --cache PATH` with `OPENAI_API_KEY` set. This makes paid calls with `gpt-4.1-mini-2025-04-14` (temperature 0.4); retrieval and scoring were separate. Fresh results can vary.

## Setup

- **Phrases:** 32 instructions across eight families. “smallest washer” and “longer bolt” are the supplied failure fragments; “Pick up the bolt and stand it on its head” adds an explicit referent to the third supplied fragment. These three are the “Reported-style” slice, not complete log replays. The other 29 are authored paraphrases/extensions. The near-tray selector is also motivated by the [public contestant fixture instructions](https://github.com/lucasucal/reality-check-contestants/blob/8eda78fe605407ff01de3f8d2ab461b2601a3c72/engine/rc_engine/assets/tasks/bolt_and_nut_to_fixture.json), but the single-object benchmark does not reproduce the two-object fixture task. The model-factory repository was unavailable to this environment (404); no raw hidden logs or hidden ground-truth scenes were used.
- **Scenes:** Six seeded scenes per phrase with realistic bolt lengths, nut widths and washer outer diameters; each has the requested part kind and two cross-kind distractors. Candidate IDs and order vary; dimension noise is uniformly bounded by 2 mm and position noise by 3 mm per axis. Gold is set from nominal ranks and explicit target orientations before adding noise, not by running the tested planner. Scene measurements are deliberately separable, with no close ties or perception misclassifications. The model sees the instruction and API only, not measurements, gold labels, scenes, or test-case-specific examples.
- **Planner:** The model emits one Python-shaped selection function. A small AST interpreter accepts assignments, literals and four typed helpers for filtering, ranking, indexing and returning a goal. It never executes arbitrary Python. Invalid source or unavailable candidate ranks fall back to the size rule. “Unspecified” is distinct from an explicit desired orientation; adding an unsolicited orientation also counts as an error.
- **Comparator:** A local measured-size rule (common comparative/superlative immediately followed by bolt/washer/nut, then min/max length for bolts or diameter for washers/nuts). Otherwise it uses the first detection of the first named canonical kind. It does not generate orientation. This is a faithful narrow proxy, **not** the unreleased rule from the main session. The hybrid saves a generation only on plain whole-instruction size matches with an unambiguous measurement.
- **Trials:** Three independent generations per phrase, reused across the six corresponding scenes (96 programs, 576 scored decisions per planner). Repeated scenes and paraphrases are correlated; percentages are descriptive.

## Results

| Planner | Target | Orientation | Both | Both, reported-style | Both, paraphrases/extensions |
|---|---:|---:|---:|---:|---:|
| Size rule | 53.6% | 62.5% | 28.6% | 66.7% | 24.7% |
| Code + size fallback | 96.9% | 87.5% | 84.4% | 100.0% | 82.8% |
| Hybrid | 96.9% | 87.5% | 84.4% | 100.0% | 82.8% |

| Family (72 decisions each) | Size rule: both | Code/hybrid: both |
|---|---:|---:|
| Minimum | 41.7% | 100.0% |
| Comparative | 50.0% | 75.0% |
| Orientation | 0.0% | 75.0% |
| Ordinal | 8.3% | 83.3% |
| Spatial | 66.7% | 100.0% |
| Relative to tray | 62.5% | 91.7% |
| Size + orientation | 0.0% | 50.0% |
| Orientation control (head up) | 0.0% | 100.0% |

- Code joint accuracy across trials: **85.4%, 82.3%, 85.4%**. On the explicit-orientation slice it chose the correct target in 100.0% and the correct orientation in 75.0%; on the composition family specifically, joint accuracy fell to 50.0%.
- **3/96** programs (3.1%) were rejected, all using unsupported `len(ranked) // 2` for “middle diameter”; they produced **18/576** scene fallbacks. Valid programs also made semantic errors. All three generations for “Take the shortest bolt and stand it on its head” selected the right bolt but returned `head_up`; “tip is farther from its head” also spuriously triggered `head_up`.
- Model request median **0.937 s** (0.749–3.011 s). CPU medians in one cache replay: size rule **0.004 ms**, compile **0.060 ms**, execute **0.009 ms**. The hybrid bypassed generation for **2/32** phrases (36/576 decisions) with identical accuracy on this suite. The evaluation reuses generated programs for both variants rather than making hybrid-specific requests.

## Deployment limits and next experiment

The judged entry point and policy are unchanged. At the pinned commit, `PlanContext` carries confidence-ordered `PartEstimate` candidates (class, model label, world position, axis and pose hint). The stereo identity path scores nominal model labels using metric projections, but does not export continuous length/diameter for every candidate; the prototype assumes those measurements. A live adapter needs calibrated metric fields or confidence-aware nominal dimensions, a defined view frame for left/right, and an explicit tie/low-confidence policy. Current `Step` / `PlannedGoal` do not carry requested orientation; emitting `head_down` is not evidence that the controller can safely execute it for an arbitrary placement. Destinations, multiple steps and state-dependent flips are out of scope.

Fresh hosted generation cannot run in an offline judged image. The existing local Qwen backend could be evaluated as a generator with the same contract, but its accuracy and latency here are unknown; caching only helps known instructions. Keep the fast size rule for literal requests. Before integrating free-form generation, compare **grammar-constrained intent** (e.g. `kind=bolt, field=length, rank=1, contact=end_head`) with code and direct part-ID selection, using identical local models and held-out measured scene traces. Canonicalize explicit orientation phrases against physical contact semantics and fall back or abstain when the label is uncertain.

Research that suggests alternatives:

- [ProgPrompt](https://progprompt.github.io/) grounds plans in available actions and object names and adds executable state checks. Here that suggests typed capability checks before accepting a placement, especially for orientation.
- [PICARD](https://arxiv.org/abs/2109.05093) constrains decoding against a grammar rather than rejecting malformed code after generation. Its SQL result does not establish robotics accuracy, but the method fits a tiny typed intent schema and targets the observed syntax failures.
- [VoxPoser](https://voxposer.github.io/) represents spatial constraints as composable value maps over a scene. This is more relevant if relative placement needs geometric reasoning; measured scalar ranking is simpler for the current part-selection problem.
