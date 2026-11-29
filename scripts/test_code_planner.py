import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.compare_hidden_resolver import associate, score_resolver_steps, typed_choice
from scripts.eval_code_planner import FAMILIES, SCENES, scene
from scripts.eval_local_code_planner import sha256_file
from vlm_local.code_planner import Goal, Part, ProgramError, compile_program, size_rule, with_fallback
from vlm_local.intent_planner import compile_intent, ground_orientation


class CodePlannerTest(unittest.TestCase):
    def setUp(self):
        self.parts = (
            Part("P6", "bolt", 70, 24, 50, 75),
            Part("P9", "washer", 62, 62, 150, 150),
            Part("P2", "bolt", 50, 16, 70, 100),
            Part("P1", "washer", 36, 36, 150, 65),
            Part("P7", "washer", 50, 50, 150, 105),
        )

    def test_size_rule_uses_measurements_and_conservative_shortcut(self):
        smallest = size_rule("Put the smallest washer in the tray.", self.parts)
        self.assertEqual(smallest.goal, Goal("P1"))
        self.assertTrue(smallest.confident)
        self.assertEqual(size_rule("longer bolt", self.parts).goal, Goal("P6"))
        self.assertEqual(size_rule("shortest bolt", self.parts).goal, Goal("P2"))
        self.assertFalse(size_rule("second largest washer", self.parts).confident)
        self.assertFalse(size_rule("stand the shorter bolt on its head", self.parts).confident)
        self.assertFalse(size_rule("shortest bolt", (*self.parts, Part("P8", "bolt", 50, 16, 90, 75))).confident)

    def test_program_returns_ordinal_and_orientation_independent_of_order(self):
        ordinal = compile_program(
            '```python\ndef plan():\n    ranked = rank(by_type("washer"), "diameter_mm", True)\n'
            '    return select(at(ranked, 1), "unspecified")\n```'
        )
        pose = compile_program(
            'def plan():\n    return select(at(rank(by_type("bolt"), "length_mm", False), 0), "head_down")'
        )
        for parts in (self.parts, self.parts[::-1]):
            self.assertEqual(ordinal(parts, (0, 0)), Goal("P7"))
            self.assertEqual(pose(parts, (0, 0)), Goal("P2", "head_down"))

    def test_tray_relation_uses_current_scene(self):
        program = compile_program(
            'def plan():\n    return select(at(rank(by_type("bolt"), "tray_distance", False), 0), "unspecified")'
        )
        self.assertEqual(program(self.parts, (50, 75)), Goal("P6"))
        self.assertEqual(program(self.parts, (70, 100)), Goal("P2"))

    def test_invalid_code_is_rejected(self):
        for source in (
            'import os\ndef plan():\n    return "P1"',
            'def plan():\n    return object.__class__',
            'def plan():\n    return by_type("bolt")[0]',
            'def plan():\n    return rank([], "left_mm", True)',
            'def plan():\n    return plan()',
            'def plan(x):\n    return "P1"',
            'def plan():\n    while True: pass\n    return "P1"',
        ):
            with self.subTest(source=source), self.assertRaises(ProgramError):
                compile_program(source)

    def test_invalid_goals_and_missing_candidates_fall_back(self):
        baseline = size_rule("smallest washer", self.parts)
        for source in (
            'def plan():\n    return "P2"',
            'def plan():\n    return select(at(by_type("nut"), 0), "unspecified")',
            'def plan():\n    return select(at(by_type("washer"), 0), "head_down")',
        ):
            with self.subTest(source=source):
                result = with_fallback(compile_program(source), self.parts, (0, 0), baseline)
                self.assertEqual(result, (Goal("P1"), True))
        self.assertEqual(with_fallback(None, self.parts, (0, 0), baseline), (Goal("P1"), True))

    def test_scenes_vary_target_ids_and_include_matching_distractors(self):
        for family in FAMILIES:
            target_ids = set()
            for seed in range(SCENES):
                parts, _, expected = scene(family, seed)
                candidate = next(part for part in parts if part.id == expected.part)
                self.assertEqual(candidate.kind, family.kind)
                self.assertEqual(sum(part.kind == family.kind for part in parts), family.count)
                target_ids.add(expected.part)
            self.assertGreater(len(target_ids), 1)

    def test_contact_grounding_uses_physical_support_instead_of_head_tip_mentions(self):
        for phrase, expected in (
            ("Stand the shortest bolt on its head.", "head_down"),
            ("Set the bolt with the tip pointing down.", "head_up"),
            ("Use the bolt whose tip is farthest from its head.", "unspecified"),
            ("Do not put the bolt on its head.", "unspecified"),
            ("Stand the bolt on its head with its head up.", "unspecified"),
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(ground_orientation(phrase, Goal("P6"), self.parts), Goal("P6", expected))
        self.assertEqual(ground_orientation("stand it on its head", Goal("P9"), self.parts), Goal("P9"))

    def test_direction_cues_override_an_opposite_proposal(self):
        for end in ("head", "tip"):
            for verb in ("", " points", " pointing", " faces", " facing"):
                for direction in ("up", "down"):
                    with self.subTest(end=end, verb=verb, direction=direction):
                        expected = "head_up" if (end == "head") == (direction == "up") else "head_down"
                        opposite = "head_down" if expected == "head_up" else "head_up"
                        result = ground_orientation(f"Place the bolt so its {end}{verb} {direction}.",
                                                    Goal("P6", opposite), self.parts)
                        self.assertEqual(result, Goal("P6", expected))

    def test_intent_executor_validates_fields_and_resolves_the_middle_candidate(self):
        intent = {"kind": "washer", "field": "size", "pick": "median", "support": "not_requested"}
        program = compile_intent(json.dumps(intent))
        self.assertEqual(program(self.parts, (0, 0)), Goal("P7"))
        self.assertEqual(program(self.parts[::-1], (0, 0)), Goal("P7"))
        for update in ({"pick": 1}, {"support": "head_end"}, {"part": "P9"}):
            with self.subTest(update=update), self.assertRaises(ProgramError):
                compile_intent(json.dumps(intent | update))

    def test_local_weight_hash_matches_sha256_across_chunks(self):
        data = b"planner-weight" * 100_000
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / "weights"
            weights.write_bytes(data)
            self.assertEqual(sha256_file(weights), hashlib.sha256(data).hexdigest())

    def test_hidden_replay_requires_a_comparison_but_allows_one_size_view(self):
        intent = json.dumps({"kind": "bolt", "field": "size", "pick": "max", "support": "tip_end"})
        row = {"instruction": "Stand the longer bolt on its head.", "tray": [0, 0], "candidates": {
            "P1": {"kind": "bolt", "xy": [0, 0], "extents_m": {"length": {"left": 0.05}}},
            "P2": {"kind": "nut", "xy": [0, 0], "extents_m": {"length": {"right": 0.07}}},
        }}
        no_comparison = (None, None, "unavailable size ranking")
        self.assertEqual(typed_choice(row, intent), no_comparison)
        row["candidates"]["P2"]["kind"] = "bolt"
        self.assertEqual(typed_choice(row, intent), ("P2", "head_down", None))
        row["candidates"]["P2"]["extents_m"] = {}
        self.assertEqual(typed_choice(row, intent), no_comparison)

    def test_hidden_replay_scoring_does_not_match_outside_the_part_footprint(self):
        truth = {"small": {"xy": [0, 0], "footprint": 0.02},
                 "large": {"xy": [0, 0.10], "footprint": 0.03}}
        self.assertEqual(associate([0, 0.01], truth), "small")
        self.assertIsNone(associate([0, 0.05], truth))

    def test_hidden_replay_maps_positive_cell_y_to_the_left(self):
        row = {"instruction": "Pick a nut.", "tray": [0, 0], "candidates": {
            "P1": {"kind": "nut", "xy": [0.7, -0.1], "extents_m": {}},
            "P2": {"kind": "nut", "xy": [0.8, 0.1], "extents_m": {}},
        }}
        for direction, expected in (("min", "P2"), ("max", "P1")):
            source = json.dumps({"kind": "nut", "field": "left_mm", "pick": direction, "support": "not_requested"})
            self.assertEqual(typed_choice(row, source), (expected, "unspecified", None))

    def test_hidden_replay_h06_requires_both_nut_targets(self):
        row = {
            "task": "h06", "expected": ["nut_a", "nut_b"],
            "candidates": {"P1": {"truth": "nut_a"}, "P2": {"truth": "nut_b"}},
            "resolver": [{"before": "P1", "after": "P1"}, {"before": "P?", "after": "P?"}],
        }
        steps, correct, injected_correct = score_resolver_steps(row, 0)
        self.assertEqual([s["correct"] for s in steps], [True, False])
        self.assertFalse(correct)
        self.assertFalse(injected_correct)
        row["resolver"][1]["after"] = "P2"
        self.assertEqual(score_resolver_steps(row, 0)[1:], (True, False))


if __name__ == "__main__":
    unittest.main()
