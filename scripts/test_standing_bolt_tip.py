import os
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from vlm_local.classical.kinematics import HOME_Q, active_embodiment
from vlm_local.classical.planner import EpisodeController, _standing_bolt_for_tip
from vlm_local.classical.scene_interface import FASTENER_GEOM, PartEstimate, SceneEstimate, in_reachable_table


class StandingBoltTipTest(unittest.TestCase):
    def setUp(self):
        self.bolt = PartEstimate(
            "bolt", "bolt_m30x100", np.array([0.60, -0.25, 0.061]),
            np.array([0.0, 0.0, -1.0]), 0.0, 0.9,
            pose_hint="standing", extra={"views": ["left", "right"]},
        )
        self.geom = FASTENER_GEOM[self.bolt.raw_kind]
        self.ctrl = EpisodeController.__new__(EpisodeController)
        self.ctrl.scene = SceneEstimate([self.bolt], {}, 0.0, np.array([0.60, 0.12]))
        self.ctrl.proprio = {"ee_rot": np.eye(3)}
        self.ctrl.q_target = HOME_Q.copy()
        self.ctrl.ik = Mock()
        self.ctrl.ik.solve.return_value = SimpleNamespace(converged=True, clearance_pen=0.0, q=HOME_Q)

    def test_only_clear_stereo_upright_bolts_are_eligible(self):
        self.assertTrue(_standing_bolt_for_tip(self.bolt, self.bolt.raw_kind))
        for change in (
            {"pose_hint": "leaning"}, {"pose_hint": "lying"}, {"confidence": 0.64},
            {"axis": -self.bolt.axis}, {"extra": {"views": ["right"]}},
            {"extra": {"views": ["left", "right"], "occluded": True}},
            {"raw_kind": "bolt_m16x50"},
        ):
            with self.subTest(change=change):
                self.assertFalse(_standing_bolt_for_tip(replace(self.bolt, **change), self.bolt.raw_kind))

    def test_path_sweeps_the_shank_and_avoids_fixture(self):
        with patch("vlm_local.classical.planner.safety_configuration_ok", return_value=True):
            high, pre, end, rot = self.ctrl._standing_bolt_tip_path(self.bolt, self.geom)
        np.testing.assert_allclose(high[:2], pre[:2])
        np.testing.assert_allclose(end[:2] - self.bolt.position[:2],
                                   (0.035 / 0.055) * (self.bolt.position[:2] - pre[:2]))
        np.testing.assert_allclose(rot[:, 2], [0.0, 0.0, -1.0])
        direction = (end[:2] - self.bolt.position[:2]) / 0.035
        fall = self.geom["length"] + self.geom["head_height"]
        landing = self.bolt.position[:2] + fall * direction
        self.assertGreater(min(self.ctrl.scene.fixture_distance(p)
                               for p in np.linspace(pre[:2], landing, 12)), 0.06)
        pad = active_embodiment.get().gripper.pad_tip_closed
        self.assertAlmostEqual(pre[2] - pad, self.bolt.position[2] - self.geom["tip_x"] - 0.016)
        self.assertEqual(self.ctrl.ik.solve.call_count, 4)

    def test_blocked_or_untrusted_scene_rejects_before_ik(self):
        self.ctrl.scene.fixture_confidence = 0.59
        self.assertIsNone(self.ctrl._standing_bolt_tip_path(self.bolt, self.geom))
        self.ctrl.scene.fixture_confidence = 1.0
        self.ctrl.scene.fixture_xy = self.bolt.position[:2]
        self.assertIsNone(self.ctrl._standing_bolt_tip_path(self.bolt, self.geom))
        self.ctrl.ik.solve.assert_not_called()

    def test_nearby_part_blocks_sweep(self):
        neighbor = replace(self.bolt, position=self.bolt.position + [0.0, 0.05, 0.0])
        self.ctrl.scene.parts.append(neighbor)
        self.assertIsNone(self.ctrl._standing_bolt_tip_path(self.bolt, self.geom))
        self.ctrl.ik.solve.assert_not_called()

    def test_tip_keeps_landing_inside_target_search(self):
        self.bolt.position[:] = [active_embodiment.get().spawn_x[1] - 0.01, -0.20, 0.061]
        self.ctrl.scene.fixture_distance = Mock(return_value=0.20)
        with patch("vlm_local.classical.planner.safety_configuration_ok", return_value=True):
            _, _, end, _ = self.ctrl._standing_bolt_tip_path(self.bolt, self.geom)
        direction = (end[:2] - self.bolt.position[:2]) / 0.035
        landing_offset = 0.5 * (self.geom["length"] + self.geom["head_height"]) + 0.035
        self.assertTrue(in_reachable_table(np.r_[self.bolt.position[:2] + landing_offset * direction, 0.023]))

    def test_no_motion_when_ik_is_unsafe(self):
        with patch("vlm_local.classical.planner.safety_configuration_ok", return_value=False):
            motion = self.ctrl._tip_standing_bolt(self.bolt, self.geom)
            with self.assertRaises(StopIteration) as stopped:
                next(motion)
        self.assertIs(stopped.exception.value, False)

    def test_reobserves_after_tip_and_keeps_existing_grasp_and_fallback(self):
        goal = SimpleNamespace(part_model=self.bolt.raw_kind, seat_id="bore_m16")
        flat = replace(self.bolt, pose_hint="lying", axis=np.array([1.0, 0.0, 0.0]))
        for flag, initial, tip_ok, tip_calls, unlean_calls, observations in (
            ("1", self.bolt, True, 1, 0, 2),
            ("1", self.bolt, False, 1, 1, 2),
            ("0", self.bolt, True, 0, 1, 2),
            ("1", flat, True, 0, 0, 1),
        ):
            with self.subTest(flag=flag, pose=initial.pose_hint, tip_ok=tip_ok):
                def tip(*_args):
                    yield from ()
                    return tip_ok

                self.ctrl.tracker = Mock()
                self.ctrl.tracker.filtered_part.side_effect = [initial, initial, flat]
                self.ctrl._get_filtered_fixture = Mock(return_value=({}, 0.0, np.zeros(2)))
                self.ctrl._observe_target = Mock(side_effect=lambda *a, **kw: iter(()))
                self.ctrl._tip_standing_bolt = Mock(side_effect=tip)
                self.ctrl._unlean_bolt = Mock(side_effect=lambda *a: iter(()))
                self.ctrl._hover_and_descend_with_nudge_watch = Mock(side_effect=StopTestAtGrasp)
                with patch.dict(os.environ, {"RC_UPRIGHT_GRASP": flag}), self.assertRaises(StopTestAtGrasp):
                    next(self.ctrl._execute_bolt_hole_goal(goal))
                self.assertEqual(self.ctrl._tip_standing_bolt.call_count, tip_calls)
                self.assertEqual(self.ctrl._unlean_bolt.call_count, unlean_calls)
                self.assertEqual(self.ctrl._observe_target.call_count, observations)
                self.ctrl._hover_and_descend_with_nudge_watch.assert_called_once_with(
                    goal, self.ctrl._compute_lying_m16_grasp, attempt=0,
                )


class StopTestAtGrasp(Exception):
    pass
