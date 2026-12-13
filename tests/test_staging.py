"""Check confidence labels and refuge handoff independently of ROS."""
import unittest
from unittest.mock import patch

import numpy as np

from dynamic_avoidance.staging import (
    IN_FRONT, IN_LINE, PASSED, CrossingStages, check_crossing, relation_probabilities,
)
from dynamic_avoidance.tracking import Track


def obstacle(identifier, x, y=1.4):
    return Track(np.array([x, y, 0., 0.45]), 1., 0.19, identifier,
                 covariance=np.diag([0.01, 0.01, 0.005, 0.005]), moving=True)


class CrossingStageTests(unittest.TestCase):
    def test_signed_distance_and_uncertainty_determine_all_three_labels(self):
        self.assertGreater(relation_probabilities(0.60, 0.10, 0.36)[IN_FRONT], 0.90)
        self.assertGreater(relation_probabilities(0.00, 0.10, 0.36)[IN_LINE], 0.90)
        self.assertGreater(relation_probabilities(-0.60, 0.10, 0.36)[PASSED], 0.90)
        self.assertLess(max(relation_probabilities(0.35, 0.20, 0.36).values()), 0.90)

    def test_handoff_waits_until_a_safe_gap_after_passed(self):
        stages = CrossingStages()
        tracks = [obstacle(1, 1.10), obstacle(2, 2.50)]
        before = stages.update(0.10, 0., 0., 1., tracks, 15.)
        self.assertEqual(before.label, IN_FRONT)
        self.assertTrue(before.transition)
        self.assertEqual(before.active_id, 1)
        self.assertFalse(stages.update(0.10, 0., 0., 1., tracks, 15.).transition)
        inline = stages.update(1.10, 0., 0.22, 1., tracks, 15.)
        self.assertEqual(inline.label, IN_LINE)
        self.assertGreaterEqual(inline.confidence, 0.90)
        passed = stages.update(1.62, 0., 0.1, 1., tracks, 15.)
        self.assertEqual(passed.label, PASSED)
        self.assertEqual(passed.active_id, 1)
        following = stages.update(1.80, 0., 0., 1., tracks, 15.)
        self.assertEqual((following.label, following.active_id), (IN_FRONT, 2))
        self.assertGreaterEqual(following.confidence, 0.90)
        self.assertTrue(following.transition)
        self.assertEqual(following.previous_id, 1)
        self.assertAlmostEqual(following.previous_dx_m, -0.70)

    def test_cannot_declare_passed_after_an_unobserved_track_disappears(self):
        stages = CrossingStages()
        first = obstacle(1, 1.1)
        stages.update(0.10, 0., 0., 1., [first], 15.)
        lost = stages.update(1.80, 0., 0., 2., [], 15.)
        self.assertEqual(lost.label, IN_FRONT)
        self.assertFalse(lost.transition)
        self.assertGreaterEqual(lost.limit_x, 1.8)
        self.assertIn('window closed', lost.reason)

    def test_adjacent_overlapping_sweeps_block_crossing_commitment(self):
        tracks = [obstacle(1, 1.10), obstacle(2, 1.85)]
        result = CrossingStages().update(0.45, 0., 0.1, 1., tracks, 15.)
        self.assertLess(result.gap_m, 0.0)
        self.assertEqual(result.reason, 'wait before sweep')
        self.assertLess(result.limit_x, 1.1)

    def test_disappearing_next_sweep_is_retained_as_unverified(self):
        stages = CrossingStages()
        tracks = [obstacle(1, 1.10), obstacle(2, 1.85)]
        stages.update(0.45, 0., 0., 1., tracks, 15.)
        result = stages.update(0.45, 0., 0., 1.2, tracks[:1], 15.)
        self.assertEqual(result.next_id, 2)
        self.assertEqual(result.reason, 'wait before sweep')

    def test_faster_crossing_is_reserved_only_after_braking(self):
        stages = CrossingStages()
        first = obstacle(1, 1.10)
        with patch('dynamic_avoidance.staging.check_crossing',
                   side_effect=['predicted footprint overlap', 'clear']) as rollout:
            braking = stages.update(0.50, 0., 0.22, 1., [first], 15.)
            self.assertIsNone(braking.crossing_speed_mps)
            self.assertIn('braking', braking.speed_checks)
            rollout.assert_not_called()
            crossing = stages.update(0.50, 0., 0., 1., [first], 15.)
            self.assertEqual(crossing.crossing_speed_mps, 0.30)
            self.assertEqual([call.args[-1] for call in rollout.call_args_list], [0.22, 0.30])
            self.assertIn('predicted footprint overlap', crossing.speed_checks)

    def test_rollout_accounts_for_acceleration_and_room_to_brake(self):
        self.assertEqual(check_crossing(0., 0., 1.5, 2., 0., [], 0.22),
                         'cannot clear sweep and brake in forecast horizon')
        self.assertEqual(check_crossing(0., 0., 1.5, 2., 0., [], 0.35), 'clear')
        self.assertEqual(check_crossing(0., 0.45, 0.1, 0.2, 0., [], 0.45),
                         'insufficient braking room beyond sweep')

    def test_alignment_keeps_the_crossing_window_open(self):
        stages = CrossingStages()
        first, second = obstacle(1, 1.10), obstacle(2, 2.50)
        with patch('dynamic_avoidance.staging.check_crossing', return_value='clear'):
            before = stages.update(0.50, 0., 0., 1., [first, second], 15.)
            inline = stages.update(1.10, 0., 0.22, 1., [first, second], 15.)
        self.assertEqual((before.label, inline.label), (IN_FRONT, IN_LINE))
        self.assertEqual(inline.crossing_speed_mps, before.crossing_speed_mps)
        self.assertIsNone(before.limit_x)
        self.assertGreater(inline.limit_x, 1.10)

    def test_newly_visible_nearer_sweep_takes_over_on_approach(self):
        stages = CrossingStages()
        near, far = obstacle(1, 1.30), obstacle(2, 2.50)
        with patch('dynamic_avoidance.staging.check_crossing', return_value='blocked'):
            first = stages.update(0.25, 0., 0.20, 1., [far], 15.)
            updated = stages.update(0.45, 0., 0.20, 1., [near, far], 15.)
        self.assertEqual(first.active_id, 2)
        self.assertEqual((updated.active_id, updated.label), (1, IN_FRONT))
        self.assertTrue(updated.transition)
        self.assertLess(updated.limit_x, first.limit_x)

    def test_does_not_retarget_too_late_to_brake(self):
        stages = CrossingStages()
        near, far = obstacle(1, 1.30), obstacle(2, 2.50)
        with patch('dynamic_avoidance.staging.check_crossing', return_value='clear'):
            first = stages.update(0.25, 0., 0., 1., [far], 15.)
            updated = stages.update(0.86, 0., 0.22, 1., [near, far], 15.)
        self.assertEqual(first.crossing_speed_mps, 0.22)
        self.assertEqual(updated.active_id, 2)

    def test_overlapping_boundary_is_not_applied_inside_a_crossing(self):
        stages = CrossingStages()
        first, second = obstacle(1, 1.10), obstacle(2, 2.50)
        overlap = obstacle(2, 1.55)
        with patch('dynamic_avoidance.staging.check_crossing', return_value='clear'):
            before = stages.update(0.50, 0., 0., 1., [first, second], 15.)
            inline = stages.update(1.10, 0., 0.22, 1., [first, overlap], 15.)
        self.assertIsNone(before.limit_x)
        self.assertEqual(inline.label, IN_LINE)
        self.assertLess(inline.gap_m, 0.)
        self.assertIsNone(inline.limit_x)
        self.assertEqual(inline.crossing_speed_mps, before.crossing_speed_mps)

    def test_new_scan_can_revoke_and_reopen_crossing_inside_sweep(self):
        stages = CrossingStages()
        first, second = obstacle(1, 1.10), obstacle(2, 2.50)
        with patch('dynamic_avoidance.staging.check_crossing', return_value='clear'):
            initial = stages.update(0.50, 0., 0., 1., [first, second], 15.)
        with patch('dynamic_avoidance.staging.check_crossing',
                   return_value='predicted footprint overlap with track 1 at +0.1s'):
            blocked = stages.update(1.10, 0., 0.22, 1., [first, second], 15.)
        self.assertIsNotNone(initial.crossing_speed_mps)
        self.assertEqual(blocked.label, IN_LINE)
        self.assertIsNone(blocked.crossing_speed_mps)
        self.assertIn('window closed', blocked.reason)
        self.assertIn('track 1 at +0.1s', blocked.speed_checks)
        self.assertGreater(blocked.limit_x, 1.10)
        with patch('dynamic_avoidance.staging.check_crossing', return_value='clear'):
            holding = stages.update(1.10, 0., 0., 1., [first, second], 15., dwb_holding=True)
            reopened = stages.update(1.10, 0., 0., 1., [first, second], 15.)
        self.assertIn('DWB holding', holding.reason)
        self.assertEqual(reopened.reason, 'crossing window open')

    def test_clear_forward_rollout_is_rejected_when_midcrossing_braking_is_unsafe(self):
        with patch('dynamic_avoidance.staging.check_braking_hold',
                   return_value='braking fallback overlaps track 9 at +3.1s') as fallback:
            outcome = check_crossing(0., 0., 1.30, 2., 0., [], 0.38, entry_x=0.70)
        self.assertEqual(outcome, 'braking fallback overlaps track 9 at +3.1s')
        self.assertGreaterEqual(fallback.call_args.args[0], 1.0)
