"""Check confidence labels and refuge handoff independently of ROS."""
import unittest
from unittest.mock import patch

import numpy as np

from dynamic_avoidance.staging import (
    IN_FRONT, IN_LINE, PASSED, CrossingStages, RolloutRisk, blocking_track,
    check_stop, check_crossing, relation_probabilities,
)
from dynamic_avoidance.tracking import Track, process_covariance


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

    def test_overlapping_obstacle_still_blocks_a_real_collision(self):
        tracks = [obstacle(1, 1.10), obstacle(2, 1.85)]
        result = CrossingStages().update(0.45, 0., 0.1, 1., tracks, 15.)
        self.assertLess(result.gap_m, 0.0)
        self.assertIsNotNone(result.crossing_speed_mps)
        self.assertEqual(len(result.speed_checks.split(' | ')), 5)
        tracks[1].state[1:] = [0., 0., 0.]
        blocked = CrossingStages().update(0.45, 0., 0.1, 1., tracks, 15.)
        self.assertIsNone(blocked.crossing_speed_mps)
        self.assertIn('track 2', blocked.speed_checks)

    def test_overlapping_lanes_do_not_extend_the_required_crossing(self):
        # Clearing all four by 6 s would be impossible even at 0.45 m/s.
        tracks = [obstacle(i, 1.1 + 0.9 * i) for i in range(4)]
        result = CrossingStages().update(0.6, 0., 0.22, 1., tracks, 15.)
        self.assertLess(result.gap_m, 0.)
        self.assertEqual(result.crossing_speed_mps, 0.45)
        self.assertNotIn('forecast horizon', result.speed_checks)

    def test_shared_forecasts_are_discarded_after_each_scan(self):
        track = obstacle(1, 1.10)
        stages = CrossingStages()
        with patch.object(track, 'forecast', wraps=track.forecast) as forecast:
            stages.update(0.5, 0., 0.22, 1., [track], 15.)
            times = [call.args[0] for call in forecast.call_args_list]
            self.assertEqual(len(times), len(set(times)))
            track.state[1:] = [0., 0., 0.]
            self.assertIsNone(stages.update(0.5, 0., 0.22, 1.2, [track], 15.).crossing_speed_mps)

    def test_disappearing_next_sweep_is_retained_as_unverified(self):
        stages = CrossingStages()
        tracks = [obstacle(1, 1.10), obstacle(2, 1.85)]
        stages.update(0.45, 0., 0., 1., tracks, 15.)
        result = stages.update(0.45, 0., 0., 1.2, tracks[:1], 15.)
        self.assertEqual(result.next_id, 2)
        self.assertEqual(result.reason, 'wait before sweep')

    def test_compare_every_speed_on_approach_without_stopping_first(self):
        stages = CrossingStages()
        first = obstacle(1, 1.10)
        with patch('dynamic_avoidance.staging.check_crossing',
                   side_effect=['predicted footprint overlap', 'clear', 'clear', 'clear']) as rollout:
            crossing = stages.update(0.10, 0., 0.22, 1., [first], 15.)
            self.assertEqual(crossing.crossing_speed_mps, 0.45)
            self.assertIn('0.00: clear reward=', crossing.speed_checks)
            self.assertEqual([call.args[-1] for call in rollout.call_args_list],
                             [0.22, 0.30, 0.38, 0.45])
            self.assertIn('predicted footprint overlap', crossing.speed_checks)

    def test_process_noise_matches_predictive_critic(self):
        # The shared CV fallback on main is 0.10. IMM supplies its own density.
        self.assertAlmostEqual(process_covariance(2.)[0, 0], 0.10 * 8 / 3)
        self.assertAlmostEqual(process_covariance(2.)[3, 3], 0.10 * 2)
        self.assertAlmostEqual(process_covariance(2., 0.02)[0, 0], 0.02 * 8 / 3)
        self.assertAlmostEqual(process_covariance(2., 0.02)[3, 3], 0.02 * 2)

    def test_near_uncertainty_blocks_far_uncertainty_only_scores(self):
        track = obstacle(1, 0.50, 0.)
        track.state[3] = 0.
        risk = RolloutRisk()
        self.assertIs(blocking_track((0., 0.), [track], 0.8, velocity=0., risk=risk), track)
        self.assertIn('covariance', risk.blocked_by)
        risk = RolloutRisk()
        self.assertIsNone(blocking_track((0., 0.), [track], 0.9, velocity=0., risk=risk))
        self.assertGreater(risk.cost, 0.)
        for x in (0.10, 0.16):
            self.assertIs(blocking_track((x, 0.), [track], 3., velocity=0.22), track)

    def test_stopping_predicts_impact_after_braking(self):
        incoming = obstacle(7, 0.10, -1.1)
        self.assertIsNone(blocking_track((0., 0.), [incoming], 0., velocity=0.22))
        self.assertIn('track 7', check_stop(0., 0.22, 0., [incoming]))
        result = CrossingStages().update(0., 0., 0.22, 1., [incoming], 15.)
        self.assertIn('0.00: stop overlaps track 7', result.speed_checks)
        self.assertIn('0.22: predicted footprint overlap', result.speed_checks)
        self.assertEqual(result.crossing_speed_mps, 0.45)
        self.assertGreater(result.limit_x, 0.10)

    def test_rear_risk_depends_on_candidate_relative_velocity(self):
        rear = obstacle(3, -0.80, 0.)
        rear.state[2:] = [0.15, 0.]
        moving, stopped = RolloutRisk(), RolloutRisk()
        self.assertIsNone(blocking_track((0., 0.), [rear], 2., velocity=0.30, risk=moving))
        self.assertEqual(moving.cost, 0.)
        self.assertIsNone(check_stop(0., 0., 0., [rear], risk=stopped))
        self.assertGreater(stopped.cost, 0.)
        self.assertIs(blocking_track((0., 0.), [rear], 3., velocity=0.30), rear)

    def test_unsafe_stop_does_not_release_uncommitted_approach(self):
        stages = CrossingStages()
        first = obstacle(1, 1.10)
        with patch('dynamic_avoidance.staging.check_crossing', return_value='blocked'), \
                patch('dynamic_avoidance.staging.check_stop', return_value='unsafe'):
            before = stages.update(0.51, 0., 0.10, 1., [first], 15.)
            first.state[0] += 0.14
            after = stages.update(0.51, 0., 0., 1., [first], 15.)
            self.assertEqual(before.limit_x, 0.51)
            self.assertEqual(after.limit_x, before.limit_x)

    def test_best_feasible_crossing_outranks_waiting(self):
        costs = {0.22: .05, 0.30: .04, 0.38: .001, 0.45: .03}

        def forecast(*args, risk, **kwargs):
            risk.cost = costs[args[-1]]
            return 'clear'

        with patch('dynamic_avoidance.staging.check_crossing', side_effect=forecast):
            tracks = [obstacle(1, 1.10)]
            selected = CrossingStages().update(0.1, 0., 0.22, 1., tracks, 15.)
            self.assertEqual(selected.crossing_speed_mps, 0.38)
            costs[0.38] = .06
            faster = CrossingStages().update(0.1, 0., 0.22, 1., tracks, 15.)
            self.assertEqual(faster.crossing_speed_mps, 0.45)

    def test_reidentified_obstacle_behind_cannot_replace_forward_target(self):
        # Geometry from the 31.6 s scan: track 24's inflated band reaches the
        # robot, but its center and physical footprint are already behind.
        stages = CrossingStages()
        front = obstacle(18, 3.613, 0.883)
        front.state[2:] = [-0.09, 1.073]
        rear = obstacle(24, 2.599, 1.231)
        rear.state[2:] = [0.02, -0.114]
        stages.update(3.048, 0., 0., 1., [front], 15.)
        for others in ([rear], []):
            result = stages.update(3.048, 0., 0., 1., [front, *others], 15.)
            self.assertEqual(result.active_id, 18)
            self.assertEqual(len(result.speed_checks.split(' | ')), 5)

    def test_passed_handoff_scores_already_inline_target_in_same_scan(self):
        stages = CrossingStages()
        first, second = obstacle(1, 1.10), obstacle(2, 1.85)
        stages.update(0.45, 0., 0.1, 1., [first, second], 15.)
        result = stages.update(1.80, 0., 0.22, 1., [first, second], 15.)
        self.assertEqual(result.previous_id, 1)
        self.assertEqual((result.active_id, result.label), (2, IN_LINE))
        self.assertEqual(len(result.speed_checks.split(' | ')), 5)
        self.assertIsNotNone(result.crossing_speed_mps)
        again = stages.update(1.82, 0., 0.22, 1., [second], 15.)
        self.assertEqual(again.active_id, 2)
        self.assertEqual(len(again.speed_checks.split(' | ')), 5)

    def test_lost_passed_id_cannot_freeze_speed_selection(self):
        stages = CrossingStages()
        first, second = obstacle(1, 1.10), obstacle(2, 2.50)
        stages.update(0.20, 0., 0.22, 1., [first, second], 15.)
        passed = stages.update(1.62, 0., 0.22, 1., [first, second], 15.)
        self.assertEqual(passed.label, PASSED)
        self.assertEqual(len(passed.speed_checks.split(' | ')), 5)
        following = stages.update(1.63, 0., 0.22, 1., [second], 15.)
        self.assertEqual(following.active_id, 2)
        self.assertEqual(len(following.speed_checks.split(' | ')), 5)

    def test_lost_inline_id_releases_after_crossing_its_saved_exit(self):
        stages = CrossingStages()
        first, third = obstacle(9, 2.844), obstacle(10, 3.681)
        inline = stages.update(2.80, 0., 0.45, 1., [first, third], 15.)
        self.assertEqual((inline.active_id, inline.label), (9, IN_LINE))
        third.last_seen = 2.
        result = stages.update(3.468, 0., 0.45, 2., [third], 15.)
        self.assertEqual((result.previous_id, result.active_id), (9, 10))
        self.assertEqual(result.crossing_speed_mps, 0.45)
        self.assertNotIn('stale', result.speed_checks)

    def test_reacquire_the_lane_even_with_a_reserved_speed(self):
        stages = CrossingStages()
        old = obstacle(9, 2.844)
        original = stages.update(2.80, 0., 0.45, 1., [old], 15.)
        self.assertIsNotNone(original.crossing_speed_mps)
        fresh = obstacle(1, 3.024)
        fresh.last_seen = 1.8
        result = stages.update(2.92, 0., 0.45, 1.8, [old, fresh], 15.)
        self.assertEqual(result.active_id, 1)
        self.assertEqual(result.crossing_speed_mps, 0.45)

    def test_rollout_accounts_for_acceleration_and_room_to_brake(self):
        self.assertEqual(check_crossing(0., 0., 1.5, 2., 0., [], 0.22),
                         'cannot clear sweep and brake in forecast horizon')
        self.assertEqual(check_crossing(0., 0., 1.5, 2., 0., [], 0.35), 'clear')
        self.assertEqual(check_crossing(0., 0.45, 0.1, 0.2, 0., [], 0.45),
                         'insufficient braking room beyond sweep')

    def test_braking_can_finish_in_a_four_centimetre_gap(self):
        samples = []

        def sample(point, tracks, lead, *, velocity, risk):
            samples.append((point[0], velocity))

        with patch('dynamic_avoidance.staging.blocking_track', side_effect=sample):
            outcome = check_crossing(0., 0.45, 0.89, 0.93, 0., [], 0.45)
        self.assertEqual(outcome, 'clear')
        self.assertTrue(any(x < 0.89 and v < 0.45 for x, v in samples))
        self.assertTrue(0.89 <= samples[-1][0] <= 0.93)
        self.assertAlmostEqual(samples[-1][1], 0.)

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
        self.assertEqual(first.crossing_speed_mps, 0.45)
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
        self.assertGreater(inline.limit_x, overlap.state[0] + overlap.radius)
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

    def test_no_forced_return_to_cruise_when_stop_is_unsafe_inside_sweep(self):
        stages = CrossingStages()
        tracks = [obstacle(32, 9.23)]
        stages.update(8.65, 0., 0.45, 1., tracks, 15.)
        with patch('dynamic_avoidance.staging.check_crossing', return_value='blocked'), \
             patch('dynamic_avoidance.staging.check_stop', return_value='unsafe'):
            result = stages.update(9.23, 0., 0.45, 1., tracks, 15.)
            self.assertIsNone(result.crossing_speed_mps)
            self.assertEqual(result.dwb_speed_cap_mps, 0.45)
            slower = stages.update(9.27, 0., 0.35, 1., tracks, 15.)
            self.assertEqual(slower.dwb_speed_cap_mps, 0.35)
            lost = stages.update(9.30, 0., 0.35, 2., [], 15.)
            self.assertIsNone(lost.dwb_speed_cap_mps)

    def test_only_stop_candidate_brakes_and_waits_mid_route(self):
        with patch('dynamic_avoidance.staging.check_stop', return_value=None) as stop:
            result = CrossingStages().update(0.50, 0., 0.22, 1., [obstacle(1, 1.10)], 15.)
        stop.assert_called_once()
        self.assertEqual(result.speed_checks.count('clear reward='), 5)
