"""Sensor-only tracking regressions used by the Nav2 adapter."""
import unittest

import numpy as np

from dynamic_avoidance.tracking import (ASSOCIATION_GATE_D2, Track, Tracker,
                                        association_costs, on_arena_wall, segment_scan)


class SegmentationTests(unittest.TestCase):
    def test_filter_only_whole_clusters_on_a_known_wall(self):
        self.assertTrue(on_arena_wall(np.array([[2., -3.69], [2.1, -3.66], [2.2, -3.68]])))
        self.assertTrue(on_arena_wall(np.array([[-1.85, 0.], [-1.86, .1]])))
        self.assertFalse(on_arena_wall(np.array([[2., -3.68], [2.1, -3.4], [2.2, -3.69]])))
        self.assertFalse(on_arena_wall(np.array([[2., -2.], [2.1, -2.], [2.2, -2.]])))

    def groups(self, ranges, adaptive=True):
        return segment_scan(ranges, 0., np.deg2rad(1.), 0.12, 3.5,
                            np.zeros(2), 0., adaptive=adaptive)

    def test_range_aware_breakpoint_splits_near_surfaces(self):
        self.assertEqual(len(self.groups([0.8, 0.88])), 2)
        self.assertEqual(len(self.groups([0.8, 0.88], adaptive=False)), 1)

    def test_range_aware_breakpoint_keeps_sparse_far_returns_together(self):
        self.assertEqual(len(self.groups([3.0, 3.08])), 1)

    def test_missing_beam_keeps_clusters_separate(self):
        self.assertEqual(len(self.groups([3.0, np.inf, 3.0])), 2)

    def test_full_scan_can_join_across_wrap(self):
        distances = np.full(360, np.inf)
        distances[0] = distances[-1] = 1.0
        self.assertEqual(len(self.groups(distances)), 1)


class TrackingTests(unittest.TestCase):
    def test_mahalanobis_gate_follows_uncertainty_direction(self):
        track = Track(np.zeros(4), 0., .19, 1,
                      covariance=np.diag([.04, .0004, .01, .01]))
        costs = association_costs([track], np.array([[.2, 0.], [0., .2]]))[0]
        self.assertLess(costs[0], ASSOCIATION_GATE_D2)
        self.assertGreater(costs[1], ASSOCIATION_GATE_D2)
        self.assertAlmostEqual(costs[0], .04 / .0416)

    def test_association_can_choose_farther_but_statistically_consistent_track(self):
        tracker = Tracker()
        narrow = Track(np.zeros(4), 0., .19, 1,
                       covariance=np.diag([.0001, .0001, .01, .01]))
        broad = Track(np.array([.3, 0., 0., 0.]), 0., .19, 2,
                      covariance=np.diag([.04, .0001, .01, .01]))
        tracker.tracks = [narrow, broad]
        group = np.array([[.05, 0.], [.1, 0.], [.15, 0.]])
        self.assertIs(tracker.update([group], 0.)[0], broad)

    def test_out_of_gate_measurement_creates_new_track(self):
        tracker = Tracker()
        group = np.array([[-.05, 0.], [0., 0.], [.05, 0.]])
        original = tracker.update([group], 0.)[0]
        result = tracker.update([group + [0., 2.]], .1)
        self.assertIsNot(result[0], original)
        self.assertEqual(result[0].identifier, 2)

    def test_one_track_cannot_claim_two_clusters(self):
        tracker = Tracker()
        group = np.array([[-.05, 0.], [0., 0.], [.05, 0.]])
        tracker.update([group], 0.)
        result = tracker.update([group, group + [.15, 0.]], .1)
        self.assertNotEqual(result[0].identifier, result[1].identifier)

    def test_retained_mover_survives_stop_but_not_expiry(self):
        tracker = Tracker()
        for step in range(18):
            x = min(step, 6) * 0.1
            moving = np.array([[x - 0.05, 0.], [x, 0.], [x + 0.05, 0.]])
            static = np.array([[2., 0.], [2., 0.05], [2., 0.1]])
            groups = tracker.update([moving, static], step * 0.2)
            if step == 6:
                original = groups[0]
                self.assertTrue(original.include_in_prediction(False))
        self.assertIs(groups[0], original)
        self.assertFalse(original.moving)
        self.assertFalse(original.include_in_prediction(False))
        self.assertTrue(original.include_in_prediction(True))
        self.assertFalse(groups[1].include_in_prediction(True))
        tracker.update([], 4.1)
        self.assertEqual(tracker.tracks, [])

    def test_single_velocity_spike_does_not_publish_a_mover(self):
        track = Track(np.array([0., 0., 0.65, 0.]), 0., 0.19, 1, hits=4)
        track.covariance = np.eye(4) * 0.01
        track.update_motion_label()
        self.assertFalse(track.moving)
        track.state[2:] = [-0.65, 0.]
        track.update_motion_label()
        self.assertFalse(track.moving)

    def test_consistent_motion_confirms_then_stationary_updates_clear_label(self):
        track = Track(np.array([0., 0., 0.45, 0.]), 0., 0.19, 1, hits=4)
        track.covariance = np.eye(4) * 0.01
        track.update_motion_label()
        track.update_motion_label()
        self.assertTrue(track.moving)
        track.state[2:] = [0.04, 0.]
        for _ in range(4):
            track.update_motion_label()
        self.assertFalse(track.moving)

    def test_mature_track_coasts_and_reacquires_after_lidar_gap(self):
        tracker = Tracker()

        def cluster(x):
            return [np.array([[x - 0.05, 0.], [x, 0.], [x + 0.05, 0.]])]

        for stamp in (0., 0.2, 0.4, 0.6, 0.8):
            track = tracker.update(cluster(stamp * 0.5), stamp)[0]
        self.assertTrue(track.moving)
        before = track.covariance[0, 0]
        tracker.update([], 1.6)
        self.assertEqual(track.last_seen, 0.8)
        self.assertGreater(track.covariance[0, 0], before)
        self.assertGreater(track.state[0], 0.7)
        self.assertIs(tracker.update(cluster(0.9), 1.8)[0], track)
        tracker.update([], 3.81)
        self.assertFalse(tracker.tracks)
