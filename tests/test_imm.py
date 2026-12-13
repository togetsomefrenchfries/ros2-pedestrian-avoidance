import math
import unittest

import numpy as np

from dynamic_avoidance.imm import circle_center
from dynamic_avoidance.tracking import Tracker

SCAN_S = 0.2


def arc_points(center, sensor, radius=0.19, beams=12, noise=0.0, rng=None):
    """Visible returns of a cylinder, as a LiDAR at `sensor` sees them."""
    center, sensor = np.asarray(center, float), np.asarray(sensor, float)
    facing = math.atan2(*(sensor - center)[::-1])
    angles = facing + np.linspace(-1.2, 1.2, beams)
    points = center + radius * np.column_stack((np.cos(angles), np.sin(angles)))
    if noise and rng is not None:
        points += rng.normal(0., noise, points.shape)
    return points


def run(path, seconds, sensor=(0., 0.), seed=3):
    """Track one cylinder following path(t) -> (x, y); return the tracker."""
    rng = np.random.default_rng(seed)
    tracker = Tracker(model='imm')
    for step in range(int(seconds / SCAN_S) + 1):
        t = step * SCAN_S
        tracker.update([arc_points(path(t), sensor, noise=0.01, rng=rng)], t, np.array(sensor))
    assert len(tracker.tracks) == 1
    return tracker, tracker.tracks[0]


class CircleFitTests(unittest.TestCase):
    def test_fit_removes_near_side_bias(self):
        center, sensor = np.array([3., 1.]), np.array([0., 0.])
        points = arc_points(center, sensor)
        fitted, radius = circle_center(points, sensor)
        self.assertGreater(np.linalg.norm(points.mean(axis=0) - center), 0.07)
        self.assertLess(np.linalg.norm(fitted - center), 0.01)
        self.assertAlmostEqual(radius, 0.19, delta=0.002)

    def test_short_noisy_arc_stays_behind_centroid(self):
        rng = np.random.default_rng(0)
        center, sensor = np.array([4., -2.]), np.array([0., 0.])
        points = arc_points(center, sensor, beams=3, noise=0.02, rng=rng)
        fitted, radius = circle_center(points, sensor)
        centroid = points.mean(axis=0)
        self.assertGreaterEqual((fitted - centroid) @ (centroid - sensor), 0.)
        self.assertLessEqual(np.linalg.norm(fitted - centroid), radius + 1e-9)


class ImmModeTests(unittest.TestCase):
    def test_stationary_object(self):
        _, track = run(lambda t: (3., 1.), 6.)
        self.assertGreater(track.mode_probability[0], 0.8)
        self.assertLess(np.linalg.norm(track.state[2:]), 0.03)

    def test_belt_is_uniform_and_least_cautious_of_movers(self):
        _, track = run(lambda t: (2.2, -2.4 + 0.30 * t), 10.)
        self.assertEqual(int(np.argmax(track.mode_probability)), 1)
        self.assertAlmostEqual(track.state[3], 0.30, delta=0.04)
        self.assertLess(track.process_noise, 0.10)

    def test_stop_and_go_raises_caution(self):
        def stop_go(t):
            return (3., 0.30 * min(t, 4.))  # walks 4 s, then stops dead
        _, walking = run(stop_go, 4.)
        tracker, stopping = run(stop_go, 4.6)
        self.assertGreater(stopping.mode_probability[2], walking.mode_probability[2])
        self.assertGreater(stopping.process_noise, walking.process_noise)

    def test_forecast_variance_grows_with_caution(self):
        _, belt = run(lambda t: (2.2, -2.4 + 0.30 * t), 10.)
        _, still = run(lambda t: (3., 1.), 6.)
        self.assertLess(still.forecast(3.)[1][1, 1], belt.forecast(3.)[1][1, 1])
        belt.mode_probability = np.array([0., 0., 1.])
        cautious = belt.forecast(3.)[1][1, 1]
        belt.mode_probability = np.array([0., 1., 0.])
        self.assertGreater(cautious, 2 * belt.forecast(3.)[1][1, 1])


if __name__ == '__main__':
    unittest.main()
