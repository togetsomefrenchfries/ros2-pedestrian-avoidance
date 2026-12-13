import math
import unittest

import numpy as np

from evaluation.compare_heading_models import replay, score


class CompareHeadingModelsTests(unittest.TestCase):
    def test_arc_with_exact_heading(self):
        # Constant-rate arc sampled at 30 Hz, wheel and IMU both exact.
        v, w, dt = .2, .1, 1 / 30
        stamps = [int(round(i * dt * 1e9)) + 1_000_000_000 for i in range(600)]
        truth, wheel, heading = [], {}, {}
        for s in stamps:
            t = s * 1e-9 - 1.
            th = w * t
            x, y = v / w * math.sin(th), v / w * (1 - math.cos(th))
            wheel[s] = (x, y, th)
            heading[s] = th
            truth.append((s * 1e-9, x, y, th))
        t, pose, cov = replay(wheel, heading)
        rows, series = score(t, pose, cov, np.array(truth), (t[0], t[-1]))
        for name, row in rows.items():
            self.assertLess(row['rmse_m'], 1e-3, name)
            self.assertLess(row['yaw_rmse_deg'], .01, name)
        for name in ('fixed', 'growing', 'gyro'):
            self.assertIn('mean_nees_xy', rows[name])
            self.assertEqual(len(series[name]['two_sigma']), len(series[name]['err']))
        # The gyro model never resets heading, so its uncertainty only grows.
        self.assertGreater(series['gyro']['two_sigma'][-1], series['fixed']['two_sigma'][-1])

    def test_rejects_unpaired_samples(self):
        wheel = {i: (0., 0., 0.) for i in range(1, 101)}
        with self.assertRaises(ValueError):
            replay(wheel, {i: 0. for i in range(1, 50)})


if __name__ == '__main__':
    unittest.main()
