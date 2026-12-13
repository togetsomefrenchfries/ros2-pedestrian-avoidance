import math
import unittest

from simulation.scenario import CrowdSpec, PRESETS, load_spec, routes


class CrowdSpecTests(unittest.TestCase):
    def test_default_matches_original_twelve_lanes(self):
        paths = routes(7)
        self.assertEqual(len(paths), 12)
        self.assertEqual(paths, routes(7, 'crowd12'))
        for index, path in enumerate(paths):
            self.assertAlmostEqual(path.x, 1.75 + 1.06 * index, delta=0.025)

    def test_presets_respect_speed_and_spacing(self):
        for name, spec in PRESETS.items():
            paths = routes(3, name)
            self.assertEqual(len(paths), spec.count, name)
            for path in paths:
                peak = 2 * math.pi * path.amplitude / path.period
                self.assertGreaterEqual(peak, spec.min_speed - 1e-9, name)
                self.assertLessEqual(peak, spec.max_speed + 1e-9, name)
            gaps = [b.x - a.x for a, b in zip(paths, paths[1:])]
            self.assertTrue(all(abs(g - spec.spacing) <= 2 * spec.jitter + 1e-9 for g in gaps), name)

    def test_dict_spec_and_validation(self):
        self.assertEqual(load_spec({'count': 3, 'first_x': 4.0, 'spacing': 4.0}).count, 3)
        with self.assertRaises(ValueError):
            CrowdSpec(count=6, first_x=3.0, spacing=3.0)  # last lane past the goal
        with self.assertRaises(ValueError):
            CrowdSpec(min_speed=1.0, max_speed=0.5)


if __name__ == '__main__':
    unittest.main()
