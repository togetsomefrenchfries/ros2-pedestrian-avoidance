"""Verify the controls that make the crossing pair comparable."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

import yaml

from simulation.scenario import CROSSING_GOAL_X, CROSSING_Y, crossing_offset, routes
from simulation.world import write_world

ROOT = Path(__file__).resolve().parents[1]


class CrossingFixtureTests(unittest.TestCase):
    def test_crossing_has_one_moving_obstacle_and_a_fixed_goal(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'arena.sdf'
            write_world(path, 7, 'crossing')
            first = path.read_bytes()
            write_world(path, 7, 'crossing')
            self.assertEqual(first, path.read_bytes())
            world = ET.fromstring(first).find('world')
        moving = [model for model in world.findall('model') if model.find('joint') is not None]
        self.assertEqual([model.attrib['name'] for model in moving], ['crowd_obstacle_1'])
        self.assertEqual(float(world.find("model[@name='finish_line']/pose").text.split()[0]),
                         CROSSING_GOAL_X)
        self.assertEqual(crossing_offset(8.), 0.)
        self.assertEqual(crossing_offset(30.), -2 * CROSSING_Y)

    def test_crossing_timing_varies_without_changing_the_track_geometry(self):
        self.assertLess(crossing_offset(13., 'early'), crossing_offset(13., 'matched'))
        self.assertEqual(crossing_offset(13., 'late'), 0.)
        self.assertEqual(crossing_offset(16., 'occluded'), crossing_offset(16., 'matched'))

    def test_stop_blocks_centerline_then_resumes_without_jumping(self):
        for t in (8., 12., 14.9, 15.):
            self.assertEqual(crossing_offset(t, 'stop'), crossing_offset(t, 'matched'))
        for t in (15., 15.1, 16.5, 17.9, 18.):
            self.assertAlmostEqual(CROSSING_Y + crossing_offset(t, 'stop'), 0.10)
        for t in (18.001, 19., 20., 30.):
            self.assertAlmostEqual(crossing_offset(t, 'stop'), crossing_offset(t - 3., 'matched'))
        self.assertEqual(crossing_offset(30., 'stop'), -2 * CROSSING_Y)

    def test_occlusion_screen_stays_clear_of_centerline_and_cylinder_rail(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'arena.sdf'
            write_world(path, 7, 'crossing', 'occluded')
            world = ET.parse(path).getroot().find('world')
        screen = world.find("model[@name='occlusion_screen']")
        sx, sy, _ = map(float, screen.find('pose').text.split()[:3])
        width, depth, _ = map(float, screen.find('.//collision/geometry/box/size').text.split())
        cylinder = world.find("model[@name='crowd_obstacle_1']")
        cylinder_x = float(cylinder.find('pose').text.split()[0])
        radius = float(cylinder.find('.//collision/geometry/cylinder/radius').text)
        self.assertGreater(sy - depth / 2, 0.17)
        self.assertLess(sx + width / 2, cylinder_x - radius)

    def test_dwb_modes_differ_only_by_the_predictive_critic(self):
        params = yaml.safe_load((ROOT / 'nav2/controller.yaml').read_text())
        config = params['controller_server']['ros__parameters']
        baseline = config['Reactive'].copy()
        predictive = config['Predictive'].copy()
        for key in list(predictive):
            if key.startswith('crowd_dwb::PredictiveCritic.'):
                predictive.pop(key)
        self.assertEqual(predictive['critics'].pop(), 'crowd_dwb::PredictiveCritic')
        self.assertEqual(predictive, baseline)
        self.assertEqual(config['Reactive']['max_vel_x'], 0.22)
        self.assertEqual(config['Reactive']['min_vel_x'], 0.)

    def test_crowd_commanded_peak_speeds_obey_limit(self):
        for seed in range(10):
            for route in routes(seed):
                peak_speed = 2 * math.pi * route.amplitude / route.period
                self.assertGreaterEqual(peak_speed, 0.25)
                self.assertLessEqual(peak_speed, 1.50)

    def test_fixed_ablation_changes_only_the_planner_uncertainty_allowance(self):
        config = yaml.safe_load((ROOT / 'nav2/controller.yaml').read_text())['controller_server']['ros__parameters']
        key = 'crowd_dwb::PredictiveCritic.uncertainty_scale'
        self.assertIn('FixedPredictive', config['controller_plugins'])
        self.assertEqual(config['Predictive'][key], 1.0)
        self.assertEqual(config['FixedPredictive'], {**config['Predictive'], key: 0.0})
