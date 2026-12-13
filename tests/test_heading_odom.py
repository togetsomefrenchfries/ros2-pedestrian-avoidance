import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

import yaml

from dynamic_avoidance.wheel_travel import WheelTravel
from evaluation.aisle_metrics import alignment
from evaluation.aisle import configure_controller, ROOT
from simulation.world import write_world


class HeadingTests(unittest.TestCase):
    def test_mapped_boxes_match_the_known_floor_plan(self):
        with TemporaryDirectory() as directory:
            arena = Path(directory) / 'world.sdf'
            write_world(arena, 7)
            target = Path(directory) / 'controller.yaml'
            configure_controller(target, True, True)
            predictive = yaml.safe_load(target.read_text())['controller_server']['ros__parameters']['Predictive']
            boxes = predictive['crowd_dwb::PredictiveCritic.map_boxes']
            world = ET.parse(arena)
            expected = []
            for name in ('crate', 'low_block'):
                model = world.find(f"./world/model[@name='{name}']")
                pose = list(map(float, model.findtext('pose').split()))
                size = list(map(float, model.findtext('link/collision/geometry/box/size').split()))
                expected.extend([*pose[:2], *size[:2], pose[5]])
            self.assertEqual(boxes, expected)

    def test_steering_variant_keeps_original_safety_settings(self):
        with TemporaryDirectory() as directory:
            target = Path(directory) / 'controller.yaml'
            baseline = yaml.safe_load((ROOT / 'nav2/controller.yaml').read_text())
            configure_controller(target, False)
            self.assertEqual(yaml.safe_load(target.read_text()), baseline)
            configure_controller(target, True)
            changed = yaml.safe_load(target.read_text())
            # The same steering options apply to the Layered controller.
            for name in ('Predictive', 'Layered'):
                control = changed['controller_server']['ros__parameters'][name]
                control['critics'].remove('GoalAlign')
                control.pop('GoalAlign.scale')
                control.pop('GoalAlign.forward_point_distance')
            self.assertEqual(changed, baseline)
            configure_controller(target, False, local_goal=True)
            changed = yaml.safe_load(target.read_text())
            for name in ('Predictive', 'Layered'):
                control = changed['controller_server']['ros__parameters'][name]
                self.assertEqual(control.pop('forward_prune_distance'), .85)
                self.assertEqual(control.pop('prune_distance'), .65)
                self.assertTrue(control.pop('shorten_transformed_plan'))
            self.assertEqual(changed, baseline)

    def test_turn_error_does_not_rotate_the_corrected_path(self):
        wheel = WheelTravel()
        wheel.update(0., 0., 0., 0.)
        wheel.update(0., 0., -math.pi/2, -math.pi/3)
        x, y = wheel.update(0., -1., -math.pi/2, -math.pi/3)
        self.assertAlmostEqual(x, .5)
        self.assertAlmostEqual(y, -math.sqrt(3)/2)

    def test_reverse_and_lateral_noise(self):
        wheel = WheelTravel()
        wheel.update(0., 0., 0., 0.)
        self.assertEqual(wheel.update(-.2, .01, 0., 0.), (-.2, 0.))

    def test_wraparound_uses_short_turn(self):
        wheel = WheelTravel()
        wheel.update(0., 0., 0., math.pi - .01)
        x, y = wheel.update(1., 0., 0., -math.pi + .01)
        self.assertAlmostEqual(x, -1.)
        self.assertAlmostEqual(y, 0.)

    def test_truth_interpolation_and_duplicate_event(self):
        with TemporaryDirectory() as path:
            folder = Path(path)
            (folder / 'trial').mkdir()
            (folder / 'truth.csv').write_text(
                'sim_s,x_m,y_m,yaw_rad\n0,0,0,3.1\n2,2,0,-3.1\n')
            (folder / 'trial/trial.csv').write_text(
                'sim_s,elapsed_s,odom_x_m,odom_y_m,odom_yaw_rad\n'
                + f'1,0,1,0.5,{-math.pi}\n' * 2)
            _, _, errors, angles = alignment(folder)
            self.assertEqual(errors.tolist(), [.5])
            self.assertAlmostEqual(angles[0], 0.)
