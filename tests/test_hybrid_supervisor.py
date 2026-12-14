import math
import unittest
from functools import partial

import numpy as np

from dynamic_avoidance.supervisor import Obstacle, decide, escape_command, HORIZON_S

decide = partial(decide, hybrid=True)

TIGHT = np.diag([0.0009, 0.0009, 0.0025, 0.0025])


def walker(x, y, vx, vy):
    return Obstacle(x, y, vx, vy, 0.19, TIGHT, 0.01)


class HybridSupervisorTests(unittest.TestCase):
    def test_emergency_turn_stays_on_direct_route(self):
        for heading in (-0.30, -0.1, 0., 0.2, 0.30):
            for action in ('forward-right', 'forward-left', 'reverse-right', 'reverse-left'):
                _, turn = escape_command(action, heading)
                self.assertLessEqual(abs(heading + turn * HORIZON_S), 0.300001)

    def test_clear_road_passes_planner_through(self):
        decision = decide((0., 0., 0., 0.2, 0.), (0.22, 0.), [walker(5., 2., 0., 0.)])
        self.assertEqual(decision.action, 'planner')
        self.assertEqual(decision.command, (0.22, 0.))

    def test_waiting_in_a_lane_escapes(self):
        # Robot stopped on the lane; a walker comes from the right at 0.3 m/s.
        decision = decide((3., 0., 0., 0., 0.), (0., 0.), [walker(3.05, -0.6, 0., 0.30)])
        self.assertTrue(math.isfinite(decision.time_to_contact))
        self.assertTrue(decision.action.startswith(('forward', 'reverse')))
        self.assertGreater(decision.chosen_gap, decision.planner_gap)

    def test_clear_forward_escape_beats_minor_reverse_gain(self):
        decision = decide((0., 0., 0., 0., 0.), (0., 0.), [walker(0.13, -0.95, 0., 0.50)])
        self.assertTrue(decision.action.startswith('forward'))
        self.assertGreater(decision.chosen_gap, 0.)

    def test_head_on_walker_triggers_reverse(self):
        # A walker comes straight at a stopped robot; turning away forward
        # still closes on it, backing off gains most.
        decision = decide((3., 0., 0., 0., 0.), (0., 0.), [walker(3.75, 0., -0.30, 0.)])
        self.assertTrue(decision.action.startswith('reverse'))

    def test_hold_is_kept_until_planner_is_clear(self):
        obstacles = [walker(3.05, -0.6, 0., 0.30)]
        first = decide((3., 0., 0., 0., 0.), (0., 0.), obstacles)
        again = decide((3., 0., 0., 0., 0.), (0., 0.), obstacles, holding=first.action)
        self.assertEqual(again.action, first.action)

    def test_wall_counts_as_obstacle(self):
        # Backing into the west wall is not an escape.
        decision = decide((-1.4, 0., 0., 0., 0.), (0., 0.), [walker(-0.65, 0., -0.30, 0.)])
        self.assertFalse(decision.action.startswith('reverse'))


if __name__ == '__main__':
    unittest.main()
