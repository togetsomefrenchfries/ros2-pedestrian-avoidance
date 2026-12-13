"""Seeded obstacle commands. This process has no robot sensor subscriptions."""
import argparse
from dataclasses import dataclass
import math
import random

CROWD_COUNT = 12
CROWD_MIN_PEAK_SPEED = 0.25
CROWD_MAX_PEAK_SPEED = 1.50
GOAL_X = 15.0
CROSSING_GOAL_X = 3.4
CROSSING_START_S = 8.0
CROSSING_X = 1.65
CROSSING_Y = 1.45
CROSSING_CASES = {'early': 9.5, 'matched': 12.0, 'late': 16.0, 'occluded': 12.0, 'stop': 12.0}
CROSSING_SPEED = 0.45
STOP_START_S = 15.0  # commanded y = 0.10 m, still blocking the centerline
STOP_END_S = 18.0
RESET_TOPIC = '/scenario/trial_collision'


@dataclass(frozen=True)
class Route:
    x: float
    tilt: float
    amplitude: float
    period: float
    phase: float

    def offset(self, seconds):
        return self.amplitude * math.sin(self.phase + 2 * math.pi * seconds / self.period)


def routes(seed):
    rng = random.Random(seed)
    paths = []
    for index in range(CROWD_COUNT):
        x = 1.75 + 1.06 * index + rng.uniform(-0.025, 0.025)
        tilt = rng.uniform(-0.15, 0.15)
        amplitude = rng.uniform(1.35, 1.95)
        peak_speed = rng.uniform(CROWD_MIN_PEAK_SPEED, CROWD_MAX_PEAK_SPEED)
        period = 2 * math.pi * amplitude / peak_speed
        phase = rng.uniform(0., 2 * math.pi)
        paths.append(Route(x, tilt, amplitude, period, phase))
    return paths


def crossing_offset(seconds, case='matched'):
    """Freeze the position command during a stop, then resume without a jump."""
    elapsed = max(0., seconds - CROSSING_CASES[case])
    if case == 'stop':
        elapsed -= max(0., min(seconds, STOP_END_S) - STOP_START_S)
    distance = CROSSING_SPEED * elapsed
    return -min(2 * CROSSING_Y, distance)


def topic(index):
    return f'/scenario/obstacle_{index + 1}/position_command'


def main():
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from std_msgs.msg import Float64

    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--fixture', choices=['crowd', 'crossing'], default='crowd')
    parser.add_argument('--crossing-case', choices=CROSSING_CASES, default='matched')
    args = parser.parse_args()
    paths = routes(args.seed) if args.fixture == 'crowd' else []
    rclpy.init()
    node = Node('obstacle_motion', parameter_overrides=[Parameter('use_sim_time', value=True)])
    publishers = [node.create_publisher(Float64, topic(index), 10)
                  for index in range(len(paths) or 1)]

    def command():
        now = node.get_clock().now().nanoseconds * 1e-9
        if args.fixture == 'crossing':
            publishers[0].publish(Float64(data=crossing_offset(now, args.crossing_case)))
            return
        for route, publisher in zip(paths, publishers):
            publisher.publish(Float64(data=route.offset(now) - route.offset(0.)))

    node.create_timer(0.1, command)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
