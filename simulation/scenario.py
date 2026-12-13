"""Seeded obstacle commands. This process has no robot sensor subscriptions."""
import argparse
from dataclasses import asdict, dataclass, fields
import json
import math
from pathlib import Path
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


@dataclass(frozen=True)
class CrowdSpec:
    """Lane layout of the crowd room. The defaults reproduce the 12-obstacle aisle."""
    count: int = CROWD_COUNT
    first_x: float = 1.75
    spacing: float = 1.06
    min_speed: float = CROWD_MIN_PEAK_SPEED
    max_speed: float = CROWD_MAX_PEAK_SPEED
    min_amplitude: float = 1.35
    max_amplitude: float = 1.95
    max_tilt: float = 0.15
    jitter: float = 0.025
    shape: str = 'mixed'  # 'mixed' cycles the 12 shapes, 'cylinder' uses r 0.19 m only

    def __post_init__(self):
        if not 1 <= self.count <= 12:
            raise ValueError('count must be 1..12')
        if self.first_x < 1.0 or self.first_x + self.spacing * (self.count - 1) > GOAL_X - 0.8:
            raise ValueError('lanes must lie between x = 1.0 m and 0.8 m before the goal')
        if not 0 < self.min_speed <= self.max_speed:
            raise ValueError('need 0 < min_speed <= max_speed')
        if not 0 < self.min_amplitude <= self.max_amplitude <= 2.6:
            raise ValueError('amplitude must stay inside the 7.6 m wide room')
        if self.shape not in ('mixed', 'cylinder'):
            raise ValueError("shape must be 'mixed' or 'cylinder'")


# Sparse layouts leave about 2.5-3 m between lanes, room for the robot to
# stop between two sweeps. Speeds are peak speeds of each sinusoidal sweep.
PRESETS = {
    'crowd12': CrowdSpec(),
    'sparse4-slow': CrowdSpec(count=4, first_x=3.0, spacing=3.0, min_speed=0.25,
                              max_speed=0.50, shape='cylinder'),
    'sparse4-walk': CrowdSpec(count=4, first_x=3.0, spacing=3.0, min_speed=0.50,
                              max_speed=1.00, shape='cylinder'),
    'sparse4-fast': CrowdSpec(count=4, first_x=3.0, spacing=3.0, min_speed=1.00,
                              max_speed=1.50, shape='cylinder'),
    'sparse5-slow': CrowdSpec(count=5, first_x=2.5, spacing=2.5, min_speed=0.25,
                              max_speed=0.50, shape='cylinder'),
    'sparse5-walk': CrowdSpec(count=5, first_x=2.5, spacing=2.5, min_speed=0.50,
                              max_speed=1.00, shape='cylinder'),
    'sparse5-mixed': CrowdSpec(count=5, first_x=2.5, spacing=2.5, min_speed=0.25,
                               max_speed=1.50, shape='cylinder'),
}


def load_spec(source=None):
    """Return a preset name, a JSON file path, a dict, or None (default) as a CrowdSpec."""
    if source is None or source == '':
        return CrowdSpec()
    if isinstance(source, CrowdSpec):
        return source
    if isinstance(source, dict):
        return CrowdSpec(**source)
    if str(source) in PRESETS:
        return PRESETS[str(source)]
    data = json.loads(Path(source).read_text())
    unknown = set(data) - {f.name for f in fields(CrowdSpec)}
    if unknown:
        raise ValueError(f'unknown crowd spec keys: {sorted(unknown)}')
    return CrowdSpec(**data)


def save_spec(spec, target):
    Path(target).write_text(json.dumps(asdict(spec), indent=2))


def routes(seed, spec=None):
    spec = load_spec(spec)
    rng = random.Random(seed)
    paths = []
    for index in range(spec.count):
        x = spec.first_x + spec.spacing * index + rng.uniform(-spec.jitter, spec.jitter)
        tilt = rng.uniform(-spec.max_tilt, spec.max_tilt)
        amplitude = rng.uniform(spec.min_amplitude, spec.max_amplitude)
        peak_speed = rng.uniform(spec.min_speed, spec.max_speed)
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
    parser.add_argument('--spec', default='', help='Crowd preset name or JSON file (default: 12 obstacles).')
    args = parser.parse_args()
    mixed = args.fixture == 'crowd' and args.spec == 'mixed6'
    paths = routes(args.seed, args.spec) if args.fixture == 'crowd' and not mixed else []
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

    timer = node.create_timer(0.1, command)
    try:
        if mixed:
            node.destroy_timer(timer)
            from simulation.mixed_motion import run
            run(node)
        else:
            rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
