"""Run one straight direct-route trial in a configurable crowd room.

Each run writes the crowd layout (crowd.json), the generated world, the
planner CSVs, a bag, truth.csv (robot pose) and obstacles.csv (every
obstacle pose) from an independent Gazebo observer. Ground truth is used
only for scoring and is never published to ROS.

    python3 -m evaluation.direct --crowd sparse4-slow --gui
    python3 -m evaluation.direct --crowd my_layout.json --mode reactive
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

import numpy as np

from evaluation.crossing import background, BAG_TOPICS, ROOT
from evaluation.aisle_metrics import summarize
from simulation.scenario import PRESETS, load_spec, save_spec
from simulation.world import write_world

OBSTACLE_RADIUS = 0.19
# Burger body: about 0.14 m long and 0.18 m wide around base_footprint.
ROBOT_RADIUS = 0.105


def record_truth(robot_stream, obstacle_stream, period=0.05):
    from gz.msgs10.pose_v_pb2 import Pose_V
    from gz.transport13 import Node

    robot = csv.writer(robot_stream)
    robot.writerow(['sim_s', 'x_m', 'y_m', 'yaw_rad'])
    obstacles = csv.writer(obstacle_stream)
    obstacles.writerow(['sim_s', 'name', 'x_m', 'y_m'])
    last = -1.

    def sample(msg):
        nonlocal last
        t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        if t - last < period:
            return
        seen = False
        for pose in msg.pose:
            if pose.name in ('burger', 'turtlebot3_burger'):
                q = pose.orientation
                yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y + q.z*q.z))
                robot.writerow([t, pose.position.x, pose.position.y, yaw])
                seen = True
            elif pose.name.startswith('crowd_obstacle_'):
                obstacles.writerow([t, pose.name, pose.position.x, pose.position.y])
        if seen:
            last = t

    node = Node()
    if not node.subscribe(Pose_V, '/world/crowd/dynamic_pose/info', sample):
        raise RuntimeError('Gazebo pose subscription failed')
    return node


def clearance(folder, start_s):
    """Smallest true gap between the robot body and an obstacle after the start."""
    robot = np.loadtxt(folder / 'truth.csv', delimiter=',', skiprows=1, ndmin=2)
    with (folder / 'obstacles.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if len(robot) < 2 or not rows:
        return {}
    best = (math.inf, None, None)
    for row in rows:
        t = float(row['sim_s'])
        if t < start_s or t > robot[-1, 0]:
            continue
        x = np.interp(t, robot[:, 0], robot[:, 1])
        y = np.interp(t, robot[:, 0], robot[:, 2])
        d = math.hypot(float(row['x_m']) - x, float(row['y_m']) - y)
        if d < best[0]:
            best = (d, row['name'], t)
    if best[1] is None:
        return {}
    return dict(min_center_distance_m=best[0],
                min_clearance_m=best[0] - OBSTACLE_RADIUS - ROBOT_RADIUS,
                closest_obstacle=best[1], closest_sim_s=best[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--crowd', default='sparse4-slow',
                        help=f'Preset ({", ".join(PRESETS)}) or a JSON file of CrowdSpec fields.')
    parser.add_argument('--mode', choices=('predictive', 'reactive'), default='predictive',
                        help='predictive uses the staged direct policy, reactive is ordinary DWB.')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--domain', type=int, default=88)
    parser.add_argument('--start', type=float, default=12.0, help='Simulation time of the Nav2 start.')
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--corrected', action='store_true', help='Use IMU heading for odometry.')
    parser.add_argument('--out', type=Path, help='Parent folder under runs/ (default: runs/).')
    parser.add_argument('--controller', type=Path, default=ROOT / 'nav2/controller.yaml',
                        help='Nav2 controller YAML (copied into the run folder).')
    args = parser.parse_args()
    spec = load_spec(args.crowd)
    if not 0 < args.start <= 60:
        parser.error('--start must be in (0, 60] s')
    runs = ROOT / 'runs'
    parent = (args.out or runs).resolve()
    if not parent.is_relative_to(runs):
        parser.error('--out must be inside runs/')
    parent.mkdir(parents=True, exist_ok=True)
    name = Path(args.crowd).stem if args.crowd not in PRESETS else args.crowd
    folder = Path(mkdtemp(prefix=f'direct-{name}-{args.mode}-s{args.seed}-', dir=parent))
    print(folder, flush=True)
    (folder / 'settings.json').write_text(json.dumps(vars(args), indent=2, default=str))
    save_spec(spec, folder / 'crowd.json')
    os.environ['GZ_PARTITION'] = 'direct_' + folder.name
    env = dict(os.environ, ROS_DOMAIN_ID=str(args.domain))
    for key in ('ROS_LOG_DIR', 'ROS_HOME', 'GZ_HOMEDIR'):
        (folder / key).mkdir()
        env[key] = str(folder / key)
    write_world(folder / 'arena.sdf', args.seed, 'crowd', spec=spec)
    (folder / 'controller.yaml').write_text(args.controller.read_text())
    launch = ['ros2', 'launch', str(ROOT / 'simulation/environment.launch.py'),
              f'run_dir:={folder}', f'gui:={str(args.gui).lower()}', f'seed:={args.seed}',
              f'controller_file:={folder / "controller.yaml"}',
              f'crowd_spec:={folder / "crowd.json"}']
    if args.corrected:
        launch.append('imu_odom:=true')
    bag = ['ros2', 'bag', 'record', '--use-sim-time', '-s', 'sqlite3',
           '-o', str(folder / 'bag'), '--topics', *BAG_TOPICS, '/crowd/dynamics']
    with (folder / 'truth.csv').open('w', buffering=1) as robot, \
            (folder / 'obstacles.csv').open('w', buffering=1) as obstacles:
        observer = record_truth(robot, obstacles)
        try:
            with background(bag, env, folder / 'bag.log'), \
                    background(launch, env, folder / 'environment.log'):
                subprocess.run([sys.executable, 'planner.py', '--mode', args.mode,
                                '--route', 'direct', '--start-at', str(args.start),
                                '--output', str(folder / 'trial')], cwd=ROOT, env=env,
                               timeout=900, check=False)
        finally:
            observer.unsubscribe('/world/crowd/dynamic_pose/info')
    if not (folder / 'trial/result.json').exists():
        raise SystemExit(f'No planner result. Check {folder / "environment.log"}')
    summary = summarize(folder)
    summary.update(crowd=name, seed=args.seed, **clearance(folder, summary.get('start_sim_s', 0.)))
    (folder / 'metrics.json').write_text(json.dumps(summary, indent=2))
    keys = ('outcome', 'elapsed_s', 'true_goal_distance_m', 'min_clearance_m', 'closest_obstacle')
    print(json.dumps({k: summary.get(k) for k in keys}, indent=2))


if __name__ == '__main__':
    main()
