"""Compare odometry on the 12-obstacle route with a scheduled Nav2 start."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

import yaml

from evaluation.crossing import background, BAG_TOPICS, ROOT
from evaluation.aisle_metrics import summarize
from simulation.sensor_profile import PROFILES, describe, write_robot_model
from simulation.world import write_world


def configure_controller(target, align, map_boxes=False, local_goal=False):
    config = yaml.safe_load((ROOT / 'nav2/controller.yaml').read_text())
    parameters = config['controller_server']['ros__parameters']
    for name in ('Predictive', 'Layered'):
        tune_controller(parameters[name], align, map_boxes, local_goal)
    target.write_text(yaml.safe_dump(config, sort_keys=False))


def tune_controller(predictive, align, map_boxes, local_goal):
    if local_goal:
        # DWB searches for the first pose inside prune_distance before
        # dropping poses beyond forward_prune_distance. Keep them ordered.
        predictive['prune_distance'] = .65
        predictive['shorten_transformed_plan'] = True
        predictive['forward_prune_distance'] = .85
    if align:
        predictive['critics'].insert(-1, 'GoalAlign')
        predictive['GoalAlign.scale'] = 36.0
        predictive['GoalAlign.forward_point_distance'] = 0.32
    if map_boxes:
        # Fixed floor plan only, in metres and radians. No live model poses.
        predictive['crowd_dwb::PredictiveCritic.map_boxes'] = [
            6.7, 3.05, .65, .45, .3, 10., -3.1, .55, .50, -.35]


def record_truth(stream, obstacles=None):
    from gz.msgs10.pose_v_pb2 import Pose_V
    from gz.transport13 import Node

    # Independent observer. Nothing from this transport node is published to ROS.
    writer = csv.writer(stream)
    writer.writerow(['sim_s', 'x_m', 'y_m', 'yaw_rad'])
    obstacle_writer = csv.writer(obstacles) if obstacles is not None else None
    if obstacle_writer:
        obstacle_writer.writerow(['sim_s', 'name', 'x_m', 'y_m'])
    last = -1.

    def sample(msg):
        nonlocal last
        stamp = msg.header.stamp
        t = stamp.sec + 1e-9 * stamp.nsec
        if t < last + .04:
            return
        if obstacle_writer:
            obstacle_writer.writerows((t, p.name, p.position.x, p.position.y)
                                       for p in msg.pose if p.name.startswith('crowd_obstacle_'))
        for pose in msg.pose:
            if pose.name in ('burger', 'turtlebot3_burger'):
                q = pose.orientation
                yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y + q.z*q.z))
                writer.writerow([t, pose.position.x, pose.position.y, yaw])
                last = t
                break

    node = Node()
    if not node.subscribe(Pose_V, '/world/crowd/dynamic_pose/info', sample):
        raise RuntimeError('Gazebo pose subscription failed')
    return node


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--domain', type=int, default=87)
    parser.add_argument('--start', type=float, default=15.3)
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--scenario', choices=('crowd12', 'mixed6'), default='crowd12',
                        help='mixed6: two spawning belts, two sinusoidal lanes, arc and stop-go.')
    estimator = parser.add_mutually_exclusive_group()
    estimator.add_argument('--corrected', action='store_true', help='Use IMU heading directly.')
    estimator.add_argument('--ekf', action='store_true', help='Fuse wheel increments and IMU yaw via EKF.')
    parser.add_argument('--ekf-model', choices=('fixed', 'growing', 'gyro'), default='fixed',
                        help='EKF heading model: fixed 0.1 deg IMU yaw, growing yaw variance, '
                             'or gyro increments with bias and scale states.')
    parser.add_argument('--align', action='store_true', help='Add DWB GoalAlign for Predictive.')
    parser.add_argument('--filter-walls', action='store_true', help='Filter map walls in dynamic tracking.')
    parser.add_argument('--map-boxes', action='store_true', help='Check the known static boxes in DWB.')
    parser.add_argument('--local-goal', action='store_true', help='Shorten the DWB path lookahead to 0.85 m.')
    parser.add_argument('--sensors', choices=PROFILES, default='ideal',
                        help='realistic: drifting MEMS gyro heading and wheel calibration error.')
    parser.add_argument('--sensor-seed', type=int, help='IMU error seed (default: --seed).')
    parser.add_argument('--controller', choices=('predictive', 'layered'), default='predictive',
                        help='layered: IMM tracks, path-soft Layered DWB and the safety supervisor.')
    args = parser.parse_args()
    imu_odom = args.corrected or args.ekf
    if (args.filter_walls or args.map_boxes) and not imu_odom:
        parser.error('Use --corrected or --ekf with the map options.')
    if args.ekf_model != 'fixed' and not args.ekf:
        parser.error('--ekf-model needs --ekf')
    if not 0 < args.start <= 60:
        parser.error('--start must be in (0, 60] s')
    runs = ROOT / 'runs'
    runs.mkdir(exist_ok=True)
    if args.sensor_seed is None:
        args.sensor_seed = args.seed
    label = (f'ekf-{args.ekf_model}' if args.ekf_model != 'fixed' else 'ekf') if args.ekf else ('imu' if args.corrected else 'wheel')
    if args.sensors != 'ideal':
        label += '-' + args.sensors
    if args.align:
        label += '-align'
    if args.filter_walls:
        label += '-walls'
    if args.map_boxes:
        label += '-map'
    if args.local_goal:
        label += '-local'
    if args.controller == 'layered':
        label = 'layered-' + label
    route = 'straight' if args.scenario == 'mixed6' else 'aisle'
    folder = Path(mkdtemp(prefix=f'{route}-{label}-', dir=runs))
    print(folder, flush=True)
    (folder / 'settings.json').write_text(json.dumps(vars(args), indent=2))
    os.environ['GZ_PARTITION'] = 'test_' + folder.name
    env = dict(os.environ, ROS_DOMAIN_ID=str(args.domain))
    for key in ('ROS_LOG_DIR', 'ROS_HOME', 'GZ_HOMEDIR'):
        (folder / key).mkdir()
        env[key] = str(folder / key)
    write_world(folder / 'arena.sdf', args.seed, 'crowd', spec=args.scenario)
    configure_controller(folder / 'controller.yaml', args.align,
                         args.map_boxes and args.scenario != 'mixed6', args.local_goal)
    robot = write_robot_model(folder / 'burger.sdf', args.sensors)
    if args.scenario == 'mixed6':
        from simulation.mixed_motion import add_robot_contacts
        add_robot_contacts(robot)
    (folder / 'sensors.json').write_text(json.dumps(describe(args.sensors, args.sensor_seed), indent=2))
    launch = ['ros2', 'launch', str(ROOT / 'simulation/environment.launch.py'),
              f'controller_file:={folder / "controller.yaml"}',
              f'run_dir:={folder}', f'gui:={str(args.gui).lower()}', f'seed:={args.seed}',
              f'crowd_spec:={args.scenario}',
              f'robot_sdf:={robot}', f'sensor_profile:={args.sensors}', f'sensor_seed:={args.sensor_seed}']
    if args.controller == 'layered':
        launch.append('supervisor:=true')
    if imu_odom:
        launch.append('imu_odom:=true')
    if args.ekf:
        launch.append('use_ekf:=true')
        launch.append(f'ekf_model:={args.ekf_model}')
    bag = ['ros2', 'bag', 'record', '--use-sim-time', '-s', 'sqlite3',
           '-o', str(folder / 'bag'), '--topics', *BAG_TOPICS, '/imu', '/crowd/dynamics']
    if args.controller == 'layered':
        bag += ['/cmd_vel_nav', '/crowd/supervisor']
    if imu_odom:
        bag.append('/wheel/odom')
    if args.sensors != 'ideal':
        bag.append('/imu/sim')
    with (folder / 'truth.csv').open('w', buffering=1) as stream:
        observer = record_truth(stream)
        try:
            with background(bag, env, folder / 'bag.log'), background(launch, env, folder / 'environment.log'):
                subprocess.run([sys.executable, 'planner.py', '--mode', args.controller,
                                '--route', route,
                                '--start-at', str(args.start),
                                *(['--retain-stopped'] if args.scenario == 'mixed6' else []),
                                *(['--filter-walls'] if args.filter_walls else []),
                                '--output', str(folder / 'trial')], cwd=ROOT, env=env,
                               timeout=900, check=False)
        finally:
            observer.unsubscribe('/world/crowd/dynamic_pose/info')
    if not (folder / 'trial/result.json').exists():
        raise SystemExit(f'No planner result. Check {folder / "environment.log"}')
    summary = summarize(folder)
    print(json.dumps(summary, indent=2))
    if summary['outcome'] not in ('goal', 'collision', 'timeout', 'nav2_incomplete'):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
