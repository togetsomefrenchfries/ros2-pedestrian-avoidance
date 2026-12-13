"""Replay identical time-matched wheel/IMU samples through both pose estimators."""
import argparse
import csv
import json
import math
from pathlib import Path
import sqlite3
from tempfile import mkdtemp

import numpy as np

from dynamic_avoidance.pose_ekf import PoseEKF
from dynamic_avoidance.wheel_travel import WheelTravel
from dynamic_avoidance.heading_odom import yaw
from nav_msgs.msg import Odometry
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Imu


def raw_samples(folder):
    """Read a completed aisle bag without touching the database or using /odom as truth."""
    if not (folder / 'bag/metadata.yaml').is_file():
        raise ValueError(f'Expected a closed rosbag in {folder}')
    files = list((folder / 'bag').glob('*.db3'))
    if len(files) != 1:
        raise ValueError('Use a single SQLite3 aisle recording')
    db = sqlite3.connect(files[0].resolve().as_uri() + '?mode=ro&immutable=1', uri=True)
    imu, wheel = {}, {}
    try:
        topics = dict(db.execute('SELECT name, id FROM topics'))
        if '/wheel/odom' in topics:
            raw_topic = '/wheel/odom'
        elif folder.name.startswith('aisle-wheel-'):
            raw_topic = '/odom'
        else:
            raise ValueError('Raw wheel odometry is missing')
        messages = db.execute('SELECT topic_id, data FROM messages WHERE topic_id IN (?,?)',
                              (topics[raw_topic], topics['/imu']))
        for topic_id, data in messages:
            is_imu = topic_id == topics['/imu']
            msg = deserialize_message(data, Imu if is_imu else Odometry)
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            if is_imu:
                q = msg.orientation
                if msg.orientation_covariance[0] >= 0 and .999 < math.hypot(q.x,q.y,q.z,q.w) < 1.001:
                    imu[stamp] = yaw(q), msg.orientation_covariance[8]
            else:
                p = msg.pose.pose
                wheel[stamp] = p.position.x, p.position.y, yaw(p.orientation)
    finally:
        db.close()
    # Both simulated sensors share a clock. Prefer exact time matches to
    # remove callback arrival order as a variable in the offline experiment.
    stamps = sorted(wheel.keys() & imu.keys())
    if not stamps or len(stamps) < .95 * len(wheel):
        raise ValueError(f'Only {len(stamps)}/{len(wheel)} exact matches')
    return [(s, wheel[s], *imu[s]) for s in stamps]


def replay(samples, noise_deg, seed):
    direct, ekf = WheelTravel(), PoseEKF()
    std = math.radians(noise_deg)
    noise = np.random.default_rng(seed).normal(0., std, len(samples))
    results = np.empty((len(samples), 6))
    for i, (stamp, wheel, heading, variance) in enumerate(samples):
        observation = heading + noise[i]
        variance = variance if variance > 0 else PoseEKF.default_yaw_std**2
        results[i, :3] = (*direct.update(*wheel, observation), observation)
        results[i, 3:] = ekf.update(stamp, wheel, observation, variance + std**2)
    return results


def evaluate(folder, repeats):
    samples = raw_samples(folder)
    times = np.array([s[0] * 1e-9 for s in samples])
    result = json.loads((folder / 'trial/result.json').read_text())
    start = result['start_sim_s']
    t, x, y, h = np.loadtxt(folder / 'truth.csv', delimiter=',', skiprows=1).T
    valid = (times >= max(t[0], start)) & (times <= min(t[-1], start + result['elapsed_s']))
    if not valid.any():
        raise ValueError('No overlap with the trial')
    truth = np.column_stack([np.interp(times[valid], t, col) for col in (x, y, np.unwrap(h))])
    for noise in (0., 1., 3.):
        for seed in range(repeats if noise else 1):
            estimates = replay(samples, noise, seed)[valid]
            for name, pose in zip(('direct', 'ekf'), np.split(estimates, 2, axis=1)):
                distance = np.linalg.norm(pose[:, :2] - truth[:, :2], axis=1)
                angle = np.degrees(np.angle(np.exp(1j * (pose[:, 2] - truth[:, 2]))))
                yield dict(bag=folder.name, noise_deg=noise, seed=seed, estimator=name,
                           samples=len(pose), position_rmse_m=np.sqrt(np.mean(distance**2)),
                           yaw_rmse_deg=np.sqrt(np.mean(angle**2)), end_error_m=distance[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    runs = Path(__file__).resolve().parents[1] / 'runs'
    target = Path(mkdtemp(prefix='ekf-replay-', dir=runs)) / 'paired.csv'
    print(target, flush=True)
    with target.open('w', newline='') as stream:
        writer = None
        for folder in args.folders:
            rows = list(evaluate(folder, args.repeats))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            print(folder.name, '  IMU noise (deg), estimator, mean position RMSE (cm), mean yaw RMSE (deg)')
            for noise in (0., 1., 3.):
                for name in ('direct', 'ekf'):
                    group = [r for r in rows if r['noise_deg'] == noise and r['estimator'] == name]
                    pos = 100 * np.mean([r['position_rmse_m'] for r in group])
                    ang = np.mean([r['yaw_rmse_deg'] for r in group])
                    print(noise, name, f'{pos:.3f}', f'{ang:.3f}', flush=True)


if __name__ == '__main__':
    main()
