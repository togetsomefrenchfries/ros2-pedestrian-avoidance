"""Paired offline comparison of heading models under the realistic IMU.

Needs runs recorded with ``--sensors realistic`` (bag holds the Gazebo gyro on
/imu/sim and the raw wheel odometry on /wheel/odom). For every IMU error seed
the MEMS device model is re-applied to the same Gazebo rates, and the same
wheel and IMU samples go through every estimator. The path is the one the robot
drove in that run: this measures estimation, not closed-loop navigation.

    python3 -m evaluation.compare_heading_models RUN [RUN ...] [--seeds 20] [--out DIR]
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sqlite3
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from nav_msgs.msg import Odometry
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Imu

from dynamic_avoidance.heading_odom import yaw
from dynamic_avoidance.pose_ekf import GrowingYawEKF, GyroBiasEKF, PoseEKF
from dynamic_avoidance.wheel_travel import WheelTravel
from simulation.imu_device import ImuDevice

ROOT = Path(__file__).resolve().parents[1]
CHI2_2DOF_95 = 5.991
# Fixed categorical order: wheel, direct, then the three EKF heading models.
VARIANTS = (('wheel', 'Wheel odometry only', '#257de0'),
            ('direct', 'IMU heading, direct', '#f47230'),
            ('fixed', 'EKF, fixed 0.1° yaw σ (old)', '#00b894'),
            ('growing', 'EKF, growing yaw σ', '#f2a600'),
            ('gyro', 'EKF, gyro bias + scale states', '#ee7fac'))
EKFS = {'fixed': PoseEKF, 'growing': GrowingYawEKF, 'gyro': GyroBiasEKF}
INK, GREY, RULE = '#1a1a1a', '#6b6b6b', '#e6e6e6'


def read_bag(folder):
    files = list((folder / 'bag').glob('*.db3'))
    if len(files) != 1:
        raise ValueError(f'{folder}: expected one closed sqlite3 bag')
    db = sqlite3.connect(files[0].resolve().as_uri() + '?mode=ro&immutable=1', uri=True)
    try:
        topics = dict(db.execute('SELECT name, id FROM topics'))
        missing = {'/imu/sim', '/wheel/odom'} - topics.keys()
        if missing:
            raise ValueError(f'{folder.name}: bag lacks {sorted(missing)}; '
                             'record with --sensors realistic and --corrected or --ekf')
        rates, wheel = [], {}
        for topic_id, data in db.execute('SELECT topic_id, data FROM messages WHERE topic_id IN (?, ?)',
                                         (topics['/imu/sim'], topics['/wheel/odom'])):
            if topic_id == topics['/imu/sim']:
                m = deserialize_message(data, Imu)
                rates.append((m.header.stamp.sec * 10**9 + m.header.stamp.nanosec, m.angular_velocity.z))
            else:
                m = deserialize_message(data, Odometry)
                p = m.pose.pose
                wheel[m.header.stamp.sec * 10**9 + m.header.stamp.nanosec] = (
                    p.position.x, p.position.y, yaw(p.orientation))
    finally:
        db.close()
    rates.sort()
    return np.array(rates), wheel


def imu_yaw(rates, seed):
    device = ImuDevice(seed)
    out = {}
    for stamp, rate in rates:
        t = stamp * 1e-9
        out[int(stamp)] = device.firmware(t, device.measure(t, rate))[0]
    return out


def replay(wheel, yaw_at):
    stamps = sorted(wheel.keys() & yaw_at.keys())
    if len(stamps) < .95 * len(wheel):
        raise ValueError(f'only {len(stamps)}/{len(wheel)} wheel samples have an IMU sample')
    direct = WheelTravel()
    ekfs = {k: cls() for k, cls in EKFS.items()}
    n = len(stamps)
    pose = {k: np.empty((n, 3)) for k, *_ in VARIANTS}
    cov = {k: np.empty((n, 3, 3)) for k in EKFS}
    for i, s in enumerate(stamps):
        w, h = wheel[s], yaw_at[s]
        pose['wheel'][i] = w
        pose['direct'][i] = (*direct.update(*w, h), h)
        for k, est in ekfs.items():
            pose[k][i] = est.update(s, w, h)
            cov[k][i] = est.covariance[:3, :3]
    return np.array(stamps) * 1e-9, pose, cov


def wrap(a):
    return np.angle(np.exp(1j * a))


def score(t, pose, cov, truth, window):
    k = (t >= window[0]) & (t <= window[1])
    tt = t[k]
    ref = np.column_stack([np.interp(tt, truth[:, 0], truth[:, i]) for i in (1, 2)])
    ref_yaw = np.interp(tt, truth[:, 0], np.unwrap(truth[:, 3]))
    out, series = {}, {}
    for name, p in pose.items():
        d = p[k, :2] - ref
        dist = np.linalg.norm(d, axis=1)
        e_yaw = wrap(p[k, 2] - ref_yaw)
        row = dict(rmse_m=float(np.sqrt(np.mean(dist**2))), final_m=float(dist[-1]),
                   max_m=float(dist.max()), yaw_rmse_deg=float(np.degrees(np.sqrt(np.mean(e_yaw**2)))))
        series[name] = dict(t=tt - window[0], err=dist)
        if name in cov:
            c = cov[name][k]
            pxy = c[:, :2, :2]
            det = np.linalg.det(pxy)
            ok = det > 0
            nees = np.full(len(d), np.nan)
            nees[ok] = np.einsum('ni,nij,nj->n', d[ok], np.linalg.inv(pxy[ok]), d[ok])
            sig_yaw = np.sqrt(np.maximum(c[:, 2, 2], 1e-18))
            row.update(mean_nees_xy=float(np.nanmean(nees)),
                       within95_xy=float(np.nanmean(nees < CHI2_2DOF_95)),
                       yaw_within_2sigma=float(np.mean(np.abs(e_yaw) < 2 * sig_yaw)),
                       final_2sigma_m=float(2 * math.sqrt(np.linalg.eigvalsh(pxy[-1]).max())))
            series[name]['two_sigma'] = 2 * np.sqrt(np.maximum(
                np.linalg.eigvalsh(pxy)[:, 1], 0.))
        out[name] = row
    return out, series


def figure(rows, example, path, title):
    plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': GREY, 'ytick.color': GREY, 'axes.edgecolor': '#CBD6DE'})
    fig = plt.figure(figsize=(13, 11))
    grid = fig.add_gridspec(3, 3, height_ratios=[1.05, 1, 1], hspace=.62, wspace=.28,
                            left=.075, right=.98, top=.885, bottom=.06)
    fig.text(.075, .965, 'Heading models under a realistic MEMS gyro', fontsize=15, weight='bold')
    fig.text(.075, .935, title, color=GREY)

    def tidy(a):
        a.spines[['top', 'right']].set_visible(False)
        a.grid(color=RULE, axis='x')
        a.set_axisbelow(True)

    names = [k for k, *_ in VARIANTS]
    labels = {k: lab for k, lab, _ in VARIANTS}
    colors = {k: c for k, _, c in VARIANTS}
    rng = np.random.default_rng(0)

    def strip(axis, key, scale, names_, xlabel, ref=None, log=False):
        for j, name in enumerate(names_):
            v = np.array([r[key] for r in rows if r['variant'] == name]) * scale
            y = len(names_) - 1 - j
            axis.scatter(v, y + rng.uniform(-.17, .17, len(v)), s=16, color=colors[name],
                         alpha=.75, edgecolor='white', linewidth=.5, zorder=3)
            med = np.median(v)
            axis.plot([med, med], [y - .3, y + .3], color=INK, lw=2, zorder=4)
            axis.text(1.005, y, f'{med:.3g}' if med < 1000 else f'{med:.0f}', color=INK,
                      transform=axis.get_yaxis_transform(), va='center', fontsize=9)
        axis.set_yticks(range(len(names_)), [labels[n] for n in reversed(names_)])
        if ref is not None:
            axis.axvline(ref, color=GREY, lw=1, ls='--', zorder=2)
        if log:
            axis.set_xscale('log')
        axis.set_xlabel(xlabel)
        tidy(axis)

    a = fig.add_subplot(grid[0, :2])
    strip(a, 'rmse_m', 100, names, 'Position RMSE (cm, log)   ·   one dot per IMU error seed and run, bar = median', log=True)
    a.set_title('Accuracy: all IMU methods share one gyro heading', loc='left', fontsize=11)
    a = fig.add_subplot(grid[0, 2])
    strip(a, 'yaw_rmse_deg', 1, names[1:], 'Heading RMSE (deg)')
    a.set_yticklabels([])
    a.set_title('Heading RMSE', loc='left', fontsize=11)

    ek = list(EKFS)
    a = fig.add_subplot(grid[1, 0])
    strip(a, 'mean_nees_xy', 1, ek, 'Mean position NEES (log; ideal 2)', ref=2, log=True)
    a.set_title('Covariance honesty', loc='left', fontsize=11)
    a = fig.add_subplot(grid[1, 1])
    strip(a, 'within95_xy', 100, ek, 'Position error inside 95 % ellipse (%)', ref=95)
    a.set_yticklabels([])
    a.set_xlim(-3, 103)
    a = fig.add_subplot(grid[1, 2])
    strip(a, 'yaw_within_2sigma', 100, ek, 'Heading error inside ±2σ (%)', ref=95)
    a.set_yticklabels([])
    a.set_xlim(-3, 103)

    for j, name in enumerate(ek):
        a = fig.add_subplot(grid[2, j])
        s = example[name]
        a.plot(s['t'], 100 * s['err'], color=colors[name], lw=2, label='Actual error')
        a.plot(s['t'], 100 * s['two_sigma'], color=INK, lw=1.2, ls='--', label='EKF 2σ (largest axis)')
        a.set_title(labels[name], loc='left', fontsize=11)
        a.set_xlabel('Time since navigation start (s)')
        a.set_ylabel('cm' if j == 0 else '')
        a.spines[['top', 'right']].set_visible(False)
        a.grid(color=RULE)
        if j == 0:
            a.legend(frameon=False, loc='upper left', fontsize=9)
    fig.text(.075, .325, f"Example: {example['label']}", color=GREY, fontsize=9)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--seeds', type=int, default=20, help='IMU error seeds 0..N-1 per run')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    out = args.out or ROOT / 'runs' / f"heading-models-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    rows, example = [], None
    for folder in args.runs:
        result = json.loads((folder / 'trial/result.json').read_text())
        window = (result['start_sim_s'], result['start_sim_s'] + result['elapsed_s'])
        truth = np.loadtxt(folder / 'truth.csv', delimiter=',', skiprows=1)
        settings = json.loads((folder / 'settings.json').read_text())
        rates, wheel = read_bag(folder)
        online_seed = settings.get('sensor_seed', settings.get('seed'))
        for seed in range(args.seeds):
            t, pose, cov = replay(wheel, imu_yaw(rates, seed))
            scores, series = score(t, pose, cov, truth, window)
            for name, row in scores.items():
                rows.append(dict(run=folder.name, seed=seed, variant=name, **row))
            if example is None or (seed == online_seed and folder == args.runs[0]):
                example = dict(series, label=f'{folder.name}, IMU seed {seed}')
        print(f'{folder.name}: {args.seeds} seeds done', flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('run', 'seed', 'variant'), k))
    with (out / 'paired.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for name, label, _ in VARIANTS:
        group = [r for r in rows if r['variant'] == name]
        summary[name] = {'label': label, 'n': len(group)}
        for key in ('rmse_m', 'final_m', 'max_m', 'yaw_rmse_deg', 'mean_nees_xy', 'within95_xy',
                    'yaw_within_2sigma', 'final_2sigma_m'):
            v = [r[key] for r in group if key in r]
            if v:
                summary[name][key] = dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    title = (f"{len(args.runs)} recorded run(s) × {args.seeds} IMU error seeds, identical wheel and gyro "
             f"samples per estimator. Paths are those driven online.")
    figure(rows, example, out / 'heading_models.png', title)
    print(f"\n{'variant':34s} {'RMSE cm (med/p90)':>18s} {'final cm':>9s} {'yaw°':>6s} "
          f"{'NEES':>8s} {'in95%':>6s} {'yaw±2σ%':>8s}")
    for name, s in summary.items():
        def g(key, scale=1., fmt='.1f'):
            return format(s[key]['median'] * scale, fmt) if key in s else '—'
        print(f"{s['label']:34s} {g('rmse_m', 100):>8s} / {format(s['rmse_m']['p90'] * 100, '.1f'):>7s} "
              f"{g('final_m', 100):>9s} {g('yaw_rmse_deg', 1, '.2f'):>6s} {g('mean_nees_xy', 1, '.1f'):>8s} "
              f"{g('within95_xy', 100, '.0f'):>6s} {g('yaw_within_2sigma', 100, '.0f'):>8s}")
    print(f'\nOutput: {out}')


if __name__ == '__main__':
    main()
