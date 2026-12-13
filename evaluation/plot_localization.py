"""Plot each estimator's believed path against the Gazebo path, one panel per run.

Usage: python3 -m evaluation.plot_localization OUT.png WHEEL_RUN IMU_RUN EKF_RUN
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from evaluation.aisle_metrics import alignment
from simulation.scenario import routes

NAMES = ('Wheel odometry only', 'Wheel + IMU heading (direct)', 'Wheel + IMU heading (EKF)')
COLORS = ('#257de0', '#f47230', '#00b894')
INK, GREY, RULE = '#191919', '#666666', '#E4EBF0'


def draw_arena(axis, seed):
    for route in routes(seed):
        dy = np.array([-route.amplitude, route.amplitude])
        axis.plot(route.x + dy * np.sin(route.tilt), dy * np.cos(route.tilt),
                  color='#E8EEF2', lw=4, solid_capstyle='round', zorder=1)
    axis.axhline(-3.68, color=GREY, lw=1.2)
    axis.add_patch(Rectangle((9.725, -3.35), .55, .5, angle=np.degrees(-.35),
                             rotation_point='center', facecolor='#B8C4CE'))
    axis.scatter(15, 0, marker='*', s=150, color=INK, zorder=6)


def plot(out, folders):
    plt.rcParams.update({'font.size': 10.5, 'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': GREY, 'ytick.color': GREY, 'axes.edgecolor': '#CBD6DE'})
    fig = plt.figure(figsize=(12, 13))
    grid = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1, 1.05], hspace=.75,
                            left=.08, right=.97, top=.875, bottom=.05)
    seed = json.loads((folders[0] / 'settings.json').read_text())['seed']
    fig.text(.08, .955, 'Self-localization: believed path vs actual path', fontsize=18, weight='bold')
    fig.text(.08, .93, f'Aisle trial, 12 moving obstacles, seed {seed}, Predictive DWB. '
             'Dashed: pose published on /odom. Solid: Gazebo ground truth.', color=GREY)
    errors = fig.add_subplot(grid[3])
    rows = []
    for i, (folder, name, color) in enumerate(zip(folders, NAMES, COLORS)):
        metrics = json.loads((folder / 'metrics.json').read_text())
        ticks, actual, err, yaw = alignment(folder)
        truth = np.loadtxt(folder / 'truth.csv', delimiter=',', skiprows=1, ndmin=2)
        truth = truth[truth[:, 0] <= ticks[-1, 0] + .5]
        axis = fig.add_subplot(grid[i])
        draw_arena(axis, seed)
        axis.plot(truth[:, 1], truth[:, 2], color=INK, lw=2.2, label='Actual (Gazebo)', zorder=3)
        axis.plot(ticks[:, 2], ticks[:, 3], '--', color=color, lw=2.2, label='Believed (/odom)', zorder=4)
        if metrics['outcome'] == 'collision':
            axis.scatter(truth[-1, 1], truth[-1, 2], marker='X', s=110, color=INK, zorder=7)
            axis.scatter(ticks[-1, 2], ticks[-1, 3], marker='X', s=110, color=color, zorder=7)
        rmse = float(np.sqrt(np.mean(err**2)))
        axis.set_title(f'{name}\n', loc='left', fontsize=12.5, weight='bold')
        axis.text(0, 1.04, f'Outcome: {metrics["outcome"]} after {metrics["elapsed_s"]:.1f} s    ·    '
                  f'position RMSE {rmse * 100:.1f} cm, max {err.max() * 100:.1f} cm    ·    '
                  f'mean |yaw error| {yaw.mean():.2f}°', transform=axis.transAxes, color=GREY, fontsize=10)
        axis.set(xlim=(-.4, 15.6), ylim=(-4, .8), xlabel='x (m)', ylabel='y (m)')
        axis.set_aspect('equal', adjustable='box')
        axis.spines[['top', 'right']].set_visible(False)
        axis.legend(loc='lower right', frameon=False, ncol=2, fontsize=9.5)
        errors.plot(ticks[:, 1], err, color=color, lw=2, label=f'{name}  (RMSE {rmse * 100:.1f} cm)')
        rows.append(dict(method=name, run=folder.name, outcome=metrics['outcome'],
                         elapsed_s=round(metrics['elapsed_s'], 2), position_rmse_m=round(rmse, 4),
                         max_position_error_m=round(float(err.max()), 4),
                         mean_abs_yaw_error_deg=round(float(yaw.mean()), 3),
                         true_goal_distance_m=metrics.get('true_goal_distance_m')))
    errors.set_yscale('log')
    errors.set(xlabel='Elapsed time since navigation start (s)', ylabel='Position error (m, log)')
    errors.set_title('Distance between believed and actual position', loc='left', fontsize=11)
    errors.spines[['top', 'right']].set_visible(False)
    errors.grid(axis='y', color=RULE, which='major')
    errors.legend(loc='upper right', frameon=False, fontsize=9.5)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    out.with_suffix('.json').write_text(json.dumps(rows, indent=2))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('runs', type=Path, nargs=3)
    args = parser.parse_args()
    print(json.dumps(plot(args.out, args.runs), indent=2))
