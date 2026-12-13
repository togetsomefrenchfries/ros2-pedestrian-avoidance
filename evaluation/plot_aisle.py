"""Compare a baseline with one variant using the recorded Gazebo poses."""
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


def plot(baseline, variant):
    before, after = [json.loads((d / 'metrics.json').read_text()) for d in (baseline, variant)]
    if abs(before['start_sim_s'] - after['start_sim_s']) > .15:
        raise ValueError('Different start times')
    if (baseline / 'arena.sdf').read_bytes() != (variant / 'arena.sdf').read_bytes():
        raise ValueError('Different arenas')
    settings = json.loads((variant / 'settings.json').read_text())
    a, truth_a, err_a, _ = alignment(baseline)
    b, truth_b, err_b, _ = alignment(variant)
    end = min(a[-1, 1], b[-1, 1])
    ink, red, green, grey = '#162D41', '#C54C32', '#007C74', '#65788A'
    plt.rcParams.update({'font.size': 11, 'text.color': ink, 'axes.labelcolor': ink,
                         'xtick.color': grey, 'ytick.color': grey, 'axes.edgecolor': '#CBD6DE'})
    fig, (arena, errors) = plt.subplots(2, 1, figsize=(12, 7.5), height_ratios=[1.5, 1])
    fig.subplots_adjust(left=.08, right=.96, top=.81, bottom=.1, hspace=.54)
    fig.text(.08, .935, 'Aisle test   /   Where the robot actually drove', fontsize=19, weight='bold')
    fig.text(.08, .884, f"12 moving obstacles     •     Seed {settings['seed']}     •     "
             f"Start {after['start_sim_s']:.1f} s     •     Predictive DWB", color=grey)
    for axis in (arena, errors):
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', color='#E4EBF0')
        axis.set_axisbelow(True)
    for route in routes(settings['seed']):
        dy = np.array([-route.amplitude, route.amplitude])
        arena.plot(route.x + dy * np.sin(route.tilt), dy * np.cos(route.tilt),
                   color='#DAE3EA', lw=4, solid_capstyle='round')
    arena.axhline(-3.68, color=grey, lw=1.5)
    arena.add_patch(Rectangle((9.725, -3.35), .55, .5, angle=np.degrees(-.35),
                              rotation_point='center', facecolor=grey))
    arena.plot(a[:, 2], a[:, 3], '--', color=grey, lw=2, label='Original estimate')
    arena.plot(*truth_a[:, :2].T, color=red, lw=2.8, label='Original actual')
    arena.plot(*truth_b[:, :2].T, color=green, lw=2.6, label='Variant actual')
    arena.scatter(15, 0, marker='*', s=170, color=ink, label='Goal', zorder=5)
    for data, result, color in ((truth_a, before, red), (truth_b, after, green)):
        if result['outcome'] == 'collision':
            arena.scatter(*data[-1, :2], marker='X', s=120, color=color, zorder=6)
    arena.set(xlim=(-.4, 15.6), ylim=(-4, .65), xlabel='X position (m)', ylabel='Y position (m)')
    arena.legend(loc='lower left', bbox_to_anchor=(0., 1.), ncol=4, frameon=False, borderaxespad=0)
    for ticks, err, name, color in ((a, err_a, 'Original', red), (b, err_b, 'Variant', green)):
        keep = ticks[:, 1] <= end
        rmse = np.sqrt(np.mean(err[keep]**2))
        errors.plot(ticks[keep, 1], err[keep], color=color, lw=2.6,
                    label=f'{name}    RMSE {rmse:.3f} m')
    errors.set(xlim=(0, end), xlabel='Elapsed time over the shared interval (s)',
               ylabel='Position error (m)')
    errors.legend(loc='upper left', frameon=False)
    fig.savefig(variant / 'comparison.png', dpi=155)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('variant', type=Path)
    args = parser.parse_args()
    plot(args.baseline, args.variant)
