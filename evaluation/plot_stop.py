"""Compare odometry speed before and after retaining stopped tracks."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_run(folder):
    summary = json.loads((folder / 'comparison.json').read_text())
    if summary['case'] != 'stop' or not summary['matched_start']:
        raise ValueError(f'{folder}: expected a matched stop experiment')
    traces = {}
    for mode in ('fixed', 'predictive'):
        result = summary[mode]
        with (folder / mode / 'trial/trial.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        traces[mode] = ([float(r['sim_s']) for r in rows],
                        [float(r['odom_speed_mps']) for r in rows], result)
    return summary, traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path)
    parser.add_argument('retained', type=Path)
    args = parser.parse_args()
    before, original = read_run(args.original)
    after, retained = read_run(args.retained)
    if before.get('retain_stopped', False) or not after['retain_stopped']:
        parser.error('Expected the original run first and the retained-track run second')
    for key in ('seed', 'motion_start_sim_s', 'command_hold_sim_s', 'requested_start_sim_s'):
        if before[key] != after[key]:
            parser.error(f'Different {key} across runs')
    if (args.original / 'controller.yaml').read_bytes() != (args.retained / 'controller.yaml').read_bytes():
        parser.error('Different controller configurations')
    start, end = before['command_hold_sim_s']
    figure, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, layout='constrained')
    for ax, mode, title in zip(axes, ('fixed', 'predictive'),
                               ('Fixed margin', 'Uncertainty-aware margin')):
        ax.set_title(title, loc='left', weight='bold')
        ax.axvspan(start, end, color='#ece8d9', zorder=0)
        ax.text((start + end) / 2, .263, 'Hold', ha='center', color='#725e24')
        for data, name, color, style in [(original, 'Original', '#bf471e', '--'),
                                         (retained, 'Retained', '#00756c', '-')]:
            t, speed, result = data[mode]
            label = f"{name}   /   {result['outcome']} after {result['elapsed_s']:.2f} s"
            ax.plot(t, speed, style, lw=2, color=color, label=label)
            ax.scatter(t[-1], speed[-1], color=color, marker='x' if result['outcome']=='collision'
                       else 'o', s=55, zorder=4)
        ax.set_ylim(-.02, .305)
        ax.set_yticks([0., .1, .2])
        ax.set_ylabel('Robot speed (m/s)')
        ax.grid(axis='y', color='#dddddd', linewidth=.7)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(loc='upper right', frameon=False, fontsize=9)
    axes[-1].set_xlabel('Simulation time (s)    /    Shading marks the obstacle hold command')
    output = args.retained / 'stop-comparison.png'
    figure.savefig(output, dpi=155)
    print(output)


if __name__ == '__main__':
    main()
