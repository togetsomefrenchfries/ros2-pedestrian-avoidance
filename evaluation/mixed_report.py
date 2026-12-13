"""Summarize mixed6 straight-route runs from logs and Gazebo truth.

For each run folder: outcome, time, the smallest true footprint gap while the
trial was active (obstacle_truth.csv, robot radius 0.105 m), how far the
robot left the centreline, time spent reversing, supervisor takeovers, and
how the IMM classified each kind of obstacle. Tracks are matched offline to
the nearest true obstacle within 0.35 m; the motion kind comes from the
model name (belt, shm, arc, stop_go), and the stop-and-go lane is split into
its moving and paused phases from truth.

    python3 -m evaluation.mixed_report runs/straight-layered-...  [more runs]
"""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

KINDS = ('belt', 'shm', 'arc', 'stop_go')


def kind_of(name):
    return next((kind for kind in KINDS if kind in name), 'other')


def load_truth(folder):
    by_time = defaultdict(list)
    with (folder / 'obstacle_truth.csv').open() as stream:
        for row in csv.DictReader(stream):
            by_time[round(float(row['sim_s']), 2)].append(
                (row['name'], float(row['x_m']), float(row['y_m']),
                 float(row['robot_x_m']), float(row['robot_y_m']), float(row['footprint_gap_m'])))
    times = np.array(sorted(by_time))
    return times, by_time


def report(folder):
    folder = Path(folder)
    result = json.loads((folder / 'trial/result.json').read_text())
    with (folder / 'trial/trial.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    start = result['start_sim_s']
    end = float(rows[-1]['sim_s']) if rows else start
    times, truth = load_truth(folder)
    active = times[(times >= start) & (times <= end)]
    gap, gap_name, gap_time = np.inf, None, None
    for t in active:
        for name, *_, g in truth[t]:
            if g < gap:
                gap, gap_name, gap_time = g, name, t - start
    speeds = np.array([float(r['command_speed_mps']) for r in rows]) if rows else np.zeros(1)
    offsets = np.array([abs(float(r['odom_y_m'])) for r in rows]) if rows else np.zeros(1)
    supervisor = [r.get('supervisor', '') for r in rows]
    takeovers = sum(1 for a, b in zip([''] + supervisor, supervisor)
                    if b and not b.startswith(('planner', 'pass')) and
                    (not a or a.startswith(('planner', 'pass'))))
    escape_actions = defaultdict(int)
    for s in supervisor:
        if s and not s.startswith(('planner', 'pass')):
            escape_actions[s.split(':')[0]] += 1

    # IMM classification against truth, per obstacle kind.
    modes = defaultdict(lambda: np.zeros(3))
    counts = defaultdict(int)
    track_file = folder / 'trial/tracks.csv'
    if track_file.exists() and len(times):
        with track_file.open() as stream:
            for row in csv.DictReader(stream):
                if row['lead_s'] != '0.0' or row['observed_in_scan'] != '1' or not row.get('p_stationary'):
                    continue
                if row['p_stationary'] in ('', 'nan'):
                    continue
                t = float(row['scan_s'])
                index = np.searchsorted(times, t)
                if index >= len(times):
                    continue
                here, previous = truth[times[index]], truth[times[max(index - 5, 0)]]
                x, y = float(row['x_m']), float(row['y_m'])
                name, tx, ty, *_ = min(here, key=lambda o: (o[1] - x)**2 + (o[2] - y)**2)
                if np.hypot(tx - x, ty - y) > 0.35:
                    continue
                kind = kind_of(name)
                if kind == 'stop_go':
                    before = next((o for o in previous if o[0] == name), None)
                    moved = before is not None and np.hypot(tx - before[1], ty - before[2]) > 0.02
                    kind = 'stop_go moving' if moved else 'stop_go paused'
                modes[kind] += [float(row['p_stationary']), float(row['p_uniform']), float(row['p_maneuver'])]
                counts[kind] += 1
    imm = {kind: dict(zip(('stationary', 'uniform', 'maneuver'),
                          np.round(modes[kind] / counts[kind], 2).tolist()), scans=counts[kind])
           for kind in sorted(counts)}
    return dict(run=folder.name, outcome=result['outcome'], elapsed_s=round(result['elapsed_s'], 1),
                min_gap_m=round(float(gap), 3) if np.isfinite(gap) else None,
                min_gap_obstacle=gap_name, min_gap_at_s=None if gap_time is None else round(gap_time, 1),
                max_offset_m=round(float(offsets.max()), 2),
                reversing_s=round(0.1 * int((speeds < -0.01).sum()), 1),
                takeovers=takeovers, escape_ticks=dict(escape_actions), imm=imm)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folders', nargs='+', type=Path)
    args = parser.parse_args()
    for folder in args.folders:
        summary = report(folder)
        (folder / 'mixed_report.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
