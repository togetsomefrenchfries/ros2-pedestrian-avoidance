"""Explain how each direct-route trial ended, using the Gazebo truth it recorded.

For every run folder written by evaluation.direct this tool finds the obstacle
the robot touched (from the contact monitor log) or its closest approach,
replays the staging decisions in the seconds before, and sorts the run into a
failure mode:

    reversal   A crossing was reserved, the obstacle then turned around on its
               sweep, the reservation was dropped and the robot stopped inside
               the obstacle's path. The constant-velocity forecast cannot see
               a turnaround.
    held       The robot was waiting at a staging line that was too close to
               the obstacle's path, and the obstacle hit it there.
    moving     The robot was still driving at contact.
    near miss  Goal reached, but the true gap fell below 5 cm.
    clean      Goal reached with a larger gap.

It also scores every LiDAR track forecast against the true obstacle position:
the error at each lead and how often the truth fell inside the forecast's 90 %
ellipse. Ground truth is only read here, offline.

    python3 -m evaluation.diagnose_direct runs/direct-sweep [--mode predictive]

Writes diagnosis.json next to each run, and diagnosis.md, diagnosis.csv,
forecast_error.csv and diagnosis.png in the folder.
"""
import argparse
from bisect import bisect_left
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re

import numpy as np

from evaluation.direct import OBSTACLE_RADIUS, ROBOT_RADIUS

CONTACT = OBSTACLE_RADIUS + ROBOT_RADIUS
CHI2_90_2D = 4.605
NEAR_MISS_M = 0.05
STOPPED_MPS = 0.05
ASSOCIATE_M = 0.5
LOOKBACK_S = 15.0


def read_csv(path):
    with open(path, newline='') as stream:
        return list(csv.DictReader(stream))


def load(folder):
    metrics = json.loads((folder / 'metrics.json').read_text())
    trial = read_csv(folder / 'trial/trial.csv')
    robot = np.loadtxt(folder / 'truth.csv', delimiter=',', skiprows=1, ndmin=2)
    obstacles = defaultdict(list)
    for row in read_csv(folder / 'obstacles.csv'):
        obstacles[row['name']].append((float(row['sim_s']), float(row['x_m']), float(row['y_m'])))
    obstacles = {name: np.array(rows) for name, rows in obstacles.items()}
    tracks = defaultdict(lambda: defaultdict(list))  # scan -> lead -> rows
    for row in read_csv(folder / 'trial/tracks.csv'):
        tracks[float(row['scan_s'])][float(row['lead_s'])].append(row)
    log = (folder / 'environment.log').read_text(errors='replace')
    contact = re.search(r'Contact with (\S+?)\.', log)
    return metrics, trial, robot, obstacles, tracks, contact.group(1) if contact else None


def position(track, t):
    return np.array([np.interp(t, track[:, 0], track[:, i]) for i in (1, 2)])


def lateral_speed(track, t):
    return (np.interp(t + .1, track[:, 0], track[:, 2]) - np.interp(t - .1, track[:, 0], track[:, 2])) / .2


def nearest_track(rows, point):
    best = min(rows, key=lambda r: math.hypot(float(r['x_m']) - point[0], float(r['y_m']) - point[1]),
               default=None)
    if best is None or math.hypot(float(best['x_m']) - point[0], float(best['y_m']) - point[1]) > ASSOCIATE_M:
        return None
    return best


def counterfactual(robot, truth, t0, plan, horizon=6.0, accel=0.45, top=0.45, step=0.02):
    """Smallest true gap if, from t0, the robot drove straight on with full
    acceleration to the 0.45 m/s direct cap, or braked to a stop and waited."""
    x = np.interp(t0, robot[:, 0], robot[:, 1])
    y = np.interp(t0, robot[:, 0], robot[:, 2])
    v = (x - np.interp(t0 - .2, robot[:, 0], robot[:, 1])) / .2
    gap = math.inf
    for t in np.arange(t0, min(t0 + horizon, truth[-1, 0]), step):
        gap = min(gap, math.hypot(*(position(truth, t) - (x, y))) - CONTACT)
        v = min(top, v + accel * step) if plan == 'accelerate' else max(0., v - accel * step)
        x += v * step
    return gap


def forecast_errors(obstacles, tracks):
    """Per lead: error of every forecast whose track is associated with an obstacle."""
    out = defaultdict(list)
    for scan, leads in tracks.items():
        for row in leads.get(0.0, []):
            point = (float(row['x_m']), float(row['y_m']))
            name, gap = min(((n, math.hypot(*(position(o, scan) - point))) for n, o in obstacles.items()),
                            key=lambda item: item[1])
            if gap > ASSOCIATE_M:
                continue
            truth = obstacles[name]
            for lead, rows in leads.items():
                match = next((r for r in rows if r['track_id'] == row['track_id']), None)
                if match is None or scan + lead > truth[-1, 0]:
                    continue
                error = np.array([float(match['x_m']), float(match['y_m'])]) - position(truth, scan + lead)
                cov = np.array([[float(match['variance_x_m2']), float(match['covariance_xy_m2'])],
                                [float(match['covariance_xy_m2']), float(match['variance_y_m2'])]])
                try:
                    inside = float(error @ np.linalg.solve(cov, error)) <= CHI2_90_2D
                except np.linalg.LinAlgError:
                    inside = False
                out[lead].append((float(np.linalg.norm(error)), inside, match['moving'] == '1'))
    return out


def diagnose(folder):
    metrics, trial, robot, obstacles, tracks, contact = load(folder)
    start = float(trial[0]['sim_s'])
    times = np.array([float(r['sim_s']) for r in trial])
    collided = metrics['outcome'] == 'collision'
    if collided and contact in obstacles:
        name, event = contact, float(trial[-1]['sim_s'])
    else:
        name, event = metrics.get('closest_obstacle'), metrics.get('closest_sim_s', times[-1])
    truth = obstacles[name]
    row = trial[min(len(trial) - 1, int(np.searchsorted(times, event)))]
    rx = np.interp(event, robot[:, 0], robot[:, 1])
    ry = np.interp(event, robot[:, 0], robot[:, 2])
    speed = math.hypot(np.interp(event, robot[:, 0], robot[:, 1]) - np.interp(event - .3, robot[:, 0], robot[:, 1]),
                       np.interp(event, robot[:, 0], robot[:, 2]) - np.interp(event - .3, robot[:, 0], robot[:, 2])) / .3
    gap = math.hypot(*(position(truth, event) - (rx, ry))) - CONTACT

    # Last reservation that started inside the look-back window.
    window = [r for r in trial if event - LOOKBACK_S <= float(r['sim_s']) <= event]
    reserved_at = dropped_at = None
    for before, after in zip(window, window[1:]):
        if not before['crossing_speed_mps'] and after['crossing_speed_mps']:
            reserved_at, dropped_at = float(after['sim_s']), None
        if before['crossing_speed_mps'] and not after['crossing_speed_mps']:
            dropped_at = float(after['sim_s'])
    peak_reserved = max((float(r['crossing_speed_mps']) for r in window
                         if r['crossing_speed_mps'] and reserved_at and float(r['sim_s']) >= reserved_at),
                        default=None)
    reversed_after = False
    forecast = None
    if reserved_at is not None:
        # The sweep direction at the reservation, then any later motion the
        # other way faster than 0.1 m/s: the obstacle turned around.
        initial = lateral_speed(truth, reserved_at)
        later = [lateral_speed(truth, t) for t in np.arange(reserved_at, event, .1)]
        reversed_after = abs(initial) > .1 and any(v * np.sign(initial) < -.1 for v in later)
        scans = sorted(tracks)
        scan = scans[max(0, bisect_left(scans, reserved_at) - 1)]
        track = nearest_track(tracks[scan].get(0.0, []), position(truth, scan))
        if track is not None:
            forecast = {}
            for lead, rows in sorted(tracks[scan].items()):
                match = next((r for r in rows if r['track_id'] == track['track_id']), None)
                if match is not None and lead > 0:
                    actual = position(truth, scan + lead)
                    forecast[lead] = dict(predicted_y=float(match['y_m']), true_y=float(actual[1]),
                                          error_m=float(math.hypot(float(match['x_m']) - actual[0],
                                                                   float(match['y_m']) - actual[1])))

    escape = None
    if dropped_at is not None:
        escape = {plan: round(counterfactual(robot, truth, dropped_at, plan), 3)
                  for plan in ('accelerate', 'brake')}

    reason = row['staging_reason']
    if not collided:
        mode = 'near miss' if metrics.get('min_clearance_m', 1) < NEAR_MISS_M else 'clean'
    elif speed > STOPPED_MPS:
        mode = 'moving'
    elif reserved_at is not None and dropped_at is not None and reversed_after:
        mode = 'reversal'
    elif 'holding before entry' in reason or 'wait before sweep' in reason:
        mode = 'held'
    else:
        mode = 'other'
    result = dict(run=folder.name, outcome=metrics['outcome'], mode=mode, obstacle=name,
                  event_s=round(event - start, 2), robot_x_m=round(rx, 3), robot_speed_mps=round(speed, 3),
                  path_offset_m=round(float(position(truth, event)[0] - rx), 3), gap_m=round(gap, 3),
                  min_clearance_m=metrics.get('min_clearance_m'), stage=row['crossing_stage'], reason=reason,
                  reserved_s=None if reserved_at is None else round(reserved_at - start, 2),
                  dropped_s=None if dropped_at is None else round(dropped_at - start, 2),
                  peak_reserved_mps=peak_reserved, obstacle_reversed=reversed_after,
                  gap_if_from_drop_m=escape,
                  forecast_at_reservation=forecast)
    (folder / 'diagnosis.json').write_text(json.dumps(result, indent=2))
    return result, (trial, robot, truth, tracks, start, reserved_at, event)


def plot(cases, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    blue, orange, green, gray = '#257de0', '#f47230', '#00b894', '#8a8f98'
    columns = 3
    rows = math.ceil(len(cases) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.0 * rows), squeeze=False)
    for axis, (result, (trial, robot, truth, tracks, start, reserved_at, event)) in zip(axes.flat, cases):
        t = np.arange(max(start, event - 12), event + .05, .05)
        oy = np.interp(t, truth[:, 0], truth[:, 2])
        ox = np.interp(t, truth[:, 0], truth[:, 1])
        rx = np.interp(t, robot[:, 0], robot[:, 1])
        in_path = np.abs(ox - rx) < CONTACT
        axis.fill_between(t - start, -2, 2, where=in_path, color=orange, alpha=.15, lw=0,
                          label='robot in obstacle path')
        axis.plot(t - start, oy, color=blue, lw=2, label='obstacle y (truth)')
        if reserved_at is not None and result['forecast_at_reservation']:
            leads = sorted(result['forecast_at_reservation'])
            ys = [result['forecast_at_reservation'][lead]['predicted_y'] for lead in leads]
            axis.plot([reserved_at - start + lead for lead in leads], ys, '--', color=green, lw=2,
                      marker='o', ms=3, label='CV forecast at reservation')
            axis.axvline(reserved_at - start, color=green, lw=1)
        if result['dropped_s'] is not None:
            axis.axvline(result['dropped_s'], color=gray, lw=1, ls=':')
        axis.axhline(0, color='#222222', lw=.8)
        axis.set_ylim(-2, 2)
        label = re.match(r'direct-(.+)-(?:predictive|reactive)-s(\d+)-', result['run'])
        name = f'{label.group(1)}, seed {label.group(2)}' if label else result['run']
        axis.set_title(f"{name} — {result['mode']}", fontsize=9)
        axis.set_xlabel('trial time (s)', fontsize=8)
        axis.set_ylabel('lateral y (m)', fontsize=8)
        axis.tick_params(labelsize=7)
        axis.grid(alpha=.25)
    for axis in list(axes.flat)[len(cases):]:
        axis.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=8, frameon=False)
    fig.suptitle('Contacted obstacle across the route (y = 0). Green line: reservation; dotted: dropped.',
                 fontsize=10)
    fig.tight_layout(rect=(0, .05, 1, .96))
    fig.savefig(target, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--mode', choices=('predictive', 'reactive', 'all'), default='predictive')
    args = parser.parse_args()
    runs = [p.parent for p in sorted(args.folder.glob('*/obstacles.csv'))
            if args.mode == 'all' or f'-{args.mode}-' in p.parent.name]
    runs = [r for r in runs if (r / 'metrics.json').exists()]
    if not runs:
        raise SystemExit(f'No direct runs under {args.folder}')
    cases, errors = [], defaultdict(list)
    for run in runs:
        result, data = diagnose(run)
        cases.append((result, data))
        _, _, _, obstacles, tracks, _ = load(run)
        for lead, values in forecast_errors(obstacles, tracks).items():
            errors[lead].extend(values)
    fields = ('run', 'outcome', 'mode', 'obstacle', 'event_s', 'robot_speed_mps', 'path_offset_m', 'gap_m',
              'stage', 'reason', 'reserved_s', 'dropped_s', 'peak_reserved_mps', 'obstacle_reversed')
    with (args.folder / 'diagnosis.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(result for result, _ in cases)
    with (args.folder / 'forecast_error.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['lead_s', 'samples', 'median_error_m', 'p90_error_m', 'inside_90pct_ellipse'])
        table = []
        for lead in sorted(errors):
            values = np.array([e for e, _, _ in errors[lead]])
            inside = np.mean([i for _, i, _ in errors[lead]])
            row = [lead, len(values), np.median(values), np.percentile(values, 90), inside]
            writer.writerow(row)
            table.append(row)

    counts = defaultdict(int)
    for result, _ in cases:
        counts[result['mode']] += 1
    lines = ['# Direct-route diagnosis', '',
             f'{len(cases)} runs from `{args.folder}`. Modes are defined in '
             '`python3 -m evaluation.diagnose_direct --help`.', '',
             '| mode | runs |', '| --- | --- |']
    lines += [f'| {mode} | {n} |' for mode, n in sorted(counts.items(), key=lambda i: -i[1])]
    lines += ['', '| run | mode | obstacle | event (s) | robot speed | path offset (m) | stage / reason |'
              ' reserved → dropped (s) | peak reserved |',
              '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for result, _ in cases:
        lines.append(f"| {result['run']} | {result['mode']} | {result['obstacle']} | {result['event_s']} | "
                     f"{result['robot_speed_mps']:.2f} | {result['path_offset_m']:+.2f} | "
                     f"{result['stage'] or '-'} / {result['reason']} | {result['reserved_s']} → "
                     f"{result['dropped_s']} | {result['peak_reserved_mps']} |")
    lines += ['', '## Track forecast error against truth', '',
              '| lead (s) | samples | median error (m) | 90th pct (m) | inside 90 % ellipse |',
              '| --- | --- | --- | --- | --- |']
    lines += [f'| {lead:.1f} | {n} | {med:.2f} | {p90:.2f} | {inside:.0%} |'
              for lead, n, med, p90, inside in table]
    (args.folder / 'diagnosis.md').write_text('\n'.join(lines) + '\n')
    failed = [case for case in cases if case[0]['outcome'] != 'goal' or case[0]['mode'] == 'near miss']
    if failed:
        plot(failed, args.folder / 'diagnosis.png')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
