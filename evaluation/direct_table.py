"""Tabulate direct-route trials written by evaluation.direct.

    python3 -m evaluation.direct_table runs/direct-sweep
"""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

COLUMNS = ('crowd', 'mode', 'seed', 'outcome', 'elapsed_s', 'true_goal_distance_m',
           'min_clearance_m', 'closest_obstacle', 'low_speed_s', 'folder')


def load(folder):
    rows = []
    for path in sorted(folder.glob('*/metrics.json')):
        data = json.loads(path.read_text())
        motion = data.get('motion') or {}
        rows.append(dict(crowd=data.get('crowd'), mode=motion.get('mode'), seed=data.get('seed'),
                         outcome=data.get('outcome'), elapsed_s=data.get('elapsed_s'),
                         true_goal_distance_m=data.get('true_goal_distance_m'),
                         min_clearance_m=data.get('min_clearance_m'),
                         closest_obstacle=data.get('closest_obstacle'),
                         low_speed_s=motion.get('low_speed_s'), folder=path.parent.name))
    return rows


def fmt(value):
    return f'{value:.2f}' if isinstance(value, float) else ('' if value is None else str(value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    folder = parser.parse_args().folder
    rows = load(folder)
    if not rows:
        raise SystemExit(f'No metrics.json under {folder}')
    with (folder / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print('| ' + ' | '.join(COLUMNS[:-1]) + ' |')
    print('|' + ' --- |' * (len(COLUMNS) - 1))
    for row in sorted(rows, key=lambda r: (r['crowd'] or '', r['mode'] or '', r['seed'] or 0)):
        print('| ' + ' | '.join(fmt(row[c]) for c in COLUMNS[:-1]) + ' |')
    groups = defaultdict(list)
    for row in rows:
        groups[row['crowd'], row['mode']].append(row)
    print('\n| crowd | mode | runs | goal | collision | other | mean time to goal (s) | min clearance (m) |')
    print('| --- | --- | --- | --- | --- | --- | --- | --- |')
    for (crowd, mode), group in sorted(groups.items()):
        goals = [r for r in group if r['outcome'] == 'goal']
        hits = sum(r['outcome'] == 'collision' for r in group)
        times = [r['elapsed_s'] for r in goals]
        gaps = [r['min_clearance_m'] for r in group if r['min_clearance_m'] is not None]
        print(f'| {crowd} | {mode} | {len(group)} | {len(goals)} | {hits} | '
              f'{len(group) - len(goals) - hits} | '
              f'{fmt(sum(times) / len(times)) if times else "-"} | '
              f'{fmt(min(gaps)) if gaps else "-"} |')
    print(f'\nWrote {folder / "summary.csv"}')


if __name__ == '__main__':
    main()
