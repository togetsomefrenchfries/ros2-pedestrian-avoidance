"""Offline replay of finished trials without Gazebo.

Turns a run directory's logs into one self-contained HTML page with a top-down
animated view: true robot pose (truth.csv), believed pose (/odom samples in
trial/trial.csv), true obstacle poses (obstacles.csv, or the seeded sweep
schedule when that file is missing), LiDAR tracks with their forecast, raw
LiDAR returns from the bag, the reference path, and time series of true
clearance and speed. Open the page in any browser.

    python3 -m evaluation.replay runs/direct-sweep/direct-sparse4-slow-predictive-s7-im_9eqoh
    python3 -m evaluation.replay runs/direct-sweep          # every finished run inside, plus an index page
    python3 -m evaluation.replay RUN --no-scan              # skip the bag (smaller, faster)

Each run gets RUN/replay.html. A folder of runs also gets FOLDER/replay_index.html.
Source ROS 2 Jazzy first so the bag can be read; without it the scan layer is
left out and everything else still works.
"""
import argparse
import base64
import csv
import glob
import html
import json
import math
from pathlib import Path
import sqlite3
import xml.etree.ElementTree as ET

import numpy as np

from simulation.scenario import CROSSING_GOAL_X, GOAL_X, load_spec, routes

ROBOT_RADIUS = 0.105  # Burger body, as in evaluation.direct
STEP = 0.1            # replay frame period, s
TRACK_LEADS = (0.0, 1.0, 2.0)


def read_csv(path):
    with open(path) as stream:
        return list(csv.DictReader(stream))


def num(value):
    try:
        out = float(value)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError):
        return None


def r3(value):
    return None if value is None else round(float(value), 3)


def parse_arena(path):
    """Static boxes and moving-obstacle radii from the generated SDF."""
    root = ET.parse(path).getroot()
    world = root.find('world')
    statics, radii = [], {}
    for model in world.findall('model'):
        name = model.get('name')
        pose = [float(v) for v in (model.findtext('pose') or '0 0 0 0 0 0').split()]
        geometry = model.find('.//collision/geometry')
        if geometry is None:
            geometry = model.find('.//visual/geometry')
        if geometry is None:
            continue
        if name.startswith('crowd_obstacle_'):
            shape = geometry[0]
            if shape.tag == 'box':
                sx, sy, _ = (float(v) for v in shape.findtext('size').split())
                radii[name] = math.hypot(sx, sy) / 2
            else:
                radii[name] = float(shape.findtext('radius'))
        elif geometry.find('box') is not None and name not in ('floor',):
            sx, sy, sz = (float(v) for v in geometry.find('box').findtext('size').split())
            if sz < 0.01:
                continue
            statics.append(dict(name=name, x=pose[0], y=pose[1], yaw=pose[5] if len(pose) > 5 else 0.,
                                sx=sx, sy=sy, landmark=name not in ('north', 'south', 'east', 'west')))
    return world.get('name'), statics, radii


def reference_points(route, start=(0., 0.)):
    """The planner's reference path; a straight line to the goal without ROS messages."""
    try:
        from builtin_interfaces.msg import Time as Stamp
        from dynamic_avoidance.routes import reference_path
        path = reference_path(start, route, Stamp())
        return [[r3(p.pose.position.x), r3(p.pose.position.y)] for p in path.poses[::4]]
    except ImportError:
        goal = CROSSING_GOAL_X if route == 'crossing' else GOAL_X
        return [list(start), [goal, 0.]]


def read_scans(run, t0, t1):
    """Raw /scan ranges (cm, uint16, base64) for t0 <= stamp <= t1, or [] without ROS."""
    files = glob.glob(str(run / 'bag' / '*.db3'))
    if not files:
        return [], 'no bag'
    try:
        from rclpy.serialization import deserialize_message
        from sensor_msgs.msg import LaserScan
    except ImportError:
        return [], 'source ROS 2 to include LiDAR returns'
    con = sqlite3.connect(files[0])
    row = con.execute("select id from topics where name='/scan'").fetchone()
    if row is None:
        return [], 'no /scan in bag'
    scans = []
    for (data,) in con.execute('select data from messages where topic_id=? order by timestamp', row):
        m = deserialize_message(data, LaserScan)
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if not t0 <= t <= t1:
            continue
        ranges = np.asarray(m.ranges, dtype=float)
        valid = np.isfinite(ranges) & (ranges >= m.range_min) & (ranges <= m.range_max)
        cm = np.where(valid, np.round(ranges * 100), 0).astype('<u2')
        scans.append(dict(t=round(t, 3), a0=round(m.angle_min, 5), da=round(m.angle_increment, 7),
                          r=base64.b64encode(cm.tobytes()).decode()))
    return scans, ''


def load_metrics(run):
    """metrics.json from the batch runners, else the planner's own trial/result.json."""
    for name in ('metrics.json', 'trial/result.json'):
        if (run / name).exists():
            return json.loads((run / name).read_text())
    return {}


def build(run, with_scan=True):
    run = Path(run)
    metrics = load_metrics(run)
    settings = {}
    if (run / 'settings.json').exists():
        settings = json.loads((run / 'settings.json').read_text())
    elif (run / 'settings.yaml').exists():  # evaluation.direct_view runs
        import yaml
        settings = yaml.safe_load((run / 'settings.yaml').read_text()) or {}
    planner = {}
    if (run / 'trial/settings.txt').exists():
        for line in (run / 'trial/settings.txt').read_text().splitlines():
            if '=' in line:
                key, value = line.split('=', 1)
                planner[key] = value
    fixture, statics, radii = parse_arena(run / 'arena.sdf')
    route = planner.get('route', 'aisle')
    seed = int(settings.get('seed', metrics.get('seed', 7)))
    spec = None
    if (run / 'crowd.json').exists():
        spec = json.loads((run / 'crowd.json').read_text())
    elif settings.get('crowd'):
        spec = settings['crowd']

    truth = np.loadtxt(run / 'truth.csv', delimiter=',', skiprows=1, ndmin=2)
    truth = truth[np.r_[True, np.diff(truth[:, 0]) > 0]]
    truth[:, 3] = np.unwrap(truth[:, 3])
    rows = read_csv(run / 'trial/trial.csv')
    tt = np.array([num(r['sim_s']) for r in rows])
    keep = np.r_[True, np.diff(tt) > 0]
    rows = [r for r, k in zip(rows, keep) if k]
    tt = tt[keep]
    start = float(metrics.get('start_sim_s', tt[0] if len(tt) else truth[0, 0]))
    t_begin = max(truth[0, 0], start - 3.)
    t_end = min(truth[-1, 0], (tt[-1] if len(tt) else truth[-1, 0]) + 2.)
    times = np.arange(t_begin, t_end + 1e-9, STEP)
    if metrics.get('clip_end') == 'finish_line' and t_end - times[-1] > 1e-6:
        # Keep the actual crossing sample even when it falls between replay ticks.
        times = np.append(times, t_end)

    def interp(col):
        return np.interp(times, truth[:, 0], truth[:, col])

    true_xy = np.column_stack([interp(1), interp(2), interp(3)])

    # Obstacles: recorded poses if present, otherwise the commanded sweep.
    obstacle_source = 'Gazebo poses (obstacles.csv)'
    def order(name):
        suffix = name.rsplit('_', 1)[1]
        return (0, int(suffix), name) if suffix.lstrip('-').isdigit() else (1, 0, name)

    names = sorted(radii, key=order)
    obstacles = {}
    lane_paths = None
    if (run / 'obstacle_truth.csv').exists() and not (run / 'obstacles.csv').exists():
        # mixed6: belt cylinders are spawned and removed, so each one is shown
        # only between its first and last recorded pose.
        obstacle_source = 'Gazebo poses (obstacle_truth.csv)'
        by_name = {}
        for r in read_csv(run / 'obstacle_truth.csv'):
            by_name.setdefault(r['name'], []).append((float(r['sim_s']), float(r['x_m']), float(r['y_m'])))
        for name, samples in by_name.items():
            a = np.array(sorted(samples))
            xy = np.column_stack([np.interp(times, a[:, 0], a[:, 1]), np.interp(times, a[:, 0], a[:, 2])])
            xy[(times < a[0, 0] - STEP) | (times > a[-1, 0] + STEP)] = np.nan
            obstacles[name] = xy
            radii.setdefault(name, 0.19)  # mixed6 pedestrian cylinders
        names = sorted(obstacles, key=order)
        # Lanes as the paths the obstacles actually took: every belt passage
        # shares one lane, and the arc lane is drawn curved.
        lanes = {}
        for name, samples in by_name.items():
            lane = name.removeprefix('crowd_obstacle_')
            head, _, tail = lane.rpartition('_')
            if head and tail.lstrip('-').isdigit():
                lane = head
            lanes.setdefault(lane, []).extend((x, y) for _, x, y in samples)
        lane_paths = []
        for points in lanes.values():
            a = np.array(sorted(points, key=lambda p: p[1]))
            edges = np.linspace(a[0, 1], a[-1, 1], 25)
            which = np.clip(np.searchsorted(edges, a[:, 1], side='right') - 1, 0, len(edges) - 2)
            path = [a[0]] + [a[which == k].mean(axis=0) for k in range(len(edges) - 1) if (which == k).any()] + [a[-1]]
            lane_paths.append([r3(v) for point in path for v in point])
    elif (run / 'obstacles.csv').exists():
        by_name = {}
        for r in read_csv(run / 'obstacles.csv'):
            by_name.setdefault(r['name'], []).append((float(r['sim_s']), float(r['x_m']), float(r['y_m'])))
        for name in names:
            a = np.array(sorted(by_name.get(name, [])))
            if len(a):
                obstacles[name] = np.column_stack([np.interp(times, a[:, 0], a[:, 1]),
                                                   np.interp(times, a[:, 0], a[:, 2])])
    sweeps = []
    if lane_paths is not None:
        sweeps = lane_paths
    elif fixture == 'crowd':
        for index, lane in enumerate(routes(seed, spec)):
            ux, uy = math.sin(lane.tilt), math.cos(lane.tilt)
            sweeps.append([r3(lane.x - lane.amplitude * ux), r3(-lane.amplitude * uy),
                           r3(lane.x + lane.amplitude * ux), r3(lane.amplitude * uy)])
            name = f'crowd_obstacle_{index + 1}'
            if name not in obstacles and name in radii:
                obstacle_source = 'commanded sweep (no obstacles.csv; joint lag not shown)'
                offset = np.array([lane.offset(t) for t in times])
                obstacles[name] = np.column_stack([lane.x + ux * offset, uy * offset])
    names = [n for n in names if n in obstacles]

    # True clearance: centre distance minus both radii.
    clearance = np.full(len(times), np.nan)
    nearest = [None] * len(times)
    for name in names:
        d = np.hypot(obstacles[name][:, 0] - true_xy[:, 0], obstacles[name][:, 1] - true_xy[:, 1])
        d -= radii[name] + ROBOT_RADIUS
        better = np.isfinite(d) & ~(d >= clearance)
        clearance[better] = d[better]
        for i in np.flatnonzero(better):
            nearest[i] = names.index(name)

    if 'min_clearance_m' not in metrics and np.isfinite(clearance).any():
        metrics['min_clearance_m'] = float(np.nanmin(clearance))

    # Planner samples: last sample at or before each frame.
    idx = np.searchsorted(tt, times + 1e-6, side='right') - 1
    fields = dict(x='odom_x_m', y='odom_y_m', yaw='odom_yaw_rad', v='odom_speed_mps',
                  cmd='command_speed_mps', lidar='nearest_lidar_return_m_from_base',
                  state='state', stage='crossing_stage', conf='stage_confidence',
                  reason='staging_reason', active='active_track_id', limit='staging_limit_x_m',
                  goal='goal_distance_m', moving='moving_tracks', supervisor='supervisor',
                  suggested='crossing_speed_mps')
    believed = []
    for i in idx:
        if i < 0:
            believed.append(None)
            continue
        r = rows[i]
        entry = {}
        for key, column in fields.items():
            value = r.get(column, '')
            entry[key] = value if key in ('state', 'stage', 'reason', 'active', 'supervisor') else r3(num(value))
        believed.append(entry)

    # Tracks: rows grouped by scan time; frame uses the latest scan at or before it.
    tracks_by_scan = {}
    if (run / 'trial/tracks.csv').exists():
        for r in read_csv(run / 'trial/tracks.csv'):
            lead = float(r['lead_s'])
            if not any(abs(lead - l) < 1e-6 for l in TRACK_LEADS):
                continue
            scan_t = round(float(r['scan_s']), 3)
            group = tracks_by_scan.setdefault(scan_t, {})
            track = group.setdefault(r['track_id'], dict(id=r['track_id'], moving=int(r['moving']),
                                                         seen=int(r.get('observed_in_scan') or 0), f=[]))
            if lead == 0 and num(r.get('p_stationary')) is not None:
                track['modes'] = [r3(num(r.get(k))) for k in ('p_stationary', 'p_uniform', 'p_maneuver')]
            sxx, sxy, syy = (float(r[k]) for k in ('variance_x_m2', 'covariance_xy_m2', 'variance_y_m2'))
            track['f'].append([lead, r3(float(r['x_m'])), r3(float(r['y_m'])), r3(float(r['vx_mps'])),
                               r3(float(r['vy_mps'])), round(sxx, 5), round(sxy, 5), round(syy, 5)])
    scan_times = np.array(sorted(tracks_by_scan))
    track_frames, track_table = [], []
    lookup = {}
    for t in times:
        k = np.searchsorted(scan_times, t, side='right') - 1 if len(scan_times) else -1
        if k < 0 or t - scan_times[k] > 1.0:
            track_frames.append(-1)
            continue
        key = scan_times[k]
        if key not in lookup:
            lookup[key] = len(track_table)
            track_table.append(list(tracks_by_scan[key].values()))
        track_frames.append(lookup[key])

    scans, scan_note = (read_scans(run, t_begin, t_end) if with_scan else ([], 'skipped (--no-scan)'))

    start_pose = (float(rows[0]['odom_x_m']), float(rows[0]['odom_y_m'])) if rows else (0., 0.)
    scenario = settings.get('crowd') or settings.get('scenario') or fixture
    # mixed6 motion is deterministic; its runs differ by start offset, not seed.
    variant = f"start {settings['start']:g} s" if scenario == 'mixed6' and 'start' in settings else f'seed {seed}'
    label = ' · '.join(str(v) for v in (scenario, planner.get('mode'), planner.get('tracker', '').upper(),
                                         f'route {route}', variant) if v)
    return dict(
        run=run.name, label=label, fixture=fixture, route=route, start=round(start, 3),
        step=STEP, t0=round(float(times[0]), 3), n=len(times), end=round(float(times[-1]), 3),
        metrics={k: v for k, v in metrics.items() if not isinstance(v, (dict, list)) or k == 'last_true_xy_m'},
        statics=statics, sweeps=sweeps, reference=reference_points(route, start_pose),
        goal=[CROSSING_GOAL_X if route == 'crossing' else GOAL_X, 0.],
        obstacleSource=obstacle_source, scanNote=scan_note, robotRadius=ROBOT_RADIUS,
        obstacles=[dict(name=n, r=round(radii[n], 3),
                        xy=[r3(v) if np.isfinite(v) else None for v in obstacles[n].ravel()]) for n in names],
        truth=np.round(true_xy, 4).ravel().tolist(),
        clearance=[r3(c) if np.isfinite(c) else None for c in clearance], nearest=nearest,
        believed=believed, trackFrames=track_frames, tracks=track_table, scans=scans)


def write_page(run, data):
    page = TEMPLATE.replace('__TITLE__', html.escape(f'Replay · {data["run"]}'))
    payload = json.dumps(data, separators=(',', ':')).replace('</', '<\\/')
    page = page.replace('__DATA__', payload)
    target = Path(run) / 'replay.html'
    target.write_text(page, encoding='utf-8')
    return target


def write_index(folder, entries):
    rows = []
    for run, data in entries:
        m = data['metrics']
        cells = [f'<a href="{html.escape(run.name)}/replay.html">{html.escape(run.name)}</a>',
                 html.escape(str(m.get('crowd', data['label'].split(' · ')[0]))), html.escape(data['label'].split(' · ')[1]
                                                                            if ' · ' in data['label'] else ''),
                 str(m.get('seed', '')), html.escape(str(m.get('outcome', '?'))),
                 f"{m['elapsed_s']:.1f}" if 'elapsed_s' in m else '',
                 f"{m['min_clearance_m'] * 100:.1f}" if m.get('min_clearance_m') is not None else '',
                 f"{m['min_lidar_m'] * 100:.1f}" if m.get('min_lidar_m') is not None else
                 (f"{m['motion']['min_lidar_m'] * 100:.1f}" if isinstance(m.get('motion'), dict) else '')]
        rows.append('<tr>' + ''.join(f'<td>{c}</td>' for c in cells) + '</tr>')
    page = INDEX.replace('__ROWS__', '\n'.join(rows)).replace('__TITLE__', html.escape(folder.name))
    target = folder / 'replay_index.html'
    target.write_text(page, encoding='utf-8')
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('paths', type=Path, nargs='+', help='run directories or folders of runs')
    parser.add_argument('--no-scan', action='store_true', help='leave out raw LiDAR returns')
    parser.add_argument('--goal-only', action='store_true',
                        help='Export only completed goal runs without recorded contact.')
    args = parser.parse_args()
    for path in args.paths:
        # In a folder, only finished runs (metrics.json or trial/result.json is written last).
        if (path / 'truth.csv').exists():
            runs = [path]
        else:
            done = {p.parent for p in path.glob('*/metrics.json')}
            done |= {p.parent.parent for p in path.glob('*/trial/result.json')}
            runs = sorted(r for r in done if (r / 'truth.csv').exists() and (r / 'trial/trial.csv').exists())
        if not runs:
            raise SystemExit(f'{path}: no run with truth.csv and trial/trial.csv')
        entries = []
        for run in runs:
            if args.goal_only:
                log = run / 'environment.log'
                if (load_metrics(run).get('outcome') != 'goal' or (run / 'collision.txt').exists()
                        or (log.exists() and 'Contact with crowd_obstacle_' in log.read_text(errors='replace'))):
                    print(f'skip {run.name}: no contact-free goal')
                    continue
            try:
                data = build(run, not args.no_scan)
            except Exception as error:  # keep going through a batch
                print(f'skip {run.name}: {error}')
                continue
            target = write_page(run, data)
            # The index needs the nested motion metrics that the page leaves out.
            data['metrics'] = {**load_metrics(run), **{k: v for k, v in data['metrics'].items()
                                                         if k == 'min_clearance_m'}}
            entries.append((run, data))
            print(f'{target}  ({target.stat().st_size / 1e6:.1f} MB)')
        if path not in runs and entries:
            print(write_index(path, entries))


TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
.viz-root {
  color-scheme: light;
  --surface-1: #ffffff; --page: #f9f9f9; --text-primary: #191919; --text-secondary: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,0.10);
  --truth: #191919; --believed: #257de0; --obstacle: #f47230; --track: #00b894;
  --scan: #6a4ce2; --static: #b9c3cc; --landmark: #8a97a3; --sweep: #f1ece6; --critical: #d03b3b;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root {
    color-scheme: dark;
    --surface-1: #191919; --page: #0b0b0b; --text-primary: #efefef; --text-secondary: #9c9c9c;
    --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
    --truth: #efefef; --believed: #338ced; --obstacle: #e76624; --track: #00a888;
    --scan: #9887ef; --static: #3a4148; --landmark: #5b6670; --sweep: #2a241f; --critical: #eb6263;
  }
}
* { box-sizing: border-box; }
body { margin: 0; font: 13px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; }
.viz-root { background: var(--page); color: var(--text-primary); min-height: 100vh; padding: 14px 18px; }
h1 { font-size: 17px; margin: 0 0 2px; }
.sub { color: var(--text-secondary); margin-bottom: 10px; }
.bar { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; }
button, select { font: inherit; color: var(--text-primary); background: var(--surface-1);
  border: 1px solid var(--axis); border-radius: 6px; padding: 4px 10px; cursor: pointer; }
button.primary { min-width: 74px; font-weight: 600; }
label.toggle { display: inline-flex; gap: 4px; align-items: center; color: var(--text-secondary); cursor: pointer; }
.swatch { display: inline-block; width: 14px; height: 3px; border-radius: 2px; vertical-align: middle; }
.swatch.dash { background: repeating-linear-gradient(90deg, var(--believed) 0 4px, transparent 4px 7px) !important; }
.layout { display: grid; grid-template-columns: minmax(0, 1fr) 300px; gap: 12px; }
.card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; }
#map { width: 100%; height: 56vh; display: block; border-radius: 10px; cursor: grab; }
#map.drag { cursor: grabbing; }
.side { padding: 12px 14px; }
.side h2 { font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: var(--text-secondary); margin: 12px 0 4px; }
.side h2:first-child { margin-top: 0; }
.kv { display: grid; grid-template-columns: auto 1fr; gap: 2px 10px; font-variant-numeric: tabular-nums; }
.kv dt { color: var(--text-secondary); }
.kv dd { margin: 0; text-align: right; }
.big { font-size: 22px; font-weight: 650; font-variant-numeric: tabular-nums; }
.warn { color: var(--critical); font-weight: 600; }
#timeline { width: 100%; height: 190px; display: block; cursor: crosshair; }
#slider { flex: 1; min-width: 200px; }
.note { color: var(--text-secondary); font-size: 12px; margin-top: 8px; }
.legend { display: flex; gap: 14px; flex-wrap: wrap; color: var(--text-secondary); margin: 6px 2px; }
.legend span { display: inline-flex; gap: 6px; align-items: center; }
@media (max-width: 900px) { .layout { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="viz-root">
  <h1 id="title"></h1>
  <div class="sub" id="subtitle"></div>
  <div class="bar">
    <button class="primary" id="play">▶ Play</button>
    <button id="back" title="Back 1 s (←)">−1 s</button>
    <button id="fwd" title="Forward 1 s (→)">+1 s</button>
    <select id="speed" title="Playback speed">
      <option value="0.5">0.5×</option><option value="1">1×</option><option value="2">2×</option>
      <option value="4" selected>4×</option><option value="8">8×</option><option value="16">16×</option>
    </select>
    <input type="range" id="slider" min="0" value="0">
    <span id="clock" style="font-variant-numeric: tabular-nums; min-width: 150px;"></span>
  </div>
  <div class="bar">
    <label class="toggle"><input type="checkbox" id="follow"> Follow robot</label>
    <label class="toggle"><input type="checkbox" id="showScan" checked> LiDAR returns</label>
    <label class="toggle"><input type="checkbox" id="showTracks" checked> Tracks + forecast</label>
    <label class="toggle"><input type="checkbox" id="showBelieved" checked> Believed pose</label>
    <label class="toggle"><input type="checkbox" id="showTrail" checked> Trails</label>
    <button id="fit">Fit view</button>
    <button id="worst" title="Jump to the smallest estimated clearance">Jump to closest approach</button>
  </div>
  <div id="milestones" class="bar" hidden></div>
  <div class="layout">
    <div class="card">
      <canvas id="map"></canvas>
    </div>
    <div class="card side" id="side"></div>
  </div>
  <div class="legend">
    <span><i class="swatch" style="background:var(--truth)"></i>Robot, true (Gazebo)</span>
    <span><i class="swatch dash"></i>Robot, believed (/odom)</span>
    <span><i class="swatch" style="background:var(--obstacle)"></i>Obstacle, true</span>
    <span><i class="swatch" style="background:var(--track)"></i>LiDAR track, 2σ ellipse, forecast +1 s / +2 s</span>
    <span><i class="swatch" style="background:var(--scan)"></i>LiDAR returns (placed with believed pose)</span>
    <span><i class="swatch" style="background:var(--critical)"></i>Staging stop line</span>
  </div>
  <div class="card" style="margin-top:6px"><canvas id="timeline"></canvas></div>
  <div class="note" id="notes"></div>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
(() => {
const D = JSON.parse(document.getElementById('data').textContent);
const $ = id => document.getElementById(id);
const N = D.n, T0 = D.t0, DT = D.step;
const css = name => getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(name).trim();
const scans = D.scans.map(s => {
  const bin = atob(s.r), out = new Uint16Array(bin.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
  return {t: s.t, a0: s.a0, da: s.da, r: out};
});
const scanTimes = scans.map(s => s.t);
const m = D.metrics;
const fmt = (v, d = 2, unit = '') => v === null || v === undefined || Number.isNaN(v) ? '—' : `${(+v).toFixed(d)}${unit}`;
const simTime = i => i === N - 1 ? D.end : T0 + i * DT;
const elapsed = i => simTime(i) - D.start;

$('title').textContent = `Replay · ${D.label}`;
$('subtitle').textContent = `${D.run}  ·  outcome ${m.outcome ?? '?'}` +
  (m.elapsed_s !== undefined ? ` after ${(+m.elapsed_s).toFixed(1)} s` : '') +
  (m.min_clearance_m !== undefined ? `  ·  min estimated clearance ${(m.min_clearance_m * 100).toFixed(1)} cm` : '') +
  `  ·  navigation starts at sim ${D.start.toFixed(1)} s`;
$('notes').textContent = `Obstacles: ${D.obstacleSource}. LiDAR: ${D.scans.length ? D.scans.length + ' scans' : D.scanNote}. ` +
  `Clearance = centre distance − obstacle radius − robot radius ${D.robotRadius} m. ` +
  `Keys: space play/pause, ←/→ 1 s, shift+←/→ 0.1 s. Scroll to zoom, drag to pan.`;

// For finish-line excerpts, mark the first longitudinal clearance of each obstacle.
const passes = [];
if (m.clip_end === 'finish_line') {
  const bar = $('milestones');
  bar.hidden = false;
  const counter = document.createElement('strong');
  counter.id = 'passed';
  bar.appendChild(counter);
  bar.append('跳转到通过时刻');
  function jumpButton(label, i) {
    const button = document.createElement('button');
    button.textContent = label;
    button.title = elapsed(i).toFixed(1) + ' s';
    button.onclick = () => { setPlaying(false); $('follow').checked = false; fit(); seek(i); };
    bar.appendChild(button);
    return button;
  }
  for (const o of D.obstacles) {
    for (let i = 0; i < N; ++i) {
      const x = o.xy[2*i];
      if (elapsed(i) >= 0 && x != null && D.truth[3*i] - D.robotRadius > x + o.r) {
        passes.push({i, button: jumpButton(o.name.split('_').pop().padStart(2, '0'), i)});
        break;
      }
    }
  }
  jumpButton('终点线', N - 1);
  $('map').style.height = '47vh';
  $('subtitle').textContent = '越线用时 ' + elapsed(N-1).toFixed(3) + ' s　｜　横向位置 ' +
    D.truth[3*N-2].toFixed(2) + ' m　｜　Gazebo 碰撞记录 ' + m.recorded_contacts +
    '　｜　Nav2 原始判定 ' + m.outcome + '　｜　最小估计间隙 ' +
    (100*m.min_clearance_m).toFixed(1) + ' cm（参考圆）';
}

// ---------- view transform ----------
const map = $('map'), mctx = map.getContext('2d');
let view = {cx: 7.5, cy: 0, scale: 40};
function bounds() {
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const s of D.statics) {
    const hx = (Math.abs(Math.cos(s.yaw)) * s.sx + Math.abs(Math.sin(s.yaw)) * s.sy) / 2;
    const hy = (Math.abs(Math.sin(s.yaw)) * s.sx + Math.abs(Math.cos(s.yaw)) * s.sy) / 2;
    x0 = Math.min(x0, s.x - hx); x1 = Math.max(x1, s.x + hx); y0 = Math.min(y0, s.y - hy); y1 = Math.max(y1, s.y + hy); }
  for (let i = 0; i < N; i++) { const x = D.truth[3 * i], y = D.truth[3 * i + 1];
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  return [x0 - .3, x1 + .3, y0 - .3, y1 + .3];
}
function fit() {
  const [x0, x1, y0, y1] = bounds(), w = map.clientWidth, h = map.clientHeight;
  view = {cx: (x0 + x1) / 2, cy: (y0 + y1) / 2, scale: Math.min(w / (x1 - x0), h / (y1 - y0))};
  draw();
}
const px = x => map.clientWidth / 2 + (x - view.cx) * view.scale;
const py = y => map.clientHeight / 2 - (y - view.cy) * view.scale;
const toWorld = (u, v) => [view.cx + (u - map.clientWidth / 2) / view.scale, view.cy - (v - map.clientHeight / 2) / view.scale];
function resize() {
  for (const c of [map, $('timeline')]) {
    const r = window.devicePixelRatio || 1;
    c.width = c.clientWidth * r; c.height = c.clientHeight * r;
    c.getContext('2d').setTransform(r, 0, 0, r, 0, 0);
  }
}

// ---------- state ----------
let frame = 0, playing = false, last = null;
const slider = $('slider'); slider.max = N - 1;
const closest = D.clearance.reduce((b, c, i) => c !== null && (b < 0 || c < D.clearance[b]) ? i : b, -1);

function scanAt(t) {
  let lo = 0, hi = scanTimes.length - 1, k = -1;
  while (lo <= hi) { const mid = (lo + hi) >> 1; if (scanTimes[mid] <= t) { k = mid; lo = mid + 1; } else hi = mid - 1; }
  return k >= 0 && t - scanTimes[k] < 0.5 ? scans[k] : null;
}
function believedAt(t) { // pose used to place a scan taken at t
  const i = Math.min(N - 1, Math.max(0, Math.round((t - T0) / DT)));
  return D.believed[i];
}

function circle(ctx, x, y, r, fill, stroke, width = 1.5) {
  ctx.beginPath(); ctx.arc(px(x), py(y), Math.max(r * view.scale, 2), 0, 2 * Math.PI);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(); }
}
function robot(ctx, x, y, yaw, color, dashed) {
  ctx.save(); ctx.setLineDash(dashed ? [4, 3] : []);
  circle(ctx, x, y, D.robotRadius, dashed ? null : color + '26', color, 2);
  ctx.beginPath(); ctx.moveTo(px(x), py(y));
  ctx.lineTo(px(x + Math.cos(yaw) * .22), py(y + Math.sin(yaw) * .22));
  ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.stroke(); ctx.restore();
}

function draw() {
  const ctx = mctx, w = map.clientWidth, h = map.clientHeight, t = simTime(frame);
  ctx.fillStyle = css('--surface-1'); ctx.fillRect(0, 0, w, h);
  // 1 m grid
  ctx.strokeStyle = css('--grid'); ctx.lineWidth = 1; ctx.beginPath();
  const [wx0, wy1] = toWorld(0, 0), [wx1, wy0] = toWorld(w, h);
  const stepM = view.scale > 25 ? 1 : 2;
  for (let x = Math.ceil(wx0 / stepM) * stepM; x <= wx1; x += stepM) { ctx.moveTo(px(x), 0); ctx.lineTo(px(x), h); }
  for (let y = Math.ceil(wy0 / stepM) * stepM; y <= wy1; y += stepM) { ctx.moveTo(0, py(y)); ctx.lineTo(w, py(y)); }
  ctx.stroke();
  ctx.fillStyle = css('--text-secondary'); ctx.font = '11px system-ui';
  for (let x = Math.ceil(wx0 / stepM) * stepM; x <= wx1; x += stepM) ctx.fillText(`${x}`, px(x) + 2, h - 4);
  // sweeps
  ctx.strokeStyle = css('--sweep'); ctx.lineCap = 'round'; ctx.lineWidth = Math.max(4, .38 * view.scale);
  for (const s of D.sweeps) {  // a polyline [x0, y0, x1, y1, ...]
    ctx.beginPath(); ctx.moveTo(px(s[0]), py(s[1]));
    for (let k = 2; k + 1 < s.length; k += 2) ctx.lineTo(px(s[k]), py(s[k + 1]));
    ctx.stroke(); }
  ctx.lineCap = 'butt';
  // statics
  for (const s of D.statics) {
    ctx.save(); ctx.translate(px(s.x), py(s.y)); ctx.rotate(-s.yaw);
    ctx.fillStyle = css(s.landmark ? '--landmark' : '--static');
    ctx.fillRect(-s.sx / 2 * view.scale, -s.sy / 2 * view.scale, s.sx * view.scale, s.sy * view.scale);
    ctx.restore();
  }
  // reference path and goal
  ctx.save(); ctx.setLineDash([2, 5]); ctx.strokeStyle = css('--text-secondary'); ctx.lineWidth = 1.2; ctx.beginPath();
  D.reference.forEach(([x, y], i) => i ? ctx.lineTo(px(x), py(y)) : ctx.moveTo(px(x), py(y))); ctx.stroke(); ctx.restore();
  ctx.fillStyle = css('--text-primary'); ctx.font = '18px system-ui'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillText('★', px(D.goal[0]), py(D.goal[1])); ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
  const b = D.believed[frame];
  // staging stop line
  if (b && b.limit !== null && b.limit !== undefined && b.limit < 30) {
    ctx.save(); ctx.strokeStyle = css('--critical'); ctx.setLineDash([6, 4]); ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(px(b.limit), py(-1.2)); ctx.lineTo(px(b.limit), py(1.2)); ctx.stroke(); ctx.restore();
  }
  // trails
  if ($('showTrail').checked) {
    ctx.lineWidth = 2; ctx.strokeStyle = css('--truth'); ctx.globalAlpha = .55; ctx.beginPath();
    for (let i = 0; i <= frame; i++) { const x = D.truth[3 * i], y = D.truth[3 * i + 1]; i ? ctx.lineTo(px(x), py(y)) : ctx.moveTo(px(x), py(y)); }
    ctx.stroke();
    if ($('showBelieved').checked) {
      ctx.setLineDash([4, 3]); ctx.strokeStyle = css('--believed'); ctx.beginPath(); let started = false;
      for (let i = 0; i <= frame; i++) { const q = D.believed[i]; if (!q || q.x === null) continue;
        started ? ctx.lineTo(px(q.x), py(q.y)) : ctx.moveTo(px(q.x), py(q.y)); started = true; }
      ctx.stroke(); ctx.setLineDash([]);
    }
    ctx.globalAlpha = 1;
  }
  // LiDAR returns
  if ($('showScan').checked) {
    const s = scanAt(t);
    if (s) {
      const q = believedAt(s.t) || (D.believed.find(v => v) ?? null);
      const bx = q && q.x !== null ? q.x : D.truth[3 * frame], by = q && q.y !== null ? q.y : D.truth[3 * frame + 1];
      const yaw = q && q.yaw !== null ? q.yaw : D.truth[3 * frame + 2];
      const ox = bx - 0.032 * Math.cos(yaw), oy = by - 0.032 * Math.sin(yaw);
      ctx.fillStyle = css('--scan');
      for (let k = 0; k < s.r.length; k++) { if (!s.r[k]) continue;
        const a = yaw + s.a0 + k * s.da, r = s.r[k] / 100;
        ctx.fillRect(px(ox + r * Math.cos(a)) - 1.5, py(oy + r * Math.sin(a)) - 1.5, 3, 3); }
    }
  }
  // obstacles (true)
  D.obstacles.forEach((o, k) => {
    const x = o.xy[2 * frame], y = o.xy[2 * frame + 1];
    if (x === null || y === null) return;  // not spawned yet, or removed
    const hit = D.nearest[frame] === k && D.clearance[frame] !== null && D.clearance[frame] < 0;
    circle(ctx, x, y, o.r, css('--obstacle') + 'cc', hit ? css('--critical') : null, 3);
    ctx.fillStyle = css('--text-primary'); ctx.font = '11px system-ui'; ctx.fillText(o.name.replace('crowd_obstacle_', '#'), px(x) + o.r * view.scale + 3, py(y) - 3);
  });
  // tracks
  if ($('showTracks').checked && D.trackFrames[frame] >= 0) {
    for (const tr of D.tracks[D.trackFrames[frame]]) {
      const color = css('--track');
      for (const f of tr.f) {
        const [lead, x, y, vx, vy, sxx, sxy, syy] = f;
        // 2-sigma ellipse
        const tr2 = (sxx + syy) / 2, det = Math.sqrt(Math.max(0, ((sxx - syy) / 2) ** 2 + sxy * sxy));
        const l1 = tr2 + det, l2 = Math.max(tr2 - det, 0), ang = 0.5 * Math.atan2(2 * sxy, sxx - syy);
        ctx.save(); ctx.globalAlpha = lead === 0 ? (tr.moving ? 1 : .45) : .35;
        ctx.strokeStyle = color; ctx.lineWidth = lead === 0 ? 2 : 1; ctx.setLineDash(lead === 0 ? [] : [3, 3]);
        ctx.beginPath(); ctx.ellipse(px(x), py(y), Math.max(2 * Math.sqrt(l1) * view.scale, 3), Math.max(2 * Math.sqrt(l2) * view.scale, 3), -ang, 0, 2 * Math.PI); ctx.stroke();
        if (lead === 0) {
          ctx.setLineDash([]); ctx.beginPath(); ctx.moveTo(px(x), py(y)); ctx.lineTo(px(x + vx), py(y + vy)); ctx.stroke();
          ctx.fillStyle = color; ctx.font = '11px system-ui'; ctx.fillText(`T${tr.id}${tr.moving ? '' : ' (static)'}`, px(x) + 6, py(y) + 14);
        }
        ctx.restore();
      }
    }
  }
  // robot
  if ($('showBelieved').checked && b && b.x !== null) robot(ctx, b.x, b.y, b.yaw, css('--believed'), true);
  robot(ctx, D.truth[3 * frame], D.truth[3 * frame + 1], D.truth[3 * frame + 2], css('--truth'), false);
  drawTimeline(); side();
  slider.value = frame;
  if ($('passed')) {
    $('passed').textContent = '已通过 ' + passes.filter(p => p.i <= frame).length + ' / ' + D.obstacles.length;
    for (const p of passes) p.button.style.borderColor = frame >= p.i ? 'var(--track)' : '';
  }
  $('clock').textContent = `t = ${elapsed(frame).toFixed(1)} s   (sim ${t.toFixed(1)} s)`;
}

// ---------- timeline ----------
const tl = $('timeline'), tctx = tl.getContext('2d');
const PAD = {l: 54, r: 14, t: 10, b: 22};
const series = {
  clearance: D.clearance,
  v: D.believed.map(q => q ? q.v : null),
  cmd: D.believed.map(q => q ? q.cmd : null),
};
const finite = a => a.filter(v => v !== null && Number.isFinite(v));
const cMax = Math.min(3, Math.max(0.5, ...finite(series.clearance)));
const cMin = Math.min(0, ...finite(series.clearance));
const vMax = Math.max(0.25, ...finite(series.v), ...finite(series.cmd));
const vMin = Math.min(0, ...finite(series.v), ...finite(series.cmd));
function tx(i) { return PAD.l + i / (N - 1) * (tl.clientWidth - PAD.l - PAD.r); }
function drawTimeline() {
  const ctx = tctx, w = tl.clientWidth, h = tl.clientHeight;
  ctx.fillStyle = css('--surface-1'); ctx.fillRect(0, 0, w, h);
  const half = (h - PAD.t - PAD.b - 16) / 2;
  const panels = [
    {top: PAD.t, lo: cMin, hi: cMax, title: 'Estimated clearance (m)', lines: [['clearance', '--obstacle', []]], zero: true},
    {top: PAD.t + half + 16, lo: vMin, hi: vMax, title: 'Speed (m/s): actual — / command ┄', lines: [['v', '--truth', []], ['cmd', '--believed', [4, 3]]]},
  ];
  ctx.font = '11px system-ui';
  for (const p of panels) {
    const yv = v => p.top + half - (v - p.lo) / (p.hi - p.lo) * half;
    ctx.strokeStyle = css('--grid'); ctx.lineWidth = 1; ctx.beginPath();
    for (const g of [p.lo, (p.lo + p.hi) / 2, p.hi]) { ctx.moveTo(PAD.l, yv(g)); ctx.lineTo(w - PAD.r, yv(g)); }
    ctx.stroke();
    ctx.fillStyle = css('--text-secondary');
    for (const g of [p.lo, p.hi]) ctx.fillText(g.toFixed(2), 6, yv(g) + 4);
    ctx.fillText(p.title, PAD.l + 4, p.top + 11);
    if (p.zero) { ctx.strokeStyle = css('--critical'); ctx.beginPath(); ctx.moveTo(PAD.l, yv(0)); ctx.lineTo(w - PAD.r, yv(0)); ctx.stroke(); }
    for (const [key, color, dash] of p.lines) {
      ctx.save(); ctx.setLineDash(dash); ctx.strokeStyle = css(color); ctx.lineWidth = 2; ctx.beginPath(); let on = false;
      series[key].forEach((v, i) => { if (v === null || !Number.isFinite(v)) { on = false; return; }
        const y = yv(Math.max(p.lo, Math.min(p.hi, v))); on ? ctx.lineTo(tx(i), y) : ctx.moveTo(tx(i), y); on = true; });
      ctx.stroke(); ctx.restore();
    }
  }
  // time ticks (elapsed)
  ctx.fillStyle = css('--text-secondary');
  const e0 = elapsed(0), e1 = elapsed(N - 1), step = (e1 - e0) > 60 ? 20 : 10;
  for (let e = Math.ceil(e0 / step) * step; e <= e1; e += step) {
    const i = (e + D.start - T0) / DT; ctx.fillText(`${e}s`, tx(i) - 8, h - 6);
  }
  // nav start + cursor + closest approach
  const iStart = (D.start - T0) / DT;
  ctx.strokeStyle = css('--axis'); ctx.setLineDash([2, 3]); ctx.beginPath(); ctx.moveTo(tx(iStart), PAD.t); ctx.lineTo(tx(iStart), h - PAD.b); ctx.stroke(); ctx.setLineDash([]);
  if (closest >= 0) { ctx.fillStyle = css('--critical'); ctx.beginPath(); ctx.arc(tx(closest), PAD.t + half - (D.clearance[closest] - cMin) / (cMax - cMin) * half, 4, 0, 7); ctx.fill(); }
  ctx.strokeStyle = css('--text-primary'); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(tx(frame), PAD.t); ctx.lineTo(tx(frame), h - PAD.b); ctx.stroke();
}

// ---------- side panel ----------
function side() {
  const b = D.believed[frame] || {}, c = D.clearance[frame], k = D.nearest[frame];
  const active = (D.tracks[D.trackFrames[frame]] || []).find(tr => tr.id === b.active);
  const probs = active?.modes?.map(p => (100*p).toFixed(0) + '%');
  const tx_ = D.truth[3 * frame], ty_ = D.truth[3 * frame + 1];
  const locErr = b.x !== null && b.x !== undefined ? Math.hypot(b.x - tx_, b.y - ty_) : null;
  $('side').innerHTML = `
    <h2>Estimated clearance to nearest obstacle</h2>
    <div class="big ${c !== null && c < 0.05 ? 'warn' : ''}">${c === null ? '—' : (c * 100).toFixed(1) + ' cm'}</div>
    <div style="color:var(--text-secondary)">${k !== null && k !== undefined ? D.obstacles[k].name.replace('crowd_obstacle_', 'obstacle #') : ''}</div>
    <h2>Robot</h2>
    <dl class="kv">
      <dt>True position</dt><dd>${fmt(tx_)}, ${fmt(ty_)} m</dd>
      <dt>Believed position</dt><dd>${fmt(b.x)}, ${fmt(b.y)} m</dd>
      <dt>Localization error</dt><dd>${locErr === null ? '—' : (locErr * 100).toFixed(1) + ' cm'}</dd>
      <dt>Speed / command</dt><dd>${fmt(b.v)} / ${fmt(b.cmd)} m/s</dd>
      <dt>Nearest LiDAR return</dt><dd>${b.lidar === null || b.lidar === undefined ? '—' : (b.lidar * 100).toFixed(1) + ' cm'}</dd>
      <dt>Distance to goal (odom)</dt><dd>${fmt(b.goal)} m</dd>
    </dl>
    <h2>Planner</h2>
    <dl class="kv">
      <dt>State</dt><dd>${b.state || '—'}</dd>
      <dt>Moving tracks</dt><dd>${b.moving ?? '—'}</dd>
      <dt>Crossing stage</dt><dd>${b.stage || '—'}${b.conf !== null && b.conf !== undefined && b.stage ? ' (' + (b.conf * 100).toFixed(0) + '%)' : ''}</dd>
      <dt>Active track</dt><dd>${b.active || '—'}</dd>
      ${b.supervisor ? '<dt>Supervisor</dt><dd>' + b.supervisor.split(':')[0].replace(/</g, '&lt;') + '</dd>' : ''}
      ${b.suggested != null ? '<dt>Staging speed</dt><dd>' + fmt(b.suggested) + ' m/s</dd>' : ''}
      ${probs ? '<dt>Still / uniform / maneuver</dt><dd>' + probs.join(' / ') + '</dd>' : ''}
      <dt>Stop line x</dt><dd>${b.limit !== null && b.limit !== undefined && b.limit < 30 ? fmt(b.limit) + ' m' : '—'}</dd>
    </dl>
    <div style="margin-top:6px;color:var(--text-secondary);word-break:break-word">${b.reason ? 'Reason: ' + b.reason.replace(/</g, '&lt;') : ''}</div>`;
}

// ---------- interaction ----------
function seek(i) { frame = Math.max(0, Math.min(N - 1, Math.round(i)));
  if ($('follow').checked) { view.cx = D.truth[3 * frame]; view.cy = D.truth[3 * frame + 1]; } draw(); }
function setPlaying(p) { playing = p; $('play').textContent = p ? '❚❚ Pause' : '▶ Play'; last = null; if (p) requestAnimationFrame(tick); }
let carry = 0;
function tick(now) {
  if (!playing) return;
  if (last !== null) { carry += (now - last) / 1000 * +$('speed').value / DT;
    const whole = Math.floor(carry); carry -= whole;
    if (whole) { if (frame + whole >= N - 1) { seek(N - 1); setPlaying(false); return; } seek(frame + whole); } }
  last = now; requestAnimationFrame(tick);
}
$('play').onclick = () => { if (frame >= N - 1) seek(0); setPlaying(!playing); };
$('back').onclick = () => seek(frame - 1 / DT);
$('fwd').onclick = () => seek(frame + 1 / DT);
$('fit').onclick = () => { $('follow').checked = false; fit(); };
$('worst').onclick = () => { if (closest >= 0) { setPlaying(false); seek(closest);
  view.cx = D.truth[3 * closest]; view.cy = D.truth[3 * closest + 1]; view.scale = Math.max(view.scale, 160); draw(); } };
slider.oninput = () => seek(+slider.value);
for (const id of ['showScan', 'showTracks', 'showBelieved', 'showTrail', 'follow']) $(id).onchange = () => seek(frame);
window.addEventListener('keydown', e => {
  if (e.target.tagName === 'SELECT') return;
  if (e.code === 'Space') { e.preventDefault(); $('play').click(); }
  if (e.code === 'ArrowLeft') { e.preventDefault(); seek(frame - (e.shiftKey ? 1 : 1 / DT)); }
  if (e.code === 'ArrowRight') { e.preventDefault(); seek(frame + (e.shiftKey ? 1 : 1 / DT)); }
});
let dragging = null;
map.addEventListener('mousedown', e => { dragging = [e.clientX, e.clientY]; map.classList.add('drag'); });
window.addEventListener('mouseup', () => { dragging = null; map.classList.remove('drag'); });
window.addEventListener('mousemove', e => { if (!dragging) return;
  view.cx -= (e.clientX - dragging[0]) / view.scale; view.cy += (e.clientY - dragging[1]) / view.scale;
  dragging = [e.clientX, e.clientY]; $('follow').checked = false; draw(); });
map.addEventListener('wheel', e => { e.preventDefault();
  const rect = map.getBoundingClientRect(), u = e.clientX - rect.left, v = e.clientY - rect.top;
  const [wx, wy] = toWorld(u, v), f = Math.exp(-e.deltaY * 0.0015);
  view.scale = Math.max(5, Math.min(2000, view.scale * f));
  view.cx = wx - (u - map.clientWidth / 2) / view.scale; view.cy = wy + (v - map.clientHeight / 2) / view.scale; draw(); }, {passive: false});
let scrubbing = false;
const scrub = e => { const rect = tl.getBoundingClientRect();
  seek((e.clientX - rect.left - PAD.l) / (tl.clientWidth - PAD.l - PAD.r) * (N - 1)); };
tl.addEventListener('mousedown', e => { scrubbing = true; setPlaying(false); scrub(e); });
window.addEventListener('mousemove', e => { if (scrubbing) scrub(e); });
window.addEventListener('mouseup', () => { scrubbing = false; });
window.addEventListener('resize', () => { resize(); draw(); });
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', draw);

resize(); fit();
// Optional URL hash: #t=<seconds since navigation start> or #closest
const hash = new URLSearchParams(location.hash.slice(1));
if (hash.has('closest')) $('worst').click();
else seek(Math.max(0, Math.round(((hash.has('t') ? +hash.get('t') : 0) + D.start - T0) / DT)));
})();
</script>
</body>
</html>
'''

INDEX = r'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Replays · __TITLE__</title>
<style>
body { margin: 0; font: 13px/1.45 system-ui, sans-serif; background: #f9f9f9; color: #191919; }
main { padding: 18px 22px; }
h1 { font-size: 17px; margin: 0 0 10px; }
table { border-collapse: collapse; background: #fff; border: 1px solid rgba(11,11,11,.1); }
th, td { padding: 5px 12px; text-align: left; border-bottom: 1px solid #e7e7e7; font-variant-numeric: tabular-nums; }
th { color: #666; font-weight: 600; cursor: pointer; user-select: none; }
td:nth-child(n+4) { text-align: right; }
a { color: #1f6fc9; }
@media (prefers-color-scheme: dark) {
  body { background: #0b0b0b; color: #efefef; } table { background: #191919; border-color: rgba(255,255,255,.1); }
  th { color: #9c9c9c; } th, td { border-color: #303030; } a { color: #6aaaf0; }
}
</style></head><body><main>
<h1>Trial replays · __TITLE__</h1>
<p style="color:#888">Click a run to open its replay. Click a header to sort.</p>
<table id="t"><thead><tr><th>Run</th><th>Crowd</th><th>Mode</th><th>Seed</th><th>Outcome</th>
<th>Time (s)</th><th>Min estimated clearance (cm)</th><th>Min LiDAR (cm)</th></tr></thead>
<tbody>
__ROWS__
</tbody></table></main>
<script>
document.querySelectorAll('th').forEach((th, col) => th.onclick = () => {
  const body = document.querySelector('tbody'), rows = [...body.rows];
  const dir = th.dataset.dir = th.dataset.dir === 'asc' ? 'desc' : 'asc';
  rows.sort((a, b) => { const x = a.cells[col].textContent, y = b.cells[col].textContent;
    const nx = parseFloat(x), ny = parseFloat(y);
    const c = Number.isNaN(nx) || Number.isNaN(ny) ? x.localeCompare(y) : nx - ny;
    return dir === 'asc' ? c : -c; });
  rows.forEach(r => body.appendChild(r));
});
</script></body></html>
'''


if __name__ == '__main__':
    main()
