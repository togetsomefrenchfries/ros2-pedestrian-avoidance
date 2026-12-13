"""Diagnose self-localization in one or more finished trial runs.

Pass run folders, or any folder that contains them (they are found
recursively). Each analysis step runs only when its inputs exist:

  trial/trial.csv   pose the planner used at each 0.1 s tick     (required)
  truth.csv         Gazebo ground truth, written by the runner   (error vs truth)
  bag/*.db3         /odom, /wheel/odom, /imu at sensor rate      (slip, IMU, covariance)
  metrics.json      outcome and timing                           (context)

Examples:
  python3 -m evaluation.localization_report runs/aisle-ekf-align-walls-map-local-0fhxtftu
  python3 -m evaluation.localization_report runs/aisle-wheel-* runs/aisle-imu-* --out runs/loc-check
  python3 -m evaluation.localization_report runs/crossing-trio-lfzw6xeq

Outputs go to <run>/localization/ for a single run, or to --out
(default runs/localization-report-<time>/) for several:
  report.md         findings and tables (Chinese)
  summary.csv/json  one row per run
  <run>.png         map, position error, heading error, turn rate
  comparison.png    all runs together (for 2 to 8 runs)
"""
import argparse
import csv
import glob
import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
GOAL_TOLERANCE_M = 0.18
CHI2_2DOF_95 = 5.991
COLORS = ('#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647')
INK, GREY, RULE = '#191919', '#666666', '#E4EBF0'
METHOD_NAMES = {'wheel': 'Wheel odometry only', 'imu': 'Wheel + IMU heading (direct)',
                'ekf': 'Wheel + IMU heading (EKF)', 'unknown': 'Unknown estimator'}


EKF_MODEL_NAMES = {'growing': 'growing yaw σ', 'gyro': 'gyro bias + scale'}


def method_name(run):
    name = METHOD_NAMES[run.method]
    model = run.settings.get('ekf_model', 'fixed') if run.method == 'ekf' else 'fixed'
    return name[:-1] + f', {EKF_MODEL_NAMES[model]})' if model in EKF_MODEL_NAMES else name


def wrap(a):
    return np.angle(np.exp(1j * np.asarray(a, dtype=float)))


def interp(t, series_t, values):
    return np.interp(t, series_t, values, left=np.nan, right=np.nan)


# ---------------------------------------------------------------- loading

@dataclass
class Run:
    folder: Path
    name: str
    method: str = 'unknown'
    settings: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    start: float = math.nan                 # sim time when navigation started
    ticks: np.ndarray = None                # planner ticks: t, x, y, yaw
    truth: np.ndarray = None                # t, x, y, yaw (unwrapped)
    odom: np.ndarray = None                 # bag /odom: t, x, y, yaw, v, w, cxx, cxy, cyy, cyaw
    wheel: np.ndarray = None                # raw wheel odometry, same columns
    imu: np.ndarray = None                  # t, yaw, gyro_z
    notes: list = field(default_factory=list)
    bag_partial: bool = False


def parse_settings(folder):
    for base in (folder, folder / 'trial', folder.parent):
        path = base / 'settings.json'
        if path.is_file():
            return json.loads(path.read_text())
        path = base / 'settings.txt'
        if path.is_file():
            text = path.read_text()
            pairs = re.findall(r'(\w+)=([^,)\n]+)', text)
            if pairs:
                return {k: (v.strip("'\" ") == 'True' if v.strip() in ('True', 'False') else v.strip("'\" "))
                        for k, v in pairs}
    return {}


def read_trial(folder):
    path = folder / 'trial' / 'trial.csv'
    if not path.is_file():
        path = folder / 'trial.csv'
    with path.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r.get('sim_s')]
    if not rows:
        return None, math.nan
    data = np.array([[float(r['sim_s']), float(r['odom_x_m']), float(r['odom_y_m']),
                      float(r['odom_yaw_rad'])] for r in rows])
    data = data[np.r_[True, np.diff(data[:, 0]) > 0]]
    start = float(rows[0]['sim_s']) - float(rows[0].get('elapsed_s') or 0.)
    return data, start


def read_bag(folder, run):
    files = sorted(glob.glob(str(folder / 'bag' / '*.db3')))
    if not files:
        return
    try:
        from rclpy.serialization import deserialize_message
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Imu
    except ImportError:
        run.notes.append('未加载 ROS 2 环境（source /opt/ros/jazzy/setup.bash），跳过 bag 分析')
        return

    def yaw(q):
        return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def stamp(h):
        return h.stamp.sec + h.stamp.nanosec * 1e-9

    def read(connection, topic, kind):
        row = connection.execute('select id from topics where name=?', (topic,)).fetchone()
        if row is None:
            return []
        out = []
        for (blob,) in connection.execute(
                'select data from messages where topic_id=? order by timestamp', (row[0],)):
            try:
                out.append(deserialize_message(blob, kind))
            except Exception:
                break
        return out

    def odom_array(messages):
        if not messages:
            return None
        rows = []
        for m in messages:
            c = m.pose.covariance
            rows.append([stamp(m.header), m.pose.pose.position.x, m.pose.pose.position.y,
                         yaw(m.pose.pose.orientation), m.twist.twist.linear.x, m.twist.twist.angular.z,
                         c[0], c[1], c[7], c[35]])
        data = np.array(rows)
        data = data[np.r_[True, np.diff(data[:, 0]) > 0]]
        data[:, 3] = np.unwrap(data[:, 3])
        return data

    odom, wheel, imu = [], [], []
    for path in files:
        try:
            connection = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
            odom += read(connection, '/odom', Odometry)
            wheel += read(connection, '/wheel/odom', Odometry)
            imu += read(connection, '/imu', Imu)
        except sqlite3.DatabaseError as error:
            run.notes.append(f'bag 读取失败（{error}），可能录制被中断')
    run.odom = odom_array(odom)
    run.wheel = odom_array(wheel)
    if imu:
        data = np.array([[stamp(m.header), yaw(m.orientation), m.angular_velocity.z] for m in imu])
        data = data[np.r_[True, np.diff(data[:, 0]) > 0]]
        data[:, 1] = np.unwrap(data[:, 1])
        run.imu = data


def load(folder, use_bag=True):
    run = Run(folder=folder, name=folder.name if folder.name not in ('predictive', 'reactive', 'fixed')
              else f'{folder.parent.name}/{folder.name}')
    run.settings = parse_settings(folder)
    for name in ('metrics.json', 'trial/result.json', 'result.json'):
        if (folder / name).is_file():
            run.metrics = json.loads((folder / name).read_text())
            break
    run.ticks, run.start = read_trial(folder)
    if not math.isfinite(run.start):
        run.start = run.metrics.get('start_sim_s', math.nan)
    if (folder / 'truth.csv').is_file():
        truth = np.loadtxt(folder / 'truth.csv', delimiter=',', skiprows=1, ndmin=2)
        if len(truth) > 1:
            truth = truth[np.r_[True, np.diff(truth[:, 0]) > 0]]
            truth[:, 3] = np.unwrap(truth[:, 3])
            run.truth = truth
    if use_bag:
        read_bag(folder, run)
        end = run.ticks[-1, 0] if run.ticks is not None else math.nan
        if run.odom is not None and math.isfinite(end) and end > run.start:
            covered = (min(run.odom[-1, 0], end) - max(run.odom[0, 0], run.start)) / (end - run.start)
            if covered < 0.9:
                run.notes.append(f'bag 里的 /odom 只覆盖导航过程的 {max(covered, 0) * 100:.0f}%（录制提前停止），'
                                 f'地图上的估计路径改用 trial.csv')
                run.bag_partial = True
    s = run.settings
    if s.get('ekf') in (True, 'True'):
        run.method = 'ekf'
    elif s.get('corrected') in (True, 'True'):
        run.method = 'imu'
    elif run.wheel is not None:
        run.method = 'ekf' if run.odom is not None and np.any(run.odom[:, 6] > 0) else 'imu'
    elif s or run.odom is not None:
        run.method = 'wheel'
    if run.method == 'wheel' and run.wheel is None and run.odom is not None:
        run.wheel = run.odom          # in wheel-only mode /odom is the raw wheel odometry
    return run


def discover(paths):
    found = []
    for path in paths:
        path = Path(path)
        candidates = [path] + sorted(p.parent.parent if p.parent.name == 'trial' else p.parent
                                     for p in path.rglob('trial.csv'))
        for folder in candidates:
            if any(part in ('GZ_HOMEDIR', 'ROS_HOME', 'ros_home', 'github-clone') for part in folder.parts):
                continue
            if ((folder / 'trial' / 'trial.csv').is_file() or (folder / 'trial.csv').is_file()) \
                    and folder.resolve() not in [f.resolve() for f in found]:
                found.append(folder)
    return found


# ---------------------------------------------------------------- analysis

def against_truth(t, xy, yaw, truth):
    """Position and heading error of an estimate sampled at times t."""
    tx, ty, tyaw = (interp(t, truth[:, 0], truth[:, i]) for i in (1, 2, 3))
    keep = np.isfinite(tx)
    t, xy, yaw, tx, ty, tyaw = t[keep], xy[keep], yaw[keep], tx[keep], ty[keep], tyaw[keep]
    d = xy - np.column_stack([tx, ty])
    along = d[:, 0] * np.cos(tyaw) + d[:, 1] * np.sin(tyaw)
    cross = -d[:, 0] * np.sin(tyaw) + d[:, 1] * np.cos(tyaw)
    err = np.hypot(d[:, 0], d[:, 1])
    yaw_err = np.degrees(wrap(yaw - tyaw))
    return dict(t=t, err=err, along=along, cross=cross, yaw_err=yaw_err, keep=keep)


def best_lag(t, xy, truth):
    """Time shift that best aligns the estimate with the truth (positive: estimate lags)."""
    best = (math.inf, 0.)
    for lag in np.arange(-0.1, 0.501, 0.005):
        tx, ty = interp(t - lag, truth[:, 0], truth[:, 1]), interp(t - lag, truth[:, 0], truth[:, 2])
        ok = np.isfinite(tx)
        if ok.sum() > 10:
            rmse = float(np.sqrt(np.mean((xy[ok, 0] - tx[ok])**2 + (xy[ok, 1] - ty[ok])**2)))
            best = min(best, (rmse, float(lag)))
    return best


def summarize_error(e, t0):
    out = dict(rmse_m=float(np.sqrt(np.mean(e['err']**2))), max_m=float(e['err'].max()),
               final_m=float(e['err'][-1]), along_rms_m=float(np.sqrt(np.mean(e['along']**2))),
               along_mean_m=float(e['along'].mean()), cross_rms_m=float(np.sqrt(np.mean(e['cross']**2))),
               yaw_mean_abs_deg=float(np.abs(e['yaw_err']).mean()),
               yaw_max_abs_deg=float(np.abs(e['yaw_err']).max()))
    for limit in (0.05, 0.10, 0.50):
        over = np.nonzero(e['err'] > limit)[0]
        out[f'first_over_{int(limit * 100)}cm_s'] = float(e['t'][over[0]] - t0) if len(over) else None
    return out


def slip_events(wheel, ref_t, ref_yaw, imu, threshold_deg, start):
    """1 s windows where wheel heading drifts from the reference heading by more than threshold."""
    ry = interp(wheel[:, 0], ref_t, ref_yaw)
    ok = np.isfinite(ry) & (wheel[:, 0] >= start - 1)
    t, wy, ry, v, w = wheel[ok, 0], wheel[ok, 3], ry[ok], wheel[ok, 4], wheel[ok, 5]
    if len(t) < 3:
        return [], None
    growth = np.degrees(np.diff(wy) - np.diff(ry))
    ref_rate = np.diff(ry) / np.diff(t)
    bins = np.floor(t[1:] - start).astype(int)
    events = []
    for b in np.unique(bins):
        k = bins == b
        added = float(growth[k].sum())
        if abs(added) < threshold_deg:
            continue
        window = (t[1:][k][0], t[1:][k][-1])
        gyro = None
        if imu is not None:
            g = (imu[:, 0] >= window[0]) & (imu[:, 0] <= window[1])
            gyro = float(np.abs(imu[g, 2]).max()) if g.any() else None
        wheel_w = float(np.abs(w[1:][k]).max())
        true_w = float(np.abs(ref_rate[k]).max())
        events.append(dict(start_s=float(b), end_s=float(b + 1), added_deg=added,
                           wheel_w_max=wheel_w, gyro_w_max=gyro, ref_w_max=true_w,
                           mean_speed=float(np.abs(v[1:][k]).mean()),
                           kind='slip' if wheel_w > 1.25 * max(true_w, 0.05) else 'drift'))
    turn = np.abs(np.diff(wy)).sum(), np.abs(np.diff(ry)).sum()
    return events, dict(wheel_turn_deg=float(np.degrees(turn[0])), ref_turn_deg=float(np.degrees(turn[1])),
                        turn_ratio=float(turn[0] / turn[1]) if turn[1] > 0 else None,
                        final_heading_err_deg=float(np.degrees(wrap(wy[-1] - ry[-1]))),
                        max_heading_err_deg=float(np.abs(np.degrees(wrap(wy - ry))).max()))


def analyse(run, slip_deg):
    res = dict(run=run.name, folder=str(run.folder), method=run.method,
               sensors=run.settings.get('sensors', 'ideal'),
               outcome=run.metrics.get('outcome'), elapsed_s=run.metrics.get('elapsed_s'),
               has_truth=run.truth is not None, has_bag=run.odom is not None, has_imu=run.imu is not None)
    t0 = run.start
    end = run.ticks[-1, 0] if run.ticks is not None else math.inf
    if run.truth is not None:
        tr = run.truth
        res['true_goal_distance_m'] = run.metrics.get('true_goal_distance_m')
        if run.ticks is not None:
            k = run.ticks[:, 0] >= t0 - 1e-6
            e = against_truth(run.ticks[k, 0], run.ticks[k, 1:3], run.ticks[k, 3], tr)
            if len(e['t']):
                res['planner'] = summarize_error(e, t0)
                res['planner_series'] = e
                rmse, lag = best_lag(e['t'], run.ticks[k][e['keep'], 1:3], tr)
                useful = rmse < 0.85 * res['planner']['rmse_m'] and lag < 0.495
                res['planner']['best_lag_s'] = lag if useful else None
                res['planner']['rmse_after_lag_m'] = rmse if useful else None
        if run.odom is not None:
            k = (run.odom[:, 0] >= t0) & (run.odom[:, 0] <= end)
            e = against_truth(run.odom[k, 0], run.odom[k, 1:3], run.odom[k, 3], tr)
            if len(e['t']):
                res['sensor'] = summarize_error(e, t0)
                res['sensor_series'] = e
                rmse, lag = best_lag(e['t'], run.odom[k][e['keep'], 1:3], tr)
                useful = rmse < 0.85 * res['sensor']['rmse_m'] and lag < 0.495
                res['sensor']['best_lag_s'] = lag if useful else None
                res['sensor']['rmse_after_lag_m'] = rmse if useful else None
                cov = run.odom[k][e['keep'], 6:10]
                if np.any(cov[:, 0] > 0):
                    tx, ty = interp(e['t'], tr[:, 0], tr[:, 1]), interp(e['t'], tr[:, 0], tr[:, 2])
                    est = run.odom[k][e['keep'], 1:3]
                    d = est - np.column_stack([tx, ty])
                    nees = []
                    for (dx, dy), (cxx, cxy, cyy, _) in zip(d, cov):
                        p = np.array([[cxx, cxy], [cxy, cyy]])
                        nees.append(float(np.array([dx, dy]) @ np.linalg.pinv(p) @ np.array([dx, dy]))
                                    if np.linalg.det(p) > 0 else math.nan)
                    nees = np.array(nees)
                    yaw_z = np.radians(e['yaw_err']) / np.sqrt(np.maximum(cov[:, 3], 1e-18))
                    res['covariance'] = dict(
                        mean_nees_xy=float(np.nanmean(nees)), within_95_xy=float(np.nanmean(nees < CHI2_2DOF_95)),
                        within_2sigma_yaw=float(np.mean(np.abs(yaw_z) < 2)),
                        final_sigma_xy_m=float(math.sqrt(max(cov[-1, 0], cov[-1, 2]))))
                    res['covariance_series'] = dict(t=e['t'], sigma=np.sqrt(np.maximum(cov[:, 0], cov[:, 2])))
        if run.imu is not None:
            k = (run.imu[:, 0] >= max(tr[0, 0], t0)) & (run.imu[:, 0] <= min(tr[-1, 0], end))
            ie = np.degrees(wrap(run.imu[k, 1] - interp(run.imu[k, 0], tr[:, 0], tr[:, 3])))
            ie = ie[np.isfinite(ie)]
            if len(ie) > 50:
                res['imu'] = dict(mean_deg=float(ie.mean()), std_deg=float(ie.std()), max_abs_deg=float(np.abs(ie).max()),
                                  final_deg=float(ie[-1]))
    if run.wheel is not None:
        if run.truth is not None:
            ref = (run.truth[:, 0], run.truth[:, 3], 'Gazebo truth')
        elif run.imu is not None:
            ref = (run.imu[:, 0], run.imu[:, 1], 'IMU yaw')
        else:
            ref = None
        if ref is not None:
            k = run.wheel[:, 0] <= end
            events, turn = slip_events(run.wheel[k], ref[0], ref[1], run.imu, slip_deg, t0)
            res['wheel_heading_reference'] = ref[2]
            res['slip_events'] = events
            if turn:
                res['wheel'] = turn
        if run.truth is not None:
            k = (run.wheel[:, 0] >= t0) & (run.wheel[:, 0] <= end)
            w = run.wheel[k]
            if len(w) > 2:
                tx, ty = interp(w[:, 0], run.truth[:, 0], run.truth[:, 1]), interp(w[:, 0], run.truth[:, 0], run.truth[:, 2])
                ok = np.isfinite(tx)
                if ok.sum() > 2:
                    dw = np.hypot(np.diff(w[ok, 1]), np.diff(w[ok, 2])).sum()
                    dt = np.hypot(np.diff(tx[ok]), np.diff(ty[ok])).sum()
                    res.setdefault('wheel', {})['distance_ratio'] = float(dw / dt) if dt > 0 else None
                    if run.method != 'wheel':
                        e = against_truth(w[ok, 0], w[ok, 1:3], w[ok, 3], run.truth)
                        res['raw_wheel'] = summarize_error(e, t0)
                        res['raw_wheel_series'] = e
    res['findings'] = findings(run, res)
    return res


def findings(run, r):
    out = []
    p = r.get('sensor') or r.get('planner')
    if not r['has_truth']:
        out.append('没有 truth.csv：无法计算真实误差。' + ('只能检查轮式与 IMU 航向的一致性。'
                   if r['has_imu'] else 'bag 里也没有 /imu，只能画出机器人以为的路径。'))
    if p:
        level = ('厘米级' if p['rmse_m'] < 0.05 else '分米级' if p['rmse_m'] < 0.3 else '米级')
        out.append(f"定位误差{level}：RMSE {p['rmse_m'] * 100:.1f} cm，最大 {p['max_m'] * 100:.1f} cm，"
                   f"平均航向误差 {p['yaw_mean_abs_deg']:.2f}°。")
    pl = r.get('planner')
    if pl and pl['best_lag_s'] and pl['best_lag_s'] > 0 and pl['rmse_m'] < 0.1:
        out.append(f"规划器用到的位姿平均落后约 {pl['best_lag_s'] * 1000:.0f} ms：补偿后 RMSE 从 "
                   f"{pl['rmse_m'] * 100:.1f} cm 降到 {pl['rmse_after_lag_m'] * 100:.1f} cm"
                   f"（沿行驶方向 {pl['along_rms_m'] * 100:.1f} cm，横向 {pl['cross_rms_m'] * 100:.1f} cm）。"
                   f"这部分来自消息延迟，不是估计器本身。")
    s_ = r.get('sensor')
    if s_ and pl and s_['rmse_m'] < 0.8 * pl['rmse_m']:
        out.append(f"按传感器时间戳算 RMSE 是 {s_['rmse_m'] * 100:.1f} cm，比规划器采样的 "
                   f"{pl['rmse_m'] * 100:.1f} cm 小：差值是延迟造成的。")
    events = r.get('slip_events') or []
    slips = [e for e in events if e['kind'] == 'slip']
    if events:
        total = sum(e['added_deg'] for e in events)
        worst = max(events, key=lambda e: abs(e['added_deg']))
        ref = r.get('wheel_heading_reference')
        out.append(f"原始轮式航向（参考：{ref}）有 {len(events)} 个 1 s 窗口误差增长超过阈值，"
                   f"合计 {total:+.1f}°；最大在导航后 {worst['start_s']:.0f}–{worst['end_s']:.0f} s，"
                   f"{worst['added_deg']:+.1f}°（轮式 ω {worst['wheel_w_max']:.2f} vs 实际 "
                   f"{worst['ref_w_max']:.2f} rad/s）。")
        if slips:
            out.append(f"{len(slips)} 个窗口里轮式角速度明显大于实际角速度：轮子打滑/空转，"
                       f"通常出现在起步急转、原地转向或碰撞时。")
    wheel = r.get('wheel') or {}
    if wheel.get('distance_ratio') and wheel.get('turn_ratio'):
        out.append(f"原始轮式：距离比 {wheel['distance_ratio']:.3f}，转角比 {wheel['turn_ratio']:.3f}"
                   + ('，距离准而角度错：误差来自航向' if abs(wheel['distance_ratio'] - 1) < 0.03
                      and abs(wheel['turn_ratio'] - 1) > 0.05 else '') + '。')
    if r.get('raw_wheel') and p:
        out.append(f"同一次运行里，原始轮式单独推算的 RMSE 为 {r['raw_wheel']['rmse_m'] * 100:.1f} cm，"
                   f"估计器把它降到 {p['rmse_m'] * 100:.1f} cm。")
    imu = r.get('imu')
    if imu:
        if imu['std_deg'] < 0.02 and r.get('sensors') == 'ideal':
            out.append(f"IMU yaw 与真值几乎一致（σ {imu['std_deg']:.4f}°）：仿真 IMU 姿态没有噪声和漂移，"
                       f"IMU 方案的结果偏乐观。")
        else:
            out.append(f"IMU yaw 误差 σ {imu['std_deg']:.3f}°，最大 {imu['max_abs_deg']:.3f}°，"
                       f"结束时 {imu['final_deg']:+.2f}°" + ("（陀螺积分航向，零偏和刻度误差随时间累积）"
                       if r.get('sensors') == 'realistic' else '') + '。')
    cov = r.get('covariance')
    if cov:
        verdict = ('协方差偏小（过度自信）' if cov['within_95_xy'] < 0.8 else
                   '协方差偏大（过于保守）' if cov['mean_nees_xy'] < 0.5 else '协方差与误差大致相符')
        out.append(f"EKF 一致性：位置 NEES 均值 {cov['mean_nees_xy']:.2f}（理想 2），"
                   f"{cov['within_95_xy'] * 100:.0f}% 落在 95% 椭圆内，航向 "
                   f"{cov['within_2sigma_yaw'] * 100:.0f}% 在 ±2σ 内：{verdict}。")
    outcome = r.get('outcome')
    tg = r.get('true_goal_distance_m')
    if outcome == 'goal' and tg is not None and tg > GOAL_TOLERANCE_M:
        out.append(f"Nav2 判定到达，但真实距离目标 {tg * 100:.1f} cm，超过 {GOAL_TOLERANCE_M * 100:.0f} cm 容差。")
    if outcome not in (None, 'goal') and p and p['final_m'] > 0.3:
        out.append(f"结果为 {outcome}，结束时定位已偏 {p['final_m']:.2f} m：定位误差很可能是失败原因之一。")
    if outcome not in (None, 'goal') and p and p['final_m'] < 0.05:
        out.append(f"结果为 {outcome}，但结束时定位误差只有 {p['final_m'] * 100:.1f} cm：失败原因不在定位。")
    out.extend(run.notes)
    return out


# ---------------------------------------------------------------- plots

def style():
    plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK,
                         'xtick.color': GREY, 'ytick.color': GREY, 'axes.edgecolor': '#CBD6DE'})


def tidy(axis):
    axis.spines[['top', 'right']].set_visible(False)
    axis.grid(color=RULE)
    axis.set_axisbelow(True)


def draw_arena(axis, run):
    """Known aisle arena; skipped for other fixtures or if the simulation package is unavailable."""
    if not run.name.startswith('aisle') or 'seed' not in run.settings:
        return False
    try:
        import sys
        sys.path.insert(0, str(ROOT))
        from simulation.scenario import routes, GOAL_X
    except Exception:
        return False
    for route in routes(int(run.settings['seed'])):
        dy = np.array([-route.amplitude, route.amplitude])
        axis.plot(route.x + dy * np.sin(route.tilt), dy * np.cos(route.tilt),
                  color='#E8EEF2', lw=4, solid_capstyle='round', zorder=1)
    axis.axhline(-3.68, color=GREY, lw=1)
    from matplotlib.patches import Rectangle
    axis.add_patch(Rectangle((9.725, -3.35), .55, .5, angle=np.degrees(-.35),
                             rotation_point='center', facecolor='#B8C4CE'))
    axis.scatter(GOAL_X, 0, marker='*', s=140, color=INK, zorder=6)
    return True


def plot_map(axis, run, color, legend=True):
    arena = draw_arena(axis, run)
    t0, end = run.start, (run.ticks[-1, 0] if run.ticks is not None else math.inf)
    if run.truth is not None:
        k = (run.truth[:, 0] >= t0 - 0.5) & (run.truth[:, 0] <= end + 0.5)
        axis.plot(run.truth[k, 1], run.truth[k, 2], color=INK, lw=2, label='Actual (Gazebo)', zorder=3)
    if run.wheel is not None and run.method != 'wheel':
        k = (run.wheel[:, 0] >= t0) & (run.wheel[:, 0] <= end)
        axis.plot(run.wheel[k, 1], run.wheel[k, 2], ':', color=GREY, lw=1.6, label='Raw wheel odometry', zorder=2)
    est = run.odom if run.odom is not None and not run.bag_partial else run.ticks
    k = (est[:, 0] >= t0) & (est[:, 0] <= end)
    axis.plot(est[k, 1], est[k, 2], '--', color=color, lw=2, label='Believed (/odom)', zorder=4)
    if run.metrics.get('outcome') == 'collision' and k.any():
        if run.truth is not None:
            axis.scatter(*run.truth[run.truth[:, 0] <= end][-1, 1:3], marker='X', s=90, color=INK, zorder=7)
        axis.scatter(est[k][-1, 1], est[k][-1, 2], marker='X', s=90, color=color, zorder=7)
    if arena:
        axis.set(xlim=(-.4, 15.6), ylim=(-4, .8))
    axis.set_aspect('equal', adjustable='datalim' if not arena else 'box')
    axis.set(xlabel='x (m)', ylabel='y (m)')
    tidy(axis)
    if legend:
        axis.legend(loc='lower right', frameon=False, fontsize=8.5, ncol=3)


def shade_events(axis, res):
    for e in res.get('slip_events') or []:
        axis.axvspan(e['start_s'], e['end_s'], color='#ec4647' if e['kind'] == 'slip' else '#f2a600',
                     alpha=.15, lw=0)


def plot_run(run, res, out, color):
    style()
    rows = 4 if (run.wheel is not None and (run.truth is not None or run.imu is not None)) else 3
    fig = plt.figure(figsize=(12, 3.2 * rows + 1.4))
    grid = fig.add_gridspec(rows, 1, height_ratios=[1.35] + [1] * (rows - 1), hspace=.5,
                            left=.08, right=.97, top=1 - 1.1 / (3.2 * rows + 1.4), bottom=.05)
    fig.text(.08, 1 - .45 / (3.2 * rows + 1.4), f"{run.name}", fontsize=15, weight='bold')
    outcome = res.get('outcome') or 'n/a'
    fig.text(.08, 1 - .8 / (3.2 * rows + 1.4),
             f"{method_name(run)}   ·   sensors: {res.get('sensors', 'ideal')}   ·   outcome: {outcome}   ·   "
             f"navigation start {run.start:.1f} s sim   ·   red bands: wheel slip, amber: wheel heading drift",
             color=GREY)
    plot_map(fig.add_subplot(grid[0]), run, color)

    axis = fig.add_subplot(grid[1])
    for key, label, c, ls in (('sensor_series', 'Estimate at sensor stamps', color, '-'),
                              ('planner_series', 'Estimate at planner ticks', INK, ':'),
                              ('raw_wheel_series', 'Raw wheel odometry', GREY, '--')):
        e = res.get(key)
        if e is not None:
            axis.plot(e['t'] - run.start, np.maximum(e['err'], 1e-4), ls, color=c, lw=1.6, label=label)
    if res.get('covariance_series'):
        cs = res['covariance_series']
        axis.plot(cs['t'] - run.start, 2 * cs['sigma'], color='#6a4ce2', lw=1.2, label='EKF 2σ (largest axis)')
    if axis.lines:
        axis.set_yscale('log')
        axis.legend(loc='lower right', bbox_to_anchor=(1, 1.0), frameon=False, fontsize=8.5, ncol=4)
    else:
        axis.text(.5, .5, 'No ground truth (truth.csv) for this run', transform=axis.transAxes,
                  ha='center', color=GREY)
    shade_events(axis, res)
    axis.set(ylabel='Position error (m)', title='Distance between believed and actual position')
    axis.title.set_horizontalalignment('left'); axis.title.set_x(0)
    tidy(axis)

    axis = fig.add_subplot(grid[2])
    for key, label, c, ls in (('sensor_series', 'Estimate', color, '-'),
                              ('raw_wheel_series', 'Raw wheel odometry', GREY, '--')):
        e = res.get(key)
        if e is not None:
            axis.plot(e['t'] - run.start, e['yaw_err'], ls, color=c, lw=1.6, label=label)
    if res.get('sensor_series') is None and res.get('planner_series') is not None:
        e = res['planner_series']
        axis.plot(e['t'] - run.start, e['yaw_err'], color=color, lw=1.6, label='Estimate (planner ticks)')
    if run.truth is None and run.wheel is not None and run.imu is not None:
        k = run.wheel[:, 0] >= run.start
        diff = np.degrees(wrap(run.wheel[k, 3] - interp(run.wheel[k, 0], run.imu[:, 0], run.imu[:, 1])))
        axis.plot(run.wheel[k, 0] - run.start, diff, color=GREY, lw=1.6, label='Wheel yaw − IMU yaw')
    if not axis.lines:
        axis.text(.5, .5, 'No heading reference (needs truth.csv or /imu in the bag)',
                  transform=axis.transAxes, ha='center', color=GREY)
    axis.axhline(0, color=GREY, lw=.8)
    shade_events(axis, res)
    if len(axis.lines) > 1:
        axis.legend(handles=axis.lines[:-1], loc='lower right', bbox_to_anchor=(1, 1.0), frameon=False,
                    fontsize=8.5, ncol=3)
    axis.set(ylabel='Heading error (deg)', title='Heading error')
    axis.title.set_horizontalalignment('left'); axis.title.set_x(0)
    tidy(axis)

    if rows == 4:
        axis = fig.add_subplot(grid[3])
        k = run.wheel[:, 0] >= run.start - 1
        axis.plot(run.wheel[k, 0] - run.start, run.wheel[k, 5], color=GREY, lw=1.4, label='Wheel odometry ω')
        if run.imu is not None:
            k = run.imu[:, 0] >= run.start - 1
            axis.plot(run.imu[k, 0] - run.start, run.imu[k, 2], color=color, lw=1, alpha=.8, label='IMU gyro ω')
        if run.truth is not None:
            tr = run.truth
            k = tr[:, 0] >= run.start - 1
            rate = np.gradient(tr[k, 3], tr[k, 0])
            axis.plot(tr[k, 0] - run.start, rate, color=INK, lw=1, label='Actual ω (Gazebo)')
        shade_events(axis, res)
        axis.legend(loc='lower right', bbox_to_anchor=(1, 1.0), frameon=False, fontsize=8.5, ncol=3)
        axis.set(ylabel='Turn rate (rad/s)', title='Turn rate (wheel above actual = slip)')
        axis.title.set_horizontalalignment('left'); axis.title.set_x(0)
        tidy(axis)
    fig.axes[-1].set_xlabel('Time since navigation start (s)')
    end = (run.ticks[-1, 0] - run.start) if run.ticks is not None else None
    for a in fig.axes[1:]:
        a.set_xlim(-1, end + 1 if end else None)
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_comparison(runs, results, out):
    style()
    n = len(runs)
    fig = plt.figure(figsize=(12, 2.9 * n + 4))
    grid = fig.add_gridspec(n + 1, 1, height_ratios=[1] * n + [1.3], hspace=.6,
                            left=.08, right=.97, top=1 - 1 / (2.9 * n + 4), bottom=.05)
    fig.text(.08, 1 - .45 / (2.9 * n + 4), 'Self-localization: believed path vs actual path',
             fontsize=15, weight='bold')
    errors = fig.add_subplot(grid[n])
    for i, (run, res) in enumerate(zip(runs, results)):
        color = COLORS[i % len(COLORS)]
        axis = fig.add_subplot(grid[i])
        plot_map(axis, run, color, legend=(i == 0))
        p = res.get('sensor') or res.get('planner')
        sub = (f"RMSE {p['rmse_m'] * 100:.1f} cm · max {p['max_m'] * 100:.1f} cm · "
               f"mean |yaw| {p['yaw_mean_abs_deg']:.2f}°") if p else 'no ground truth'
        axis.set_title(f"{run.name}  —  {method_name(run)}  ·  {res.get('outcome') or 'n/a'}  ·  {sub}",
                       loc='left', fontsize=9.5)
        e = res.get('sensor_series') or res.get('planner_series')
        if e is not None:
            errors.plot(e['t'] - run.start, np.maximum(e['err'], 1e-4), color=color, lw=1.8,
                        label=f"{run.name} ({method_name(run)})")
    if errors.lines:
        errors.set_yscale('log')
        errors.legend(loc='upper right', frameon=False, fontsize=8)
    errors.set(xlabel='Time since navigation start (s)', ylabel='Position error (m)')
    errors.set_title('Distance between believed and actual position', loc='left', fontsize=10)
    tidy(errors)
    fig.savefig(out, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------- report

def cm(value):
    return '—' if value is None else f'{value * 100:.1f}'


def write_report(runs, results, out):
    lines = ['# 自定位诊断报告', '', f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}", '',
             '误差以 Gazebo 真值为准。"传感器时刻" 用 bag 里 /odom 自己的时间戳，反映估计器本身；'
             '"规划器时刻" 用 trial.csv 每 0.1 s 的采样，包含消息延迟，是导航实际用到的位姿。', '',
             '| 运行 | 方法 | 结果 | RMSE 传感器/规划器 (cm) | 最大 (cm) | 平均航向误差 (°) | 最佳延迟 (ms) | 原始轮式 RMSE (cm) | 打滑窗口 |',
             '|---|---|---|---|---|---|---|---|---|']
    for run, r in zip(runs, results):
        s, p = r.get('sensor'), r.get('planner')
        main = s or p
        lag = (p or {}).get('best_lag_s')
        raw = r.get('raw_wheel') or (s if run.method == 'wheel' else None)
        lines.append(f"| {run.name} | {method_name(run)} | {r.get('outcome') or '—'} | "
                     f"{cm(s and s['rmse_m'])} / {cm(p and p['rmse_m'])} | {cm(main and main['max_m'])} | "
                     f"{'—' if not main else format(main['yaw_mean_abs_deg'], '.2f')} | "
                     f"{'—' if lag is None else format(lag * 1000, '.0f')} | {cm(raw and raw['rmse_m'])} | "
                     f"{len(r.get('slip_events') or [])} |")
    for run, r in zip(runs, results):
        lines += ['', f'## {run.name}', '', f'- 目录：`{run.folder}`', f'- 方法：{method_name(run)}', f"- 传感器：{r.get('sensors', 'ideal')}",
                  f"- 数据：truth {'有' if r['has_truth'] else '无'} · bag /odom {'有' if r['has_bag'] else '无'} · "
                  f"IMU {'有' if r['has_imu'] else '无'}", f'- 图：`{run.name.replace("/", "_")}.png`', '',
                  '**诊断**', '']
        lines += [f'- {f}' for f in r['findings']] or ['- （无）']
        events = r.get('slip_events') or []
        if events:
            lines += ['', '| 导航后时间 (s) | 新增航向误差 (°) | 类型 | 轮式 ω (rad/s) | 陀螺 ω | 参考 ω | 平均速度 (m/s) |',
                      '|---|---|---|---|---|---|---|']
            for e in events:
                lines.append(f"| {e['start_s']:.0f}–{e['end_s']:.0f} | {e['added_deg']:+.1f} | "
                             f"{'打滑' if e['kind'] == 'slip' else '漂移'} | {e['wheel_w_max']:.2f} | "
                             f"{'—' if e['gyro_w_max'] is None else format(e['gyro_w_max'], '.2f')} | "
                             f"{e['ref_w_max']:.2f} | {e['mean_speed']:.3f} |")
    out.write_text('\n'.join(lines) + '\n')


def flat(r):
    row = {k: r.get(k) for k in ('run', 'method', 'outcome', 'elapsed_s', 'true_goal_distance_m')}
    for group in ('sensor', 'planner', 'raw_wheel', 'wheel', 'imu', 'covariance'):
        for k, v in (r.get(group) or {}).items():
            row[f'{group}_{k}'] = v
    row['slip_windows'] = len(r.get('slip_events') or [])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('paths', nargs='+', type=Path, help='run folders or folders containing runs')
    parser.add_argument('--out', type=Path, help='output folder')
    parser.add_argument('--slip-deg', type=float, default=2.0,
                        help='flag 1 s windows where wheel heading error grows by more than this (default 2°)')
    parser.add_argument('--no-bag', action='store_true', help='skip the rosbag (faster, fewer diagnostics)')
    args = parser.parse_args()
    folders = discover(args.paths)
    if not folders:
        parser.error('no run folders with trial/trial.csv found')
    if args.out:
        out = args.out
    elif len(folders) == 1:
        out = folders[0] / 'localization'
    else:
        out = ROOT / 'runs' / f"localization-report-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    runs, results = [], []
    for i, folder in enumerate(folders):
        print(f'[{i + 1}/{len(folders)}] {folder}', flush=True)
        try:
            run = load(folder, use_bag=not args.no_bag)
            res = analyse(run, args.slip_deg)
        except Exception as error:
            print(f'    skipped: {error}')
            continue
        try:
            plot_run(run, res, out / f"{run.name.replace('/', '_')}.png", COLORS[len(runs) % len(COLORS)])
        except Exception as error:
            res['findings'].append(f'画图失败：{error!r}')
        runs.append(run)
        results.append(res)
        for f in res['findings']:
            print('    -', f)
    if not runs:
        raise SystemExit('nothing analysed')
    if 1 < len(runs) <= len(COLORS):
        plot_comparison(runs, results, out / 'comparison.png')
    elif len(runs) > len(COLORS):
        print(f'{len(runs)} runs: comparison.png needs at most {len(COLORS)}; see the per-run figures')
    write_report(runs, results, out / 'report.md')
    rows = [flat(r) for r in results]
    (out / 'summary.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (out / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f'\nReport: {out / "report.md"}')


if __name__ == '__main__':
    main()
