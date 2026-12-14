"""Publish LiDAR tracks, start Nav2 FollowPath, and record trial evidence."""
import argparse
from collections import deque
import csv
import json
import math
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from crowd_dwb.msg import Track as TrackMsg, TrackArray, TrajectoryCheck
from geometry_msgs.msg import TwistStamped
from nav2_msgs.action import FollowPath
from nav_msgs.msg import Odometry
from nav_msgs.msg import Path as RoutePath
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from simulation.scenario import CROSSING_GOAL_X, CROSSING_START_S, GOAL_X, RESET_TOPIC
from .routes import reference_path
from .staging import CrossingStages, Stage
from .tracking import Tracker, on_arena_wall, segment_scan

CONTROLLERS = {'reactive': 'Reactive', 'fixed': 'FixedPredictive', 'predictive': 'Predictive',
               'hybrid': 'Hybrid', 'layered': 'Layered'}


def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))


class Trial(Node):
    def __init__(self, mode, route, output, clustering, retain_stopped=False, tracker='cv'):
        super().__init__('crowd_trial', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.mode, self.route = mode, route
        self.output = output
        self.goal_x = CROSSING_GOAL_X if route == 'crossing' else GOAL_X
        self.start_at = CROSSING_START_S if route == 'crossing' else 0.
        self.filter_walls = False
        self.time_limit = 40. if route == 'crossing' else 170.
        self.adaptive_clustering = clustering == 'adaptive'
        if mode == 'layered':
            tracker = 'imm'
        self.tracker = Tracker(model=tracker)
        self.get_logger().info(f'LiDAR tracker: {tracker.upper()}')
        self.staging = CrossingStages() if mode in ('predictive', 'hybrid') and route == 'direct' else None
        self.retain_stopped = retain_stopped or self.staging is not None or mode == 'layered'
        self.stage = Stage()
        self.supervisor = ''
        if mode in ('hybrid', 'layered'):
            self.create_subscription(String, '/crowd/supervisor', self.receive_supervisor, 5)
        self.buffer = Buffer(cache_time=Duration(seconds=4), node=self)
        self.listener = TransformListener(self.buffer, self)
        self.odom = self.command = self.last_clock = None
        self.pending_scans = deque(maxlen=3 if self.staging else 1)
        self.tf_retries = self.scan_count = 0
        self.goal_handle = self.started = self.last_position = self.last_row = None
        self.outcome = None
        self.last_dynamics_hold = None
        self.distance = 0.
        self.raw = np.empty((0, 2))
        self.follow_path = ActionClient(self, FollowPath, '/follow_path')
        self.tracks = self.create_publisher(TrackArray, '/crowd/tracks', 5)
        self.route_pub = self.create_publisher(RoutePath, '/crowd/reference_path', 2)
        for type_, topic, callback, qos in [
            (LaserScan, '/scan', self.receive_scan, qos_profile_sensor_data),
            (Odometry, '/odom', self.receive_odom, qos_profile_sensor_data),
            (TwistStamped, '/cmd_vel', self.receive_command, 10),
            (TrajectoryCheck, '/crowd/dynamics', self.receive_dynamics, 5),
            (Clock, '/clock', self.receive_clock, qos_profile_sensor_data),
            (String, RESET_TOPIC, self.receive_collision, 10),
        ]:
            self.create_subscription(type_, topic, callback, qos)

        self.file = (output / 'trial.csv').open('w', newline='', buffering=1)
        self.timing_file = (output / 'scan_timing.csv').open('w', newline='', buffering=1)
        self.timing_csv = csv.writer(self.timing_file)
        self.timing_csv.writerow(['scan_s', 'received_sim_s', 'processed_sim_s', 'received_count',
                                  'tf_retries', 'queue_wall_ms', 'compute_publish_wall_ms'])
        self.track_file = (output / 'tracks.csv').open('w', newline='', buffering=1)
        self.dynamics_file = (output / 'dynamics.csv').open('w', newline='', buffering=1)
        self.dynamics_csv = csv.writer(self.dynamics_file)
        self.dynamics_csv.writerow(['sim_s', 'command_speed_mps', 'command_turn_radps',
                                    'nearest_forward_track_id', 'nearest_forward_track_distance_m',
                                    'inline_time_s', 'inline_lateral_distance_m',
                                    'minimum_footprint_gap_m', 'minimum_gap_time_s',
                                    'collision_rejected_candidates'])
        self.csv = csv.writer(self.file)
        self.track_csv = csv.writer(self.track_file)
        self.csv.writerow(['mode', 'route', 'sim_s', 'elapsed_s', 'odom_x_m', 'odom_y_m',
                           'odom_yaw_rad', 'odom_speed_mps', 'odom_turn_radps',
                           'command_speed_mps', 'command_turn_radps',
                           'nearest_lidar_return_m_from_base', 'odom_distance_m',
                           'moving_tracks', 'visible_moving_tracks', 'occluded_moving_tracks',
                           'state', 'scan_age_s', 'crossing_stage', 'stage_confidence',
                           'active_track_id', 'next_track_id', 'staging_gap_m',
                           'staging_limit_x_m', 'staging_reason', 'goal_distance_m',
                           'crossing_speed_mps', 'crossing_speed_checks',
                           'previous_track_id', 'previous_dx_m', 'previous_dy_m', 'dwb_speed_cap_mps',
                           'supervisor'])
        self.track_csv.writerow(['scan_s', 'track_id', 'moving', 'lead_s', 'x_m', 'y_m',
                                 'vx_mps', 'vy_mps', 'variance_x_m2', 'covariance_xy_m2',
                                 'variance_y_m2', 'last_seen_s', 'observed_in_scan',
                                 'variance_vx_m2', 'covariance_vxvy_m2', 'variance_vy_m2',
                                 'process_noise', 'p_stationary', 'p_uniform', 'p_maneuver'])
        self.create_timer(0.1, self.tick)
        if self.staging:
            # Retry a pending transform without waiting a full control cycle.
            self.create_timer(0.025, self.process_scan)

    def receive_scan(self, message):
        self.scan_count += 1
        self.pending_scans.append((message, self.get_clock().now().nanoseconds * 1e-9, monotonic()))

    def receive_odom(self, message):
        self.odom = message

    def receive_supervisor(self, message):
        self.supervisor = message.data

    def receive_command(self, message):
        self.command = message.twist

    def receive_dynamics(self, message):
        stamp = Time.from_msg(message.header.stamp).nanoseconds * 1e-9
        if abs(message.command_speed_mps) < 0.01 and message.collision_rejected_candidates:
            self.last_dynamics_hold = stamp
        else:
            self.last_dynamics_hold = None
        self.dynamics_csv.writerow([
            stamp, message.command_speed_mps, message.command_turn_radps,
            message.nearest_forward_track_id or '', message.nearest_forward_track_distance_m,
            message.inline_time_s, message.inline_lateral_distance_m,
            message.minimum_footprint_gap_m, message.minimum_gap_time_s,
            message.collision_rejected_candidates,
        ])

    def receive_clock(self, message):
        stamp = Time.from_msg(message.clock).nanoseconds
        if self.last_clock is not None and stamp < self.last_clock - 500_000_000:
            self.finish('environment_reset')
        self.last_clock = stamp

    def receive_collision(self, message):
        self.finish('collision', message.data)

    def finish(self, outcome, detail=''):
        if self.outcome is not None:
            return
        self.outcome = outcome
        if self.last_row is not None:
            row = self.last_row.copy()
            row[16] = outcome
            self.csv.writerow(row)
        elapsed = 0. if self.started is None else self.get_clock().now().nanoseconds * 1e-9 - self.started
        (self.output / 'result.json').write_text(json.dumps({
            'outcome': outcome,
            'detail': detail,
            'start_sim_s': self.started,
            'elapsed_s': elapsed,
            'odom_distance_m': self.distance,
            'goal_distance_m': math.hypot(self.goal_x - self.last_row[4], self.last_row[5])
            if self.last_row is not None else None,
        }, indent=2) + '\n', encoding='utf-8')
        self.get_logger().info(f'{outcome} at {elapsed:.1f} sim s, odom path {self.distance:.2f} m {detail}')
        if self.goal_handle is not None and outcome != 'goal':
            self.goal_handle.cancel_goal_async()

    def process_scan(self):
        if not self.pending_scans or self.outcome is not None:
            return
        now = self.get_clock().now().nanoseconds
        # Use the newest transformable scan. A newer scan waiting for TF must
        # not overwrite an older one whose exact-time transform just arrived.
        for index in range(len(self.pending_scans) - 1, -1, -1):
            scan, received_sim, received_wall = self.pending_scans[index]
            stamp = Time.from_msg(scan.header.stamp)
            if stamp.nanoseconds > now:
                continue
            try:
                transform = self.buffer.lookup_transform('odom', scan.header.frame_id, stamp).transform
                robot = (self.buffer.lookup_transform('odom', 'base_footprint', stamp).transform
                         if self.staging is not None else None)
            except TransformException:
                self.tf_retries += 1
                continue
            for _ in range(index + 1):
                self.pending_scans.popleft()
            break
        else:
            return
        started_wall = monotonic()
        sensor = np.array([transform.translation.x, transform.translation.y])
        groups = segment_scan(scan.ranges, scan.angle_min, scan.angle_increment,
                              scan.range_min, scan.range_max, sensor,
                              yaw(transform.rotation), adaptive=self.adaptive_clustering)
        observations = groups
        if self.filter_walls:
            observations = [group for group in groups if not on_arena_wall(group)]
        if self.tracker.update(observations, stamp.nanoseconds * 1e-9, sensor) is None:
            return
        self.raw = np.concatenate(groups) if groups else np.empty((0, 2))
        batch = TrackArray()
        batch.header.stamp = scan.header.stamp
        batch.header.frame_id = 'odom'
        for track in self.tracker.tracks:
            if track.hits < 3:
                continue
            if track.include_in_prediction(self.retain_stopped):
                item = TrackMsg()
                item.id = track.identifier
                item.x, item.y, item.vx, item.vy = map(float, track.state)
                item.radius = float(track.radius)
                item.seconds_since_seen = self.tracker.stamp - track.last_seen
                item.covariance = track.covariance.ravel().tolist()
                item.process_noise = track.process_noise
                if hasattr(track, 'mode_probability'):
                    item.mode_probability = track.mode_probability.tolist()
                batch.tracks.append(item)
        if self.staging is not None and self.odom is not None:
            previous_speed = self.stage.crossing_speed_mps
            self.stage = self.staging.update(
                robot.translation.x, robot.translation.y, self.odom.twist.twist.linear.x,
                self.tracker.stamp, self.tracker.tracks, self.goal_x,
                dwb_holding=self.last_dynamics_hold is not None
                and abs(self.tracker.stamp - self.last_dynamics_hold) <= 0.25)
            if self.stage.limit_x is not None:
                batch.staging_limit_active = True
                batch.staging_limit_x = self.stage.limit_x
            batch.crossing_speed_mps = self.stage.crossing_speed_mps or self.stage.dwb_speed_cap_mps or 0.0
            if self.stage.crossing_speed_mps and self.stage.crossing_speed_mps != previous_speed:
                self.get_logger().info(
                    f'Crossing track {self.stage.active_id} at up to '
                    f'{self.stage.crossing_speed_mps:.2f} m/s')
            if self.stage.transition:
                if self.stage.confidence is None:
                    message = f'{self.stage.label} | {self.stage.reason}'
                else:
                    message = (f'{self.stage.label} | track {self.stage.active_id} | '
                               f'{self.stage.confidence:.1%} confidence')
                self.get_logger().info(message)
        self.tracks.publish(batch)
        self.timing_csv.writerow([self.tracker.stamp, received_sim, now * 1e-9, self.scan_count,
                                  self.tf_retries, (started_wall - received_wall) * 1000.,
                                  (monotonic() - started_wall) * 1000.])
        self.tf_retries = 0
        for track in self.tracker.tracks:
            if track.hits < 3:
                continue
            modes = getattr(track, 'mode_probability', (math.nan,) * 3)
            for lead in (0., 0.5, 1., 1.5, 2., 3., 4.):
                state, cov = track.forecast(lead)
                self.track_csv.writerow([self.tracker.stamp, track.identifier, int(track.moving),
                                         lead, *state, cov[0, 0], cov[0, 1], cov[1, 1],
                                         track.last_seen, int(track.last_seen == self.tracker.stamp),
                                         cov[2, 2], cov[2, 3], cov[3, 3],
                                         track.process_noise, *modes])

    def goal_response(self, future):
        handle = future.result()
        if self.outcome is not None:
            if handle.accepted:
                handle.cancel_goal_async()
            return
        if not handle.accepted:
            self.finish('nav2_goal_rejected')
            return
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(self.goal_result)

    def goal_result(self, future):
        result = future.result()
        self.goal_handle = None
        if result.status == GoalStatus.STATUS_SUCCEEDED:
            self.finish('goal')
        else:
            self.finish('nav2_incomplete', f'code {result.result.error_code}: {result.result.error_msg}')

    def tick(self):
        if self.outcome is not None:
            return
        self.process_scan()
        if self.odom is None or self.tracker.stamp is None:
            return
        stamp = self.get_clock().now()
        now = stamp.nanoseconds * 1e-9
        scan_age = now - self.tracker.stamp
        pose = self.odom.pose.pose
        position = np.array([pose.position.x, pose.position.y])
        if self.started is None:
            if now + 1e-6 < self.start_at:
                return
            if self.start_at and now > self.start_at + 0.15:
                self.finish('missed_start', f'Nav2 and sensor data unavailable at {self.start_at:.1f} s')
                return
            if not (0. <= scan_age <= 0.35 and len(self.raw) and self.follow_path.server_is_ready()):
                return
            self.started = now
            path = reference_path(position, self.route, stamp.to_msg())
            self.route_pub.publish(path)
            controller = 'StagedPredictive' if self.mode == 'predictive' and self.staging else CONTROLLERS[self.mode]
            progress = 'patient_progress_checker' if self.mode == 'layered' else 'progress_checker'
            goal = FollowPath.Goal(path=path, controller_id=controller,
                                   goal_checker_id='goal_checker', progress_checker_id=progress)
            self.follow_path.send_goal_async(goal).add_done_callback(self.goal_response)
            self.get_logger().info(f'Following {self.route} path with Nav2 {controller}')

        self.distance += (np.linalg.norm(position - self.last_position)
                          if self.last_position is not None else 0.)
        self.last_position = position
        command = self.command
        v, w = (command.linear.x, command.angular.z) if command is not None else (0., 0.)
        nearest = (np.min(np.linalg.norm(self.raw - position, axis=1))
                   if len(self.raw) and 0. <= scan_age <= 0.35 else math.nan)
        tracks = [track for track in self.tracker.tracks if track.moving]
        visible = sum(track.last_seen == self.tracker.stamp for track in tracks)
        velocity = self.odom.twist.twist
        elapsed = now - self.started
        self.last_row = [self.mode, self.route, now, elapsed, *position, yaw(pose.orientation),
                         velocity.linear.x, velocity.angular.z, v, w, nearest, self.distance,
                         len(tracks), visible, len(tracks) - visible,
                         'waiting' if abs(v) < 0.01 and abs(w) < 0.05 else 'running',
                         scan_age, self.stage.label, self.stage.confidence, self.stage.active_id,
                         self.stage.next_id, self.stage.gap_m, self.stage.limit_x, self.stage.reason,
                         math.hypot(self.goal_x - position[0], position[1]),
                         self.stage.crossing_speed_mps, self.stage.speed_checks,
                         self.stage.previous_id, self.stage.previous_dx_m, self.stage.previous_dy_m,
                         None if self.mode == 'hybrid' else (self.stage.crossing_speed_mps or self.stage.dwb_speed_cap_mps),
                         self.supervisor]
        self.csv.writerow(self.last_row)
        if elapsed >= self.time_limit:
            self.finish('timeout')


def main():
    parser = argparse.ArgumentParser(description='Send a path to Nav2 and log sensor evidence.')
    parser.add_argument('--mode', choices=CONTROLLERS, default='predictive')
    parser.add_argument('--route', choices=['aisle', 'direct', 'straight', 'crossing'], default='aisle')
    parser.add_argument('--tracker', choices=['cv', 'imm'],
                        help='Use IMM by default for predictive direct trials and CV elsewhere.')
    parser.add_argument('--start-at', type=float, help='Scheduled simulation time for an aisle or direct trial.')
    parser.add_argument('--filter-walls', action='store_true', help='Exclude mapped walls from aisle tracking.')
    parser.add_argument('--clustering', choices=['adaptive', 'fixed'], default='adaptive')
    parser.add_argument('--retain-stopped', action='store_true',
                        help='Keep previously moving tracks in the critic during stops.')
    parser.add_argument('--output', type=Path, help='Use an existing experiment output path under runs.')
    args = parser.parse_args()
    if args.mode == 'layered':
        args.tracker = 'imm'
    if args.tracker is None:
        args.tracker = 'imm' if args.mode in ('predictive', 'hybrid') and args.route == 'direct' else 'cv'
    if args.mode == 'hybrid' and (args.route != 'direct' or args.tracker != 'imm'):
        parser.error('hybrid requires the direct route and IMM')
    if args.filter_walls and args.route not in ('aisle', 'straight'):
        parser.error('--filter-walls uses the aisle map')
    if args.start_at is not None and (args.route == 'crossing' or not 0 < args.start_at <= 60):
        parser.error('--start-at requires aisle or direct and a time in (0, 60] s')
    if args.mode == 'fixed' and args.route == 'direct':
        parser.error('Use crossing or aisle for fixed clearance. Direct uses a separate staged policy.')
    runs = Path(__file__).resolve().parents[1] / 'runs'
    runs.mkdir(exist_ok=True)
    if args.output is None:
        output = Path(mkdtemp(prefix=f'dwb-{args.mode}-{args.route}-', dir=runs))
    else:
        output = args.output.resolve()
        if not output.is_relative_to(runs) or output == runs:
            parser.error('--output must be a subdirectory of the project runs folder')
        output.mkdir(parents=True, exist_ok=False)
    (output / 'settings.txt').write_text(
        f'mode={args.mode}\nroute={args.route}\nclustering={args.clustering}\ntracker={args.tracker}\n'
        f'filter_walls={args.filter_walls}\nstart_at={args.start_at}\n'
        f'retain_stopped={args.retain_stopped or args.mode == "layered" or (args.mode in ("predictive", "hybrid") and args.route == "direct")}\n',
        encoding='utf-8')
    print(f'Planner output: {output}', flush=True)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    trial = Trial(args.mode, args.route, output, args.clustering, args.retain_stopped, args.tracker)
    trial.filter_walls = args.filter_walls
    if args.start_at is not None:
        trial.start_at = args.start_at
    deadline = monotonic() + 35. + 5. * (args.start_at or 0.)
    try:
        while rclpy.ok() and trial.outcome is None:
            rclpy.spin_once(trial, timeout_sec=0.25)
            if trial.started is None and monotonic() > deadline:
                trial.finish('startup_timeout', 'Check /scan, /odom, TF, and Nav2 follow_path.')
    except (KeyboardInterrupt, ExternalShutdownException):
        if rclpy.ok():
            trial.finish('interrupted')
    finally:
        grace = monotonic() + 0.5
        while rclpy.ok() and trial.goal_handle is not None and monotonic() < grace:
            rclpy.spin_once(trial, timeout_sec=0.05)
        trial.file.close()
        trial.timing_file.close()
        trial.dynamics_file.close()
        trial.track_file.close()
        trial.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if trial.outcome == 'goal' else 1
