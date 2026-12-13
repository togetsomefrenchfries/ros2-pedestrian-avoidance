"""Layer 3: a safety supervisor between the local planner and the robot.

Stopping is not always safe: an obstacle can walk into a robot that waits in
its path. Every control cycle this node rolls out the planner's command and a
few escape actions over the next 2 s against the tracked obstacles' forecasts
(the same IMM tracks the DWB critic uses) and the floor's walls:

    planner   the Nav2 command, held
    stop      brake to zero
    forward   full speed ahead, straight or turning either way
    reverse   full speed back, straight or turning either way

If the planner's command (stopping included) is forecast to come within
TRIGGER_GAP_M of an obstacle within TRIGGER_HORIZON_S, the supervisor takes
over with the action whose smallest forecast gap is largest, and holds it for
at least HOLD_S. It hands control back once the planner's own command is
forecast clear again. Ground truth is never read.

    python3 -m dynamic_avoidance.supervisor   # normally started by the launch file
"""
from dataclasses import dataclass
import math

import numpy as np

ROBOT_RADIUS_M = 0.17           # matches the costmap's robot_radius
MAX_SPEED = 0.22
REVERSE_SPEED = -0.22
TURN_RATE = 0.9
LINEAR_ACCEL = 0.45
ANGULAR_ACCEL = 4.0
STEP_S = 0.1
HORIZON_S = 2.0
TRIGGER_HORIZON_S = 1.5
TRIGGER_GAP_M = 0.0
RELEASE_GAP_M = 0.06
PREFERENCE_M = 0.03             # an escape must beat the planner by this much
SIGMA_SCALE = 0.5               # forecast spread taken off each gap
HOLD_S = 0.6
TRACK_TIMEOUT_S = 0.65
COMMAND_TIMEOUT_S = 0.3
ARENA = (-1.86, 16.86, -3.68, 3.68)

ESCAPES = {
    'stop': (0.0, 0.0),
    'forward': (MAX_SPEED, 0.0),
    'forward-left': (MAX_SPEED, TURN_RATE),
    'forward-right': (MAX_SPEED, -TURN_RATE),
    'reverse': (REVERSE_SPEED, 0.0),
    'reverse-left': (REVERSE_SPEED, TURN_RATE),
    'reverse-right': (REVERSE_SPEED, -TURN_RATE),
}


@dataclass
class Obstacle:
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    covariance: np.ndarray      # 4x4 for [x, y, vx, vy]
    process_noise: float = 0.10


def rollout(x, y, theta, v, w, target_v, target_w, horizon=HORIZON_S):
    """Unicycle poses at STEP_S under the same acceleration limits as DWB."""
    poses = []
    for _ in range(int(round(horizon / STEP_S))):
        v += np.clip(target_v - v, -LINEAR_ACCEL * STEP_S, LINEAR_ACCEL * STEP_S)
        w += np.clip(target_w - w, -ANGULAR_ACCEL * STEP_S, ANGULAR_ACCEL * STEP_S)
        theta += w * STEP_S
        x += v * math.cos(theta) * STEP_S
        y += v * math.sin(theta) * STEP_S
        poses.append((x, y))
    return np.array(poses)


def forecast_centres(obstacle, times, arena=ARENA):
    xs = np.clip(obstacle.x + obstacle.vx * times, arena[0] + obstacle.radius, arena[1] - obstacle.radius)
    ys = np.clip(obstacle.y + obstacle.vy * times, arena[2] + obstacle.radius, arena[3] - obstacle.radius)
    return np.column_stack((xs, ys))


def forecast_sigma(obstacle, times):
    """Largest-axis position standard deviation of the forecast at each time."""
    cov = obstacle.covariance
    sigmas = []
    for t in times:
        matrix = np.array([[1, 0, t, 0], [0, 1, 0, t]])
        position = matrix @ cov @ matrix.T + np.eye(2) * obstacle.process_noise * t**3 / 3
        sigmas.append(math.sqrt(max(np.linalg.eigvalsh(position)[-1], 0.)))
    return np.array(sigmas)


def gaps(poses, obstacles, age=0., arena=ARENA):
    """Smallest forecast gap at each pose: obstacles minus spread, and walls."""
    times = STEP_S * np.arange(1, len(poses) + 1)
    wall = np.minimum.reduce([poses[:, 0] - arena[0], arena[1] - poses[:, 0],
                              poses[:, 1] - arena[2], arena[3] - poses[:, 1]]) - ROBOT_RADIUS_M
    result = wall
    for obstacle in obstacles:
        centres = forecast_centres(obstacle, times + age, arena)
        distance = np.linalg.norm(poses - centres, axis=1)
        gap = distance - ROBOT_RADIUS_M - obstacle.radius - SIGMA_SCALE * forecast_sigma(obstacle, times + age)
        result = np.minimum(result, gap)
    return result


@dataclass
class Decision:
    action: str            # 'planner' or one of ESCAPES
    command: tuple
    planner_gap: float     # smallest forecast gap of the planner's command
    chosen_gap: float
    time_to_contact: float  # first time the planner's gap goes negative, or inf


def decide(state, planner_command, obstacles, age=0., holding=None):
    """Pick the command to send. state = (x, y, theta, v, w) in odom.

    holding: the escape currently held, if any; it is kept unless the
    planner's command is forecast clear by RELEASE_GAP_M.
    """
    x, y, theta, v, w = state
    planner_poses = rollout(x, y, theta, v, w, *planner_command)
    planner_gaps = gaps(planner_poses, obstacles, age)
    trigger_steps = int(round(TRIGGER_HORIZON_S / STEP_S))
    planner_near = float(planner_gaps[:trigger_steps].min())
    planner_all = float(planner_gaps.min())
    below = np.flatnonzero(planner_gaps < 0.)
    ttc = float(STEP_S * (below[0] + 1)) if below.size else math.inf
    in_danger = planner_near < TRIGGER_GAP_M
    if holding is None and not in_danger:
        return Decision('planner', planner_command, planner_all, planner_all, ttc)
    if holding is not None and planner_near >= RELEASE_GAP_M:
        return Decision('planner', planner_command, planner_all, planner_all, ttc)
    best, best_gap = 'planner', planner_all
    for name, command in ESCAPES.items():
        gap = float(gaps(rollout(x, y, theta, v, w, *command), obstacles, age).min())
        margin = 0. if name == holding else PREFERENCE_M
        if gap > best_gap + margin:
            best, best_gap = name, gap
    if best == 'planner':
        return Decision('planner', planner_command, planner_all, planner_all, ttc)
    return Decision(best, ESCAPES[best], planner_all, best_gap, ttc)


def main():
    import rclpy
    from crowd_dwb.msg import TrackArray
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.time import Time
    from std_msgs.msg import String

    class Supervisor(Node):
        def __init__(self):
            super().__init__('safety_supervisor',
                             parameter_overrides=[Parameter('use_sim_time', value=True)])
            self.odom = self.tracks = self.planner = None
            self.planner_stamp = None
            self.holding, self.hold_until = None, -math.inf
            self.output = self.create_publisher(TwistStamped, '/cmd_vel', 10)
            self.status = self.create_publisher(String, '/crowd/supervisor', 10)
            self.create_subscription(TwistStamped, '/cmd_vel_nav', self.receive_planner, 10)
            self.create_subscription(Odometry, '/odom', self.receive_odom, qos_profile_sensor_data)
            self.create_subscription(TrackArray, '/crowd/tracks', self.receive_tracks, 5)
            self.create_timer(0.05, self.tick)

        def now(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def receive_planner(self, message):
            self.planner = (message.twist.linear.x, message.twist.angular.z)
            self.planner_stamp = self.now()
            self.tick()

        def receive_odom(self, message):
            self.odom = message

        def receive_tracks(self, message):
            self.tracks = message

        def publish(self, command, header_stamp):
            message = TwistStamped()
            message.header.stamp = header_stamp
            message.header.frame_id = 'base_footprint'
            message.twist.linear.x, message.twist.angular.z = map(float, command)
            self.output.publish(message)

        def tick(self):
            now = self.now()
            stamp = self.get_clock().now().to_msg()
            fresh_planner = self.planner_stamp is not None and now - self.planner_stamp <= COMMAND_TIMEOUT_S
            planner = self.planner if fresh_planner else (0., 0.)
            if self.odom is None or self.tracks is None:
                if fresh_planner:
                    self.publish(planner, stamp)
                return
            age = now - Time.from_msg(self.tracks.header.stamp).nanoseconds * 1e-9
            if not 0. <= age <= TRACK_TIMEOUT_S:
                self.holding = None
                self.publish(planner, stamp)
                self.status.publish(String(data='pass: stale tracks'))
                return
            pose, twist = self.odom.pose.pose, self.odom.twist.twist
            q = pose.orientation
            theta = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
            state = (pose.position.x, pose.position.y, theta, twist.linear.x, twist.angular.z)
            obstacles = [Obstacle(t.x, t.y, t.vx, t.vy, t.radius, np.array(t.covariance).reshape(4, 4),
                                  t.process_noise or 0.10) for t in self.tracks.tracks]
            decision = decide(state, planner, obstacles, age, self.holding)
            if decision.action == 'planner' and self.holding is not None and now < self.hold_until:
                decision = Decision(self.holding, ESCAPES[self.holding], decision.planner_gap,
                                    decision.chosen_gap, decision.time_to_contact)
            if decision.action == 'planner':
                if self.holding is not None:
                    self.get_logger().info(f'Released {self.holding}; planner gap {decision.planner_gap:.2f} m')
                self.holding = None
            elif decision.action != self.holding:
                self.get_logger().info(
                    f'Takeover: {decision.action}, gap {decision.chosen_gap:.2f} m vs planner '
                    f'{decision.planner_gap:.2f} m, contact in {decision.time_to_contact:.1f} s')
                self.holding, self.hold_until = decision.action, now + HOLD_S
            if fresh_planner or decision.action != 'planner':
                self.publish(decision.command, stamp)
            self.status.publish(String(data=(
                f'{decision.action}: planner gap {decision.planner_gap:.2f} m, '
                f'chosen {decision.chosen_gap:.2f} m, ttc {decision.time_to_contact:.1f} s')))

    rclpy.init()
    node = Supervisor()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
