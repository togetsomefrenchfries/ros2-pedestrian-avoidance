"""Consumer MEMS IMU and its firmware, between Gazebo and the robot.

Gazebo's IMU orientation is the true pose. A real Burger reports the OpenCR
firmware estimate instead: the z gyro is calibrated once at rest and then
integrated, so heading drifts with the remaining bias and the scale error.
This node reads the Gazebo rate on /imu/sim, adds the errors from
``simulation.sensor_profile.ImuErrors`` and publishes that estimate on /imu.
"""
import argparse
import math

import numpy as np

from simulation.sensor_profile import ImuErrors


class ImuDevice:
    """Deterministic for a seed: the bias is a function of sim time only."""

    def __init__(self, seed, errors=ImuErrors()):
        self.e = errors
        bias_rng = np.random.default_rng([seed, 1])
        self.white = np.random.default_rng([seed, 2])
        self.turn_on = bias_rng.normal(0., errors.turn_on_bias_std)
        self.bias_rng = bias_rng
        self.drift = [bias_rng.normal(0., errors.bias_drift_std)]
        self.decay = math.exp(-errors.bias_grid / errors.bias_drift_tau)
        self.step = errors.bias_drift_std * math.sqrt(1 - self.decay**2)
        # Firmware state.
        self.sum = 0.
        self.count = 0
        self.offset = None
        self.yaw = 0.
        self.previous = None

    def bias(self, t):
        k = max(t, 0.) / self.e.bias_grid
        i = int(k)
        while len(self.drift) < i + 2:
            self.drift.append(self.decay * self.drift[-1]
                              + self.step * self.bias_rng.normal())
        a = k - i
        return self.turn_on + (1 - a) * self.drift[i] + a * self.drift[i + 1]

    def measure(self, t, true_rate):
        """Raw z gyro the chip would report for a true rate in rad/s."""
        return ((1 + self.e.scale_error) * true_rate + self.bias(t)
                + self.white.normal(0., self.e.white_std))

    def firmware(self, t, raw):
        """Return (yaw, calibrated rate). Yaw stays 0 until calibrated."""
        start, end = self.e.calibration_window
        if self.offset is None:
            if start <= t <= end:
                self.sum += raw
                self.count += 1
            if t > end:
                self.offset = self.sum / self.count if self.count else 0.
                self.previous = (t, raw - self.offset)
            return self.yaw, raw - (self.offset or 0.)
        rate = raw - self.offset
        t0, rate0 = self.previous
        if t > t0:
            self.yaw = math.remainder(self.yaw + .5 * (rate + rate0) * (t - t0), 2 * math.pi)
        self.previous = (t, rate)
        return self.yaw, rate


def main():
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=7)
    args, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args)
    node = Node('imu_device')
    device = ImuDevice(args.seed)
    publisher = node.create_publisher(Imu, '/imu', 50)
    node.get_logger().info(f'MEMS IMU model, seed {args.seed}, '
                           f'turn-on bias {math.degrees(device.turn_on):.3f} deg/s')

    def receive(msg):
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        calibrated = device.offset is not None
        yaw, rate = device.firmware(t, device.measure(t, msg.angular_velocity.z))
        if not calibrated and device.offset is not None:
            node.get_logger().info(
                f'gyro calibrated at {t:.2f} s: offset {math.degrees(device.offset):.4f} deg/s, '
                f'true bias {math.degrees(device.bias(t)):.4f} deg/s')
        msg.angular_velocity.z = rate
        msg.orientation.x = msg.orientation.y = 0.
        msg.orientation.z, msg.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        msg.orientation_covariance = [0.] * 9
        publisher.publish(msg)

    node.create_subscription(Imu, '/imu/sim', receive, qos_profile_sensor_data)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
