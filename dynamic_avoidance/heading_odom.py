"""Integrate wheel travel along the Burger IMU heading at a known start pose."""
import math

import rclpy
from geometry_msgs.msg import TransformStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from tf2_ros import TransformBroadcaster

from .wheel_travel import WheelTravel
from .pose_ekf import MODELS


def yaw(q):
    return math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))


class HeadingOdom(Node):
    def __init__(self):
        super().__init__('heading_odom')
        use_ekf = self.declare_parameter('use_ekf', False).value
        model = self.declare_parameter('ekf_model', 'fixed').value
        if model not in MODELS:
            raise ValueError(f'ekf_model must be one of {sorted(MODELS)}')
        self.ekf = MODELS[model]() if use_ekf else None
        self.travel = WheelTravel() if not use_ekf else None
        self.get_logger().info(f'Wheel + IMU pose EKF ({model})' if use_ekf else 'Direct IMU heading')
        self.last_stamp = -1
        self.publisher = self.create_publisher(Odometry, '/odom', 10)
        self.broadcaster = TransformBroadcaster(self)
        wheel = Subscriber(self, Odometry, '/wheel/odom', qos_profile=qos_profile_sensor_data)
        imu = Subscriber(self, Imu, '/imu', qos_profile=qos_profile_sensor_data)
        self.sync = ApproximateTimeSynchronizer([wheel, imu], queue_size=30, slop=.012)
        self.sync.registerCallback(self.publish_pose)

    def publish_pose(self, msg, imu):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        q = imu.orientation
        norm = math.hypot(q.x, q.y, q.z, q.w)
        if (stamp <= self.last_stamp or imu.orientation_covariance[0] < 0
                or not .999 < norm < 1.001):
            return
        self.last_stamp = stamp
        pose = msg.pose.pose
        p = pose.position
        h = yaw(q)
        wheel = (p.x, p.y, yaw(pose.orientation))
        if self.ekf is None:
            p.x, p.y = self.travel.update(*wheel, h)
        else:
            p.x, p.y, h = self.ekf.update(stamp, wheel, h, imu.orientation_covariance[8])
            self.ekf.write_covariance(msg.pose.covariance)
        pose.orientation.x = pose.orientation.y = 0.
        pose.orientation.z, pose.orientation.w = math.sin(h/2), math.cos(h/2)
        # Keep the measured wheel twist used by DWB for its dynamic window.
        tf = TransformStamped(header=msg.header, child_frame_id=msg.child_frame_id)
        tf.transform.translation.x, tf.transform.translation.y = p.x, p.y
        tf.transform.translation.z = p.z
        tf.transform.rotation = pose.orientation
        self.broadcaster.sendTransform(tf)
        self.publisher.publish(msg)


def main():
    rclpy.init()
    node = HeadingOdom()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
