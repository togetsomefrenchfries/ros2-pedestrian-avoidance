"""Reload the arena on simulated contact between the TurtleBot and a landmark."""
import argparse
from pathlib import Path
import re
from time import monotonic

import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ros_gz_interfaces.msg import Contacts
from std_msgs.msg import String

from .scenario import RESET_TOPIC

ROBOT_NAMES = {'burger', 'turtlebot3_burger'}
STATIC_LANDMARKS = {'crate', 'low_block', 'occlusion_screen'}


def scoped_names(entity):
    return set(re.split(r'::|/', entity.name))


def landmark_name(entity):
    for name in scoped_names(entity):
        if name in STATIC_LANDMARKS or name.startswith('crowd_obstacle_'):
            return name
    return None


class ResetMonitor(Node):
    def __init__(self):
        super().__init__('landmark_reset_monitor')
        self.landmark = None
        self.deadline = None
        self.create_subscription(Contacts, '/scenario/landmark_contacts',
                                 self.contact, qos_profile_sensor_data)
        self.notice = self.create_publisher(String, RESET_TOPIC, 10)
        self.stop = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.create_timer(0.05, self.notify_planner)

    def contact(self, message):
        if self.landmark is not None:
            return
        for contact in message.contacts:
            first, second = contact.collision1, contact.collision2
            for robot, other in ((first, second), (second, first)):
                landmark = landmark_name(other)
                if landmark is not None and ROBOT_NAMES & scoped_names(robot):
                    self.landmark = landmark
                    self.deadline = monotonic() + 0.75
                    self.get_logger().info(f'Contact with {landmark}. Reloading the arena.')
                    return

    def notify_planner(self):
        if self.landmark is None:
            return
        self.notice.publish(String(data=self.landmark))
        stop = TwistStamped()
        stop.header.stamp = self.get_clock().now().to_msg()
        self.stop.publish(stop)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reset-file', type=Path, required=True)
    args = parser.parse_args()
    rclpy.init()
    node = ResetMonitor()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            if node.deadline is not None and monotonic() >= node.deadline:
                args.reset_file.write_text(f'{node.landmark}\n', encoding='utf-8')
                return
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
