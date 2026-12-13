"""Independent mixed-fixture truth logger and circular-footprint collision referee.

Only collision events leave this observer. Poses never feed tracking or planning.
"""
import argparse
import csv
import math
from pathlib import Path
import threading

ROBOT_RADIUS = .105
OBSTACLE_RADIUS = .19


def footprint_gap(robot, obstacle):
    return math.dist(robot, obstacle) - ROBOT_RADIUS - OBSTACLE_RADIUS


def main():
    import rclpy
    from rclpy.node import Node as RosNode
    from gz.transport13 import Node
    from gz.msgs10.pose_v_pb2 import Pose_V
    from std_msgs.msg import String
    from simulation.scenario import RESET_TOPIC

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rclpy.init()
    node = RosNode('mixed_collision_referee')
    publisher = node.create_publisher(String, RESET_TOPIC, 10)
    transport = Node()
    lock = threading.Lock()
    collision = None
    last = -1.
    stream = (args.output / 'obstacle_truth.csv').open('w', buffering=1)
    writer = csv.writer(stream)
    writer.writerow(['sim_s', 'name', 'x_m', 'y_m', 'robot_x_m', 'robot_y_m', 'footprint_gap_m'])

    def observe(message):
        nonlocal collision, last
        stamp = message.header.stamp
        now = stamp.sec + stamp.nsec * 1e-9
        robot = next(((p.position.x, p.position.y) for p in message.pose
                      if p.name in ('burger', 'turtlebot3_burger')), None)
        if robot is None:
            return
        with lock:
            record = now >= last + .02
            for pose in message.pose:
                if not pose.name.startswith('crowd_obstacle_'):
                    continue
                xy = (pose.position.x, pose.position.y)
                gap = footprint_gap(robot, xy)
                if record:
                    writer.writerow([now, pose.name, *xy, *robot, gap])
                if gap <= 0 and collision is None:
                    collision = f'{pose.name}: circular footprint overlap'
                    (args.output / 'collision.txt').write_text(collision + '\n')
            if record:
                last = now

    def announce():
        with lock:
            if collision is not None:
                publisher.publish(String(data=collision))

    if not transport.subscribe(Pose_V, '/world/crowd/pose/info', observe):
        raise RuntimeError('Mixed truth pose subscription failed')
    node.create_timer(.05, announce)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        transport.unsubscribe('/world/crowd/pose/info')
        with lock:
            stream.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
