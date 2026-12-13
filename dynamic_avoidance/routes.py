"""Reference paths in the arena's wheel-odometry frame."""
import math

import numpy as np
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path

from simulation.scenario import CROSSING_GOAL_X, GOAL_X


def reference_path(position, route, stamp):
    # The side route follows the open aisle in the known room layout.
    # LiDAR and DWB still handle the actual obstacles and steering.
    points = [tuple(position)]
    if route == 'aisle':
        points.extend([(0.53, -2.70), (0.96, -3.11), (8.72, -3.11),
                       (9.36, -2.55), (10.59, -2.55), (11.29, -3.11),
                       (13.85, -3.11), (14.68, -1.35)])
    points.append((CROSSING_GOAL_X if route == 'crossing' else GOAL_X, 0.0))
    path = Path()
    path.header.frame_id = 'odom'
    path.header.stamp = stamp
    for index, (start, end) in enumerate(zip(points, points[1:])):
        dx, dy = end[0] - start[0], end[1] - start[1]
        steps = max(1, math.ceil(math.hypot(dx, dy) / 0.05))
        half_yaw = 0.5 * math.atan2(dy, dx)
        for fraction in np.linspace(0., 1., steps + 1)[int(index > 0):]:
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = float(start[0] + fraction * dx)
            pose.pose.position.y = float(start[1] + fraction * dy)
            pose.pose.orientation.z = math.sin(half_yaw)
            pose.pose.orientation.w = math.cos(half_yaw)
            path.poses.append(pose)
    return path
