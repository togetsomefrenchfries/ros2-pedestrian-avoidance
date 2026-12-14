"""Draw the live odom-frame Kalman tracks in the project's aligned Gazebo world."""
import math
import time

import numpy as np
import rclpy
from crowd_dwb.msg import TrackArray
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.marker_pb2 import Marker
from gz.msgs10.marker_v_pb2 import Marker_V
from gz.transport13 import Node as Transport
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from dynamic_avoidance.tracking import WHITE_ACCELERATION, process_covariance, transition

# 90% contour of a two-dimensional Gaussian (chi-squared, two degrees of freedom).
RADIUS_90 = math.sqrt(-2 * math.log(.1))
ANGLES = np.linspace(0, 2 * math.pi, 49)
CIRCLE = np.array([np.cos(ANGLES), np.sin(ANGLES)])
COLORS = [(0.0, .70, .24), (.0, .30, 1.), (.85, .0, .42)]
LEADS = (0., 1., 2.)


def position_forecast(track, lead):
    state = np.array([track.x, track.y, track.vx, track.vy])
    covariance = np.asarray(track.covariance).reshape(4, 4)
    matrix = transition(lead)
    predicted = matrix @ state
    density = track.process_noise if track.process_noise > 0. else WHITE_ACCELERATION
    uncertainty = matrix @ covariance @ matrix.T + process_covariance(lead, density)
    values, axes = np.linalg.eigh(uncertainty[:2, :2])
    radii = RADIUS_90 * np.sqrt(values.clip(min=0.))
    return predicted[:2], (axes @ (radii[:, None] * CIRCLE)).T


def geometry(batch):
    markers = Marker_V()
    # The camera looks down on the arena. Keep the lines above all cylinders.
    def layer(color, kind):
        marker = markers.marker.add(ns='kf_tracks', id=len(markers.marker) + 1,
                                    action=Marker.ADD_MODIFY, type=kind, visibility=Marker.GUI)
        marker.pose.orientation.w = 1.
        marker.scale.x = marker.scale.y = marker.scale.z = 1.
        for target in (marker.material.ambient, marker.material.diffuse, marker.material.emissive):
            target.r, target.g, target.b, target.a = (*color, 1.)
        return marker

    path = layer((.04, .06, .12), Marker.LINE_LIST)
    rings = [layer(c, Marker.LINE_LIST) for c in COLORS]
    dots = [layer(c, Marker.TRIANGLE_LIST) for c in COLORS]
    for track in batch.tracks:
        previous = None
        for index, lead in enumerate(LEADS):
            center, ring = position_forecast(track, lead)
            if previous is not None:
                for x, y in (previous, center):
                    path.point.add(x=x, y=y, z=1.01)
            previous = center
            points = center + ring
            for a, b in zip(points, points[1:]):
                for x, y in (a, b):
                    rings[index].point.add(x=x, y=y, z=1.02)
            disk = center + (.068 if index == 0 else .048) * CIRCLE.T[::3]
            for a, b in zip(disk, disk[1:]):
                for x, y in (center, a, b):
                    dots[index].point.add(x=x, y=y, z=1.05 - .01 * index)
    for marker in markers.marker:
        if not marker.point:
            marker.action = Marker.DELETE_MARKER
    return markers


class Overlay(Node):
    def __init__(self):
        super().__init__('kf_gazebo_view')
        self.gz = Transport()
        self.updated = 0.
        self.visible = False
        self.confirmed = False
        self.create_subscription(TrackArray, '/crowd/tracks', self.draw, 1)
        self.create_timer(.5, self.expire)

    def send(self, message):
        ok, result = self.gz.request('/marker_array', geometry(message), Marker_V, Boolean, 150)
        if not ok or not result.data:
            self.get_logger().warn('Waiting for Gazebo MarkerManager', throttle_duration_sec=5.)
            return
        self.visible = bool(message.tracks)
        if self.visible and not self.confirmed:
            self.get_logger().info('Gazebo accepted KF markers for %d tracks' % len(message.tracks))
            self.confirmed = True

    def draw(self, message):
        if message.header.frame_id != 'odom':
            return
        self.updated = time.monotonic()
        if message.tracks or self.visible:
            self.send(message)

    def expire(self):
        if self.visible and time.monotonic() - self.updated > 2.:
            self.send(TrackArray())


if __name__ == '__main__':
    rclpy.init()
    view = Overlay()
    try:
        rclpy.spin(view)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if view.visible:
            view.send(TrackArray())
        view.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
