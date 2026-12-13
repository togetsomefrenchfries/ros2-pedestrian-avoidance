"""Scan segmentation and constant-velocity Kalman tracks in odom."""
from collections import deque
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment

TENTATIVE_TRACK_LIFETIME = 0.55
MOVING_TRACK_LIFETIME = 2.0
FIXED_BREAKPOINT_M = 0.15
MIN_BREAKPOINT_M = 0.06
RANGE_NOISE_ALLOWANCE_M = 0.03
BREAKPOINT_ANGLE_RAD = np.deg2rad(45.)
MOTION_CONFIDENCE_Z = 1.281551566
MOTION_SPEED_MIN_MPS = 0.10
MOTION_CONFIRM_SCANS = 2
MOTION_CLEAR_SCANS = 4
MOTION_DIRECTION_AGREEMENT = 0.75
SWEEP_HISTORY_S = 3.0


def breakpoint_limit(first_range, second_range, increment, adaptive):
    if not adaptive:
        return FIXED_BREAKPOINT_M
    # DATMO's Adaptive Breakpoint Detector uses beam spacing and the nearer
    # return. Bound the result for the Burger's scan and this arena.
    angle = min(abs(increment), BREAKPOINT_ANGLE_RAD / 2)
    scale = np.sin(angle) / np.sin(BREAKPOINT_ANGLE_RAD - angle)
    return np.clip(np.minimum(first_range, second_range) * scale + RANGE_NOISE_ALLOWANCE_M,
                   MIN_BREAKPOINT_M, FIXED_BREAKPOINT_M)


def segment_scan(ranges, start, increment, minimum, maximum, origin, yaw, *, adaptive=True):
    ranges = np.asarray(ranges)
    indices = np.flatnonzero(np.isfinite(ranges) & (ranges >= minimum) & (ranges <= maximum))
    if not indices.size:
        return []
    bearings = start + increment * indices + yaw
    points = origin + ranges[indices, None] * np.column_stack((np.cos(bearings), np.sin(bearings)))
    valid_ranges = ranges[indices]
    limits = breakpoint_limit(valid_ranges[:-1], valid_ranges[1:], increment, adaptive)
    gaps = (np.diff(indices) != 1) | (np.linalg.norm(np.diff(points, axis=0), axis=1) > limits)
    groups = list(np.split(points, np.flatnonzero(gaps) + 1))
    if (len(groups) > 1 and indices[0] == 0 and indices[-1] == len(ranges) - 1
            and abs(increment) * len(ranges) > 6.2
            and np.linalg.norm(points[0] - points[-1]) <= breakpoint_limit(
                valid_ranges[0], valid_ranges[-1], increment, adaptive)):
        groups[0] = np.concatenate((groups[-1], groups[0]))
        groups.pop()
    return groups


def on_arena_wall(points):
    """A whole cluster must fit one inner wall of the known crowd arena."""
    return any(np.all(np.abs(points[:, axis] - face) <= .10)
               for axis, face in ((0, -1.86), (0, 16.86), (1, -3.68), (1, 3.68)))


def transition(dt):
    return np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])


def process_covariance(dt):
    # Continuous white acceleration with spectral density 0.10 m²/s³.
    eye = np.eye(2)
    return 0.10 * np.block([[dt**3 / 3 * eye, dt**2 / 2 * eye],
                            [dt**2 / 2 * eye, dt * eye]])


@dataclass
class Track:
    state: np.ndarray
    last_seen: float
    radius: float
    identifier: int
    covariance: np.ndarray = field(default_factory=lambda: np.diag([0.02, 0.02, 0.4, 0.4]))
    hits: int = 1
    moving: bool = False
    has_moved: bool = False
    motion_hits: int = 0
    quiet_hits: int = 0
    motion_direction: np.ndarray | None = None
    observations: deque = field(default_factory=deque)

    def include_in_prediction(self, retain_stopped):
        """Keep confirmed movers eligible through stops, until normal track expiry."""
        return self.moving or (retain_stopped and self.has_moved)

    def forecast(self, dt):
        matrix = transition(dt)
        return matrix @ self.state, matrix @ self.covariance @ matrix.T + process_covariance(dt)

    def correct(self, position, radius, stamp):
        noise = np.eye(2) * 0.04**2
        gain = np.linalg.solve(self.covariance[:2, :2] + noise, self.covariance[:2, :]).T
        self.state += gain @ (position - self.state[:2])
        residual = np.eye(4)
        residual[:, :2] -= gain
        self.covariance = residual @ self.covariance @ residual.T + gain @ noise @ gain.T
        self.last_seen = stamp
        self.observations.append((stamp, position.copy()))
        while stamp - self.observations[0][0] > SWEEP_HISTORY_S:
            self.observations.popleft()
        self.radius = 0.7 * self.radius + 0.3 * radius
        self.hits += 1
        self.update_motion_label()

    def update_motion_label(self):
        velocity = self.state[2:]
        speed = np.linalg.norm(velocity)
        direction = velocity / speed if speed > 0. else np.zeros(2)
        variance = direction @ self.covariance[2:, 2:] @ direction
        lower_bound = speed - MOTION_CONFIDENCE_Z * np.sqrt(max(0., variance))
        if self.hits >= 3 and lower_bound > MOTION_SPEED_MIN_MPS:
            if self.motion_direction is None or direction @ self.motion_direction < MOTION_DIRECTION_AGREEMENT:
                self.motion_hits = 1
            else:
                self.motion_hits += 1
            self.motion_direction = direction
            self.quiet_hits = 0
            if self.motion_hits >= MOTION_CONFIRM_SCANS:
                self.moving = True
                self.has_moved = True
        else:
            self.motion_hits = 0
            self.motion_direction = None
            self.quiet_hits += 1
            if self.quiet_hits >= MOTION_CLEAR_SCANS:
                self.moving = False


class Tracker:
    def __init__(self):
        self.tracks = []
        self.stamp = None
        self.next_identifier = 1

    def update(self, groups, stamp):
        if self.stamp is not None and stamp <= self.stamp:
            return None
        dt = 0 if self.stamp is None else stamp - self.stamp
        self.stamp = stamp
        self.tracks = [track for track in self.tracks
                       if stamp - track.last_seen <= (MOVING_TRACK_LIFETIME if track.moving
                                                      else TENTATIVE_TRACK_LIFETIME)]
        for track in self.tracks:
            track.state, track.covariance = track.forecast(dt)
        measurements = []
        for index, points in enumerate(groups):
            diameter = np.linalg.norm(np.ptp(points, axis=0))
            if len(points) >= 3 and 0.05 < diameter < 0.74:
                measurements.append((index, points.mean(axis=0), max(0.16, diameter / 2)))
        associations = {}
        used = set()
        if self.tracks and measurements:
            distances = np.linalg.norm(
                np.array([track.state[:2] for track in self.tracks])[:, None, :]
                - np.array([item[1] for item in measurements])[None, :, :], axis=2)
            # A new track lacks a velocity estimate. Allow the displacement of
            # a 2 m/s obstacle between scans, with room for centroid variation.
            gates = np.array([
                max(0.32, 2.0 * min(stamp - track.last_seen, 0.22) + 0.08)
                if track.hits < 3 else min(0.48, 0.32 + 0.20 * max(0., stamp - track.last_seen - 0.22))
                for track in self.tracks
            ])
            admissible = distances < gates[:, None]
            rows, columns = linear_sum_assignment(np.where(admissible, distances, 1e3))
            for row, col in zip(rows, columns):
                if not admissible[row, col]:
                    continue
                group, position, radius = measurements[col]
                track = self.tracks[row]
                track.correct(position, radius, stamp)
                associations[group] = track
                used.add(col)
        for col, (group, position, radius) in enumerate(measurements):
            if col not in used:
                track = Track(np.r_[position, 0., 0.], stamp, radius, self.next_identifier)
                self.next_identifier += 1
                self.tracks.append(track)
                associations[group] = track
        return associations
