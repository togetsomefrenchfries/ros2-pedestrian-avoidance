"""Sensor-derived crossing stages for the straight +x reference route."""
from dataclasses import dataclass
import math

import numpy as np

CONFIDENCE = 0.90
ONE_SIDED_Z = 1.281551566
ROBOT_RADIUS = 0.17
STAGING_BUFFER = 0.06
FRESH_MEASUREMENT_S = 0.60
LOOKAHEAD_M = 2.7
CRUISE_SPEED = 0.22
CROSSING_SPEEDS = (CRUISE_SPEED, 0.30, 0.38, 0.45)
STOPPED_SPEED = 0.025
ACCELERATION = 0.45
MAX_TRANSIT_S = 6.0
STEP_S = 0.1
BRAKING_HOLD_S = 1.0
APPROACH_TOLERANCE_M = 0.06
SWEEP_SELECTION_MARGIN_M = 0.15

IN_FRONT = 'IN FRONT'
IN_LINE = 'IN LINE'
PASSED = 'PASSED'


def relation_probabilities(dx, sigma, half_width):
    """Posterior mass before, within, and beyond the footprint crossing band."""
    sigma = max(sigma, 1e-6)
    before = 0.5 * math.erfc((half_width - dx) / (math.sqrt(2.) * sigma))
    after = 0.5 * math.erfc((half_width + dx) / (math.sqrt(2.) * sigma))
    return {IN_FRONT: before, IN_LINE: max(0., 1. - before - after), PASSED: after}


@dataclass(frozen=True)
class Sweep:
    identifier: int
    near: float
    far: float
    fresh: bool


@dataclass(frozen=True)
class Stage:
    label: str = ''
    confidence: float | None = None
    active_id: int | None = None
    next_id: int | None = None
    gap_m: float | None = None
    limit_x: float | None = None
    reason: str = 'open'
    transition: bool = False
    crossing_speed_mps: float | None = None
    speed_checks: str = ''
    previous_id: int | None = None
    previous_dx_m: float | None = None
    previous_dy_m: float | None = None


def sweep_for(track, stamp, route_y):
    x, y, vx, vy = track.state
    history = np.array([point for _, point in track.observations]).reshape(-1, 2)
    transverse = abs(vy) >= 0.08 and abs(vy) >= 1.3 * abs(vx)
    transverse_history = (len(history) >= 3 and np.ptp(history[:, 1]) >= 0.18
                          and np.ptp(history[:, 1]) >= 1.3 * np.ptp(history[:, 0]))
    if not (track.moving or track.has_moved or transverse_history):
        return None
    if not (transverse or transverse_history) or abs(y - route_y) > 2.3:
        return None
    observed_across = history[abs(history[:, 1] - route_y) <= 0.50, 0]
    intercept = x + np.clip((route_y - y) * vx / vy, -0.25, 0.25) if transverse else x
    centers = np.r_[observed_across, intercept]
    footprint = ROBOT_RADIUS + track.radius + STAGING_BUFFER
    uncertainty = ONE_SIDED_Z * math.sqrt(max(0., track.covariance[0, 0]))
    return Sweep(track.identifier, float(min(centers) - footprint - uncertainty),
                 float(max(centers) + footprint + uncertainty),
                 stamp - track.last_seen <= FRESH_MEASUREMENT_S)


def blocking_track(point, tracks, lead):
    """Find a track whose 90% directional bound overlaps the robot."""
    for track in tracks:
        state, covariance = track.forecast(lead)
        offset = np.asarray(point) - state[:2]
        distance = np.linalg.norm(offset)
        if distance <= ROBOT_RADIUS + track.radius + STAGING_BUFFER:
            return track
        direction = offset / distance
        variance = direction @ covariance[:2, :2] @ direction
        if distance - ONE_SIDED_Z * math.sqrt(max(0., variance)) < (
                ROBOT_RADIUS + track.radius + STAGING_BUFFER):
            return track
    return None


def check_braking_hold(x, velocity, route_y, tracks, lead):
    """Check where a straight braking fallback would stop and wait."""
    stop_time = velocity / ACCELERATION
    for step in range(1, math.ceil((stop_time + BRAKING_HOLD_S) / STEP_S) + 1):
        elapsed = step * STEP_S
        braking_time = min(elapsed, stop_time)
        position = x + velocity * braking_time - ACCELERATION * braking_time**2 / 2
        blocker = blocking_track((position, route_y), tracks, lead + elapsed)
        if blocker is not None:
            return f'braking fallback overlaps track {blocker.identifier} at +{lead + elapsed:.1f}s'
    return None


def check_crossing(robot_x, speed, exit_x, brake_limit, route_y, tracks, speed_cap,
                   *, entry_x=None):
    """Forecast through the active sweep and check the option to brake beyond it."""
    x, velocity = robot_x, max(0., speed)
    cleared = False
    halfway_x = None if entry_x is None else max(robot_x, (entry_x + exit_x) / 2)
    for step in range(1, round(MAX_TRANSIT_S / STEP_S) + 1):
        target = 0. if cleared else speed_cap
        next_velocity = float(velocity + np.clip(target - velocity,
                                                  -ACCELERATION * STEP_S,
                                                  ACCELERATION * STEP_S))
        x += (velocity + next_velocity) * STEP_S / 2
        velocity = next_velocity
        if x > brake_limit:
            return 'insufficient braking room beyond sweep'
        lead = step * STEP_S
        blocker = blocking_track((x, route_y), tracks, lead)
        if blocker is not None:
            return f'predicted footprint overlap with track {blocker.identifier} at +{lead:.1f}s'
        if halfway_x is not None and x >= halfway_x:
            unsafe_hold = check_braking_hold(x, velocity, route_y, tracks, lead)
            if unsafe_hold is not None:
                return unsafe_hold
            halfway_x = None
        cleared = cleared or x >= exit_x
        if cleared and velocity <= 1e-6:
            return 'clear'
    return 'cannot clear sweep and brake in forecast horizon'


class CrossingStages:
    def __init__(self, route_y=0.):
        self.route_y = route_y
        self.active = None
        self.active_sweep = None
        self.following_sweep = None
        self.cleared = set()
        self.label = ''
        self.confidence = None
        self.previous_id = None
        self.crossing_speed = None
        self.entered_sweep = False

    def update(self, robot_x, robot_y, speed, stamp, tracks, goal_x, dwb_holding=False):
        tracked = {track.identifier: track for track in tracks}
        movers = [t for t in tracks if t.moving or t.has_moved or t.identifier == self.active]
        sweeps = [s for t in tracks if (s := sweep_for(t, stamp, self.route_y)) is not None]
        sweeps = sorted((s for s in sweeps if s.identifier not in self.cleared
                         and s.far >= robot_x - 0.10 and s.near <= robot_x + LOOKAHEAD_M),
                        key=lambda s: s.near)
        previous = (self.label, self.active)
        previous_track = tracked.get(self.previous_id)
        trailing = dict(previous_id=self.previous_id)
        if previous_track is not None:
            trailing.update(previous_dx_m=float(previous_track.state[0] - robot_x),
                            previous_dy_m=float(previous_track.state[1] - robot_y))
        if self.active is None and not sweeps:
            return Stage(label=self.label, **trailing)
        nearest = next((s for s in sweeps if s.fresh and s.far > robot_x), None)
        if self.active is None and nearest is None:
            return Stage(label=self.label, **trailing)
        # A farther sweep can be detected first. Retarget during approach
        # while there is still room to brake for the newly detected sweep.
        braking_distance = max(0., speed)**2 / (2 * ACCELERATION)
        closer_approach = (self.active is not None and nearest is not None
                           and nearest.identifier != self.active
                           and (self.crossing_speed is None
                                or robot_x + braking_distance + APPROACH_TOLERANCE_M < nearest.near)
                           and self.label in ('', IN_FRONT)
                           and robot_x < self.active_sweep.near
                           and nearest.near < self.active_sweep.near - SWEEP_SELECTION_MARGIN_M)
        if self.active is None or closer_approach:
            self.active = nearest.identifier
            self.active_sweep = nearest
            self.following_sweep = None
            self.crossing_speed = None
            self.entered_sweep = False
            self.label, self.confidence = '', None
        if all(t.identifier != self.active for t in movers) and self.active in tracked:
            movers.append(tracked[self.active])
        active = tracked.get(self.active)
        observed = active is not None and stamp - active.last_seen <= FRESH_MEASUREMENT_S
        if not observed and self.label != PASSED and self.crossing_speed is None:
            # Reacquire a lost lane only when a fresh sweep is close to the old one.
            old_center = (self.active_sweep.near + self.active_sweep.far) / 2
            replacement = next((s for s in sweeps if s.fresh and s.identifier != self.active
                                and abs((s.near + s.far) / 2 - old_center) <= 0.24
                                and (active is None or abs(tracked[s.identifier].state[1]
                                                          - active.state[1]) <= 0.55)), None)
            if replacement is not None:
                self.active, self.active_sweep = replacement.identifier, replacement
                active, observed = tracked[self.active], True
                self.label, self.confidence = '', None
                self.following_sweep = None
                self.entered_sweep = False
                movers.append(active)
        if observed:
            updated_sweep = sweep_for(active, stamp, self.route_y)
            if updated_sweep is not None and self.label != PASSED:
                self.active_sweep = updated_sweep
            sigma = math.sqrt(max(0., active.covariance[0, 0]))
            probabilities = relation_probabilities(active.state[0] - robot_x, sigma,
                                                   ROBOT_RADIUS + active.radius)
            order = ('', IN_FRONT, IN_LINE, PASSED)
            # Moving through an uncertain band gives no new declaration.
            for possible in (IN_FRONT, IN_LINE, PASSED):
                if (order.index(possible) > order.index(self.label)
                        and probabilities[possible] >= CONFIDENCE):
                    self.label, self.confidence = possible, probabilities[possible]
                    break
        next_sweep = next((s for s in sweeps if s.identifier != self.active
                           and s.near >= self.active_sweep.near + 0.15), None)
        if next_sweep is not None:
            self.following_sweep = next_sweep
        elif self.following_sweep is not None:
            saved = self.following_sweep
            next_sweep = Sweep(saved.identifier, saved.near, saved.far, False)
        edge = self.active_sweep.far
        upper = next_sweep.near if next_sweep is not None else goal_x
        gap = upper - edge
        entered = robot_x >= self.active_sweep.near or self.label in (IN_LINE, PASSED)
        stopping_x = robot_x + braking_distance + max(0., speed) * STEP_S
        next_limit = upper if upper > max(edge, stopping_x) else None
        # Once inside a sweep, assess an exit from the current pose. An
        # overlapping or already-reached next boundary cannot be a stop line.
        rollout_limit = goal_x if entered and next_limit is None else upper
        checks = []
        at_boundary = robot_x >= self.active_sweep.near - braking_distance - APPROACH_TOLERANCE_M
        reserved_speed = self.crossing_speed
        self.entered_sweep = self.entered_sweep or (entered and reserved_speed is not None)
        self.crossing_speed = None
        if self.label != PASSED or robot_x < edge:
            if active is None or (not observed and not entered):
                checks.append('active sweep observation stale')
            elif gap <= 0. and not entered:
                checks.append('overlapping sweep boundaries')
            elif reserved_speed is None and at_boundary and abs(speed) > STOPPED_SPEED and not entered:
                checks.append('braking before speed selection')
            else:
                speeds = CROSSING_SPEEDS if entered or at_boundary else (CRUISE_SPEED,)
                if reserved_speed is not None:
                    speeds = (reserved_speed,) + tuple(cap for cap in speeds if cap != reserved_speed)
                for speed_cap in speeds:
                    outcome = check_crossing(
                        robot_x, speed, edge, rollout_limit, self.route_y, movers, speed_cap,
                        entry_x=None if self.entered_sweep else self.active_sweep.near)
                    checks.append(f'{speed_cap:.2f}: {outcome}')
                    if outcome == 'clear':
                        self.crossing_speed = speed_cap
                        break

        transitioned = previous != (self.label, self.active) and bool(self.label)
        if self.label == PASSED and not transitioned and robot_x >= edge:
            if blocking_track((robot_x, robot_y), movers, 0.) is None:
                if next_sweep is None:
                    self.previous_id = self.active
                    self.cleared.add(self.active)
                    self.active, self.active_sweep = None, None
                    self.crossing_speed = None
                    self.entered_sweep = False
                    return Stage(PASSED, reason='sweep clear; looking for next landmark',
                                 previous_id=self.previous_id)
                if next_sweep.fresh:
                    following = tracked[next_sweep.identifier]
                    sigma = math.sqrt(max(0., following.covariance[0, 0]))
                    confidence = relation_probabilities(
                        following.state[0] - robot_x, sigma, ROBOT_RADIUS + following.radius)[IN_FRONT]
                    if confidence >= CONFIDENCE:
                        self.previous_id = self.active
                        self.cleared.add(self.active)
                        self.active, self.active_sweep = following.identifier, next_sweep
                        self.following_sweep = None
                        self.crossing_speed = None
                        self.entered_sweep = False
                        self.label, self.confidence = IN_FRONT, confidence
                        return Stage(IN_FRONT, confidence, self.active, gap_m=gap,
                                     limit_x=max(robot_x, upper), reason='next landmark', transition=True,
                                     previous_id=self.previous_id,
                                     previous_dx_m=float(active.state[0] - robot_x) if active else None,
                                     previous_dy_m=float(active.state[1] - robot_y) if active else None)

        if self.crossing_speed is not None or (self.label == PASSED and robot_x >= edge):
            aligned = self.label in (IN_LINE, PASSED)
            limit = next_limit if aligned else None
            reason = 'clearing passed sweep' if self.label == PASSED else 'crossing window open'
            if aligned and next_limit is None:
                reason = 'clearing sweep under live collision checks'
        elif self.entered_sweep:
            # DWB still evaluates fresh, short trajectories from inside the sweep.
            # Do not force a stop in the sweep by restoring the approach boundary.
            limit = next_limit if self.label in (IN_LINE, PASSED) else None
            reason = 'crossing window closed; no clear exit forecast'
        else:
            limit = max(robot_x, self.active_sweep.near)
            reason = ('crossing window closed; holding before entry' if entered
                      else 'wait before sweep')
        if dwb_holding and self.crossing_speed is not None:
            reason = 'DWB holding; crossing forecast rechecked'
        return Stage(self.label, self.confidence, self.active,
                     next_sweep.identifier if next_sweep is not None else None,
                     gap, limit, reason, transitioned, self.crossing_speed, ' | '.join(checks),
                     **trailing)
