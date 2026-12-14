"""Sensor-derived crossing stages for the straight +x reference route."""
from dataclasses import dataclass, field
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
SPEED_REWARD = 0.08
ACCELERATION = 0.45
MAX_TRANSIT_S = 6.0
STEP_S = 0.1
UNCERTAINTY_STOP_S = 0.8  # Match the near-term horizon in PredictiveCritic.
STOP_FORECAST_S = 2.0  # Same horizon as the local controller.
PREFERRED_GAP_M = 0.30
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
    dwb_speed_cap_mps: float | None = None


def sweep_for(track, stamp, route_y):
    x, y, vx, vy = track.state
    history = np.array([point for _, point in track.observations]).reshape(-1, 2)
    transverse = abs(vy) >= 0.08 and abs(vy) >= 1.3 * abs(vx)
    transverse_history = (len(history) >= 3 and np.ptp(history[:, 1]) >= 0.18
                          and np.ptp(history[:, 1]) >= 1.3 * np.ptp(history[:, 0]))
    if not (track.moving or track.has_moved or transverse_history):
        return None
    if abs(y - route_y) > 2.3:
        return None
    observed_across = history[abs(history[:, 1] - route_y) <= 0.50, 0]
    # At a reversal keep the track eligible, without extrapolating into the past.
    intercept = x
    if transverse and (route_y - y) * vy > 0.:
        intercept += np.clip((route_y - y) * vx / vy, -0.25, 0.25)
    centers = np.r_[observed_across, intercept]
    footprint = ROBOT_RADIUS + track.radius + STAGING_BUFFER
    uncertainty = ONE_SIDED_Z * math.sqrt(max(0., track.covariance[0, 0]))
    return Sweep(track.identifier, float(min(centers) - footprint - uncertainty),
                 float(max(centers) + footprint + uncertainty),
                 stamp - track.last_seen <= FRESH_MEASUREMENT_S)


@dataclass
class RolloutRisk:
    """Worst discounted clearance cost along one candidate trajectory."""
    cost: float = 0.
    transit_s: float = 0.
    blocked_by: str = ''
    forecasts: dict = field(default_factory=dict, repr=False)

    def reward(self, cap, speed, reserved):
        """Only feasible actions compete. Any completed crossing outranks waiting."""
        delay = self.transit_s / MAX_TRANSIT_S if cap else 1.
        change = abs(cap - speed) / max(CROSSING_SPEEDS)
        switching = reserved is not None and cap != reserved
        penalty = self.cost + 0.012 * delay + 0.006 * change + 0.002 * switching
        # Prefer faster feasible passes when the clearance risks are similar.
        progress = SPEED_REWARD * cap / max(CROSSING_SPEEDS)
        return float(cap > 0.) + progress - penalty / (1. + penalty)


def blocking_track(point, tracks, lead, *, velocity, risk=None):
    """Check physical clearance at every step and score longer-term uncertainty."""
    for track in tracks:
        if risk is None:
            state, covariance = track.forecast(lead)
        else:
            key = (track.identifier, lead)
            if key not in risk.forecasts:
                risk.forecasts[key] = track.forecast(lead)
            state, covariance = risk.forecasts[key]
        offset = np.asarray(point) - state[:2]
        distance = np.linalg.norm(offset)
        protected = ROBOT_RADIUS + track.radius + STAGING_BUFFER
        gap = distance - protected
        if gap <= 0.:
            if risk is not None:
                risk.blocked_by = 'footprint' if gap <= -STAGING_BUFFER else 'fixed buffer'
            return track
        direction = offset / distance
        variance = direction @ covariance[:2, :2] @ direction
        clearance = gap - ONE_SIDED_Z * math.sqrt(max(0., variance))
        if lead <= UNCERTAINTY_STOP_S + 1e-9 and clearance < 0.:
            if risk is not None:
                risk.blocked_by = f'covariance (gap {gap:.3f} m, margin {gap-clearance:.3f} m)'
            return track
        # Relative +x motion at this sample, including actual deceleration.
        # A fully passed track adds no cost while its longitudinal gap is growing.
        if offset[0] > protected and velocity > state[2]:
            continue
        if risk is not None:
            shortfall = max(0., PREFERRED_GAP_M - clearance)
            risk.cost = max(risk.cost, float(shortfall**2 / (1. + lead)))
    return None


def check_stop(x, velocity, route_y, tracks, *, risk=None):
    """Evaluate braking and waiting as an independent action."""
    stop_time = velocity / ACCELERATION
    for step in range(1, round(STOP_FORECAST_S / STEP_S) + 1):
        elapsed = step * STEP_S
        braking_time = min(elapsed, stop_time)
        position = x + velocity * braking_time - ACCELERATION * braking_time**2 / 2
        blocker = blocking_track((position, route_y), tracks, elapsed,
                                 velocity=max(0., velocity - ACCELERATION * elapsed), risk=risk)
        if blocker is not None:
            return f'stop overlaps track {blocker.identifier} at +{elapsed:.1f}s'
    return None


def check_crossing(robot_x, speed, exit_x, brake_limit, route_y, tracks, speed_cap, *, risk=None):
    """Forecast through the active sweep and check the option to brake beyond it."""
    x, velocity = robot_x, max(0., speed)
    braking = False
    for step in range(1, round(MAX_TRANSIT_S / STEP_S) + 1):
        stop_x = x + velocity**2 / (2 * ACCELERATION)
        if stop_x > brake_limit + 1e-9:
            return 'insufficient braking room beyond sweep'
        # In a narrow gap the car can coast across the exit while braking.
        # Keep the full-speed crossing if there is room for it.
        next_velocity = float(velocity + np.clip(speed_cap - velocity,
                                                 -ACCELERATION * STEP_S,
                                                 ACCELERATION * STEP_S))
        next_x = x + (velocity + next_velocity) * STEP_S / 2
        next_stop = next_x + next_velocity**2 / (2 * ACCELERATION)
        braking = braking or x >= exit_x or (stop_x >= exit_x and next_stop > brake_limit)
        if braking:
            duration = min(STEP_S, velocity / ACCELERATION)
            next_velocity = max(0., velocity - ACCELERATION * duration)
            next_x = x + (velocity + next_velocity) * duration / 2
        elif next_stop > brake_limit:
            return 'insufficient braking room beyond sweep'
        x, velocity = next_x, next_velocity
        lead = step * STEP_S
        blocker = blocking_track((x, route_y), tracks, lead, velocity=velocity, risk=risk)
        if blocker is not None:
            return f'predicted footprint overlap with track {blocker.identifier} at +{lead:.1f}s'
        if x >= exit_x - 1e-9 and velocity <= 1e-6:
            if risk is not None:
                risk.transit_s = lead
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
        self.wait_limit = None

    def select(self, sweep):
        self.active = sweep.identifier if sweep else None
        self.active_sweep = sweep
        self.following_sweep = None
        self.crossing_speed = None
        self.entered_sweep = False
        self.wait_limit = None
        self.label, self.confidence = ('', None) if sweep else (PASSED, None)

    def update_label(self, active, robot_x):
        sigma = math.sqrt(max(0., active.covariance[0, 0]))
        probabilities = relation_probabilities(active.state[0] - robot_x, sigma,
                                               ROBOT_RADIUS + active.radius)
        order = ('', IN_FRONT, IN_LINE, PASSED)
        for possible in order[order.index(self.label) + 1:]:
            if probabilities[possible] >= CONFIDENCE:
                self.label, self.confidence = possible, probabilities[possible]
                break

    def update(self, robot_x, robot_y, speed, stamp, tracks, goal_x, dwb_holding=False):
        tracked = {track.identifier: track for track in tracks}
        movers, sweeps = [], []
        for track in tracks:
            sweep = sweep_for(track, stamp, self.route_y)
            if sweep or track.moving or track.has_moved or track.identifier == self.active:
                movers.append(track)
            # A new ID behind the robot can still collide, but its expanded
            # sweep must not take over as the next forward crossing.
            if (sweep and track.identifier not in self.cleared
                    and track.state[0] + ROBOT_RADIUS + track.radius > robot_x
                    and sweep.far > robot_x and sweep.near <= robot_x + LOOKAHEAD_M):
                sweeps.append(sweep)
        sweeps.sort(key=lambda s: s.near)
        previous = (self.label, self.active)
        previous_track = tracked.get(self.previous_id)
        trailing = dict(previous_id=self.previous_id)
        if previous_track is not None:
            trailing.update(previous_dx_m=float(previous_track.state[0] - robot_x),
                            previous_dy_m=float(previous_track.state[1] - robot_y))
        if self.active is None and not sweeps:
            return Stage(label=self.label, **trailing)
        nearest = next((s for s in sweeps if s.fresh), None)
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
            self.select(nearest)
        active = tracked.get(self.active)
        observed = active is not None and stamp - active.last_seen <= FRESH_MEASUREMENT_S
        if not observed and self.label != PASSED:
            # Reacquire a lost lane only when a fresh sweep is close to the old one.
            old_center = (self.active_sweep.near + self.active_sweep.far) / 2
            replacement = next((s for s in sweeps if s.fresh and s.identifier != self.active
                                and abs((s.near + s.far) / 2 - old_center) <= 0.24
                                and (active is None or abs(tracked[s.identifier].state[1]
                                                          - active.state[1]) <= 0.55)), None)
            if replacement is not None:
                self.select(replacement)
                active, observed = tracked[self.active], True
        if observed:
            updated_sweep = sweep_for(active, stamp, self.route_y)
            if updated_sweep is not None and self.label != PASSED:
                self.active_sweep = updated_sweep
            self.update_label(active, robot_x)

        # Hand off before scoring. The next track can already be alongside us.
        beyond_exit = robot_x >= self.active_sweep.far
        # A track lost alongside us cannot report PASSED. Once odometry
        # clears its saved far edge, release the ID and score the next mover.
        lost_behind = not observed and self.label == IN_LINE and beyond_exit
        if lost_behind or (self.label == PASSED and (beyond_exit or not observed)):
            self.previous_id = self.active
            self.cleared.add(self.active)
            trailing = dict(previous_id=self.previous_id)
            if active is not None:
                trailing.update(previous_dx_m=float(active.state[0] - robot_x),
                                previous_dy_m=float(active.state[1] - robot_y))
            sweeps = [s for s in sweeps if s.identifier != self.previous_id]
            self.select(next((s for s in sweeps if s.fresh), None))
            if self.active is None:
                return Stage(PASSED, reason='sweep clear; looking for next landmark', **trailing)
            active, observed = tracked[self.active], True
            self.update_label(active, robot_x)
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
        # Only the active crossing must fit the horizon. Other observed movers
        # are checked at their predicted positions, including during braking.
        brake_limit = min(upper, goal_x) if next_sweep and not next_sweep.fresh else goal_x
        next_limit = brake_limit if brake_limit > max(edge, stopping_x) else None
        checks = []
        reserved_speed = self.crossing_speed
        self.entered_sweep = self.entered_sweep or (entered and reserved_speed is not None)
        self.crossing_speed = None
        stop = RolloutRisk()
        unsafe_stop = check_stop(robot_x, max(0., speed), robot_y, movers, risk=stop)
        best_reward = -math.inf if unsafe_stop else stop.reward(0., speed, reserved_speed)
        checks.append(f'0.00: {unsafe_stop} [{stop.blocked_by}]' if unsafe_stop
                      else f'0.00: clear reward={best_reward:.6f}')
        for cap in CROSSING_SPEEDS:
            # All actions use the same forecasts for this scan only.
            risk = RolloutRisk(forecasts=stop.forecasts)
            if active is None or (not observed and not entered):
                outcome = 'active sweep observation stale'
            else:
                outcome = check_crossing(robot_x, speed, edge, brake_limit,
                                         self.route_y, movers, cap, risk=risk)
            if outcome != 'clear':
                detail = f' [{risk.blocked_by}]' if risk.blocked_by else ''
                checks.append(f'{cap:.2f}: {outcome}{detail}')
                continue
            reward = risk.reward(cap, speed, reserved_speed)
            checks.append(f'{cap:.2f}: clear reward={reward:.6f}')
            if reward > best_reward:
                best_reward = reward
                self.crossing_speed = cap

        transitioned = previous != (self.label, self.active) and bool(self.label)
        if self.crossing_speed is not None:
            self.wait_limit = None
            aligned = self.label in (IN_LINE, PASSED)
            limit = next_limit if aligned else None
            reason = 'clearing passed sweep' if self.label == PASSED else 'crossing window open'
            if aligned and next_limit is None:
                reason = 'clearing sweep under live collision checks'
        elif self.entered_sweep and unsafe_stop is None:
            limit = robot_x + braking_distance
            reason = 'crossing window closed; brake and wait after stop forecast'
        elif self.entered_sweep:
            # DWB still evaluates fresh, short trajectories from inside the sweep.
            # With no safe stop, keep the current speed in DWB's search instead
            # of forcing a return to cruise. No crossing is certified here.
            limit = next_limit if self.label in (IN_LINE, PASSED) else None
            reason = 'crossing window closed; no clear exit forecast'
            if observed and self.label == IN_LINE and speed > CRUISE_SPEED:
                trailing['dwb_speed_cap_mps'] = min(float(speed), max(CROSSING_SPEEDS))
                reason = 'no clear exit or stop; current speed eligible for DWB checks'
        else:
            # A noisy boundary can move past a waiting robot. It does not mean
            # we committed to a crossing or that creeping ahead is safe.
            approach = self.active_sweep.near - APPROACH_TOLERANCE_M
            if self.wait_limit is not None:
                approach = min(approach, self.wait_limit)
            if stopping_x >= approach:
                self.wait_limit = approach
            limit = max(robot_x, approach)
            reason = ('crossing window closed; holding before entry' if entered
                      else 'wait before sweep')
        if dwb_holding and self.crossing_speed is not None:
            reason = 'DWB holding; crossing forecast rechecked'
        return Stage(self.label, self.confidence, self.active,
                     next_sweep.identifier if next_sweep is not None else None,
                     gap, limit, reason, transitioned, self.crossing_speed, ' | '.join(checks),
                     **trailing)
