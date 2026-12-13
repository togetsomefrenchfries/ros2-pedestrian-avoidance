"""Interacting-multiple-model tracks and circle-fit LiDAR centres.

Three motion modes share the state [x, y, vx, vy] in odom. They differ only in
how much the motion may change, so a track's caution grows with the evidence
that it is not moving steadily:

    stationary  velocity held at zero, tiny position drift
    uniform     constant velocity, low white-acceleration noise (belts)
    maneuver    constant velocity, high white-acceleration noise
                (reversals, arcs, stop-and-go)

Each scan runs the standard IMM cycle (Bar-Shalom, Li and Kirubarajan,
Estimation with Applications to Tracking and Navigation, ch. 11.6): mix the
mode estimates by the Markov switching probabilities, predict and correct
each mode with its own Kalman filter, re-weight the modes by measurement
likelihood, and publish the moment-matched combination. The published
`process_noise` is the probability-weighted white-acceleration density, which
the DWB critic uses to grow the forecast covariance with lead time.

The LiDAR sees only the near side of a cylinder, so the mean of its returns
lies about 0.4 r in front of the true centre. `circle_center` fits a circle of
the pedestrian prior radius to the visible arc instead.
"""
import numpy as np

from .tracking import SWEEP_HISTORY_S, Track

MODES = ('stationary', 'uniform', 'maneuver')
# White-acceleration spectral density per mode, m²/s³. Stationary keeps a
# small value so an object that starts walking is not forecast as fixed.
MODE_PROCESS_NOISE = np.array([0.002, 0.01, 0.30])
STATIONARY_POSITION_DRIFT = 0.02**2  # m²/s
# Mode switching rates per second; row = from, column = to.
SWITCH_RATE = np.array([[0.0, 0.10, 0.30],
                        [0.10, 0.0, 0.30],
                        [0.30, 0.30, 0.0]])
INITIAL_MODE_PROBABILITY = np.array([0.4, 0.3, 0.3])
MEASUREMENT_VARIANCE = 0.03**2
PEDESTRIAN_RADIUS_M = 0.19
MIN_PROBABILITY = 1e-4


def circle_center(points, sensor, radius=PEDESTRIAN_RADIUS_M, iterations=8):
    """Centre of a circle of at least `radius` through a visible arc.

    Gauss-Newton on sum (|p - c| - r)^2 from a start behind the centroid,
    as seen from the sensor. The result is kept behind the centroid and no
    more than r from it, so a flat or noisy cluster cannot run away.
    Returns (centre, radius used).
    """
    points = np.asarray(points, dtype=float)
    centroid = points.mean(axis=0)
    chord = float(np.linalg.norm(np.ptp(points, axis=0)))
    r = max(radius, chord / 2)
    away = centroid - np.asarray(sensor, dtype=float)
    norm = np.linalg.norm(away)
    if norm < 1e-6 or len(points) < 3:
        return centroid, r
    away /= norm
    center = centroid + 0.4 * r * away
    for _ in range(iterations):
        offsets = center - points
        distances = np.maximum(np.linalg.norm(offsets, axis=1), 1e-6)
        jacobian = offsets / distances[:, None]
        residual = distances - r
        step, *_ = np.linalg.lstsq(jacobian, -residual, rcond=None)
        center = center + step
        if np.linalg.norm(step) < 1e-4:
            break
    shift = center - centroid
    behind = float(shift @ away)
    if not np.isfinite(behind) or behind < 0. or np.linalg.norm(shift) > r:
        return centroid + 0.4 * r * away, r
    return center, r


def transition_probabilities(dt):
    """Row-stochastic mode transition matrix for an interval of dt seconds."""
    matrix = np.clip(SWITCH_RATE * max(dt, 0.), 0., 0.45)
    np.fill_diagonal(matrix, 0.)
    np.fill_diagonal(matrix, 1. - matrix.sum(axis=1))
    return matrix


def mode_model(mode, dt):
    """Transition matrix and process covariance of one mode over dt."""
    eye = np.eye(2)
    if mode == 0:
        matrix = np.zeros((4, 4))
        matrix[:2, :2] = eye
        noise = np.zeros((4, 4))
        noise[:2, :2] = eye * STATIONARY_POSITION_DRIFT * dt
        noise[2:, 2:] = eye * 1e-4
        return matrix, noise
    matrix = np.eye(4)
    matrix[0, 2] = matrix[1, 3] = dt
    q = MODE_PROCESS_NOISE[mode]
    noise = q * np.block([[dt**3 / 3 * eye, dt**2 / 2 * eye], [dt**2 / 2 * eye, dt * eye]])
    return matrix, noise


def combine(weights, states, covariances):
    mean = weights @ states
    covariance = np.zeros((4, 4))
    for weight, state, cov in zip(weights, states, covariances):
        spread = state - mean
        covariance += weight * (cov + np.outer(spread, spread))
    return mean, covariance


class ImmTrack(Track):
    """A Track whose prediction and correction run a three-mode IMM."""

    def __init__(self, state, last_seen, radius, identifier):
        super().__init__(np.asarray(state, dtype=float), last_seen, radius, identifier)
        self.mode_probability = INITIAL_MODE_PROBABILITY.copy()
        self.mode_states = np.repeat(self.state[None, :], 3, axis=0)
        self.mode_covariances = np.repeat(self.covariance[None, :, :], 3, axis=0)
        self.mode_states[0, 2:] = 0.
        self.mode_covariances[0, 2:, 2:] = np.eye(2) * 1e-4

    @property
    def process_noise(self):
        return float(self.mode_probability @ MODE_PROCESS_NOISE)

    def predict(self, dt):
        if dt <= 0.:
            return
        switch = transition_probabilities(dt)
        predicted = self.mode_probability @ switch
        predicted = np.maximum(predicted, MIN_PROBABILITY)
        mixing = switch * self.mode_probability[:, None] / predicted[None, :]
        states, covariances = [], []
        for mode in range(3):
            weights = mixing[:, mode]
            mean, cov = combine(weights / weights.sum(), self.mode_states, self.mode_covariances)
            matrix, noise = mode_model(mode, dt)
            states.append(matrix @ mean)
            covariances.append(matrix @ cov @ matrix.T + noise)
        self.mode_states = np.array(states)
        self.mode_covariances = np.array(covariances)
        self.mode_probability = predicted / predicted.sum()
        self.state, self.covariance = combine(self.mode_probability, self.mode_states,
                                              self.mode_covariances)

    def forecast(self, dt):
        """Moment-matched forecast without further mode switching."""
        if dt <= 0.:
            return self.state.copy(), self.covariance.copy()
        states, covariances = [], []
        for mode in range(3):
            matrix, noise = mode_model(mode, dt)
            states.append(matrix @ self.mode_states[mode])
            covariances.append(matrix @ self.mode_covariances[mode] @ matrix.T + noise)
        return combine(self.mode_probability, np.array(states), np.array(covariances))

    def correct(self, position, radius, stamp):
        noise = np.eye(2) * MEASUREMENT_VARIANCE
        likelihoods = np.empty(3)
        for mode in range(3):
            cov = self.mode_covariances[mode]
            innovation_cov = cov[:2, :2] + noise
            innovation = position - self.mode_states[mode, :2]
            gain = np.linalg.solve(innovation_cov, cov[:2, :]).T
            self.mode_states[mode] = self.mode_states[mode] + gain @ innovation
            residual = np.eye(4)
            residual[:, :2] -= gain
            self.mode_covariances[mode] = residual @ cov @ residual.T + gain @ noise @ gain.T
            if mode == 0:
                self.mode_states[0, 2:] = 0.
            d2 = innovation @ np.linalg.solve(innovation_cov, innovation)
            likelihoods[mode] = np.exp(-0.5 * d2) / (2 * np.pi * np.sqrt(np.linalg.det(innovation_cov)))
        weights = self.mode_probability * likelihoods
        total = weights.sum()
        if total > 0. and np.isfinite(total):
            self.mode_probability = np.maximum(weights / total, MIN_PROBABILITY)
            self.mode_probability /= self.mode_probability.sum()
        self.state, self.covariance = combine(self.mode_probability, self.mode_states,
                                              self.mode_covariances)
        self.last_seen = stamp
        self.observations.append((stamp, position.copy()))
        while stamp - self.observations[0][0] > SWEEP_HISTORY_S:
            self.observations.popleft()
        self.radius = 0.7 * self.radius + 0.3 * radius
        self.hits += 1
        self.update_motion_label()

