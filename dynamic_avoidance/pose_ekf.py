"""Planar wheel/IMU EKF. State [x, y, yaw] in the known start frame."""
import math

import numpy as np

from .wheel_travel import wheel_increment


def wrap(angle):
    return math.remainder(angle, 2 * math.pi)


def motion(state, ds, turn):
    """Mid-heading motion model and Jacobians w.r.t. state and wheel input."""
    x, y, theta = state
    c, s = math.cos(theta + .5 * turn), math.sin(theta + .5 * turn)
    dx, dy = ds * c, ds * s
    predicted = np.array([x + dx, y + dy, wrap(theta + turn)])
    gx = np.array([[1., 0., -dy], [0., 1., dx], [0., 0., 1.]])
    gu = np.array([[c, -.5 * dy], [s, .5 * dx], [0., 1.]])
    return predicted, gx, gu


class PoseEKF:
    # Tuning assumptions, not fitted Gazebo ground truth. Yaw in radians.
    default_yaw_std = math.radians(.1)

    def __init__(self):
        self.state = np.zeros(3)
        self.covariance = np.zeros((3, 3))
        self.previous = None

    def predict(self, ds, turn, dt):
        self.state, gx, gu = motion(self.state, ds, turn)
        # Independent increment uncertainties grow with travel and rotation.
        # The time terms allow slow drift even at rest.
        q = np.diag([(.02 * ds)**2 + .0005**2 * dt,
                     (.25 * turn)**2 + (.01 * ds)**2 + .003**2 * dt])
        self.covariance = gx @ self.covariance @ gx.T + gu @ q @ gu.T

    def correct(self, heading, variance):
        # h(x) = theta, H = [0, 0, 1]. Use Joseph form for numerical stability.
        p = self.covariance
        gain = p[:, 2] / (p[2, 2] + variance)
        self.state += gain * wrap(heading - self.state[2])
        self.state[2] = wrap(self.state[2])
        residual = np.eye(3)
        residual[:, 2] -= gain
        p = residual @ p @ residual.T + variance * np.outer(gain, gain)
        self.covariance = .5 * (p + p.T)

    def update(self, stamp_ns, wheel, heading, yaw_variance=0.):
        """One synchronized sample. A zero IMU covariance means unknown."""
        if not math.isfinite(yaw_variance) or yaw_variance <= 0:
            yaw_variance = self.default_yaw_std**2
        if self.previous is None:
            self.state[2] = wrap(heading)
            self.covariance[2, 2] = yaw_variance
        else:
            previous_ns, previous_wheel = self.previous
            if stamp_ns <= previous_ns:
                raise ValueError('Wheel timestamps must increase')
            ds, turn = wheel_increment(previous_wheel, wheel)
            self.predict(ds, turn, (stamp_ns - previous_ns) * 1e-9)
            self.correct(heading, yaw_variance)
        self.previous = (stamp_ns, tuple(wheel))
        return tuple(self.state)

    def write_covariance(self, target):
        """Populate ROS 6x6 [x,y,z,roll,pitch,yaw] covariance, row-major."""
        for i, row in enumerate((0, 1, 5)):
            for j, col in enumerate((0, 1, 5)):
                target[6 * row + col] = float(self.covariance[i, j])


# Assumed consumer MEMS gyro specification. The estimators below know these
# datasheet-level values, not the simulated error realisation.
GYRO_WHITE_STD = math.radians(.1)       # rad/s per 200 Hz sample
GYRO_SAMPLE_DT = .005                   # s
GYRO_BIAS_STD = math.radians(.03)       # rad/s, Gauss-Markov drift
GYRO_BIAS_TAU = 300.                    # s
GYRO_SCALE_STD = .01                    # relative


class GrowingYawEKF(PoseEKF):
    """PoseEKF whose IMU yaw variance grows like a drifting gyro integral.

    R = sigma0^2 + (bias drift * elapsed)^2 + (scale error * total |turn|)^2.
    The IMU yaw is still treated as an absolute measurement each step.
    """

    def __init__(self):
        super().__init__()
        self.first_ns = None
        self.previous_heading = None
        self.turned = 0.

    def yaw_variance(self, stamp_ns):
        elapsed = (stamp_ns - self.first_ns) * 1e-9
        return (self.default_yaw_std**2 + (GYRO_BIAS_STD * elapsed)**2
                + (GYRO_SCALE_STD * self.turned)**2)

    def update(self, stamp_ns, wheel, heading, yaw_variance=0.):
        if self.first_ns is None:
            self.first_ns = stamp_ns
        if self.previous_heading is not None:
            self.turned += abs(wrap(heading - self.previous_heading))
        self.previous_heading = heading
        return super().update(stamp_ns, wheel, heading, self.yaw_variance(stamp_ns))


def gyro_motion(state, ds, gyro_turn, dt):
    """State [x, y, theta, bias, scale]. True turn = gyro_turn (1 - scale) - bias dt."""
    x, y, theta, bias, scale = state
    turn = gyro_turn * (1 - scale) - bias * dt
    mid = theta + .5 * turn
    c, s = math.cos(mid), math.sin(mid)
    predicted = np.array([x + ds * c, y + ds * s, wrap(theta + turn), bias, scale])
    gx = np.eye(5)
    gx[0, 2], gx[1, 2] = -ds * s, ds * c
    gx[0, 3], gx[1, 3] = .5 * ds * s * dt, -.5 * ds * c * dt
    gx[0, 4], gx[1, 4] = .5 * ds * s * gyro_turn, -.5 * ds * c * gyro_turn
    gx[2, 3], gx[2, 4] = -dt, -gyro_turn
    # Inputs: wheel distance and gyro angle increment.
    gu = np.array([[c, -.5 * ds * s * (1 - scale)],
                   [s, .5 * ds * c * (1 - scale)],
                   [0., 1 - scale], [0., 0.], [0., 0.]])
    return predicted, gx, gu


class GyroBiasEKF:
    """Heading from gyro increments with bias and scale states.

    The IMU yaw is used only through its increments, i.e. as the integrated
    gyro it is, so heading uncertainty grows with the unknown bias and scale
    error instead of being reset by each sample. Wheel rotation is not used:
    it slips. Without an absolute observation the bias and scale stay at their
    prior means, and the filter's job is an honest covariance.
    """

    def __init__(self):
        self.state = np.zeros(5)
        self.covariance = np.diag([0., 0., PoseEKF.default_yaw_std**2,
                                   (GYRO_BIAS_STD * .3)**2, GYRO_SCALE_STD**2])
        self.previous = None

    def update(self, stamp_ns, wheel, heading, yaw_variance=0.):
        if self.previous is None:
            self.state[2] = wrap(heading)
        else:
            previous_ns, previous_wheel, previous_heading = self.previous
            if stamp_ns <= previous_ns:
                raise ValueError('Wheel timestamps must increase')
            dt = (stamp_ns - previous_ns) * 1e-9
            ds, _ = wheel_increment(previous_wheel, wheel)
            gyro_turn = wrap(heading - previous_heading)
            self.state, gx, gu = gyro_motion(self.state, ds, gyro_turn, dt)
            q = np.diag([(.02 * ds)**2 + .0005**2 * dt,
                         GYRO_WHITE_STD**2 * GYRO_SAMPLE_DT * dt])
            p = gx @ self.covariance @ gx.T + gu @ q @ gu.T
            p[3, 3] += 2 * GYRO_BIAS_STD**2 / GYRO_BIAS_TAU * dt
            self.covariance = .5 * (p + p.T)
        self.previous = (stamp_ns, tuple(wheel), heading)
        return tuple(self.state[:3])

    write_covariance = PoseEKF.write_covariance


MODELS = {'fixed': PoseEKF, 'growing': GrowingYawEKF, 'gyro': GyroBiasEKF}
