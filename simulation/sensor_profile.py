"""Sensor error profiles for the Burger.

``ideal`` is the stock TurtleBot3 Gazebo model: the IMU orientation is the
Gazebo pose and the DiffDrive odometry uses the exact wheel geometry.

``realistic`` models a consumer MEMS IMU (MPU-9250 class, as on the OpenCR
board) behind a firmware that calibrates the gyro once at rest and then
integrates it, plus a wheel odometry calibration error. The values are
order-of-magnitude datasheet figures, not a fit to a particular robot.
"""
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory

DEG = math.pi / 180


@dataclass(frozen=True)
class ImuErrors:
    rate_hz: float = 200.
    # Noise density 0.01 deg/s/sqrt(Hz) over a 100 Hz band.
    white_std: float = .1 * DEG              # rad/s per sample
    # Turn-on bias, removed by the stationary calibration.
    turn_on_bias_std: float = .5 * DEG       # rad/s
    # Bias drift after calibration: first-order Gauss-Markov process.
    bias_drift_std: float = .03 * DEG        # rad/s
    bias_drift_tau: float = 300.             # s
    bias_grid: float = .1                    # s, bias sample spacing
    # Uncalibrated sensitivity error of the z gyro.
    scale_error: float = .01
    # Firmware averages the z gyro over this window while the robot is still.
    calibration_window: tuple = (1., 6.)     # sim s


@dataclass(frozen=True)
class WheelErrors:
    # The firmware assumes these values. The physical model keeps 0.033 m
    # wheels 0.160 m apart: odometry overestimates distance by about 0.9 %
    # and rotation by about 1.9 %, and the robot under-executes commands.
    wheel_radius: float = .0333
    wheel_separation: float = .157


PROFILES = ('ideal', 'realistic')


def stock_model():
    return (Path(get_package_share_directory('turtlebot3_gazebo'))
            / 'models' / 'turtlebot3_burger' / 'model.sdf')


def describe(profile, seed):
    if profile == 'ideal':
        return {'profile': 'ideal'}
    return {'profile': profile, 'seed': seed,
            'imu': {k: list(v) if isinstance(v, tuple) else v
                    for k, v in asdict(ImuErrors()).items()},
            'wheel_odometry': asdict(WheelErrors()),
            'nominal_wheel': {'wheel_radius': .033, 'wheel_separation': .160},
            'lidar': 'stock model (gaussian 0.01 m)'}


def write_robot_model(target, profile):
    """Write the Burger SDF for a profile and return its path."""
    tree = ET.parse(stock_model())
    if profile == 'realistic':
        wheel = WheelErrors()
        plugin = next(p for p in tree.iter('plugin')
                      if p.get('name') == 'gz::sim::systems::DiffDrive')
        plugin.find('wheel_radius').text = f'{wheel.wheel_radius:.4f}'
        plugin.find('wheel_separation').text = f'{wheel.wheel_separation:.4f}'
    elif profile != 'ideal':
        raise ValueError(f'unknown sensor profile {profile}')
    tree.write(target, encoding='unicode', xml_declaration=True)
    return Path(target)
