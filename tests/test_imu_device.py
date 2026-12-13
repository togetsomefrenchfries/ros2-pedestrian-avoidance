import math
import unittest

import numpy as np

from simulation.imu_device import ImuDevice
from simulation.sensor_profile import ImuErrors


class ImuDeviceTests(unittest.TestCase):
    def test_bias_depends_on_time_not_call_order(self):
        a, b = ImuDevice(3), ImuDevice(3)
        late = a.bias(50.)
        for t in np.arange(0., 50.01, .005):
            b.bias(t)
        self.assertEqual(late, b.bias(50.))
        self.assertNotEqual(ImuDevice(4).bias(50.), late)

    def test_calibration_removes_turn_on_bias(self):
        device = ImuDevice(1)
        for t in np.arange(0., 6.5, .005):
            device.firmware(t, device.measure(t, 0.))
        self.assertIsNotNone(device.offset)
        self.assertLess(abs(device.offset - device.bias(3.5)), math.radians(.01))
        self.assertGreater(abs(device.turn_on), math.radians(.01))
        # Half a second of integration after calibration: well under 0.01 deg.
        self.assertLess(abs(device.yaw), math.radians(.01))

    def test_scale_error_in_integrated_turn(self):
        errors = ImuErrors(white_std=0., turn_on_bias_std=0., bias_drift_std=0.)
        device = ImuDevice(0, errors)
        dt, w = .005, .5
        for t in np.arange(0., 6.5, dt):
            device.firmware(t, device.measure(t, 0.))
        t0 = t
        for t in np.arange(t0 + dt, t0 + math.pi / w + dt / 2, dt):
            device.firmware(t, device.measure(t, w))
        self.assertAlmostEqual(abs(device.yaw), abs(math.remainder(math.pi * 1.01, 2 * math.pi)),
                               delta=w * dt)


if __name__ == '__main__':
    unittest.main()
