import unittest

import numpy as np
from crowd_dwb.msg import Track as TrackMsg, TrackArray
from gz.msgs10.marker_pb2 import Marker

from dynamic_avoidance.tracking import Track
from simulation.kf_view import LEADS, geometry, position_forecast


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.track = Track(np.array([2., -1., .1, .25]), 0., .1, 1)
        self.track.covariance[:2, :2] = [[.02, .01], [.01, .04]]
        self.msg = TrackMsg(x=2., y=-1., vx=.1, vy=.25,
                            covariance=self.track.covariance.ravel().tolist())

    def test_centers_and_90_percent_contours_match_tracker(self):
        self.assertEqual(LEADS, (0., 1., 2.))
        for lead in LEADS:
            state, cov = self.track.forecast(lead)
            center, offsets = position_forecast(self.msg, lead)
            np.testing.assert_allclose(center, state[:2])
            distances = (offsets * np.linalg.solve(cov[:2, :2], offsets.T).T).sum(axis=1)
            np.testing.assert_allclose(distances, -2 * np.log(.1))

    def test_imm_noise_only_expands_future_contours(self):
        _, now = position_forecast(self.msg, 0.)
        _, future = position_forecast(self.msg, 2.)
        self.msg.process_noise = .30
        np.testing.assert_allclose(position_forecast(self.msg, 0.)[1], now)
        self.assertGreater(np.linalg.norm(position_forecast(self.msg, 2.)[1]),
                           np.linalg.norm(future))

    def test_empty_frame_clears_only_our_markers(self):
        shown = geometry(TrackArray(tracks=[self.msg])).marker
        cleared = geometry(TrackArray()).marker
        self.assertEqual(len(shown), 7)
        self.assertTrue(all(m.action == Marker.ADD_MODIFY and m.point for m in shown))
        self.assertTrue(all(m.action == Marker.DELETE_MARKER for m in cleared))
        self.assertEqual([(m.ns, m.id) for m in shown], [(m.ns, m.id) for m in cleared])
