import unittest

import numpy as np

from waffle_pi.tracking import Tracker


class TrackerCapacity(unittest.TestCase):
    def test_reacquisition_recycles_oldest_unmatched_slots(self):
        tracker = Tracker(5, gate=.2, expiry=1.)
        tracker.update([[0., 0.], [1., 0.], [2., 0.], [3., 0.], [4., 0.]], 1.)
        reused = tracker.update([[10., 0.], [11., 0.], [12., 0.], [13., 0.], [14., 0.]], 1.5)
        self.assertFalse(tracker.overflow)
        self.assertTrue(tracker.seen.all())
        self.assertTrue(reused.all())
        np.testing.assert_allclose(tracker.state[:, 0], [10., 11., 12., 13., 14.])

    def test_matched_tracks_survive_when_other_slots_are_replaced(self):
        tracker = Tracker(3, gate=.2, expiry=1.)
        tracker.update([[0., 0.], [1., 0.], [2., 0.]], 1.)
        reused = tracker.update([[1.05, 0.], [10., 0.], [11., 0.]], 1.5)
        self.assertFalse(tracker.overflow)
        self.assertTrue(tracker.seen.all())
        self.assertTrue(tracker.seen[1])
        self.assertFalse(reused[1])
        self.assertTrue(reused[0] and reused[2])
        np.testing.assert_allclose(tracker.state[1, :2], [1.05, 0.], atol=.03)

    def test_expired_tracks_are_reused_without_overflow(self):
        tracker = Tracker(2, gate=.2, expiry=.5)
        tracker.update([[0., 0.], [1., 0.]], 1.)
        reused = tracker.update([[5., 0.], [6., 0.]], 2.)
        self.assertFalse(tracker.overflow)
        self.assertTrue(reused.all())
        np.testing.assert_allclose(tracker.state[:, 0], [5., 6.])


if __name__ == '__main__':
    unittest.main()
