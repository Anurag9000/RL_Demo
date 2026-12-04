import unittest
from types import SimpleNamespace

import numpy as np

from research.sarl_audit_20261203.flatland_teacher_horizon_study import assign_humans


class TeacherStudyMatchingTest(unittest.TestCase):
    def test_matches_only_detections_from_current_scan(self):
        tracker = SimpleNamespace(
            seen=np.asarray([True, False]),
            state=np.asarray([[1.1, 2.0, .25, 0.], [9., 9., 0., 0.]]),
        )
        matches = assign_humans([(1., 2.)], tracker, human_radius=.3)

        self.assertEqual(len(matches), 1)
        person_index, actor, error, slot = matches[0]
        self.assertEqual(person_index, 0)
        self.assertEqual(slot, 0)
        self.assertAlmostEqual(error, .1)
        self.assertAlmostEqual(actor.radius, .3)

    def test_empty_current_scan_does_not_use_retained_track(self):
        tracker = SimpleNamespace(
            seen=np.asarray([False]),
            state=np.asarray([[1., 2., 0., 0.]]),
        )

        self.assertEqual(assign_humans([(1., 2.)], tracker, human_radius=.3), [])

    def test_rejects_current_detection_outside_localization_gate(self):
        tracker = SimpleNamespace(
            seen=np.asarray([True]),
            state=np.asarray([[2., 2., 0., 0.]]),
        )

        self.assertEqual(assign_humans([(1., 2.)], tracker, human_radius=.3), [])


if __name__ == "__main__":
    unittest.main()
