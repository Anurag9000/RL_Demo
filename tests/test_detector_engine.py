import unittest

import numpy as np
import torch

from waffle_pi.detector_engine import DetectorEngine


class _Geometry:
    def preprocess(self, ranges, range_min, range_max):
        return np.asarray(ranges)

    def detections_to_ros(self, points):
        return np.asarray(points)


class _Detector:
    def __call__(self, _scan):
        # Last candidate is outside the configured range. Of the remaining
        # detections, confidence ranking should retain x=2 and x=3.
        return (np.asarray([[1., 0.], [2., 0.], [3., 0.], [6., 0.]], np.float32),
                np.asarray([.70, .95, .80, .99], np.float32), None)


class DetectorCardinality(unittest.TestCase):
    def engine(self):
        engine = DetectorEngine.__new__(DetectorEngine)
        engine.device = torch.device('cpu')
        engine.model = 'DR-SPAAM'
        engine.confidence = .5
        engine.max_range = 5.
        engine.geometry = _Geometry()
        engine.detector = _Detector()
        return engine

    def test_capacity_keeps_highest_confidence_in_range_detections(self):
        engine = self.engine()
        found = engine.detect([1.], .1, 10., max_detections=2)
        np.testing.assert_allclose(found, [[2., 0.], [3., 0.]])
        self.assertEqual(engine.last_raw_candidates, 4)
        self.assertEqual(engine.last_kept_candidates, 4)
        self.assertEqual(engine.last_range_candidates, 3)
        self.assertEqual(engine.last_capacity_dropped, 1)

    def test_unbounded_call_preserves_compatibility(self):
        engine = self.engine()
        found = engine.detect([1.], .1, 10.)
        np.testing.assert_allclose(found, [[1., 0.], [2., 0.], [3., 0.]])
        self.assertEqual(engine.last_capacity_dropped, 0)

    def test_invalid_capacity_rejected(self):
        with self.assertRaises(ValueError):
            self.engine().detect([1.], .1, 10., max_detections=0)


if __name__ == '__main__':
    unittest.main()
