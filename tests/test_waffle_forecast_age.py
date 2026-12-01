import unittest
import numpy as np
from waffle_pi.forecast_age import compare_time_alignment

class ForecastAgeTests(unittest.TestCase):
    def test_alignment_and_linear_extrapolation_are_diagnostic(self):
        # Human travels .1m per timestep. The detection is one tick old.
        data=dict(observation_samples=np.asarray([[1.,.75,1.,0.,0.,1.]]),
            observed_positions=np.asarray([[[-.1,0.]]]),observed_visible=np.asarray([[True]]),
            gst_forecasts=np.asarray([[[[0.,0.],[.1,0.],[.2,0.],[.3,0.],[.4,0.]]]]),
            gst_forecast_valid=np.asarray([[True]]))
        truth=np.asarray([[[i*.1,0.]] for i in range(6)])
        result=compare_time_alignment(data,truth,.25)
        self.assertEqual(result['matched_forecasts'],1)
        self.assertAlmostEqual(result['raw_ade_sum_m'],.1)
        self.assertAlmostEqual(result['aligned_ade_sum_m'],0.)
        self.assertAlmostEqual(result['aligned_fde_sum_m'],0.)
        self.assertEqual(result['forecast_points_extrapolated'],1)
        data['observation_samples'][0,3]=1.
        self.assertEqual(compare_time_alignment(data,truth,.25)['matched_forecasts'],0)

if __name__=='__main__':unittest.main()
