import unittest
import numpy as np
from waffle_pi.ideal_forecast_replay import delayed_history

class IdealReplayTests(unittest.TestCase):
    def test_interpolation_uses_only_past_truth(self):
        times=np.arange(9)*.25
        human=np.stack((times,2*times),axis=-1)[:,None,:]
        history,stamp=delayed_history(human,times,6,.125)
        self.assertAlmostEqual(stamp,1.375)
        np.testing.assert_allclose(history[0,:,0],[.375,.625,.875,1.125,1.375])
        modified=human.copy();modified[7:]=9999.
        again,_=delayed_history(modified,times,6,.125)
        np.testing.assert_allclose(history,again)
        with self.assertRaisesRegex(ValueError,'Insufficient causal history'):
            delayed_history(human,times,4,.125)

if __name__=='__main__':unittest.main()
