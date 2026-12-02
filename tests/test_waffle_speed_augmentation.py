"""Training-only speed augmentation must not alter the evaluation cases."""
import unittest
from scripts.augment_pedestrian_speed import augment


class SpeedAugmentationTests(unittest.TestCase):
    def test_only_adds_training_scenes_with_scaled_speeds(self):
        profile={'schema':'waffle_fidelity_v1','status':'illustrative','scene':{'scenarios':[
            {'id':'tr','split':'train','humans':[{'speed':1.,'radius':.3},{'speed':.5,'radius':.4}]},
            {'id':'va','split':'validation','humans':[{'speed':1.1}]},
            {'id':'te','split':'test','humans':[{'speed':1.3}]}]}}
        result=augment(profile,'sourcehash',.2)
        rows=result['scene']['scenarios']
        self.assertEqual(rows[:3],profile['scene']['scenarios'])
        self.assertEqual(len(profile['scene']['scenarios']),3)
        self.assertEqual(rows[3]['split'],'train')
        self.assertEqual([h['speed'] for h in rows[3]['humans']],[.2,.1])
        self.assertEqual([h['radius'] for h in rows[3]['humans']],[.3,.4])
        self.assertEqual(result['speed_augmentation']['source_profile_sha256'],'sourcehash')
        with self.assertRaises(ValueError):augment(result,'hash',.2)
        for scale in (0,1,float('nan'),-1,True):
            with self.assertRaises(ValueError):augment(profile,'hash',scale)
        with self.assertRaises(ValueError):augment({**profile,'status':'measured'},'hash',.2)


if __name__=='__main__':unittest.main()
