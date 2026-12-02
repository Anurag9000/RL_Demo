"""Map filtering is perception preprocessing, never human truth or a command rule."""
import unittest
import numpy as np
from waffle_pi.static_background import simulated_map,filter_scan,static_mask


class StaticBackgroundTests(unittest.TestCase):
    def test_scan_removes_mapped_wall_and_rectangle_but_preserves_other_returns(self):
        static_map=simulated_map(2.5,[[-.6,-.2,-.4,.2]],.05)
        frame=dict(pose=[0.,0.,0.],min=.12,max=3.5,angle_min=0.,angle_step=np.pi/2)
        laser=dict(offset_x=0.,offset_y=0.,yaw=0.)
        raw=np.array([2.5,1.,.5,np.nan],dtype=np.float32)
        filtered=filter_scan(raw,frame,laser,static_map,.1)
        self.assertTrue(np.isposinf(filtered[0]))
        self.assertEqual(filtered[1],1.)
        self.assertTrue(np.isposinf(filtered[2]))
        self.assertTrue(np.isnan(filtered[3]))
        self.assertEqual(raw[0],2.5)  # raw scan is retained for other consumers

    def test_transform_uses_odom_pose_and_laser_extrinsics(self):
        static_map=simulated_map(2.5,[],.05)
        frame=dict(pose=[0.,0.,np.pi/2],min=.12,max=3.5,angle_min=0.,angle_step=1.)
        laser=dict(offset_x=.1,offset_y=0.,yaw=0.)
        result=filter_scan(np.array([2.4],dtype=np.float32),frame,laser,static_map,.1)
        self.assertTrue(np.isposinf(result[0]))
        frame['pose'][2]=0.
        frame['pose'][0]=-1.
        self.assertAlmostEqual(float(filter_scan(np.array([2.4]),frame,laser,static_map,.1)[0]),2.4,places=5)

    def test_unknown_out_of_map_and_missing_raw_remain_distinct(self):
        grid=np.zeros((2,2),np.int16);grid[0,0]=-1
        distance=np.zeros((2,2));points=np.array([[.2,.2,0.],[5.,5.,0.]])
        np.testing.assert_array_equal(static_mask(points,grid,distance,np.zeros(3),np.eye(3),1.,.1),[False,False])
        static_map=simulated_map(2.5,[],.05)
        with self.assertRaisesRegex(ValueError,'no usable'):
            filter_scan([np.inf,np.nan],dict(pose=[0,0,0],min=.12,max=3.5,angle_min=0.,angle_step=1.),
                        dict(offset_x=0.,offset_y=0.,yaw=0.),static_map,.1)

if __name__=='__main__':unittest.main()
