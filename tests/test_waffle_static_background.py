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

    def test_ros_and_gazebo_filter_same_scan_and_transforms(self):
        import importlib,math,sys,types
        from unittest.mock import patch
        from test_waffle_filtered_detector_offline import module
        E=type('E',(),{})
        class Time:
            @staticmethod
            def from_msg(stamp):return stamp
        class Duration:
            def __init__(self,**kwargs):pass
        mods={'rclpy':module('rclpy'),'rclpy.node':module('rclpy.node',Node=E),
              'rclpy.time':module('rclpy.time',Time=Time),
              'rclpy.duration':module('rclpy.duration',Duration=Duration),
              'rclpy.qos':module('rclpy.qos',QoSProfile=E,DurabilityPolicy=E,ReliabilityPolicy=E,qos_profile_sensor_data=object()),
              'sensor_msgs':module('sensor_msgs'),'sensor_msgs.msg':module('sensor_msgs.msg',LaserScan=E),
              'nav_msgs':module('nav_msgs'),'nav_msgs.msg':module('nav_msgs.msg',OccupancyGrid=E),
              'tf2_ros':module('tf2_ros',Buffer=E,TransformListener=E)}
        static_map=simulated_map(2.5,[[-.8,-.4,-.5,.6]],.05)
        frame=dict(pose=[.3,-.2,.7],min=.12,max=3.5,angle_min=-math.pi,angle_step=2*math.pi/360)
        laser=dict(offset_x=-.064,offset_y=.02,yaw=.13)
        raw=np.random.default_rng(42).uniform(.2,3.49,360).astype(np.float32)
        raw[0]=np.nan;raw[1]=np.inf;raw[2]=-np.inf
        expected=filter_scan(raw,frame,laser,static_map,.1)
        x,y,heading=frame['pose'];c,s=math.cos(heading),math.sin(heading)
        ox=x+c*laser['offset_x']-s*laser['offset_y'];oy=y+s*laser['offset_x']+c*laser['offset_y']
        yaw=heading+laser['yaw']
        transform=types.SimpleNamespace(translation=types.SimpleNamespace(x=ox,y=oy,z=0.),
            rotation=types.SimpleNamespace(x=0.,y=0.,z=math.sin(yaw/2),w=math.cos(yaw/2)))
        msg=types.SimpleNamespace(header=types.SimpleNamespace(frame_id='laser',stamp=object()),
            ranges=raw.tolist(),range_min=frame['min'],range_max=frame['max'],angle_min=frame['angle_min'],
            angle_increment=frame['angle_step'],intensities=[1.]*len(raw))
        published=[];warnings=[]
        grid,distance,origin,rot,resolution=static_map
        node=types.SimpleNamespace(grid=grid,distance=distance,origin=origin,rot=rot,resolution=resolution,
            threshold=.1,map_frame='map',tf=types.SimpleNamespace(lookup_transform=lambda *a,**k:types.SimpleNamespace(transform=transform)),
            pub=types.SimpleNamespace(publish=published.append),get_logger=lambda:types.SimpleNamespace(warning=warnings.append))
        with patch.dict(sys.modules,mods):
            sys.modules.pop('waffle_pi.map_filter',None)
            ros_filter=importlib.import_module('waffle_pi.map_filter')
            ros_filter.Filter.on_scan(node,msg)
            # A bad map update must invalidate the prior map rather than
            # silently leaving a false, unfiltered-looking detection stream.
            q=types.SimpleNamespace(x=0.,y=0.,z=0.,w=1.)
            origin_msg=types.SimpleNamespace(position=types.SimpleNamespace(x=0.,y=0.,z=0.),orientation=q)
            map_msg=types.SimpleNamespace(header=types.SimpleNamespace(frame_id='map'),
                info=types.SimpleNamespace(resolution=.05,width=2,height=2,origin=origin_msg),data=[0,0,0,100])
            ros_filter.Filter.on_map(node,map_msg)
            self.assertIsNotNone(node.grid)
            for problem in ('nan_resolution','bad_size','bad_origin','bad_cell'):
                bad=types.SimpleNamespace(header=map_msg.header,info=types.SimpleNamespace(**vars(map_msg.info)),data=list(map_msg.data))
                if problem=='nan_resolution':bad.info.resolution=float('nan')
                elif problem=='bad_size':bad.data=[0]
                elif problem=='bad_origin':
                    bad.info.origin=types.SimpleNamespace(position=types.SimpleNamespace(x=float('nan'),y=0.,z=0.),orientation=q)
                else:bad.data=[0,0,0,101]
                ros_filter.Filter.on_map(node,bad)
                self.assertIsNone(node.grid)
                self.assertTrue(warnings[-1].startswith('Map unavailable:'))
                ros_filter.Filter.on_map(node,map_msg)
            sys.modules.pop('waffle_pi.map_filter',None)
        self.assertEqual(len(warnings),4)
        self.assertEqual(len(published),1)
        np.testing.assert_array_equal(np.asarray(published[0].ranges),expected)
        self.assertTrue(any(np.isfinite(raw)&np.isposinf(expected)))
        self.assertEqual(msg.intensities,[1.]*len(raw))

    def test_unknown_out_of_map_and_missing_raw_remain_distinct(self):
        grid=np.zeros((2,2),np.int16);grid[0,0]=-1
        distance=np.zeros((2,2));points=np.array([[.2,.2,0.],[5.,5.,0.]])
        np.testing.assert_array_equal(static_mask(points,grid,distance,np.zeros(3),np.eye(3),1.,.1),[False,False])
        static_map=simulated_map(2.5,[],.05)
        with self.assertRaisesRegex(ValueError,'no usable'):
            filter_scan([np.inf,np.nan],dict(pose=[0,0,0],min=.12,max=3.5,angle_min=0.,angle_step=1.),
                        dict(offset_x=0.,offset_y=0.,yaw=0.),static_map,.1)

if __name__=='__main__':unittest.main()
