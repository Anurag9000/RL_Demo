"""Stubbed ROS tests; no ROS transport, detector model, or hardware is exercised."""
import importlib
import math
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np


def module(name, **values):
    m=types.ModuleType(name)
    for k,v in values.items(): setattr(m,k,v)
    return m

class Pose:
    def __init__(self):
        self.position=types.SimpleNamespace(x=0.,y=0.)
        self.orientation=types.SimpleNamespace(w=0.)
class PoseArray:
    def __init__(self): self.header=None;self.poses=[]
class Engine:
    def __init__(self): self.resets=0;self.calls=0
    def reset(self): self.resets+=1
    def detect(self,ranges,rmin,rmax):
        self.calls+=1
        if not np.isfinite(ranges).any(): raise ValueError('No valid scan')
        return np.array([[1.,2.]])

class FilteredDetectorTests(unittest.TestCase):
    def test_filtered_clear_scene_and_invalid_raw_scan(self):
        E=type('E',(),{})
        mods={'rclpy':module('rclpy'), 'rclpy.node':module('rclpy.node',Node=E),
              'rclpy.qos':module('rclpy.qos',qos_profile_sensor_data=object(),QoSProfile=E,DurabilityPolicy=E,ReliabilityPolicy=E),
              'rclpy.time':module('rclpy.time',Time=E), 'rclpy.duration':module('rclpy.duration',Duration=E),
              'geometry_msgs':module('geometry_msgs'), 'geometry_msgs.msg':module('geometry_msgs.msg',Pose=Pose,PoseArray=PoseArray),
              'sensor_msgs':module('sensor_msgs'), 'sensor_msgs.msg':module('sensor_msgs.msg',LaserScan=E),
              'nav_msgs':module('nav_msgs'),'nav_msgs.msg':module('nav_msgs.msg',OccupancyGrid=E),
              'tf2_ros':module('tf2_ros',Buffer=E,TransformListener=E)}
        with patch.dict(sys.modules,mods):
            for name in ('waffle_pi.ros2_detector','waffle_pi.map_filter'):sys.modules.pop(name,None)
            detector=importlib.import_module('waffle_pi.ros2_detector')
            filtering=importlib.import_module('waffle_pi.map_filter')
            from waffle_pi.scan_geometry import ScanGeometry
            step=math.pi/180
            stamp=types.SimpleNamespace(sec=10,nanosec=0)
            msg=types.SimpleNamespace(header=types.SimpleNamespace(stamp=stamp,frame_id='laser'),
                ranges=[float('inf')]*360,range_min=.12,range_max=3.5,angle_min=0.,angle_max=359*step,angle_increment=step)
            engine=Engine();published=[];warnings=[]
            obj=types.SimpleNamespace(args=types.SimpleNamespace(max_age=.5,memory_gap=.75,model='DR-SPAAM',deadline=10.,map_filtered_input=True),
                profile=None,last_stamp=None,detector=engine,geometry=ScanGeometry.from_metadata(360,0.,359*step,step),
                get_clock=lambda:types.SimpleNamespace(now=lambda:types.SimpleNamespace(nanoseconds=10_000_000_000)),
                pub=types.SimpleNamespace(publish=published.append),get_logger=lambda:types.SimpleNamespace(warning=warnings.append))
            detector.DetectorNode.on_scan(obj,msg)
            self.assertEqual(len(published),1);self.assertEqual(published[0].poses,[])
            self.assertEqual(engine.resets,1);self.assertEqual(engine.calls,0)
            obj.args.map_filtered_input=False;obj.last_stamp=None
            detector.DetectorNode.on_scan(obj,msg)
            self.assertEqual(len(published),1);self.assertEqual(engine.calls,1)
            self.assertEqual(engine.resets,2)
            obj.args.map_filtered_input=True;obj.last_stamp=None;msg.ranges=[float('nan')]*360
            detector.DetectorNode.on_scan(obj,msg)
            self.assertEqual(len(published),1);self.assertEqual(engine.calls,2)
            self.assertEqual(engine.resets,3)
            # A completed but late inference is not an accepted detection;
            # discard its temporal state without publishing a false result.
            obj.last_stamp=None;msg.ranges=[1.]*360
            with patch.object(detector.time,'monotonic',side_effect=[100.,111.]):
                detector.DetectorNode.on_scan(obj,msg)
            self.assertEqual(len(published),1);self.assertEqual(engine.calls,3)
            self.assertEqual(engine.resets,4)
            # A later valid frame may then start cleanly.
            obj.last_stamp=None
            detector.DetectorNode.on_scan(obj,msg)
            self.assertEqual(len(published),2);self.assertEqual(engine.calls,4)
            # If resetting the neural state itself fails, force recreation.
            obj.last_stamp=None
            with patch.object(engine,'reset',side_effect=RuntimeError('reset broke')):
                with patch.object(detector.time,'monotonic',side_effect=[100.,111.]):
                    detector.DetectorNode.on_scan(obj,msg)
            self.assertIsNone(obj.detector);self.assertIsNone(obj.geometry)
            self.assertEqual(len(published),2)
            msg.ranges=[float('nan')]*360
            filter_obj=types.SimpleNamespace(grid=np.zeros((1,1)),get_logger=lambda:types.SimpleNamespace(warning=warnings.append))
            filtering.Filter.on_scan(filter_obj,msg)
            self.assertTrue(any('Raw scan has no usable returns' in w for w in warnings))
            for name in ('waffle_pi.ros2_detector','waffle_pi.map_filter'):sys.modules.pop(name,None)

if __name__ == '__main__':unittest.main()
