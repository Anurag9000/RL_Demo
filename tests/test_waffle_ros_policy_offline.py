"""ROS adapter fault-path tests using stubs; these do not exercise ROS transport."""
import importlib
import sys
import types
import unittest
from unittest.mock import patch


def module(name, **values):
    result=types.ModuleType(name)
    for key,value in values.items(): setattr(result,key,value)
    return result


class RosPolicyOfflineTests(unittest.TestCase):
    def test_duplicate_and_stale_observations(self):
        empty=type('Empty',(),{})
        mods={}
        mods['rclpy']=module('rclpy')
        mods['rclpy.node']=module('rclpy.node',Node=type('Node',(),{}))
        mods['rclpy.time']=module('rclpy.time',Time=empty)
        mods['rclpy.duration']=module('rclpy.duration',Duration=empty)
        mods['rclpy.qos']=module('rclpy.qos',qos_profile_sensor_data=object())
        for name,fields in [('geometry_msgs.msg',('PoseArray','PoseStamped','Twist','TwistStamped')),
                            ('nav_msgs.msg',('Odometry',)),('sensor_msgs.msg',('LaserScan',))]:
            mods[name]=module(name,**{field:empty for field in fields})
            mods[name.split('.')[0]]=module(name.split('.')[0])
        mods['tf2_ros']=module('tf2_ros',Buffer=empty,TransformListener=empty)
        with patch.dict(sys.modules,mods):
            sys.modules.pop('waffle_pi.ros2_policy',None)
            adapter=importlib.import_module('waffle_pi.ros2_policy')
            stamp=types.SimpleNamespace(sec=10,nanosec=0)
            header=types.SimpleNamespace(stamp=stamp,frame_id='odom')
            published=[]; cleared=[]
            obj=types.SimpleNamespace(goal=object(),odom=types.SimpleNamespace(header=header),
                detections=types.SimpleNamespace(header=header),odom_at=100.,det_at=100.,last_stamp=10.,
                opts=types.SimpleNamespace(policy_only_cmd_vel=True),policy_only=False,fresh=lambda header:True,
                publish=lambda v,w:published.append((v,w)),clear_history=lambda:cleared.append(True))
            with patch.object(adapter.time,'monotonic',return_value=100.):
                adapter.Shadow.tick(obj)
                self.assertEqual(published,[(0.,0.)])
                obj.opts.policy_only_cmd_vel=False
                adapter.Shadow.tick(obj)
                self.assertEqual(published,[(0.,0.),(0.,0.)])
                obj.opts.policy_only_cmd_vel=True;obj.odom_at=99.
                adapter.Shadow.tick(obj)
                self.assertEqual(published[-1],(0.,0.))
                self.assertEqual(len(cleared),1)
            obj.goal=None
            goal=lambda x:types.SimpleNamespace(header=types.SimpleNamespace(frame_id='odom'),
                pose=types.SimpleNamespace(position=types.SimpleNamespace(x=x,y=2.,z=0.)))
            first=goal(1.)
            obj.last_stamp=10.
            adapter.Shadow.on_goal(obj,first)
            self.assertIs(obj.goal,first)
            self.assertEqual(obj.last_stamp,-float('inf'))
            self.assertEqual(len(cleared),2)
            obj.last_stamp=11.
            repeated=goal(1.)
            adapter.Shadow.on_goal(obj,repeated)
            self.assertIs(obj.goal,repeated)
            self.assertEqual(obj.last_stamp,11.)
            self.assertEqual(len(cleared),2)
            adapter.Shadow.on_goal(obj,goal(1.1))
            self.assertEqual(obj.last_stamp,-float('inf'))
            self.assertEqual(len(cleared),3)
            sys.modules.pop('waffle_pi.ros2_policy',None)

if __name__ == '__main__': unittest.main()
