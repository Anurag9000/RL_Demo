"""Synthetic same-input ROS/Gazebo observation parity; no ROS transport or hardware."""
import importlib
import math
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from gazebo_sim.vector_env import PerWorld
from rl.vec_env.vec_pretext_normalize import VecPretextNormalize
from waffle_pi.tracking import Tracker, TrajectoryHistory


def module(name, **values):
    m=types.ModuleType(name)
    for k,v in values.items(): setattr(m,k,v)
    return m

class Predictor:
    def forward(self,history,mask):
        # Deterministic synthetic forecast with the same shape as GST.
        valid=mask[:,:, -2:].bool().all(dim=2)
        time=torch.arange(1,6,device=history.device).view(1,1,5,1)
        future=history[:,:, -1:]+time*torch.tensor([.04,-.02],device=history.device)
        return future,valid

class Actor:
    def __init__(self):self.observations=[]
    def act(self,obs,hidden,masks,deterministic=False):
        self.observations.append({k:v.clone() for k,v in obs.items()})
        return None,torch.tensor([[1.,.3]]),None,hidden

class RosGazeboParity(unittest.TestCase):
    def test_same_tracks_with_synthetic_forecasts(self):
        self.compare_observations(Predictor())

    def test_same_tracks_with_released_gst_checkpoint(self):
        from pathlib import Path
        from crowd_nav.configs.config import Config
        from waffle_pi.checkpoints import load_gst_args
        from gst_updated.scripts.wrapper.crowd_nav_interface_parallel import CrowdNavPredInterfaceMultiEnv
        path=Path(Config.pred.model_dir)
        if not (path/'checkpoint'/'args.pickle').is_file():
            self.skipTest('Released GST checkpoint is not installed')
        args=load_gst_args(path/'checkpoint'/'args.pickle')
        if not (path/'checkpoint'/f'epoch_{args.num_epochs}.pt').is_file():
            self.skipTest('Released GST weights are not installed')
        self.compare_observations(CrowdNavPredInterfaceMultiEnv(str(path),torch.device('cpu'),args,1,adjacent_mask=True))

    def compare_observations(self,predictor):
        E=type('E',(),{})
        mods={'rclpy':module('rclpy'),'rclpy.node':module('rclpy.node',Node=E),
              'rclpy.time':module('rclpy.time',Time=E),'rclpy.duration':module('rclpy.duration',Duration=E),
              'rclpy.qos':module('rclpy.qos',qos_profile_sensor_data=object()),
              'geometry_msgs':module('geometry_msgs'),
              'geometry_msgs.msg':module('geometry_msgs.msg',PoseArray=E,PoseStamped=E,Twist=E,TwistStamped=E),
              'nav_msgs':module('nav_msgs'),'nav_msgs.msg':module('nav_msgs.msg',Odometry=E),
              'sensor_msgs':module('sensor_msgs'),'sensor_msgs.msg':module('sensor_msgs.msg',LaserScan=E),
              'tf2_ros':module('tf2_ros',Buffer=E,TransformListener=E)}
        with patch.dict(sys.modules,mods):
            sys.modules.pop('waffle_pi.ros2_policy',None)
            ros=importlib.import_module('waffle_pi.ros2_policy')
            actor=Actor();n=2;device=torch.device('cpu')
            cfg=types.SimpleNamespace(waffle_pi=True,args=types.SimpleNamespace(waffle_paper_policy_only=True),
                sim=types.SimpleNamespace(predict_steps=5),robot=types.SimpleNamespace(radius=.25,v_pref=.1,sensor_range=3.),
                humans=types.SimpleNamespace(radius=.3),reward=types.SimpleNamespace(collision_penalty=-20.))
            world=PerWorld.__new__(PerWorld)
            world.n=n;world.args=cfg.args;world.cfg=cfg;world.goal=np.array([1.5,.8],np.float32)
            world.last_stamp=world.used_stamp=-float('inf');world.fault=True;world.obstacle_policy=False
            world.tracker=Tracker(n);world.history=TrajectoryHistory(n,5);world.detection_overflows=0;world.observation_faults=0;world.observation_reuses=0
            wrapper=VecPretextNormalize.__new__(VecPretextNormalize)
            wrapper.config=cfg;wrapper.args=types.SimpleNamespace(obs_seq_len=5);wrapper.device=device
            wrapper.num_envs=1;wrapper.max_human_num=n;wrapper.ring=True;wrapper.buffer_len=5
            wrapper.cursor=0;wrapper.pred_interval=1
            wrapper.indices=[(torch.arange(5)+i)%5 for i in range(5)]
            wrapper.history=torch.full((1,n,5,2),-999.);wrapper.valid=torch.zeros((1,n,5,1),dtype=torch.bool)
            wrapper.coefficients=(2.**torch.arange(2,7)).reshape(1,1,5);wrapper.step_counter=0
            wrapper.predict=predictor.forward
            node=types.SimpleNamespace(opts=types.SimpleNamespace(policy_only_cmd_vel=True,radius=.25,sensor_range=3.,
                    speed=.1,angular_speed=.5,waffle_native_action=True),device=device,n=n,policy_only=True,
                obstacle_policy=False,forecast_mode='gst',goal=object(),last_stamp=-float('inf'),odom_at=100.,det_at=100.,
                tracker=Tracker(n),history=TrajectoryHistory(n,5),gst=predictor,model=actor,
                masks=torch.zeros((1,1)),hidden={},fresh=lambda header:True,goal_xy=lambda:np.array([1.5,.8],np.float32),
                publish=lambda v,w:None,get_logger=lambda:types.SimpleNamespace(warning=lambda s:None))
            def clear_history():
                node.history.clear();node.masks.zero_();node.tracker=Tracker(n)
            node.clear_history=clear_history
            frames=[(10.,[[1.1,-.2],[.6,.7],[2.,2.]]),(10.25,[[1.13,-.2],[.64,.7],[2.,2.]]),
                    (10.5,[[1.16,-.2],[.4,-.8],[2.,2.]]),(10.75,[]),(11.,[[.45,-.75]])]
            for index,(stamp,points) in enumerate(frames):
                x,y,heading=.4,-.3,.6; speed=.04
                header=types.SimpleNamespace(frame_id='odom',stamp=types.SimpleNamespace(sec=int(stamp),nanosec=int(round((stamp%1)*1e9))))
                pos=types.SimpleNamespace(x=x,y=y,z=0.)
                quat=types.SimpleNamespace(x=0.,y=0.,z=math.sin(heading/2),w=math.cos(heading/2))
                node.odom=types.SimpleNamespace(header=header,pose=types.SimpleNamespace(pose=types.SimpleNamespace(position=pos,orientation=quat)),
                    twist=types.SimpleNamespace(twist=types.SimpleNamespace(linear=types.SimpleNamespace(x=speed))))
                node.detections=types.SimpleNamespace(header=header,poses=[types.SimpleNamespace(position=types.SimpleNamespace(x=p[0],y=p[1],z=0.)) for p in points])
                world.state={'odom':[x,y,heading],'time':stamp,'twist':[speed,0.]}
                world.points=np.asarray(points).reshape(-1,2);world.last_stamp=stamp
                raw=world.observe()
                sim={k:torch.as_tensor(v)[None] for k,v in raw.items()}
                sim,_=wrapper.process_obs_rew(sim,np.array([False]),torch.zeros((1,1)))
                with patch.object(ros.time,'monotonic',return_value=100.):ros.Shadow.tick(node)
                self.assertEqual(len(actor.observations),index+1+(1 if index>=2 else 0))
                real=actor.observations[-1]
                for key in ('robot_node','temporal_edges','spatial_edges','visible_masks','detected_human_num'):
                    torch.testing.assert_close(real[key],sim[key],atol=1e-6,rtol=1e-6,msg=lambda s:f'{key}: {s}')
                if index==1:
                    # The policy ticks again before a new detector frame arrives.
                    old_history=len(world.history.frames);old_ros_history=len(node.history.frames)
                    world.state['time']=stamp+.1
                    repeated=world.observe()
                    self.assertFalse(world.fault)
                    self.assertEqual(world.observation_reuses,1)
                    self.assertEqual(len(world.history.frames),old_history)
                    repeated={k:torch.as_tensor(v)[None] for k,v in repeated.items()}
                    repeated,_=wrapper.process_obs_rew(repeated,np.array([False]),torch.zeros((1,1)))
                    with patch.object(ros.time,'monotonic',return_value=100.):ros.Shadow.tick(node)
                    self.assertEqual(len(node.history.frames),old_ros_history)
                    self.assertEqual(len(actor.observations),3)
                    for key in ('robot_node','temporal_edges','spatial_edges','visible_masks','detected_human_num'):
                        torch.testing.assert_close(actor.observations[-1][key],repeated[key],atol=1e-6,rtol=1e-6)
            # The same actual actor inputs must not yield a command if their
            # timestamp expires between entering and leaving inference.
            published=[];warnings=[]
            node.publish=lambda v,w:published.append((v,w))
            node.get_logger=lambda:types.SimpleNamespace(warning=warnings.append)
            states=iter([True,True,False])
            node.fresh=lambda header:next(states)
            node.odom_at=node.det_at=100.
            with patch.object(ros.time,'monotonic',side_effect=[100.,100.1]):
                ros.Shadow.tick(node)
            self.assertEqual(published,[(0.,0.)])
            self.assertTrue(any('expired during inference' in warning for warning in warnings))
            self.assertEqual(node.masks.item(),0.)
            # Receipt-age expiry is checked independently of header freshness.
            published.clear();warnings.clear();node.fresh=lambda header:True
            node.odom_at=99.6;node.det_at=100.
            with patch.object(ros.time,'monotonic',side_effect=[100.,100.11]):
                ros.Shadow.tick(node)
            self.assertEqual(published,[(0.,0.)])
            self.assertTrue(any('expired during inference' in warning for warning in warnings))
            # A fresh, timely policy result still passes through unmodified.
            published.clear();warnings.clear();node.odom_at=node.det_at=100.
            with patch.object(ros.time,'monotonic',side_effect=[100.,100.1]):
                ros.Shadow.tick(node)
            self.assertEqual(len(published),1)
            self.assertAlmostEqual(published[0][0],.1*math.tanh(1.),places=6)
            self.assertAlmostEqual(published[0][1],.5*math.tanh(.3),places=6)
            self.assertEqual(warnings,[])
            sys.modules.pop('waffle_pi.ros2_policy',None)

if __name__=='__main__':unittest.main()
