
"""Pure Python integration fixtures. These do NOT run Gazebo physics."""
import json
import io
import queue
from collections import deque
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from gazebo_sim.world import training_world,validate_gazebo_profile
from gazebo_sim.vector_env import GazeboVecEnv,PerWorld
from gazebo_sim.worker import Worker
from waffle_pi.dynamics import DriveLimits
from waffle_pi.native import safety_parameters
from rl.networks.storage import RolloutStorage
from waffle_pi.spaces import spaces


FIXTURE='<sdf version="1.8"><model name="turtlebot3_waffle_pi"><pose>0 0 0 0 0 0</pose>' + ''.join(
    '<link name="wheel_'+s+'_link"><collision name="wheel"><surface><friction><ode/></friction></surface></collision></link>' for s in ('left','right')) + '<link name="base_scan"><sensor name="scan" type="gpu_lidar"><pose>0 0 .121 0 0 0</pose><topic>scan</topic><ray><scan><horizontal/></scan><range/><noise/></ray></sensor></link><plugin name="gz::sim::systems::DiffDrive" filename="gz-sim-diff-drive-system"><topic>cmd_vel</topic></plugin></model></sdf>'


class FakeWorker:
    def __init__(self,binary,world,config,log,timeout):
        self.cfg=json.loads(Path(config).read_text())
        self.pose=np.asarray(self.cfg['start'],dtype=float)
        self.humans=np.array([[-1.6,.6]])
        self.time=0.
    def step(self,iterations,v,w,humans,stop=False):
        dt=iterations*self.cfg['dt']
        self.time+=dt
        self.pose[:2]+=v*dt*np.array([math.cos(self.pose[2]),math.sin(self.pose[2])])
        self.pose[2]+=w*dt
        self.humans+=dt*np.asarray(humans)
        inc=2*math.pi/360
        return dict(truth=self.pose.tolist(),odom=self.pose.tolist(),twist=[v,w],wheels=[v/.033,v/.033],
            time=self.time,humans=self.humans.tolist(),contact=False,floor_contact_observed=True,
            path=v*dt,turn=abs(w*dt),scans=[dict(stamp=self.time,pose=self.pose.tolist(),ranges=[2.]*360,
                min=.12,max=3.5,angle_min=0.,angle_max=359*inc,angle_step=inc)])
    def close(self):
        pass


class FailOnceWorker(FakeWorker):
    attempts=[]
    def __init__(self,binary,world,config,log,timeout):
        super().__init__(binary,world,config,log,timeout)
        self.identity=(Path(world).read_bytes(),Path(config).read_bytes())
        self.attempts.append(self.identity)
        self.fail=len(self.attempts)==1
    def step(self,*args,**kwargs):
        if self.fail:
            self.fail=False
            raise RuntimeError('Gazebo transaction failed: Gazebo worker closed stdout (exit_code=1)')
        return super().step(*args,**kwargs)


class FakeDetector:
    def __init__(self,*args):
        pass
    def reset(self):
        pass
    def detect(self,*args):
        return np.empty((0,2),np.float32)


class Integration(unittest.TestCase):
    def test_eval_trace_preserves_policy_to_actuation_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            world=SimpleNamespace(
                truth_robot_trace=[np.array([0.,0.]),np.array([.01,0.])],
                truth_robot_yaw_trace=[0.,.02],
                odom_trace=[np.array([0.,0.,0.]),np.array([.01,0.,.02])],
                wheel_derived_twist_trace=[np.array([0.,0.]),np.array([.04,.08])],
                wheel_trace=[np.array([0.,0.]),np.array([1.,1.5])],
                truth_human_trace=[np.array([[1.,0.]]) for _ in range(6)],
                truth_time_trace=list(np.arange(6,dtype=float)*.05), steps=1,
                policy_actions=[dict(latent=[.2,-.3],requested=[.04,-.15])],
                commands=[dict(policy_step=0,time=.05,requested=[.04,-.15],
                    executed=[.02,-.1],wheel_derived_twist=[.04,.08],blocked=True,scan_age_s=.01,
                    gate_reason='fixture',truth_pose=[.01,0.,.02],odom_pose=[.01,0.,.02],
                    wheel_speeds=[1.,1.5])],
                radius=np.array([.3]),scenario={'id':'fixture'},truth_human_ids=np.array(['p0']),
                substeps=1,
                obstacle_policy=False,forecasts=[])
            env=GazeboVecEnv.__new__(GazeboVecEnv)
            env.worlds=[world]
            env.eval_trace_dir=Path(tmp)
            env.eval_hashes=dict(profile_sha256='p',checkpoint_sha256='c',detector_sha256='d',
                                 model_sdf_sha256='m',worker_sha256='w')
            env.cfg=SimpleNamespace(robot=SimpleNamespace(radius=.208),env=SimpleNamespace(time_step=.25))
            env.args=SimpleNamespace(waffle_scene_split='validation',seed=7)
            env._save_eval_trace(0,3,'fixture',1,dict(paper_sd_m=float('nan'),paper_itr=float('nan'),outcome=2))
            with np.load(Path(tmp)/'lane-000-episode-0001-case-000003.npz') as saved:
                self.assertEqual(int(saved['trace_schema_version']),2)
                np.testing.assert_allclose(saved['action_latents'],[[.2,-.3]])
                np.testing.assert_allclose(saved['requested_twist'],[[.04,-.15]])
                np.testing.assert_allclose(saved['substep_executed'],[[.02,-.1]])
                np.testing.assert_allclose(saved['wheel_derived_twist'],[[0.,0.],[.04,.08]])
                np.testing.assert_allclose(saved['substep_truth_pose'],[[.01,0.,.02]])
                np.testing.assert_allclose(saved['substep_odom_pose'],[[.01,0.,.02]])
                np.testing.assert_allclose(saved['substep_wheel_speeds'],[[1.,1.5]])
                self.assertEqual(saved['substep_gate_reason'][0],'fixture')
                np.testing.assert_allclose(saved['robot_yaws'],[0.,.02])
                np.testing.assert_array_equal(saved['substep_blocked'],[True])

    def test_simulated_no_return_does_not_mask_missing_or_too_close(self):
        world=PerWorld.__new__(PerWorld)
        world.g={}
        world.cfg=SimpleNamespace(waffle_safety=safety_parameters(None,.25),
            waffle_limits=DriveLimits(max_linear=.2,max_angular=.5))
        world.laser=dict(offset_x=0.,offset_y=0.,yaw=0.)
        world.state={'time':1.,'twist':[0.,0.]}
        world.fault=False
        world.points=np.empty((0,2))
        meta={'stamp':1.,'min':.12,'max':3.5,'angle_min':0.,'angle_step':2*math.pi/360}
        rays=np.full(360,2.)
        rays[:45]=np.inf
        world.scan=rays,meta
        self.assertEqual(world.guard((.08,0.)),((0.,0.),True))
        world.g={'sim_no_return_clear':True}
        self.assertFalse(world.guard((.08,0.))[1])
        self.assertTrue(np.isposinf(rays[0]))
        rays[0]=-np.inf
        self.assertEqual(world.guard((.08,0.)),((0.,0.),True))
        rays[:45]=np.nan
        self.assertEqual(world.guard((.08,0.)),((0.,0.),True))
        rays[:45]=np.inf
        meta['stamp']=0.
        self.assertEqual(world.guard((.08,0.)),((0.,0.),True))

    def test_worker_eof_reports_process_and_stdout_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            worker=Worker.__new__(Worker)
            worker.proc=SimpleNamespace(pid=1234,poll=lambda:17,
                stdout=io.StringIO('startup banner\nWAFFLE_FRAME {"sequence":1}\nfinal diagnostic\n'))
            worker.responses=queue.Queue()
            worker.tail=deque(maxlen=25)
            worker.log_path=Path(tmp)/'worker.log'
            worker.log=io.StringIO()
            worker._read()
            self.assertEqual(worker.responses.get_nowait(),{'sequence':1})
            eof=worker.responses.get_nowait()['error']
            self.assertIn('pid=1234',eof)
            self.assertIn('exit_code=17',eof)
            self.assertIn(str(worker.log_path),eof)
            self.assertIn('final diagnostic',eof)

    def test_world_and_parallel_observation(self):
        profile=json.loads(Path('configs/waffle_gazebo.example.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.sdf'
            path.write_text(FIXTURE)
            scenario=profile['scene']['scenarios'][0]
            root=training_world(path,profile,scenario)
            self.assertIsNone(root.find(".//plugin[@name='gz::sim::systems::DiffDrive']"))
            self.assertEqual(len(root.findall(".//model[@name='person_0']")),1)
            with self.assertRaises(ValueError):
                validate_gazebo_profile(profile,True)
            cfg=SimpleNamespace(fidelity=profile,sim=SimpleNamespace(human_num=1,arena_size=2.5),
                env=SimpleNamespace(time_step=.25,time_limit=90.),
                robot=SimpleNamespace(radius=.25,v_pref=.1,sensor_range=3.),
                reward=SimpleNamespace(discomfort_dist=.25,discomfort_penalty_factor=10.,success_reward=10.,collision_penalty=-20.),
                waffle_safety=safety_parameters(None,.25),waffle_limits=DriveLimits(max_linear=.1,max_angular=.5))
            args=SimpleNamespace(num_processes=2,seed=4,waffle_require_measured=False,waffle_scene_split='train',
                waffle_eval_episodes=0,waffle_gazebo_logs=tmp,waffle_gazebo_model=str(path),
                waffle_gazebo_worker='fixture',waffle_gazebo_timeout=2.,waffle_detector_weights='fixture',
                waffle_gazebo_detector_device='cpu',waffle_reactive_humans=False)
            env=GazeboVecEnv(cfg,args,torch.device('cpu'),FakeWorker,FakeDetector)
            try:
                obs=env.reset()
                self.assertEqual(tuple(obs['robot_node'].shape),(2,1,7))
                self.assertEqual(tuple(obs['gst_history'].shape),(2,1,5,2))
                self.assertFalse(bool(obs['visible_masks'].any()))
                obs,reward,done,_=env.step(torch.ones(2,2))
                self.assertTrue(bool(torch.isfinite(reward).all()))
                self.assertFalse(bool(done.any()))
                self.assertEqual(tuple(obs['spatial_edges'].shape),(2,1,12))
                self.assertTrue(bool((env.last_path>0).all()))
                scan=env.worlds[0].state['scans'][0].copy()
                scan.update(stamp=env.worlds[0].state['time']+.05,
                            ranges=['-inf','nan',None]+[2.]*357)
                state=dict(env.worlds[0].state,time=scan['stamp'],scans=[scan])
                env.worlds[0].state=state
                env.worlds[0].ingest(state)
                raw,_=env.worlds[0].scan
                self.assertTrue(np.isneginf(raw[0]))
                self.assertTrue(np.isnan(raw[1]))
                self.assertTrue(np.isposinf(raw[2]))
                self.assertEqual(env.worlds[0].guard((.05,0.)),((0.,0.),True))
                # The fake worker owns an independent clock. Advance it by the
                # same interval as the synthetic scan fed into the world.
                env.worlds[0].worker.time=scan['stamp']
                from unittest.mock import Mock
                detector=env.worlds[0].detector
                detector.detect=Mock(side_effect=ValueError('invalid scan'))
                obs,_,_,_=env.step(torch.ones(2,2))
                self.assertTrue(env.worlds[0].fault)
                self.assertFalse(bool(obs['visible_masks'][0].any()))
                detector.detect=Mock(side_effect=RuntimeError('detector runtime failed'))
                with self.assertRaisesRegex(RuntimeError,'detector runtime failed'):
                    env.step(torch.ones(2,2))
            finally:
                env.close()
    def test_startup_retries_same_scenario_once_without_transition(self):
        profile=json.loads(Path('configs/waffle_gazebo.example.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            FailOnceWorker.attempts=[]
            path=Path(tmp)/'model.sdf'; path.write_text(FIXTURE)
            cfg=SimpleNamespace(fidelity=profile,sim=SimpleNamespace(human_num=1,arena_size=2.5),
                env=SimpleNamespace(time_step=.25,time_limit=90.), robot=SimpleNamespace(radius=.25,v_pref=.1,sensor_range=3.),
                reward=SimpleNamespace(discomfort_dist=.25,discomfort_penalty_factor=10.,success_reward=10.,collision_penalty=-20.),
                waffle_safety=safety_parameters(None,.25),waffle_limits=DriveLimits(max_linear=.1,max_angular=.5))
            args=SimpleNamespace(num_processes=1,seed=4,waffle_require_measured=False,waffle_scene_split='train',
                waffle_eval_episodes=0,waffle_gazebo_logs=tmp,waffle_gazebo_model=str(path),waffle_gazebo_worker='fixture',
                waffle_gazebo_timeout=2.,waffle_detector_weights='fixture',waffle_gazebo_detector_device='cpu',waffle_reactive_humans=False)
            env=GazeboVecEnv(cfg,args,torch.device('cpu'),FailOnceWorker,FakeDetector)
            try:
                obs=env.reset()
                self.assertEqual(tuple(obs['robot_node'].shape),(1,1,7))
                self.assertEqual(len(FailOnceWorker.attempts),2)
                self.assertEqual(FailOnceWorker.attempts[0],FailOnceWorker.attempts[1])
                retry=next(Path(tmp).rglob('worker_startup_retries.jsonl'))
                event=json.loads(retry.read_text().splitlines()[0])
                self.assertEqual(event['startup_attempt'],1)
                self.assertTrue(event['retryable'])
                self.assertEqual(env.worlds[0].steps,0)
            finally:
                env.close()

    def test_terminal_gazebo_episode_reports_paper_ground_truth_metrics(self):
        profile=json.loads(Path('configs/waffle_gazebo.example.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.sdf'
            path.write_text(FIXTURE)
            cfg=SimpleNamespace(fidelity=profile,sim=SimpleNamespace(human_num=1,arena_size=2.5),
                env=SimpleNamespace(time_step=.25,time_limit=.25),
                robot=SimpleNamespace(radius=.25,v_pref=.1,sensor_range=3.),
                reward=SimpleNamespace(discomfort_dist=.25,discomfort_penalty_factor=10.,success_reward=10.,collision_penalty=-20.),
                waffle_safety=safety_parameters(None,.25),waffle_limits=DriveLimits(max_linear=.1,max_angular=.5))
            args=SimpleNamespace(num_processes=1,seed=9,waffle_require_measured=False,waffle_scene_split='train',
                waffle_eval_episodes=1,waffle_gazebo_logs=tmp,waffle_gazebo_model=str(path),
                waffle_gazebo_worker='fixture',waffle_gazebo_timeout=2.,waffle_detector_weights='fixture',
                waffle_gazebo_detector_device='cpu',waffle_reactive_humans=False)
            env=GazeboVecEnv(cfg,args,torch.device('cpu'),FakeWorker,FakeDetector)
            try:
                env.reset()
                env.set_eval_quotas([1])
                scenario_index=int(env.case_ids[0])
                _,_,done,_=env.step(torch.zeros(1,2))
                self.assertTrue(bool(done[0]))
                self.assertEqual(int(env.paper_episode_steps[0]),1)
                self.assertTrue(bool(torch.isfinite(env.paper_itr).all()))
                trace_files=sorted((Path(tmp)/'paper_traces').glob('*.npz'))
                self.assertEqual(len(trace_files),1)
                with np.load(trace_files[0],allow_pickle=False) as trace:
                    self.assertEqual(trace['episode_steps'].item(),1)
                    self.assertEqual(trace['robot_positions'].shape,(2,2))
                    self.assertEqual(trace['human_positions'].shape[0],6)
                    self.assertEqual(trace['human_ids'].tolist(),['person_0'])
                    self.assertEqual(trace['robot_times'].shape,(2,))
                    self.assertEqual(trace['human_times'].shape,(6,))
                    self.assertAlmostEqual(float(trace['robot_times'][-1]-trace['robot_times'][0]),.25)
                    self.assertAlmostEqual(float(trace['human_times'][-1]-trace['robot_times'][-1]),1.)
                    self.assertEqual(trace['scenario_id'].item(),'illustrative-1-train')
                    self.assertEqual(bool(trace['online_sd_valid'].item()),bool(torch.isfinite(env.paper_sd_m[0])))
                from waffle_pi.offline_metrics import score_trace_file
                offline=score_trace_file(trace_files[0])
                self.assertTrue(offline['online_parity'])
                self.assertEqual(env.last_scenario_ids[0],'illustrative-1-train')
                self.assertTrue(bool(env.eval_finished[0]))
                self.assertEqual(int(env.case_ids[0]),scenario_index)
                terminal_time=env.worlds[0].state['time']
                _,_,done,_=env.step(torch.zeros(1,2))
                self.assertTrue(bool(done[0]))
                self.assertEqual(env.worlds[0].state['time'],terminal_time)
                self.assertEqual(int(env.case_ids[0]),scenario_index)
            finally:
                env.close()

    def test_finished_eval_lane_does_not_reset_while_other_lane_finishes_quota(self):
        profile=json.loads(Path('configs/waffle_gazebo.example.json').read_text())
        cases=profile['scene']['scenarios']
        template=cases[0]
        for i in (1,2):
            cases.append(dict(template,id=f'case-{i}',robot_goal=[.7+i*.1,.5]))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.sdf'; path.write_text(FIXTURE)
            cfg=SimpleNamespace(fidelity=profile,sim=SimpleNamespace(human_num=1,arena_size=2.5),
                env=SimpleNamespace(time_step=.25,time_limit=.25),
                robot=SimpleNamespace(radius=.25,v_pref=.1,sensor_range=3.),
                reward=SimpleNamespace(discomfort_dist=.25,discomfort_penalty_factor=10.,success_reward=10.,collision_penalty=-20.),
                waffle_safety=safety_parameters(None,.25),waffle_limits=DriveLimits(max_linear=.1,max_angular=.5))
            args=SimpleNamespace(num_processes=2,seed=13,waffle_require_measured=False,waffle_scene_split='train',
                waffle_eval_episodes=3,waffle_gazebo_logs=tmp,waffle_gazebo_model=str(path),
                waffle_gazebo_worker='fixture',waffle_gazebo_timeout=2.,waffle_detector_weights='fixture',
                waffle_gazebo_detector_device='cpu',waffle_reactive_humans=False)
            args.waffle_eval_episodes=4
            with self.assertRaisesRegex(ValueError,'more episodes than unique scenarios'):
                GazeboVecEnv(cfg,args,torch.device('cpu'),FakeWorker,FakeDetector)
            args.waffle_eval_episodes=3
            env=GazeboVecEnv(cfg,args,torch.device('cpu'),FakeWorker,FakeDetector)
            try:
                env.reset()
                first_ids=set(env.case_ids)
                env.set_eval_quotas([1,2])
                _,_,done,_=env.step(torch.zeros(2,2))
                self.assertTrue(bool(done.all()))
                self.assertTrue(bool(env.eval_finished[0]))
                self.assertFalse(bool(env.eval_finished[1]))
                self.assertNotIn(env.case_ids[1],first_ids)
                lane0_time=env.worlds[0].state['time']
                lane0_steps=env.worlds[0].steps
                _,_,done,_=env.step(torch.zeros(2,2))
                self.assertTrue(bool(done.all()))
                self.assertEqual(env.worlds[0].state['time'],lane0_time)
                self.assertEqual(env.worlds[0].steps,lane0_steps)
                self.assertTrue(bool(env.eval_finished.all()))
                final_times=[w.state['time'] for w in env.worlds]
                _,_,done,_=env.step(torch.zeros(2,2))
                self.assertTrue(bool(done.all()))
                self.assertEqual([w.state['time'] for w in env.worlds],final_times)
            finally:
                env.close()

    def test_recurrent_reset_does_not_cut_return(self):
        box=spaces.Box(-1.,1.,shape=(1,12),dtype=np.float32)
        storage=RolloutStorage(2,1,{'spatial_edges':box},
            spaces.Box(-1.,1.,shape=(2,),dtype=np.float32),3,3,separate_rnn_masks=True)
        storage.rewards.fill_(1.)
        storage.policy_masks[1].zero_()
        storage.compute_returns(torch.zeros(1,1),True,1.,1.,False,'reference')
        self.assertEqual(float(storage.returns[0]),2.)
        self.assertEqual(float(storage.masks[1]),1.)
        self.assertEqual(float(storage.policy_masks[1]),0.)
