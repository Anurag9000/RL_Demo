import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import json
import torch
from gazebo_sim.vector_env import PerWorld
from waffle_pi.native import check_checkpoint
from waffle_pi.paper_objective import forecast_reward, progress_reward

class PaperPolicyOnlyTests(unittest.TestCase):
    def test_requested_twist_passes_without_scan_or_gate(self):
        world = PerWorld.__new__(PerWorld)
        world.args = SimpleNamespace(waffle_paper_policy_only=True)
        self.assertEqual(world.guard((.08, -.3)), ((.08, -.3), False))
        self.assertEqual(world.gate_reason, 'policy_only')

    def test_paper_reward_terms_and_terminal_mask(self):
        self.assertAlmostEqual(progress_reward(3., 2.5), 1.)
        overlaps = torch.tensor([[[True, True, False]], [[False, True, False]], [[True, False, False]], [[False, False, False]]])
        result = forecast_reward(overlaps, torch.tensor([False, False, True, False]), -20.)
        torch.testing.assert_close(result, torch.tensor([-10., -5., 0., 0.]))

    def test_prediction_reward_is_added_to_nonterminal_only(self):
        from rl.vec_env.vec_pretext_normalize import VecPretextNormalize
        import numpy as np
        wrapper = VecPretextNormalize.__new__(VecPretextNormalize)
        wrapper.config = SimpleNamespace(waffle_pi=True, args=SimpleNamespace(waffle_paper_policy_only=True), sim=SimpleNamespace(predict_steps=5), robot=SimpleNamespace(radius=.25), humans=SimpleNamespace(radius=.3), reward=SimpleNamespace(collision_penalty=-20.))
        wrapper.device=torch.device('cpu'); wrapper.num_envs=2; wrapper.max_human_num=1
        wrapper.ring=True; wrapper.buffer_len=1; wrapper.cursor=0; wrapper.pred_interval=1; wrapper.indices=[torch.tensor([0])]; wrapper.history=torch.zeros(2,1,1,2); wrapper.valid=torch.zeros(2,1,1,1,dtype=torch.bool)
        wrapper.coefficients=(2. ** torch.arange(2,7)).reshape(1,1,5); wrapper.step_counter=0
        wrapper.predict=lambda trajectory, mask: (torch.zeros(2,1,5,2), torch.ones(2,1,1,dtype=torch.bool))
        obs={'robot_node':torch.zeros(2,1,7), 'spatial_edges':torch.zeros(2,1,12), 'temporal_edges':torch.zeros(2,1,2), 'visible_masks':torch.ones(2,1,dtype=torch.bool), 'detected_human_num':torch.ones(2,1)}
        wrapper.config.args.waffle_eval_episodes=2
        wrapper.venv=SimpleNamespace(record_forecasts=lambda *args:None,record_policy_observations=lambda *args:None)
        _, reward=wrapper.process_obs_rew(obs, np.array([False,True]), torch.tensor([[1.],[-20.]]))
        torch.testing.assert_close(reward, torch.tensor([[-9.],[-20.]]))
        torch.testing.assert_close(wrapper.last_reward_terms['base'],torch.tensor([1.,-20.]))
        torch.testing.assert_close(wrapper.last_reward_terms['forecast'],torch.tensor([-10.,0.]))
        # A reused frame can retain a valid GST history after its track falls
        # out of current sensor range; it must not affect the paper reward.
        obs['visible_masks'][0,0]=False
        _, invisible_reward=wrapper.process_obs_rew(obs,np.array([False,True]),torch.tensor([[1.],[-20.]]))
        torch.testing.assert_close(invisible_reward,torch.tensor([[1.],[-20.]]))
        torch.testing.assert_close(wrapper.last_reward_terms['forecast'],torch.tensor([0.,0.]))

    def test_timeout_reward_uses_final_observation_not_reset(self):
        from rl.vec_env.vec_pretext_normalize import VecPretextNormalize
        wrapper=VecPretextNormalize.__new__(VecPretextNormalize)
        wrapper.device=torch.device('cpu'); wrapper.num_envs=2
        wrapper.config=SimpleNamespace(args=SimpleNamespace(waffle_paper_policy_only=True,waffle_eval_episodes=1),
            robot=SimpleNamespace(radius=.25),humans=SimpleNamespace(radius=.3),reward=SimpleNamespace(collision_penalty=-20.))
        # Lane 0 times out beside a predicted human, while the reset state
        # is far away. Lane 1 collides and retains its terminal constant.
        terminal={'robot_node':torch.zeros(2,1,7),'visible_masks':torch.ones(2,1,dtype=torch.bool),
                  'gst_history':torch.zeros(2,1,5,2),
                  'gst_history_mask':torch.ones(2,1,5,1)}
        reset={'robot_node':torch.full((2,1,7),100.)}
        class Env:
            timeout_observation=terminal
            timeout_mask=torch.tensor([True,False])
            def step_wait(self):return reset,torch.tensor([[.04],[-20.]]),torch.tensor([True,True]),None
        wrapper.venv=Env()
        def predict(history,mask):
            torch.rand(4)  # auxiliary prediction must not consume training RNG
            return torch.zeros(2,1,5,2),torch.ones(2,1,1,dtype=torch.bool)
        wrapper.predict=predict
        def process(obs,done,rews):
            self.assertIs(obs,reset)
            wrapper.last_reward_terms={'base':rews.flatten().clone(),'forecast':torch.zeros(2)}
            return obs,rews
        wrapper.process_obs_rew=process
        torch.manual_seed(19); state=torch.random.get_rng_state().clone()
        _,reward,_,_=wrapper.step_wait()
        torch.testing.assert_close(reward,torch.tensor([[-9.96],[-20.]]))
        torch.testing.assert_close(wrapper.last_reward_terms['forecast'],torch.tensor([-10.,0.]))
        self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
        # Terminal GST history may still be valid after current visibility is
        # lost. Do not charge a timeout for that invisible track.
        terminal['visible_masks'][0,0]=False
        _,reward,_,_=wrapper.step_wait()
        torch.testing.assert_close(reward,torch.tensor([[.04],[-20.]]))
        torch.testing.assert_close(wrapper.last_reward_terms['forecast'],torch.tensor([0.,0.]))

    def test_gazebo_step_uses_policy_twist_and_paper_progress(self):
        import math
        import numpy as np
        from test_waffle_gazebo_integration import FIXTURE, FakeWorker, FakeDetector
        from waffle_pi.dynamics import DriveLimits
        from waffle_pi.native import safety_parameters
        class CaptureWorker(FakeWorker):
            def step(self, iterations, v, w, humans, stop=False):
                self.last_command = (v, w, stop)
                return super().step(iterations, v, w, humans, stop)
        profile=json.loads(Path('configs/waffle_gazebo.example.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            model=Path(tmp)/'model.sdf'; model.write_text(FIXTURE)
            cfg=SimpleNamespace(fidelity=profile, sim=SimpleNamespace(human_num=1,arena_size=2.5), env=SimpleNamespace(time_step=.25,time_limit=90.), robot=SimpleNamespace(radius=.25,v_pref=.1,sensor_range=3.), reward=SimpleNamespace(discomfort_dist=.25,discomfort_penalty_factor=10.,success_reward=10.,collision_penalty=-20.), waffle_safety=safety_parameters(None,.25), waffle_limits=DriveLimits(max_linear=.1,max_angular=.5))
            args=SimpleNamespace(seed=4,waffle_gazebo_model=str(model),waffle_gazebo_worker='fixture',waffle_gazebo_timeout=2.,waffle_detector_weights='fixture',waffle_gazebo_detector_device='cpu',waffle_eval_episodes=0,waffle_paper_policy_only=True)
            world=PerWorld(cfg,args,torch.device('cpu'),tmp,0,CaptureWorker,FakeDetector)
            try:
                world.reset(profile['scene']['scenarios'][0])
                before=np.linalg.norm(np.asarray(world.state['truth'][:2])-world.goal)
                _, reward, done, _=world.step([1.,0.], [[0.,0.]])
                after=np.linalg.norm(np.asarray(world.state['truth'][:2])-world.goal)
                self.assertFalse(done)
                self.assertAlmostEqual(reward,2*(before-after),places=6)
                self.assertAlmostEqual(world.worker.last_command[0],.1*math.tanh(1.),places=6)
                self.assertFalse(world.worker.last_command[2])
                _, _, _, _=world.step([-1.,0.], [[0.,0.]])
                self.assertAlmostEqual(world.worker.last_command[0],-.1*math.tanh(1.),places=6)
                self.assertFalse(world.worker.last_command[2])
                world.cfg.env.time_limit=.75
                # Fail only the unused post-terminal observation. Its fault
                # must not be attributed to any decision in this episode.
                fault_count=world.observation_faults
                def bad_scan(*args):raise ValueError('injected terminal scan failure')
                world.detector.detect=bad_scan
                before=np.linalg.norm(np.asarray(world.state['truth'][:2])-world.goal)
                _, reward, done, metrics=world.step([1.,0.], [[0.,0.]])
                after=np.linalg.norm(np.asarray(world.state['truth'][:2])-world.goal)
                self.assertTrue(done)
                self.assertEqual(metrics['outcome'],3)
                self.assertAlmostEqual(reward,2*(before-after),places=6)
                self.assertEqual(metrics['last_observation_fault_frames'],fault_count)
                self.assertEqual(world.observation_faults,fault_count+1)
            finally:
                world.close()

    def test_policy_only_trace_records_mode_and_scores_forecast(self):
        import numpy as np
        from gazebo_sim.vector_env import GazeboVecEnv
        with tempfile.TemporaryDirectory() as tmp:
            world=SimpleNamespace(truth_robot_trace=np.zeros((2,2)),
                truth_human_trace=np.zeros((6,1,2)),truth_time_trace=np.arange(6)*.25,
                steps=1,substeps=1,radius=np.array([.3]),truth_human_ids=np.array([0]),obstacle_policy=False,
                policy_latents=[np.array([-.5,.2])],commands=[(.25,-.04,.1,-.04,.1,-.03,.08,False,'policy_only')],first_failure=None,
                observation_samples=[(0.,0.,True,False,False,1)],
                policy_observations=[(np.zeros((1,7)),np.zeros((1,2)),np.zeros((1,12)),np.ones(1,bool),np.ones(1),True)],
                forecasts=[(np.zeros((1,2)),np.array([True]),np.zeros((1,5,2)),
                            np.array([True]),np.zeros((1,5,2)),np.array([True]))])
            env=GazeboVecEnv.__new__(GazeboVecEnv)
            env.worlds=[world];env.eval_trace_dir=Path(tmp)
            env.cfg=SimpleNamespace(robot=SimpleNamespace(radius=.25),env=SimpleNamespace(time_step=.25),waffle_limits=SimpleNamespace(max_linear=.1,max_angular=.5))
            env.args=SimpleNamespace(waffle_scene_split='validation',seed=7,waffle_paper_policy_only=True,waffle_tracking_contract='nearest_v1',waffle_reward_contract='paper_eq3_timeout_v2')
            env.eval_hashes={key:'fixture' for key in ('profile_sha256','checkpoint_sha256',
                'checkpoint_manifest_sha256','detector_sha256','model_sdf_sha256','worker_sha256')}
            env._save_eval_trace(0,0,'case',1,{'paper_sd_m':None,'outcome':2,'paper_itr':0.})
            trace=next(Path(tmp).glob('*.npz'))
            with np.load(trace) as data:
                self.assertTrue(data['waffle_paper_policy_only'].item())
                self.assertEqual(data['checkpoint_manifest_sha256'].item(),'fixture')
                self.assertEqual(data['waffle_tracking_contract'].item(),'nearest_v1')
                self.assertEqual(data['waffle_reward_contract'].item(),'paper_eq3_timeout_v2')
                np.testing.assert_allclose(data['policy_latents'],[[-.5,.2]])
                np.testing.assert_allclose(data['command_samples'][0,1:7],[-.04,.1,-.04,.1,-.03,.08])
                self.assertEqual(data['command_reasons'].tolist(),['policy_only'])
                self.assertEqual(data['observation_samples'].shape,(1,6))
                self.assertEqual(data['gst_forecasts'].shape,(1,1,5,2))
                self.assertEqual(data['actor_spatial_edges'].shape,(1,1,12))
                self.assertTrue(data['actor_recurrent_reset'][0])
            score=json.loads(trace.with_suffix('.forecast.json').read_text())
            self.assertEqual(score['paired_forecasts'],1)
            self.assertEqual(score['gst_ade_sum_m'],0.)

    def test_checkpoint_mode_is_not_interchangeable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'checkpoints').mkdir()
            ckpt = root/'checkpoints'/'model.pt'; ckpt.touch()
            manifest = root/'run_args.json'
            manifest.write_text(json.dumps({'waffle_native_action': True}))
            check_checkpoint(ckpt, True, {'waffle_paper_policy_only': False})
            with self.assertRaisesRegex(ValueError, 'waffle_paper_policy_only'):
                check_checkpoint(ckpt, True, {'waffle_paper_policy_only': True})
            manifest.write_text(json.dumps({'waffle_native_action': True, 'waffle_paper_policy_only': True}))
            check_checkpoint(ckpt,True,{'waffle_transport_contract':'raw_v1'})
            with self.assertRaisesRegex(ValueError,'waffle_transport_contract'):
                check_checkpoint(ckpt,True,{'waffle_transport_contract':'robotis_ros2_centistep_v1'})
            check_checkpoint(ckpt, True, {'waffle_paper_policy_only': True})
            with self.assertRaisesRegex(ValueError, 'waffle_tracking_contract'):
                check_checkpoint(ckpt, True, {'waffle_tracking_contract': 'nearest_v1'})
            with self.assertRaisesRegex(ValueError, 'waffle_action_contract'):
                check_checkpoint(ckpt, True, {'waffle_action_contract': 'signed_tanh_v1'})
            with self.assertRaisesRegex(ValueError, 'waffle_attention_contract'):
                check_checkpoint(ckpt, True, {'waffle_attention_contract': 'no_visible_zero_v1'})
            with self.assertRaisesRegex(ValueError, 'waffle_paper_policy_only'):
                check_checkpoint(ckpt, True, {'waffle_paper_policy_only': False})

if __name__ == '__main__': unittest.main()
