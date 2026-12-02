from . import VecEnvWrapper
import numpy as np
from .running_mean_std import RunningMeanStd
import torch
import os
from collections import deque

import copy
import pickle

from gst_updated.src.gumbel_social_transformer.temperature_scheduler import Temp_Scheduler
from gst_updated.scripts.wrapper.crowd_nav_interface_parallel import CrowdNavPredInterfaceMultiEnv

def bounded_forecast_cost(collision_idx, finished, cap):
    steps = collision_idx.shape[-1]
    weights = 2. ** -torch.arange(steps, device=collision_idx.device)
    severity = (collision_idx.float() * weights).reshape(collision_idx.shape[0], -1).amax(dim=1)
    return (-cap * severity).masked_fill(finished, 0.)


class VecPretextNormalize(VecEnvWrapper):
    """
    A vectorized wrapper that processes the observations and rewards, used for GST predictors
    and returns from an environment.
    config: a Config object
    test: whether we are training or testing
    """

    def __init__(self, venv, ob=False, ret=False, clipob=10., cliprew=10., gamma=0.99, epsilon=1e-8, config=None, test=False):
        VecEnvWrapper.__init__(self, venv)

        self.config = config
        self.device=torch.device(self.config.training.device)
        self.num_envs = venv.num_envs
        self.ring = getattr(config, 'waffle_pi', False)

        self.max_human_num = config.sim.human_num + config.sim.human_num_range

        self.ob_rms = RunningMeanStd(shape=self.observation_space.shape) if ob else None
        self.ret_rms = RunningMeanStd(shape=()) if ret else None
        self.clipob = clipob
        self.cliprew = cliprew
        self.ret = torch.zeros(self.num_envs).to(self.device)
        self.gamma = gamma
        self.epsilon = epsilon

        # load and configure the prediction model
        load_path = os.path.join(os.getcwd(), self.config.pred.model_dir)
        if not os.path.isdir(load_path):
            raise RuntimeError('The result directory was not found.')
        checkpoint_dir = os.path.join(load_path, 'checkpoint')
        from waffle_pi.checkpoints import load_gst_args
        self.args = load_gst_args(os.path.join(checkpoint_dir, 'args.pickle'))

        self.predictor = CrowdNavPredInterfaceMultiEnv(load_path=load_path, device=self.device, config = self.args, num_env = self.num_envs, adjacent_mask=getattr(config.args,'gst_adjacent_mask',False))

        temperature_scheduler = Temp_Scheduler(self.args.num_epochs, self.args.init_temp, self.args.init_temp, temp_min=0.03)
        self.tau = temperature_scheduler.decay_whole_process(epoch=100)

        # handle different prediction and control frequency
        ratio = self.config.data.pred_timestep/self.config.env.time_step
        self.pred_interval = int(round(ratio))
        if self.pred_interval < 1 or abs(ratio-self.pred_interval)>1e-6:
            raise ValueError("GST timestep must be an integer multiple of control timestep")
        self.buffer_len = (self.args.obs_seq_len - 1) * self.pred_interval + 1
        self.coefficients = 2. ** torch.arange(2, self.config.sim.predict_steps+2,device=self.device).reshape(1,1,-1)
        self.predict = self.predictor.forward
        if getattr(config.args,'compile_gst',False):
            if not hasattr(torch,'compile'):
                raise RuntimeError("GST compilation requires PyTorch 2.x")
            self.predict = torch.compile(self.predict,mode=config.args.compile_mode)
        if getattr(config.args,'cuda_graph_gst',False):
            from waffle_pi.cuda_graph import StaticGraphCall
            self.predict=StaticGraphCall(self.predict,self.device)



    def talk2Env_async(self, data):
        self.venv.talk2Env_async(data)


    def talk2Env_wait(self):
        outs=self.venv.talk2Env_wait()
        return outs

    def step_wait(self):
        obs, rews, done, infos = self.venv.step_wait()

        # Auto-reset hides the last state at a timeout. Score the preserved
        # pre-reset state with its own GST history; goal/collision rewards are
        # still terminal constants. Preserve RNG so this extra inference does
        # not alter the subsequent policy or predictor random stream.
        timeout_obs = getattr(self.venv, 'timeout_observation', None)
        timeout_mask = getattr(self.venv, 'timeout_mask', None)
        timeout_forecast = None
        if getattr(self.config.args, 'waffle_paper_policy_only', False) and timeout_obs is not None:
            devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()] if self.device.type == 'cuda' else []
            with torch.random.fork_rng(devices=devices):
                forecast, mask = self.predict(timeout_obs['gst_history'], timeout_obs['gst_history_mask'])
            robot = timeout_obs['robot_node'][:, :, :2].unsqueeze(1)
            overlap = torch.linalg.vector_norm(forecast[:, :, :, :2] - robot, dim=-1) < self.config.robot.radius + self.config.humans.radius
            overlap = overlap & mask.bool() & timeout_obs['visible_masks'].bool().unsqueeze(-1)
            from waffle_pi.paper_objective import forecast_reward
            timeout_forecast = forecast_reward(overlap, torch.zeros_like(timeout_mask), self.config.reward.collision_penalty)

        obs, rews = self.process_obs_rew(obs, done, rews=rews)
        if timeout_forecast is not None:
            addition = timeout_forecast.masked_fill(~timeout_mask, 0.)
            rews = rews + addition.reshape(self.num_envs, 1).to(rews.device)
            if hasattr(self, 'last_reward_terms') and getattr(self.config.args, 'waffle_eval_episodes', 0):
                self.last_reward_terms['forecast'] += addition

        return obs, rews, done, infos

    def _obfilt(self, obs):
        if self.ob_rms and self.config.RLTrain:
            self.ob_rms.update(obs)
            obs = np.clip((obs - self.ob_rms.mean) / np.sqrt(self.ob_rms.var + self.epsilon), -self.clipob, self.clipob)
            return obs
        else:
            return obs

    def reset(self):
        # queue for inputs to the pred model
        # fill the queue with dummy values
        if not self.ring:
            self.traj_buffer = deque(list(torch.full((self.buffer_len,self.num_envs,self.max_human_num,2),-999.,device=self.device)),maxlen=self.buffer_len)
            self.mask_buffer = deque(list(torch.zeros((self.buffer_len,self.num_envs,self.max_human_num,1),dtype=torch.bool,device=self.device)),maxlen=self.buffer_len)

        if self.ring:
            self.history = torch.full((self.num_envs,self.max_human_num,self.buffer_len,2),-999.,device=self.device)
            self.valid = torch.zeros((self.num_envs,self.max_human_num,self.buffer_len,1),dtype=torch.bool,device=self.device)
            self.cursor = 0
            self.indices = [(torch.arange(self.buffer_len,device=self.device)+i)%self.buffer_len
                            for i in range(self.buffer_len)]
        self.step_counter = 0

        # for calculating the displacement of human positions
        self.last_pos = torch.zeros(self.num_envs, self.max_human_num, 2).to(self.device)

        obs = self.venv.reset()
        obs, _ = self.process_obs_rew(obs, np.zeros(self.num_envs))

        return obs


    '''
    1. Process observations: 
    Run inference on pred model with past obs as inputs, fill in the predicted trajectory in O['spatial_edges']
    
    2. Process rewards: 
    Calculate reward for colliding with predicted future traj and add to the original reward, 
    same as calc_reward() function in crowd_sim_pred.py except the data are torch tensors
    '''
    def process_obs_rew(self, O, done, rews=0.):
        # O: robot_node: [nenv, 1, 7], spatial_edges: [nenv, observed_human_num, 2*(1+predict_steps)],temporal_edges: [nenv, 1, 2],
        # pos_mask: [nenv, max_human_num], pos_disp_mask: [nenv, max_human_num]
        # prepare inputs for pred_model
        # find humans' absolute positions
        human_pos = O['robot_node'][:, :, :2] + O['spatial_edges'][:, :, :2]

        if self.ring:
            finished = torch.as_tensor(done,device=self.device,dtype=torch.bool).reshape(-1)
            clear = finished[:,None]
            if 'slot_reset' in O:
                clear = clear | O['slot_reset'].bool()
            self.history.masked_fill_(clear[:,:,None,None],-999.)
            self.valid.masked_fill_(clear[:,:,None,None],False)
            visible = O['visible_masks'].bool()
            self.history[:,:,self.cursor] = torch.where(visible[...,None],human_pos,-999.)
            self.valid[:,:,self.cursor,0] = visible
            self.cursor = (self.cursor+1)%self.buffer_len
            indices = self.indices[self.cursor][::self.pred_interval]
            in_traj = self.history.index_select(2,indices)
            in_mask = self.valid.index_select(2,indices).float()
        else:
            self.traj_buffer.append(human_pos)
            self.mask_buffer.append(O['visible_masks'].unsqueeze(-1).clone())
            in_traj = torch.stack(list(self.traj_buffer)).permute(1,2,0,3)[:,:,::self.pred_interval]
            in_mask = torch.stack(list(self.mask_buffer)).permute(1,2,0,3).float()[:,:,::self.pred_interval]
        if 'gst_history' in O:
            in_traj,in_mask=O['gst_history'],O['gst_history_mask']
            if in_traj.shape[2]!=self.args.obs_seq_len:
                raise ValueError('Detector history does not match GST checkpoint')
        out_traj, out_mask = self.predict(in_traj,in_mask)
        out_mask = out_mask.bool()
        if (getattr(self.config.args, 'waffle_eval_episodes', 0) and
                ('obstacle_scan' in O or getattr(self.config.args, 'waffle_paper_policy_only', False))):
            self.venv.record_forecasts(human_pos, O['visible_masks'], in_traj, in_mask, out_traj, out_mask)
        if 'obstacle_scan' in O:
            mode = getattr(self.config.args, 'waffle_forecast_mode','gst')
            if mode == 'persistence':
                out_mask = torch.zeros_like(out_mask)
            elif mode == 'constant_velocity':
                from waffle_pi.forecast_metrics import constant_velocity
                out_traj = constant_velocity(in_traj, self.config.sim.predict_steps)
                out_mask = in_mask[:, :, -2:].bool().all(dim=2)

        # add penalties if the robot collides with predicted future pos of humans
        # deterministic reward, only uses mu_x, mu_y and a predefined radius
        # constant radius of each personal zone circle
        # [nenv, human_num, predict_steps]
        hr_dist_future = out_traj[:, :, :, :2] - O['robot_node'][:, :, :2].unsqueeze(1)
        # [nenv, human_num, predict_steps]
        collision_idx = torch.norm(hr_dist_future, dim=-1) < self.config.robot.radius + self.config.humans.radius

        # [1,1, predict_steps]
        # mask out invalid predictions
        # [nenv, human_num, predict_steps] AND [nenv, human_num, 1]
        collision_idx = torch.logical_and(collision_idx, out_mask)
        if getattr(self.config.args,'waffle_paper_policy_only',False):
            collision_idx = collision_idx & O['visible_masks'].bool().unsqueeze(-1)
        coefficients = self.coefficients  # 4, 8, 16, 32, 64

        # [1, 1, predict_steps]
        collision_penalties = self.config.reward.collision_penalty / coefficients

        # [nenv, human_num, predict_steps]
        reward_future = collision_idx.to(torch.float)*collision_penalties
        # [nenv, human_num, predict_steps] -> [nenv, human_num*predict_steps] -> [nenv,]
        # keep the values & discard indices
        reward_future, _ = torch.min(reward_future.reshape(self.num_envs, -1), dim=1)
        # print(reward_future)
        # seems that rews is on cpu
        if getattr(self.config, 'waffle_pi', False):
            reward_future = reward_future.masked_fill(finished, 0.)
        if getattr(self.config.args, 'waffle_paper_policy_only', False):
            from waffle_pi.paper_objective import forecast_reward
            reward_future = forecast_reward(collision_idx, finished, self.config.reward.collision_penalty)
        elif 'obstacle_scan' in O:
            # Weight the nearest valid forecast as in the paper, with a small
            # per-step cap so repeated uncertain predictions cannot dominate
            # the terminal success reward over the 90-second horizon.
            reward_future = bounded_forecast_cost(collision_idx, finished,
                                                  self.config.args.waffle_forecast_penalty)
        reward_future = reward_future.reshape(self.num_envs, 1)
        if (getattr(self.config.args,'waffle_paper_policy_only',False) and
                getattr(self.config.args,'waffle_eval_episodes',0) and
                torch.is_tensor(rews) and rews.numel()==self.num_envs):
            self.last_reward_terms={'base':rews.detach().reshape(self.num_envs).clone(),
                                    'forecast':reward_future.detach().reshape(self.num_envs).clone()}
        rews = rews + (reward_future.to(rews.device) if torch.is_tensor(rews) else reward_future.cpu().numpy())

        # get observation back to env
        robot_pos = O['robot_node'][:, :, :2].unsqueeze(1)

        # Translate to robot-centered coordinates with axes parallel to odometry.
        out_traj[:, :, :, :2] = out_traj[:, :, :, :2] - robot_pos

        # only take mu_x and mu_y
        forecast_valid = out_mask.squeeze(-1) & O['visible_masks'].bool()
        out_mask = out_mask.repeat(1, 1, self.config.sim.predict_steps * 2)
        new_spatial_edges = out_traj[:, :, :, :2].reshape(self.num_envs, self.max_human_num, -1)
        O['spatial_edges'][:, :, 2:] = torch.where(out_mask, new_spatial_edges, O['spatial_edges'][:, :, 2:])

        # sort all humans by distance to robot
        # [nenv, human_num]
        hr_dist_cur = torch.linalg.norm(O['spatial_edges'][:, :, :2], dim=-1)
        if self.ring:
            hr_dist_cur = hr_dist_cur.masked_fill(~O['visible_masks'].bool(),float('inf'))
        sorted_idx = torch.argsort(hr_dist_cur, dim=1)
        # sorted_idx = sorted_idx.unsqueeze(-1).repeat(1, 1, 2*(self.config.sim.predict_steps+1))
        O['spatial_edges'] = torch.gather(O['spatial_edges'], 1, sorted_idx.unsqueeze(-1).expand_as(O['spatial_edges']))
        if getattr(self.config, 'waffle_pi', False):
            O['visible_masks'] = torch.gather(O['visible_masks'], 1, sorted_idx)

        obs={'robot_node':O['robot_node'],
            'spatial_edges':O['spatial_edges'],
            'temporal_edges':O['temporal_edges'],
            'visible_masks':O['visible_masks'],
             'detected_human_num': O['detected_human_num'],

        }

        if 'obstacle_scan' in O:
            obs['obstacle_scan'] = O['obstacle_scan']
            obs['forecast_valid'] = torch.gather(forecast_valid, 1, sorted_idx).float()

        self.last_pos = human_pos.detach()
        self.step_counter = self.step_counter + 1
        if (getattr(self.config.args,'waffle_paper_policy_only',False) and
                getattr(self.config.args,'waffle_eval_episodes',0)):
            self.venv.record_policy_observations(obs)

        return obs, rews
