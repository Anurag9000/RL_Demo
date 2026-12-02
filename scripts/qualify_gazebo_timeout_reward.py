"""Isolated Gazebo/GST timeout reward probe with synthetic detections.

This is an integration qualification, not policy training or a benchmark. It
creates a new one-case profile and worker log directory; existing artifacts are
never overwritten. Configure the same Gazebo worker container environment as
for normal Waffle simulations before running.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from arguments import get_args
from crowd_nav.configs.config import Config
from gazebo_sim.vector_env import GazeboVecEnv, PerWorld
from rl.vec_env.vec_pretext_normalize import VecPretextNormalize
from waffle_pi.checkpoints import gst_checkpoint_identity
from waffle_pi.paper_objective import forecast_reward


class SyntheticDetector:
    """A fixed laser-frame detection; it is not a measurement of a person."""
    def __init__(self, *args):
        pass
    def reset(self):
        pass
    def detect(self, *args):
        return np.array([[.55, 0.]], dtype=np.float32)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,required=True)
    parser.add_argument('--source-profile',type=Path,required=True)
    parser.add_argument('--profile-out',type=Path,required=True)
    parser.add_argument('--worker-logs',type=Path,required=True)
    parser.add_argument('--result',type=Path,required=True)
    parser.add_argument('--hide-final-detection',action='store_true',
                        help='Inject loss of current visibility at timeout while retaining valid GST history')
    args=parser.parse_args()
    if any(p.exists() for p in (args.profile_out,args.worker_logs,args.result)):
        raise FileExistsError('Probe outputs must be new paths')
    p=json.loads(args.source_profile.read_text())
    case=next(x for x in p['scene']['scenarios'] if x.get('split')=='train')
    for human in case['humans']:
        human['speed']=0.
    case['id']='isolated-timeout-mechanism-probe'
    case['split']='train'
    p['scene']['scenarios']=[case]
    p['gazebo']['sim_no_return_clear']=False
    p['gazebo'].pop('detector_map_filter',None)
    with args.profile_out.open('x') as stream:
        json.dump(p,stream,indent=2,allow_nan=False)
    root=args.run_root
    worker=root/'build/waffle_gazebo_worker_signed_policy_v1'
    model=root/'upstream/turtlebot3_simulations/turtlebot3_gazebo/models/turtlebot3_waffle_pi/model.sdf'
    detector=root/'models/dr_spaam/ckpt_jrdb_ann_dr_spaam_e20.pth'
    options=get_args(['--no-cuda','--seed','43','--num-processes','1',
        '--waffle-pi','--waffle-native-action','--waffle-gazebo','--waffle-paper-policy-only',
        '--waffle-speed','.1','--waffle-angular-speed','.5',
        '--waffle-fidelity-profile',str(args.profile_out), '--waffle-detector-weights',str(detector),
        '--waffle-gazebo-model',str(model),'--waffle-gazebo-worker',str(worker),
        '--waffle-gazebo-logs',str(args.worker_logs),'--waffle-gazebo-detector-device','cpu'])
    cfg=Config(options)
    cfg.args=options
    cfg.training.device='cpu'
    # Override only after normal configuration checks, solely to reach the
    # boundary in a tiny test; production episode limits are not modified.
    cfg.env.time_limit=1.5
    if args.hide_final_detection:
        original_observe=PerWorld.observe
        def hide_terminal_observation(world):
            observation=original_observe(world)
            if world.steps==6:
                observation['visible_masks'][:]=False
            return observation
        PerWorld.observe=hide_terminal_observation
    venv=GazeboVecEnv(cfg,options,'cpu',detector_factory=SyntheticDetector)
    try:
        env=VecPretextNormalize(venv,config=cfg,ret=False,ob=False,gamma=options.gamma,test=False)
        env.reset()
        rows=[]
        for _ in range(6):
            _,reward,done,_=env.step(torch.zeros(1,2))
            rows.append({'outcome':int(venv.outcome[0]),'reward':float(reward[0])})
            if done[0]:
                break
        if not done[0] or int(venv.outcome[0])!=3 or venv.timeout_observation is None:
            raise RuntimeError('Probe did not reach the intended timeout')
        obs=venv.timeout_observation
        forecast,mask=env.predict(obs['gst_history'],obs['gst_history_mask'])
        separation=torch.linalg.vector_norm(forecast[:,:,:,:2]-obs['robot_node'][:,:,:2].unsqueeze(1),dim=-1)
        raw_overlap=(separation<cfg.robot.radius+cfg.humans.radius)&mask.bool()
        overlap=raw_overlap&obs['visible_masks'].bool().unsqueeze(-1)
        predicted=float(forecast_reward(overlap,torch.zeros(1,dtype=torch.bool),cfg.reward.collision_penalty)[0])
        base=2*(float(venv.last_goal_distance[0])-float(venv.last_goal_distance_after[0]))
        total=float(reward[0])
        if (not raw_overlap.any() or (predicted!=0 if args.hide_final_detection else predicted>=0)
                or abs(total-base-predicted)>1e-5):
            raise RuntimeError('Terminal forecast reward did not match the independent visibility-aware calculation')
        result=dict(schema='waffle_gazebo_timeout_probe_v1',
            note='Real Gazebo physics and GST; fixed synthetic detections and stationary simulated humans, not a navigation benchmark.',
            profile_sha256=hashlib.sha256(args.profile_out.read_bytes()).hexdigest(),
            worker_sha256=hashlib.sha256(worker.read_bytes()).hexdigest(),
            gst_identity=gst_checkpoint_identity(cfg.pred.model_dir),
            reward_contract=options.waffle_reward_contract,steps=rows,
            terminal_history_samples=int(obs['gst_history_mask'].sum()),
            hide_final_detection=args.hide_final_detection,terminal_visible=obs['visible_masks'].flatten().tolist(),
            forecast_valid=mask.flatten().tolist(),raw_forecast_overlap=raw_overlap.flatten().tolist(),
            forecast_overlap=overlap.flatten().tolist(),
            terminal_base=base,terminal_forecast=predicted,terminal_total=total)
        with args.result.open('x') as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
        print(json.dumps(result,indent=2,allow_nan=False))
    finally:
        venv.close()


if __name__=='__main__':
    main()
