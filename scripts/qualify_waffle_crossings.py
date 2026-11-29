"""Run a truth-assisted reference controller on the native Gazebo validation split."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from arguments import get_args
from crowd_nav.configs.config import Config
from gazebo_sim.vector_env import GazeboVecEnv
from waffle_pi.offline_metrics import publish_json, score_trace_directory


def reference_action(world):
    x, y, heading = world.state['truth']
    origin = np.array([x, y])
    delta = world.goal - origin
    bearing = math.atan2(delta[1], delta[0])
    error = math.atan2(math.sin(bearing-heading), math.cos(bearing-heading))
    turn = float(np.clip(1.5*error, -.42, .42))
    move = .09 if abs(error) < .20 else 0.
    # Look for people crossing the proposed short advance. The independent
    # scan gate still sees and authorizes the exact resulting command.
    times = np.arange(.25, 2.01, .25)
    humans = np.asarray(world.state['humans'])
    people = humans[None] + times[:, None, None]*world.human_velocity[None]
    advance = origin + times[:, None]*move*np.array([math.cos(heading), math.sin(heading)])
    clearance = np.linalg.norm(people-advance[:, None], axis=-1)-world.radius-world.cfg.robot.radius
    if np.any(clearance < .12):
        move = 0.
    return [math.atanh(move/.10), math.atanh(turn/.50)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=8)
    parser.add_argument('--seed', type=int, default=17501)
    cli = parser.parse_args()
    if cli.episodes < 1:
        parser.error('--episodes must be positive')
    root = cli.run_root.resolve(strict=True)
    cli.output.mkdir()
    paths = {'fidelity-profile':cli.profile,
             'gazebo-model':root/'upstream/turtlebot3_simulations/turtlebot3_gazebo/models/turtlebot3_waffle_pi/model.sdf',
             'gazebo-worker':root/'build/waffle_gazebo_worker_scan_values_20261129',
             'gazebo-logs':cli.output/'workers',
             'detector-weights':root/'models/dr_spaam/ckpt_jrdb_ann_dr_spaam_e20.pth'}
    n=min(8,cli.episodes)
    args=get_args(['--waffle-pi','--waffle-native-action','--waffle-gazebo',
        '--waffle-gazebo-detector-device','learner','--waffle-gazebo-timeout','120',
        '--waffle-eval-episodes',str(cli.episodes),'--waffle-scene-split','validation',
        '--waffle-eval-json',str(cli.output/'metrics.json'),'--num-processes',str(n),
        '--seed',str(cli.seed),*[v for key,path in paths.items() for v in ('--waffle-'+key,str(path))]])
    device=torch.device('cuda:0' if args.cuda else 'cpu')
    torch.set_num_threads(1)
    cfg=Config(args)
    env=GazeboVecEnv(cfg,args,device)
    rows=[]
    ticks=np.zeros(n,dtype=int)
    blocks=np.zeros(n,dtype=int)
    previous=env.eval_completed.copy()
    try:
        quotas=np.full(n,cli.episodes//n)
        quotas[:cli.episodes%n]+=1
        env.set_eval_quotas(quotas)
        env.reset()
        while len(rows)<cli.episodes:
            active=~env.eval_finished.copy()
            action=[reference_action(w) if active[i] else [0.,0.] for i,w in enumerate(env.worlds)]
            env.step(torch.as_tensor(action,device=device))
            ticks+=active
            blocks+=active & env.intervened.cpu().numpy()
            for i in np.flatnonzero(env.eval_completed>previous):
                rows.append(dict(scenario=env.last_scenario_ids[i],outcome=int(env.outcome[i]),
                                 gate_steps=int(blocks[i]),steps=int(ticks[i]),
                                 worker_contact=bool(env.last_worker_contact[i]),
                                 human_overlap=bool(env.last_human_overlap[i])))
                ticks[i]=blocks[i]=0
            previous=env.eval_completed.copy()
        trace_result=score_trace_directory(env.eval_trace_dir)
        if trace_result['trace_count']!=cli.episodes or not trace_result['all_online_parity']:
            raise RuntimeError('Reference traces failed verification')
        payload={'split':'validation','profile':str(cli.profile),'episodes':rows,
                 'successes':sum(x['outcome']==1 for x in rows),
                 'collisions':sum(x['outcome']==2 for x in rows),
                 'gate_fraction':sum(x['gate_steps'] for x in rows)/sum(x['steps'] for x in rows)}
        publish_json(cli.output/'metrics.json',payload)
        print(json.dumps(payload,indent=2))
    finally:
        env.close()


if __name__=='__main__':
    main()
