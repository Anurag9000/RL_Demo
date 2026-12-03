"""Exercise trainer recovery wiring with a deterministic fake environment."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import train_sarl_waffle as train

class StopRun(Exception): pass
class FakeEnv:
 def __init__(self):
  self.scenarios=NS(env=NS(case_counter={'train':0,'val':0,'test':0}))
  self.world=NS(rng=np.random.default_rng(10),episode=0)
 def close(self): pass
class FakePolicy:
 def __init__(self): self.model=torch.nn.Linear(1,1); self.gamma=.9
 def get_model(self): return self.model
class FakeRobot:
 def set_policy(self,p): self.policy=p
class FakeExplorer:
 stop=50
 def __init__(self,env,robot,device,memory,gamma,target_policy):
  self.env=env;self.memory=memory;self.target_model=None
 def run_k_episodes(self,*args,**kwargs):
  index=self.env.scenarios.env.case_counter['train']
  if index>=self.stop: raise StopRun()
  self.env.scenarios.env.case_counter['train']+=1
  self.env.world.episode+=1
  self.memory.push((torch.tensor([float(index)]),torch.tensor([1.])))
  return {'episodes':1,'successes':1,'collisions':0,'timeouts':0,'stored_episodes':1,'stored_transitions':1}

def fake_environment(*args,**kwargs):
 return FakeEnv(),FakeRobot(),NS(waffle_limits=NS(max_linear=.1,max_angular=.5),env=NS(time_step=.5))

with tempfile.TemporaryDirectory() as directory:
 root=Path(directory); output=root/'experiments'/'resume-test'
 for rel in ('models/dr_spaam/ckpt_jrdb_ann_dr_spaam_e20.pth', 'build/waffle_gazebo_worker_avoidance_v1',
             'upstream/turtlebot3_simulations/turtlebot3_gazebo/models/turtlebot3_waffle_pi/model.sdf'):
  p=root/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'test-only')
 argv=['train_sarl','--run-root',str(root),'--output',str(output),'--device','cpu','--backend','gazebo']
 with patch.object(train,'environment',fake_environment), patch.object(train,'policy_for',lambda *args:FakePolicy()), patch.object(train,'WaffleORCA',lambda *args:object()), patch.object(train,'Explorer',FakeExplorer), patch.object(sys,'argv',argv):
  try: train.main()
  except StopRun: pass
  else: raise AssertionError('fake interruption not raised')
  saved=torch.load(output/'recovery.pt',map_location='cpu',weights_only=False)
  assert saved['stage']=='imitation_data' and saved['episode']==50 and len(saved['memory'])==50
  assert saved['case_counter']['train']==50 and saved['backend_episode']==50
  FakeExplorer.stop=100
  with patch.object(sys,'argv',argv+['--resume']):
   try: train.main()
   except StopRun: pass
   else: raise AssertionError('fake second interruption not raised')
  saved=torch.load(output/'recovery.pt',map_location='cpu',weights_only=False)
  assert saved['episode']==100 and len(saved['memory'])==100 and saved['case_counter']['train']==100
  events=[json.loads(line) for line in (output/'training_outcomes.jsonl').read_text().splitlines()]
  assert [event['episode'] for event in events]==list(range(1,101))
  with patch.object(sys,'argv',argv+['--resume','--human-speed','0.3']):
   try: train.main()
   except ValueError as exc: assert 'configuration' in str(exc)
   else: raise AssertionError('changed configuration accepted')
print('PASS trainer interruption, resume, replay/counter continuity and config rejection')
