"""Exercise trainer recovery wiring with a deterministic fake environment."""
import json
import copy
import signal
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
 def set_env(self,env): self.env=env
 def set_epsilon(self,epsilon): self.epsilon=epsilon
class FakeRobot:
 def set_policy(self,p): self.policy=p
class FakeExplorer:
 stop=50
 interrupt_next=False
 interrupt_handler=None
 def __init__(self,env,robot,device,memory,gamma,target_policy):
  self.env=env;self.memory=memory;self.target_model=None
 def update_target_model(self,model): self.target_model=copy.deepcopy(model)
 def run_k_episodes(self,*args,**kwargs):
  index=self.env.scenarios.env.case_counter['train']
  if index>=self.stop: raise StopRun()
  self.env.scenarios.env.case_counter['train']+=1
  self.env.world.episode+=1
  self.memory.push((torch.tensor([float(index)]),torch.tensor([1.])))
  if FakeExplorer.interrupt_next:
   FakeExplorer.interrupt_next=False
   FakeExplorer.interrupt_handler(signal.SIGINT,None)
  return {'episodes':1,'successes':1,'collisions':0,'timeouts':0,'stored_episodes':1,'stored_transitions':1}

def fake_environment(*args,**kwargs):
 return FakeEnv(),FakeRobot(),NS(waffle_limits=NS(max_linear=.2,max_angular=.5),
                                robot=NS(radius=.25),env=NS(time_step=.5))

with tempfile.TemporaryDirectory() as directory:
 root=Path(directory); output=root/'experiments'/'resume-test'
 for rel in ('models/dr_spaam/ckpt_jrdb_ann_dr_spaam_e20.pth', 'build/waffle_gazebo_worker_avoidance_v1'):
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
  with patch.object(sys,'argv',argv+['--resume','--room-area-m2','10']):
   try: train.main()
   except ValueError as exc: assert 'configuration' in str(exc)
   else: raise AssertionError('changed room geometry accepted')
  with patch.dict('os.environ',{'SARL_TRAINING_IMAGE_ID':'sha256:'+'a'*64}):
   with patch.object(sys,'argv',argv+['--resume']):
    try: train.main()
    except ValueError as exc: assert 'configuration' in str(exc)
    else: raise AssertionError('changed simulator image accepted on resume')
  # Set up a valid RL checkpoint at the boundary before episode 1000.
  # This avoids 3000 imitation episodes while exercising main's RL branch.
  policy=FakePolicy(); target=copy.deepcopy(policy.model)
  with torch.no_grad():
   for parameter in target.parameters(): parameter.fill_(.125)
  optimizer=torch.optim.Adam(policy.model.parameters(),lr=.001)
  replay=train.ReplayMemory(100000)
  replay.push((torch.tensor([1.]),torch.tensor([1.])))
  env=FakeEnv(); env.scenarios.env.case_counter['train']=100; env.world.episode=100
  state=train.capture_checkpoint('reinforcement_learning',999,1,policy.model,optimizer,target,replay,env.scenarios,env.world,
                                last_validation_episode=0,
                                last_validation_record={'episode':0,'successes':100})
  state['config']=saved['config']; torch.save(state,output/'recovery.pt')
  train.append_training_outcome(output/'training_outcomes.jsonl',
      {'stage':'reinforcement_learning','episode':1001,'replay_size':3,
       'episodes':1,'successes':0,'collisions':1,'timeouts':0,
       'stored_episodes':1,'stored_transitions':1})
  FakeExplorer.stop=101
  # A deterministic optimizer step; target must update on episode 1000.
  def fake_batch(trainer,batches):
   trainer.optimizer.zero_grad(); loss=trainer.model(torch.ones(1,1)).sum(); loss.backward(); trainer.optimizer.step()
  with patch.object(train.Trainer,'optimize_batch',fake_batch), patch.object(train,'evaluate',side_effect=StopRun), patch.object(sys,'argv',argv+['--resume']):
   try: train.main()
   except StopRun: pass
   else: raise AssertionError('expected interruption before validation')
  boundary=torch.load(output/'recovery.pt',map_location='cpu',weights_only=False)
  assert boundary['stage']=='reinforcement_learning' and boundary['episode']==1000 and boundary['streak']==1
  assert boundary['case_counter']['train']==101 and len(boundary['memory'])==2
  assert len(boundary['optimizer']['state'])==2
  assert boundary['config']['training_schedule']['validation_episodes']==100
  assert [json.loads(line)['episode'] for line in (output/'training_outcomes.jsonl').read_text().splitlines()
          if json.loads(line)['stage']=='reinforcement_learning']==[1000]
  assert all(torch.equal(boundary['model'][key],boundary['target_model'][key]) for key in boundary['model'])
  good_metrics={'episodes':100,'successes':100,'collisions':0,'timeouts':0,'success_rate':1.,'collision_rate':0.}
  with patch.object(train,'evaluate',return_value=good_metrics), patch.object(sys,'argv',argv+['--resume']):
   try: train.main()
   except StopRun: pass
   else: raise AssertionError('expected interruption after validation')
  boundary=torch.load(output/'recovery.pt',map_location='cpu',weights_only=False)
  assert boundary['episode']==1000 and boundary['last_validation_episode']==1000
  assert boundary['streak']==2 and boundary['last_validation_record']['successes']==100
  metrics=[json.loads(line) for line in (output/'validation.jsonl').read_text().splitlines()]
  assert [row['episode'] for row in metrics]==[0,1000]
  # Repeated interruption at the same boundary must skip reevaluation and
  # preserve the one-pass streak rather than counting episode 1000 twice.
  with patch.object(train,'evaluate',side_effect=AssertionError('duplicate validation')), patch.object(sys,'argv',argv+['--resume']):
   try: train.main()
   except StopRun: pass
   else: raise AssertionError('expected repeated interruption after skipped validation')
  boundary=torch.load(output/'recovery.pt',map_location='cpu',weights_only=False)
  metrics=[json.loads(line) for line in (output/'validation.jsonl').read_text().splitlines()]
  assert boundary['last_validation_episode']==1000 and boundary['streak']==2
  assert [row['episode'] for row in metrics]==[0,1000]
  final_state=train.capture_checkpoint('reinforcement_learning',1001,3,
      policy.model,optimizer,target,replay,env.scenarios,env.world,
      last_validation_episode=1000,
      last_validation_record={**good_metrics,'episode':1000})
  final_state['config']=boundary['config']; torch.save(final_state,output/'recovery.pt')
  def heldout_evaluation(fake_env,fake_robot,fake_policy,episodes,phase='val',first_case=None):
   assert episodes==500 and phase=='test'
   assert first_case==heldout_evaluation.calls*500
   heldout_evaluation.calls+=1
   ids=['paper-test-'+str(i) for i in range(first_case,first_case+episodes)]
   return {'phase':phase,'episodes':episodes,'successes':90,'collisions':10,
           'timeouts':400,'success_rate':.18,'collision_rate':.02,'scenario_ids':ids,
           'scenario_generation_seeds':list(range(1000+first_case,1000+first_case+episodes))}
  heldout_evaluation.calls=0
  with patch.object(train,'evaluate',side_effect=heldout_evaluation), patch.object(sys,'argv',argv+['--resume']):
   train.main()
  heldout=json.loads((output/'heldout_test.json').read_text())
  assert heldout['phase']=='test' and heldout['episodes']==1000
  assert len(heldout['scenario_ids'])==1000 and len(set(heldout['scenario_ids']))==1000
  assert len(heldout['scenario_generation_seeds'])==1000
  assert len(set(heldout['scenario_generation_seeds']))==1000
  assert len(heldout['scenario_seed_banks'])==2
  assert [bank['episodes'] for bank in heldout['scenario_seed_banks']]==[500,500]
  assert heldout['seed']==457 and heldout['training_room_area_m2']==5.
  final_manifest=json.loads((output/'manifest.json').read_text())
  assert final_manifest['heldout_test_status']=='completed'
  assert heldout['evaluation_protocol']=='sarl_two_disjoint_500_case_test_banks_v2'
  assert heldout['run_identity_sha256']==final_manifest['run_identity_sha256']
  assert heldout['source_file_sha256']==final_manifest['source_file_sha256']
  assert heldout['converged_model_sha256']==final_manifest['converged_model_sha256']
  assert heldout['converged_model_sha256']==train.file_digests(
      {'converged_model':output/'converged_model.pt'})['converged_model']
 # SIGINT is handled cooperatively: complete the current episode, persist that
 # boundary, and return a resumable run instead of terminating in the rollout.
 signal_output=root/'experiments'/'signal-test'
 signal_argv=['train_sarl','--run-root',str(root),'--output',str(signal_output),
              '--device','cpu','--backend','gazebo']
 FakeExplorer.stop=1; FakeExplorer.interrupt_next=True
 handlers={}
 def fake_signal(signum, handler):
  if callable(handler): FakeExplorer.interrupt_handler=handler
  return signal.SIG_DFL
 with patch.object(train,'environment',fake_environment), patch.object(train,'policy_for',lambda *args:FakePolicy()), \
      patch.object(train,'WaffleORCA',lambda *args:object()), patch.object(train,'Explorer',FakeExplorer), \
      patch.object(train.signal,'signal',side_effect=fake_signal), patch.object(sys,'argv',signal_argv):
  train.main()
 boundary=torch.load(signal_output/'recovery.pt',map_location='cpu',weights_only=False)
 assert boundary['stage']=='imitation_data' and boundary['episode']==1
 assert boundary['case_counter']['train']==1 and len(boundary['memory'])==1
 assert json.loads((signal_output/'manifest.json').read_text())['status']=='interrupted_resumable'
print('PASS trainer interruption, resume, replay/counter continuity and config rejection')
print('PASS RL boundary restores target, optimizer, counters and distinct validation progress')
print('PASS converged checkpoint records two disjoint 500-case held-out seed banks')
print('PASS SIGINT waits for an episode boundary and saves resumable state')
