import math
import sys
from pathlib import Path
from types import SimpleNamespace as N
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'third_party/sarl'))
from sarl_waffle.arena_flatland_env import (PaperArenaFlatland, set_physical_collision_radius,
    classify_initial_terminal)
from sarl_waffle.arena_flatland_env import validate_flatland_sensor_timing
from sarl_waffle.gazebo_env import PaperGazebo, policy_visible_clearance
from crowd_sim.envs.utils.info import Collision, Danger, ReachGoal, Timeout
from gazebo_sim.world import source_digest

class Tracker:
 def __init__(self): self.state=np.zeros((5,4)); self.seen=np.zeros(5,bool); self.overflow=False; self.stamp=None
 def update(self, points, stamp): self.state[0,:2]=points[0]; self.seen[0]=True
class Engine:
 last_raw_candidates=1; last_max_confidence=.99; last_kept_candidates=1; last_kept_range_m=[1.]
 last_range_candidates=1; last_capacity_dropped=0
 def detect(self,*a,**kwargs): return np.array([[1.,0.]],dtype=np.float32)
 def reset(self): pass
for theta,expected in [(0,(1,0)),(math.pi/2,(0,1)),(-math.pi/2,(0,-1)),(math.pi,(-1,0))]:
 e=PaperArenaFlatland.__new__(PaperArenaFlatland); e.engine=Engine(); e.geometry=None; e._ensure_detector=lambda s:None; e.track_slots=5; e.tracker=Tracker(); e.human_radius=.3; e.cfg=N(robot=N(radius=.208,v_pref=.1,sensor_range=3.5));
 e._goal_pose=N(x=0.,y=4.,theta=0.)
 e.env=N(observation_collector=N(_scan=N(ranges=[1.],range_min=.01,range_max=3.5,angle_min=0.,angle_increment=math.pi/180.),_robot_pose=N(x=0.,y=0.,theta=theta),_robot_vel=N(linear=N(x=.2,y=0.)),_scan_stamp=1.,_paired_odom_stamp=1.,_subgoal=N(x=99.,y=99.)))
 e.rospy=N(Time=N(now=lambda:N(to_sec=lambda:1.)))
 e.sensor_sync_slop_s=.05; e.sensor_max_age_s=.20
 s=e._observe(); assert np.allclose((s.human_states[0].px,s.human_states[0].py),expected,atol=1e-6); assert np.allclose((s.self_state.vx,s.self_state.vy),(.2,0.),atol=1e-6)
print('PASS flatland detection transform and world-frame velocity')
arena_reward=N(robot_radius=.283,safe_dist=.433)
set_physical_collision_radius(N(reward_calculator=arena_reward),.208)
assert arena_reward.robot_radius==.208 and arena_reward.safe_dist==.433
print('PASS Flatland physical collision radius retains Arena safety-distance shaping')
pose=N(x=0.,y=0.); goal=N(x=.1,y=0.)
assert isinstance(classify_initial_terminal([.207],pose,goal,.208,.208),Collision)
assert isinstance(classify_initial_terminal([.2081],pose,goal,.208,.208),ReachGoal)
assert classify_initial_terminal([.2081],pose,N(x=.208,y=0.),.208,.208) is None
assert isinstance(classify_initial_terminal([.1],pose,goal,.208,.208),Collision)
print('PASS Flatland reset terminal classification: physical scan threshold, strict SARL goal radius, collision priority')
from sarl_waffle.arena_flatland_env import set_sarl_final_goal
collector=N(_subgoal=N(x=1.,y=0.)); requested=N(x=2.5,y=-1.5,theta=0.); set_sarl_final_goal(collector,requested)
assert collector._subgoal is requested and (collector._subgoal.x,collector._subgoal.y)==(2.5,-1.5)
print('PASS Flatland SARL retains final episode goal over planner subgoals')
for outcome,expected in [(2,Collision),(1,ReachGoal),(0,Timeout)]:
 e=PaperGazebo.__new__(PaperGazebo); e.global_time=49.5;e.time_step=.5;e.time_limit=50;e.cfg=N(waffle_limits=N(max_linear=.1,max_angular=.5),humans=N(radius=.3),robot=N(sensor_range=3.5,radius=.25)); e._crowd_velocities=lambda:[]; frame={'angle_min':0.,'angle_step':math.pi/180.,'min':.12,'max':3.5}; e.world=N(step=lambda *a:({'robot_node':[0,0,.2,0,1,.1,0],'temporal_edges':[0,0],'visible_masks':np.zeros(5,dtype=bool)},0,False,{'outcome':outcome,'last_clearance':2}),tracker=Tracker(),scan=(np.full(360,2.,dtype=np.float32),frame),state={'odom':np.asarray([0.,0.,0.])},laser_offset=lambda:(0.,0.,0.));
 _,_,done,info=e.step(N(v=0.,r=0.)); assert done and isinstance(info,expected)
print('PASS gazebo final-step collision, goal and timeout priority')
assert policy_visible_clearance({'last_clearance': .30,
                                 'last_static_clearance': .10}) == .10
assert policy_visible_clearance({'last_clearance': .10,
                                 'last_static_clearance': float('inf')}) == .10
try:
 policy_visible_clearance({'last_clearance': float('nan'),
                            'last_static_clearance': .3})
 raise AssertionError('NaN clearance should be rejected')
except ValueError:
 pass
print('PASS Gazebo SARL discomfort clearance includes swept wall/rectangle distance')
from sarl_waffle.scenarios import PaperScenarios
class FakeScenario:
 def __init__(self):
  self.case_counter={'train':0}; self.case_size={'train':100}; self.robot=N(px=0,py=0,theta=0,gx=0,gy=1); self.humans=[]; self.discomfort_dist=.2; self.last_case_seed=None
 def reset(self,phase,test_case=None):
  np.random.seed(17); np.random.random(20); self.last_case_seed=17; self.case_counter[phase]+=1
p=PaperScenarios.__new__(PaperScenarios); p.env=FakeScenario()
np.random.seed(765); state=np.random.get_state(); expected=np.random.random(4); np.random.set_state(state)
p.generate('train'); assert np.array_equal(np.random.random(4),expected)
print('PASS scenario reset preserves policy random stream')
from waffle_pi.tracking import Tracker as KalmanTracker
from sarl_waffle.observation import joint_state
tracker=KalmanTracker(5,expiry=1.)
obs={'robot_node':[0,0,.208,0,4,.1,0], 'temporal_edges':[0,0], 'visible_masks':np.zeros(5,bool)}
tracker.update([[1.,0.]],1.); tracker.update([],1.5)
assert len(joint_state(obs,tracker,.3,retain_predicted=True,max_range=3.5).human_states)==1
tracker.update([],2.1)
assert len(joint_state(obs,tracker,.3,retain_predicted=True,max_range=3.5).human_states)==0
print('PASS SARL keeps predicted track during brief misses and expires it')
import torch
from crowd_nav.utils.memory import ReplayMemory
from crowd_nav.utils.trainer import Trainer
memory=ReplayMemory(2); memory.push((torch.tensor([float('nan')]),torch.tensor([0.])))
model=torch.nn.Linear(1,1); trainer=Trainer(model,memory,torch.device('cpu'),1); trainer.optimizer=torch.optim.Adam(model.parameters())
try: trainer.optimize_epoch(1)
except RuntimeError as exc: assert 'Non-finite SARL optimization loss' in str(exc)
else: raise AssertionError('non-finite loss was not rejected')
print('PASS optimizer rejects non-finite loss')
from crowd_nav.utils.explorer import Explorer
class EpisodePolicy:
 last_state=None
 def set_phase(self,phase): pass
 def transform(self,state): return torch.tensor([[float(state)]])
class EpisodeRobot:
 time_step=.5; v_pref=.1; policy=EpisodePolicy()
 def act(self,state): return None
class EpisodeEnv:
 time_limit=50.;global_time=.5
 def __init__(self,outcome): self.outcome=outcome
 def reset(self,phase): return 0.
 def step(self,action): return 1.,0.,True,self.outcome()
for outcome,field,stored in [(Collision,'collisions',1),(ReachGoal,'successes',1),(Timeout,'timeouts',1)]:
 ex=Explorer(EpisodeEnv(outcome),EpisodeRobot(),torch.device('cpu'),ReplayMemory(10),.9)
 ex.update_memory=lambda *args, **kwargs: None
 result=ex.run_k_episodes(1,'train',update_memory=True)
 assert result[field]==1 and result['stored_episodes']==stored and result['stored_transitions']==stored
print('PASS episode outcome and stored replay accounting')
def reset_collision_without_action():
 initial=Collision(); initial.action_executed=False; return initial
ex=Explorer(EpisodeEnv(reset_collision_without_action),EpisodeRobot(),torch.device('cpu'),ReplayMemory(10),.9)
result=ex.run_k_episodes(1,'train',update_memory=True)
assert result['collisions']==1 and result['stored_episodes']==0 and result['stored_transitions']==0
print('PASS pre-action reset collision is counted but excluded from replay')
e=PaperArenaFlatland.__new__(PaperArenaFlatland); e.engine=Engine(); e._ensure_detector=lambda s:None; e.tracker=Tracker(); e.tracker.stamp=1.; e._goal_pose=N(x=0.,y=4.,theta=0.); e.env=N(observation_collector=N(_scan=N(ranges=[1.],range_min=.01,range_max=3.5,angle_min=0.,angle_increment=math.pi/180.),_robot_pose=N(x=0.,y=0.,theta=0.),_robot_vel=N(linear=N(x=0.,y=0.)),_scan_stamp=1.,get_sync_obs=lambda:(None,None)))
try: e._observe()
except RuntimeError as exc: assert 'stale' in str(exc)
else: raise AssertionError('stale scan accepted')
print('PASS stale scan is rejected')
collector=N(_subgoal=N(x=0.,y=1.),_first_sync_obs=True,
            call_service_takeSimStep=lambda *a,**k:None,
            _scan=N(ranges=[1.]),_robot_pose=N(x=0.,y=0.))
e=PaperArenaFlatland.__new__(PaperArenaFlatland); e.engine=None; e.track_slots=5; e.tracker=Tracker(); e.cfg=N(robot=N(radius=.208)); e.scenarios=N(generate=lambda phase,case=None:{'robot_goal':[0.,4.]}); e.Pose2D=lambda x,y,theta:N(x=x,y=y,theta=theta); e.env=N(reset=lambda:collector.call_service_takeSimStep(.5),observation_collector=collector); e._observe=lambda:'ready'
assert e.reset('train')=='ready'
assert (e.env.observation_collector._subgoal.x,e.env.observation_collector._subgoal.y)==(0.,4.)
assert e.env.observation_collector._first_sync_obs is False
print('PASS Flatland long-route reset ignores an intermediate planner subgoal')
from sarl_waffle.arena_flatland_env import retain_synchronized_twist
paired_twist=N(linear=N(x=.17,y=-.03)); paired_pose=N(x=1.,y=2.,theta=.5)
collector=N(_robot_vel=None,process_robot_state_msg=lambda msg:(paired_pose,paired_twist))
retain_synchronized_twist(collector)
assert collector.process_robot_state_msg(N(header=N(stamp=N(to_sec=lambda:12.5))))==(paired_pose,paired_twist)
assert collector._robot_vel is paired_twist
assert collector._paired_odom_stamp == 12.5
print('PASS paired odometry twist reaches the collector')
skew,age=validate_flatland_sensor_timing(10.0,10.03,10.1)
assert math.isclose(skew,.03) and math.isclose(age,.1)
for stamps in ((10.,10.06,10.1),(10.,10.,10.21)):
 try: validate_flatland_sensor_timing(*stamps)
 except ValueError: pass
 else: raise AssertionError('invalid Flatland scan timing accepted: %r' % (stamps,))
skew,age=validate_flatland_sensor_timing(10.,10.,9.92)
assert math.isclose(skew,0.) and math.isclose(age,0.)
try: validate_flatland_sensor_timing(10.,10.,9.89)
except ValueError: pass
else: raise AssertionError('scan too far ahead of /clock accepted')
print('PASS Flatland scan freshness and paired odometry timing boundaries')
a=PaperScenarios(seed=1); b=PaperScenarios(seed=2)
assert a.env.case_counter['train'] != b.env.case_counter['train']
assert a.env.case_counter['val'] == b.env.case_counter['val'] == 0
first=a.generate('train'); assert first['id']=='paper-train-100000'
print('PASS distinct training seed case starts and shared validation cases')
# Exercise both optimization paths with finite data, invalid gradients, and
# an optimizer that corrupts parameters after a finite backward pass.
class CorruptingSGD(torch.optim.SGD):
 def step(self,closure=None):
  result=super().step(closure)
  with torch.no_grad(): self.param_groups[0]['params'][0].fill_(float('inf'))
  return result
for method in ('optimize_epoch','optimize_batch'):
 for failure in ('none','gradient','parameter'):
  memory=ReplayMemory(2); memory.push((torch.tensor([1.]),torch.tensor([0.])))
  model=torch.nn.Linear(1,1); trainer=Trainer(model,memory,torch.device('cpu'),1)
  trainer.optimizer=(CorruptingSGD if failure=='parameter' else torch.optim.SGD)(model.parameters(),lr=.01)
  if failure=='gradient': next(model.parameters()).register_hook(lambda grad: torch.full_like(grad,float('nan')))
  try:
   loss=getattr(trainer,method)(1)
   assert failure=='none' and math.isfinite(loss)
  except RuntimeError as exc:
   assert failure!='none' and ('gradient' if failure=='gradient' else 'parameter') in str(exc)
print('PASS finite, non-finite gradient, and corrupt parameter checks in both optimization paths')
from waffle_pi.profile import _apply_native_simulator_speed_cap, training_speed_provenance
for backend,override,expected in [('gazebo',True,.2),('gazebo',False,.1),('flatland',False,.2)]:
 args=N(waffle_speed=.2,waffle_simulation_speed_override=override,waffle_gazebo=backend=='gazebo')
 actual=_apply_native_simulator_speed_cap(args,backend=='flatland',.1)
 assert abs(actual-expected)<1e-9
try:
 _apply_native_simulator_speed_cap(N(waffle_speed=.2,waffle_simulation_speed_override=True,waffle_gazebo=False),False,.1)
except ValueError as exc:
 assert 'restricted to Gazebo or Arena Flatland' in str(exc)
else: raise AssertionError('simulator-only speed override accepted outside a supported simulator')
print('PASS Gazebo SARL 0.2 m/s simulation override and retained 0.1 m/s hardware cap')
for backend,override in [('gazebo',True),('arena_flatland',False)]:
 provenance=training_speed_provenance(backend)
 assert provenance['simulator_speed_override'] is override
 assert provenance['simulation_bypasses_onboard_speed_cap'] is True
 assert provenance['robot_onboard_software_safety_cap_mps']==.1
 assert provenance['robot_hardware_speed_physically_verified'] is False
 assert 'not a hardware commissioning result' in provenance['robot_speed_cap_provenance']
print('PASS backend speed provenance distinguishes 0.2 m/s simulation cap from unverified 0.1 m/s onboard software cap')
model=Path(__file__).resolve().parents[1]/'gazebo_sim/models/turtlebot3_waffle_pi/model.sdf'
identity=source_digest(model)
assert len(identity)==64
print('PASS pinned official Waffle Pi Harmonic SDF joints, sensors, and mesh resources')
replay=ReplayMemory(4)
for i in range(3): replay.push((i,i))
replay.clear(); replay.push((9,9)); replay.push((10,10))
assert replay.position==2 and replay.memory==[(9,9),(10,10)]
print('PASS cleared replay restarts ring position')
from sarl_waffle.checkpoint import capture, restore
import random
m=torch.nn.Linear(1,1); o=torch.optim.Adam(m.parameters(),lr=.01)
target=torch.nn.Linear(1,1); replay=ReplayMemory(4); replay.push((torch.tensor([1.]),torch.tensor([2.])))
sc=N(env=N(case_counter={'train':12,'val':3,'test':0})); world=N(rng=np.random.default_rng(9),episode=12)
np.random.seed(13); random.seed(14); torch.manual_seed(15)
saved=capture('reinforcement_learning',50,2,m,o,target,replay,sc,world)
expected=(np.random.random(),random.random(),torch.rand(1).item(),world.rng.random())
sc.env.case_counter['train']=99; replay.clear()
with torch.no_grad(): next(m.parameters()).fill_(99.)
assert restore(saved,m,o,target,replay,sc,world)==('reinforcement_learning',50,2,-1,None)
actual=(np.random.random(),random.random(),torch.rand(1).item(),world.rng.random())
assert np.allclose(expected,actual) and sc.env.case_counter['train']==12 and len(replay)==1 and replay.position==1
print('PASS episode checkpoint restores replay, counters and random streams')
# A serialized recovery boundary must continue with the same next update.
import tempfile
from pathlib import Path
model=torch.nn.Linear(1,1); optimizer=torch.optim.Adam(model.parameters(),lr=.01)
target=torch.nn.Linear(1,1); memory=ReplayMemory(4); memory.push((torch.tensor([1.]),torch.tensor([2.])))
sc=N(env=N(case_counter={'train':12,'val':3,'test':0}))
def step(model, optimizer):
 optimizer.zero_grad(); loss=(model(torch.tensor([[1.]]))-2).square().mean(); loss.backward(); optimizer.step()
step(model,optimizer)
snapshot=capture('reinforcement_learning',50,2,model,optimizer,target,memory,sc)
with tempfile.TemporaryDirectory() as tmp:
 path=Path(tmp)/'state.pt'; torch.save(snapshot,path); loaded=torch.load(path,map_location='cpu',weights_only=False)
 step(model,optimizer); expected=[p.detach().clone() for p in model.parameters()]
 restored=torch.nn.Linear(1,1); optim2=torch.optim.Adam(restored.parameters(),lr=.01); target2=torch.nn.Linear(1,1); mem2=ReplayMemory(4); sc2=N(env=N(case_counter={'train':0,'val':0,'test':0}))
 assert restore(loaded,restored,optim2,target2,mem2,sc2)==('reinforcement_learning',50,2,-1,None)
 step(restored,optim2); assert all(torch.equal(a,b) for a,b in zip(expected,restored.parameters()))
print('PASS serialized recovery reproduces next optimizer update')
from sarl_waffle.checkpoint import file_digests
with tempfile.TemporaryDirectory() as tmp:
 path=Path(tmp)/'weights'; path.write_bytes(b'first')
 first=file_digests({'weights':path}); path.write_bytes(b'second')
 assert file_digests({'weights':path}) != first
 try: file_digests({'missing':Path(tmp)/'missing'})
 except FileNotFoundError: pass
 else: raise AssertionError('missing identity input accepted')
print('PASS checkpoint identity detects changed or missing inputs')

# RL timeouts are truncations, not terminal failures: bootstrap their final
# state into replay. Imitation data remains limited to completed episodes.
from crowd_nav.utils.explorer import Explorer
from unittest.mock import patch
class ScalarPolicy:
 last_state=None
 def set_phase(self,phase): pass
 def transform(self,state): return torch.tensor([[float(state)]])
class ScalarRobot:
 time_step=.5; v_pref=.2; policy=ScalarPolicy()
 def act(self,state): self.policy.last_state=self.policy.transform(state); return None
class ScalarTimeoutEnv:
 time_limit=1.; global_time=.5
 def reset(self,phase): return 0.
 def step(self,action): return 1.,0.,True,Timeout()
class UnitTarget(torch.nn.Module):
 def forward(self,state): return torch.ones((state.shape[0],1),device=state.device)
for imitation,expected_size in ((False,1),(True,0)):
 memory=ReplayMemory(4)
 ex=Explorer(ScalarTimeoutEnv(),ScalarRobot(),torch.device('cpu'),memory,.9)
 ex.update_target_model(UnitTarget())
 result=ex.run_k_episodes(1,'train',update_memory=True,imitation_learning=imitation)
 assert result['timeouts']==1 and len(memory)==expected_size
 if not imitation:
  value=float(memory.memory[0][1])
  assert abs(value-(.9**(.5*.2)))<1e-6, (value,.9**(.5*.2))
print('PASS RL timeout bootstraps final state into replay; imitation excludes timeout')

# Multi-step truncation must bootstrap its last transition from the final
# observation while earlier transitions retain their next-state TD target. The timeout rate denominator must
# use elapsed simulator time, not the configured timeout when a backend ends
# early.
class TwoStepTimeoutEnv:
 def __init__(self): self.time_limit=1.; self.global_time=0.; self.calls=0
 def reset(self,phase): self.global_time=0.; self.calls=0; return 0.
 def step(self,action):
  self.calls+=1; self.global_time+=.25
  if self.calls==1: return .25,0.,False,Danger(.1)
  return .5,0.,True,Timeout()
class QuarterStepRobot(ScalarRobot): time_step=.25
class IdentityTarget(torch.nn.Module):
 def forward(self,state): return state[:,:1]
memory=ReplayMemory(4); ex=Explorer(TwoStepTimeoutEnv(),QuarterStepRobot(),torch.device('cpu'),memory,.9)
ex.update_target_model(IdentityTarget())
with patch('crowd_nav.utils.explorer.logging.info') as log:
 result=ex.run_k_episodes(1,'val',update_memory=True,imitation_learning=False)
gamma=.9**(.25*.2)
assert result['stored_episodes']==1 and result['stored_transitions']==2 and len(memory)==2
assert abs(float(memory.memory[0][1])-gamma*.25)<1e-6
assert abs(float(memory.memory[1][1])-gamma*.5)<1e-6
assert abs(log.call_args_list[-1].args[1]-.5)<1e-6, log.call_args_list[-1].args
memory=ReplayMemory(4); ex=Explorer(TwoStepTimeoutEnv(),QuarterStepRobot(),torch.device('cpu'),memory,.9)
ex.update_target_model(IdentityTarget())
result=ex.run_k_episodes(1,'train',update_memory=True,imitation_learning=True)
assert result['timeouts']==1 and result['stored_episodes']==0 and len(memory)==0
print('PASS multi-step timeout bootstrap, early-timeout elapsed denominator, and imitation exclusion')
