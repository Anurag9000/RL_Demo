import runpy,sys
from gazebo_sim.vector_env import PerWorld
original=PerWorld.observe
probe={'injected':0,'observed_faults':0}
def observe(self):
 inject=self.steps==5 and not probe['injected']
 if inject:self.points=None;probe['injected']+=1
 result=original(self)
 if inject:probe['observed_faults']=self.observation_faults
 return result
PerWorld.observe=observe
sys.argv[0]='train.py'
try:runpy.run_path('train.py',run_name='__main__')
finally:print('TERMINAL_FAULT_PROBE',probe,flush=True)
