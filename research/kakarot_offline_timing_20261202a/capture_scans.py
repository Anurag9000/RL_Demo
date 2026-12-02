import runpy,sys,numpy as np
from pathlib import Path
from waffle_pi import static_background
original=static_background.filter_scan
scans=[];stamps=[]
def capture(raw,frame,*args,**kwargs):
 result=original(raw,frame,*args,**kwargs)
 scans.append(result.copy());stamps.append(float(frame['stamp']))
 return result
static_background.filter_scan=capture
sys.argv[0]='train.py'
runpy.run_path('train.py',run_name='__main__')
path=Path('/home/rl-group4/waffle_runs/RL_Demo-20261126T161914Z/research/map_filtered_scans_20261202a.npz')
with path.open('xb') as f:np.savez_compressed(f,scans=np.asarray(scans),stamps=np.asarray(stamps),range_min=np.asarray(.12),range_max=np.asarray(3.5),angle_min=np.asarray(0.),angle_increment=np.asarray(2*np.pi/360))
print('SAVED_FILTERED_SCANS',len(scans),flush=True)
