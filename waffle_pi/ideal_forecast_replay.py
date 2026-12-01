"""Construct causal, idealized delayed human histories from truth traces."""
import numpy as np


def delayed_history(humans,times,decision_index,delay,history_length=5,dt=.25):
    humans=np.asarray(humans,dtype=np.float64);times=np.asarray(times,dtype=np.float64)
    if (humans.ndim!=3 or humans.shape[2]!=2 or len(times)!=len(humans)
            or not np.isfinite(humans).all() or not np.isfinite(times).all()
            or np.any(np.diff(times)<=0) or not 0<=decision_index<len(times)
            or not np.isfinite(delay) or delay<0 or not np.isfinite(dt) or dt<=0
            or history_length<1):
        raise ValueError('Invalid delayed-history inputs')
    stamp=times[decision_index]-delay
    targets=stamp-np.arange(history_length-1,-1,-1)*dt
    if targets[0]<times[0]-1e-9 or targets[-1]>times[decision_index]+1e-9:
        raise ValueError('Insufficient causal history')
    out=np.empty((humans.shape[1],history_length,2),dtype=np.float32)
    for person in range(humans.shape[1]):
        for axis in range(2):
            out[person,:,axis]=np.interp(targets,times[:decision_index+1],humans[:decision_index+1,person,axis])
    return out,stamp
