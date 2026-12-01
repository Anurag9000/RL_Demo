"""Offline comparison of timestamp alignment; never used for policy commands."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def compare_time_alignment(data, human_truth, policy_dt, match_distance=.5):
    samples=np.asarray(data['observation_samples'],dtype=float)
    position=np.asarray(data['observed_positions'],dtype=float)
    visible=np.asarray(data['observed_visible'],dtype=bool)
    predictions=np.asarray(data['gst_forecasts'],dtype=float)
    valid=np.asarray(data['gst_forecast_valid'],dtype=bool)
    truth=np.asarray(human_truth,dtype=float)
    if not np.isfinite(policy_dt) or policy_dt<=0 or not np.isfinite(match_distance) or match_distance<=0:
        raise ValueError('Invalid forecast comparison interval or matching threshold')
    sums={'matched_forecasts':0,'raw_ade_sum_m':0.,'raw_fde_sum_m':0.,
          'aligned_ade_sum_m':0.,'aligned_fde_sum_m':0.,'forecast_points_extrapolated':0}
    for t,sample in enumerate(samples):
        age=sample[0]-sample[1]
        if not sample[2] or sample[3] or not np.isfinite(age) or age<0 or age>.5:
            continue
        slots=np.flatnonzero(visible[t]);dist=np.linalg.norm(position[t,slots,None]-truth[t,None],axis=-1)
        rows,ids=linear_sum_assignment(np.where(dist<=match_distance,dist,1e6))
        for row,human in zip(rows,ids):
            slot=slots[row]
            if dist[row,human]>match_distance or not valid[t,slot]:continue
            original=predictions[t,slot]
            path=np.vstack((position[t,slot],original))
            query=np.arange(1,6,dtype=float)+age/policy_dt
            aligned=[]
            for q in query:
                if q<=5:
                    index=min(int(np.floor(q)),4);weight=q-index
                    aligned.append(path[index]*(1-weight)+path[index+1]*weight)
                else:
                    aligned.append(path[5]+(q-5)*(path[5]-path[4]))
            actual=truth[t+1:t+6,human]
            if actual.shape!=(5,2):raise ValueError('Insufficient future truth for forecast alignment')
            raw=np.linalg.norm(original-actual,axis=-1)
            shifted=np.linalg.norm(np.asarray(aligned)-actual,axis=-1)
            sums['matched_forecasts']+=1
            sums['raw_ade_sum_m']+=float(raw.mean());sums['raw_fde_sum_m']+=float(raw[-1])
            sums['aligned_ade_sum_m']+=float(shifted.mean());sums['aligned_fde_sum_m']+=float(shifted[-1])
            sums['forecast_points_extrapolated']+=int((query>5).sum())
    return sums
