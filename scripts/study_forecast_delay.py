"""Compare GST forecast time alignment on existing validation truth, ideal detection only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from crowd_nav.configs.config import Config
from waffle_pi.checkpoints import gst_checkpoint_identity,load_gst_args
from waffle_pi.forecast_age import compare_time_alignment
from waffle_pi.ideal_forecast_replay import delayed_history
from waffle_pi.offline_metrics import score_trace_file,publish_json
from gst_updated.scripts.wrapper.crowd_nav_interface_parallel import CrowdNavPredInterfaceMultiEnv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace-dir',required=True);p.add_argument('--output',required=True)
    p.add_argument('--cases',type=int,default=24);p.add_argument('--ticks-per-case',type=int,default=12)
    p.add_argument('--delay',type=float,default=.12)
    a=p.parse_args()
    if a.cases<1 or a.ticks_per_case<1 or not 0<=a.delay<=.5:raise ValueError('Invalid study limits')
    files=sorted(Path(a.trace_dir).glob('*.npz'))
    if len(files)<a.cases:raise ValueError('Not enough trace files for requested selection')
    chosen=[files[i] for i in np.linspace(0,len(files)-1,a.cases,dtype=int)]
    path=Path(Config.pred.model_dir);args=load_gst_args(path/'checkpoint'/'args.pickle')
    if args.obs_seq_len!=5 or args.pred_seq_len!=5:raise ValueError('Expected five-step GST')
    predictor=CrowdNavPredInterfaceMultiEnv(str(path),torch.device('cpu'),args,1,adjacent_mask=True)
    rows=[];totals={'matched_forecasts':0,'raw_ade_sum_m':0.,'raw_fde_sum_m':0.,
                    'aligned_ade_sum_m':0.,'aligned_fde_sum_m':0.,'forecast_points_extrapolated':0}
    for file in chosen:
        meta=score_trace_file(file)
        if meta['split']!='validation':raise ValueError('Only validation traces may be used')
        with np.load(file,allow_pickle=False) as trace:
            humans=np.asarray(trace['human_positions'],dtype=np.float32)
            times=np.asarray(trace['human_times'],dtype=np.float64)
            nsteps=int(trace['episode_steps']);dt=float(trace['policy_dt'])
        if not np.isclose(dt,.25,atol=1e-8):raise ValueError('Expected .25 s policy interval')
        # All selected histories are available at the decision time. Do not use
        # a future truth point to interpolate an observation.
        eligible=[t for t in range(nsteps) if times[t]-a.delay-4*dt>=times[0]-1e-9]
        selected=[eligible[i] for i in np.linspace(0,len(eligible)-1,min(a.ticks_per_case,len(eligible)),dtype=int)] if eligible else []
        subtotal={k:0 for k in totals}
        for t in selected:
            history,stamp=delayed_history(humans,times,t,a.delay,5,dt)
            history_t=torch.as_tensor(history[None]);mask=torch.ones((1,history.shape[0],5,1))
            with torch.no_grad():prediction,valid=predictor.forward(history_t,mask)
            data=dict(observation_samples=np.asarray([[times[t],stamp,1.,0.,0.,history.shape[0]]]),
                observed_positions=history[None,:,-1,:],observed_visible=np.ones((1,history.shape[0]),dtype=bool),
                gst_forecasts=prediction[...,:2].cpu().numpy(),gst_forecast_valid=valid[...,0].cpu().numpy())
            comparison=compare_time_alignment(data,humans[t:t+6],dt)
            for key in totals:subtotal[key]+=comparison[key];totals[key]+=comparison[key]
        rows.append(dict(scenario_id=meta['scenario_id'],source=str(file),source_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                         episode_steps=nsteps,decision_indices=selected,**subtotal))
    n=totals['matched_forecasts']
    result=dict(schema='ideal_forecast_delay_study_v1',input_mode='perfect delayed human centers; no detection noise, occlusion, tracking or odometry error',
        note='Diagnostic forecast comparison only; no policy intervention or navigation performance claim; selected validation episodes from one prior policy.',
        source_directory=str(Path(a.trace_dir)),cases_selected=len(chosen),cases_with_samples=sum(bool(r['decision_indices']) for r in rows),
        delay_s=a.delay,ticks_per_case=a.ticks_per_case,gst_identity=gst_checkpoint_identity(path),
        totals=totals,means={k:totals[k+'_sum_m']/n if n else None for k in ('raw_ade','raw_fde','aligned_ade','aligned_fde')},cases=rows)
    publish_json(a.output,result)
    print(json.dumps({k:result[k] for k in ('cases_selected','cases_with_samples','delay_s','totals','means')},indent=2))

if __name__=='__main__':main()
